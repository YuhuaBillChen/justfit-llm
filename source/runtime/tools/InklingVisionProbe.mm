// Modified for JustFit: product identity and integration.
// inkling-vision-probe METALLIB WEIGHTS_DIR CASES_DIR OUT_DIR [SWEEP_TOKENS,...]
// Development probe for ops::InklingVision (decision D skeleton; not part of
// the product). Binds the tower from WEIGHTS_DIR through InklingVisionLoader
// and the WeightImages component path, prints its structure, encodes every
// CASES_DIR/*.rgb image (u32 height, u32 width, then height*width*3 bytes)
// with intermediate dumps written to OUT_DIR as raw f32, then sweeps encoders
// sized to each token count (no dumps), printing the encoder's extra bytes.
#include "model/InklingVisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/InklingVision.hpp"
#include "metal/abi/InklingVision.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace justfit;
namespace fs = std::filesystem;

namespace {
void writeFloats(const fs::path &path, const metal::MetalBuffer &buffer, uint64_t floats) {
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char *>(buffer.contents()), std::streamsize(floats * sizeof(float)));
}
void writeFloats(const fs::path &path, const float *data, uint64_t floats) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(data), std::streamsize(floats * sizeof(float)));
}
double mib(uint64_t bytes) { return double(bytes) / (1 << 20); }
} // namespace

std::string sha256(const metal::MetalBuffer &buffer, uint64_t bytes) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(buffer.contents(), CC_LONG(bytes), digest);
  std::string hex;
  char two[3];
  for (unsigned char b : digest) {
    std::snprintf(two, sizeof two, "%02x", b);
    hex += two;
  }
  return hex;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s METALLIB WEIGHTS_DIR CASES_DIR OUT_DIR [SWEEP_TOKENS,...]\n", argv[0]);
    return 2;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    const uint64_t baseline = backend.memoryStats().allocatedBytes;
    const model::InklingVisionLoader loader(argv[2]);
    const auto &layout = loader.layout();
    model::WeightImages images(backend, "inkling-vision-probe");
    model::WeightFile file = images.load(loader.image());
    std::vector<metal::MetalBuffer> sections;
    {
      std::ofstream names(fs::path(argv[4]) / "names.tsv");
      for (const auto &s : loader.plan().sections) {
        sections.push_back(file.section(uint64_t(s.rows) * s.columns * model::kBFloat16Bytes, s.mlx));
        names << s.mlx << '\t' << s.rows << '\t' << s.columns << '\n';
      }
    }
    file.finish();
    const uint64_t weightBytes = backend.memoryStats().allocatedBytes - baseline;
    std::printf("{\"structure\":{\"naming\":\"%s\",\"tensors\":%zu,\"source_bytes\":%llu,\"image_bytes\":%llu,"
                "\"weight_allocated_bytes\":%llu,\"depth\":%u,\"hidden\":%u,\"heads\":%u,\"head_dim\":%u,"
                "\"intermediate\":%u,\"patch\":%u,\"merge\":%u,\"grid\":%u,\"projection\":%u,\"output\":%u}}\n",
                loader.naming() == model::InklingVisionNaming::Hf ? "hf" : "transformers", loader.tensorCount(),
                (unsigned long long)loader.sourceBytes(), (unsigned long long)loader.plan().bytes,
                (unsigned long long)weightBytes, layout.depth, layout.hiddenSize, layout.heads, layout.headDimension,
                layout.intermediateSize, layout.patchSize, layout.spatialMerge, layout.positionGridSide,
                layout.projectionHiddenSize, layout.outputHiddenSize);
    std::fflush(stdout);
    const ops::InklingVisionWeights weights = ops::InklingVisionWeights::fromSections(sections, layout.depth);
    const auto pixelsFor = [&](const ops::InklingVisionGeometry &g) {
      return backend.allocateBuffer(uint64_t(g.blockRows) * 40 * g.blockCols * 40 * 3, metal::BufferStorage::Shared,
                                    "inkling-vision-pixels");
    };

    // numeric cases
    std::vector<fs::path> cases;
    for (const auto &e : fs::directory_iterator(argv[3]))
      if (e.path().extension() == ".rgb") cases.push_back(e.path());
    std::sort(cases.begin(), cases.end());
    for (const auto &path : cases) {
      std::ifstream in(path, std::ios::binary);
      uint32_t h = 0, w = 0;
      in.read(reinterpret_cast<char *>(&h), 4);
      in.read(reinterpret_cast<char *>(&w), 4);
      std::vector<uint8_t> rgb(uint64_t(h) * w * 3);
      in.read(reinterpret_cast<char *>(rgb.data()), std::streamsize(rgb.size()));
      if (!in) throw std::runtime_error("truncated case " + path.string());
      const ops::InklingVisionGeometry g{(h + 39) / 40, (w + 39) / 40, h, w};
      const metal::MetalBuffer pixels = pixelsFor(g);
      auto *dst = static_cast<uint8_t *>(pixels.contents());
      std::memset(dst, 0, pixels.sizeBytes());
      for (uint32_t y = 0; y < h; ++y)
        std::memcpy(dst + uint64_t(y) * g.blockCols * 40 * 3, rgb.data() + uint64_t(y) * w * 3, uint64_t(w) * 3);
      const uint64_t P = g.patches(), S = g.sequence(), N = g.tokens();
      const auto shared = [&](uint64_t floats, const char *label) {
        return backend.allocateBuffer(floats * 4, metal::BufferStorage::Shared, label);
      };
      const ops::InklingVisionDumps dumps{shared(P * 1024, "dump-patch"), shared(P * 1024, "dump-pos"),
                                          shared(S * 1024, "dump-hidden")};
      const metal::MetalBuffer emb = shared(N * 2304, "inkling-vision-embeddings");
      ops::InklingVision encoder(backend, weights, uint32_t(N));
      const auto t0 = std::chrono::steady_clock::now();
      encoder.encode(g, pixels, emb, &dumps);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const std::string stem = (fs::path(argv[4]) / path.stem()).string();
      writeFloats(stem + ".xpatch.f32", dumps.patchEmbedding, P * 1024);
      writeFloats(stem + ".pos.f32", dumps.position, P * 1024);
      writeFloats(stem + ".hidden.f32", dumps.hidden, S * 1024);
      writeFloats(stem + ".emb.f32", emb, N * 2304);
      writeFloats(stem + ".cos.f32", encoder.cosTable(), S * 64);
      writeFloats(stem + ".sin.f32", encoder.sinTable(), S * 64);
      std::printf("{\"case\":\"%s\",\"height\":%u,\"width\":%u,\"block_rows\":%u,\"block_cols\":%u,\"tokens\":%llu,"
                  "\"sequence\":%llu,\"embedding_shape\":[%llu,%u],\"ms\":%.1f}\n",
                  path.stem().c_str(), h, w, g.blockRows, g.blockCols, (unsigned long long)N, (unsigned long long)S,
                  (unsigned long long)N, ops::InklingVision::kOutput, ms);
      std::fflush(stdout);
      // INKLING_PROBE_STEP_CHECK=1: the embeddings of one piece per command
      // against encode() (its own grouping) and against pieces grouped into ~3 TFLOP commands with a foreign
      // copy dispatch between every two pieces, and against the same after a
      // cancel() halfway through a first pass (same encoder, arena reused).
      if (const char *c = std::getenv("INKLING_PROBE_STEP_CHECK"); c && std::strcmp(c, "1") == 0) {
        const uint64_t bytes = N * 2304 * 4;
        const metal::MetalBuffer src = shared(1 << 20, "probe-foreign-src"), dst = shared(1 << 20, "probe-foreign-dst");
        const auto grouped = [&](bool cancelHalfway) {
          std::memset(emb.contents(), 0, bytes);
          uint32_t commands = 0;
          encoder.begin(g, pixels, emb);
          const uint32_t half = encoder.piecesLeft() / 2;
          while (encoder.piecesLeft()) {
            if (cancelHalfway && encoder.piecesLeft() <= half) {
              encoder.cancel();
              break;
            }
            metal::CommandGraph graph;
            uint64_t cost = 0;
            do {
              cost += encoder.nextPieceCost();
              encoder.step(graph);
              const InklingVisionCopyParams cp{1u << 20, 0};
              graph.add("inkv_copy", {src, dst}, cp, {(1u << 20) / 256, 1, 1});
            } while (encoder.piecesLeft() && cost + encoder.nextPieceCost() <= 3000000000000ull &&
                     !(cancelHalfway && encoder.piecesLeft() <= half));
            auto ticket = backend.submitCommandAsync(graph.command());
            (void)ticket.wait();
            ++commands;
          }
          return commands;
        };
        std::memset(emb.contents(), 0, bytes);
        encoder.begin(g, pixels, emb);
        while (encoder.piecesLeft()) {
          metal::CommandGraph graph;
          encoder.step(graph);
          auto ticket = backend.submitCommandAsync(graph.command());
          (void)ticket.wait();
        }
        const std::string perPiece = sha256(emb, bytes);
        std::memset(emb.contents(), 0, bytes);
        encoder.encode(g, pixels, emb);
        const std::string encoded = sha256(emb, bytes);
        const uint32_t commands = grouped(false);
        const std::string groupedSha = sha256(emb, bytes);
        (void)grouped(true);
        (void)grouped(false);
        const std::string afterCancel = sha256(emb, bytes);
        std::printf("{\"case\":\"%s\",\"step_check\":{\"per_piece_sha256\":\"%s\",\"grouped_sha256\":\"%s\","
                    "\"grouped_commands\":%u,\"after_cancel_sha256\":\"%s\",\"equal\":%s}}\n",
                    path.stem().c_str(), perPiece.c_str(), groupedSha.c_str(), commands, afterCancel.c_str(),
                    perPiece == groupedSha && perPiece == afterCancel && perPiece == encoded ? "true" : "false");
        std::fflush(stdout);
      }
    }

    // memory sweep: encoders sized to each token count, no dumps
    std::vector<uint32_t> sweep{256, 512, 1024, 2048};
    if (argc > 5) {
      sweep.clear();
      for (const char *s = argv[5]; *s;) {
        sweep.push_back(uint32_t(std::strtoul(s, const_cast<char **>(&s), 10)));
        if (*s == ',') ++s;
      }
    }
    for (uint32_t tokens : sweep) {
      // blocks as square as possible
      uint32_t rows = 1;
      for (uint32_t r = 1; r * r <= tokens; ++r)
        if (tokens % r == 0) rows = r;
      const ops::InklingVisionGeometry g{rows, tokens / rows, rows * 40, tokens / rows * 40};
      const uint64_t before = backend.memoryStats().allocatedBytes;
      uint64_t arena = 0, during = 0;
      double ms = 0;
      {
        const metal::MetalBuffer pixels = pixelsFor(g);
        auto *dst = static_cast<uint8_t *>(pixels.contents());
        for (uint64_t i = 0; i < pixels.sizeBytes(); ++i) dst[i] = uint8_t((i * 2654435761ull) >> 24);
        const metal::MetalBuffer emb = backend.allocateBuffer(uint64_t(tokens) * 2304 * 4, metal::BufferStorage::Shared,
                                                              "inkling-vision-embeddings");
        ops::InklingVision encoder(backend, weights, tokens);
        arena = encoder.arenaBytes();
        const auto t0 = std::chrono::steady_clock::now();
        encoder.encode(g, pixels, emb);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (const char *d = std::getenv("INKLING_PROBE_SWEEP_DUMP"); d && std::strcmp(d, "1") == 0)
          writeFloats((fs::path(argv[4]) / ("sweep_" + std::to_string(tokens) + ".emb.f32")).string(), emb,
                      uint64_t(tokens) * 2304);
        during = backend.memoryStats().allocatedBytes - before;
        bool finite = true;
        const auto *e = static_cast<const float *>(emb.contents());
        for (uint64_t i = 0; i < uint64_t(tokens) * 2304; ++i) finite = finite && std::isfinite(e[i]);
        std::printf("{\"sweep_tokens\":%u,\"sequence\":%u,\"blocks\":[%u,%u],\"arena_bytes\":%llu,\"arena_mib\":%.1f,"
                    "\"scratch_formula_bytes\":%llu,\"extra_allocated_bytes\":%llu,\"extra_mib\":%.1f,"
                    "\"extra_bytes_per_sequence_row\":%.1f,\"peak_allocated_mib\":%.1f,\"embeddings_finite\":%s,\"ms\":%.1f}\n",
                    tokens, g.sequence(), g.blockRows, g.blockCols, (unsigned long long)arena, mib(arena),
                    (unsigned long long)ops::InklingVision::scratchBytes(tokens), (unsigned long long)during, mib(during),
                    double(during) / g.sequence(), mib(backend.memoryStats().peakAllocatedBytes - baseline),
                    finite ? "true" : "false", ms);
        std::fflush(stdout);
      }
      const uint64_t after = backend.memoryStats().allocatedBytes;
      std::printf("{\"sweep_tokens\":%u,\"released_back_to_bytes\":%llu,\"returned\":%s}\n", tokens,
                  (unsigned long long)(after - baseline), after == before ? "true" : "false");
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "inkling-vision-probe: %s\n", error.what());
    return 1;
  }
}
