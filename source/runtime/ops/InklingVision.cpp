// Modified for JustFit: product identity and integration.
#include "ops/InklingVision.hpp"

#include "metal/abi/InklingVision.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace justfit::ops {
namespace {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kKeyTile = 128, kGemmRows = 64, kGemmColumns = 128;
uint32_t groupsFor(uint64_t items, uint32_t per) { return uint32_t((items + per - 1) / per); }
uint64_t roundUp(uint64_t v, uint64_t m) { return (v + m - 1) / m * m; }
// Arena layout in bytes for a sequence capacity: the f32 residual stream
// [padded, 1024]; the bf16 Q, K, V planes [16, padded, 64] and the bf16
// attention output [padded, 1024]; the f32 rotary tables [sequence, 64];
// then chunk slots of C rows: "wide" C x 4096 bf16 (the MLP intermediate,
// the projector hidden; the f32 patch rows [C, 1200] fit too), "narrow"
// C x 4096 bf16 (normalized rows, the projector's bf16 input) and qkv
// C x 3072 bf16. C is the sequence capacity in whole 64-row GEMM tiles, at
// most 2048 (kChunkRows), so a small encoder keeps small slots.
uint64_t chunkRowsFor(uint64_t sequence) { return std::min<uint64_t>(InklingVision::kChunkRows, roundUp(sequence, 64)); }
struct Layout {
  uint64_t sequence;
  uint64_t chunk;
  uint64_t padded() const { return roundUp(sequence, kKeyTile); }
  uint64_t plane() const { return padded() * 1024 * 2; }
  uint64_t hidden() const { return 0; }
  uint64_t q() const { return padded() * 1024 * 4; }
  uint64_t k() const { return q() + plane(); }
  uint64_t v() const { return k() + plane(); }
  uint64_t attention() const { return v() + plane(); }
  uint64_t cos() const { return attention() + plane(); }
  uint64_t sin() const { return cos() + sequence * 64 * 4; }
  uint64_t wide() const { return sin() + sequence * 64 * 4; }
  uint64_t narrow() const { return wide() + chunk * 4096 * 2; }
  uint64_t qkv() const { return narrow() + chunk * 4096 * 2; }
  uint64_t end() const { return qkv() + chunk * 3072 * 2; }
};
} // namespace

bool inklingImageEncoderEnabled() noexcept {
  const char *v = std::getenv("INKLING_IMAGE_ENCODER");
  return v && std::strcmp(v, "1") == 0;
}

InklingVisionWeights InklingVisionWeights::fromSections(const std::vector<metal::MetalBuffer> &s, uint32_t depth) {
  if (s.size() != 8 + 18ull * depth)
    throw std::invalid_argument("Inkling vision needs " + std::to_string(8 + 18ull * depth) + " sections, got " +
                                std::to_string(s.size()));
  InklingVisionWeights w;
  w.patchEmbedding = s[0];
  w.positionTable = s[1];
  w.classEmbedding = s[2];
  w.classPosition = s[3];
  w.preNormWeight = s[4];
  w.preNormBias = s[5];
  for (uint32_t i = 0; i < depth; ++i) {
    const size_t b = 6 + 18ull * i;
    w.layers.push_back({s[b], s[b + 1], s[b + 2], s[b + 3], s[b + 4], s[b + 5], s[b + 6], s[b + 7], s[b + 8],
                        s[b + 9], s[b + 10], s[b + 11], s[b + 12], s[b + 13], s[b + 14], s[b + 15], s[b + 16],
                        s[b + 17]});
  }
  w.projectionIn = s[6 + 18ull * depth];
  w.projectionOut = s[7 + 18ull * depth];
  return w;
}

uint64_t InklingVision::scratchBytes(uint32_t maxTokens) noexcept {
  const uint64_t sequence = 4ull * maxTokens + 1;
  return Layout{sequence, chunkRowsFor(sequence)}.end();
}

InklingVision::InklingVision(metal::MetalBackend &backend, InklingVisionWeights weights, uint32_t maxTokens)
    : backend_(backend), weights_(std::move(weights)), maxTokens_(maxTokens) {
  if (!maxTokens_)
    throw std::invalid_argument("Inkling vision encoder needs a token capacity");
  sequenceCapacity_ = 4ull * maxTokens_ + 1;
  chunkRows_ = uint32_t(chunkRowsFor(sequenceCapacity_));
  arena_ = backend_.allocateBuffer(scratchBytes(maxTokens_), metal::BufferStorage::Shared, "inkling-vision-arena");
  const char *t = std::getenv("INKLING_VISION_TIMING");
  timing_ = t && std::strcmp(t, "1") == 0;
}

metal::MetalBuffer InklingVision::bytes(uint64_t offset, uint64_t size) const {
  return backend_.view(arena_, offset, size);
}
metal::MetalBuffer InklingVision::rows(const metal::MetalBuffer &base, uint64_t row, uint64_t count,
                                       uint64_t rowBytes) const {
  return backend_.view(base, row * rowBytes, count * rowBytes);
}

const float *InklingVision::cosTable() const noexcept {
  return reinterpret_cast<const float *>(static_cast<const uint8_t *>(arena_.contents()) +
                                         Layout{sequenceCapacity_, chunkRows_}.cos());
}
const float *InklingVision::sinTable() const noexcept {
  return reinterpret_cast<const float *>(static_cast<const uint8_t *>(arena_.contents()) +
                                         Layout{sequenceCapacity_, chunkRows_}.sin());
}

void InklingVision::linear(metal::CommandGraph &g, const metal::MetalBuffer &x, uint32_t xStride,
                           const metal::MetalBuffer &w, const metal::MetalBuffer *bias,
                           const metal::MetalBuffer *scale, const metal::MetalBuffer &y, uint32_t yStride,
                           uint32_t rowCount, uint32_t inputs, uint32_t outputs, uint32_t mode) {
  const InklingVisionLinearParams p{rowCount, inputs, outputs, xStride, yStride, mode, bias ? 1u : 0u, 0};
  const metal::MetalBuffer &unused = weights_.classEmbedding;
  g.add("inkv_linear", {x, w, bias ? *bias : unused, scale ? *scale : unused, y}, p,
        {groupsFor(outputs, 16), groupsFor(rowCount, 16), 1}, {16, 16, 1});
}

// x: bf16 rows read in whole 64-row tiles (the slots hold them), outputs a
// multiple of 128, inputs of 128; rows past rowCount are not stored.
void InklingVision::gemm(metal::CommandGraph &g, const char *kernel, const metal::MetalBuffer &x, uint32_t xStride,
                         const metal::MetalBuffer &w, const metal::MetalBuffer *bias, const metal::MetalBuffer *scale,
                         const metal::MetalBuffer &y, uint32_t yStride, uint32_t rowCount, uint32_t inputs,
                         uint32_t outputs) {
  const InklingVisionLinearParams p{rowCount, inputs, outputs, xStride, yStride, 0, bias ? 1u : 0u, 0};
  const metal::MetalBuffer &unused = weights_.classEmbedding;
  g.add(kernel, {x, w, bias ? *bias : unused, scale ? *scale : unused, y}, p,
        {groupsFor(rowCount, kGemmRows), outputs / kGemmColumns, 1}, {kThreads, 1, 1});
}

void InklingVision::norm(metal::CommandGraph &g, const char *kernel, const metal::MetalBuffer &x,
                         const metal::MetalBuffer &w, const metal::MetalBuffer &b, const metal::MetalBuffer &y,
                         uint32_t rowCount) {
  const InklingVisionNormParams p{kHidden, 1e-5f};
  g.add(kernel, {x, w, b, y}, p, {rowCount, 1, 1}, {kThreads, 1, 1});
}

void InklingVision::copy(metal::CommandGraph &g, const metal::MetalBuffer &from, const metal::MetalBuffer &to,
                         uint64_t floats) {
  const InklingVisionCopyParams p{uint32_t(floats), 0};
  g.add("inkv_copy", {from, to}, p, {groupsFor(floats, kThreads), 1, 1});
}

void InklingVision::begin(const InklingVisionGeometry &geometry, const metal::MetalBuffer &pixels,
                          const metal::MetalBuffer &embeddings, const InklingVisionDumps *dumps) {
  const uint32_t tokens = geometry.tokens(), patches = geometry.patches(), sequence = geometry.sequence();
  if (!tokens || tokens > maxTokens_)
    throw std::invalid_argument("Inkling image has " + std::to_string(tokens) + " tokens, encoder capacity " +
                                std::to_string(maxTokens_));
  if (geometry.sourceHeight == 0 || geometry.sourceWidth == 0 ||
      (geometry.sourceHeight + 39) / 40 != geometry.blockRows || (geometry.sourceWidth + 39) / 40 != geometry.blockCols)
    throw std::invalid_argument("Inkling image extents must fill its blocks");
  cancel();
  const Layout L{sequenceCapacity_, chunkRows_};
  const uint32_t padded = uint32_t(roundUp(sequence, kKeyTile));
  const metal::MetalBuffer hidden = bytes(L.hidden(), uint64_t(padded) * kHidden * 4);
  const metal::MetalBuffer q = bytes(L.q(), uint64_t(padded) * kHidden * 2);
  const metal::MetalBuffer k = bytes(L.k(), uint64_t(padded) * kHidden * 2);
  const metal::MetalBuffer v = bytes(L.v(), uint64_t(padded) * kHidden * 2);
  const metal::MetalBuffer attention = bytes(L.attention(), uint64_t(padded) * kHidden * 2);
  const metal::MetalBuffer cosT = bytes(L.cos(), uint64_t(sequence) * kHeadDimension * 4);
  const metal::MetalBuffer sinT = bytes(L.sin(), uint64_t(sequence) * kHeadDimension * 4);
  const uint32_t chunk = chunkRows_;
  const metal::MetalBuffer wide = bytes(L.wide(), uint64_t(chunk) * 4096 * 2);
  const metal::MetalBuffer narrow = bytes(L.narrow(), uint64_t(chunk) * 4096 * 2);
  const metal::MetalBuffer qkv = bytes(L.qkv(), uint64_t(chunk) * 3072 * 2);
  // the resampled position table (f32 [patches, 1024]) goes to the dump or
  // through the q and k planes (unused yet)
  const metal::MetalBuffer position = dumps ? dumps->position : bytes(L.q(), uint64_t(patches) * kHidden * 4);
  const InklingVisionDumps dump = dumps ? *dumps : InklingVisionDumps{};
  const bool dumping = dumps != nullptr;

  // host work, no GPU: rotary tables, and zero the planes' padding rows (the
  // prepare pass writes rows below the sequence only; V's must stay finite
  // under the masked softmax, Q's and K's are rewritten by the position
  // scratch below but only need to be finite)
  {
    float inv[16];
    for (uint32_t j = 0; j < 16; ++j)
      inv[j] = std::pow(10000.0f, -float(2 * j) / 32.0f);
    auto *c = static_cast<float *>(cosT.contents());
    auto *s = static_cast<float *>(sinT.contents());
    for (uint32_t row = 0; row < sequence; ++row) {
      float pr = 0.0f, pc = 0.0f;
      if (row) {
        const uint32_t p = row - 1, token = p / 4, sub = p % 4;
        pr = float((token / geometry.blockCols) * 2 + sub / 2 + 1);
        pc = float((token % geometry.blockCols) * 2 + sub % 2 + 1);
      }
      for (uint32_t j = 0; j < 32; ++j) {
        const float angle = (j < 16 ? pc : pr) * inv[j % 16];
        c[uint64_t(row) * 64 + 2 * j] = c[uint64_t(row) * 64 + 2 * j + 1] = std::cos(angle);
        s[uint64_t(row) * 64 + 2 * j] = s[uint64_t(row) * 64 + 2 * j + 1] = std::sin(angle);
      }
    }
    for (const metal::MetalBuffer *plane : {&q, &k, &v})
      for (uint32_t head = 0; head < kHeads; ++head)
        std::memset(static_cast<uint8_t *>(plane->contents()) + (uint64_t(head) * padded + sequence) * 64 * 2, 0,
                    uint64_t(padded - sequence) * 64 * 2);
  }

  // patch embedding in chunks of patches (f32, the patch rows in the wide slot)
  for (uint32_t p0 = 0; p0 < patches; p0 += chunk) {
    const uint32_t count = std::min(chunk, patches - p0);
    pieces_.push_back({"patch", uint64_t(count) * 1200 * kHidden * 2, [=, this](metal::CommandGraph &g) {
      const InklingVisionPatchParams pp{geometry.blockRows, geometry.blockCols, geometry.sourceHeight,
                                        geometry.sourceWidth, float(1.0 / 255.0), p0, count, 0};
      g.add("inkv_patchify", {pixels, wide}, pp, {groupsFor(uint64_t(count) * 1200, kThreads), 1, 1});
      linear(g, wide, 1200, weights_.patchEmbedding, nullptr, nullptr, rows(hidden, 1 + p0, count, kHidden * 4),
             kHidden, count, 1200, kHidden, 0);
    }});
  }
  pieces_.push_back({"positions", uint64_t(sequence) * kHidden * 16, [=, this](metal::CommandGraph &g) {
    if (dumping)
      copy(g, rows(hidden, 1, patches, kHidden * 4), dump.patchEmbedding, uint64_t(patches) * kHidden);
    const InklingVisionPosParams pos{geometry.blockRows, geometry.blockCols, kGrid, kHidden,
                                     float(double(kGrid) / double(2 * geometry.blockRows)),
                                     float(double(kGrid) / double(2 * geometry.blockCols)), {0, 0}};
    g.add("inkv_posemb", {weights_.positionTable, hidden, position}, pos,
          {groupsFor(uint64_t(patches) * kHidden, kThreads), 1, 1});
    const InklingVisionCopyParams cls{kHidden, 0};
    g.add("inkv_cls", {weights_.classEmbedding, weights_.classPosition, hidden}, cls, {groupsFor(kHidden, kThreads), 1, 1});
    norm(g, "inkv_layernorm", hidden, weights_.preNormWeight, weights_.preNormBias, hidden, sequence);
  }});
  for (const InklingVisionLayerWeights &layer : weights_.layers) {
    const InklingVisionLayerWeights *l = &layer;
    for (uint32_t r0 = 0; r0 < sequence; r0 += chunk) {
      const uint32_t count = std::min(chunk, sequence - r0);
      pieces_.push_back({"qkv", uint64_t(count) * kHidden * 3 * kHidden * 2, [=, this](metal::CommandGraph &g) {
        norm(g, "inkv_layernorm_bf16", rows(hidden, r0, count, kHidden * 4), l->norm1Weight, l->norm1Bias, narrow,
             count);
        gemm(g, "inkv_gemm_bf16", narrow, kHidden, l->qWeight, &l->qBias, nullptr, qkv, 3072, count, kHidden, kHidden);
        gemm(g, "inkv_gemm_bf16", narrow, kHidden, l->kWeight, &l->kBias, nullptr,
             backend_.view(qkv, 2048, qkv.sizeBytes() - 2048), 3072, count, kHidden, kHidden);
        gemm(g, "inkv_gemm_bf16", narrow, kHidden, l->vWeight, &l->vBias, nullptr,
             backend_.view(qkv, 4096, qkv.sizeBytes() - 4096), 3072, count, kHidden, kHidden);
        const InklingVisionQkvParams qp{r0, count, padded, 0};
        g.add("inkv_qkv_prepare", {qkv, cosT, sinT, q, k, v}, qp, {groupsFor(uint64_t(count) * 512, kThreads), 1, 1});
      }});
    }
    for (uint32_t q0 = 0; q0 < sequence; q0 += kQueryRows) {
      const uint32_t count = std::min(kQueryRows, sequence - q0);
      pieces_.push_back({"attention", uint64_t(count) * sequence * kHeadDimension * 4 * kHeads, [=](metal::CommandGraph &g) {
        const InklingVisionFlashParams fp{sequence, padded, 1.0f / std::sqrt(float(kHeadDimension)), q0 / 64};
        g.add("inkv_flash_attention", {q, k, v, attention}, fp, {groupsFor(count, 64), kHeads, 1}, {kThreads, 1, 1});
      }});
    }
    for (uint32_t r0 = 0; r0 < sequence; r0 += chunk) {
      const uint32_t count = std::min(chunk, sequence - r0);
      pieces_.push_back({"mlp", uint64_t(count) * kHidden * (kHidden + 2 * kIntermediate) * 2, [=, this](metal::CommandGraph &g) {
        const metal::MetalBuffer h = rows(hidden, r0, count, kHidden * 4);
        gemm(g, "inkv_gemm_residual", rows(attention, r0, roundUp(count, kGemmRows), kHidden * 2), kHidden,
             l->outWeight, &l->outBias, &l->scale1, h, kHidden, count, kHidden, kHidden);
        norm(g, "inkv_layernorm_bf16", h, l->norm2Weight, l->norm2Bias, narrow, count);
        gemm(g, "inkv_gemm_gelu_bf16", narrow, kHidden, l->fc1Weight, &l->fc1Bias, nullptr, wide, kIntermediate,
             count, kHidden, kIntermediate);
        gemm(g, "inkv_gemm_residual", wide, kIntermediate, l->fc2Weight, &l->fc2Bias, &l->scale2, h, kHidden, count,
             kIntermediate, kHidden);
      }});
    }
  }
  if (dumping)
    pieces_.push_back({"dump", uint64_t(sequence) * kHidden, [=, this](metal::CommandGraph &g) {
      copy(g, hidden, dump.hidden, uint64_t(sequence) * kHidden);
    }});
  // 2x2 merge: the patch rows are merge-block-major, so the rows after the
  // class token read as [tokens, 4096]; the projector runs in token chunks
  // (its input rounded to bf16 in the narrow slot, hidden in the wide slot).
  for (uint32_t t0 = 0; t0 < tokens; t0 += chunk) {
    const uint32_t count = std::min(chunk, tokens - t0);
    pieces_.push_back({"projector", uint64_t(count) * kMerged * (kMerged + kOutput) * 2, [=, this](metal::CommandGraph &g) {
      const InklingVisionCopyParams cp{count * kMerged, 0};
      g.add("inkv_to_bf16", {backend_.view(hidden, (1 + uint64_t(t0) * 4) * kHidden * 4, uint64_t(count) * kMerged * 4),
                             narrow}, cp, {groupsFor(uint64_t(count) * kMerged, kThreads), 1, 1});
      gemm(g, "inkv_gemm_gelu_bf16", narrow, kMerged, weights_.projectionIn, nullptr, nullptr, wide, kMerged, count,
           kMerged, kMerged);
      gemm(g, "inkv_gemm_f32", wide, kMerged, weights_.projectionOut, nullptr, nullptr,
           rows(embeddings, t0, count, kOutput * 4), kOutput, count, kMerged, kOutput);
    }});
  }
}

bool InklingVision::step(metal::CommandGraph &graph) {
  if (next_ >= pieces_.size())
    return false;
  pieces_[next_++].record(graph);
  return next_ < pieces_.size();
}

void InklingVision::cancel() noexcept {
  pieces_.clear();
  next_ = 0;
}

void InklingVision::encode(const InklingVisionGeometry &geometry, const metal::MetalBuffer &pixels,
                           const metal::MetalBuffer &embeddings, const InklingVisionDumps *dumps) {
  begin(geometry, pixels, embeddings, dumps);
  // Pieces go into commands of up to kCommandFlops (a small image is one
  // command); INKLING_VISION_TIMING=1 runs one piece per command instead and
  // prints the wall time per stage. Same bytes either way (S1g step check).
  std::vector<std::pair<std::string, double>> stageSeconds;
  const size_t total = pieces_.size();
  while (next_ < pieces_.size()) {
    const char *stage = pieces_[next_].stage;
    const auto t0 = std::chrono::steady_clock::now();
    metal::CommandGraph g;
    uint64_t flops = 0;
    do {
      flops += nextPieceCost();
      step(g);
    } while (!timing_ && next_ < pieces_.size() && flops + nextPieceCost() <= kCommandFlops);
    auto ticket = backend_.submitCommandAsync(g.command());
    (void)ticket.wait();
    if (timing_) {
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      auto it = std::find_if(stageSeconds.begin(), stageSeconds.end(), [&](const auto &e) { return e.first == stage; });
      if (it == stageSeconds.end())
        stageSeconds.push_back({stage, s});
      else
        it->second += s;
    }
  }
  if (timing_) {
    std::fprintf(stderr, "inkling-vision timing pieces=%zu", total);
    for (const auto &[stage, seconds] : stageSeconds)
      std::fprintf(stderr, " %s=%.3f", stage.c_str(), seconds);
    std::fprintf(stderr, "\n");
  }
}

} // namespace justfit::ops
