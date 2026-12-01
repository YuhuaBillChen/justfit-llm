// Modified for JustFit: product identity and integration.
// inkling-frame-check: decodes fixed request frames through the native protocol
// (decodeFrame) and prints, per case, whether it decoded and the issue. The cases
// cover RequestInklingImages (spans with pixel extents, 20-pixel patches), the
// same image sent as an old frame without the flag, inconsistent extents, the
// Inkling patch limit, and an unchanged Qwen frame. One JSON line per case; exit
// 0 when every case matches its expectation.
#include "engine/KvCache.hpp"
#include "engine/Protocol.hpp"
#include "model/Model.hpp"
#include "ops/Vision.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace justfit;

namespace {
struct Span {
  uint32_t offset, tokens, gridH, gridW;
  bool extents;
  uint32_t sourceH, sourceW;
  uint32_t patchPixels;
};

std::vector<uint8_t> frame(uint32_t flags, uint32_t prompt, const std::vector<Span> &spans, int64_t pixelDelta = 0) {
  std::vector<uint8_t> p(94, 0);
  const auto put32 = [&](size_t at, uint32_t v) { std::memcpy(p.data() + at, &v, 4); };
  const auto put64 = [&](size_t at, uint64_t v) { std::memcpy(p.data() + at, &v, 8); };
  const float one = 1.0f;
  put64(0, 7);                // request id
  put64(10, 4102444800000000); // absolute deadline (2100)
  put64(18, 60000000);        // remaining
  put32(26, 16);              // max output
  put32(30, prompt);
  put32(34, uint32_t(spans.size()));
  std::memcpy(p.data() + 42, &one, 4); // topP
  std::memcpy(p.data() + 58, &one, 4); // repetition penalty
  put32(82, flags);
  for (uint32_t i = 0; i < prompt; ++i) {
    const uint32_t token = 200054;
    p.insert(p.end(), reinterpret_cast<const uint8_t *>(&token), reinterpret_cast<const uint8_t *>(&token) + 4);
  }
  uint64_t pixels = 0;
  for (const auto &s : spans) {
    for (uint32_t v : {s.offset, s.tokens, s.gridH, s.gridW})
      p.insert(p.end(), reinterpret_cast<const uint8_t *>(&v), reinterpret_cast<const uint8_t *>(&v) + 4);
    for (uint64_t v : {uint64_t(0x1234), uint64_t(0x5678)})
      p.insert(p.end(), reinterpret_cast<const uint8_t *>(&v), reinterpret_cast<const uint8_t *>(&v) + 8);
    if (s.extents)
      for (uint32_t v : {s.sourceH, s.sourceW})
        p.insert(p.end(), reinterpret_cast<const uint8_t *>(&v), reinterpret_cast<const uint8_t *>(&v) + 4);
    pixels += uint64_t(s.gridH) * s.patchPixels * s.gridW * s.patchPixels * 3;
  }
  p.resize(p.size() + uint64_t(int64_t(pixels) + pixelDelta), 0);
  return p;
}

bool run(const char *name, std::vector<uint8_t> payload, bool expectOk, const char *expectText = nullptr) {
  auto result = protocol::decodeFrame(protocol::Frame{protocol::FrameType::Request, std::move(payload)}, {});
  const bool ok = bool(result);
  std::string message = result.issue ? result.issue->message : "";
  std::string detail;
  if (ok) {
    const auto &request = std::get<protocol::RequestFrame>(*result.value);
    for (const auto &span : request.imageSpans)
      detail += "[" + std::to_string(span.patchPixels) + "," + std::to_string(span.sourceHeight) + "," +
                std::to_string(span.sourceWidth) + "," + std::to_string(span.pixelBytes()) + "]";
  }
  const bool pass = ok == expectOk && (!expectText || message.find(expectText) != std::string::npos);
  std::printf("{\"case\":\"%s\",\"decoded\":%s,\"issue\":\"%s\",\"spans\":\"%s\",\"pass\":%s}\n", name,
              ok ? "true" : "false", message.c_str(), detail.c_str(), pass ? "true" : "false");
  return pass;
}
} // namespace

int main() {
  constexpr uint32_t I = RequestInklingImages;
  // a 83x41-pixel image: 3x2 blocks of 40 px, grid 6x4 patches of 20 px, 6 tokens
  bool all = true;
  all &= run("inkling-flag-ok", frame(I, 10, {{2, 6, 4, 6, true, 41, 83, 20}}), true);
  all &= run("inkling-old-frame-no-flag", frame(0, 10, {{2, 6, 4, 6, false, 0, 0, 20}}), false);
  all &= run("inkling-extents-dont-fill-grid", frame(I, 10, {{2, 6, 4, 6, true, 41, 160, 20}}), false,
             "Inkling image extents must fill its grid");
  all &= run("inkling-zero-extents", frame(I, 10, {{2, 6, 4, 6, true, 0, 0, 20}}), false,
             "Inkling image extents must fill its grid");
  all &= run("inkling-pixels-short", frame(I, 10, {{2, 6, 4, 6, true, 41, 83, 20}}, -3), false);
  // 8,190 tokens: 90x91 blocks, 180x182 = 32,760 patches (under Inkling's 32,768, over Qwen's 16,384)
  all &= run("inkling-8k-tokens-within-limit", frame(I, 8200, {{4, 8190, 180, 182, true, 3600, 3640, 20}}), true);
  // 8,281 tokens: 91x91 blocks, 33,124 patches, past the limit
  all &= run("inkling-past-patch-limit", frame(I, 8300, {{4, 8281, 182, 182, true, 3640, 3640, 20}}), false,
             "patch limit");
  all &= run("qwen-frame-unchanged", frame(0, 10, {{2, 4, 4, 4, false, 0, 0, 16}}), true);
  // R03 half: a block's image identity keys on the span's digest
  {
    const auto span = [](uint64_t lo, uint64_t hi) {
      ImageSpan s{40, 64, 16, 16, lo, hi};
      s.patchPixels = ops::kInklingImagePatchPixels;
      s.sourceHeight = 300;
      s.sourceWidth = 310;
      return s;
    };
    const ImageSpan a = span(0x1111111111111111ULL, 0x2222222222222222ULL);
    const ImageSpan b = span(0x1111111111111111ULL, 0x2222222222222223ULL);
    const ImageSpan a2 = span(0x1111111111111111ULL, 0x2222222222222222ULL);
    const auto id = [](const ImageSpan &s, uint64_t begin) { return engine::blockImageIdentity(begin, 32, std::span(&s, 1)); };
    const bool differ = !(id(a, 32) == id(b, 32)) && !(id(a, 64) == id(b, 64)) && !(id(a, 96) == id(b, 96));
    const bool same = id(a, 32) == id(a2, 32) && id(a, 96) == id(a2, 96);
    const bool outside = id(a, 0) == engine::ImageIdentity{} && id(a, 128) == engine::ImageIdentity{} &&
                         id(b, 0) == id(a, 0);
    const bool nonzero = !(id(a, 32) == engine::ImageIdentity{});
    const auto line = [&](const char *name, bool pass) {
      std::printf("{\"case\":\"%s\",\"pass\":%s}\n", name, pass ? "true" : "false");
      all &= pass;
    };
    line("identity-different-digest-different-key", differ);
    line("identity-same-digest-same-key", same);
    line("identity-blocks-outside-image-carry-none", outside);
    line("identity-image-block-nonzero", nonzero);
  }
  std::printf("{\"all_pass\":%s}\n", all ? "true" : "false");
  return all ? 0 : 1;
}
