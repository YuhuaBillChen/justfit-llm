// Modified for JustFit: product identity and integration.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace justfit::model {

// The model may verify eight candidates at once, but only committed tokens
// count toward the thinking budget. The close token is the next anchor, so it
// enters KV and GDN state through the ordinary decode path.
//
// 2.8.1 thinking-loop detection (`loop`, default on from the frontend): while
// thinking is open, the committed tokens are watched; when the last
// kLoopWindow tokens already occurred kLoopRepeats times within the
// kLoopHistory tokens before them, thinking is closed exactly as an expired
// budget closes it. Logits and sampling are untouched; a request that never
// loops is unchanged. Thresholds, measured on a corpus of agent sessions: normal
// thinking at most 5, loops 21-81; 0 of 937 normal texts trigger.
struct ThinkingBudgetState final {
  static constexpr uint32_t kLoopWindow = 32;
  static constexpr uint32_t kLoopHistory = 4096;
  static constexpr uint32_t kLoopRepeats = 16;
  static constexpr uint32_t kLoopStride = 8;

  uint32_t budget = 0;
  uint32_t endToken = 0;
  bool closed = false;
  bool loop = false;
  // thinking loop detected: the next anchor is endToken
  bool loopHit = false;
  std::vector<uint32_t> history{};
  uint32_t sinceCheck = 0;

  [[nodiscard]] uint32_t maximumRetained(uint32_t generated,
                                          uint32_t remaining,
                                          uint32_t decodeRows) const {
    uint32_t limit = std::min(remaining, decodeRows);
    if (endToken && !closed && (budget || loopHit)) {
      const uint32_t thoughtRemaining =
          loopHit ? 1 : generated < budget ? budget - generated : 1;
      limit = std::min(limit, thoughtRemaining);
    }
    return limit;
  }

  [[nodiscard]] uint32_t nextAnchor(std::span<const uint32_t> committed,
                                     uint32_t generated,
                                     uint32_t sampledAnchor) {
    if (endToken && !closed && (budget || loop)) {
      closed = std::find(committed.begin(), committed.end(), endToken) !=
               committed.end();
      if (closed) {
        history.clear();
        history.shrink_to_fit();
        return sampledAnchor;
      }
      if (budget && generated >= budget)
        return endToken;
      if (loop && !loopHit && observe(committed))
        std::fprintf(stderr, "thinking loop detected after %u generated tokens: closing thinking\n", generated);
      if (loopHit)
        return endToken;
    }
    return sampledAnchor;
  }

private:
  // Appends committed thinking tokens; checks every kLoopStride tokens.
  bool observe(std::span<const uint32_t> committed) {
    for (const uint32_t token : committed) {
      history.push_back(token);
      if (++sinceCheck < kLoopStride)
        continue;
      sinceCheck = 0;
      if (history.size() > 2 * (kLoopHistory + kLoopWindow))
        history.erase(history.begin(), history.end() - (kLoopHistory + kLoopWindow));
      if (repeatsOfLastWindow() >= kLoopRepeats) {
        loopHit = true;
        return true;
      }
    }
    return false;
  }
  // Occurrences of the last kLoopWindow tokens starting within the
  // kLoopHistory tokens before that window.
  [[nodiscard]] uint32_t repeatsOfLastWindow() const {
    const size_t n = history.size();
    if (n < 2 * kLoopWindow)
      return 0;
    const size_t windowStart = n - kLoopWindow;
    const size_t lo = windowStart > kLoopHistory ? windowStart - kLoopHistory : 0;
    const uint32_t first = history[windowStart];
    uint32_t count = 0;
    for (size_t s = lo; s < windowStart; ++s)
      if (history[s] == first &&
          std::equal(history.begin() + s, history.begin() + s + kLoopWindow, history.begin() + windowStart))
        ++count;
    return count;
  }
};

} // namespace justfit::model
