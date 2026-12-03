// 2.8.1 thinking-loop detection (ThinkingBudgetState). Build: c++ -std=c++20 -I runtime tests/thinking_loop_test.cpp
#include "model/ThinkingBudget.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using justfit::model::ThinkingBudgetState;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
constexpr uint32_t END = 7;
// Feeds `stream` in rounds of `round` tokens; returns the generated count at which the end token was forced (0: never).
static uint32_t run(ThinkingBudgetState s, const std::vector<uint32_t> &stream, uint32_t round) {
  uint32_t generated = 0;
  for (size_t at = 0; at < stream.size(); at += round) {
    const size_t n = std::min<size_t>(round, stream.size() - at);
    generated += uint32_t(n);
    const std::span<const uint32_t> committed(stream.data() + at, n);
    const uint32_t anchor = s.nextAnchor(committed, generated, /*sampled*/ 99);
    if (anchor == END) {
      CHECK(s.maximumRetained(generated, 1000, 8) == 1); // only the forced close enters next
      return generated;
    }
  }
  return 0;
}
static std::vector<uint32_t> randomText(size_t n, uint32_t seed) {
  std::mt19937 r(seed); std::uniform_int_distribution<uint32_t> d(100, 50000);
  std::vector<uint32_t> v(n); for (auto &x : v) x = d(r); return v;
}
int main() {
  const auto loop = [] {
    auto pre = randomText(1500, 1), line = randomText(20, 2), out = pre;
    for (int i = 0; i < 400; ++i) out.insert(out.end(), line.begin(), line.end());
    return out;
  }();
  // a loop in thinking is cut like an expired budget, with or without a budget, for any round size
  for (uint32_t round : {1u, 3u, 8u, 16u}) {
    const uint32_t at = run({.budget = 0, .endToken = END, .closed = false, .loop = true}, loop, round);
    CHECK(at > 1500 && at < 1500 + 20 * 40);
    CHECK(run({.budget = 30000, .endToken = END, .closed = false, .loop = true}, loop, round) == at);
  }
  // off: no flag, no detection (the budget alone still applies)
  CHECK(run({.budget = 0, .endToken = 0, .closed = false, .loop = false}, loop, 8) == 0);
  CHECK(run({.budget = 2000, .endToken = END, .closed = false, .loop = false}, loop, 8) == 2000);
  // normal text, and a passage repeated 5 times (the normal-thinking maximum): no trigger
  CHECK(run({.budget = 0, .endToken = END, .closed = false, .loop = true}, randomText(20000, 3), 8) == 0);
  {
    auto t = randomText(3000, 4), para = randomText(200, 5);
    for (int i = 0; i < 6; ++i) { t.insert(t.end(), para.begin(), para.end()); auto f = randomText(300, 10 + i); t.insert(t.end(), f.begin(), f.end()); }
    CHECK(run({.budget = 0, .endToken = END, .closed = false, .loop = true}, t, 8) == 0);
  }
  // after thinking closed (the end token was committed), a loop in the answer is not touched
  {
    auto t = randomText(500, 6); t.push_back(END); t.insert(t.end(), loop.begin(), loop.end());
    CHECK(run({.budget = 0, .endToken = END, .closed = false, .loop = true}, t, 8) == 0);
  }
  std::puts("thinking_loop_test: ok");
}
