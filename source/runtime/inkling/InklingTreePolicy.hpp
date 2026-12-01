#pragma once

#include "inkling/InklingDFlash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <span>

namespace justfit::inkling {

// One lane's cost estimate. Seed it with the M5 narrow tree and wide verify
// receipts, then track the whole native round at each actual width. A price
// on a neighboring width is reused only within the same narrow/wide path.
struct InklingStepCosts {
  std::array<double, INKLING_TREE_MAX_ROWS + 1> observed{};

  double price(uint32_t rows, uint32_t position) const {
    constexpr std::array<double, INKLING_TREE_MAX_ROWS + 1> shape{
        0, .60, .69, .77, .85, .885, .92, .96, 1.0,
        1.27, 1.30, 1.34, 1.38, 1.42, 1.46, 1.50, 1.54};
    const double context = std::min(double(position) / 22466.0, 1.0);
    const double narrow = 47.0 + 5.53 * context;
    static const double measuredLongRatio = [] {
      const char *value = std::getenv("INKLING_DFLASH_WIDE_RATIO");
      const double ratio = value ? std::atof(value) : 0.0;
      return ratio >= 1.0 && ratio <= 2.0 ? ratio : 0.0;
    }();
    const double longRatio = rows == 16 && measuredLongRatio > 0.0 ? measuredLongRatio : 1.685;
    const double wideScale = rows > 8 ? (1.35 + (longRatio - 1.35) * context) / shape[16] : 1.0;
    if (observed[rows] > 0)
      return observed[rows];
    const uint32_t start = rows <= 8 ? 2 : 9, end = rows <= 8 ? 8 : 16;
    for (uint32_t distance = 1; distance <= end - start; ++distance) {
      if (rows >= start + distance && observed[rows - distance] > 0)
        return observed[rows - distance] * shape[rows] / shape[rows - distance];
      if (rows + distance <= end && observed[rows + distance] > 0)
        return observed[rows + distance] * shape[rows] / shape[rows + distance];
    }
    return narrow * shape[rows] * wideScale;
  }

  uint32_t choose(std::span<const float> gain, uint32_t position) const {
    double expected = 1.0, best = 0.0;
    uint32_t chosen = 2;
    for (uint32_t rows = 2; rows <= gain.size() + 1; ++rows) {
      expected += gain[rows - 2];
      const double rate = expected / price(rows, position);
      if (rate > best) {
        best = rate;
        chosen = rows;
      }
    }
    return chosen;
  }

  void observe(uint32_t rows, double milliseconds) {
    auto &prior = observed[rows];
    prior = prior > 0 ? .9 * prior + .1 * milliseconds : milliseconds;
  }
};

// Greedy B1 tree, using Splash 1.7.4's calibrated draft prior and lookup
// length/depth/agreement prior. The 16 candidate scores are normalized under
// the actual predecessor. Four draft children compete with the lookup child.
inline InklingDraftTree selectInklingTree(const InklingDFlash::TreeScores &lattice, uint32_t anchor,
                                         uint32_t depth, std::span<const uint32_t> lookup, uint32_t match,
                                         std::span<const uint32_t> stops, uint32_t position,
                                         const InklingStepCosts &costs, bool adaptive) {
  constexpr uint32_t Candidates = JUSTFIT_DRAFT_CANDIDATES;
  constexpr uint32_t Positions = JUSTFIT_DRAFT_PROPOSAL_TOKENS;
  constexpr std::array<float, Positions> intercept{0.f, -.35f, -.8f, -.75f, -.75f, -.85f, -.45f};
  constexpr float prior[6][6][4] = {
      {{0.966F, 0.214F, 0.125F, 0.648F}, {0.973F, 0.307F, 0.232F, 0.709F}, {0.980F, 0.516F, 0.559F, 0.787F},
       {0.979F, 0.652F, 0.732F, 0.830F}, {0.973F, 0.569F, 0.551F, 0.856F}, {0.979F, 0.634F, 0.617F, 0.911F}},
      {{0.975F, 0.249F, 0.153F, 0.749F}, {0.980F, 0.349F, 0.276F, 0.798F}, {0.985F, 0.564F, 0.614F, 0.857F},
       {0.984F, 0.694F, 0.775F, 0.888F}, {0.980F, 0.616F, 0.607F, 0.906F}, {0.984F, 0.678F, 0.670F, 0.943F}},
      {{0.981F, 0.307F, 0.163F, 0.812F}, {0.985F, 0.419F, 0.292F, 0.851F}, {0.989F, 0.634F, 0.633F, 0.897F},
       {0.988F, 0.753F, 0.789F, 0.920F}, {0.985F, 0.682F, 0.626F, 0.933F}, {0.989F, 0.738F, 0.688F, 0.960F}},
      {{0.987F, 0.327F, 0.220F, 0.867F}, {0.990F, 0.441F, 0.374F, 0.896F}, {0.992F, 0.655F, 0.714F, 0.929F},
       {0.992F, 0.770F, 0.844F, 0.946F}, {0.990F, 0.702F, 0.708F, 0.955F}, {0.992F, 0.756F, 0.761F, 0.973F}},
      {{0.995F, 0.648F, 0.439F, 0.935F}, {0.996F, 0.750F, 0.624F, 0.950F}, {0.997F, 0.878F, 0.874F, 0.967F},
       {0.997F, 0.927F, 0.937F, 0.975F}, {0.996F, 0.899F, 0.871F, 0.979F}, {0.997F, 0.921F, 0.898F, 0.988F}},
      {{0.999F, 0.955F, 0.859F, 0.993F}, {1.000F, 0.972F, 0.928F, 0.995F}, {1.000F, 0.988F, 0.982F, 0.997F},
       {1.000F, 0.993F, 0.992F, 0.997F}, {1.000F, 0.990F, 0.981F, 0.998F}, {1.000F, 0.993F, 0.986F, 0.999F}},
  };
  auto lookupRate = [&](uint32_t p) {
    const uint32_t begin = std::min(p, Positions) * Candidates;
    uint32_t agree = 3;
    if (p < Positions) {
      const auto *c = lattice.candidates + begin;
      const auto *found = std::find(c, c + Candidates, lookup[p]);
      agree = found == c ? 0 : found == c + Candidates ? 2 : 1;
    }
    const uint32_t bucket = std::min(uint32_t(std::bit_width(match)) - 2u, 5u);
    return prior[bucket][std::min(uint32_t(std::bit_width(p)), 5u)][agree];
  };

  struct Entry { float score; uint32_t serial, parent, p, pick; bool fromLookup; };
  struct Node { uint32_t token, parent, depth; bool onLookup; float score; };
  const auto lower = [](const Entry &a, const Entry &b) {
    return a.score < b.score || (a.score == b.score && a.serial > b.serial);
  };
  std::priority_queue<Entry, std::vector<Entry>, decltype(lower)> queue(lower);
  std::array<Node, INKLING_TREE_MAX_ROWS> nodes{};
  nodes[0] = {anchor, 0, 0, true, 1.f};
  uint32_t serial = 0, count = 1;
  const auto expand = [&](uint32_t parent, uint32_t p, uint32_t predecessor, float score) {
    std::array<float, Candidates> weight;
    std::array<uint32_t, Candidates> rank;
    std::iota(rank.begin(), rank.end(), 0u);
    float mx = -std::numeric_limits<float>::infinity();
    const uint32_t base = p * Candidates;
    const uint32_t conditional = (base + predecessor) * Candidates;
    for (uint32_t j = 0; j < Candidates; ++j) {
      const float x = lattice.unary[base+j] + lattice.edges[conditional+j];
      weight[j] = std::isfinite(x) ? kInklingDFlashSoftcap * std::tanh(x / kInklingDFlashSoftcap) : x;
      mx = std::max(mx, weight[j]);
    }
    if (!std::isfinite(mx))
      return;
    float total = 0;
    for (float &w : weight) {
      w = std::exp(w - mx);
      total += w;
    }
    std::partial_sort(rank.begin(), rank.begin() + 4, rank.end(), [&](uint32_t a, uint32_t b) {
      return weight[a] > weight[b] || (weight[a] == weight[b] && a < b);
    });
    const bool hasLookup = nodes[parent].onLookup && p < lookup.size();
    float reserved = hasLookup ? lookupRate(p) : 0.f, left = 1.f - reserved, bound = score;
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t pick = rank[i];
      if (weight[pick] <= 0)
        break;
      const bool joins = hasLookup && lookup[p] == lattice.candidates[base+pick];
      const float cap = joins ? left + reserved : left;
      const float q = std::clamp(weight[pick] / total, 1e-6f, 1.f - 1e-6f);
      const float z = .7f * std::log(q / (1.f - q)) + intercept[p];
      const float own = std::min(1.f / (1.f + std::exp(-z)), cap);
      left = std::max(0.f, joins ? cap - std::max(own, reserved) : left - own);
      if (joins)
        reserved = 0.f;
      bound = std::min(bound, score * own);
      queue.push({bound, serial++, parent, p, pick, false});
    }
  };

  depth = std::clamp(depth, 1u, INKLING_TREE_MAX_ROWS - 1u);
  expand(0, 0, 0, 1.f);
  if (!lookup.empty())
    queue.push({lookupRate(0), serial++, 0, 0, 0, true});
  while (count < depth + 1 && !queue.empty()) {
    const Entry entry = queue.top();
    queue.pop();
    const uint32_t token = entry.fromLookup ? lookup[entry.p] : lattice.candidates[entry.p*Candidates + entry.pick];
    if (std::find(stops.begin(), stops.end(), token) != stops.end())
      continue;
    uint32_t row = 1;
    while (row < count && !(nodes[row].parent == entry.parent && nodes[row].token == token))
      ++row;
    if (row == count) {
      nodes[count++] = {token, entry.parent, entry.p + 1,
                        nodes[entry.parent].onLookup && entry.p < lookup.size() && token == lookup[entry.p],
                        entry.score};
    }
    const uint32_t p = entry.p + 1;
    if (p >= depth)
      continue;
    if (!entry.fromLookup && p < Positions)
      expand(row, p, entry.pick, entry.score);
    else if (entry.fromLookup && p < lookup.size())
      queue.push({entry.score * lookupRate(p), serial++, row, p, 0, true});
  }

  InklingDraftTree result;
  if (count < 2)
    return result;
  std::array<float, INKLING_TREE_MAX_ROWS - 1> gain;
  for (uint32_t row = 1; row < count; ++row)
    gain[row-1] = nodes[row].score;
  const uint32_t chosen = adaptive ? costs.choose({gain.data(), count - 1}, position) : std::min(count, 8u);
  auto visit = [&](auto &&self, uint32_t node, uint32_t parent, uint32_t mask) -> void {
    const uint32_t r = static_cast<uint32_t>(result.tokens.size());
    result.verify.parent[r] = parent;
    result.verify.depth[r] = nodes[node].depth;
    result.verify.ancestors[r] = mask | (1u << r);
    result.tokens.push_back(nodes[node].token);
    for (uint32_t child = node + 1; child < chosen; ++child)
      if (nodes[child].parent == node)
        self(self, child, r, result.verify.ancestors[r]);
  };
  visit(visit, 0, 0, 0);
  result.verify.rows = static_cast<uint32_t>(result.tokens.size());
  return result;
}
} // namespace justfit::inkling
