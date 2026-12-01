#pragma once

#include "model/Model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace justfit::model::inkling_sampling {

struct Distribution {
  std::vector<uint32_t> tokens;
  std::vector<double> masses;

  double total() const { return std::accumulate(masses.begin(), masses.end(), 0.0); }

  double mass(uint32_t token) const {
    const auto it = std::find(tokens.begin(), tokens.end(), token);
    return it == tokens.end() ? 0.0 : masses[it - tokens.begin()];
  }
};

inline Distribution distribution(std::span<const float> logits, const SamplingParameters &policy,
                                 const std::map<uint32_t, uint32_t> &counts,
                                 std::span<const uint32_t> excluded = {},
                                 std::span<const uint32_t> ids = {}) {
  std::vector<float> scores(logits.begin(), logits.end());
  // Prompt tokens have a zero count until generated. Only repetition applies to them.
  for (const auto &[token, count] : counts) {
    if (token >= scores.size() || !std::isfinite(scores[token]))
      continue;
    float &score = scores[token];
    if (policy.repetitionPenalty != 1.0F)
      score = score > 0 ? score / policy.repetitionPenalty : score * policy.repetitionPenalty;
    if (count)
      score -= policy.presencePenalty + policy.frequencyPenalty * float(count);
    score = std::clamp(score, -std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
  }
  for (const uint32_t token : excluded)
    if (token < scores.size())
      scores[token] = -std::numeric_limits<float>::infinity();
  const auto best = std::max_element(scores.begin(), scores.end());
  if (best == scores.end() || !std::isfinite(*best))
    throw std::runtime_error("Inkling sampling has no admitted token");
  const auto id = [&](uint32_t i) { return ids.empty() ? i : ids[i]; };
  if (policy.temperature <= 0.0F)
    return {{id(uint32_t(best - scores.begin()))}, {1.0}};

  // Sampling.hpp:33–48: min-p of the heaviest, then top-k, then top-p.
  const double minimum = policy.minP > 0.0F ? std::log(double(policy.minP))
                                           : -std::numeric_limits<double>::infinity();
  std::vector<uint32_t> order;
  order.reserve(scores.size());
  for (uint32_t i = 0; i < scores.size(); ++i) {
    const float s = scores[i];
    if (std::isfinite(s) && double(s - *best) / policy.temperature >= minimum)
      order.push_back(i);
  }
  const size_t k = policy.topK ? std::min<size_t>(policy.topK, order.size()) : order.size();
  if (k < order.size() || policy.topP < 1.0F)
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
  Distribution result;
  result.tokens.reserve(k);
  result.masses.reserve(k);
  double total = 0.0;
  for (size_t i = 0; i < k; ++i) {
    result.tokens.push_back(id(order[i]));
    result.masses.push_back(std::exp(double(scores[order[i]] - *best) / policy.temperature));
    total += result.masses.back();
  }
  if (policy.topP < 1.0F) {
    double running = 0.0;
    for (size_t i = 0; i < k; ++i) {
      running += result.masses[i] / total;
      if (running >= policy.topP) {
        result.tokens.resize(i + 1);
        result.masses.resize(i + 1);
        break;
      }
    }
  }
  return result;
}

inline uint32_t draw(const Distribution &d, std::mt19937_64 &rng) {
  const double total = d.total();
  if (!(total > 0.0))
    throw std::logic_error("empty Inkling sampling distribution");
  double x = std::uniform_real_distribution<double>(0.0, total)(rng);
  uint32_t last = 0;
  for (size_t i = 0; i < d.tokens.size(); ++i) {
    if (!(d.masses[i] > 0.0))
      continue;
    last = d.tokens[i];
    x -= d.masses[i];
    if (x <= 0.0)
      return last;
  }
  return last;
}

// Qwen's accept_sampled_lane and target correction draw. A residual token
// can enter a different tree branch, which then takes ordinary target draws.
inline uint32_t correct(Distribution target, const Distribution &draft, uint32_t proposal,
                        std::mt19937_64 &rng) {
  const double qs = draft.total(), ps = target.total();
  const double q = draft.mass(proposal) / qs, p = target.mass(proposal) / ps;
  if (!(q > 0.0))
    throw std::logic_error("sampled Inkling proposal has zero probability");
  if (p >= q || std::uniform_real_distribution<double>(0.0, 1.0)(rng) * q < p)
    return proposal;
  for (size_t i = 0; i < target.tokens.size(); ++i)
    target.masses[i] = std::max(0.0, target.masses[i] / ps - draft.mass(target.tokens[i]) / qs);
  return draw(target, rng);
}

} // namespace justfit::model::inkling_sampling
