// Inkling's DFlash2 checkpoint uses the same draft operators as Qwen.
#pragma once

#include "metal/abi/Inkling.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

namespace justfit::inkling {

inline constexpr model::DFlashDraftLayout kInklingDFlashLayout{
    .layers = 5, .hiddenSize = 2304, .vocabularySize = 201024, .dynamicSize = 576,
    .qkvSize = 6144, .attentionSize = 4096, .intermediateSize = 6912,
    .attentionHeadDimension = 128, .rotaryTheta = 10000, .targetHiddenSize = 9216,
    .selectorRank = 256, .kvHeads = 8};
inline constexpr uint32_t kInklingDFlashMask = 200056;
inline constexpr float kInklingDFlashSoftcap = 30.0f;
inline constexpr std::array<uint32_t, 4> kInklingDFlashCaptureLayers{5, 23, 41, 48};

class InklingDFlash final {
public:
  InklingDFlash(metal::MetalBackend &backend, model::WeightImages &images,
                const std::filesystem::path &directory, const ops::Projection &head, uint32_t validTokens)
      : backend_(backend), operators_(backend.capabilities()), weights_(load(backend, images, directory)),
        draft_(weights_, backend, operators_, head.outputSize, validTokens, kInklingDFlashSoftcap), head_(head) {
    if (validTokens <= kInklingDFlashMask || validTokens > kInklingDFlashLayout.vocabularySize)
      throw std::invalid_argument("Inkling DFlash2 requires the original target vocabulary and mask token");
  }

  void allocate(uint32_t maxRows, uint32_t lanes = 1) {
    if (decode_.hidden[0])
      return;
    lanes_ = lanes;
    const auto &layout = kInklingDFlashLayout;
    const auto &linear = operators_.linear();
    uint32_t storageRows = kRows;
    ops::LinearScratchSize scratch{};
    uint64_t gate = 0;
    auto include = [&](const ops::Projection &projection, const ops::Projection *gateProjection = nullptr) {
      const auto plan = linear.decodePlan(projection, lanes,
          gateProjection ? ops::LinearEpilogue::GateUp : ops::LinearEpilogue::None, gateProjection);
      storageRows = std::max(storageRows, plan.storageRows());
      scratch.include(linear.decodeScratchSize(projection.shape()));
      gate = std::max(gate, plan.gateScratchBytes());
    };
    for (const auto &layer : weights_.layers) {
      include(layer.attentionDynamic);
      include(layer.qkvProjection);
      include(layer.outputProjection);
      include(layer.mlpDynamic);
      include(layer.upProjection, &layer.gateProjection);
      include(layer.downProjection);
    }
    include(head_);
    include(weights_.selectorProjection);
    decode_.linearScratch = {
        allocate(scratch.input, "input-table"), allocate(scratch.sums, "input-sums"),
        allocate(scratch.partials, "linear-partials"), allocate(scratch.counters, "linear-counters"),
        allocate(scratch.rotated, "linear-rotated"), allocate(scratch.a8Codes, "a8-codes"),
        allocate(scratch.a8Scale, "a8-scales"), allocate(scratch.a8Sums, "a8-sums")};
    auto rows = [&](uint32_t width, const char *label) { return allocate(2ull * storageRows * width, label); };
    for (auto &hidden : decode_.hidden)
      hidden = rows(layout.hiddenSize, "hidden");
    decode_.normalized = rows(layout.hiddenSize, "normalized");
    decode_.dynamic = rows(layout.dynamicStorageWidth(), "dynamic");
    decode_.residual = rows(layout.hiddenSize, "residual");
    decode_.projected = rows(layout.hiddenSize, "projected");
    decode_.intermediate = rows(layout.intermediateSize, "intermediate");
    decode_.finalHidden = rows(layout.hiddenSize, "final-hidden");
    const auto attention = operators_.draftAttention(layout.attentionShape(), lanes).workspace();
    decode_.convolved = allocate(std::max<uint64_t>(attention.convolutionBytes, 2ull * storageRows * layout.hiddenSize), "convolved");
    decode_.proposalQkv = allocate(std::max<uint64_t>(attention.qkvBytes, 2ull * storageRows * layout.qkvSize), "qkv");
    decode_.attention = allocate(attention.groupedQueriesBytes, "attention");
    decode_.queryKeys = allocate(attention.queryKeysBytes, "query-keys");
    decode_.queryValues = allocate(attention.queryValuesBytes, "query-values");
    decode_.gateScratch = allocate(gate, "gate");
    decode_.persistentKeys.resize(layout.layers);
    decode_.persistentValues.resize(layout.layers);

    selector_.logits = decode_.logits = allocate(4ull * storageRows * head_.outputSize, "logits");
    selector_.selectorHidden = decode_.selectorHidden = rows(layout.selectorRank, "selector-hidden");
    const auto selector = ops::DraftSelector::workspace(lanes * (kRows - 1));
    selector_.partialIds = allocate(selector.partialIdsBytes, "selector-partial-ids");
    selector_.partialValues = allocate(selector.partialValuesBytes, "selector-partial-values");
    selector_.candidates = allocate(selector.candidatesBytes, "selector-candidates");
    selector_.unary = allocate(selector.unaryBytes, "selector-unary");
    selector_.proposedTokens = allocate(uint64_t(lanes) * (kRows - 1) * sizeof(uint32_t), "proposal-tokens");
    // Metal binds these even when the greedy selector does not read them.
    selector_.uniforms = allocate(16, "unused-uniforms");
    selector_.proposalProbabilities = allocate(16, "unused-probabilities");

    const uint64_t prefillStorage = (std::max(maxRows, kRows) + 127) / 128 * 128;
    prefill_.capturedTargetHidden = allocate(2 * prefillStorage * layout.targetHiddenSize, "context-capture");
    prefill_.projectionSums = allocate(4 * prefillStorage * (layout.targetHiddenSize / 64), "context-sums");
    prefill_.projected = allocate(2 * prefillStorage * layout.hiddenSize, "context-projected");
    prefill_.hidden = allocate(2 * prefillStorage * layout.hiddenSize, "context-hidden");
    prefill_.contextKv = allocate(2 * prefillStorage * layout.contextKvSize(), "context-kv");
    prefill_.ropeCos = decode_.ropeCos = allocate(4 * prefillStorage * kPairs, "rope-cos");
    prefill_.ropeSin = decode_.ropeSin = allocate(4 * prefillStorage * kPairs, "rope-sin");
  }

  void append(metal::CommandGraph &graph, const metal::MetalBuffer &features,
              const metal::MetalBuffer &ring, uint32_t start, uint32_t count) {
    const uint32_t width = kInklingDFlashLayout.targetHiddenSize;
    const uint32_t storageRows = (count + 31) / 32 * 32;
    const InklingCastParams cast{count, storageRows, width, width, width};
    graph.add("inkling_to_bf16", {features, prefill_.capturedTargetHidden}, cast,
              {(uint64_t(storageRows) * width + 255) / 256});
    prepareRope(start, count);
    const auto views = ringLayers(ring);
    const model::DFlashPrefillSpan span{0, count, start, views};
    draft_.addContextPrefill(graph, prefill_, count, {&span, 1});
  }

  struct AppendSpan {
    metal::MetalBuffer features; // the lane's target feature rows (f32)
    metal::MetalBuffer ring;
    uint32_t start = 0, count = 0;
  };
  void appendMany(metal::CommandGraph &graph, const std::vector<AppendSpan> &in) {
    const uint32_t width = kInklingDFlashLayout.targetHiddenSize;
    uint32_t total = 0;
    for (const AppendSpan &a : in)
      total += a.count;
    std::vector<std::array<model::DFlashDraftRingLayer, kInklingDFlashLayout.layers>> rings;
    rings.reserve(in.size());
    std::vector<model::DFlashPrefillSpan> spans;
    uint32_t offset = 0;
    for (size_t i = 0; i < in.size(); ++i) {
      const AppendSpan &a = in[i];
      // the last span pads the whole batch to 32 rows (the projection reads whole tiles)
      const uint32_t storage = i + 1 == in.size() ? (total + 31) / 32 * 32 - offset : a.count;
      const InklingCastParams cast{a.count, storage, width, width, width};
      graph.add("inkling_to_bf16", {a.features, backend_.view(prefill_.capturedTargetHidden, uint64_t(offset) * width * 2,
                                                                uint64_t(storage) * width * 2)},
                cast, {(uint64_t(storage) * width + 255) / 256});
      prepareRopeAt(offset, a.start, a.count);
      rings.push_back(ringLayers(a.ring));
      spans.push_back({offset, a.count, a.start, rings.back()});
      offset += a.count;
    }
    draft_.addContextPrefill(graph, prefill_, total, spans);
  }
  void propose(metal::CommandGraph &graph, const metal::MetalBuffer &embedding,
               const metal::MetalBuffer &ring, uint32_t anchor, uint32_t position) {
    const uint32_t width = kInklingDFlashLayout.hiddenSize;
    const InklingCastParams cast{kRows, kRows, width, width, width};
    graph.add("inkling_to_bf16", {embedding, decode_.hidden[0]}, cast,
              {(uint64_t(kRows) * width + 255) / 256});
    prepareRope(position, kRows);
    const auto views = ringLayers(ring);
    auto buffers = decode_;
    for (uint32_t layer = 0; layer < views.size(); ++layer) {
      // The Metal kernel has fixed argument slots and dispatches only lane zero.
      buffers.persistentKeys[layer].fill(views[layer].keys);
      buffers.persistentValues[layer].fill(views[layer].values);
    }
    draft_.addDecode(graph, std::move(buffers), head_, {&position, 1});
    const ops::SamplingPolicy greedy{};
    draft_.addSelection(graph, selector_, {&anchor, 1}, {&greedy, 1});
  }

  // G1 (v9): several lanes' drafts in one command (embedding: kRows rows per lane, lane-major).
  void proposeMany(metal::CommandGraph &graph, const metal::MetalBuffer &embedding,
                   std::span<const metal::MetalBuffer> rings, std::span<const uint32_t> anchors,
                   std::span<const uint32_t> positions) {
    const uint32_t lanes = static_cast<uint32_t>(anchors.size());
    if (!lanes || lanes > lanes_ || rings.size() != lanes || positions.size() != lanes)
      throw std::invalid_argument("inkling DFlash2 multi-lane draft exceeds its arenas");
    const uint32_t width = kInklingDFlashLayout.hiddenSize, rows = lanes * kRows;
    const InklingCastParams cast{rows, rows, width, width, width};
    graph.add("inkling_to_bf16", {embedding, decode_.hidden[0]}, cast, {(uint64_t(rows) * width + 255) / 256});
    for (uint32_t l = 0; l < lanes; ++l)
      prepareRopeAt(l * kRows, positions[l], kRows);
    auto buffers = decode_;
    for (uint32_t l = 0; l < lanes; ++l) {
      const auto views = ringLayers(rings[l]);
      for (uint32_t layer = 0; layer < views.size(); ++layer) {
        if (!l) {
          buffers.persistentKeys[layer].fill(views[layer].keys);
          buffers.persistentValues[layer].fill(views[layer].values);
        }
        buffers.persistentKeys[layer][l] = views[layer].keys;
        buffers.persistentValues[layer][l] = views[layer].values;
      }
    }
    draft_.addDecode(graph, std::move(buffers), head_, positions);
    const std::vector<ops::SamplingPolicy> greedy(lanes);
    draft_.addSelection(graph, selector_, anchors, greedy);
  }
  [[nodiscard]] uint32_t lanes() const noexcept { return lanes_; }
  // after proposeMany over `lanes` lanes: lane l's proposals and tree scores (owned copies)
  struct LaneScores {
    std::array<uint32_t, model::ExecutionLimits::draftQueryRows - 1> proposals{};
    std::vector<uint32_t> candidates;
    std::vector<float> unary, edges;
  };
  [[nodiscard]] LaneScores laneScores(uint32_t l, uint32_t lanes) const {
    constexpr uint64_t P = kRows - 1, C = JUSTFIT_DRAFT_CANDIDATES;
    LaneScores s;
    std::memcpy(s.proposals.data(), static_cast<const uint32_t *>(selector_.proposedTokens.contents()) + l * P,
                sizeof(s.proposals));
    const auto *cand = static_cast<const uint32_t *>(selector_.candidates.contents()) + l * P * C;
    const auto *un = static_cast<const float *>(selector_.unary.contents()) + l * P * C;
    const auto *values = static_cast<const float *>(selector_.partialValues.contents());
    const float *edges = values + uint64_t(lanes) * P * JUSTFIT_DRAFT_SAMPLING_SHARDS * C + l * P * C * C;
    s.candidates.assign(cand, cand + P * C);
    s.unary.assign(un, un + P * C);
    s.edges.assign(edges, edges + P * C * C);
    return s;
  }
  [[nodiscard]] std::array<uint32_t, model::ExecutionLimits::draftQueryRows - 1> proposals() const {
    std::array<uint32_t, kRows - 1> result{};
    std::memcpy(result.data(), selector_.proposedTokens.contents(), sizeof(result));
    return result;
  }

  [[nodiscard]] uint64_t arenaBytes() const noexcept { return arenaBytes_; }

  // After propose: the selector's 16 candidates of each of the 7 proposal
  // positions, their unary scores, and each position's 16 x 16 edge table
  // (predecessor candidate k to candidate j; position 0's predecessor is the
  // anchor, row 0), as draft_select_edges left them.
  struct TreeScores {
    const uint32_t *candidates;
    const float *unary;
    const float *edges;
  };
  [[nodiscard]] TreeScores treeScores() const {
    constexpr uint64_t positions = kRows - 1;
    const auto *values = static_cast<const float *>(selector_.partialValues.contents());
    return {static_cast<const uint32_t *>(selector_.candidates.contents()),
            static_cast<const float *>(selector_.unary.contents()),
            values + positions * JUSTFIT_DRAFT_SAMPLING_SHARDS * JUSTFIT_DRAFT_CANDIDATES};
  }

private:
  static constexpr uint32_t kRows = model::ExecutionLimits::draftQueryRows;
  static constexpr uint32_t kPairs = kInklingDFlashLayout.attentionHeadDimension / 2;

  static model::DFlashDraftWeights load(metal::MetalBackend &backend, model::WeightImages &images,
                                       const std::filesystem::path &directory) {
    model::DraftCheckpointLoader loader(images, directory, kInklingDFlashLayout);
    return model::loadDFlashDraftWeights(backend, std::ref(loader), kInklingDFlashLayout);
  }

  metal::MetalBuffer allocate(uint64_t bytes, const char *label) {
    auto buffer = backend_.allocateBuffer(std::max<uint64_t>(16, bytes), metal::BufferStorage::Shared,
                                          std::string("inkling-dflash-") + label);
    arenaBytes_ += buffer.allocatedBytes();
    return buffer;
  }

  [[nodiscard]] auto ringLayers(const metal::MetalBuffer &ring) const
      -> std::array<model::DFlashDraftRingLayer, kInklingDFlashLayout.layers> {
    std::array<model::DFlashDraftRingLayer, kInklingDFlashLayout.layers> layers;
    const uint64_t bytes = kInklingDFlashLayout.stateLayout().tensorBytes();
    for (uint32_t layer = 0; layer < layers.size(); ++layer) {
      layers[layer].keys = backend_.view(ring, 2 * layer * bytes, bytes);
      layers[layer].values = backend_.view(ring, (2 * layer + 1) * bytes, bytes);
    }
    return layers;
  }

  void prepareRope(uint32_t start, uint32_t rows) {
    auto *cosine = static_cast<float *>(prefill_.ropeCos.contents());
    auto *sine = static_cast<float *>(prefill_.ropeSin.contents());
    for (uint32_t pair = 0; pair < kPairs; ++pair) {
      const float inverse = std::pow(kInklingDFlashLayout.rotaryTheta, -float(pair) / kPairs);
      for (uint32_t row = 0; row < rows; ++row) {
        const float angle = float(start + row) * inverse;
        cosine[row * kPairs + pair] = std::cos(angle);
        sine[row * kPairs + pair] = std::sin(angle);
      }
    }
  }

  void prepareRopeAt(uint32_t rowOffset, uint32_t start, uint32_t rows) {
    auto *cosine = static_cast<float *>(prefill_.ropeCos.contents()) + uint64_t(rowOffset) * kPairs;
    auto *sine = static_cast<float *>(prefill_.ropeSin.contents()) + uint64_t(rowOffset) * kPairs;
    for (uint32_t pair = 0; pair < kPairs; ++pair) {
      const float inverse = std::pow(kInklingDFlashLayout.rotaryTheta, -float(pair) / kPairs);
      for (uint32_t row = 0; row < rows; ++row) {
        const float angle = float(start + row) * inverse;
        cosine[row * kPairs + pair] = std::cos(angle);
        sine[row * kPairs + pair] = std::sin(angle);
      }
    }
  }
  uint32_t lanes_ = 1;
  metal::MetalBackend &backend_;
  ops::ExecutionPlans operators_;
  model::DFlashDraftWeights weights_;
  model::DFlashDraft draft_;
  const ops::Projection &head_;
  model::DFlashDecodeBuffers decode_{};
  model::DFlashPrefillBuffers prefill_{};
  ops::DraftSelectorBuffers selector_{};
  uint64_t arenaBytes_ = 0;
};

// One lane's draft tree from the selector's scores (the Qwen runtime's
// buildDraftTree with Inkling's softcap): a candidate j at position p after
// predecessor k scores cap(unary[p][j] + edges[p][k][j]), cap the softcap of
// the draft's head (30) as draft_select_dflash applies it; nodes are taken best
// first by path log-probability (each node's children by a log-softmax over
// its 16 candidates) until `rows` rows, then laid out in DFS preorder with
// children best first, so the leftmost path is the greedy chain while it lasts.
struct InklingDraftTree {
  InklingTreeVerify verify{};
  std::vector<uint32_t> tokens;
};
// Checks (INKLING_TREE_SHAPE): `chainOnly` keeps the greedy chain alone (the
// chain verify's rows as a tree); `reverse` lays children out worst first (the
// same nodes, so the same per-node results, with the accepted path's rows
// moved).
inline InklingDraftTree buildInklingDraftTree(const InklingDFlash::TreeScores &s, uint32_t anchor, uint32_t rows,
                                              float softcap, bool chainOnly = false, bool reverse = false) {
  constexpr uint32_t C = JUSTFIT_DRAFT_CANDIDATES, P = JUSTFIT_DRAFT_PROPOSAL_TOKENS;
  rows = std::clamp<uint32_t>(rows, 2, INKLING_TREE_MAX_ROWS);
  struct Node { uint32_t token, depth, pick; int parent; double logp; std::vector<uint32_t> children; };
  struct Item { double logp; uint32_t position, pick, parent; };
  const auto worse = [](const Item &a, const Item &b) { return a.logp < b.logp || (a.logp == b.logp && a.pick > b.pick); };
  std::priority_queue<Item, std::vector<Item>, decltype(worse)> heap(worse);
  std::vector<Node> nodes{{anchor, 0, 0, -1, 0.0, {}}};
  const auto score = [&](uint32_t position, uint32_t predecessor, uint32_t j) {
    const double raw = double(s.unary[position * C + j]) + double(s.edges[(position * C + predecessor) * C + j]);
    return softcap > 0 ? double(softcap) * std::tanh(raw / softcap) : raw;
  };
  const auto expand = [&](uint32_t parent, uint32_t position, uint32_t predecessor, double base) {
    std::array<double, C> v{};
    double top = -std::numeric_limits<double>::infinity();
    for (uint32_t j = 0; j < C; ++j)
      top = std::max(top, v[j] = score(position, predecessor, j));
    double total = 0;
    for (uint32_t j = 0; j < C; ++j)
      total += std::exp(v[j] - top);
    const double normalizer = top + std::log(total);
    for (uint32_t j = 0; j < C; ++j)
      heap.push({base + v[j] - normalizer, position, j, parent});
  };
  if (chainOnly) {
    uint32_t predecessor = 0;
    for (uint32_t position = 0; position < P && nodes.size() < rows; ++position) {
      uint32_t best = 0;
      for (uint32_t j = 1; j < C; ++j)
        if (score(position, predecessor, j) > score(position, predecessor, best))
          best = j;
      const auto index = static_cast<uint32_t>(nodes.size());
      nodes.push_back({s.candidates[position * C + best], position + 1, best, int(index - 1), 0.0, {}});
      nodes[index - 1].children.push_back(index);
      predecessor = best;
    }
  } else {
    expand(0, 0, 0, 0.0);
  }
  while (!chainOnly && nodes.size() < rows && !heap.empty()) {
    const Item item = heap.top();
    heap.pop();
    const auto index = static_cast<uint32_t>(nodes.size());
    nodes.push_back({s.candidates[item.position * C + item.pick], item.position + 1, item.pick, int(item.parent), item.logp, {}});
    nodes[item.parent].children.push_back(index);
    if (item.position + 1 < P)
      expand(index, item.position + 1, item.pick, item.logp);
  }
  InklingDraftTree tree;
  tree.verify.rows = static_cast<uint32_t>(nodes.size());
  uint32_t next = 0;
  std::function<void(uint32_t, uint32_t, uint32_t)> visit = [&](uint32_t node, uint32_t parentRow, uint32_t ancestors) {
    const uint32_t row = next++;
    tree.verify.parent[row] = parentRow;
    tree.verify.depth[row] = nodes[node].depth;
    tree.verify.ancestors[row] = ancestors | (1u << row);
    tree.tokens.push_back(nodes[node].token);
    auto children = nodes[node].children;
    std::sort(children.begin(), children.end(), [&](uint32_t a, uint32_t b) {
      return nodes[a].logp > nodes[b].logp || (nodes[a].logp == nodes[b].logp && nodes[a].pick < nodes[b].pick);
    });
    if (reverse)
      std::reverse(children.begin(), children.end());
    for (uint32_t child : children)
      visit(child, row, ancestors | (1u << row));
  };
  visit(0, 0, 0);
  return tree;
}

} // namespace justfit::inkling
