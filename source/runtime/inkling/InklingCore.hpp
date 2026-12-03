// Inkling 2 (inkling2_loop) forward pass on the engine: GGUF weights repacked for
// ops::Linear and the grouped expert kernels, the Inkling-specific kernels in
// kernels/shared/inkling.metal, KV in the engine's paged storage (BFloat16).
#pragma once
#include "inkling/InklingDFlash.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Inkling.h"
#include "ops/PageStorage.hpp"
#include "model/GgufFile.hpp"
#include "model/WeightSource.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <filesystem>
#include "model/GgufImageLayout.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufRepack.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <span>
#include <thread>
#include <tuple>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace justfit::inkling {

// Rows one forward pass takes; longer prefill chunks run in parts.
inline constexpr uint32_t kInklingPrefillRows = 512;
// The largest INKLING_PREFILL_ROWS (the sliding-window ring and every
// per-row arena follow the row limit).
inline constexpr uint32_t kInklingMaxPrefillRows = 2048;
// Rows per prefill forward (activation heap and MoE arenas are sized for it):
// INKLING_PREFILL_ROWS, 32..512 in steps of 32.
inline uint32_t inklingPrefillRows() {
  static const uint32_t v = [] {
    const char *e = std::getenv("INKLING_PREFILL_ROWS");
    const uint32_t n = e ? uint32_t(std::atoi(e)) : kInklingPrefillRows;
    return std::clamp<uint32_t>(n / 32 * 32, 32, kInklingMaxPrefillRows);
  }();
  return v;
}


using justfit::metal::BufferStorage;
using justfit::metal::CommandGraph;
using justfit::metal::DispatchSize;
using justfit::metal::MetalBackend;
using justfit::metal::MetalBuffer;
namespace jm = justfit::model;

struct Tensor {
  MetalBuffer buffer;
  MetalBuffer exactBf16{};
  uint32_t type = 0;
  std::vector<uint64_t> dims;
};

inline uint64_t blockBytes(uint32_t type, uint64_t elements) {
  switch (type) {
  case INKLING_FMT_F32: return elements * 4;
  case INKLING_FMT_Q8_0: return elements / 32 * 34;
  case INKLING_FMT_IQ4_NL: return elements / 32 * 18;
  }
  throw std::runtime_error("unsupported weight type " + std::to_string(type));
}

struct Config {
  uint32_t layers = 0, width = 0, heads = 0, kvHeads = 0, headDim = 0;
  uint32_t experts = 0, topK = 0, ff = 0, relDim = 0, relExtent = 0, window = 0;
  uint32_t taps = 0, block = 0, coreStart = 0, coreEnd = 0, passes = 0;
  uint32_t vocab = 0, vocabUnpadded = 0, logFloor = 0;
  float eps = 0, qkClip = 0, relClip = 0, logAlpha = 0, softcap = 0;
  float weightScale = 0, situBeta = 0, situLinearBeta = 0;
  std::vector<bool> swa;
  uint32_t bos = 0;
  bool addBos = false;
  std::vector<uint32_t> stops;
};

// A bump allocator over one shared buffer; offsets in floats.
class Heap {
public:
  Heap(MetalBackend &backend, uint64_t floats)
      : backend_(backend),
        buffer_(backend.allocateBuffer(floats * 4, BufferStorage::Shared,
                                       "inkling-heap")),
        capacity_(floats) {}
  // analysis (liveness audit): every allocation with the clock (dispatches added so far) when it was made
  struct AllocRecord { uint64_t at, floats, clock; };
  std::vector<AllocRecord> *allocLog = nullptr;
  std::function<uint64_t()> clock;
  const std::vector<std::pair<uint64_t, uint64_t>> *placements = nullptr;
  size_t placementIndex = 0;
  uint64_t alloc(uint64_t floats) {
    if (placements) {
      const uint64_t aligned = (floats + 63) / 64 * 64;
      if (placementIndex >= placements->size())
        throw std::logic_error("inkling heap plan: too many allocations");
      const auto [size, offset] = (*placements)[placementIndex++];
      if (aligned != size || offset + size > capacity_)
        throw std::logic_error("inkling heap plan: allocation violates planned span");
      high_ = std::max(high_, offset + size);
      return offset;
    }
    const uint64_t at = top_;
    if (allocLog)
      allocLog->push_back({at, (floats + 63) / 64 * 64, clock ? clock() : 0});
    top_ += (floats + 63) / 64 * 64;
    if (top_ > capacity_)
      throw std::runtime_error("inkling heap exhausted");
    high_ = std::max(high_, top_);
    return at;
  }
  [[nodiscard]] uint64_t mark() const noexcept { return top_; }
  // The largest end any allocation reached (floats), and the capacity.
  [[nodiscard]] uint64_t highWater() const noexcept { return high_; }
  // analysis: restart the high water (a graph's own absolute peak: a forward
  // resets to 0, logits allocate above the forward's end)
  void restartHighWater() noexcept { high_ = 0; }
  [[nodiscard]] uint64_t capacity() const noexcept { return capacity_; }
  void reset(uint64_t mark) noexcept { top_ = mark; }
  [[nodiscard]] MetalBuffer view(uint64_t offset, uint64_t floats) const {
    return backend_.view(buffer_, offset * 4, std::max<uint64_t>(floats, 1) * 4);
  }
  [[nodiscard]] const MetalBuffer &buffer() const noexcept { return buffer_; }
  [[nodiscard]] float *data() const {
    return static_cast<float *>(buffer_.contents());
  }

private:
  MetalBackend &backend_;
  MetalBuffer buffer_;
  uint64_t capacity_;
  uint64_t top_ = 0;
  uint64_t high_ = 0;
};

// A row-major [rows][cols] f32 region of the heap; `stride` floats per row.
struct Act {
  uint64_t offset = 0;
  uint32_t cols = 0;
  uint32_t stride = 0;
};

class InklingCore {
public:
  // A DSpark or DFlash2 checkpoint, or an empty directory for target-only.
  InklingCore(MetalBackend &backend, const std::string &gguf, uint32_t maxRows, std::filesystem::path draft = {},
              jm::WeightImages *draftImages = nullptr)
      : backend_(backend), source_(gguf), file_(source_), maxRows_(maxRows), draftDir_(std::move(draft)) {
    readConfig();
    loadWeights(draftImages);
    // the window, one forward pass of rows and a page of slack on each side
    ringPages_ = std::max<uint32_t>(kMinRingPages, (cfg_.window + maxRows_ + 2 * justfit::kv::kPageTokens +
                                                    justfit::kv::kPageTokens - 1) / justfit::kv::kPageTokens);
    visits_ = cfg_.layers + (cfg_.passes - 1) * (cfg_.coreEnd - cfg_.coreStart);
    // Full-attention visits keep their history in the engine's pages (one
    // page layer each); sliding-window visits in a per-lane ring.
    for (uint32_t v = 0; v < visits_; ++v) {
      const uint32_t phys = v < cfg_.layers ? v : cfg_.coreStart + (v - cfg_.layers) % (cfg_.coreEnd - cfg_.coreStart);
      const bool swa = cfg_.swa[phys];
      visitSwa_.push_back(swa);
      visitKvLayer_.push_back(swa ? swaVisits_++ : globalVisits_++);
    }
    const uint64_t rowFloats = uint64_t(maxRows_);
    // hidden slots (about 60 per forward) + per-visit scratch. The MoE pairs
    // (gate/up, activation and down rows of every routed pair) are heap rows
    // only on the fallback path without expert slabs; with slabs (the engine
    // path) groupedMoe keeps them in its own buffers (moeIn/Gu/Act/Out), so
    // the heap does not reserve them. INKLING_HEAP_FULL=1 keeps the old size.
    static const bool fullHeap = std::getenv("INKLING_HEAP_FULL") != nullptr;
    const bool fallbackMoe = experts_.empty() || fullHeap;
    const uint64_t heapFloats =
        rowFloats * cfg_.width * 56 +                          // hidden slots
        (fallbackMoe ? rowFloats * cfg_.topK * (2ull * cfg_.ff + cfg_.ff + cfg_.width) : 0) + // MoE pairs
        rowFloats * (cfg_.heads * cfg_.headDim * 4ull + cfg_.width * 48ull);
    heap_.emplace(backend_, heapFloats);
    dummy_ = backend_.allocateBuffer(256, BufferStorage::Shared, "inkling-dummy");
    tokens_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4, BufferStorage::Shared, "inkling-tokens");
    tau_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4, BufferStorage::Shared, "inkling-tau");
    treeBuf_ = backend_.allocateBuffer(sizeof(InklingTreeVerify), BufferStorage::Shared, "inkling-tree");
    ids_ = backend_.allocateBuffer(uint64_t(maxRows_) * cfg_.topK * 4, BufferStorage::Shared, "inkling-ids");
    routeW_ = backend_.allocateBuffer(uint64_t(maxRows_) * cfg_.topK * 4, BufferStorage::Shared, "inkling-route");
    std::fprintf(stderr, "inkling: %u visits, heap %.2f GiB\n", visits_, double(heapFloats) * 4 / (1 << 30));
  }

  [[nodiscard]] const Config &config() const noexcept { return cfg_; }
  // INKLING_HEAP_HWM=1: print each new activation-heap high water (the
  // largest allocation end) with the rows of the graph that reached it.
  void noteHeap(const char *what) {
    static const bool on = std::getenv("INKLING_HEAP_HWM") != nullptr;
    if (!on || !heap_ || heap_->highWater() <= heapReported_)
      return;
    heapReported_ = heap_->highWater();
    std::fprintf(stderr, "inkling heap high water %.1f MiB of %.1f MiB (%s, %u rows)\n", double(heapReported_) * 4 / (1 << 20),
                 double(heap_->capacity()) * 4 / (1 << 20), what, rows_);
  }
  [[nodiscard]] uint64_t heapHighWaterBytes() const noexcept { return heap_ ? heap_->highWater() * 4 : 0; }
  // analysis (probe heapsweep): per-graph peaks
  void restartHeapHighWater() noexcept {
    if (heap_)
      heap_->restartHighWater();
  }

  // One sequence's recurrent state: the convolution histories of every visit
  // (k, v, attention output, FFN output). Its KV lives in the engine's pages.
  struct Lane {
    std::vector<std::array<MetalBuffer, 4>> history;
    // The sliding-window visits' KV: ringPages() pages per visit, logical
    // page L in ring page L % ringPages(); `ringTable` maps every logical page.
    MetalBuffer ring, ringTable;
    justfit::kv::Format format = justfit::kv::Format::BFloat16;
    // DSpark: the target features of the last committed token
    MetalBuffer lastFeat, dflashRing;
    // Bytes of each convolution buffer's history ([channels][taps - 1] f32);
    // the rest of the buffer is a verify round's window, rewritten by every
    // verify before it is read, so a lane state keeps the history alone.
    std::array<uint64_t, 4> historyBytes{};
    // GPU addresses of `history` ([visit][kind]) for inkling_conv_commit_all
    MetalBuffer historyAddresses;
  };
  [[nodiscard]] bool hasDraft() const noexcept { return drafter_; }
  [[nodiscard]] bool usesDFlash() const noexcept { return dflash_.has_value(); }
  // Bytes released after loading (F32 originals, arenas served from the heap), kept by the planner as a reserve.
  [[nodiscard]] uint64_t releasedBytes() const noexcept { return releasedF32Bytes_ + releasedArenaBytes_; }
  // After draft(): the DFlash2 selector scores a draft tree is built from.
  [[nodiscard]] InklingDFlash::TreeScores dflashTreeScores() const { return dflash_->treeScores(); }
  // Verify rows of a DSpark round: the anchor and the proposals.
  static constexpr uint32_t kDraftRows = 8;
  static constexpr uint32_t kMaxSplits = 128; // key-range partitions of split attention
  // Ring pages per sliding-window visit: the window plus one forward pass of
  // rows, with a page of slack on each side; at least 64 (512 rows: 64, 1024
  // rows: 66). The ring is part of a lane's state, so its length follows.
  static constexpr uint32_t kSwaWindowTokens = 1024, kMinRingPages = 64;
  static_assert(kMinRingPages * justfit::kv::kPageTokens >= kSwaWindowTokens + kInklingPrefillRows + 2 * justfit::kv::kPageTokens);
  [[nodiscard]] uint32_t ringPages() const noexcept { return ringPages_; }
  [[nodiscard]] uint64_t ringBytes(justfit::kv::Format format) const noexcept {
    const justfit::kv::Layout l{1, cfg_.kvHeads, cfg_.headDim, format};
    return uint64_t(ringLayers()) * ringPages_ * l.bytesPerLayerPage();
  }
  [[nodiscard]] MetalBuffer allocatePageTable(uint32_t entries, std::string_view label) {
    return backend_.allocateBuffer(uint64_t(entries) * sizeof(JustFitKvPage), BufferStorage::Shared, label);
  }

  [[nodiscard]] Lane newLane(justfit::kv::Format format = justfit::kv::Format::BFloat16, uint32_t maxPages = 8192) {
    Lane lane;
    lane.format = format;
    if (swaVisits_) {
      lane.ring = backend_.allocateBuffer(ringBytes(format), BufferStorage::Shared, "inkling-swa-ring");
      lane.ringTable = allocatePageTable(maxPages, "inkling-swa-table");
      auto *entries = static_cast<JustFitKvPage *>(lane.ringTable.contents());
      if (lane.ring.gpuAddress() & JUSTFIT_KV_PAGE_INDEX_MASK)
        throw std::logic_error("ring buffer is not aligned for page entries");
      for (uint32_t i = 0; i < maxPages; ++i)
        entries[i] = justfit_kv_page_entry(lane.ring.gpuAddress(), i % ringPages_);
    }
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim;
    const uint32_t widths[4] = {kvw, kvw, cfg_.width, cfg_.width};
    for (int c = 0; c < 4; ++c)
      lane.historyBytes[c] = uint64_t(widths[c]) * (cfg_.taps - 1) * 4;
    for (uint32_t v = 0; v < visits_; ++v) {
      std::array<MetalBuffer, 4> h;
      for (int c = 0; c < 4; ++c)
        h[c] = backend_.allocateBuffer(uint64_t(widths[c]) * (cfg_.taps - 1 + windowStride()) * 4,
                                       BufferStorage::Shared, "inkling-conv");
      lane.history.push_back(h);
    }
    lane.historyAddresses = backend_.allocateBuffer(std::max<uint64_t>(uint64_t(visits_) * 4 * 8, 16), BufferStorage::Shared,
                                                    "inkling-conv-addresses");
    {
      auto *a = static_cast<uint64_t *>(lane.historyAddresses.contents());
      for (uint32_t v = 0; v < visits_; ++v)
        for (int c = 0; c < 4; ++c)
          a[v * 4 + c] = lane.history[v][c].gpuAddress();
    }
    if (usesDFlash()) {
      lane.dflashRing = backend_.allocateBuffer(kInklingDFlashLayout.stateLayout().ringBytes(),
                                                BufferStorage::Shared, "inkling-dflash-ring");
    } else if (drafter_) {
      lane.lastFeat = backend_.allocateBuffer(uint64_t(4) * cfg_.width * 4, BufferStorage::Shared, "dspark-last");
    }
    resetLane(lane);
    return lane;
  }
  static uint64_t laneAllocatedBytes(const Lane &lane) noexcept {
    uint64_t bytes = lane.ring.allocatedBytes() + lane.ringTable.allocatedBytes() +
                     lane.historyAddresses.allocatedBytes() + lane.lastFeat.allocatedBytes() +
                     lane.dflashRing.allocatedBytes();
    for (const auto &visit : lane.history)
      for (const auto &buffer : visit)
        bytes += buffer.allocatedBytes();
    return bytes;
  }
  // A lane's state as bytes (StateTrans): every convolution history (not
  // its verify window), the sliding-window rings (target and draft) and the
  // last features. The full-attention KV stays in the engine's pages.
  static uint64_t laneStateBytes(const Lane &lane) {
    uint64_t n = lane.ring.sizeBytes() + lane.lastFeat.sizeBytes() + lane.dflashRing.sizeBytes();
    for (size_t v = 0; v < lane.history.size(); ++v)
      for (int c = 0; c < 4; ++c)
        n += lane.historyBytes[c];
    return n;
  }
  static void saveLane(const Lane &lane, std::byte *out) {
    auto put = [&](const MetalBuffer &b) {
      if (b) {
        std::memcpy(out, b.contents(), b.sizeBytes());
        out += b.sizeBytes();
      }
    };
    for (const auto &h : lane.history)
      for (int c = 0; c < 4; ++c) {
        std::memcpy(out, h[c].contents(), lane.historyBytes[c]);
        out += lane.historyBytes[c];
      }
    put(lane.ring);
    put(lane.lastFeat);
    put(lane.dflashRing);
  }
  static void loadLane(Lane &lane, const std::byte *in) {
    auto get = [&](const MetalBuffer &b) {
      if (b) {
        std::memcpy(b.contents(), in, b.sizeBytes());
        in += b.sizeBytes();
      }
    };
    for (auto &h : lane.history)
      for (int c = 0; c < 4; ++c) {
        std::memcpy(h[c].contents(), in, lane.historyBytes[c]);
        in += lane.historyBytes[c];
      }
    get(lane.ring);
    get(lane.lastFeat);
    get(lane.dflashRing);
  }
  static void resetLane(Lane &lane) {
    for (auto &h : lane.history)
      for (auto &b : h)
        std::memset(b.contents(), 0, b.sizeBytes());
  }
  // A lane state's bytes (laneStateBytes before a lane exists).
  [[nodiscard]] uint64_t laneSnapshotBytes(justfit::kv::Format format) const noexcept {
    const uint64_t kvw = uint64_t(cfg_.kvHeads) * cfg_.headDim;
    return uint64_t(visits_) * (2 * kvw + 2ull * cfg_.width) * (cfg_.taps - 1) * 4 + ringBytes(format) +
           (usesDFlash() ? kInklingDFlashLayout.stateLayout().ringBytes() : (drafter_ ? uint64_t(4) * cfg_.width * 4 : 0));
  }
  [[nodiscard]] uint64_t laneBytes(justfit::kv::Format format = justfit::kv::Format::BFloat16) const noexcept {
    const uint64_t kvw = uint64_t(cfg_.kvHeads) * cfg_.headDim;
    return uint64_t(visits_) * (2 * kvw + 2ull * cfg_.width) * (cfg_.taps - 1 + windowStride()) * 4 +
           ringBytes(format) + (usesDFlash() ? kInklingDFlashLayout.stateLayout().ringBytes()
                                            : (drafter_ ? uint64_t(4) * cfg_.width * 4 : 0));
  }
  [[nodiscard]] uint32_t globalVisits() const noexcept { return globalVisits_; }
  [[nodiscard]] uint32_t visits() const noexcept { return visits_; }
  [[nodiscard]] uint32_t maxRows() const noexcept { return maxRows_; }
  // Allocated bytes of the weights, and of the activation arenas (heap, MoE
  // and linear workspaces) once the first forward has created them all.
  [[nodiscard]] uint64_t weightBytes() const noexcept { return weightBytes_; }
  // Shared by prefill and decode; reported as the prefill arena, with the
  // linear workspaces (decodeArenaBytes) as the decode arena.
  [[nodiscard]] uint64_t arenaBytes() const noexcept {
    uint64_t total = heap_ ? heap_->buffer().allocatedBytes() : 0;
    if (dflash_)
      total += dflash_->arenaBytes();
    for (const MetalBuffer *b : {&moeSel_, &moeW_, &moeTiles_, &moeTileCount_, &moeGrouped_, &moeRouteRows_,
                                 &moeIn_, &moeGu_, &moeAct_, &moeOut_, &moeXb_, &moeSums_, &dummy_, &tokens_, &tau_, &ids_,
                                 &routeW_, &splitPart_, &floatIn_, &naxQ_, &feat_, &dlogits_, &dstate_, &dtokens_, &dpartial_, &dzero_})
      if (*b)
        total += b->allocatedBytes();
    return total;
  }
  // Memory ledger (stderr): every arena buffer by name and size.
  void printLedger(justfit::kv::Format format) const {
    auto mib = [](uint64_t b) { return double(b) / (1 << 20); };
    std::vector<std::pair<uint64_t, std::string>> rows;
    if (heap_)
      rows.push_back({heap_->buffer().allocatedBytes(), "heap (activations)"});
    if (heap_ && moeIn_ && moeAct_ && moeOut_)
      std::fprintf(stderr, "MOE_ALIAS_STORAGE heap=%llu in=%llu act=%llu out=%llu gu=%llu prefill=%llu decode=%llu\n",
                   (unsigned long long)heap_->buffer().allocatedBytes(),
                   (unsigned long long)moeIn_.allocatedBytes(), (unsigned long long)moeAct_.allocatedBytes(),
                   (unsigned long long)moeOut_.allocatedBytes(), (unsigned long long)moeGu_.allocatedBytes(),
                   (unsigned long long)arenaBytes(), (unsigned long long)decodeArenaBytes());
    if (dflash_)
      rows.push_back({dflash_->arenaBytes(), "dflash2 arenas"});
    const std::pair<const MetalBuffer *, const char *> named[] = {
        {&moeSel_, "moe-sel"}, {&moeW_, "moe-w"}, {&moeTiles_, "moe-tiles"}, {&moeGrouped_, "moe-grouped"},
        {&moeRouteRows_, "moe-route-rows"}, {&moeIn_, "moe-in"}, {&moeGu_, "moe-gu"}, {&moeAct_, "moe-act"},
        {&moeOut_, "moe-out"}, {&moeXb_, "moe-xb"}, {&moeSums_, "moe-sums"}, {&tokens_, "tokens"}, {&tau_, "tau"},
        {&ids_, "ids"}, {&routeW_, "route-w"}, {&splitPart_, "split-part"}, {&floatIn_, "float-in"},
        {&naxQ_, "nax-q"}, {&ctrlCat_, "ctrl-cat"}, {&ctrlHb_, "ctrl-b"}, {&treeBuf_, "tree"},
        {&segTrees_, "shared-trees"}, {&dRaw_, "dspark-markov-raw"},
        {&feat_, "dspark-feat"}, {&dlogits_, "dspark-logits"}, {&xb_, "xb"}, {&xin_[1], "xb1"}, {&xin_[2], "xb2"},
        {&ctrlH_, "ctrl-h"}, {&yb_, "yb"}, {&yf_, "yf"}, {&scratch_.input, "lin-input"}, {&scratch_.sums, "lin-sums"},
        {&scratch_.partials, "lin-partials"}, {&scratch_.counters, "lin-counters"}, {&biasTable_, "bias-table"}};
    for (const auto &[b, n] : named)
      if (*b)
        rows.push_back({b->allocatedBytes(), n});
    std::sort(rows.rbegin(), rows.rend());
    uint64_t total = 0;
    for (const auto &[b, n] : rows)
      total += b;
    std::fprintf(stderr, "inkling ledger: weights %.1f MiB, arenas %.1f MiB, one lane %.1f MiB (ring %.1f)\n",
                 mib(weightBytes_), mib(total), mib(laneBytes(format)), mib(ringBytes(format)));
    for (const auto &[b, n] : rows)
      if (b >= (1u << 20))
        std::fprintf(stderr, "  %8.1f MiB  %s\n", mib(b), n.c_str());
  }
  [[nodiscard]] uint64_t decodeArenaBytes() const noexcept {
    uint64_t total = 0;
    for (const MetalBuffer *b : {&xb_, &xin_[1], &xin_[2], &ctrlH_, &yb_, &yf_, &scratch_.input, &scratch_.sums, &scratch_.partials,
                                 &scratch_.counters, &ctrlCat_, &ctrlHb_, &treeBuf_, &segTrees_, &biasTable_, &dRaw_})
      if (*b)
        total += b->allocatedBytes();
    return total;
  }
  // Allocates every arena now (the MoE workspace is otherwise lazy).
  void allocateArenas() {
    if (!moeSel_ && !experts_.empty())
      allocateMoe();
    if (!splitPart_)
      splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared,
                                           "inkling-split");
    if (!floatIn_)
      floatIn_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4608 * 2, BufferStorage::Shared, "inkling-float-in");
    if (dflash_)
      dflash_->allocate(maxRows_, sharedVerifyOn() ? kSharedRows / kDraftRows : 1u);
    if (drafter_ && !feat_) {
      feat_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4 * cfg_.width * 4, BufferStorage::Shared, "dspark-feat");
      // draft steps (7) or verify rows' argmax (up to 16: a lookup chain)
      dlogitsRows_ = sharedVerifyOn() ? kSharedRows : 2 * kDraftRows;
      dlogits_ = backend_.allocateBuffer(uint64_t(dlogitsRows_) * cfg_.vocab * 4, BufferStorage::Shared, "dspark-logits");
      dstate_ = backend_.allocateBuffer(2 * 256 * 4 + 64, BufferStorage::Shared, "dspark-state");
      dtokens_ = backend_.allocateBuffer(256, BufferStorage::Shared, "dspark-tokens");
      dzero_ = backend_.allocateBuffer(uint64_t(cfg_.vocab) * 4, BufferStorage::Shared, "dspark-zero");
      std::memset(dzero_.contents(), 0, dzero_.sizeBytes());
      dpartial_ = backend_.allocateBuffer(uint64_t(ceilDiv(cfg_.vocab, 1024)) * 16, BufferStorage::Shared,
                                          "dspark-argmax");
    }
  }
  [[nodiscard]] justfit::kv::Layout kvLayout(justfit::kv::Format format = justfit::kv::Format::BFloat16) const noexcept {
    return {globalVisits_ + (drafter_ && !usesDFlash() ? 1u : 0u), cfg_.kvHeads, cfg_.headDim, format};
  }

  // Runs tokens at positions [start, start + n); returns the heap offset of
  // the normalized final hidden state [n][width].
  // `table` holds the JustFitKvPage entries of the sequence's pages
  // (kv::PageStorage::writeEntries), covering positions [0, start + n).
  // `verify`: a DSpark verify batch, whose convolution histories wait for
  // commitVerify. With a drafter the target features of every row are kept
  // in the feature buffer for draftAppend.
  // G1: one verify forward over several lanes' rows. Row-wise work runs once over the concatenated rows; the
  // lane-bound steps (K/V conv, clip, KV store, attention, post convs) run segment by segment (eachSeg). The caller
  // reads each lane's choices (argmaxRows / logits at its row0) and then commits each lane (commitAndAppend, row0).
  struct SharedSegment {
    std::vector<uint32_t> tokens;
    uint32_t start = 0;
    Lane *lane = nullptr;
    MetalBuffer table;
    const InklingTreeVerify *tree = nullptr; // a draft tree's rows (DFlash2), else a chain
  };
  uint64_t forwardShared(const std::vector<SharedSegment> &segs, const justfit::kv::PageStorage &pages,
                         bool verify = true) {
    std::vector<uint32_t> all;
    segs_.clear();
    if (!segTrees_)
      segTrees_ = backend_.allocateBuffer(uint64_t(kSharedRows) * sizeof(InklingTreeVerify), BufferStorage::Shared,
                                          "inkling-shared-trees");
    if (segs.size() > kSharedRows)
      throw std::runtime_error("shared verify takes at most 32 segments");
    for (const SharedSegment &s : segs) {
      if (s.tokens.empty() || s.tokens.size() > 2 * kDraftRows)
        throw std::runtime_error("shared verify segments take 1..16 rows");
      if (s.tree && (!verify || s.tree->rows != s.tokens.size() || s.tree->rows < 2 ||
                     s.tree->rows > INKLING_TREE_MAX_ROWS || s.tree->depth[0] != 0))
        throw std::invalid_argument("inkling shared draft tree does not match its rows");
      MetalBuffer treeBuf;
      if (s.tree) {
        const uint64_t at = uint64_t(segs_.size()) * sizeof(InklingTreeVerify);
        std::memcpy(static_cast<char *>(segTrees_.contents()) + at, s.tree, sizeof(InklingTreeVerify));
        treeBuf = backend_.view(segTrees_, at, sizeof(InklingTreeVerify));
      }
      segs_.push_back({static_cast<uint32_t>(all.size()), static_cast<uint32_t>(s.tokens.size()), s.start, s.lane, s.table,
                       s.tree, treeBuf});
      all.insert(all.end(), s.tokens.begin(), s.tokens.end());
    }
    if (all.size() > kSharedRows)
      throw std::runtime_error("shared verify exceeds its row budget");
    static const bool tile8 = !std::getenv("INKLING_SHARED_TILE8") || std::atoi(std::getenv("INKLING_SHARED_TILE8")) != 0;
    sharedTile8_ = tile8;
    struct Clear {
      std::vector<Seg> &v;
      bool &t;
      ~Clear() { v.clear(); t = false; }
    } clear{segs_, sharedTile8_};
    return forward(all, segs.front().start, *segs.front().lane, pages, segs.front().table, verify);
  }
  static constexpr uint32_t kSharedRows = 32; // the wide argmax logits (dlogits_) hold 32 rows
  struct Seg {
    uint32_t row0 = 0, n = 0, start = 0;
    Lane *lane = nullptr;
    MetalBuffer table;
    const InklingTreeVerify *tree = nullptr;
    MetalBuffer treeBuf;
  };
  MetalBuffer segTrees_;
  std::vector<Seg> segs_;
  bool sharedTile8_ = false;
  uint32_t segRow0_ = 0, segIndex_ = 0;
  bool inSeg_ = false;
  template <class F> void eachSeg(F &&f) {
    if (segs_.empty()) {
      f();
      return;
    }
    const uint32_t rows = rows_, start = start_;
    Lane *lane = lane_;
    const MetalBuffer table = table_, treeBuf = treeBuf_;
    const InklingTreeVerify *tree = tree_;
    for (const Seg &s : segs_) {
      segIndex_ = uint32_t(&s - segs_.data());
      rows_ = s.n;
      start_ = s.start;
      lane_ = s.lane;
      table_ = s.table;
      tree_ = s.tree;
      treeBuf_ = s.tree ? s.treeBuf : treeBuf;
      segRow0_ = s.row0;
      inSeg_ = true;
      f();
    }
    rows_ = rows;
    start_ = start;
    lane_ = lane;
    table_ = table;
    tree_ = tree;
    treeBuf_ = treeBuf;
    segRow0_ = 0;
    segIndex_ = 0;
    inSeg_ = false;
  }
  Act seg(const Act &a) const { return inSeg_ ? Act{a.offset + uint64_t(segRow0_) * a.stride, a.cols, a.stride} : a; }
  MetalBuffer tauNow() { return inSeg_ ? backend_.view(tau_, uint64_t(segRow0_) * 4, uint64_t(rows_) * 4) : tau_; }

  uint64_t forward(const std::vector<uint32_t> &tokens, uint32_t start, Lane &lane,
                   const justfit::kv::PageStorage &pages, const MetalBuffer &table, bool verify = false) {
    verify_ = verify;
    step_ = 0;
    if (drafter_ && !feat_)
      allocateArenas();
    const uint32_t n = static_cast<uint32_t>(tokens.size());
    sharedArgmaxRows_ = 0;
    if (!n || n > maxRows_ || (verify && n > (segs_.empty() ? 2 * kDraftRows : kSharedRows)))
      throw std::runtime_error("inkling batch exceeds its row budget");
    lane_ = &lane;
    pages_ = &pages;
    table_ = table;
    graphStart_ = std::chrono::steady_clock::now();
    rows_ = n;
    start_ = start;
    heap_->reset(0);
    const HeapPlan *activationPlan = !verify && !tree_ && segs_.empty() && !heapPlans_.empty() && heapPlans_[n]
                                        ? &*heapPlans_[n] : nullptr;
    heap_->placements = activationPlan ? &activationPlan->entries : nullptr;
    heap_->placementIndex = 0;
    struct ResetPlacement {
      Heap &heap;
      ~ResetPlacement() { heap.placements = nullptr; }
    } resetPlacement{*heap_};
    std::memcpy(tokens_.contents(), tokens.data(), n * 4);
    auto *tau = static_cast<float *>(tau_.contents());
    for (uint32_t i = 0; i < n; ++i) {
      // a tree row's logical position is start + its depth
      uint32_t logical = start + (tree_ ? tree_->depth[i] : i);
      for (const Seg &s : segs_)
        if (i >= s.row0 && i < s.row0 + s.n)
          logical = s.start + (s.tree ? s.tree->depth[i - s.row0] : i - s.row0);
      const double x = std::max(double(logical + 1) / cfg_.logFloor, 1.0);
      tau[i] = float(1.0 + cfg_.logAlpha * std::log(x));
    }
    CommandGraph fg;
    if (liveLog_) {
      heap_->allocLog = liveLog_;
      heap_->clock = [&fg] { return uint64_t(fg.dispatches().size()); };
    }
    const Act embedded = alloc(cfg_.width);
    {
      CommandGraph &g = fg;
      if (hostEmbedRows()) {
        embedRows(tokens.data(), n, embedded);
      } else {
        InklingEmbedParams p{n, cfg_.width};
        g.add("inkling_embed_q8", {tokens_, w("token_embd.weight").buffer, view(embedded)}, p,
              {ceilDiv(uint64_t(n) * cfg_.width, 256)});
      }
      rmsnorm(g, embedded, embedded, &w("token_embd_norm.weight"), cfg_.eps);
      // image rows: they replace normalized rows, the norm is the text tokens' only
      for (const RowInjection &inj : injections_) {
        if (!inj.count || inj.row + inj.count > n || inj.values.size() != uint64_t(inj.count) * cfg_.width)
          throw std::logic_error("injected rows outside the forward");
        std::memcpy(static_cast<float *>(inject_.contents()) + uint64_t(inj.row) * cfg_.width, inj.values.data(),
                    inj.values.size() * 4);
        InklingElementParams p{inj.count, cfg_.width, cfg_.width, 0, embedded.stride, 0};
        g.add("inkling_copy", {backend_.view(inject_, uint64_t(inj.row) * cfg_.width * 4, uint64_t(inj.count) * cfg_.width * 4),
                               view(Act{embedded.offset + uint64_t(inj.row) * embedded.stride, cfg_.width, embedded.stride}, inj.count)},
              p, {ceilDiv(uint64_t(inj.count) * cfg_.width, 256)});
      }
      injections_.clear();
      if (captureEmbedded_) {
        InklingElementParams p{n, cfg_.width, embedded.stride, 0, cfg_.width, 0};
        g.add("inkling_copy", {view(embedded, n), backend_.view(capture_, 0, uint64_t(n) * cfg_.width * 4)}, p,
              {ceilDiv(uint64_t(n) * cfg_.width, 256)});
      }
    }
    Act cur = embedded;
    std::vector<Act> blocks;
    uint32_t dumpSlot = 0;
    // INKLING_HEAP_LIVE=1 (ported from M5 heaplive.patch, buffer reuse only):
    // a visit output that only the next visit reads alternates between two reused slots;
    // outputs that stay referenced (before block opening, prelude last, pass last) keep
    // their own allocation below the marks.
    Act liveSlot[2];
    uint32_t liveNext = 0;
    if (heapLive()) {
      liveSlot[0] = alloc(cfg_.width);
      liveSlot[1] = alloc(cfg_.width);
    }
    auto outFor = [&](bool keep) -> const Act * {
      if (!heapLive() || keep)
        return nullptr;
      const Act *slot = &liveSlot[liveNext];
      liveNext ^= 1u;
      return slot;
    };
    auto opensBlock = [&](uint32_t nextIp) { return nextIp % cfg_.block == 0; };
    dump(fg, cur, dumpSlot++);
    for (uint32_t ip = 0; ip < cfg_.coreStart; ++ip) {
      cur = layer(fg, ip, ip, cur, blocks, std::nullopt, outFor(ip + 1 == cfg_.coreStart || opensBlock(ip + 1)));
      dump(fg, cur, dumpSlot++);
      static const int extra = std::getenv("INKLING_DEBUG_EXTRA") ? std::atoi(std::getenv("INKLING_DEBUG_EXTRA")) : 0;
      if (verify_ && extra > 0) { // timing experiments: tiny dependent-looking dispatches
        if (!dump_)
          dump_ = backend_.allocateBuffer(64ull * cfg_.width * 4, BufferStorage::Shared, "inkling-dump");
        for (int e = 0; e < extra; ++e) {
          InklingElementParams cp{1, 1, 0, 0, 0, 0};
          fg.add("inkling_copy", {backend_.view(dump_, 0, 4), backend_.view(dump_, 4, 4)}, cp, {1});
        }
      }
    }
    const Act prelude = cur;
    const std::vector<Act> preludeBlocks = blocks;
    const uint32_t span = cfg_.coreEnd - cfg_.coreStart;
    for (uint32_t pass = 0; pass < cfg_.passes; ++pass) {
      std::vector<Act> bank;
      Act bankOut{};
      if (pass > 0) {
        bank.assign(blocks.begin() + preludeBlocks.size() + 1, blocks.end());
        bankOut = cur;
        cur = prelude;
        blocks = preludeBlocks;
      }
      for (uint32_t ip = cfg_.coreStart; ip < cfg_.coreEnd; ++ip) {
        const uint32_t visit = pass == 0 ? ip : cfg_.layers + (pass - 1) * span + (ip - cfg_.coreStart);
        if (pass == 0) {
          cur = layer(fg, visit, ip, cur, blocks, std::nullopt, outFor(ip + 1 == cfg_.coreEnd || opensBlock(ip + 1)));
          dump(fg, cur, dumpSlot++);
          continue;
        }
        std::vector<Act> sources = bank;
        sources.push_back(bankOut);
        cur = layer(fg, visit, ip, cur, blocks, sources, outFor(ip + 1 == cfg_.coreEnd || opensBlock(ip + 1)));
        dump(fg, cur, dumpSlot++);
      }
    }
    for (uint32_t ip = cfg_.coreEnd; ip < cfg_.layers; ++ip) {
      cur = layer(fg, ip, ip, cur, blocks, std::nullopt, outFor(ip + 1 < cfg_.layers && opensBlock(ip + 1)));
      dump(fg, cur, dumpSlot++);
    }
    std::vector<Act> sources = blocks;
    sources.push_back(cur);
    const Act mixed = mix(fg, sources, w("output_res_query.weight"), 1);
    rmsnorm(fg, mixed, mixed, &w("output_norm.weight"), cfg_.eps);
    capture(fg, mixed, 3);
    dump(fg, mixed, dumpSlot++);
    fusedArgmaxRows_ = 0;
    const bool argmaxHere = fuseArgmax_ && verify && drafter_ && n <= 2 * kDraftRows && segs_.empty();
    const bool sharedArgmax = fuseArgmax_ && verify && drafter_ && !segs_.empty();
    if (argmaxHere)
      addArgmaxRows(fg, mixed.offset, 0, n);
    if (sharedArgmax)
      addArgmaxRows(fg, mixed.offset, 0, n, true);
    fuseArgmax_ = false;
    if (activationPlan) {
      if (heap_->placementIndex != activationPlan->entries.size())
        throw std::logic_error("inkling heap plan: not all allocations used");
      heap_->placements = nullptr;
      heap_->reset(activationPlan->finalEnd);
    }
    timeThis_ = true;
    submit(fg);
    writeAttnChecks();
    if (argmaxHere)
      fusedArgmaxRows_ = n;
    if (sharedArgmax)
      sharedArgmaxRows_ = n;
    timeThis_ = false;
    finalOffset_ = mixed.offset;
    return mixed.offset;
  }

  // Test entry (INKLING_ROW_INJECT_TEST=1 only; the engine never calls it):
  // rows the next forward takes in place of its normalized token embeddings.
  struct RowInjection {
    uint32_t row = 0, count = 0;
    std::vector<float> values; // count x width
  };
  static bool rowInjectTest() {
    static const bool on = std::getenv("INKLING_ROW_INJECT_TEST") && std::string(std::getenv("INKLING_ROW_INJECT_TEST")) == "1";
    return on;
  }
  void injectRows(std::vector<RowInjection> rows) {
    if (!rowInjectTest() && !imageRows_)
      throw std::logic_error("row injection needs INKLING_ROW_INJECT_TEST=1 or the image encoder");
    if (!inject_) inject_ = backend_.allocateBuffer(uint64_t(maxRows_) * cfg_.width * 4, BufferStorage::Shared, "inkling-inject");
    injections_ = std::move(rows);
  }
  // The runtime's image rows (INKLING_IMAGE_ENCODER=1) use the same injection.
  void enableImageRows() { imageRows_ = true; }
  void captureEmbedded(bool on) {
    if (!rowInjectTest()) throw std::logic_error("embedding capture is a test entry (INKLING_ROW_INJECT_TEST=1)");
    if (on && !capture_) capture_ = backend_.allocateBuffer(uint64_t(maxRows_) * cfg_.width * 4, BufferStorage::Shared, "inkling-capture");
    captureEmbedded_ = on;
  }
  [[nodiscard]] std::vector<float> capturedRows(uint32_t row0, uint32_t count) const {
    const auto *p = static_cast<const float *>(capture_.contents()) + uint64_t(row0) * cfg_.width;
    return std::vector<float>(p, p + uint64_t(count) * cfg_.width);
  }
  // analysis (probe exactness): FNV-1a over the bits of the last forward's final hidden rows (all rows x width)
  [[nodiscard]] uint64_t finalHiddenHash(uint64_t fnv) const {
    const auto *b = reinterpret_cast<const unsigned char *>(heap_->data() + finalOffset_);
    for (uint64_t i = 0; i < uint64_t(rows_) * cfg_.width * 4; ++i)
      fnv = (fnv ^ b[i]) * 1099511628211ull;
    return fnv;
  }
  // Logits of final rows [row0, row0 + count), softcapped, padded vocabulary.
  std::vector<float> logits(uint32_t row0, uint32_t count) {
    const uint64_t mark = heap_->mark();
    const Act out = alloc(cfg_.vocab, count);
    CommandGraph g;
    const Act x{finalOffset_ + uint64_t(row0) * cfg_.width, cfg_.width, cfg_.width};
    if (auto it = dense_.find("output.weight"); it != dense_.end()) {
      // f32 logits through the engine's decode plan, eight rows at a time
      using namespace justfit::ops;
      const Dense &d = it->second;
      MetalBuffer yf;
      for (uint32_t r0 = 0; r0 < count; r0 += 8) {
        const uint32_t n = std::min<uint32_t>(8, count - r0);
        const LinearPlan plan = linear_->decodePlan(d.proj32, 1);
        const uint32_t storage = plan.storageRows();
        InklingCastParams c{n, storage, d.in, x.stride, d.in};
        g.add("inkling_to_bf16", {heap_->view(x.offset + uint64_t(r0) * x.stride, uint64_t(n - 1) * x.stride + x.cols),
                                  backend_.view(xb_, 0, uint64_t(storage) * d.in * 2)},
              c, {ceilDiv(uint64_t(storage) * d.in, 256)});
        LinearBuffers b{};
        b.input = backend_.view(xb_, 0, uint64_t(storage) * d.in * 2);
        if (!yf)
          yf = lmOutput(storage, d.outPadded);
        b.output = yf;
        b.scratch = scratch_;
        (void)linear_->add(g, b, d.proj32, plan);
        InklingElementParams cp{n, d.out, d.outPadded, 0, out.stride, 0};
        g.add("inkling_copy", {yf,
                               heap_->view(out.offset + uint64_t(r0) * out.stride, uint64_t(n - 1) * out.stride + d.out)},
              cp, {ceilDiv(uint64_t(n) * d.out, 256)});
      }
    } else {
      linear(g, x, count, w("output.weight"), out);
    }
    InklingElementParams p{count, cfg_.vocab, cfg_.vocab, 0, 0, cfg_.softcap};
    g.add("inkling_softcap", {view(out, count)}, p, {ceilDiv(uint64_t(count) * cfg_.vocab, 256)});
    submit(g);
    std::vector<float> result(uint64_t(count) * cfg_.vocab);
    std::memcpy(result.data(), heap_->data() + out.offset, result.size() * 4);
    heap_->reset(mark);
    return result;
  }

  // Greedy choices of final rows [row0, row0 + count) (count <= 8), computed
  // on the GPU (needs the drafter's arenas).
  // The next verify forward also runs argmaxRows(0, its rows) in its command
  // (the greedy chain's accept needs nothing else); argmaxRows then returns it.
  void fuseArgmaxIntoNextForward(bool on) noexcept { fuseArgmax_ = on; }
  std::vector<uint32_t> argmaxRows(uint32_t row0, uint32_t count) {
    if (sharedArgmaxRows_ && row0 + count <= sharedArgmaxRows_) {
      // a shared verify's fused argmax (every lane reads its rows; valid until the next forward)
      const auto *ids = static_cast<const uint32_t *>(sharedIds_.contents()) + row0;
      return {ids, ids + count};
    }
    if (!drafter_ || count > 2 * kDraftRows)
      throw std::logic_error("argmaxRows needs the DSpark arenas (at most 16 rows: a lookup chain)");
    if (fusedArgmaxRows_ && row0 == 0 && count <= fusedArgmaxRows_) {
      fusedArgmaxRows_ = 0;
      const auto *ids = static_cast<const uint32_t *>(dtokens_.contents()) + 16;
      return {ids, ids + count};
    }
    CommandGraph g;
    addArgmaxRows(g, finalOffset_, row0, count);
    submit(g);
    const auto *ids = static_cast<const uint32_t *>(dtokens_.contents()) + 16;
    return {ids, ids + count};
  }
  void addArgmaxRows(CommandGraph &g, uint64_t finalOffset, uint32_t row0, uint32_t count, bool shared = false) {
    if (shared && !sharedIds_) {
      sharedIds_ = backend_.allocateBuffer(kSharedRows * 4 + 16, BufferStorage::Shared, "inkling-shared-ids");
      std::memset(sharedIds_.contents(), 0, sharedIds_.sizeBytes());
    }
    if (count > (dlogitsRows_ ? dlogitsRows_ : 2 * kDraftRows))
      throw std::logic_error("argmax rows exceed the logits arena");
    lmHead(g, Act{finalOffset + uint64_t(row0) * cfg_.width, cfg_.width, cfg_.width}, count, dlogits_);
    const uint32_t partials = static_cast<uint32_t>(ceilDiv(cfg_.vocabUnpadded, 1024));
    const MetalBuffer prev = backend_.view(dtokens_, 0, 4),
                      out = shared ? backend_.view(sharedIds_, 0, kSharedRows * 4) : backend_.view(dtokens_, 64, 64);
    auto *words = static_cast<uint32_t *>(dtokens_.contents());
    words[44] = words[45] = 0; // a never-set stop state
    const MetalBuffer stop = backend_.view(dtokens_, 176, 8);
    for (uint32_t r = 0; r < count; ++r) {
      DsparkArgmaxParams ap{cfg_.vocabUnpadded, cfg_.vocab, r, partials, cfg_.softcap, r, 0.0f};
      g.add("dspark_argmax_partial", {dlogits_, dzero_, dpartial_, stop}, ap, {partials}, {256, 1, 1});
      g.add("dspark_argmax_final", {dpartial_, prev, out, stop}, ap, {1}, {32, 1, 1});
    }
  }

  // After a verify batch: commits the first `rows` rows' convolution
  // histories (the KV of later rows is overwritten by the next batch).
  void commitVerify(Lane &lane, uint32_t rows) {
    CommandGraph g;
    addCommitVerify(g, lane, rows);
    submit(g);
  }
  void addCommitVerify(CommandGraph &g, Lane &lane, uint32_t rows) {
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim;
    const uint32_t widths[4] = {kvw, kvw, cfg_.width, cfg_.width};
    // every history in one dispatch (INKLING_COMMIT_ALL=0: one dispatch each)
    static const bool all = !std::getenv("INKLING_COMMIT_ALL") || std::atoi(std::getenv("INKLING_COMMIT_ALL")) != 0;
    if (all && lane.historyAddresses && !lane.history.empty()) {
      InklingConvCommitAllParams p{static_cast<uint32_t>(lane.history.size() * 4), cfg_.taps - 1, windowStride(), rows,
                                   {widths[0], widths[1], widths[2], widths[3]}};
      const uint32_t most = *std::max_element(widths, widths + 4) * (cfg_.taps - 1);
      g.add("inkling_conv_commit_all", {lane.historyAddresses}, p, {ceilDiv(most, 256), p.entries, 1}, {256, 1, 1});
      return;
    }
    for (auto &h : lane.history)
      for (int c = 0; c < 4; ++c) {
        InklingConvCommitParams p{widths[c], cfg_.taps - 1, windowStride(), rows};
        g.add("inkling_conv_commit", {h[c]}, p, {ceilDiv(uint64_t(widths[c]) * (cfg_.taps - 1), 256)});
      }
  }
  // commitVerify and draftAppend of a chain round in one command
  void commitAndAppend(Lane &lane, const justfit::kv::PageStorage &pages, const MetalBuffer &table, uint32_t start,
                       uint32_t keep, uint32_t row0 = 0) {
    CommandGraph local;
    CommandGraph &g = commitBatch_ ? *commitBatch_ : local;
    addCommitVerify(g, lane, keep);
    addDraftAppend(g, lane, pages, table, start, keep, row0);
    if (!commitBatch_)
      submit(g);
  }
  // G1 v10: the commits and drafter appends of a shared batch in one command
  void beginCommitBatch() {
    commitBatch_.emplace();
    pendingAppends_.clear();
  }
  void endCommitBatch() {
    if (!commitBatch_)
      return;
    if (!pendingAppends_.empty())
      dflash_->appendMany(*commitBatch_, pendingAppends_);
    pendingAppends_.clear();
    CommandGraph g = std::move(*commitBatch_);
    commitBatch_.reset();
    if (!g.empty())
      submit(g);
  }
  void abandonCommitBatch() noexcept {
    commitBatch_.reset();
    pendingAppends_.clear();
  }
  std::optional<CommandGraph> commitBatch_;
  std::vector<InklingDFlash::AppendSpan> pendingAppends_;

  // A DFlash2 draft tree's verify forward: rows are its nodes in DFS preorder
  // (row 0 the anchor at `start`); see InklingTreeVerify.
  uint64_t forwardTree(const std::vector<uint32_t> &tokens, uint32_t start, Lane &lane,
                       const justfit::kv::PageStorage &pages, const MetalBuffer &table, const InklingTreeVerify &tree) {
    if (tree.rows != tokens.size() || tree.rows < 2 || tree.rows > INKLING_TREE_MAX_ROWS || tree.depth[0] != 0)
      throw std::invalid_argument("inkling draft tree does not match its rows");
    std::memcpy(treeBuf_.contents(), &tree, sizeof tree);
    tree_ = &tree;
    struct Reset { const InklingTreeVerify *&t; ~Reset() { t = nullptr; } } reset{tree_};
    return forward(tokens, start, lane, pages, table, true);
  }
  // After forwardTree: keep the accepted path's rows (path[0] = 0, ascending,
  // count of them): their KV moves to positions start .. start + count, each
  // convolution's history follows the path, and their target features move to
  // feature rows 0 .. count (draftAppend).
  static bool treeFastVerify() {
    static const char *flag = std::getenv("INKLING_DFLASH_TREE_FAST");
    return flag && std::atoi(flag) != 0;
  }

  void commitTree(Lane &lane, const justfit::kv::PageStorage &pages, const MetalBuffer &table, uint32_t start,
                  const InklingTreePath &path, bool append = false, uint32_t row0 = 0) {
    CommandGraph local;
    CommandGraph &g = commitBatch_ ? *commitBatch_ : local; // G1 v10: one command for a shared batch's commits
    addTreeCommit(g, lane, pages, table, start, path, row0);
    if (append && treeFastVerify())
      addDraftAppend(g, lane, pages, table, start, path.count, row0);
    if (!commitBatch_)
      submit(g);
    if (append && !treeFastVerify())
      draftAppend(lane, pages, table, start, path.count, row0);
  }

  void addTreeCommit(CommandGraph &g, Lane &lane, const justfit::kv::PageStorage &pages, const MetalBuffer &table,
                     uint32_t start, const InklingTreePath &path, uint32_t row0 = 0) {
    if (!path.count || path.count > INKLING_TREE_MAX_ROWS || path.path[0] != 0)
      throw std::invalid_argument("inkling tree path");
    lane_ = &lane;
    pages_ = &pages;
    table_ = table;
    bool moved = false;
    for (uint32_t i = 0; i < path.count; ++i) {
      if (i && path.path[i] <= path.path[i - 1])
        throw std::invalid_argument("inkling tree path is not ascending");
      moved |= path.path[i] != i;
    }
    if (moved) {
      for (uint32_t visit = 0; visit < visits_; ++visit) {
        InklingKvGatherParams p{pagedKv(visit), start, cfg_.kvHeads, path};
        const uint32_t units = p.kv.scale_bytes ? 17u : 64u;
        g.add("inkling_kv_gather", {kvTable(visit)}, p, {ceilDiv(uint64_t(2) * cfg_.kvHeads * units, 256)});
      }
      if (feat_) {
        InklingRowsGatherParams p{4 * cfg_.width, path};
        g.add("inkling_rows_gather", {backend_.view(feat_, uint64_t(row0) * 4 * cfg_.width * 4,
                                                    feat_.sizeBytes() - uint64_t(row0) * 4 * cfg_.width * 4)},
              p, {ceilDiv(uint64_t(4) * cfg_.width, 256)});
      }
    }
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim;
    const uint32_t widths[4] = {kvw, kvw, cfg_.width, cfg_.width};
    if (treeFastVerify() && lane.historyAddresses && !lane.history.empty()) {
      InklingConvTreeCommitAllParams p{static_cast<uint32_t>(lane.history.size() * 4), cfg_.taps - 1, windowStride(),
                                      {widths[0], widths[1], widths[2], widths[3]}, path};
      const uint32_t largest = std::max(kvw, cfg_.width) * (cfg_.taps - 1);
      g.add("inkling_conv_commit_tree_all", {lane.historyAddresses}, p,
            {ceilDiv(largest, 256), p.entries, 1}, {256, 1, 1});
      return;
    }
    for (auto &h : lane.history)
      for (int c = 0; c < 4; ++c) {
        InklingConvTreeCommitParams p{widths[c], cfg_.taps - 1, windowStride(), path};
        g.add("inkling_conv_commit_tree", {h[c]}, p, {ceilDiv(uint64_t(widths[c]) * (cfg_.taps - 1), 256)});
      }
  }

  // Diagnostics (INKLING_TREE_DUMP_VISITS): the next forward copies every
  // visit's input rows and attention output rows ([visit][16 rows][width]).
  void setVisitDump(bool on) {
    visitDump_ = on;
    if (on && !xDump_) {
      xDump_ = backend_.allocateBuffer(uint64_t(visits_) * 16 * cfg_.width * 4, BufferStorage::Shared, "inkling-dump-x");
      attnDump_ = backend_.allocateBuffer(uint64_t(visits_) * 16 * cfg_.heads * cfg_.headDim * 4, BufferStorage::Shared,
                                          "inkling-dump-attn");
    }
  }
  [[nodiscard]] std::span<const float> visitAttention(uint32_t visit, uint32_t row) const {
    const uint32_t width = cfg_.heads * cfg_.headDim;
    if (!attnDump_ || visit >= visits_ || row >= rows_)
      throw std::out_of_range("inkling visit attention capture");
    return {static_cast<const float *>(attnDump_.contents()) + (uint64_t(visit) * 16 + row) * width, width};
  }
  void dumpRows(CommandGraph &g, const Act &x, const MetalBuffer &dst, uint32_t visit, uint32_t width) {
    InklingElementParams p{rows_, width, x.stride, 0, width, 0};
    g.add("inkling_copy", {view(x), backend_.view(dst, uint64_t(visit) * 16 * width * 4, uint64_t(rows_) * width * 4)}, p,
          {ceilDiv(uint64_t(rows_) * width, 256)});
  }
  // Diagnostics (INKLING_TREE_DUMP): appends to `file` the raw KV units of rows
  // start + rows.path[i] of every visit ([visit][i][K, V][head][unit]), the
  // target feature rows rows.path[i] (f32, 4 x width each), every convolution's
  // history ([visit][K, V, mixer, FFN][channels][taps - 1] f32) and the lane's
  // DFlash2 ring (as stored), each section after a "name bytes\n" line.
  void dumpTreeState(const std::string &file, Lane &lane, const justfit::kv::PageStorage &pages,
                     const MetalBuffer &table, uint32_t start, const InklingTreePath &rows) {
    lane_ = &lane;
    pages_ = &pages;
    table_ = table;
    const bool tq4 = pages.layout().format == justfit::kv::Format::TQ4;
    const uint64_t perVisit = uint64_t(rows.count) * 2 * cfg_.kvHeads * (tq4 ? 17 : 64) * 4;
    MetalBuffer out = backend_.allocateBuffer(perVisit * visits_, BufferStorage::Shared, "inkling-tree-dump");
    CommandGraph g;
    for (uint32_t visit = 0; visit < visits_; ++visit) {
      InklingKvDumpParams p{pagedKv(visit), start, cfg_.kvHeads, rows};
      g.add("inkling_tree_kv_dump", {kvTable(visit), backend_.view(out, visit * perVisit, perVisit)}, p,
            {ceilDiv(perVisit / 4, 256)});
    }
    submit(g);
    FILE *f = std::fopen(file.c_str(), "ab");
    if (!f)
      return;
    const auto section = [&](const char *name, const void *data, uint64_t bytes) {
      std::fprintf(f, "%s %llu\n", name, static_cast<unsigned long long>(bytes));
      std::fwrite(data, 1, bytes, f);
    };
    section("kv", out.contents(), perVisit * visits_);
    if (feat_) {
      std::vector<float> feats;
      const auto *all = static_cast<const float *>(feat_.contents());
      for (uint32_t i = 0; i < rows.count; ++i)
        feats.insert(feats.end(), all + uint64_t(rows.path[i]) * 4 * cfg_.width, all + uint64_t(rows.path[i] + 1) * 4 * cfg_.width);
      section("features", feats.data(), feats.size() * 4);
    }
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim, keep = cfg_.taps - 1;
    const uint32_t widths[4] = {kvw, kvw, cfg_.width, cfg_.width};
    std::vector<float> hist;
    for (auto &h : lane.history)
      for (int c = 0; c < 4; ++c) {
        const auto *v = static_cast<const float *>(h[c].contents());
        hist.insert(hist.end(), v, v + uint64_t(widths[c]) * keep);
      }
    section("conv", hist.data(), hist.size() * 4);
    if (lane.dflashRing)
      section("dflash_ring", lane.dflashRing.contents(), lane.dflashRing.sizeBytes());
    if (visitDump_ && xDump_) {
      // [visit][i][width] of rows rows.path[i]
      for (const auto &[name, buffer, width] : {std::tuple{"visit_in", &xDump_, cfg_.width},
                                                 std::tuple{"attn", &attnDump_, cfg_.heads * cfg_.headDim}}) {
        std::vector<float> out;
        const auto *all = static_cast<const float *>(buffer->contents());
        for (uint32_t v = 0; v < visits_; ++v)
          for (uint32_t i = 0; i < rows.count; ++i) {
            const float *row = all + (uint64_t(v) * 16 + rows.path[i]) * width;
            out.insert(out.end(), row, row + width);
          }
        section(name, out.data(), out.size() * 4);
      }
    }
    std::fclose(f);
  }

  // Appends the drafter context of `n` committed tokens at positions
  // [start, start + n): their target features are rows [row0, row0 + n) of
  // the last forward's feature buffer.
  void draftAppend(Lane &lane, const justfit::kv::PageStorage &pages, const MetalBuffer &table, uint32_t start,
                   uint32_t n, uint32_t row0 = 0) {
    CommandGraph local;
    CommandGraph &g = commitBatch_ ? *commitBatch_ : local;
    addDraftAppend(g, lane, pages, table, start, n, row0);
    if (!commitBatch_ && !g.empty())
      submit(g);
  }
  void addDraftAppend(CommandGraph &g, Lane &lane, const justfit::kv::PageStorage &pages, const MetalBuffer &table,
                      uint32_t start, uint32_t n, uint32_t row0 = 0) {
    if (!drafter_ || !n)
      return;
    lane_ = &lane;
    pages_ = &pages;
    table_ = table;
    heap_->reset(0);
    rows_ = n;
    const MetalBuffer feats = backend_.view(feat_, uint64_t(row0) * 4 * cfg_.width * 4, uint64_t(n) * 4 * cfg_.width * 4);
    if (dflash_) {
      if (commitBatch_ && &g == &*commitBatch_) {
        pendingAppends_.push_back({feats, lane.dflashRing, start, n});
        return;
      }
      dflash_->append(g, feats, lane.dflashRing, start, n);
      return;
    }
    for (uint32_t i = 0; i < 3; ++i) {
      const std::string L = "dspark." + std::to_string(i) + ".";
      const Act ctx = alloc(cfg_.width);
      fuse(g, feats, n, i, w(L + "dflare_norm"), ctx);
      const Act kc = alloc(1024), vc = alloc(1024);
      project(g, ctx, n, L + "k_proj_ctx", kc);
      project(g, ctx, n, L + "v_proj_ctx", vc);
      headNormRope(g, kc, n, cfg_.kvHeads, w(L + "k_norm_ctx"), start);
      draftStore(g, i, kc, vc, n, start);
    }
    InklingElementParams p{1, 4 * cfg_.width, 0, 0, 0, 0};
    g.add("inkling_copy", {backend_.view(feats, uint64_t(n - 1) * 4 * cfg_.width * 4, 4ull * cfg_.width * 4), lane.lastFeat},
          p, {ceilDiv(4ull * cfg_.width, 256)});
  }

  // Seven greedy DSpark proposals after `anchor` (not yet run through the
  // target) at position `pos` = the committed length.
  // stopTau > 0: the GPU stops the Markov steps once the product of the
  // proposals' probabilities falls below it (after two proposals); later
  // proposals then have probability 0 in draftProbs().
  std::array<uint32_t, kDraftRows - 1> draft(Lane &lane, const justfit::kv::PageStorage &pages,
                                             const MetalBuffer &table, uint32_t anchor, uint32_t pos,
                                             float stopTau = 0.0f, std::span<const uint32_t> forced = {}) {
    lane_ = &lane;
    pages_ = &pages;
    table_ = table;
    heap_->reset(0);
    rows_ = kDraftRows;
    CommandGraph g;
    const uint32_t W = cfg_.width;
    // block input: the target embedding of the anchor, then mask embeddings
    const Act x0 = alloc(W);
    if (dflash_) {
      auto *ids = static_cast<uint32_t *>(tokens_.contents());
      ids[0] = anchor;
      std::fill_n(ids + 1, kDraftRows - 1, kInklingDFlashMask);
      if (hostEmbedRows()) {
        embedRows(ids, kDraftRows, x0);
      } else {
        InklingEmbedParams p{kDraftRows, W};
        g.add("inkling_embed_q8", {tokens_, w("token_embd.weight").buffer, view(x0)}, p,
              {ceilDiv(uint64_t(kDraftRows) * W, 256)});
      }
      rmsnorm(g, x0, x0, &w("token_embd_norm.weight"), cfg_.eps);
      dflash_->propose(g, view(x0), lane.dflashRing, anchor, pos);
      submit(g);
      return dflash_->proposals();
    }
    static_cast<uint32_t *>(tokens_.contents())[0] = anchor;
    {
      if (hostEmbedRows()) {
        embedRows(&anchor, 1, x0);
      } else {
        InklingEmbedParams p{1, W};
        g.add("inkling_embed_q8", {tokens_, w("token_embd.weight").buffer, view(x0, 1)}, p, {ceilDiv(W, 256)});
      }
      rmsnorm(g, x0, x0, &w("token_embd_norm.weight"), cfg_.eps, 1);
      InklingElementParams c{kDraftRows - 1, W, 0, 0, W, 0};
      g.add("inkling_copy", {w("dspark.mask_embed").buffer, heap_->view(x0.offset + W, uint64_t(kDraftRows - 1) * W)}, c,
            {ceilDiv(uint64_t(kDraftRows - 1) * W, 256)});
    }
    Act res = x0, x = x0;
    for (uint32_t i = 0; i < 3; ++i) {
      const std::string L = "dspark." + std::to_string(i) + ".";
      Act s = x;
      if (i) {
        s = alloc(W);
        add(g, x, res, s);
      }
      res = s;
      const Act a = alloc(W);
      rmsnorm(g, s, a, &w(L + "input_layernorm"), 1e-6f);
      const Act q = alloc(3072), k = alloc(1024), v = alloc(1024);
      project(g, a, kDraftRows, L + "q_proj", q);
      project(g, a, kDraftRows, L + "k_proj", k);
      project(g, a, kDraftRows, L + "v_proj", v);
      headNormRope(g, q, kDraftRows, cfg_.heads, w(L + "q_norm"), pos);
      headNormRope(g, k, kDraftRows, cfg_.kvHeads, w(L + "k_norm"), pos);
      draftStore(g, i, k, v, kDraftRows, pos);
      const Act o = alloc(3072);
      draftAttention(g, i, q, o, pos);
      const Act xo = alloc(W);
      project(g, o, kDraftRows, L + "o_proj", xo);
      const Act s2 = alloc(W);
      add(g, xo, res, s2);
      res = s2;
      const Act t = alloc(W);
      rmsnorm(g, s2, t, &w(L + "post_attention_layernorm"), 1e-6f);
      const Act gt = alloc(9216), up = alloc(9216);
      project(g, t, kDraftRows, L + "gate_proj", gt);
      project(g, t, kDraftRows, L + "up_proj", up);
      InklingElementParams sp{kDraftRows, 9216, 0, 0, 0, 0};
      g.add("dspark_swiglu", {view(gt), view(up), view(gt)}, sp, {ceilDiv(uint64_t(kDraftRows) * 9216, 256)});
      x = alloc(W);
      project(g, gt, kDraftRows, L + "down_proj", x);
    }
    const Act h = alloc(W);
    add(g, x, res, h);
    rmsnorm(g, h, h, &w("dspark.norm"), 1e-6f);
    // Markov head inputs: C_i = Wrnn[:, 512:] [h_i; f_rnn] for draft positions 1..7
    const Act frnn = alloc(W, 1);
    fuse(g, lane.lastFeat, 1, 3, w("dspark.markov_norm"), frnn);
    const uint32_t D = kDraftRows - 1;
    const Act cat{heap_->alloc(uint64_t(kDraftRows) * 2 * W), 2 * W, 2 * W};
    {
      InklingElementParams c1{D, W, W, 0, 2 * W, 0};
      g.add("inkling_copy", {heap_->view(h.offset + W, uint64_t(D) * W), heap_->view(cat.offset, uint64_t(D) * 2 * W)}, c1,
            {ceilDiv(uint64_t(D) * W, 256)});
      InklingElementParams c2{D, W, 0, 0, 2 * W, 0};
      g.add("inkling_copy", {view(frnn, 1), heap_->view(cat.offset + W, uint64_t(D) * 2 * W - W)}, c2,
            {ceilDiv(uint64_t(D) * W, 256)});
    }
    const Act C = alloc(768);
    project(g, cat, D, "dspark.rnnC", C);
    lmHead(g, Act{h.offset + W, W, W}, D, dlogits_);
    std::memset(dstate_.contents(), 0, dstate_.sizeBytes());
    auto *words = static_cast<uint32_t *>(dtokens_.contents());
    words[0] = anchor;
    for (uint32_t i = 9; i < 16; ++i)
      words[i] = 0; // proposal probabilities: 0 for steps the stop skips
    const float one = 1.0f;
    std::memcpy(&words[40], &one, 4);
    words[41] = 0;
    const uint32_t partials = static_cast<uint32_t>(ceilDiv(cfg_.vocabUnpadded, 1024));
    const MetalBuffer state = backend_.view(dstate_, 0, 1024), latent = backend_.view(dstate_, 1024, 1024);
    const MetalBuffer prev = backend_.view(dtokens_, 0, 4), drafts = backend_.view(dtokens_, 4, 64);
    const MetalBuffer stop = backend_.view(dtokens_, 160, 8);
    // Analysis (tree replay): `forced` replaces the proposal of each of its
    // steps as the next step's parent, one command buffer per step.
    if (!forced.empty()) {
      submit(g);
      g = CommandGraph{};
    }
    for (uint32_t step = 0; step < D; ++step) {
      DsparkMarkovParams mp{step, 768, 256};
      static const bool markovSplit = !std::getenv("INKLING_MARKOV_SPLIT") || std::atoi(std::getenv("INKLING_MARKOV_SPLIT")) != 0;
      if (markovSplit) {
        if (!dRaw_)
          dRaw_ = backend_.allocateBuffer(3 * 256 * 4, BufferStorage::Shared, "dspark-markov-raw");
        g.add("dspark_markov_raw", {state, dRaw_, dW1_, prev, dWs_, view(C, D), w("dspark.rnn_bias").buffer, stop}, mp,
              {3 * 256 / 8}, {256, 1, 1});
        g.add("dspark_markov_combine", {state, latent, dRaw_, stop}, mp, {1}, {256, 1, 1});
      } else
        g.add("dspark_markov_step", {state, latent, dW1_, prev, dWs_, view(C, D), w("dspark.rnn_bias").buffer, stop}, mp,
              {1}, {256, 1, 1});
      InklingLinearParams lp{1, 256, cfg_.vocab, INKLING_FMT_Q8_0, 256, cfg_.vocab, 1, 1, 0};
      g.add("inkling_linear_vec_gated",
            {latent, dFold_, backend_.view(dlogits_, uint64_t(step) * cfg_.vocab * 4, uint64_t(cfg_.vocab) * 4), stop},
            lp, {ceilDiv(cfg_.vocab, 8), 1, 1}, {64, 1, 1});
      DsparkArgmaxParams ap{cfg_.vocabUnpadded, cfg_.vocab, step, partials, cfg_.softcap, step, stopTau};
      g.add("dspark_argmax_partial", {dlogits_, dFoldB_, dpartial_, stop}, ap, {partials}, {256, 1, 1});
      g.add("dspark_argmax_final", {dpartial_, prev, drafts, stop}, ap, {1}, {32, 1, 1});
      if (step < forced.size()) {
        submit(g);
        g = CommandGraph{};
        words[0] = words[1 + step] = forced[step];
      }
    }
    if (!g.dispatches().empty())
      submit(g);
    std::array<uint32_t, kDraftRows - 1> out{};
    std::memcpy(out.data(), static_cast<const uint32_t *>(dtokens_.contents()) + 1, sizeof out);
    return out;
  }

private:
  static uint64_t ceilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

  void add(CommandGraph &g, const Act &a, const Act &b, const Act &y) {
    InklingElementParams p{rows_, a.cols, a.stride, b.stride, y.stride, 0};
    g.add("inkling_add", {view(a), view(b), view(y)}, p, {ceilDiv(uint64_t(rows_) * a.cols, 256)});
  }
  void fuse(CommandGraph &g, const MetalBuffer &feats, uint32_t rows, uint32_t consumer, const Tensor &norm,
            const Act &y) {
    DsparkFuseParams p{rows, cfg_.width, 4 * cfg_.width, 1e-6f};
    g.add("dspark_fuse", {feats, backend_.view(dFuse_, uint64_t(consumer) * 16, 16), norm.buffer, view(y, rows)}, p,
          {rows}, {256, 1, 1});
  }
  void headNormRope(CommandGraph &g, const Act &x, uint32_t rows, uint32_t heads, const Tensor &weight,
                    uint32_t position) {
    DsparkHeadNormParams p{rows, heads, x.stride, position, 1e6f, 1e-6f};
    g.add("dspark_head_norm_rope", {view(x, rows), weight.buffer}, p, {ceilDiv(uint64_t(rows) * heads, 4)},
          {128, 1, 1});
  }
  // Drafter layer i's KV: layer 1 in the engine's pages (after the target's
  // full-attention visits), layers 0 and 2 in the lane's ring.
  InklingPagedKv draftKv(uint32_t i) const {
    return i == 1 ? kvFor(false, globalVisits_) : kvFor(true, swaVisits_ + (i ? 1u : 0u));
  }
  const MetalBuffer &draftTable(uint32_t i) const { return i == 1 ? table_ : lane_->ringTable; }
  // INKLING_TQ4_NC (M5 private research, default 0): TQ4 stores write the norm-corrected scale (the input norm over
  // the norm of its codewords, inkling_kv_store_tq4) instead of the norm; bits 1 target K, 2 target V, 4 draft K,
  // 8 draft V. Codes, page layout and the read paths are unchanged; a cache written in one mode is not valid in the
  // other.
  static uint32_t tq4Nc() {
    static const uint32_t m = std::getenv("INKLING_TQ4_NC") ? uint32_t(std::strtoul(std::getenv("INKLING_TQ4_NC"), nullptr, 0)) & 15u : 0u;
    return m;
  }
  void draftStore(CommandGraph &g, uint32_t i, const Act &k, const Act &v, uint32_t rows, uint32_t start) {
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim;
    const bool tq4 = pages_->layout().format == justfit::kv::Format::TQ4;
    for (uint32_t values = 0; values < 2; ++values) {
      const Act &src = values ? v : k;
      InklingKvStoreParams p{draftKv(i), values, rows, kvw, start, src.stride, (tq4Nc() >> (values ? 3 : 2)) & 1u};
      if (tq4)
        g.add("inkling_kv_store_tq4", {view(src, rows), draftTable(i)}, p, {uint64_t(rows) * cfg_.kvHeads}, {128, 1, 1});
      else
        g.add("inkling_kv_store", {view(src, rows), draftTable(i)}, p, {ceilDiv(uint64_t(rows) * kvw, 256)});
    }
  }
  // Attention of up to 16 rows on the MMA kernel, split over key blocks and
  // merged (the merge adds the sink and, for TQ4, rotates back).
  // INKLING_ATTN_CHECK (analysis): see attnChecks_. True when it ran the visit's attention.
  bool attnCheck(CommandGraph &g, uint32_t visit, const InklingAttentionParams &p, const Act &q, const Act &r,
                 const Act &sinks, const Act &o, const Tensor &bias) {
    static const char *dir = std::getenv("INKLING_ATTN_CHECK");
    static const std::string visits = std::getenv("INKLING_ATTN_CHECK_VISITS") ? std::getenv("INKLING_ATTN_CHECK_VISITS") : "";
    // visits: numbers, "g" (every global visit), "s" (every sliding-window visit)
    const bool listed = ("," + visits + ",").find("," + std::to_string(visit) + ",") != std::string::npos ||
                        (("," + visits + ",").find(",g,") != std::string::npos && !visitSwa_[visit]) ||
                        (("," + visits + ",").find(",s,") != std::string::npos && visitSwa_[visit]);
    static const bool pfCheck = std::getenv("INKLING_PREFILL_CHECK") && std::atoi(std::getenv("INKLING_PREFILL_CHECK")) != 0;
    if (pfCheck) {
      static const uint32_t pfStart = std::getenv("INKLING_PREFILL_CHECK_START") ? uint32_t(std::atoi(std::getenv("INKLING_PREFILL_CHECK_START"))) : 1536u;
      if (!dir || verify_ || rows_ != 512 || start_ != pfStart || !listed || attnChecksWritten_)
        return false;
    } else if (!dir || !verify_ || rows_ > 8 || biasTable() || !listed || attnChecksWritten_)
      return false;
    const uint32_t H = cfg_.heads, keys = start_ + rows_;
    const uint32_t kvStart = p.window && start_ + 1 > p.window ? start_ + 1 - p.window : 0;
    const uint64_t qn = uint64_t(rows_) * H * 128, rn = uint64_t(rows_) * H * cfg_.relDim, sn = uint64_t(rows_) * H;
    const uint64_t kvn = uint64_t(keys - kvStart) * 2 * cfg_.kvHeads * 17;
    AttnCheck c{visit, rows_, start_, keys, p.window, p.extent, kvStart, 0, 0, 0, 0, 0, 0, 0, {}};
    c.q = 0;
    c.r = c.q + qn;
    c.s = c.r + rn;
    c.o0 = c.s + sn;
    c.o1 = c.o0 + qn;
    c.kv = c.o1 + qn;
    c.bias = c.kv + kvn;
    const uint64_t bn = uint64_t(p.extent) * cfg_.relDim;
    const uint64_t total = c.bias + bn;
    c.buffer = backend_.allocateBuffer(total * 4, BufferStorage::Shared, "inkling-attn-check");
    const MetalBuffer chk_ = c.buffer;
    auto copyAct = [&](const Act &a, uint32_t cols, uint64_t at) {
      InklingElementParams cp{rows_, cols, a.stride, 0, cols, 0};
      g.add("inkling_copy", {view(a), backend_.view(chk_, at * 4, uint64_t(rows_) * cols * 4)}, cp,
            {ceilDiv(uint64_t(rows_) * cols, 256)});
    };
    copyAct(q, H * 128, c.q);
    copyAct(r, H * cfg_.relDim, c.r);
    copyAct(sinks, H, c.s);
    if (pfCheck) {
      const uint32_t G = H / cfg_.kvHeads;
      InklingClipParams rp{rows_, H, 128, q.stride, 0, 0, 0};
      g.add("inkling_rotate_q", {view(q)}, rp, {uint64_t(rows_) * H}, {128, 1, 1});
      static const int v3eCheck = std::getenv("INKLING_NAX_V3E") ? std::atoi(std::getenv("INKLING_NAX_V3E")) : 1;
      for (bool v3e : {false, true}) {
        static const char *rowsEnv = std::getenv("INKLING_NAX_ROWS");
        uint32_t R = rowsEnv ? uint32_t(std::atoi(rowsEnv)) : (p.window ? 16u : 32u);
        std::string pipe = "inkling_attention_nax_tq4_g" + std::to_string(G) + "_r" + std::to_string(R);
        if (v3e) {
          if (v3eCheck == 2 && G == 3) { R = 16u; pipe = "inkling_attention_naxv3db_tq4_g3_r16"; }
          else if (v3eCheck == 3 && G == 3) { R = 24u; pipe = "inkling_attention_naxv3db_tq4_g3_r24"; }
          else if (v3eCheck == 4 && G == 3) { R = 32u; pipe = "inkling_attention_naxv3nr_tq4_g3_r32"; }
          else if (v3eCheck == 5 && G == 3) { R = p.window ? 16u : 24u; pipe = p.window ? "inkling_attention_naxv3db_tq4_g3_r16" : "inkling_attention_naxv3db_tq4_g3_r24"; }
          else if (v3eCheck == 6 && G == 3) { R = p.window ? 16u : 32u; pipe = p.window ? "inkling_attention_naxv3db_tq4_g3_r16" : "inkling_attention_naxv3nr_tq4_g3_r32"; }
          else if (v3eCheck == 7 && G == 3) { R = 16u; pipe = "inkling_attention_naxv3c_tq4_g3_r16"; }
          else if (v3eCheck == 8 && G == 3) { R = 16u; pipe = "inkling_attention_naxv3ep_tq4_g3_r16"; }
          else { pipe = "inkling_attention_naxv3e_tq4_g" + std::to_string(G) + "_r" + std::to_string(R); }
        }
        static const bool pairPd = std::getenv("INKLING_PREFILL_CHECK_PAIR") && std::string(std::getenv("INKLING_PREFILL_CHECK_PAIR")) == "pd";
        if (pairPd && !v3e && G == 3)
          pipe = "inkling_attention_naxv3e_tq4_g" + std::to_string(G) + "_r" + std::to_string(R);
        const uint64_t qhBytes = uint64_t(cfg_.kvHeads) * ceilDiv(rows_, R) * R * G * 128 * 2;
        if (!naxQ_ || naxQ_.sizeBytes() < qhBytes)
          naxQ_ = backend_.allocateBuffer(qhBytes, BufferStorage::Shared, "check-nax-q");
        InklingQHalfParams qp{rows_, H, cfg_.kvHeads, q.stride, R};
        g.add("inkling_q_half_nax", {view(q), naxQ_}, qp, {ceilDiv(qhBytes / 2, 256)}, {256, 1, 1});
        if (pairPd && v3e && p.window && R == 16 && G == 3) {
          const uint32_t keyFirst = p.start + 1 > p.window ? p.start + 1 - p.window : 0;
          const uint32_t pages = (p.start + rows_ - 1) / 32 + 1 - keyFirst / 32;
          const uint64_t pdBytes = uint64_t(2) * cfg_.kvHeads * pages * 32 * 128 * 2;
          if (!splitPart_)
            splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared, "inkling-split");
          if (pdBytes > splitPart_.sizeBytes())
            throw std::logic_error("window pages exceed the split workspace");
          const MetalBuffer kvd = backend_.view(splitPart_, 0, pdBytes);
          g.add("inkling_swa_window_decode_tq4", {kvTable(visit), kvd}, p, {ceilDiv(uint64_t(pages) * 32 * 16, 256), cfg_.kvHeads, 2}, {256, 1, 1});
          g.add("inkling_attention_naxv3epd_tq4_g3_r16", {naxQ_, kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o), kvd}, p,
                {ceilDiv(rows_, R), cfg_.kvHeads, 1}, {256, 1, 1});
          g.add("inkling_unrotate_o", {view(o)}, rp, {uint64_t(rows_) * H}, {128, 1, 1});
          copyAct(o, H * 128, c.o1);
          continue;
        }
        if (pairPd && v3e && !p.window && R == 16 && G == 3 && glbPd()) {
          addGlobalStripedPd(g, visit, p, r, bias, sinks, o, R);
          g.add("inkling_unrotate_o", {view(o)}, rp, {uint64_t(rows_) * H}, {128, 1, 1});
          copyAct(o, H * 128, c.o1);
          continue;
        }
        g.add(pipe, {naxQ_, kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o)}, p,
              {ceilDiv(rows_, R), cfg_.kvHeads, 1}, {256, 1, 1});
        g.add("inkling_unrotate_o", {view(o)}, rp, {uint64_t(rows_) * H}, {128, 1, 1});
        copyAct(o, H * 128, v3e ? c.o1 : c.o0);
      }
    } else {
      // the default kernel into o
      forceF24_ = 0;
      mmaSplitAttention(g, p, q, kvTable(visit), view(r), bias.buffer, view(sinks), o, rows_);
      copyAct(o, H * 128, c.o0);
      // q back (the default rotated it in place), then the fused-row tile into o
      {
        InklingElementParams cp{rows_, H * 128, H * 128, 0, q.stride, 0};
        g.add("inkling_copy", {backend_.view(chk_, c.q * 4, qn * 4), view(q)}, cp, {ceilDiv(qn, 256)});
      }
      forceF24_ = 1;
      mmaSplitAttention(g, p, q, kvTable(visit), view(r), bias.buffer, view(sinks), o, rows_);
      forceF24_ = -1;
      copyAct(o, H * 128, c.o1);
    }
    InklingKvRangeDumpParams dp{pagedKv(visit), kvStart, keys - kvStart, cfg_.kvHeads};
    g.add("inkling_kv_range_dump", {kvTable(visit), backend_.view(chk_, c.kv * 4, kvn * 4)}, dp, {ceilDiv(kvn, 256)});
    {
      InklingElementParams cp{1, uint32_t(bn), 0, 0, uint32_t(bn), 0};
      g.add("inkling_copy", {bias.buffer, backend_.view(chk_, c.bias * 4, bn * 4)}, cp, {ceilDiv(bn, 256)});
    }
    attnChecks_.push_back(c);
    return true;
  }
  // analysis: writes the checks of the last submitted verify forward
  void writeAttnChecks() {
    static const char *dir = std::getenv("INKLING_ATTN_CHECK");
    if (!dir || attnChecks_.empty())
      return;
    for (const auto &c : attnChecks_) {
      const auto *base = static_cast<const uint8_t *>(c.buffer.contents());
      const std::string stem = std::string(dir) + "/visit" + std::to_string(c.visit) + "-start" + std::to_string(c.start);
      FILE *f = std::fopen((stem + ".bin").c_str(), "wb");
      const uint64_t bytes = (c.bias + uint64_t(c.extent) * cfg_.relDim) * 4;
      std::fwrite(base, 1, bytes, f);
      std::fclose(f);
      FILE *j = std::fopen((stem + ".json").c_str(), "w");
      std::fprintf(j, "{\"kv_start\":%u,\"visit\":%u,\"rows\":%u,\"start\":%u,\"keys\":%u,\"window\":%u,\"extent\":%u,\"heads\":%u,"
                      "\"kv_heads\":%u,\"rel_dim\":%u,\"scale\":%.9g,\"q\":%llu,\"r\":%llu,\"s\":%llu,\"o0\":%llu,"
                      "\"o1\":%llu,\"kv\":%llu,\"bias\":%llu}\n",
                   c.kvStart, c.visit, c.rows, c.start, c.keys, c.window, c.extent, cfg_.heads, cfg_.kvHeads, cfg_.relDim,
                   1.0 / std::sqrt(double(cfg_.headDim)), (unsigned long long)c.q, (unsigned long long)c.r,
                   (unsigned long long)c.s, (unsigned long long)c.o0, (unsigned long long)c.o1, (unsigned long long)c.kv,
                   (unsigned long long)c.bias);
      std::fclose(j);
    }
    attnChecks_.clear();
    attnChecksWritten_ = true;
  }
  void mmaSplitAttention(CommandGraph &g, InklingAttentionParams p, const Act &q, const MetalBuffer &table,
                         const MetalBuffer &rel, const MetalBuffer &relbias, const MetalBuffer &sinks, const Act &o,
                         uint32_t rows) {
    const bool tq4 = pages_->layout().format == justfit::kv::Format::TQ4;
    const uint32_t last = (p.flags & 2u) ? p.start + rows - 1 : p.start + rows - 1;
    const uint32_t span = p.window ? std::min(last + 1, p.window + 16) : last + 1;
    static const uint32_t perSplit = std::getenv("INKLING_MMA_BPS") ? uint32_t(std::atoi(std::getenv("INKLING_MMA_BPS"))) : 8u;
    p.splits = std::clamp<uint32_t>((span / 16 + perSplit - 1) / perSplit, 1, kMaxSplits);
    p.flags |= 4u;
    // INKLING_ATTN_TGCB=0: TQ4 codebook reads from constant memory (bit 12);
    // INKLING_ATTN_SPLIT_DIAG: diagnostic bits 8-10 (attribution only, wrong results)
    static const bool tgcb = !std::getenv("INKLING_ATTN_TGCB") || std::atoi(std::getenv("INKLING_ATTN_TGCB")) != 0;
    static const uint32_t splitDiag =
        std::getenv("INKLING_ATTN_SPLIT_DIAG") ? uint32_t(std::atoi(std::getenv("INKLING_ATTN_SPLIT_DIAG"))) & 7u : 0u;
    if (tgcb)
      p.flags |= 4096u;
    // rescale the running output only when a row maximum moved (bit 7: the
    // same bits; INKLING_ATTN_RESCALE_ALWAYS=1: every block), and the QK
    // products as independent chains (bit 14)
    static const bool rescaleAlways = std::getenv("INKLING_ATTN_RESCALE_ALWAYS") != nullptr;
    // (QK chains: no gain on M5, float order changes: analysis only, INKLING_ATTN_QK_CHAINS=1)
    static const bool qkChains = std::getenv("INKLING_ATTN_QK_CHAINS") && std::atoi(std::getenv("INKLING_ATTN_QK_CHAINS")) != 0;
    if (!rescaleAlways)
      p.flags |= 128u;
    if (qkChains)
      p.flags |= 16384u;
    p.flags |= splitDiag << 8;
    if (!splitPart_)
      splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared,
                                           "inkling-split");
    // Packed tiles for 9-15 rows: the G query heads of a KV head times the
    // rows fill 8-row tiles (ceil(G rows / 8) simdgroups instead of 2G
    // 16-row halves). M5 9 rows: attention 9.9 -> 7.9 ms at 12K, 30.8 -> 22.7
    // at 64K; at 8 rows or fewer, and at 16, one tile per head is faster.
    // INKLING_ATTN_PACK=0 disables, =2 packs every width.
    const uint32_t G = cfg_.heads / cfg_.kvHeads, packedTiles = (G * rows + 7) / 8;
    static const int pack = std::getenv("INKLING_ATTN_PACK") ? std::atoi(std::getenv("INKLING_ATTN_PACK")) : 1;
    uint64_t threads = (rows <= 8 ? 32ull : 64ull) * G;
    if (pack && packedTiles <= 6 && (pack == 2 || (rows > 8 && rows < 16))) {
      p.flags |= 64u;
      threads = 32ull * packedTiles;
    } else if (rows <= 8) {
      p.flags |= 8u;
      // INKLING_ATTN_WIDE=1 (analysis): 256 threads, the simdgroups past G decoding only
      // (M5 8-row verify: no gain at 2K, +0.5 ms at 22K)
      static const bool wide = std::getenv("INKLING_ATTN_WIDE") && std::atoi(std::getenv("INKLING_ATTN_WIDE")) != 0;
      if (wide && tq4) {
        p.flags |= 8192u;
        threads = 256;
      }
    }
    InklingClipParams rp{rows, cfg_.heads, 128, q.stride, 0, 0, 0};
    // Chain verify batches of <= 8 rows as one fused-row tile per KV head
    // (inkling_attn24.metal), 32-key pages over INKLING_F24_PPS pages a split
    // (4). M5 replay of 933 real 22K verify rounds: -6.8 % verify time; 22K
    // dumps vs FP64 as the MMA kernel. INKLING_ATTN_F24=0: the MMA kernel.
    static const bool f24env = !std::getenv("INKLING_ATTN_F24") || std::atoi(std::getenv("INKLING_ATTN_F24")) != 0;
    const bool f24 = forceF24_ >= 0 ? forceF24_ != 0 : f24env;
    const bool treeMask = (p.flags & 2048u) != 0;
    static const bool treeWideOn = [] {
      const char *flag = std::getenv("INKLING_DFLASH_TREE_WIDE_ATTN");
      return flag && std::atoi(flag) != 0;
    }();
    const bool treeWide = treeMask && treeWideOn && rows > 8 && rows <= 16;
    if (f24 && tq4 && (!treeMask || treeFastVerify()) && !(p.flags & (16u | 2u)) &&
        (G == 2 || G == 3) && (rows <= 8 || treeWide)) {
      auto np = p;
      np.flags &= ~(4u | 8u | 64u | 128u | 4096u | 8192u | 16384u);
      const uint32_t lastKey = p.start + rows - 1;
      const uint32_t firstKey = p.window && p.start + 1 > p.window ? p.start + 1 - p.window : 0;
      const uint32_t pages = lastKey / 32 - firstKey / 32 + 1;
      static const uint32_t pps = std::getenv("INKLING_F24_PPS") ? uint32_t(std::atoi(std::getenv("INKLING_F24_PPS"))) : 4u;
      np.splits = std::clamp<uint32_t>((pages + pps - 1) / pps, 1, kMaxSplits);
      static const bool wideSplit10 = [] {
        const char *flag = std::getenv("INKLING_DFLASH_WIDE_SPLIT10");
        return flag && std::atoi(flag) != 0;
      }();
      if (treeWide && !np.window && wideSplit10)
        np.splits = std::min(np.splits, 10u);

      g.add("inkling_rotate_q", {view(q, rows)}, rp, {uint64_t(rows) * cfg_.heads}, {128, 1, 1});
      // INKLING_F24_I8QK=1 (M5 private research, default off; kernels/shared/inkling_attn24_i8.metal): global visits
      // (no window) of G = 3 take S = Q K^T in int8 on the tensor units: each threadgroup quantizes its fused Q rows
      // (per-row scale) and maps each page's TQ4 codes to int8 in threadgroup memory (per-key scale from the stored
      // norm), then F24's softmax with the relative bias, V decode and PV; same pages, splits and merge, no extra
      // buffer. Not bit-identical to F24.
      static const bool i8qk = std::getenv("INKLING_F24_I8QK") && std::atoi(std::getenv("INKLING_F24_I8QK")) != 0;
      const std::string kernel = i8qk && G == 3 && !np.window ? "inkling_attention_f24i8_tq4_g3"
                                                              : "inkling_attention_f24_tq4_g" + std::to_string(G);
      g.add(treeWide ? kernel + "_tree_wide" : treeMask ? kernel + "_tree" : kernel,
            {view(q, rows), table, treeMask ? treeBuf_ : dummy_, rel, relbias, sinks, view(o, rows), splitPart_}, np,
            {treeWide ? 2u : 1u, cfg_.kvHeads, np.splits}, {256, 1, 1});
      g.add("inkling_attention_merge_tq4", {splitPart_, view(o, rows)}, np, {rows, cfg_.heads, 1}, {128, 1, 1});
      return;
    }
    // INKLING_VERIFY_NAX=1 (analysis): chain verify batches (no tree) on the tensor
    // units (inkling_attention_naxs_tq4: the prefill NAX tile over key-range
    // splits; M5 8-row verify 1.5 ms slower at 2K, 3.8 at 22K)
    static const bool verifyNax = std::getenv("INKLING_VERIFY_NAX") && std::atoi(std::getenv("INKLING_VERIFY_NAX")) != 0;
    if (verifyNax && tq4 && !(p.flags & (2048u | 16u)) && (G == 2 || G == 3) && rows <= 16 &&
        justfit::ops::gpuFamilyClass(backend_.capabilities().appleGpuFamily) == justfit::ops::GpuFamilyClass::Apple10) {
      constexpr uint32_t R = 16;
      auto np = p;
      np.flags &= ~(4u | 8u | 64u | 4096u | 8192u);
      const uint32_t lastKey = p.start + rows - 1;
      const uint32_t firstKey = p.window && p.start + 1 > p.window ? p.start + 1 - p.window : 0;
      const uint32_t pages = lastKey / 32 - firstKey / 32 + 1;
      static const uint32_t pps = std::getenv("INKLING_NAX_PPS") ? uint32_t(std::atoi(std::getenv("INKLING_NAX_PPS"))) : 4u;
      np.splits = std::clamp<uint32_t>((pages + pps - 1) / pps, 1, kMaxSplits);
      const uint64_t qhBytes = uint64_t(cfg_.kvHeads) * R * G * 128 * 2;
      if (!naxQ_ || naxQ_.sizeBytes() < qhBytes)
        naxQ_ = backend_.allocateBuffer(std::max<uint64_t>(qhBytes, uint64_t(cfg_.kvHeads) * ceilDiv(maxRows_, 32) * 32 * G * 128 * 2),
                                        BufferStorage::Shared, "inkling-nax-q");
      g.add("inkling_rotate_q", {view(q, rows)}, rp, {uint64_t(rows) * cfg_.heads}, {128, 1, 1});
      InklingQHalfParams qp{rows, cfg_.heads, cfg_.kvHeads, q.stride, R};
      g.add("inkling_q_half_nax", {view(q, rows), naxQ_}, qp, {ceilDiv(qhBytes / 2, 256)}, {256, 1, 1});
      g.add("inkling_attention_naxs_tq4_g" + std::to_string(G) + "_r16",
            {naxQ_, table, dummy_, rel, relbias, sinks, view(o, rows), splitPart_}, np, {1, cfg_.kvHeads, np.splits},
            {256, 1, 1});
      g.add("inkling_attention_merge_tq4", {splitPart_, view(o, rows)}, np, {rows, cfg_.heads, 1}, {128, 1, 1});
      return;
    }
    if (tq4)
      g.add("inkling_rotate_q", {view(q, rows)}, rp, {uint64_t(rows) * cfg_.heads}, {128, 1, 1});
    g.add(mmaKernel(tq4),
          {view(q, rows), table, (p.flags & 2048u) ? treeBuf_ : dummy_, rel, relbias, sinks, dummy_, splitPart_}, p,
          {1, cfg_.kvHeads, p.splits}, {threads, 1, 1});
    g.add(tq4 ? "inkling_attention_merge_tq4" : "inkling_attention_merge", {splitPart_, view(o, rows)}, p,
          {rows, cfg_.heads, 1}, {128, 1, 1});
  }
  void draftAttention(CommandGraph &g, uint32_t i, const Act &q, const Act &o, uint32_t pos) {
    InklingAttentionParams p{};
    p.kv = draftKv(i);
    p.rows = kDraftRows;
    p.heads = cfg_.heads;
    p.kv_heads = cfg_.kvHeads;
    p.head_dim = cfg_.headDim;
    p.rel_dim = 0;
    p.extent = 0;
    p.window = i == 1 ? 0 : 1024 + kDraftRows;
    p.start = pos;
    p.q_stride = q.stride;
    p.r_stride = 0;
    p.s_stride = 0;
    p.o_stride = o.stride;
    p.scale = 1.0f / std::sqrt(float(cfg_.headDim));
    const uint32_t keys = pos + kDraftRows;
    p.splits = std::clamp<uint32_t>(((p.window ? std::min(keys, p.window) : keys) + 255) / 256, 1, 64);
    p.flags = 3;
    if (!std::getenv("INKLING_NO_MMA") && (p.window ? std::min(pos + kDraftRows, p.window) : pos + kDraftRows) > (std::getenv("INKLING_DRAFT_MMA_MIN") ? uint32_t(std::atoi(std::getenv("INKLING_DRAFT_MMA_MIN"))) : 512u)) {
      mmaSplitAttention(g, p, q, draftTable(i), dummy_, dummy_, dummy_, o, kDraftRows);
      return;
    }
    const bool tq4 = pages_->layout().format == justfit::kv::Format::TQ4;
    g.add(tq4 ? "inkling_attention_split_tq4" : "inkling_attention_split",
          {view(q), draftTable(i), splitPart_, dummy_, dummy_, dummy_, view(o)}, p, {p.splits, cfg_.kvHeads, kDraftRows},
          {256, 1, 1});
    g.add(tq4 ? "inkling_attention_merge_tq4" : "inkling_attention_merge", {splitPart_, view(o)}, p,
          {kDraftRows, cfg_.heads, 1}, {128, 1, 1});
  }
  // The lm_head's float output rows [storage][outPadded]: the yf arena, else heap space (graphs outside a planned
  // forward; the caller's heap reset or the next forward frees it).
  MetalBuffer lmOutput(uint32_t storage, uint32_t outPadded) {
    const uint64_t floats = uint64_t(storage) * outPadded;
    if (yf_)
      return backend_.view(yf_, 0, floats * 4);
    if (heap_->placements)
      throw std::logic_error("lm_head output inside a planned forward");
    return heap_->view(heap_->alloc(floats), floats);
  }
  // Unsoftcapped lm_head rows into `out` (rows of cfg_.vocab floats).
  void lmHead(CommandGraph &g, const Act &x, uint32_t count, const MetalBuffer &out) {
    using namespace justfit::ops;
    const Dense &d = dense_.at("output.weight");
    // one decode lane per eight rows (verify argmax takes up to 16)
    const LinearPlan plan = linear_->decodePlan(d.proj32, (count + 7) / 8);
    const uint32_t storage = plan.storageRows();
    InklingCastParams c{count, storage, d.in, x.stride, d.in};
    g.add("inkling_to_bf16", {heap_->view(x.offset, uint64_t(count - 1) * x.stride + x.cols),
                              backend_.view(xb_, 0, uint64_t(storage) * d.in * 2)},
          c, {ceilDiv(uint64_t(storage) * d.in, 256)});
    LinearBuffers b{};
    b.input = backend_.view(xb_, 0, uint64_t(storage) * d.in * 2);
    const MetalBuffer yf = lmOutput(storage, d.outPadded);
    b.output = yf;
    b.scratch = scratch_;
    (void)linear_->add(g, b, d.proj32, plan);
    InklingElementParams cp{count, d.out, d.outPadded, 0, cfg_.vocab, 0};
    g.add("inkling_copy", {yf, out}, cp,
          {ceilDiv(uint64_t(count) * d.out, 256)});
  }

  // ---- DSpark weights ----
  static float bf16ToFloat(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  std::vector<float> readFloats(const jm::SafetensorsCheckpoint &ck, const std::string &name, uint64_t expected) {
    const jm::SourceTensor &t = ck.require(name);
    if (t.dtype != "BF16")
      throw std::runtime_error("DSpark tensor " + name + " is not BF16");
    uint64_t n = 1;
    for (uint64_t d : t.shape)
      n *= d;
    if (n != expected)
      throw std::runtime_error("DSpark tensor " + name + " has an unexpected shape");
    std::vector<uint16_t> raw(n);
    t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), n * 2});
    std::vector<float> out(n);
    for (uint64_t i = 0; i < n; ++i)
      out[i] = bf16ToFloat(raw[i]);
    return out;
  }
  static void toQ8(const float *x, uint64_t n, uint8_t *out) {
    for (uint64_t b = 0; b < n / 32; ++b) {
      float amax = 0;
      for (uint32_t i = 0; i < 32; ++i)
        amax = std::max(amax, std::fabs(x[b * 32 + i]));
      const float d = amax / 127.0f, inv = d ? 1.0f / d : 0.0f;
      _Float16 h = static_cast<_Float16>(d);
      std::memcpy(out + b * 34, &h, 2);
      for (uint32_t i = 0; i < 32; ++i)
        out[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(x[b * 32 + i] * inv)));
    }
  }
  MetalBuffer floatBuffer(const std::vector<float> &v, const char *label) {
    MetalBuffer b = backend_.allocateBuffer(v.size() * 4, BufferStorage::Shared, label);
    std::memcpy(b.contents(), v.data(), v.size() * 4);
    return b;
  }
  void floatTensor(const std::string &name, const std::vector<float> &v) {
    Tensor t;
    t.type = INKLING_FMT_F32;
    t.dims = {v.size()};
    t.buffer = floatBuffer(v, "dspark-f32");
    weights_[name] = std::move(t);
  }
  // A dense projection [out][in] from f32 rows, quantized to Q8_0 and
  // repacked for ops::Linear.
  void denseQ8(const std::string &name, const float *rows, uint32_t out, uint32_t in, uint64_t rowStride,
               justfit::ops::LinearScratchSize &scratch, uint32_t &maxIn, uint32_t &maxOut) {
    const uint32_t padded = (out + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    const uint64_t rowBytes = uint64_t(in) / 32 * 34;
    MetalBuffer raw = backend_.allocateBuffer(padded * rowBytes, BufferStorage::Shared, "dspark-raw");
    auto *bytes = static_cast<uint8_t *>(raw.contents());
    std::memset(bytes, 0, padded * rowBytes);
    for (uint32_t r = 0; r < out; ++r)
      toQ8(rows + r * rowStride, in, bytes + r * rowBytes);
    const auto &format = kQuantFormats[GGUF_FMT_Q80];
    const auto planes = jm::ggufPlaneBytes(format, padded, in);
    MetalBuffer dst = backend_.allocateBuffer(planes.plane0 + planes.meta, BufferStorage::Shared, name);
    GgufRepackParams p{padded, in, GGUF_FMT_Q80, static_cast<uint32_t>(rowBytes), 0, static_cast<uint32_t>(planes.plane0)};
    justfit::metal::ComputeDispatch dsp;
    dsp.pipelineName = "gguf_repack";
    dsp.buffers = {{0, raw}, {1, dst}};
    dsp.bytes = {{2, &p, sizeof p}};
    dsp.threadgroups = {uint64_t(padded) * (in / 32) / 256, 1, 1};
    dsp.threadsPerThreadgroup = {256, 1, 1};
    (void)backend_.submit(dsp);
    auto seg = justfit::ops::QuantizedSegment::planes(GGUF_FMT_Q80, padded, in, backend_.view(dst, 0, planes.plane0), {},
                                                      backend_.view(dst, planes.plane0, planes.meta));
    Dense d;
    d.in = in;
    d.out = out;
    d.outPadded = padded;
    d.proj = justfit::ops::Projection(padded, in, justfit::ops::BlockWeights{{seg}});
    d.proj32 = d.proj;
    d.proj32.destination = justfit::ops::FloatOutput::Float32;
    scratch.include(linear_->decodeScratchSize(d.proj.shape()));
    scratch.include(linear_->prefillScratchSize(d.proj.shape()));
    maxIn = std::max(maxIn, in);
    maxOut = std::max(maxOut, padded);
    dense_[name] = std::move(d);
  }
  void loadDrafter(justfit::ops::LinearScratchSize &scratch, uint32_t &maxIn, uint32_t &maxOut) {
    const auto t0 = std::chrono::steady_clock::now();
    jm::SafetensorsCheckpoint ck(draftDir_);
    const uint32_t W = cfg_.width;
    if (W != 2304 || cfg_.heads != 24 || cfg_.kvHeads != 8 || cfg_.headDim != 128)
      throw std::runtime_error("DSpark drafter geometry differs from the target");
    for (uint32_t i = 0; i < 3; ++i) {
      const std::string S = "layers." + std::to_string(i) + ".", L = "dspark." + std::to_string(i) + ".";
      struct Proj { const char *src, *dst; uint32_t out, in; };
      for (const Proj &p : {Proj{"self_attn.q_proj.weight", "q_proj", 3072, W}, Proj{"self_attn.k_proj.weight", "k_proj", 1024, W},
                            Proj{"self_attn.v_proj.weight", "v_proj", 1024, W},
                            Proj{"self_attn.k_proj_ctx.weight", "k_proj_ctx", 1024, W},
                            Proj{"self_attn.v_proj_ctx.weight", "v_proj_ctx", 1024, W},
                            Proj{"self_attn.o_proj.weight", "o_proj", W, 3072}, Proj{"mlp.gate_proj.weight", "gate_proj", 9216, W},
                            Proj{"mlp.up_proj.weight", "up_proj", 9216, W}, Proj{"mlp.down_proj.weight", "down_proj", W, 9216}}) {
        const auto v = readFloats(ck, S + p.src, uint64_t(p.out) * p.in);
        denseQ8(L + p.dst, v.data(), p.out, p.in, p.in, scratch, maxIn, maxOut);
      }
      floatTensor(L + "input_layernorm", readFloats(ck, S + "input_layernorm.weight", W));
      floatTensor(L + "post_attention_layernorm", readFloats(ck, S + "post_attention_layernorm.weight", W));
      floatTensor(L + "dflare_norm", readFloats(ck, S + "dflare_norm.weight", W));
      floatTensor(L + "q_norm", readFloats(ck, S + "self_attn.q_norm.weight", 128));
      floatTensor(L + "k_norm", readFloats(ck, S + "self_attn.k_norm.weight", 128));
      floatTensor(L + "k_norm_ctx", readFloats(ck, S + "self_attn.k_norm_ctx.weight", 128));
    }
    floatTensor("dspark.norm", readFloats(ck, "norm.weight", W));
    floatTensor("dspark.markov_norm", readFloats(ck, "markov_head.dflare_norm.weight", W));
    floatTensor("dspark.mask_embed", readFloats(ck, "mask_embed", W));
    dFuse_ = floatBuffer(readFloats(ck, "fuse_weight", 16), "dspark-fuse");
    // rnn_proj [768][5120]: the step part (columns 0..511) in f32, the context
    // part (512..5119, applied to [h_i; f_rnn]) as a Q8_0 projection.
    const auto rnn = readFloats(ck, "markov_head.rnn_proj.weight", 768ull * 5120);
    std::vector<float> ws(768ull * 512);
    for (uint32_t r = 0; r < 768; ++r)
      std::copy(rnn.begin() + r * 5120ull, rnn.begin() + r * 5120ull + 512, ws.begin() + r * 512ull);
    dWs_ = floatBuffer(ws, "dspark-ws");
    denseQ8("dspark.rnnC", rnn.data() + 512, 768, 4608, 5120, scratch, maxIn, maxOut);
    floatTensor("dspark.rnn_bias", readFloats(ck, "markov_head.rnn_proj.bias", 768));
    {
      const jm::SourceTensor &t = ck.require("markov_head.markov_w1.weight");
      if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != cfg_.vocab || t.shape[1] != 256)
        throw std::runtime_error("DSpark markov_w1 has an unexpected shape");
      dW1_ = backend_.allocateBuffer(uint64_t(cfg_.vocab) * 256 * 2, BufferStorage::Shared, "dspark-w1");
      t.read(0, {static_cast<uint8_t *>(dW1_.contents()), uint64_t(cfg_.vocab) * 256 * 2});
    }
    // fold = lm_head @ [hidden_out | b] (vocab x 257), lm_head dequantized
    // from the target's Q8_0 rows; stored as Q8_0 rows of 256 and an f32 bias.
    const auto ho = readFloats(ck, "markov_head.hidden_out.weight", uint64_t(W) * 256);
    const auto hb = readFloats(ck, "markov_head.hidden_out.bias", W);
    std::vector<float> B(uint64_t(W) * 257);
    for (uint32_t d = 0; d < W; ++d) {
      std::copy(ho.begin() + d * 256ull, ho.begin() + d * 256ull + 256, B.begin() + d * 257ull);
      B[d * 257ull + 256] = hb[d];
    }
    const jm::GgufTensor &lm = file_.require("output.weight");
    if (lm.type != INKLING_FMT_Q8_0 || lm.dims[0] != W || lm.dims[1] != cfg_.vocab)
      throw std::runtime_error("DSpark fold needs a Q8_0 lm_head");
    dFold_ = backend_.allocateBuffer(uint64_t(cfg_.vocab) * 8 * 34, BufferStorage::Shared, "dspark-fold");
    std::vector<float> foldB(cfg_.vocab);
    constexpr uint32_t kChunk = 4096;
    const uint64_t rowBytes = uint64_t(W) / 32 * 34;
    std::vector<uint8_t> raw(kChunk * rowBytes);
    std::vector<float> A(uint64_t(kChunk) * W), Cm(uint64_t(kChunk) * 257);
    for (uint32_t r0 = 0; r0 < cfg_.vocab; r0 += kChunk) {
      const uint32_t n = std::min(kChunk, cfg_.vocab - r0);
      source_.readData(lm.offset + uint64_t(r0) * rowBytes, {raw.data(), n * rowBytes});
      for (uint32_t r = 0; r < n; ++r)
        for (uint32_t b = 0; b < W / 32; ++b) {
          const uint8_t *blk = raw.data() + r * rowBytes + b * 34;
          _Float16 h;
          std::memcpy(&h, blk, 2);
          const float d = static_cast<float>(h);
          for (uint32_t i = 0; i < 32; ++i)
            A[uint64_t(r) * W + b * 32 + i] = d * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
        }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(n), 257, int(W), 1.0f, A.data(), int(W), B.data(), 257,
                  0.0f, Cm.data(), 257);
      auto *fold = static_cast<uint8_t *>(dFold_.contents());
      for (uint32_t r = 0; r < n; ++r) {
        toQ8(Cm.data() + uint64_t(r) * 257, 256, fold + uint64_t(r0 + r) * 8 * 34);
        foldB[r0 + r] = Cm[uint64_t(r) * 257 + 256];
      }
    }
    dFoldB_ = floatBuffer(foldB, "dspark-foldb");
    drafter_ = true;
    std::fprintf(stderr, "dspark: drafter loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  static std::string name(uint32_t layer, const char *suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
  }

  const Tensor &w(const std::string &n) const {
    auto it = weights_.find(n);
    if (it == weights_.end())
      throw std::runtime_error("missing tensor " + n);
    return it->second;
  }
  const Tensor *maybe(const std::string &n) const {
    auto it = weights_.find(n);
    return it == weights_.end() ? nullptr : &it->second;
  }

  // Debug (INKLING_DUMP_ROW=r): the residual stream of row r after the
  // embedding, every visit and the final norm, slot by slot in dumpBuffer().
  void dump(CommandGraph &g, const Act &x, uint32_t slot) {
    static const int row = std::getenv("INKLING_DUMP_ROW") ? std::atoi(std::getenv("INKLING_DUMP_ROW")) : -1;
    if (row < 0 || uint32_t(row) >= rows_ || verify_)
      return;
    if (!dump_)
      dump_ = backend_.allocateBuffer(64ull * cfg_.width * 4, BufferStorage::Shared, "inkling-dump");
    InklingElementParams p{1, cfg_.width, 0, 0, 0, 0};
    g.add("inkling_copy", {heap_->view(x.offset + uint64_t(row) * x.stride, cfg_.width),
                           backend_.view(dump_, uint64_t(slot) * cfg_.width * 4, uint64_t(cfg_.width) * 4)},
          p, {ceilDiv(uint64_t(cfg_.width), 256)});
  }

public:
  const float *dumpBuffer() const { return dump_ ? static_cast<const float *>(dump_.contents()) : nullptr; }
  // Debug (INKLING_TRACE_DRAFT): FNV-1a over the DSpark feature rows [0, rows).
  uint64_t featHash(uint32_t rows) const {
    if (!feat_)
      return 0;
    const auto *b = static_cast<const unsigned char *>(feat_.contents());
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < uint64_t(rows) * 4 * cfg_.width * 4; ++i)
      h = (h ^ b[i]) * 1099511628211ull;
    return h;
  }

  // The last draft's probability of each proposal (its softmax top probability).
  struct DraftLaneIn {
    Lane *lane = nullptr;
    MetalBuffer table;
    uint32_t anchor = 0, pos = 0;
  };
  struct DraftLaneOut {
    std::array<uint32_t, kDraftRows - 1> drafts{};
    std::array<float, kDraftRows - 1> probs{};
    // DFlash2 (v9): the lane's tree scores
    std::vector<uint32_t> candidates;
    std::vector<float> unary, edges;
    [[nodiscard]] bool hasScores() const noexcept { return !candidates.empty(); }
    [[nodiscard]] InklingDFlash::TreeScores scores() const {
      return {candidates.data(), unary.data(), edges.data()};
    }
  };
  std::vector<DraftLaneOut> draftManyDFlash(const std::vector<DraftLaneIn> &in, const justfit::kv::PageStorage &pages) {
    const uint32_t L = uint32_t(in.size()), R = L * kDraftRows, W = cfg_.width;
    if (!dflash_ || !L || L > dflash_->lanes())
      throw std::logic_error("draftManyDFlash takes 1..lanes DFlash2 lanes");
    pages_ = &pages;
    heap_->reset(0);
    rows_ = R;
    CommandGraph g;
    const Act x0 = alloc(W);
    std::vector<uint32_t> ids(R, kInklingDFlashMask), anchors, positions;
    std::vector<MetalBuffer> rings;
    for (uint32_t l = 0; l < L; ++l) {
      ids[l * kDraftRows] = in[l].anchor;
      anchors.push_back(in[l].anchor);
      positions.push_back(in[l].pos);
      rings.push_back(in[l].lane->dflashRing);
    }
    std::memcpy(tokens_.contents(), ids.data(), R * 4);
    if (hostEmbedRows()) {
      embedRows(ids.data(), R, x0);
    } else {
      InklingEmbedParams p{R, W};
      g.add("inkling_embed_q8", {tokens_, w("token_embd.weight").buffer, view(x0)}, p, {ceilDiv(uint64_t(R) * W, 256)});
    }
    rmsnorm(g, x0, x0, &w("token_embd_norm.weight"), cfg_.eps);
    dflash_->proposeMany(g, view(x0), rings, anchors, positions);
    submit(g);
    std::vector<DraftLaneOut> out(L);
    for (uint32_t l = 0; l < L; ++l) {
      auto s = dflash_->laneScores(l, L);
      out[l].drafts = s.proposals;
      out[l].candidates = std::move(s.candidates);
      out[l].unary = std::move(s.unary);
      out[l].edges = std::move(s.edges);
    }
    return out;
  }
  std::vector<DraftLaneOut> draftMany(const std::vector<DraftLaneIn> &in, const justfit::kv::PageStorage &pages,
                                      float stopTau) {
    const uint32_t L = uint32_t(in.size()), R = L * kDraftRows, W = cfg_.width, D = kDraftRows - 1;
    if (!L || R > kSharedRows || dflash_ || !drafter_)
      throw std::logic_error("draftMany takes 1..4 DSpark lanes");
    if (!feat_)
      allocateArenas();
    if (!laneTok_) {
      laneTok_ = backend_.allocateBuffer(uint64_t(kSharedRows / kDraftRows) * 256, BufferStorage::Shared, "dspark-lane-tokens");
      laneState_ = backend_.allocateBuffer(uint64_t(kSharedRows / kDraftRows) * 2048, BufferStorage::Shared, "dspark-lane-state");
    }
    if (!dRaw_)
      dRaw_ = backend_.allocateBuffer(3 * 256 * 4, BufferStorage::Shared, "dspark-markov-raw");
    pages_ = &pages;
    heap_->reset(0);
    rows_ = R;
    auto rowsOf = [&](const Act &a, uint32_t l, uint32_t per = kDraftRows) {
      return Act{a.offset + uint64_t(l) * per * a.stride, a.cols, a.stride};
    };
    auto onLane = [&](uint32_t l) {
      lane_ = in[l].lane;
      table_ = in[l].table;
      rows_ = kDraftRows;
    };
    CommandGraph g;
    const Act x0 = alloc(W);
    auto *ids = static_cast<uint32_t *>(tokens_.contents());
    for (uint32_t l = 0; l < L; ++l) {
      ids[l] = in[l].anchor;
      const Act row = rowsOf(x0, l);
      if (hostEmbedRows()) {
        embedRows(&in[l].anchor, 1, row);
      } else {
        InklingEmbedParams p{1, W};
        g.add("inkling_embed_q8", {backend_.view(tokens_, uint64_t(l) * 4, 4), w("token_embd.weight").buffer, view(row, 1)}, p,
              {ceilDiv(W, 256)});
      }
      rmsnorm(g, row, row, &w("token_embd_norm.weight"), cfg_.eps, 1);
      InklingElementParams c{kDraftRows - 1, W, 0, 0, W, 0};
      g.add("inkling_copy", {w("dspark.mask_embed").buffer, heap_->view(row.offset + W, uint64_t(kDraftRows - 1) * W)}, c,
            {ceilDiv(uint64_t(kDraftRows - 1) * W, 256)});
    }
    Act res = x0, x = x0;
    for (uint32_t i = 0; i < 3; ++i) {
      const std::string Ln = "dspark." + std::to_string(i) + ".";
      rows_ = R;
      Act s = x;
      if (i) {
        s = alloc(W);
        add(g, x, res, s);
      }
      res = s;
      const Act a = alloc(W);
      rmsnorm(g, s, a, &w(Ln + "input_layernorm"), 1e-6f);
      const Act q = alloc(3072), k = alloc(1024), v = alloc(1024), o = alloc(3072);
      project(g, a, R, Ln + "q_proj", q);
      project(g, a, R, Ln + "k_proj", k);
      project(g, a, R, Ln + "v_proj", v);
      for (uint32_t l = 0; l < L; ++l) {
        onLane(l);
        headNormRope(g, rowsOf(q, l), kDraftRows, cfg_.heads, w(Ln + "q_norm"), in[l].pos);
        headNormRope(g, rowsOf(k, l), kDraftRows, cfg_.kvHeads, w(Ln + "k_norm"), in[l].pos);
        draftStore(g, i, rowsOf(k, l), rowsOf(v, l), kDraftRows, in[l].pos);
        draftAttention(g, i, rowsOf(q, l), rowsOf(o, l), in[l].pos);
      }
      rows_ = R;
      const Act xo = alloc(W);
      project(g, o, R, Ln + "o_proj", xo);
      const Act s2 = alloc(W);
      add(g, xo, res, s2);
      res = s2;
      const Act t = alloc(W);
      rmsnorm(g, s2, t, &w(Ln + "post_attention_layernorm"), 1e-6f);
      const Act gt = alloc(9216), up = alloc(9216);
      project(g, t, R, Ln + "gate_proj", gt);
      project(g, t, R, Ln + "up_proj", up);
      InklingElementParams sp{R, 9216, 0, 0, 0, 0};
      g.add("dspark_swiglu", {view(gt), view(up), view(gt)}, sp, {ceilDiv(uint64_t(R) * 9216, 256)});
      x = alloc(W);
      project(g, gt, R, Ln + "down_proj", x);
    }
    const Act h = alloc(W);
    add(g, x, res, h);
    rmsnorm(g, h, h, &w("dspark.norm"), 1e-6f);
    // per lane: rows 1..7 of its block output (the lm head input, contiguous) and [h_i; f_rnn] for rnnC
    const Act hd = alloc(W, D * L);
    const Act cat{heap_->alloc(uint64_t(D) * L * 2 * W), 2 * W, 2 * W};
    for (uint32_t l = 0; l < L; ++l) {
      const Act hl = rowsOf(h, l), frnn = alloc(W, 1);
      fuse(g, in[l].lane->lastFeat, 1, 3, w("dspark.markov_norm"), frnn);
      InklingElementParams ch{D, W, W, 0, W, 0};
      g.add("inkling_copy", {heap_->view(hl.offset + W, uint64_t(D) * W), heap_->view(hd.offset + uint64_t(l) * D * W, uint64_t(D) * W)},
            ch, {ceilDiv(uint64_t(D) * W, 256)});
      const uint64_t c0 = cat.offset + uint64_t(l) * D * 2 * W;
      InklingElementParams c1{D, W, W, 0, 2 * W, 0};
      g.add("inkling_copy", {heap_->view(hl.offset + W, uint64_t(D) * W), heap_->view(c0, uint64_t(D) * 2 * W)}, c1,
            {ceilDiv(uint64_t(D) * W, 256)});
      InklingElementParams c2{D, W, 0, 0, 2 * W, 0};
      g.add("inkling_copy", {heap_->view(frnn.offset, W), heap_->view(c0 + W, uint64_t(D) * 2 * W - W)}, c2,
            {ceilDiv(uint64_t(D) * W, 256)});
    }
    const Act C = alloc(768, D * L);
    project(g, cat, D * L, "dspark.rnnC", C);
    lmHead(g, hd, D * L, dlogits_);
    std::memset(laneState_.contents(), 0, laneState_.sizeBytes());
    const uint32_t partials = static_cast<uint32_t>(ceilDiv(cfg_.vocabUnpadded, 1024));
    static const bool markovSplit = !std::getenv("INKLING_MARKOV_SPLIT") || std::atoi(std::getenv("INKLING_MARKOV_SPLIT")) != 0;
    for (uint32_t l = 0; l < L; ++l) {
      auto *words = static_cast<uint32_t *>(laneTok_.contents()) + l * 64;
      std::memset(words, 0, 256);
      words[0] = in[l].anchor;
      const float one = 1.0f;
      std::memcpy(&words[40], &one, 4);
      const MetalBuffer state = backend_.view(laneState_, uint64_t(l) * 2048, 1024),
                        latent = backend_.view(laneState_, uint64_t(l) * 2048 + 1024, 1024);
      const MetalBuffer prev = backend_.view(laneTok_, uint64_t(l) * 256, 4), drafts = backend_.view(laneTok_, uint64_t(l) * 256 + 4, 64);
      const MetalBuffer stop = backend_.view(laneTok_, uint64_t(l) * 256 + 160, 8);
      const Act Cl = rowsOf(C, l, D);
      for (uint32_t step = 0; step < D; ++step) {
        DsparkMarkovParams mp{step, 768, 256};
        if (markovSplit) {
          g.add("dspark_markov_raw", {state, dRaw_, dW1_, prev, dWs_, view(Cl, D), w("dspark.rnn_bias").buffer, stop}, mp,
                {3 * 256 / 8}, {256, 1, 1});
          g.add("dspark_markov_combine", {state, latent, dRaw_, stop}, mp, {1}, {256, 1, 1});
        } else
          g.add("dspark_markov_step", {state, latent, dW1_, prev, dWs_, view(Cl, D), w("dspark.rnn_bias").buffer, stop}, mp,
                {1}, {256, 1, 1});
        const uint32_t row = l * D + step;
        InklingLinearParams lp{1, 256, cfg_.vocab, INKLING_FMT_Q8_0, 256, cfg_.vocab, 1, 1, 0};
        g.add("inkling_linear_vec_gated",
              {latent, dFold_, backend_.view(dlogits_, uint64_t(row) * cfg_.vocab * 4, uint64_t(cfg_.vocab) * 4), stop},
              lp, {ceilDiv(cfg_.vocab, 8), 1, 1}, {64, 1, 1});
        DsparkArgmaxParams ap{cfg_.vocabUnpadded, cfg_.vocab, row, partials, cfg_.softcap, step, stopTau};
        g.add("dspark_argmax_partial", {dlogits_, dFoldB_, dpartial_, stop}, ap, {partials}, {256, 1, 1});
        g.add("dspark_argmax_final", {dpartial_, prev, drafts, stop}, ap, {1}, {32, 1, 1});
      }
    }
    submit(g);
    std::vector<DraftLaneOut> out(L);
    for (uint32_t l = 0; l < L; ++l) {
      const auto *words = static_cast<const uint32_t *>(laneTok_.contents()) + l * 64;
      std::memcpy(out[l].drafts.data(), words + 1, sizeof out[l].drafts);
      std::memcpy(out[l].probs.data(), words + 9, sizeof out[l].probs);
    }
    lane_ = nullptr;
    return out;
  }
  MetalBuffer laneTok_, laneState_;
  std::array<float, kDraftRows - 1> draftProbs() const {
    std::array<float, kDraftRows - 1> out{};
    std::memcpy(out.data(), static_cast<const uint32_t *>(dtokens_.contents()) + 1 + 8, sizeof out);
    return out;
  }
  // Analysis: K (or V) of `rows` positions from `start` of a visit, after the last forward (BFloat16 KV only).
  std::vector<float> dumpKv(uint32_t visit, uint32_t start, uint32_t rows, bool values) {
    if (pages_->layout().format != justfit::kv::Format::BFloat16)
      throw std::logic_error("dumpKv needs BFloat16 KV");
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim;
    MetalBuffer out = backend_.allocateBuffer(uint64_t(rows) * kvw * 4, BufferStorage::Shared, "inkling-kv-dump");
    CommandGraph g;
    InklingKvStoreParams p{pagedKv(visit), values ? 1u : 0u, rows, kvw, start, 0, 0};
    g.add("inkling_kv_dump", {kvTable(visit), out}, p, {ceilDiv(uint64_t(rows) * kvw, 256)});
    submit(g);
    const float *f = static_cast<const float *>(out.contents());
    return {f, f + uint64_t(rows) * kvw};
  }
  [[nodiscard]] bool visitIsSwa(uint32_t visit) const { return visitSwa_[visit]; }
  // Analysis: the draft's softmax probability of its own top token at `step` (CPU).
  float draftTopProb(uint32_t step) const {
    const float *l = static_cast<const float *>(dlogits_.contents()) + uint64_t(step) * cfg_.vocab;
    const float *b = static_cast<const float *>(dFoldB_.contents());
    float mx = -INFINITY;
    for (uint32_t v = 0; v < cfg_.vocabUnpadded; ++v)
      mx = std::max(mx, cfg_.softcap * std::tanh((l[v] + b[v]) / cfg_.softcap));
    double z = 0;
    for (uint32_t v = 0; v < cfg_.vocabUnpadded; ++v)
      z += std::exp(double(cfg_.softcap * std::tanh((l[v] + b[v]) / cfg_.softcap) - mx));
    return float(1.0 / z);
  }
  // Analysis: the k best tokens of the last draft's step `step` with their
  // softmax probabilities (softcapped, as the argmax kernels; CPU).
  std::vector<std::pair<uint32_t, float>> draftTopK(uint32_t step, uint32_t k) const {
    const float *l = static_cast<const float *>(dlogits_.contents()) + uint64_t(step) * cfg_.vocab;
    const float *b = static_cast<const float *>(dFoldB_.contents());
    std::vector<float> x(cfg_.vocabUnpadded);
    float mx = -INFINITY;
    for (uint32_t v = 0; v < cfg_.vocabUnpadded; ++v)
      mx = std::max(mx, x[v] = cfg_.softcap * std::tanh((l[v] + b[v]) / cfg_.softcap));
    double z = 0;
    std::vector<std::pair<float, uint32_t>> best;
    for (uint32_t v = 0; v < cfg_.vocabUnpadded; ++v) {
      z += std::exp(double(x[v] - mx));
      if (best.size() < k || x[v] > best.back().first) {
        best.push_back({x[v], v});
        std::sort(best.begin(), best.end(), [](auto &a, auto &c) { return a.first > c.first; });
        if (best.size() > k)
          best.pop_back();
      }
    }
    std::vector<std::pair<uint32_t, float>> out;
    for (auto &e : best)
      out.push_back({e.second, float(std::exp(double(e.first - mx)) / z)});
    return out;
  }
  // Analysis: the k best tokens of the last draft's step `step` (CPU, from the logits buffer).
  std::vector<uint32_t> draftTop(uint32_t step, uint32_t k) const {
    const float *l = static_cast<const float *>(dlogits_.contents()) + uint64_t(step) * cfg_.vocab;
    const float *b = static_cast<const float *>(dFoldB_.contents());
    std::vector<std::pair<float, uint32_t>> best;
    for (uint32_t v = 0; v < cfg_.vocabUnpadded; ++v) {
      const float x = l[v] + b[v];
      if (best.size() < k || x > best.back().first) {
        best.push_back({x, v});
        std::sort(best.begin(), best.end(), [](auto &a, auto &c) { return a.first > c.first; });
        if (best.size() > k)
          best.pop_back();
      }
    }
    std::vector<uint32_t> out;
    for (auto &e : best)
      out.push_back(e.second);
    return out;
  }

private:
  Act alloc(uint32_t cols, uint32_t rows = 0) {
    rows = rows ? rows : rows_;
    return {heap_->alloc(uint64_t(rows) * cols), cols, cols};
  }
  MetalBuffer view(const Act &a, uint32_t rows = 0) const {
    rows = rows ? rows : rows_;
    return heap_->view(a.offset, uint64_t(rows - 1) * a.stride + a.cols);
  }

  static bool heapLive() {
    static const bool on = std::getenv("INKLING_HEAP_LIVE") && std::atoi(std::getenv("INKLING_HEAP_LIVE")) != 0;
    return on;
  }
  static bool glbPd() {
    static const bool on = std::getenv("INKLING_GLB_PD") && std::atoi(std::getenv("INKLING_GLB_PD")) != 0;
    return on;
  }
  static uint32_t glbPdStripePages(uint32_t maxPages) {
    static const uint32_t req = std::getenv("INKLING_GLB_PD_STRIPE") ? uint32_t(std::atoi(std::getenv("INKLING_GLB_PD_STRIPE"))) : 128u;
    return std::clamp<uint32_t>(req, 16u, maxPages);
  }
  void addGlobalStripedPd(CommandGraph &g, uint32_t visit, const InklingAttentionParams &p, const Act &r,
                          const Tensor &bias, const Act &sinks, const Act &o, uint32_t R) {
    if (!splitPart_)
      splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared, "inkling-split");
    const uint32_t rowsPad = ceilDiv(rows_, R) * R;
    const uint64_t mlBytes = ceilDiv(uint64_t(rowsPad) * cfg_.heads * 2 * 4, 256) * 256;
    const uint64_t pageBytes = uint64_t(2) * cfg_.kvHeads * 32 * 128 * 2;
    if (mlBytes + 16 * pageBytes > splitPart_.sizeBytes())
      throw std::logic_error("global striped PD state exceeds split workspace");
    const uint32_t maxPages = static_cast<uint32_t>((splitPart_.sizeBytes() - mlBytes) / pageBytes);
    const uint32_t S = glbPdStripePages(maxPages);
    const uint32_t totalPages = (p.start + rows_ - 1) / 32 + 1;
    const MetalBuffer mlBuf = backend_.view(splitPart_, splitPart_.sizeBytes() - mlBytes, mlBytes);
    for (uint32_t pf = 0; pf < totalPages; pf += S) {
      const uint32_t spages = std::min(S, totalPages - pf);
      const MetalBuffer kvd = backend_.view(splitPart_, 0, uint64_t(spages) * pageBytes);
      InklingGlbStripeParams sp{p, pf, spages, totalPages, 0u};
      g.add("inkling_glb_stripe_decode_tq4", {kvTable(visit), kvd}, sp,
            {ceilDiv(uint64_t(spages) * 32 * 16, 256), cfg_.kvHeads, 2}, {256, 1, 1});
      g.add("inkling_attention_naxv3epd_glb_tq4_g3_r16",
            {naxQ_, kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o), kvd, mlBuf}, sp,
            {ceilDiv(rows_, R), cfg_.kvHeads, 1}, {256, 1, 1});
    }
  }
  void submit(CommandGraph &g) {
    noteHeap(verify_ ? "verify/draft graph" : "graph");
    if (liveLog_ && heap_->allocLog) {
      // liveness audit: each dispatch's heap views (byte offset, bytes) in order
      heap_->allocLog = nullptr;
      heap_->clock = nullptr;
      const auto *base = static_cast<const char *>(heap_->buffer().contents());
      const uint64_t cap = heap_->capacity() * 4;
      liveUses_.clear();
      liveNames_.clear();
      for (const auto &d : g.dispatches()) {
        liveNames_.push_back(d.pipelineName);
        std::vector<std::pair<uint64_t, uint64_t>> u;
        for (const auto &b : d.buffers) {
          const auto *c = static_cast<const char *>(b.buffer.contents());
          if (!c || c < base || c >= base + cap)
            continue;
          if (c == base && b.buffer.sizeBytes() >= cap && !d.bytes.empty()) {
            // the whole heap bound, offsets in the parameters: the ranges the kernel actually touches
            const void *pp = d.bytes[0].data;
            if (d.pipelineName.rfind("inkling_mix", 0) == 0) {
              const auto &mp = *static_cast<const InklingMixParams *>(pp);
              for (uint32_t i = 0; i < mp.sources; ++i)
                u.push_back({uint64_t(mp.source_offset[i]) * 4, uint64_t(mp.rows) * mp.width * 4});
              u.push_back({uint64_t(mp.out_offset) * 4, uint64_t(mp.rows) * mp.queries * mp.width * 4});
              continue;
            }
            if (d.pipelineName.rfind("inkling_from_bf16_multi", 0) == 0) {
              const auto &cp = *static_cast<const InklingCastMultiParams *>(pp);
              for (uint32_t t = 0; t < cp.targets; ++t)
                u.push_back({uint64_t(cp.dst[t]) * 4, (uint64_t(cp.rows - 1) * cp.dst_stride[t] + cp.cols[t]) * 4});
              continue;
            }
            if (d.pipelineName == "inkling_ctrlb_norm" || d.pipelineName.starts_with("inkling_ctrlb_apply")) {
              const auto &cp = *static_cast<const InklingCtrlBatchParams *>(pp);
              for (uint32_t j = 0; j < cp.n; ++j) {
                u.push_back({uint64_t(cp.x_off[j]) * 4, (uint64_t(cp.rows - 1) * cp.x_stride + cp.width) * 4});
                u.push_back({uint64_t(cp.m_off[j]) * 4, (uint64_t(cp.rows - 1) * cp.m_stride + cp.width) * 4});
                if (d.pipelineName.starts_with("inkling_ctrlb_apply"))
                  u.push_back({uint64_t(cp.y_off[j]) * 4, (uint64_t(cp.rows - 1) * cp.y_stride + cp.width) * 4});
              }
              continue;
            }
            unknownHeapBinding_ = d.pipelineName;
            std::fprintf(stderr, "liveness: %s binds the whole heap\n", d.pipelineName.c_str());
          }
          u.push_back({uint64_t(c - base), b.buffer.sizeBytes()});
        }
        liveUses_.push_back(std::move(u));
      }
    }
    if (dryRun_) // fitHeap: graphs are built for their heap use only
      return;
    static const bool stackEvidence = std::getenv("INKLING_STACK_EVIDENCE") != nullptr;
    // The diagnostic records actual dispatches in the submitted graph.
    const uint32_t evidenceMask = treeFastVerify() && usesDFlash() ? 59u : 7u;
    if (stackEvidence && (stackSeen_ & evidenceMask) != evidenceMask) {
      for (const auto &d : g.dispatches()) {
        const uint32_t bit = d.pipelineName == "inkling_moe_gu_sgu" ? 1u
                             : d.pipelineName == "inkling_moe_dn_sgd" ? 2u
                             : d.pipelineName == "inkling_attention_f24i8_tq4_g3" ? 4u
                             : d.pipelineName == "inkling_attention_f24i8_tq4_g3_tree" ? 8u
                             : d.pipelineName == "inkling_conv_tree_rows" ? 16u
                             : d.pipelineName == "inkling_conv_commit_tree_all" ? 32u : 0u;
        if (bit && !(stackSeen_ & bit)) {
          stackSeen_ |= bit;
          std::fprintf(stderr, "STACK_DISPATCH %s rows=%u\n", d.pipelineName.c_str(), rows_);
        }
      }
    }
    if (profile_) {
      // INKLING_DISPATCH_LIST=file (analysis): each profiled dispatch in order with its grid and GPU time
      static FILE *defaultList = std::getenv("INKLING_DISPATCH_LIST") ? std::fopen(std::getenv("INKLING_DISPATCH_LIST"), "w") : nullptr;
      FILE *list = splash174Dispatch ? splash174Dispatch : defaultList;
      if (list)
        std::fprintf(list, "# graph %zu dispatches, %u rows\n", g.dispatches().size(), rows_);
      for (const auto &d : g.dispatches()) {
        const auto timing = backend_.submit(d);
        if (list)
          std::fprintf(list, "%s %llu,%llu,%llu %llu %.4f\n", d.pipelineName.c_str(),
                       (unsigned long long)d.threadgroups.x, (unsigned long long)d.threadgroups.y,
                       (unsigned long long)d.threadgroups.z, (unsigned long long)d.threadsPerThreadgroup.x,
                       timing.gpuSeconds * 1e3);
        if (moeCapture_ && d.pipelineName == "moe_group_routes" && !moeCaptureIps_.empty()) {
          // analysis (probe moeab): a visit's routed experts, weights and bf16 rows
          MoeCapture c;
          c.ip = moeCaptureIps_.front();
          moeCaptureIps_.erase(moeCaptureIps_.begin());
          c.rows = rows_;
          const uint64_t routes = uint64_t(rows_) * (cfg_.topK + 1), xb = uint64_t(rows_) * cfg_.width;
          const auto *sel = static_cast<const uint32_t *>(moeSel_.contents());
          const auto *wt = static_cast<const float *>(moeW_.contents());
          const auto *x = static_cast<const uint16_t *>(moeXb_.contents());
          c.sel.assign(sel, sel + routes);
          c.w.assign(wt, wt + routes);
          c.xb.assign(x, x + xb);
          moeCapture_->push_back(std::move(c));
        }
        if (routeLog_ && d.pipelineName == "inkling_route") {
          // analysis (probe replay): each visit's routed expert ids, row by row
          const auto *ids = static_cast<const uint32_t *>(moeSel_.contents());
          std::vector<uint32_t> visit;
          for (uint32_t r = 0; r < rows_; ++r)
            visit.insert(visit.end(), ids + uint64_t(r) * (cfg_.topK + 1), ids + uint64_t(r) * (cfg_.topK + 1) + cfg_.topK);
          routeLog_->push_back(std::move(visit));
        }
        if (d.pipelineName == "inkling_drop_tiles" || (d.pipelineName == "moe_group_routes" && std::getenv("INKLING_KEEP_SHARED_TILES"))) {
          const uint32_t tiles = *static_cast<const uint32_t *>(moeTileCount_.contents());
          profileTiles_ += tiles;
          profileExpertBytes_ += double(tiles) * moeTileBytes_;
        }
        std::string tag;
        if ((d.pipelineName.rfind("moe_expert", 0) == 0 || d.pipelineName.rfind("inkling_moe_rowdot", 0) == 0 || d.pipelineName.rfind("inkling_moe_gguf", 0) == 0) && !d.bytes.empty()) {
          MoeGgufExpertParams ep;
          std::memcpy(&ep, d.bytes.front().data, sizeof ep);
          const double bpw = ep.routed_format == GGUF_FMT_Q80 ? 8.5 : 4.5;
          const uint32_t tiles = *static_cast<const uint32_t *>(moeTileCount_.contents());
          tag = std::string(ep.routed_format == GGUF_FMT_Q80 ? " q8" : " iq4nl") + " in" + std::to_string(ep.input_size);
          profileBytes_[d.pipelineName + tag] += double(tiles) * ep.output_size * ep.input_size * bpw / 8;
        }
        if (const std::string c = attnClass(d); !c.empty())
          tag += " " + c;
        auto &entry = profileTotals_[d.pipelineName + (d.pipelineName == "inkling_linear" ? linearTag(d) : "") + tag];
        entry.first += timing.gpuSeconds;
        entry.second += 1;
      }
      return;
    }
    static const bool timing = std::getenv("INKLING_TIME") != nullptr;
    const auto t1 = std::chrono::steady_clock::now();
    static const char *skipPipes = std::getenv("INKLING_DEBUG_SKIP_PIPES"); // timing experiments only
    if (skipPipes && verify_ && timeThis_) {
      std::vector<justfit::metal::ComputeDispatch> kept;
      for (const auto &d : g.dispatches()) {
        bool skip = false;
        for (const char *a = skipPipes; *a;) {
          const char *e = std::strchr(a, ',');
          const std::string tok(a, e ? e - a : std::strlen(a));
          if (!tok.empty() && d.pipelineName.find(tok) != std::string::npos)
            skip = true;
          a = e ? e + 1 : a + std::strlen(a);
        }
        if (!skip)
          kept.push_back(d);
        static const char *dup = std::getenv("INKLING_DEBUG_DUP_PIPES"); // re-run idempotent kernels: their cost
        const std::string cls = attnClass(d);
        if (dup && !skip && (std::strstr(dup, d.pipelineName.c_str()) || (!cls.empty() && std::strstr(dup, cls.c_str()))))
          kept.push_back(d);
      }
      const auto s1 = std::chrono::steady_clock::now();
      auto t = backend_.submitCommandAsync(std::span<const justfit::metal::ComputeDispatch>(kept));
      (void)t.wait();
      if (++timeCount_ % 10 == 0)
        std::fprintf(stderr, "kept %zu of %zu dispatches: %.2f ms\n", kept.size(), g.dispatches().size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s1).count());
      return;
    }
    auto ticket = backend_.submitCommandAsync(g.command());
    const auto t2 = std::chrono::steady_clock::now();
    splash174GpuMs += ticket.wait().gpuSeconds * 1e3;
    if (timing && timeThis_) {
      const auto t3 = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      timeBuild_ += ms(graphStart_, t1);
      timeEncode_ += ms(t1, t2);
      timeWait_ += ms(t2, t3);
      if (++timeCount_ % 64 == 0)
        std::fprintf(stderr, "inkling time per submit (%zu dispatches): build %.2f encode %.2f wait %.2f ms\n",
                     g.dispatches().size(), timeBuild_ / 64, timeEncode_ / 64, timeWait_ / 64),
            timeBuild_ = timeEncode_ = timeWait_ = 0;
    }
  }
  bool fuseArgmax_ = false;
  // analysis (INKLING_ATTN_CHECK=dir, INKLING_ATTN_CHECK_VISITS=v,v..): in a verify
  // forward, the visit's attention runs as the default kernel and again as the
  // fused-row tile; q (before rotation), r, sinks, both outputs and the visit's
  // TQ4 keys are written to dir for run/inkling-attn24-20261125/check.py
  int forceF24_ = -1;
  struct AttnCheck {
    uint32_t visit, rows, start, keys, window, extent, kvStart;
    uint64_t q, r, s, o0, o1, kv, bias;
    MetalBuffer buffer;
  };
  bool attnChecksWritten_ = false;
  std::vector<AttnCheck> attnChecks_;
  uint32_t fusedArgmaxRows_ = 0;
  uint32_t sharedArgmaxRows_ = 0, dlogitsRows_ = 0;
  MetalBuffer sharedIds_;
public:
  // G1: INKLING_SHARED_VERIFY=1 verifies a decode batch's chain rounds in one forward (default off)
  static bool sharedVerifyOn() {
    static const bool on = std::getenv("INKLING_SHARED_VERIFY") && std::atoi(std::getenv("INKLING_SHARED_VERIFY")) != 0;
    return on;
  }
private:
  std::chrono::steady_clock::time_point graphStart_;
  double timeBuild_ = 0, timeEncode_ = 0, timeWait_ = 0;
  uint64_t timeCount_ = 0;
  bool timeThis_ = false;
  // Analysis: "swa" or "glb" for an attention dispatch (by its window), else "".
  static std::string attnClass(const justfit::metal::ComputeDispatch &d) {
    const std::string &n = d.pipelineName;
    if (d.bytes.empty() || !(n.rfind("inkling_attention", 0) == 0 || n == "inkling_relbias_table"))
      return "";
    InklingAttentionParams p;
    std::memcpy(&p, d.bytes.front().data, sizeof p);
    return p.window ? "swa" : "glb";
  }
  static std::string linearTag(const justfit::metal::ComputeDispatch &d) {
    if (d.bytes.empty())
      return "";
    InklingLinearParams p;
    std::memcpy(&p, d.bytes.front().data, sizeof p);
    return std::string(p.expert_stride ? " expert" : "") + " fmt" + std::to_string(p.format) + " " +
           std::to_string(p.in_features) + "x" + std::to_string(p.out_features);
  }

  uint64_t moeAliasWindows_ = 0;
  static bool moeAliasOn() {
    static const bool enabled = [] {
      const char *value = std::getenv("INKLING_MOE_OVERLAY");
      return value && std::string_view(value) == "1";
    }();
    return enabled;
  }
public:
  void printMoeAlias() const {
    std::printf("MOE_ALIAS windows=%llu\n", (unsigned long long)moeAliasWindows_);
  }
  void setProfile(bool on) {
    profile_ = on;
    if (!on)
      return;
    profileTotals_.clear();
    profileTiles_ = 0;
    profileExpertBytes_ = 0;
    profileBytes_.clear();
  }
  void profileGate(bool on) noexcept { profile_ = on; }
  void profileClear() {
    profileTotals_.clear();
    profileTiles_ = 0;
    profileExpertBytes_ = 0;
    profileBytes_.clear();
  }
  void printProfileTo(FILE *f, const char *tag, int forwards, double rowsMean) const {
    std::vector<std::pair<double, std::string>> rows;
    double total = 0;
    for (const auto &[k, v] : profileTotals_) {
      rows.push_back({v.first, k + " x" + std::to_string(v.second)});
      total += v.first;
    }
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(f, "profile %s: %d forwards, %.1f rows, GPU %.3f ms per forward (dispatches alone)\n", tag, forwards,
                 rowsMean, total * 1e3 / forwards);
    for (const auto &[t, k] : rows)
      std::fprintf(f, "profile %s  %8.3f ms %5.1f%%  %s\n", tag, t * 1e3 / forwards, 100 * t / total, k.c_str());
  }
  void printProfile() const {
    std::vector<std::pair<double, std::string>> rows;
    double total = 0;
    for (const auto &[k, v] : profileTotals_) {
      rows.push_back({v.first, k + " x" + std::to_string(v.second)});
      total += v.first;
    }
    std::sort(rows.rbegin(), rows.rend());
    std::printf("profile: total GPU %.2f ms\n", total * 1e3);
    for (const auto &[t, k] : rows) {
      std::printf("  %8.3f ms %5.1f%%  %s", t * 1e3, 100 * t / total, k.c_str());
      const std::string key = k.substr(0, k.rfind(" x"));
      if (auto it = profileBytes_.find(key); it != profileBytes_.end())
        std::printf("  %.2f GB, %.0f GB/s", it->second / 1e9, it->second / 1e9 / t);
      std::printf("\n");
    }
    if (profileTiles_) {
      double moe = 0;
      for (const auto &[k, v] : profileTotals_)
        if (k.rfind("moe_expert", 0) == 0 || k.rfind("inkling_moe_rowdot", 0) == 0 || k.rfind("inkling_moe_gguf", 0) == 0)
          moe += v.first;
      std::printf("moe: %llu expert tiles (%.1f per visit), %.2f GB of expert weights in %.2f ms = %.0f GB/s\n",
                  (unsigned long long)profileTiles_, double(profileTiles_) / double(visits_), profileExpertBytes_ / 1e9,
                  moe * 1e3, profileExpertBytes_ / 1e9 / moe);
    }
  }

private:
  bool profile_ = false;
  uint32_t stackSeen_ = 0;
  std::map<std::string, std::pair<double, uint64_t>> profileTotals_;
  std::vector<std::vector<uint32_t>> *routeLog_ = nullptr;
  std::vector<Heap::AllocRecord> *liveLog_ = nullptr;
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> liveUses_;
  std::vector<std::string> liveNames_;
  uint64_t heapReported_ = 0;
  bool dryRun_ = false, heapFitted_ = false;
  bool f32Released_ = false;
  uint64_t releasedF32Bytes_ = 0, releasedArenaBytes_ = 0;
  using LiveInterval = std::pair<int64_t, int64_t>;
  struct HeapPlan {
    std::vector<std::pair<uint64_t, uint64_t>> entries; // aligned floats, offset
    uint64_t finalEnd = 0, peak = 0;
    size_t finalIndex = 0;
  };
  std::vector<std::optional<HeapPlan>> heapPlans_;
  std::string unknownHeapBinding_;
  static bool heapPlanOn() {
    const char *mode = std::getenv("INKLING_HEAP_PLAN");
    return mode && std::string_view(mode) == "live";
  }

  // A bump mark can be reset within a graph. At a dispatch, each range is
  // attributed to the newest allocation covering its bytes.
  std::vector<LiveInterval> activationRanges(const std::vector<Heap::AllocRecord> &log) const {
    constexpr size_t unallocated = std::numeric_limits<size_t>::max();
    std::map<uint64_t, size_t> owners{{0, unallocated}};
    const auto boundary = [&](uint64_t byte) {
      auto it = std::prev(owners.upper_bound(byte));
      return it->first == byte ? it : owners.emplace_hint(std::next(it), byte, it->second);
    };
    std::vector<LiveInterval> ranges(log.size(), {-1, -1});
    size_t a = 0;
    for (size_t i = 0; i < liveUses_.size(); ++i) {
      while (a < log.size() && log[a].clock <= i) {
        const auto &entry = log[a];
        if (entry.floats) {
          const auto end = boundary((entry.at + entry.floats) * 4);
          const auto begin = boundary(entry.at * 4);
          owners.erase(std::next(begin), end);
          begin->second = a;
        }
        ++a;
      }
      for (const auto &[offset, bytes] : liveUses_[i]) {
        for (auto it = std::prev(owners.upper_bound(offset)); it != owners.end() && it->first < offset + bytes; ++it) {
          if (it->second == unallocated)
            throw std::logic_error("inkling heap plan: external heap input in prefill");
          auto &[first, last] = ranges[it->second];
          if (first < 0)
            first = static_cast<int64_t>(i);
          last = static_cast<int64_t>(i);
        }
      }
    }
    return ranges;
  }

  // Pin the final hidden allocation across the logits/argmax graph. The
  // initial host embedding, when used, is populated before graph submission.
  static void pinActivationEnds(const std::vector<Heap::AllocRecord> &log, std::vector<LiveInterval> &ranges,
                                size_t final, bool hostEmbedding) {
    if (ranges.at(final).first < 0 || log.empty())
      throw std::logic_error("inkling heap plan: final hidden has no GPU use");
    ranges[final].second = std::numeric_limits<int64_t>::max();
    if (hostEmbedding) {
      if (ranges.front().first < 0)
        throw std::logic_error("inkling heap plan: host embedding has no GPU use");
      ranges.front().first = 0;
    }
  }

  size_t finalAllocation(const std::vector<Heap::AllocRecord> &log) const {
    for (size_t a = log.size(); a-- > 0;) {
      if (log[a].at <= finalOffset_ &&
          finalOffset_ + uint64_t(rows_) * cfg_.width <= log[a].at + log[a].floats)
        return a;
    }
    throw std::logic_error("inkling heap plan: final hidden is outside its allocation");
  }

  static HeapPlan placeActivations(const std::vector<Heap::AllocRecord> &log,
                                   const std::vector<LiveInterval> &ranges, size_t final) {
    HeapPlan plan;
    plan.entries.resize(log.size());
    plan.finalIndex = final;
    plan.peak = plan.finalEnd = log[final].floats;
    std::vector<size_t> order;
    for (size_t a = 0; a < log.size(); ++a) {
      plan.entries[a] = {log[a].floats, 0};
      if (ranges[a].first >= 0 && a != final)
        order.push_back(a);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
      return ranges[x].first != ranges[y].first ? ranges[x].first < ranges[y].first : log[x].floats > log[y].floats;
    });
    std::vector<size_t> active{final};
    for (size_t a : order) {
      const auto [first, last] = ranges[a];
      std::erase_if(active, [&](size_t p) { return p != final && ranges[p].second < first; });
      std::sort(active.begin(), active.end(), [&](size_t x, size_t y) {
        return plan.entries[x].second < plan.entries[y].second;
      });
      const uint64_t size = log[a].floats;
      uint64_t offset = 0;
      for (size_t p : active) {
        if (ranges[p].first > last)
          continue;
        const auto [otherSize, otherOffset] = plan.entries[p];
        if (offset + size <= otherOffset)
          break;
        offset = std::max(offset, otherOffset + otherSize);
      }
      plan.entries[a].second = offset;
      plan.peak = std::max(plan.peak, offset + size);
      active.push_back(a);
    }
    return plan;
  }

  static void checkActivationPlan(const HeapPlan &plan, const std::vector<Heap::AllocRecord> &log,
                                  const std::vector<LiveInterval> &ranges, size_t final) {
    if (log.size() != plan.entries.size() || final != plan.finalIndex)
      throw std::logic_error("inkling heap plan: shape changes with start position");
    std::vector<size_t> order;
    for (size_t a = 0; a < log.size(); ++a) {
      if (plan.entries[a].first != log[a].floats)
        throw std::logic_error("inkling heap plan: allocation size changes with start position");
      if (ranges[a].first >= 0)
        order.push_back(a);
    }
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return ranges[x].first < ranges[y].first; });
    for (size_t i = 0; i < order.size(); ++i) {
      const auto [size, offset] = plan.entries[order[i]];
      for (size_t j = i + 1; j < order.size() && ranges[order[j]].first <= ranges[order[i]].second; ++j) {
        const auto [otherSize, otherOffset] = plan.entries[order[j]];
        if (offset + size > otherOffset && otherOffset + otherSize > offset)
          throw std::logic_error("inkling heap plan: live allocations overlap");
      }
    }
  }

  void prepareActivationPlans(Lane &lane, const justfit::kv::PageStorage &pages,
                              const MetalBuffer &table, uint32_t verifyRows,
                              uint64_t &peak) {
    heapPlans_.resize(maxRows_ + 1);
    const auto record = [&](const std::vector<uint32_t> &ids, uint32_t start,
                            std::vector<Heap::AllocRecord> &log) {
      liveLog_ = &log;
      unknownHeapBinding_.clear();
      forward(ids, start, lane, pages, table);
      liveLog_ = nullptr;
      if (!unknownHeapBinding_.empty())
        throw std::logic_error("inkling heap plan: undecoded whole-heap binder " + unknownHeapBinding_);
      auto ranges = activationRanges(log);
      const size_t final = finalAllocation(log);
      pinActivationEnds(log, ranges, final, hostEmbedRows() != nullptr);
      return std::pair{std::move(ranges), final};
    };
    uint64_t largest = 0;
    for (uint32_t rows = 1; rows <= maxRows_; ++rows) {
      const std::vector<uint32_t> tokens(rows, 1u);
      if (rows <= 16) {
        // Verify and small prefill retain the original bump offsets.
        for (const bool prefill : {false, true}) {
          prefillPhase = prefill;
          for (uint32_t start : {0u, 16384u}) {
            heap_->restartHighWater();
            forward(tokens, start, lane, pages, table);
            (void)logits(0, std::min(rows, verifyRows));
            peak = std::max(peak, heap_->highWater());
          }
        }
        continue;
      }
      prefillPhase = true;
      std::vector<Heap::AllocRecord> log;
      const auto [ranges, final] = record(tokens, 0, log);
      auto plan = placeActivations(log, ranges, final);
      checkActivationPlan(plan, log, ranges, final);
      for (uint32_t start : {maxRows_, 4096u, 16384u}) {
        std::vector<Heap::AllocRecord> later;
        const auto [other, otherFinal] = record(tokens, start, later);
        checkActivationPlan(plan, later, other, otherFinal);
      }
      if (rows < 64) {
        // EXACT_Q8 mode 1 uses the original unpadded path in warmup.
        prefillPhase = false;
        std::vector<Heap::AllocRecord> warm;
        const auto [other, otherFinal] = record(tokens, 0, warm);
        checkActivationPlan(plan, warm, other, otherFinal);
      }
      largest = std::max(largest, plan.peak);
      heapPlans_[rows] = std::move(plan);
      heap_->restartHighWater();
      forward(tokens, 0, lane, pages, table);
      (void)logits(rows - verifyRows, verifyRows);
      peak = std::max(peak, heap_->highWater());
    }
    prefillPhase = false;
    std::fprintf(stderr, "inkling: activation plans cover rows 17..%u, placed %.1f MiB (%llu B), liveness and final logits validated\n",
                 maxRows_, double(largest) * 4 / (1 << 20), static_cast<unsigned long long>(largest * 4));
  }
public:
  // Sizes the activation heap to the graphs the runtime builds, before the
  // memory planner reads arenaBytes: every graph kind is built at its row
  // limit (prefill and DSpark context at maxRows; verify, logits and argmax at
  // 16 rows; the draft) without being submitted, and the heap becomes their
  // peak when that is below the formula's size. The graphs differ by GPU path
  // (Apple9 MMA, Apple10 NAX attention), so each machine measures its own.
  // INKLING_HEAP_FIT=0 or INKLING_HEAP_FULL=1 keep the formula.
  void fitHeap(justfit::kv::Format format) {
    const char *fitEnv = std::getenv("INKLING_HEAP_FIT");
    if (heapFitted_ || !heap_ || (fitEnv && std::atoi(fitEnv) == 0) || std::getenv("INKLING_HEAP_FULL"))
      return;
    heapFitted_ = true;
    // A failure here (a transient allocation refused at startup, a graph that
    // cannot be built) keeps the formula's heap: sizing never fails startup.
    uint64_t peak = 0, guBaselinePeak = 0;
    bool guReleased = false;
    try {
     for (;;) {
      const justfit::kv::Layout layout = kvLayout(format);
      const uint32_t verifyRows = std::min<uint32_t>(2 * kDraftRows, maxRows_);
      const uint32_t pagesNeeded = (maxRows_ + verifyRows + 2 * justfit::kv::kPageTokens +
                                    (heapPlanOn() ? 16384u : 0u)) / justfit::kv::kPageTokens + 1;
      const uint32_t extentPages = std::max(layout.extentPagesFor(pagesNeeded), layout.minimumExtentPages());
      const uint32_t pageCount = (pagesNeeded + extentPages - 1) / extentPages * extentPages;
      // no extent is allocated: the graphs only take the layers' descriptors
      justfit::kv::PageStorage pages(
          backend_, [](uint64_t, const std::function<void()> &op) { op(); return justfit::metal::AllocationResult{}; },
          layout, pageCount, extentPages);
      MetalBuffer table = backend_.allocateBuffer(uint64_t(pageCount) * sizeof(JustFitKvPage), BufferStorage::Shared,
                                                  "inkling-fit-table");
      Lane lane = newLane(format, pageCount);
      dryRun_ = true;
      auto measure = [&](const std::function<void()> &build) {
        heap_->restartHighWater();
        build();
        peak = std::max(peak, heap_->highWater());
      };
      const std::vector<uint32_t> rows(maxRows_, 1u), verify(verifyRows, 1u);
      if (moeAliasOn() && !heapPlanOn())
        throw std::logic_error("MoE overlay requires the fitted activation plan");
      if (heapPlanOn())
        prepareActivationPlans(lane, pages, table, verifyRows, peak);
      measure([&] { forward(rows, 0, lane, pages, table); });
      if (drafter_)
        measure([&] { draftAppend(lane, pages, table, 0, maxRows_); });
      measure([&] { forward(verify, maxRows_, lane, pages, table, drafter_); });
      if (drafter_ && sharedVerifyOn() && 2 * verifyRows <= maxRows_) {
        Lane lane2 = newLane(format, pageCount);
        const std::vector<uint32_t> half(kSharedRows / 2, 1u);
        measure([&] {
          fuseArgmax_ = true;
          (void)forwardShared({{half, maxRows_, &lane, table}, {half, maxRows_, &lane2, table}}, pages);
        });
        measure([&] { (void)forwardShared({{half, maxRows_, &lane, table}, {half, maxRows_, &lane2, table}}, pages, false); });
      }
      measure([&] { (void)logits(0, verifyRows); });
      if (drafter_) {
        measure([&] { (void)argmaxRows(0, verifyRows); });
        measure([&] { (void)draft(lane, pages, table, 1u, maxRows_, 0.3f); });
      }
      // 2.8.1: moe-gu joins the heap. This pass measured the heap with it standalone; release it and refit.
      if (guReleased || !moeGu_ || std::getenv("INKLING_MOE_ARENAS"))
        break;
      guBaselinePeak = peak;
      guReleased = true;
      releasedArenaBytes_ += moeGu_.allocatedBytes();
      moeGu_ = MetalBuffer{};
      peak = 0;
      heapPlans_.clear();
      heap_->reset(0);
     }
    } catch (const std::exception &error) {
      dryRun_ = false;
      prefillPhase = false;
      liveLog_ = nullptr;
      heap_->allocLog = nullptr;
      heap_->clock = nullptr;
      heap_->placements = nullptr;
      heapPlans_.clear();
      heap_->reset(0);
      lane_ = nullptr;
      pages_ = nullptr;
      table_ = MetalBuffer{};
      if (heapPlanOn() || moeAliasOn())
        throw;
      std::fprintf(stderr, "inkling: heap sizing skipped (%s); the formula's heap stays\n", error.what());
      return;
    }
    dryRun_ = false;
    heap_->reset(0);
    // the dry graphs' lane and pages are gone: nothing may reach them
    lane_ = nullptr;
    pages_ = nullptr;
    table_ = MetalBuffer{};
    const uint64_t fitted = (peak + 63) / 64 * 64;
    const uint64_t formula = heap_->capacity();
    if (guReleased) {
      // the reserve keeps only the net saving: the heap grew by (refit - baseline), both capped at the formula
      const uint64_t base = std::min<uint64_t>((guBaselinePeak + 63) / 64 * 64, formula);
      const uint64_t growth = (std::min(fitted, formula) - std::min(base, std::min(fitted, formula))) * 4;
      releasedArenaBytes_ -= std::min(releasedArenaBytes_, growth);
      std::fprintf(stderr, "inkling: moe-gu in the heap: baseline heap %.1f MiB, refit %.1f MiB, growth %llu B kept out of the reserve\n",
                   double(base) * 4 / (1 << 20), double(std::min(fitted, formula)) * 4 / (1 << 20),
                   static_cast<unsigned long long>(growth));
    }
    if (fitted < formula) {
      heap_.reset();
      try {
        heap_.emplace(backend_, fitted);
      } catch (const std::exception &error) {
        std::fprintf(stderr, "inkling: fitted heap not allocated (%s); the formula's heap stays\n", error.what());
        heap_.emplace(backend_, formula);
      }
    }
    std::fprintf(stderr, "inkling: heap fitted to the graphs' peak %.1f MiB (formula %.1f MiB, %u rows)\n",
                 double(heap_->capacity()) * 4 / (1 << 20), double(formula) * 4 / (1 << 20), maxRows_);
  }
  struct MoeCapture {
    uint32_t ip = 0, rows = 0;
    std::vector<uint32_t> sel;
    std::vector<float> w;
    std::vector<uint16_t> xb;
  };
  // Analysis (probe moeab): in profile mode, keep each visit's MoE inputs.
  // Private screen controls and GPU time of the graphs actually submitted.
  inline static bool splash174Packed = std::getenv("INKLING_SPLASH174_BF16") != nullptr;
  inline static bool splash174Moe = std::getenv("INKLING_SPLASH174_MOE") != nullptr;
  FILE *splash174Dispatch = nullptr;
  double splash174GpuMs = 0.0;

  void setMoeCapture(std::vector<MoeCapture> *log) {
    moeCapture_ = log;
    moeCaptureIps_.clear();
  }
  // Analysis (probe moeab): the grouped MoE of one capture, as one command;
  // returns the best GPU seconds of `reps` runs and the output rows.
  std::pair<double, std::vector<float>> moeBench(const MoeCapture &c, int reps) {
    if (!moeSel_)
      allocateMoe();
    heap_->reset(0);
    rows_ = c.rows;
    std::memcpy(moeSel_.contents(), c.sel.data(), c.sel.size() * 4);
    std::memcpy(moeW_.contents(), c.w.data(), c.w.size() * 4);
    std::memcpy(moeXb_.contents(), c.xb.data(), c.xb.size() * 2);
    const Act out = alloc(cfg_.width);
    CommandGraph g;
    groupedMoe(g, out, out, c.ip, out, true, true);
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      auto ticket = backend_.submitCommandAsync(g.command());
      best = std::min(best, ticket.wait().gpuSeconds);
    }
    const auto *y = static_cast<const float *>(view(out).contents());
    if (!y)
      throw std::runtime_error("moeBench needs a shared heap");
    std::vector<float> rows(y, y + uint64_t(c.rows) * cfg_.width);
    if (out.stride != cfg_.width)
      for (uint32_t r = 0; r < c.rows; ++r)
        std::copy(y + uint64_t(r) * out.stride, y + uint64_t(r) * out.stride + cfg_.width, rows.begin() + uint64_t(r) * cfg_.width);
    return {best, std::move(rows)};
  }
private:
  std::vector<MoeCapture> *moeCapture_ = nullptr;
  std::vector<uint32_t> moeCaptureIps_;
public:
  // Analysis (probe replay): in profile mode, collect each visit's routed expert ids.
  void setRouteLog(std::vector<std::vector<uint32_t>> *log) { routeLog_ = log; }
  [[nodiscard]] const std::map<std::string, std::pair<double, uint64_t>> &profileTotals() const { return profileTotals_; }
private:

  void readConfig() {
    const auto &m = file_.metadata();
    if (m.architecture() != "inkling2_loop")
      throw std::runtime_error("not an inkling2_loop GGUF: " + m.architecture());
    const std::string a = "inkling2_loop.";
    auto u = [&](const std::string &k) {
      auto v = m.unsignedValue(a + k);
      if (!v) {
        auto arr = file_.numericArray(a + k);
        if (!arr || arr->empty())
          throw std::runtime_error("missing " + a + k);
        return static_cast<uint32_t>((*arr)[0]);
      }
      return static_cast<uint32_t>(*v);
    };
    auto f = [&](const std::string &k) {
      auto v = m.floatValue(a + k);
      if (!v)
        throw std::runtime_error("missing " + a + k);
      return static_cast<float>(*v);
    };
    cfg_.layers = u("block_count");
    cfg_.width = u("embedding_length");
    cfg_.heads = u("attention.head_count");
    cfg_.kvHeads = u("attention.head_count_kv");
    cfg_.headDim = u("attention.key_length");
    cfg_.experts = u("expert_count");
    cfg_.topK = u("expert_used_count");
    cfg_.ff = u("expert_feed_forward_length");
    cfg_.relDim = u("attention.relative_length");
    cfg_.relExtent = u("attention.relative_extent");
    cfg_.window = u("attention.sliding_window");
    cfg_.taps = u("shortconv.l_cache");
    cfg_.block = u("attn_res.block_size");
    cfg_.coreStart = u("loop.start");
    cfg_.coreEnd = u("loop.end");
    cfg_.passes = u("loop.count");
    cfg_.vocab = u("vocab_size");
    cfg_.vocabUnpadded = u("vocab_size_unpadded");
    cfg_.logFloor = u("attention.log_scale_floor");
    cfg_.eps = f("attention.layer_norm_rms_epsilon");
    cfg_.qkClip = f("attention.qk_clip");
    cfg_.relClip = f("attention.relative_clip");
    cfg_.logAlpha = f("attention.log_scale_alpha");
    cfg_.softcap = f("final_logit_softcapping");
    cfg_.weightScale = f("expert_weights_scale");
    cfg_.situBeta = f("activation.situ_beta");
    cfg_.situLinearBeta = f("activation.situ_linear_beta");
    auto pattern = file_.numericArray(a + "attention.sliding_window_pattern");
    if (!pattern || pattern->size() != cfg_.layers)
      throw std::runtime_error("missing sliding_window_pattern");
    for (double v : *pattern)
      cfg_.swa.push_back(v != 0);
    cfg_.bos = static_cast<uint32_t>(m.unsignedValue("tokenizer.ggml.bos_token_id").value_or(0));
    cfg_.addBos = m.unsignedValue("tokenizer.ggml.add_bos_token").value_or(0) != 0;
    for (const char *key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
      if (auto id = m.unsignedValue(key); id && std::find(cfg_.stops.begin(), cfg_.stops.end(), *id) == cfg_.stops.end())
        cfg_.stops.push_back(static_cast<uint32_t>(*id));
    if (cfg_.taps > 8 || cfg_.topK > 16 || cfg_.relDim > 16)
      throw std::runtime_error("inkling probe kernel limits exceeded");
  }

  static bool isDense(const std::string &n) {
    static const char *kDense[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                   "attn_output.weight", "attn_rel.weight", "attn_sink_proj.weight",
                                   "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"};
    if (n == "output.weight")
      return true;
    for (const char *d : kDense)
      if (n.size() > std::strlen(d) && n.compare(n.size() - std::strlen(d), std::string::npos, d) == 0)
        return true;
    return false;
  }
  // The loop controls' gain and forget projections read the same input:
  // one [2 width][rank] matrix per control (gain rows, then forget rows).
  void mergeControlWeights() {
    std::vector<std::string> bases;
    for (const auto &[n, t] : weights_)
      if (n.size() > 11 && n.compare(n.size() - 11, 11, "gain.weight") == 0 && n.find("_ctrl_") != std::string::npos)
        bases.push_back(n.substr(0, n.size() - 11));
    for (const auto &b : bases) {
      auto gi = weights_.find(b + "gain.weight"), fi = weights_.find(b + "forget.weight");
      if (fi == weights_.end() || gi->second.type != INKLING_FMT_F32 || fi->second.type != INKLING_FMT_F32 ||
          gi->second.dims != fi->second.dims)
        throw std::runtime_error("loop control gain/forget mismatch: " + b);
      Tensor m;
      m.type = INKLING_FMT_F32;
      m.dims = {gi->second.dims[0], gi->second.dims[1] * 2};
      const uint64_t bytes = gi->second.buffer.sizeBytes();
      m.buffer = backend_.allocateBuffer(2 * bytes, BufferStorage::Shared, b + "gainforget.weight");
      std::memcpy(m.buffer.contents(), gi->second.buffer.contents(), bytes);
      std::memcpy(static_cast<uint8_t *>(m.buffer.contents()) + bytes, fi->second.buffer.contents(), bytes);
      weights_.erase(gi);
      weights_.erase(b + "forget.weight");
      weights_.emplace(b + "gainforget.weight", std::move(m));
    }
  }

  // Attention projections that read one input, fused into one matrix per
  // group (rows of the parts concatenated): SWA q|k|v|gate|rel|sink; global
  // q|gate|rel|sink, k|k_conv_proj, v|v_conv_proj.
  static constexpr const char *kFuseParts[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                               "attn_gate.weight", "attn_rel.weight", "attn_sink_proj.weight",
                                               "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"};
  static bool fusable(const std::string &n) {
    for (const char *d : kFuseParts)
      if (n.size() > std::strlen(d) && n.compare(n.size() - std::strlen(d), std::string::npos, d) == 0 &&
          n.compare(0, 4, "blk.") == 0)
        return true;
    return false;
  }
  std::vector<std::vector<std::string>> fuseGroups(uint32_t layer) const {
    auto n = [&](const char *s) { return name(layer, s); };
    // the loop core's SWA layers take per-input K and V (loop messages) on passes 1 and 2
    const bool core = layer >= cfg_.coreStart && layer < cfg_.coreEnd;
    if (cfg_.swa[layer] && !core)
      return {{n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight"), n("attn_gate.weight"),
               n("attn_rel.weight"), n("attn_sink_proj.weight")}};
    if (cfg_.swa[layer])
      return {{n("attn_q.weight"), n("attn_gate.weight"), n("attn_rel.weight"), n("attn_sink_proj.weight")},
              {n("attn_k.weight"), n("attn_v.weight")}};
    return {{n("attn_q.weight"), n("attn_gate.weight"), n("attn_rel.weight"), n("attn_sink_proj.weight")},
            {n("attn_k.weight"), n("attn_k_conv_proj.weight")},
            {n("attn_v.weight"), n("attn_v_conv_proj.weight")}};
  }
  void loadFused(justfit::ops::LinearScratchSize &scratch, uint32_t &maxIn, uint32_t &maxOut) {
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
      const auto groups = fuseGroups(L);
      for (size_t gi = 0; gi < groups.size(); ++gi) {
        std::vector<const jm::GgufTensor *> parts;
        for (const auto &pn : groups[gi]) {
          const jm::GgufTensor *t = file_.find(pn);
          if (!t)
            throw std::runtime_error("fused projection part missing: " + pn);
          if (!parts.empty() && (t->type != parts[0]->type || t->dims[0] != parts[0]->dims[0]))
            throw std::runtime_error("fused projection parts differ in type or input: " + pn);
          parts.push_back(t);
        }
        const uint32_t in = static_cast<uint32_t>(parts[0]->dims[0]);
        const uint64_t rowBytes = blockBytes(parts[0]->type, in);
        uint64_t rows = 0;
        for (const auto *t : parts)
          rows += t->dims[1];
        const uint32_t padded = static_cast<uint32_t>((rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS);
        MetalBuffer raw = backend_.allocateBuffer(padded * rowBytes, BufferStorage::Shared, "inkling-raw");
        auto *bytes = static_cast<uint8_t *>(raw.contents());
        uint64_t at = 0;
        const std::string key = "blk." + std::to_string(L) + ".fused" + std::to_string(gi);
        for (const auto *t : parts) {
          source_.readData(t->offset, {bytes + at * rowBytes, t->bytes});
          fusedPart_[t->name] = {key, static_cast<uint32_t>(at), static_cast<uint32_t>(t->dims[1])};
          at += t->dims[1];
        }
        std::memset(bytes + at * rowBytes, 0, (padded - at) * rowBytes);
        uint32_t fmt = engineFormat(parts[0]->type);
        uint64_t packedRowBytes = rowBytes;
        if (parts[0]->type == INKLING_FMT_Q8_0 && requant4(parts[0]->name)) {
          raw = q8ToIq4nl(raw, padded, in);
          fmt = GGUF_FMT_IQ4NL;
          packedRowBytes = uint64_t(in) / 32 * 18;
        }
        const auto planes = jm::ggufPlaneBytes(kQuantFormats[fmt], padded, in);
        MetalBuffer dst = backend_.allocateBuffer(planes.plane0 + planes.meta, BufferStorage::Shared, key);
        GgufRepackParams p{padded, in, fmt, static_cast<uint32_t>(packedRowBytes), 0, static_cast<uint32_t>(planes.plane0)};
        justfit::metal::ComputeDispatch d;
        d.pipelineName = "gguf_repack";
        d.buffers = {{0, raw}, {1, dst}};
        d.bytes = {{2, &p, sizeof p}};
        d.threadgroups = {uint64_t(padded) * (in / 32) / 256, 1, 1};
        d.threadsPerThreadgroup = {256, 1, 1};
        (void)backend_.submit(d);
        Dense dn;
        dn.in = in;
        dn.out = static_cast<uint32_t>(rows);
        dn.outPadded = padded;
        dn.proj = justfit::ops::Projection(
            padded, in,
            justfit::ops::BlockWeights{{justfit::ops::QuantizedSegment::planes(
                fmt, padded, in, backend_.view(dst, 0, planes.plane0), {}, backend_.view(dst, planes.plane0, planes.meta))}});
        dn.proj32 = dn.proj;
        dn.proj32.destination = justfit::ops::FloatOutput::Float32;
        scratch.include(linear_->decodeScratchSize(dn.proj.shape()));
        scratch.include(linear_->prefillScratchSize(dn.proj.shape()));
        maxIn = std::max(maxIn, in);
        maxOut = std::max(maxOut, padded);
        dense_.emplace(key, std::move(dn));
      }
    }
  }
  // Projects each (weight, output, input); the parts of one fused matrix that
  // read one input run as one projection split into their outputs.
  struct ProjectionOut {
    std::string weight;
    Act y;
    Act x;
    int slot = -1; // x already in this bf16 slot (rmsnormToSlot)
  };
  void projectAll(CommandGraph &g, uint32_t rows, const std::vector<ProjectionOut> &outs) {
    std::vector<bool> done(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
      if (done[i])
        continue;
      auto it = fusedPart_.find(outs[i].weight);
      if (it == fusedPart_.end()) {
        project(g, outs[i].x, rows, outs[i].weight, outs[i].y);
        done[i] = true;
        continue;
      }
      std::vector<std::pair<uint32_t, Act>> targets;
      for (size_t j = i; j < outs.size(); ++j) {
        auto jt = fusedPart_.find(outs[j].weight);
        if (done[j] || jt == fusedPart_.end() || jt->second.key != it->second.key || outs[j].x.offset != outs[i].x.offset ||
            outs[j].x.stride != outs[i].x.stride || outs[j].slot != outs[i].slot)
          continue;
        targets.push_back({jt->second.offset, Act{outs[j].y.offset, jt->second.out, outs[j].y.stride}});
        done[j] = true;
      }
      projectSplit(g, outs[i].x, rows, it->second.key, targets, outs[i].slot);
    }
  }
  static bool isExperts(const std::string &n) {
    return n.find("ffn_gate_up_exps") != std::string::npos || n.find("ffn_down_exps") != std::string::npos;
  }
  static uint32_t engineFormat(uint32_t ggml) {
    if (ggml == INKLING_FMT_Q8_0)
      return GGUF_FMT_Q80;
    if (ggml == INKLING_FMT_IQ4_NL)
      return GGUF_FMT_IQ4NL;
    throw std::runtime_error("no engine GGUF format for ggml type " + std::to_string(ggml));
  }

  // Repacks `rows` native GGUF rows (padded with zero rows to a multiple of
  // 256) into the engine's plane layout.
  // Optional 4-bit dense weights (the MLX 4-bit model's layout): Q8_0 rows
  // re-quantized to IQ4_NL at load. INKLING_Q4_DENSE=1: attention
  // projections; INKLING_Q4_LMHEAD=1: the output head.
  static bool requant4(const std::string &n) {
    static const bool dense = std::getenv("INKLING_Q4_DENSE") && std::string(std::getenv("INKLING_Q4_DENSE")) == "1";
    static const bool head = std::getenv("INKLING_Q4_LMHEAD") && std::string(std::getenv("INKLING_Q4_LMHEAD")) == "1";
    if (n == "output.weight")
      return head;
    return dense && n.compare(0, 4, "blk.") == 0 && n.find(".attn_") != std::string::npos;
  }
  // Q8_0 rows (34-byte blocks) to IQ4_NL rows (18-byte blocks), ggml's
  // scale search without importance weights.
  MetalBuffer q8ToIq4nl(const MetalBuffer &raw, uint64_t rows, uint32_t in) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint32_t blocks = in / 32;
    MetalBuffer out = backend_.allocateBuffer(rows * blocks * 18, BufferStorage::Shared, "inkling-raw4");
    const auto *src = static_cast<const uint8_t *>(raw.contents());
    auto *dst = static_cast<uint8_t *>(out.contents());
    auto work = [&](uint64_t b0, uint64_t b1) {
      float x[32];
      for (uint64_t b = b0; b < b1; ++b) {
        const uint8_t *q = src + b * 34;
        _Float16 dh;
        std::memcpy(&dh, q, 2);
        const float d8 = float(dh);
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; ++i) {
          x[i] = d8 * float(int8_t(q[2 + i]));
          if (std::fabs(x[i]) > amax) {
            amax = std::fabs(x[i]);
            mx = x[i];
          }
        }
        uint8_t *o = dst + b * 18;
        uint8_t L[32], Lbest[32];
        float best = 0, dbest = 0;
        auto nearest = [&](float v) {
          int lo = 0;
          float e = std::fabs(v - kv[0]);
          for (int k = 1; k < 16; ++k)
            if (std::fabs(v - kv[k]) < e) {
              e = std::fabs(v - kv[k]);
              lo = k;
            }
          return uint8_t(lo);
        };
        if (amax > 0) {
          for (int itry = -7; itry <= 7; ++itry) {
            const float id = (float(itry) * 0.1f + float(kv[0])) / mx;
            float sumqx = 0, sumq2 = 0;
            for (int i = 0; i < 32; ++i) {
              L[i] = nearest(id * x[i]);
              const float qv = kv[L[i]];
              const float w = x[i] * x[i];
              sumqx += w * qv * x[i];
              sumq2 += w * qv * qv;
            }
            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {
              dbest = sumqx / sumq2;
              best = dbest * sumqx;
              std::memcpy(Lbest, L, 32);
            }
          }
        } else
          std::memset(Lbest, 8, 32); // kv[8] = 1 with d = 0
        const _Float16 dd = static_cast<_Float16>(dbest);
        std::memcpy(o, &dd, 2);
        for (int i = 0; i < 16; ++i)
          o[2 + i] = uint8_t(Lbest[i] | (Lbest[i + 16] << 4));
      }
    };
    const uint64_t total = rows * blocks;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back(work, total * t / threads, total * (t + 1) / threads);
    for (auto &th : pool)
      th.join();
    return out;
  }

  justfit::ops::QuantizedSegment repack(const jm::GgufTensor &t, uint64_t rows, uint32_t in,
                                        uint32_t &paddedRows) {
    uint32_t fmt = engineFormat(t.type);
    uint64_t rowBytes = blockBytes(t.type, in);
    paddedRows = static_cast<uint32_t>((rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS);
    MetalBuffer raw = backend_.allocateBuffer(paddedRows * rowBytes, BufferStorage::Shared, "inkling-raw");
    auto *bytes = static_cast<uint8_t *>(raw.contents());
    source_.readData(t.offset, {bytes, t.bytes});
    std::memset(bytes + t.bytes, 0, paddedRows * rowBytes - t.bytes);
    if (t.type == INKLING_FMT_Q8_0 && requant4(t.name)) {
      raw = q8ToIq4nl(raw, paddedRows, in);
      fmt = GGUF_FMT_IQ4NL;
      rowBytes = uint64_t(in) / 32 * 18;
    }
    const auto &format = kQuantFormats[fmt];
    const auto planes = jm::ggufPlaneBytes(format, paddedRows, in);
    if (planes.plane1)
      throw std::logic_error("format with a second plane");
    MetalBuffer dst = backend_.allocateBuffer(planes.plane0 + planes.meta, BufferStorage::Shared, t.name);
    GgufRepackParams p{paddedRows, in, fmt, static_cast<uint32_t>(rowBytes), 0,
                       static_cast<uint32_t>(planes.plane0)};
    justfit::metal::ComputeDispatch d;
    d.pipelineName = "gguf_repack";
    d.buffers = {{0, raw}, {1, dst}};
    d.bytes = {{2, &p, sizeof p}};
    d.threadgroups = {uint64_t(paddedRows) * (in / 32) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    (void)backend_.submit(d);
    return justfit::ops::QuantizedSegment::planes(fmt, paddedRows, in, backend_.view(dst, 0, planes.plane0), {},
                                                  backend_.view(dst, planes.plane0, planes.meta));
  }

  // Rows of `in` GGUF columns, each extended with zero blocks to `paddedIn`.
  justfit::ops::QuantizedSegment repackPaddedInputs(const jm::GgufTensor &t, uint64_t rows, uint32_t in,
                                                    uint32_t paddedIn) {
    const uint32_t fmt = engineFormat(t.type);
    const uint64_t rowBytes = blockBytes(t.type, in), paddedBytes = blockBytes(t.type, paddedIn);
    if (rows % QUANT_TILE_ROWS)
      throw std::logic_error("expert rows are not tile-aligned");
    MetalBuffer raw = backend_.allocateBuffer(rows * paddedBytes, BufferStorage::Shared, "inkling-raw");
    auto *dst = static_cast<uint8_t *>(raw.contents());
    std::memset(dst, 0, rows * paddedBytes);
    std::vector<uint8_t> chunk(uint64_t(4096) * rowBytes);
    for (uint64_t r0 = 0; r0 < rows; r0 += 4096) {
      const uint64_t n = std::min<uint64_t>(4096, rows - r0);
      source_.readData(t.offset + r0 * rowBytes, {chunk.data(), n * rowBytes});
      for (uint64_t r = 0; r < n; ++r)
        std::memcpy(dst + (r0 + r) * paddedBytes, chunk.data() + r * rowBytes, rowBytes);
    }
    const auto &format = kQuantFormats[fmt];
    const auto planes = jm::ggufPlaneBytes(format, rows, paddedIn);
    MetalBuffer out = backend_.allocateBuffer(planes.plane0 + planes.meta, BufferStorage::Shared, t.name);
    GgufRepackParams p{static_cast<uint32_t>(rows), paddedIn, fmt, static_cast<uint32_t>(paddedBytes), 0,
                       static_cast<uint32_t>(planes.plane0)};
    justfit::metal::ComputeDispatch d;
    d.pipelineName = "gguf_repack";
    d.buffers = {{0, raw}, {1, out}};
    d.bytes = {{2, &p, sizeof p}};
    d.threadgroups = {rows * (paddedIn / 32) / 256, 1, 1};
    d.threadsPerThreadgroup = {256, 1, 1};
    (void)backend_.submit(d);
    return justfit::ops::QuantizedSegment::planes(fmt, static_cast<uint32_t>(rows), paddedIn,
                                                  backend_.view(out, 0, planes.plane0), {},
                                                  backend_.view(out, planes.plane0, planes.meta));
  }

  // 2.8.1: the F32 originals of the shadowed tensors are released; every dispatch then binds the shadow (the *_bw
  // kernels and the controls' packed kernels). Kept where a switch selects a path that reads F32 only.
  void releaseF32Originals() {
    static const bool keep = !splash174Packed || !engine_ || std::getenv("INKLING_KEEP_F32") ||
                             std::getenv("INKLING_FLOAT_PREFILL") || std::getenv("INKLING_NO_FLOAT_MMA") ||
                             std::getenv("INKLING_CTRL_BATCH") || std::getenv("INKLING_FLOAT_MIN");
    if (keep)
      return;
    unsigned count = 0;
    for (auto &[n, t] : weights_)
      if (t.exactBf16 && t.buffer) {
        releasedF32Bytes_ += t.buffer.allocatedBytes();
        t.buffer = MetalBuffer{};
        ++count;
      }
    f32Released_ = count != 0;
    std::fprintf(stderr, "inkling: released %u F32 originals (%llu B); their exact BF16 shadows serve them\n", count,
                 (unsigned long long)releasedF32Bytes_);
  }
  void packSplash174Weights() {
    if (!std::getenv("INKLING_SPLASH174_PACK"))
      return;
    uint64_t bytes = 0;
    unsigned packed = 0;
    for (auto &[n, t] : weights_) {
      if (t.type != INKLING_FMT_F32 || t.dims.size() != 2 ||
          !(n.ends_with(".ffn_gate_inp.weight") || n.ends_with("_ctrl_down.weight") ||
            n.ends_with("_ctrl_gainforget.weight")))
        continue;
      const uint64_t elements = t.dims[0] * t.dims[1];
      const auto *src = static_cast<const uint8_t *>(t.buffer.contents());
      std::vector<uint16_t> words(elements);
      bool exact = true;
      for (uint64_t i = 0; i < elements; ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + i * sizeof(bits), sizeof(bits));
        if ((bits & 0xffffu) || (bits & 0x7f800000u) == 0x7f800000u) {
          exact = false;
          break;
        }
        words[i] = uint16_t(bits >> 16);
      }
      if (!exact)
        continue;
      t.exactBf16 = backend_.allocateBuffer(elements * 2, BufferStorage::Shared, n + ".exact_bf16");
      std::memcpy(t.exactBf16.contents(), words.data(), elements * 2);
      bytes += elements * 2;
      ++packed;
    }
    std::fprintf(stderr, "SPLASH174_PACK weights=%u bytes=%llu\n", packed, (unsigned long long)bytes);
  }

  void loadWeights(jm::WeightImages *draftImages) {
    const uint64_t before = backend_.memoryStats().allocatedBytes;
    uint64_t total = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (engine_)
      linear_.emplace(backend_.capabilities());
    justfit::ops::LinearScratchSize scratch{};
    uint32_t maxIn = 0, maxOut = 0, maxVocab = 0;
    for (const auto &t : file_.tensors()) {
      if (engine_ && fusable(t.name) && !std::getenv("INKLING_NO_FUSE")) {
        total += t.bytes; // loaded by loadFused()
        continue;
      }
      if (engine_ && isDense(t.name)) {
        Dense d;
        d.in = static_cast<uint32_t>(t.dims[0]);
        d.out = static_cast<uint32_t>(t.dims[1]);
        auto seg = repack(t, d.out, d.in, d.outPadded);
        d.proj = justfit::ops::Projection(d.outPadded, d.in, justfit::ops::BlockWeights{{seg}});
        d.proj32 = d.proj;
        d.proj32.destination = justfit::ops::FloatOutput::Float32;
        scratch.include(linear_->decodeScratchSize(d.proj.shape()));
        scratch.include(linear_->decodeScratchSize(d.proj32.shape()));
        scratch.include(linear_->prefillScratchSize(d.proj.shape()));
        maxIn = std::max(maxIn, d.in);
        if (t.name == "output.weight")
          maxVocab = d.outPadded;
        else
          maxOut = std::max(maxOut, d.outPadded);
        total += t.bytes;
        dense_.emplace(t.name, std::move(d));
        continue;
      }
      if (engine_ && isExperts(t.name)) {
        Experts e;
        e.in = static_cast<uint32_t>(t.dims[0]);
        e.outPerExpert = static_cast<uint32_t>(t.dims[1]);
        uint32_t padded = 0;
        const uint32_t paddedIn = (e.in + 63) / 64 * 64;
        if (paddedIn != e.in) {
          // the register expert tiles read 64-input spans: zero columns
          e.seg = repackPaddedInputs(t, uint64_t(e.outPerExpert) * t.dims[2], e.in, paddedIn);
          e.in = paddedIn;
          ffPadded_ = paddedIn;
        } else
          e.seg = repack(t, uint64_t(e.outPerExpert) * t.dims[2], e.in, padded);
        total += t.bytes;
        e.bytesPerExpert = t.bytes / t.dims[2];
        experts_.emplace(t.name, std::move(e));
        continue;
      }
      if (t.name == "token_embd.weight" && hostEmbedding() && t.type == INKLING_FMT_Q8_0) {
        // the embedding table stays in host memory (not wired): rows are
        // dequantized on the CPU into the activation heap (Qwen's
        // JUSTFIT_HOST_EMBEDDING)
        // G (memory): map the rows read-only from the GGUF (clean file-backed pages, reclaimable); the copy stays
        // available with INKLING_HOST_EMBED_COPY=1.
        static const bool copy = std::getenv("INKLING_HOST_EMBED_COPY") != nullptr;
        if (copy) {
          embedHost_.resize(t.bytes);
          source_.readData(t.offset, {embedHost_.data(), t.bytes});
        } else {
          const uint64_t at = source_.dataOffset() + t.offset, page = uint64_t(::getpagesize());
          const uint64_t start = at / page * page, length = at - start + t.bytes;
          if (at + t.bytes > source_.bytes())
            throw std::runtime_error("token_embd lies outside the GGUF file");
          void *base = ::mmap(nullptr, length, PROT_READ, MAP_PRIVATE, source_.descriptor(), off_t(start));
          if (base == MAP_FAILED)
            throw std::runtime_error("mmap of token_embd failed");
          (void)::madvise(base, length, MADV_RANDOM);
          embedMap_ = std::shared_ptr<void>(base, [length](void *p) { ::munmap(p, length); });
          embedRows_ = static_cast<const uint8_t *>(base) + (at - start);
          std::fprintf(stderr, "inkling: token_embd mapped from the GGUF (%llu B, read-only, file-backed)\n",
                       static_cast<unsigned long long>(t.bytes));
        }
        total += t.bytes;
        continue;
      }
      Tensor tensor;
      tensor.type = t.type;
      tensor.dims = t.dims;
      tensor.buffer = backend_.allocateBuffer(t.bytes, BufferStorage::Shared, t.name);
      source_.readData(t.offset, {static_cast<uint8_t *>(tensor.buffer.contents()), t.bytes});
      total += t.bytes;
      weights_.emplace(t.name, std::move(tensor));
    }
    mergeControlWeights();
    packSplash174Weights();
    if (engine_ && !std::getenv("INKLING_NO_FUSE"))
      loadFused(scratch, maxIn, maxOut);
    if (!draftDir_.empty() && engine_) {
      if (std::filesystem::is_regular_file(draftDir_ / "model.safetensors")) {
        if (!draftImages || cfg_.width != kInklingDFlashLayout.hiddenSize)
          throw std::invalid_argument("Inkling DFlash2 requires a compatible source-model descriptor");
        dflash_.emplace(backend_, *draftImages, draftDir_, dense_.at("output.weight").proj32, cfg_.vocabUnpadded);
        drafter_ = true;
        std::fprintf(stderr, "inkling: DFlash2 (5 layers, 2048-token ring, 8 query rows)\n");
      } else {
        loadDrafter(scratch, maxIn, maxOut);
        total += 640ull << 20;
      }
    }
    releaseF32Originals();
    weightBytes_ = backend_.memoryStats().allocatedBytes - before; // the linear workspaces below are arenas
    if (engine_) {
      auto alloc = [&](uint64_t bytes, const char *label) {
        MetalBuffer b = backend_.allocateBuffer(std::max<uint64_t>(bytes, 16), BufferStorage::Shared, label);
        std::memset(b.contents(), 0, b.sizeBytes());
        return b;
      };
      scratch_.input = alloc(scratch.input, "inkling-lin-input");
      scratch_.sums = alloc(scratch.sums, "inkling-lin-sums");
      scratch_.partials = alloc(scratch.partials, "inkling-lin-partials");
      scratch_.counters = alloc(scratch.counters, "inkling-lin-counters");
      maxStorageRows_ = (std::max<uint32_t>(maxRows_, 8) + 127) / 128 * 128;
      xb_ = alloc(uint64_t(maxStorageRows_) * maxIn * 2, "inkling-xb");
      // bf16 projection inputs written by the fused norms: slot 0 is xb_
      xin_[0] = xb_;
      xin_[1] = alloc(uint64_t(maxStorageRows_) * maxIn * 2, "inkling-xb1");
      xin_[2] = alloc(uint64_t(maxStorageRows_) * maxIn * 2, "inkling-xb2");
      ctrlH_ = alloc(uint64_t(maxRows_) * 512 * 2, "inkling-ctrl-h");
      yb_ = alloc(uint64_t(maxStorageRows_) * maxOut * 2, "inkling-yb");
      yf_ = alloc(uint64_t(32) * maxVocab * 4, "inkling-yf");
      // 2.8.1: served from the activation heap (lmOutput); its allocation size joins the released reserve
      if (!std::getenv("INKLING_YF_ARENA")) {
        releasedArenaBytes_ += yf_.allocatedBytes();
        yf_ = MetalBuffer{};
      }
    }
    std::fprintf(stderr, "inkling: %s path, %zu dense, %zu expert slabs, %zu raw, %.2f GiB in %.1f s\n",
                 engine_ ? "engine" : "reference", dense_.size(), experts_.size(), weights_.size(),
                 double(total) / (1 << 30),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }

  // Engine GGUF projection: f32 rows -> bf16 -> ops::Linear -> f32 rows.
  void project(CommandGraph &g, const Act &x, uint32_t rows, const std::string &n, const Act &y) {
    if (fusedPart_.count(n)) {
      projectAll(g, rows, {{n, y, x}});
      return;
    }
    auto it = dense_.find(n);
    if (it == dense_.end()) {
      linear(g, x, rows, w(n), y);
      return;
    }
    projectSplit(g, x, rows, n, {{0, y}});
  }
  // A dense projection whose output columns [offset, offset + y.cols) go to y.
  void projectSplit(CommandGraph &g, const Act &x, uint32_t rows, const std::string &n,
                    const std::vector<std::pair<uint32_t, Act>> &targets, int slot = -1) {
    static const bool skipProj = std::getenv("INKLING_DEBUG_SKIP_PROJ") != nullptr; // timing experiments only
    if (skipProj && verify_)
      return;
    const Dense &d = dense_.at(n);
    using namespace justfit::ops;
    const LinearPlan plan = planRows(rows) <= 16 ? linear_->decodePlan(d.proj, (planRows(rows) + 7) / 8) : linear_->prefillPlan(d.proj, planRows(rows), LinearEpilogue::None);
    const uint32_t storage = plan.storageRows();
    if (slot < 0) {
      InklingCastParams c{rows, storage, d.in, x.stride, d.in};
      g.add("inkling_to_bf16", {heap_->view(x.offset, uint64_t(rows - 1) * x.stride + x.cols),
                                backend_.view(xb_, 0, uint64_t(storage) * d.in * 2)},
            c, {ceilDiv(uint64_t(storage) * d.in, 256)});
    }
    LinearBuffers b{};
    b.input = slot < 0 ? backend_.view(xb_, 0, uint64_t(storage) * d.in * 2) : slotView(slot, storage, d.in);
    b.output = backend_.view(yb_, 0, uint64_t(storage) * d.outPadded * 2);
    b.scratch = scratch_;
    (void)linear_->add(g, b, d.proj, plan);
    // every target in one dispatch (INKLING_CAST_MULTI=0: one each)
    static const bool multi = !std::getenv("INKLING_CAST_MULTI") || std::atoi(std::getenv("INKLING_CAST_MULTI")) != 0;
    if (multi && targets.size() <= INKLING_CAST_TARGETS) {
      InklingCastMultiParams o{};
      o.rows = rows;
      o.targets = static_cast<uint32_t>(targets.size());
      o.bf16_stride = d.outPadded;
      for (size_t t = 0; t < targets.size(); ++t) {
        const auto &[offset, y] = targets[t];
        o.src[t] = offset;
        o.cols[t] = std::min(y.cols, d.out - offset);
        o.start[t] = o.total;
        o.total += o.cols[t];
        o.dst[t] = static_cast<uint32_t>(y.offset);
        o.dst_stride[t] = y.stride;
      }
      static const int opt4VecMultiM = std::getenv("INKLING_OPT4_VEC") ? std::atoi(std::getenv("INKLING_OPT4_VEC")) : 0; const bool opt4VecMulti = (opt4VecMultiM == 1) || ((opt4VecMultiM & 1) != 0);
      bool canV4 = opt4VecMulti && (o.bf16_stride % 4 == 0) && (o.total % 4 == 0);
      for (uint32_t t = 0; canV4 && t < o.targets; ++t)
        canV4 = (o.src[t] % 4 == 0) && (o.cols[t] % 4 == 0) && (o.dst[t] % 4 == 0) && (o.dst_stride[t] % 4 == 0);
      if (canV4)
        g.add("inkling_from_bf16_multi_v4", {backend_.view(yb_, 0, uint64_t(storage) * d.outPadded * 2), heap_->buffer()}, o,
              {ceilDiv(o.total / 4, 256), rows, 1}, {256, 1, 1});
      else
        g.add("inkling_from_bf16_multi", {backend_.view(yb_, 0, uint64_t(storage) * d.outPadded * 2), heap_->buffer()}, o,
              {ceilDiv(uint64_t(rows) * o.total, 256)});
      return;
    }
    for (const auto &[offset, y] : targets) {
      const uint32_t cols = std::min(y.cols, d.out - offset);
      InklingCastParams o{rows, rows, cols, y.stride, d.outPadded};
      g.add("inkling_from_bf16", {backend_.view(yb_, uint64_t(offset) * 2, uint64_t(storage - 1) * d.outPadded * 2 + uint64_t(cols) * 2),
                                  heap_->view(y.offset, uint64_t(rows - 1) * y.stride + cols)},
            o, {ceilDiv(uint64_t(rows) * cols, 256)});
    }
  }

  // y[rows][out] = x[rows][in] W^T. Expert slabs: ids per pair row.
  void linear(CommandGraph &g, const Act &x, uint32_t rows, const Tensor &t, const Act &y,
              bool experts = false, uint32_t xDivisor = 1) {
    static const bool skipFloat = std::getenv("INKLING_DEBUG_SKIP_FLOAT") != nullptr; // timing experiments only
    if (skipFloat && verify_ && !experts)
      return;
    if (engine_ && t.type == INKLING_FMT_F32 && !experts && rows >= floatMin() && t.dims.size() == 2 && t.dims[0] % 8 == 0 &&
        t.dims[1] % 8 == 0 && !std::getenv("INKLING_NO_FLOAT_MMA")) {
      // the engine's simdgroup float projection on bf16 inputs
      const uint32_t in = static_cast<uint32_t>(t.dims[0]), out = static_cast<uint32_t>(t.dims[1]);
      if (!floatIn_)
        floatIn_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4608 * 2, BufferStorage::Shared, "inkling-float-in");
      if (in > 4608)
        throw std::runtime_error("float projection input too wide");
      InklingCastParams c{rows, rows, in, x.stride, in};
      g.add("inkling_to_bf16", {heap_->view(x.offset, uint64_t(rows - 1) * x.stride + x.cols),
                                backend_.view(floatIn_, 0, uint64_t(rows) * in * 2)},
            c, {ceilDiv(uint64_t(rows) * in, 256)});
      const auto seg = floatSegment(t, out, in);
      justfit::ops::addGgufFloat(g, backend_.view(floatIn_, 0, uint64_t(rows) * in * 2), seg,
                                 heap_->view(y.offset, uint64_t(rows - 1) * y.stride + y.cols), rows, y.stride, 0,
                                 justfit::ops::FloatOutput::Float32, linear_->ggufFloatTile(rows, out));
      return;
    }
    const uint32_t in = static_cast<uint32_t>(t.dims[0]);
    const uint32_t out = static_cast<uint32_t>(t.dims[1]);
    if (in % 32 || in != x.cols)
      throw std::runtime_error("linear input width mismatch");
    InklingLinearParams p{};
    p.rows = rows;
    p.in_features = in;
    p.out_features = out;
    p.format = t.type;
    p.x_stride = x.stride;
    p.y_stride = y.stride;
    p.accumulate = 0;
    p.x_divisor = xDivisor;
    p.expert_stride = experts ? blockBytes(t.type, uint64_t(in) * out) : 0;
    const uint32_t xRows = experts ? ceilDiv(rows, xDivisor) : rows;
    std::vector<MetalBuffer> buffers{
        heap_->view(x.offset, uint64_t(xRows - 1) * x.stride + x.cols), t.buffer,
        heap_->view(y.offset, uint64_t(rows - 1) * y.stride + y.cols), experts ? ids_ : dummy_};
    if ((experts || rows == 1) && in <= INKLING_VEC_MAX_IN) {
      g.add("inkling_linear_vec", std::move(buffers), p, {ceilDiv(out, 8), rows, 1}, {64, 1, 1});
      return;
    }
    const uint32_t tile = experts ? 1 : 8;
    g.add("inkling_linear", std::move(buffers), p, {ceilDiv(out, 4), ceilDiv(rows, tile), 1},
          {128, 1, 1});
  }

  // The per-row relative-bias table (inkling_relbias_table) before the MMA
  // verify attention: off by default (M5 4/8/16-row verify at 2K and 22K
  // 0.1-1.6 ms faster with the bias computed in the attention kernel);
  // INKLING_BIAS_TABLE=1 restores it (INKLING_NO_BIAS_TABLE wins).
  static bool biasTable() {
    static const bool on = !std::getenv("INKLING_NO_BIAS_TABLE") && std::getenv("INKLING_BIAS_TABLE") &&
                           std::atoi(std::getenv("INKLING_BIAS_TABLE")) != 0;
    return on;
  }
  static const char *mmaKernel(bool tq4) {
    static const bool half = !std::getenv("INKLING_MMA_FLOAT");
    return half ? (tq4 ? "inkling_attention_mmah_tq4" : "inkling_attention_mmah")
                : (tq4 ? "inkling_attention_mma_tq4" : "inkling_attention_mma");
  }
  static bool hostEmbedding() {
    static const bool off = std::getenv("INKLING_DEVICE_EMBEDDING") != nullptr;
    return !off;
  }
  // Q8_0 embedding rows of `ids` into y (the heap is shared memory and the
  // previous command has completed), exactly as inkling_embed_q8 does.
  void embedRows(const uint32_t *ids, uint32_t n, const Act &y) {
    const uint32_t W = cfg_.width, blocks = W / 32;
    float *dst = static_cast<float *>(heap_->buffer().contents()) + y.offset;
    for (uint32_t r = 0; r < n; ++r) {
      if (ids[r] >= cfg_.vocab)
        throw std::runtime_error("token outside the embedding table");
      const uint8_t *row = hostEmbedRows() + uint64_t(ids[r]) * blocks * 34;
      float *out = dst + uint64_t(r) * y.stride;
      for (uint32_t b = 0; b < blocks; ++b) {
        _Float16 d;
        std::memcpy(&d, row + b * 34, 2);
        const float df = float(d);
        const int8_t *q = reinterpret_cast<const int8_t *>(row + b * 34 + 2);
        for (uint32_t i = 0; i < 32; ++i)
          out[b * 32 + i] = df * float(q[i]);
      }
    }
  }
  static uint32_t floatMin() {
    static const uint32_t v = std::getenv("INKLING_FLOAT_MIN") ? uint32_t(std::atoi(std::getenv("INKLING_FLOAT_MIN"))) : 1u;
    return v;
  }

  void rmsnorm(CommandGraph &g, const Act &x, const Act &y, const Tensor *weight, float eps,
               uint32_t rows = 0, uint32_t width = 0) {
    rows = rows ? rows : rows_;
    width = width ? width : x.cols;
    InklingNormParams p{rows, width, x.stride, y.stride, eps, weight ? 1u : 0u};
    g.add("inkling_rmsnorm",
          {heap_->view(x.offset, uint64_t(rows - 1) * x.stride + width),
           weight ? weight->buffer : dummy_,
           heap_->view(y.offset, uint64_t(rows - 1) * y.stride + width)},
          p, {rows}, {256, 1, 1});
  }

  void clip(CommandGraph &g, const Act &x, uint32_t heads, uint32_t dim, const Tensor *scale,
            float threshold, bool useTau) {
    InklingClipParams p{rows_, heads, dim, x.stride, threshold, scale ? 1u : 0u, useTau ? 1u : 0u};
    g.add("inkling_clip", {view(x), scale ? scale->buffer : dummy_, tauNow()}, p,
          {ceilDiv(uint64_t(rows_) * heads, 4)}, {128, 1, 1});
  }

  // y = conv(x) (+ res when given), into `out` when given
  Act conv(CommandGraph &g, const Act &x, const Tensor &weight, const Act *dynamic,
           uint32_t dynHeads, MetalBuffer &history, const Act *res = nullptr, const Act *out = nullptr) {
    const Act y = out ? *out : alloc(x.cols);
    InklingConvParams p{rows_, x.cols, cfg_.taps, dynamic ? 1u : 0u, dynHeads,
                        dynamic ? dynamic->stride : 0u,
                        1.0f / std::sqrt(float((dynamic ? 2 : 1) * cfg_.taps + 1)),
                        verify_ ? windowStride() : 0u, res ? res->stride : 0u, y.stride};
    if (tree_) {
      // a draft tree (verify rows, windowed): each row's inputs follow its path
      const bool parallelRows = treeFastVerify();
      g.add(parallelRows ? "inkling_conv_tree_rows" : "inkling_conv_tree",
            {view(x), weight.buffer, dynamic ? view(*dynamic) : dummy_, history, view(y), res ? view(*res) : dummy_, treeBuf_},
            p, {ceilDiv(x.cols, 64), parallelRows ? rows_ : 1u, 1}, {64, 1, 1});
      return y;
    }
    // prefill chunks and verify batches of 2+ rows (M5 8-row verify -0.2 ms, bit-identical): one thread per
    // (channel, row), then the history update
    static const uint32_t rowsMin = std::getenv("INKLING_CONV_ROWS_MIN") ? uint32_t(std::atoi(std::getenv("INKLING_CONV_ROWS_MIN"))) : 2u;
    if (rows_ >= rowsMin) {
      g.add("inkling_conv_rows",
            {view(x), weight.buffer, dynamic ? view(*dynamic) : dummy_, history, view(y), res ? view(*res) : dummy_}, p,
            {ceilDiv(x.cols, 256), rows_, 1}, {256, 1, 1});
      if (!p.window_stride)
        g.add("inkling_conv_history", {view(x), history}, p, {ceilDiv(x.cols, 64)}, {64, 1, 1});
      return y;
    }
    g.add("inkling_conv",
          {view(x), weight.buffer, dynamic ? view(*dynamic) : dummy_, history, view(y), res ? view(*res) : dummy_}, p,
          {ceilDiv(x.cols, 64)}, {64, 1, 1});
    return y;
  }

  // A visit's K and V convolutions (same shape, no residual) in one dispatch
  // (inkling_conv_pair*): per channel exactly conv()'s arithmetic. Outputs are
  // allocated K then V, as two conv() calls do. INKLING_CONV_PAIR=0: two calls.
  std::pair<Act, Act> convKV(CommandGraph &g, const Act &k, const Act &v, const Tensor &wk, const Tensor &wv,
                             const Act *kDyn, const Act *vDyn, uint32_t dynHeads, MetalBuffer &hk, MetalBuffer &hv) {
    static const bool pair = [] {
      const char *e = std::getenv("INKLING_CONV_PAIR");
      return !e || std::atoi(e) != 0;
    }();
    if (!pair || tree_ || k.cols != v.cols || (kDyn == nullptr) != (vDyn == nullptr) ||
        (kDyn && kDyn->stride != vDyn->stride)) {
      const Act yk = conv(g, k, wk, kDyn, dynHeads, hk);
      const Act yv = conv(g, v, wv, vDyn, dynHeads, hv);
      return {yk, yv};
    }
    const Act yk = alloc(k.cols), yv = alloc(v.cols);
    InklingConvParams p{rows_, k.cols, cfg_.taps, kDyn ? 1u : 0u, dynHeads,
                        kDyn ? kDyn->stride : 0u,
                        1.0f / std::sqrt(float((kDyn ? 2 : 1) * cfg_.taps + 1)),
                        verify_ ? windowStride() : 0u, 0u, yk.stride};
    static const uint32_t rowsMin = std::getenv("INKLING_CONV_ROWS_MIN") ? uint32_t(std::atoi(std::getenv("INKLING_CONV_ROWS_MIN"))) : 2u;
    const MetalBuffer dk = kDyn ? view(*kDyn) : dummy_, dv = vDyn ? view(*vDyn) : dummy_;
    if (rows_ >= rowsMin) {
      g.add("inkling_conv_rows_pair",
            {view(k), view(v), wk.buffer, wv.buffer, dk, dv, hk, hv, view(yk), view(yv)}, p,
            {ceilDiv(2 * k.cols, 256), rows_, 1}, {256, 1, 1});
      if (!p.window_stride)
        g.add("inkling_conv_history_pair", {view(k), view(v), hk, hv}, p, {ceilDiv(2 * k.cols, 64)}, {64, 1, 1});
      return {yk, yv};
    }
    g.add("inkling_conv_pair", {view(k), view(v), wk.buffer, wv.buffer, dk, dv, hk, hv, view(yk), view(yv)}, p,
          {ceilDiv(2 * k.cols, 64)}, {64, 1, 1});
    return {yk, yv};
  }

  // Depth mix of sources (blocks then current) into [rows][queries][width].
  Act mix(CommandGraph &g, const std::vector<Act> &sources, const Tensor &query, uint32_t queries) {
    if (sources.size() > INKLING_MIX_SOURCES)
      throw std::runtime_error("too many mix sources");
    const Act out{heap_->alloc(uint64_t(rows_) * queries * cfg_.width), cfg_.width,
                  cfg_.width * queries};
    InklingMixParams p{};
    p.rows = rows_;
    p.width = cfg_.width;
    p.sources = static_cast<uint32_t>(sources.size());
    p.queries = queries;
    for (size_t i = 0; i < sources.size(); ++i) {
      if (sources[i].stride != cfg_.width)
        throw std::runtime_error("mix source must be a dense hidden state");
      p.source_offset[i] = static_cast<uint32_t>(sources[i].offset);
    }
    p.out_offset = static_cast<uint32_t>(out.offset);
    p.eps = 1e-6f;
    static const bool mixRef = std::getenv("INKLING_MIX_REF") != nullptr;
    static const bool mix256 = std::getenv("INKLING_MIX_THREADS") && std::atoi(std::getenv("INKLING_MIX_THREADS")) == 256;
    g.add(mixRef ? "inkling_mix_ref" : mix256 ? "inkling_mix256" : "inkling_mix", {heap_->buffer(), query.buffer}, p, {rows_},
          {mixRef || mix256 ? 256u : 1024u, 1, 1});
    return out;
  }

  static Act column(const Act &a, uint32_t index, uint32_t width) {
    return {a.offset + uint64_t(index) * width, width, a.stride};
  }

  // Up to three controls of one step in three dispatches (inkling_ctrlb_*);
  // false: the caller runs control() for each (INKLING_CTRL_BATCH=0, or a
  // shape the kernels do not take).
  bool controlBatch(CommandGraph &g, const Act *x, const Act *message, Act *y, uint32_t n, uint32_t layer,
                    const char *const *ctrls) {
    static const bool on = !std::getenv("INKLING_CTRL_BATCH") || std::atoi(std::getenv("INKLING_CTRL_BATCH")) != 0;
    const uint32_t W = cfg_.width;
    if (!on || !engine_ || rows_ > 16 || n > 3 || W % 32 || (2 * W) % 16)
      return false;
    const Tensor *down[3], *gf[3];
    uint32_t rank = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const std::string base = std::string("loop_") + ctrls[j] + "_ctrl_";
      down[j] = &w(name(layer, (base + "down.weight").c_str()));
      gf[j] = &w(name(layer, (base + "gainforget.weight").c_str()));
      const uint32_t r = static_cast<uint32_t>(down[j]->dims[1]);
      if (down[j]->type != INKLING_FMT_F32 || gf[j]->type != INKLING_FMT_F32 || (j && r != rank) || r % 4 || r > 128)
        return false;
      rank = r;
    }
    for (uint32_t j = 1; j < n; ++j)
      if (x[j].stride != x[0].stride || message[j].stride != message[0].stride)
        return false;
    if (!ctrlCat_) {
      ctrlCat_ = backend_.allocateBuffer(3ull * 16 * 2 * W * 2, BufferStorage::Shared, "inkling-ctrl-cat");
      ctrlHb_ = backend_.allocateBuffer(4ull * 3 * 16 * 128 * 4, BufferStorage::Shared, "inkling-ctrl-h");
    }
    InklingCtrlBatchParams p{};
    p.rows = rows_;
    p.width = W;
    p.rank = rank;
    p.n = n;
    for (uint32_t j = 0; j < n; ++j) {
      y[j] = alloc(W);
      p.x_off[j] = static_cast<uint32_t>(x[j].offset);
      p.m_off[j] = static_cast<uint32_t>(message[j].offset);
      p.y_off[j] = static_cast<uint32_t>(y[j].offset);
    }
    p.x_stride = x[0].stride;
    p.m_stride = message[0].stride;
    p.y_stride = y[0].stride;
    p.eps = 1e-6f;
    const auto exact = [&](const Tensor *const *weights) {
      return splash174Packed && (!dryRun_ || f32Released_) && std::all_of(weights, weights + n,
          [](const Tensor *t) { return bool(t->exactBf16); });
    };
    const bool packedDown = exact(down), packedApply = exact(gf);
    const auto binding = [&](const Tensor *const *weights, uint32_t index, bool packed) {
      const Tensor &t = *weights[index < n ? index : 0];
      return packed ? t.exactBf16 : t.buffer;
    };
    const MetalBuffer d0 = binding(down, 0, packedDown), d1 = binding(down, 1, packedDown),
                      d2 = binding(down, 2, packedDown);
    const MetalBuffer f0 = binding(gf, 0, packedApply), f1 = binding(gf, 1, packedApply),
                      f2 = binding(gf, 2, packedApply);
    g.add("inkling_ctrlb_norm", {heap_->buffer(), ctrlCat_}, p, {rows_, n, 1}, {256, 1, 1});
    g.add(packedDown ? "inkling_ctrlb_down_bw" : "inkling_ctrlb_down", {ctrlCat_, ctrlHb_, d0, d1, d2}, p, {rank / 4, n, 4}, {256, 1, 1});
    g.add(packedApply ? "inkling_ctrlb_apply_bw" : "inkling_ctrlb_apply", {heap_->buffer(), ctrlHb_, f0, f1, f2}, p, {W / 32, n, 1}, {256, 1, 1});
    return true;
  }

  // (1 - tanh(F h)) x + tanh(G h) m, h = down([norm x, norm m]).
  Act control(CommandGraph &g, const Act &x, const Act &message, uint32_t layer, const char *ctrl, bool useSimdgroup = false) {
    const std::string base = std::string("loop_") + ctrl + "_ctrl_";
    const Tensor &down = w(name(layer, (base + "down.weight").c_str()));
    const Tensor &gfw = w(name(layer, (base + "gainforget.weight").c_str()));
    const uint32_t W = cfg_.width, rank = static_cast<uint32_t>(down.dims[1]);
    const Act y = alloc(W), gf = alloc(2 * W);
    InklingControl2Params cp{rows_, W, x.stride, message.stride, y.stride, gf.stride, 1e-6f};
    if (engine_ && rows_ >= floatMin() && down.type == INKLING_FMT_F32 && 2 * W <= 4608 && rank % 8 == 0 &&
        rank <= 512 && !std::getenv("INKLING_NO_FUSED_SMALL")) {
      // norms straight to bf16, down to bf16, then gain|forget in one projection
      using namespace justfit::ops;
      if (!floatIn_)
        floatIn_ = backend_.allocateBuffer(uint64_t(maxRows_) * 4608 * 2, BufferStorage::Shared, "inkling-float-in");
      const MetalBuffer cat = backend_.view(floatIn_, 0, uint64_t(rows_) * 2 * W * 2);
      g.add("inkling_norm2_bf16", {view(x), view(message), cat}, cp, {rows_}, {256, 1, 1});
      const MetalBuffer h = backend_.view(ctrlH_, 0, uint64_t(rows_) * rank * 2);
      // verify and decode steps: down and gain|forget + mix in two dispatches of many
      // threadgroups (INKLING_CTRL_FUSED=0: the float projections and inkling_control2)
      static const bool ctrlFused = !std::getenv("INKLING_CTRL_FUSED") || std::atoi(std::getenv("INKLING_CTRL_FUSED")) != 0;
      if (ctrlFused && rows_ <= 2 && rank % 32 == 0 && rank <= 128 && W % 32 == 0 && down.buffer && gfw.buffer) {
        InklingCtrlParams p{rows_, W, rank, x.stride, message.stride, y.stride};
        g.add("inkling_ctrl_down", {cat, down.buffer, h}, p, {rank}, {256, 1, 1});
        g.add("inkling_ctrl_apply", {view(x), view(message), h, gfw.buffer, view(y)}, p, {W / 32}, {256, 1, 1});
        return y;
      }
      addGgufFloat(g, cat, floatSegment(down, rank, 2 * W), h, rows_, rank, 0, FloatOutput::BFloat16,
                   useSimdgroup ? FloatTile::Simdgroup : linear_->ggufFloatTile(rows_, rank));
      addGgufFloat(g, h, floatSegment(gfw, 2 * W, rank), view(gf), rows_, gf.stride, 0,
                   FloatOutput::Float32, linear_->ggufFloatTile(rows_, 2 * W));
    } else {
      const Act cat = alloc(2 * W);
      rmsnorm(g, x, {cat.offset, W, cat.stride}, nullptr, 1e-6f);
      rmsnorm(g, message, {cat.offset + W, W, cat.stride}, nullptr, 1e-6f);
      const Act h = alloc(rank);
      linear(g, cat, rows_, down, h);
      linear(g, h, rows_, gfw, gf);
    }
    static const int opt4VecCtrlM = std::getenv("INKLING_OPT4_VEC") ? std::atoi(std::getenv("INKLING_OPT4_VEC")) : 0; const bool opt4VecCtrl = (opt4VecCtrlM == 1) || ((opt4VecCtrlM & 2) != 0);
    if (opt4VecCtrl && (W % 4 == 0) && (cp.x_stride % 4 == 0) && (cp.m_stride % 4 == 0) && (cp.y_stride % 4 == 0) && (cp.gf_stride % 4 == 0))
      g.add("inkling_control2_v4", {view(x), view(message), view(gf), view(y)}, cp,
            {ceilDiv(W / 4, 256), rows_, 1}, {256, 1, 1});
    else
      g.add("inkling_control2", {view(x), view(message), view(gf), view(y)}, cp,
            {ceilDiv(uint64_t(rows_) * W, 256)});
    return y;
  }

  // Fused small ops (INKLING_NO_FUSED_SMALL=1 restores the separate dispatches)
public:
  bool prefillPhase = false; // private fix: set by InklingRuntime::prefill around its forwards
private:
  uint32_t planRows(uint32_t rows) const {
    static const int mode = std::getenv("INKLING_PREFILL_EXACT_Q8") ? std::atoi(std::getenv("INKLING_PREFILL_EXACT_Q8")) : 0;
    if (verify_ || !(mode == 2 || (mode == 1 && prefillPhase)))
      return rows;
    return std::max<uint32_t>(rows, 64u);
  }
  bool fusedSmall() const {
    static const bool off = std::getenv("INKLING_NO_FUSED_SMALL") != nullptr;
    return engine_ && !off;
  }
  uint32_t storageRowsFor(const std::string &dense, uint32_t rows) const {
    using namespace justfit::ops;
    const Dense &d = dense_.at(dense);
    const LinearPlan plan =
        planRows(rows) <= 16 ? linear_->decodePlan(d.proj, (planRows(rows) + 7) / 8) : linear_->prefillPlan(d.proj, planRows(rows), LinearEpilogue::None);
    return plan.storageRows();
  }
  MetalBuffer slotView(int slot, uint32_t storage, uint32_t width) const {
    return backend_.view(xin_[slot], 0, uint64_t(storage) * width * 2);
  }
  // RMS norm of x into bf16 slot `slot`, zero rows up to `storage`
  void rmsnormToSlot(CommandGraph &g, const Act &x, int slot, const Tensor *weight, float eps, uint32_t storage) {
    InklingNormBf16Params p{rows_, storage, cfg_.width, x.stride, cfg_.width, eps, weight ? 1u : 0u};
    g.add("inkling_rmsnorm_bf16", {view(x), weight ? weight->buffer : dummy_, slotView(slot, storage, cfg_.width)}, p,
          {storage}, {256, 1, 1});
  }
  // The float segment of an F32 tensor: its exact BF16 shadow once the original is released (releaseF32Originals).
  static justfit::ops::QuantizedSegment floatSegment(const Tensor &t, uint32_t out, uint32_t in) {
    return !t.buffer && t.exactBf16 ? justfit::ops::QuantizedSegment::floatsBf16(out, in, t.exactBf16)
                                    : justfit::ops::QuantizedSegment::floats(out, in, t.buffer);
  }
  // A float (F32) projection of bf16 input rows already in `input`
  void linearFromBf16(CommandGraph &g, const MetalBuffer &input, uint32_t rows, const Tensor &t, const Act &y) {
    using namespace justfit::ops;
    const uint32_t in = static_cast<uint32_t>(t.dims[0]), out = static_cast<uint32_t>(t.dims[1]);
    if (splash174Packed && (!dryRun_ || !t.buffer) && rows <= 16 && t.exactBf16 &&
        linear_->ggufFloatTile(rows, out) == FloatTile::Simdgroup) {
      g.add("gguf_float_f32_bw",
            {backend_.view(input, 0, uint64_t(rows) * in * 2), t.exactBf16,
             heap_->view(y.offset, uint64_t(rows - 1) * y.stride + y.cols)},
            GgufFloatParams{rows, in, out, y.stride, 0}, {out / 8, 1, 1}, {512, 1, 1});
      return;
    }
    addGgufFloat(g, backend_.view(input, 0, uint64_t(rows) * in * 2), floatSegment(t, out, in),
                 heap_->view(y.offset, uint64_t(rows - 1) * y.stride + y.cols), rows, y.stride, 0, FloatOutput::Float32,
                 linear_->ggufFloatTile(rows, out));
  }

  // The engine's grouped GGUF expert kernels with the Inkling router and
  // situ activation. Routes per row = top_k + 1: the engine's grouping always
  // appends a shared-expert route, which here reads expert 0 of the routed
  // slab at weight zero and is never combined.
  uint32_t moeTileRows(uint32_t rows) const {
    static const uint32_t pfTile = (std::getenv("INKLING_MOE_TILE_ROWS") && std::atoi(std::getenv("INKLING_MOE_TILE_ROWS")) == 64) ? 64u : 32u;
    if (sharedTile8_ && rows <= kSharedRows)
      return 8u;
    return rows * cfg_.topK <= cfg_.experts ? 8u : pfTile;
  }
  uint32_t moeTiles(uint32_t rows) const {
    const uint32_t t = moeTileRows(rows), routes = rows * cfg_.topK;
    return std::min(routes / t + cfg_.experts, routes) + (rows + t - 1) / t;
  }
  void allocateMoe() {
    uint64_t groupedRows = 0;
    for (uint32_t rows : {1u, 8u, maxRows_})
      groupedRows = std::max<uint64_t>(groupedRows, uint64_t(moeTiles(rows)) * moeTileRows(rows));
    const uint32_t rpr = cfg_.topK + 1;
    auto a = [&](uint64_t bytes, const char *label) {
      MetalBuffer b = backend_.allocateBuffer(bytes, BufferStorage::Shared, label);
      std::memset(b.contents(), 0, b.sizeBytes());
      return b;
    };
    moeSel_ = a(uint64_t(maxRows_) * rpr * 4, "moe-selected");
    moeW_ = a(uint64_t(maxRows_) * rpr * 4, "moe-weights");
    moeTiles_ = a(uint64_t(groupedRows) * 8 + 64, "moe-tiles");
    moeTileCount_ = a(16, "moe-tile-count");
    moeGrouped_ = a(groupedRows * 4, "moe-grouped-routes");
    moeRouteRows_ = a(uint64_t(maxRows_) * rpr * 4, "moe-route-rows");
    moeXb_ = a(uint64_t(maxRows_) * cfg_.width * 2, "moe-xb");
    const uint32_t smallRows = std::min<uint32_t>(maxRows_, sharedVerifyOn() ? kSharedRows : 2 * kDraftRows);
    // DFlash2 wide MoE (16-row lone tree, never aliased): 16 * topK + 1 tiles of 16 rows
    static const bool wideAlloc = std::getenv("INKLING_DFLASH_TREE_WIDE_MOE") && std::atoi(std::getenv("INKLING_DFLASH_TREE_WIDE_MOE")) != 0;
    const uint64_t wideRows = wideAlloc && maxRows_ >= 512 ? uint64_t(16u * cfg_.topK + 1u) * 16u : 0u;
    const uint64_t standaloneRows = moeAliasOn()
        ? std::max<uint64_t>(uint64_t(moeTiles(smallRows)) * moeTileRows(smallRows), wideRows) : groupedRows;
    moeIn_ = a(standaloneRows * cfg_.width * 2, "moe-in");
    const int moePfModeAlloc = std::getenv("INKLING_MOE_PREFILL_FUSED") ? std::atoi(std::getenv("INKLING_MOE_PREFILL_FUSED")) : 0;
    uint64_t guRows = groupedRows;
    if (moePfModeAlloc & 1) {
      // Any batch with rows * topK <= experts runs tileRows == 8 (rowdot -> moeGu_); size for that exact max!
      const uint32_t maxRowdotRows = std::min<uint32_t>(maxRows_, std::max<uint32_t>(2u * kDraftRows, cfg_.experts / std::max<uint32_t>(1u, cfg_.topK)));
      guRows = 0;
      for (uint32_t r : {1u, 8u, maxRowdotRows, std::min<uint32_t>(maxRows_, sharedVerifyOn() ? kSharedRows : 1u)})
        guRows = std::max<uint64_t>(guRows, uint64_t(moeTiles(r)) * moeTileRows(r));
    }
    moeGu_ = a(guRows * 2 * cfg_.ff * 2, "moe-gu");
    moeAct_ = a(standaloneRows * ffWidth() * 2, "moe-act");
    // a shared verify's 8-row tiles of up to kSharedRows rows
    const uint32_t sharedTiles = sharedVerifyOn() ? std::min(kSharedRows * cfg_.topK / 8 + cfg_.experts, kSharedRows * cfg_.topK) + kSharedRows / 8 : 0u;
    moeSums_ = a(uint64_t(std::max(moeTiles(8), sharedTiles)) * table16_sums_per_tile(std::max(cfg_.width, ffWidth())) * 4 + 64, "moe-sums");
    moeOut_ = a(standaloneRows * cfg_.width * 2, "moe-out");
    // 2.8.1: every graph takes these from the heap (groupedMoe scratch); their allocation sizes join the reserve
    if (!std::getenv("INKLING_MOE_ARENAS"))
      for (MetalBuffer *b : {&moeIn_, &moeAct_, &moeOut_}) {
        releasedArenaBytes_ += b->allocatedBytes();
        *b = MetalBuffer{};
      }
  }
  // preCast: moeXb_ already holds the bf16 normed rows (rmsnorm_bf16)
  // skipRoute (analysis, moeBench): the routes and the bf16 rows are already in
  // moeSel_ / moeW_ / moeXb_.
  void groupedMoe(CommandGraph &g, const Act &xn, const Act &routerLogits, uint32_t ip, const Act &moe,
                  bool preCast = false, bool skipRoute = false) {
    if (!moeSel_)
      allocateMoe();
    const uint32_t rows = rows_, k = cfg_.topK, rpr = k + 1;
    const Experts &gu = experts_.at(name(ip, "ffn_gate_up_exps.weight"));
    const Experts &dn = experts_.at(name(ip, "ffn_down_exps.weight"));
    static const bool wideMoeOn = [] {
      const char *flag = std::getenv("INKLING_DFLASH_TREE_WIDE_MOE");
      return flag && std::atoi(flag) != 0;
    }();
    static const bool routeOn = !std::getenv("INKLING_ROUTE_GROUP") || std::atoi(std::getenv("INKLING_ROUTE_GROUP")) != 0;
    static const bool wideSg = std::getenv("INKLING_MOE_SGU") && std::atoi(std::getenv("INKLING_MOE_SGU")) != 0 &&
                               std::getenv("INKLING_MOE_SGD") && std::atoi(std::getenv("INKLING_MOE_SGD")) != 0;
    const bool wideMoe = wideMoeOn && wideSg && routeOn && tree_ && rows == 16 && cfg_.experts == 128 && k == 8 &&
                         maxRows_ >= 512 && !skipRoute && !moeCapture_ && !std::getenv("INKLING_KEEP_SHARED_TILES") &&
                         (!std::getenv("INKLING_SITU_LIVE") || std::atoi(std::getenv("INKLING_SITU_LIVE")) != 0) &&
                         (!std::getenv("INKLING_MOE_ROWDOT") || std::atoi(std::getenv("INKLING_MOE_ROWDOT")) != 0) &&
                         gu.seg.formatId == GGUF_FMT_IQ4NL && dn.seg.formatId == GGUF_FMT_IQ4NL && cfg_.ff % 32 == 0 &&
                         gu.outPerExpert == 2 * cfg_.ff && dn.outPerExpert % 64 == 0 && dn.in % GGUF_STAGED_STEP == 0;
    const uint32_t tileRows = wideMoe ? 16u : moeTileRows(rows);
    const uint32_t tiles = wideMoe ? rows * k + 1u : moeTiles(rows);
    const bool aliased = moeAliasOn() && rows > 2 * kDraftRows && segs_.empty();
    if (aliased && !liveLog_ && !heap_->placements)
      throw std::logic_error("wide MoE overlay has no checked graph plan");
    const uint64_t groupedRows = uint64_t(tiles) * tileRows;
    // Record three allocations inside this visit's heap mark. The existing
    // planner derives closed intervals from their real dispatch bindings.
    const auto scratch = [&](const MetalBuffer &standalone, uint32_t columns) {
      if (!aliased && standalone)
        return standalone;
      if (!aliased && heap_->placements)
        throw std::logic_error("MoE scratch in a planned forward that does not overlay it");
      const uint64_t floats = groupedRows * columns / 2;
      return heap_->view(heap_->alloc(floats), floats);
    };
    const MetalBuffer moeIn = scratch(moeIn_, cfg_.width);
    const MetalBuffer moeAct = scratch(moeAct_, ffWidth());
    const MetalBuffer moeOut = scratch(moeOut_, cfg_.width);
    // gate|up rows: the arena while it is kept (fitHeap's baseline pass, INKLING_MOE_ARENAS=1), else the heap
    const MetalBuffer moeGu = moeGu_ ? moeGu_ : scratch(moeGu_, 2 * cfg_.ff);
    if (aliased && !dryRun_)
      ++moeAliasWindows_;
    InklingRouteParams rp{rows, cfg_.experts, k, cfg_.weightScale, 0, rpr};
    if (moeCapture_)
      moeCaptureIps_.push_back(ip);
    MoeGroupParams gp{rows, k, tileRows, cfg_.experts};
    // routing, grouping and the shared-tile drop in one dispatch for decode and
    // verify steps (INKLING_ROUTE_GROUP=0: three)
    static const bool routeGroupOn = !std::getenv("INKLING_ROUTE_GROUP") || std::atoi(std::getenv("INKLING_ROUTE_GROUP")) != 0;
    static const bool sharedRouteGroup =
        !std::getenv("INKLING_SHARED_ROUTE_GROUP") || std::atoi(std::getenv("INKLING_SHARED_ROUTE_GROUP")) != 0;
    const bool routeGroup = routeGroupOn && !skipRoute &&
                            (rows <= 16 || (sharedRouteGroup && !segs_.empty() && tileRows == 8 && rows <= kSharedRows)) &&
                            cfg_.experts <= 128 && !moeCapture_ &&
                            !std::getenv("INKLING_KEEP_SHARED_TILES");
    if (skipRoute)
      preCast = true;
    else if (!routeGroup)
      g.add("inkling_route", {view(routerLogits), w(name(ip, "exp_probs_b.bias")).buffer, moeSel_, moeW_}, rp,
            {ceilDiv(rows, 4)}, {128, 1, 1});
    if (!preCast) {
      InklingCastParams c{rows, rows, cfg_.width, xn.stride, cfg_.width};
      g.add("inkling_to_bf16", {view(xn), moeXb_}, c, {ceilDiv(uint64_t(rows) * cfg_.width, 256)});
    }
    // INKLING_MOE_SGU=1 / INKLING_MOE_SGD=1 (M5 private candidate, default off; kernels/shared/inkling_moe_gu.metal):
    // the IQ4_NL gate/up pass with situ, and the IQ4_NL down pass, after Splash 1.7.2's expert passes: one dispatch
    // each, a tile of <= 2 live rows on a column tile, more on the 8-row staged tile. Only for verify batches of at
    // least INKLING_MOE_SGU_MIN_ROWS rows (6; fewer: mostly 1-row tiles, too few threadgroups, slower) on the
    // routed-and-grouped dispatch, whose grouped rows they take in route order (inkling_route_group_ordered: the
    // staged tile gives a row the same bits only at the same place). Q8_0 visits keep the row-dot.
    static const bool sguEnv = std::getenv("INKLING_MOE_SGU") && std::atoi(std::getenv("INKLING_MOE_SGU")) != 0;
    static const bool sgdEnv = std::getenv("INKLING_MOE_SGD") && std::atoi(std::getenv("INKLING_MOE_SGD")) != 0;
    static const uint32_t sguMinRows =
        std::getenv("INKLING_MOE_SGU_MIN_ROWS") ? uint32_t(std::atoi(std::getenv("INKLING_MOE_SGU_MIN_ROWS"))) : 6u;
    static const bool sguRowdot = !std::getenv("INKLING_MOE_ROWDOT") || std::atoi(std::getenv("INKLING_MOE_ROWDOT")) != 0;
    static const bool sguSituLive = !std::getenv("INKLING_SITU_LIVE") || std::atoi(std::getenv("INKLING_SITU_LIVE")) != 0;
    const bool sgBase = routeGroup && ((rows >= sguMinRows && tileRows == 8 && sguRowdot) || wideMoe);
    const bool sgu = sguEnv && sgBase && sguSituLive && gu.seg.formatId == GGUF_FMT_IQ4NL && gu.outPerExpert == 2 * cfg_.ff &&
                     cfg_.ff % 32 == 0;
    const bool sgd = sgdEnv && sgBase && dn.seg.formatId == GGUF_FMT_IQ4NL && dn.outPerExpert % 64 == 0 &&
                     dn.in % GGUF_STAGED_STEP == 0;
    static const bool gridOn = [] {
      const char *flag = std::getenv("INKLING_DFLASH_WIDE_GRID");
      return flag && std::atoi(flag) != 0;
    }();
    const bool indirect = gridOn && wideMoe && sgu && sgd && cfg_.ff == 1152 && dn.outPerExpert == 2304;
    if (routeGroup) {
      InklingRouteGroupParams rg{rp, tileRows};
      g.add(indirect ? "inkling_route_group_ordered_indirect"
                     : sgu || sgd ? "inkling_route_group_ordered" : "inkling_route_group",
            {view(routerLogits), w(name(ip, "exp_probs_b.bias")).buffer, moeSel_, moeW_, moeTiles_, moeTileCount_,
             moeGrouped_, moeRouteRows_},
            rg, {1, 1, 1}, {256, 1, 1});
    } else
      g.add("moe_group_routes", {moeSel_, moeTiles_, moeTileCount_, moeGrouped_, moeRouteRows_}, gp, {1, 1, 1},
            {256, 1, 1});
    // The engine's grouping appends shared-expert tiles (Qwen); Inkling has
    // none, and its combine reads only the routed slots: drop them.
    if (!routeGroup && !std::getenv("INKLING_KEEP_SHARED_TILES")) {
      InklingElementParams dp{1, 1, 0, 0, 0, float(ceilDiv(rows, tileRows))};
      g.add("inkling_drop_tiles", {moeTileCount_}, dp, {1}, {1, 1, 1});
    }
    moeTileBytes_ = experts_.at(name(ip, "ffn_gate_up_exps.weight")).bytesPerExpert +
                    experts_.at(name(ip, "ffn_down_exps.weight")).bytesPerExpert;
    MoeGatherParams gat{tileRows, cfg_.width, rpr};
    const uint32_t F = ffWidth();
    // Register (Table16) tiles for 8-row decode tiles on Apple9, staged
    // tiles otherwise: on Apple10 the staged tiles' matmul2d runs on the
    // neural accelerators (M5 12K 8-row verify 61.4 -> 59.1 ms). Override:
    // INKLING_MOE_STAGED=0/1.
    static const char *stagedEnv = std::getenv("INKLING_MOE_STAGED");
    const bool staged = stagedEnv ? std::atoi(stagedEnv) != 0
                                  : justfit::ops::gpuFamilyClass(backend_.capabilities().appleGpuFamily) ==
                                        justfit::ops::GpuFamilyClass::Apple10;
    // Row-dot expert tiles (inkling_rowdot.metal) for 8-row tiles: no MMA,
    // only the live rows (12K verify 8/4/1 rows: M5 vs staged 59.2/47.1/31.2
    // -> 53.6/41.4/28.5 ms, M4 vs register 64.5/51.6/35.0 -> 63.8/48.8/33.1).
    // INKLING_MOE_ROWDOT=0 returns to the MMA tiles.
    static const char *rowdotEnv = std::getenv("INKLING_MOE_ROWDOT");
    const bool rowdot = tileRows == 8 && (!rowdotEnv || std::atoi(rowdotEnv) != 0);
    const bool reg = tileRows == 8 && !staged && !rowdot && F % 64 == 0;
    const bool directK2 = splash174Moe && !dryRun_ && rows == 8 && sgu;
    const bool downK2 = splash174Moe && !dryRun_ && rows == 8 && sgd;
    if (reg)
      g.add("moe_gather_table16", {moeXb_, moeGrouped_, moeTileCount_, moeIn, moeSums_}, gat,
            {tiles, cfg_.width / 256, 1}, {256, 1, 1});
    else if (!directK2 && !wideMoe) {
      static const int opt4VecGatherM = std::getenv("INKLING_OPT4_VEC") ? std::atoi(std::getenv("INKLING_OPT4_VEC")) : 0; const bool opt4VecGather = (opt4VecGatherM == 1) || ((opt4VecGatherM & 4) != 0);
      if (opt4VecGather && cfg_.width % 4 == 0)
        g.add("moe_gather_rows_v4", {moeXb_, moeGrouped_, moeTiles_, moeTileCount_, moeIn}, gat,
              {tiles, ceilDiv(cfg_.width / 4, 256), 1}, {256, 1, 1});
      else
        g.add("moe_gather_rows", {moeXb_, moeGrouped_, moeTiles_, moeTileCount_, moeIn}, gat,
              {tiles, cfg_.width / 256, 1}, {256, 1, 1});
    }
    const std::string kernel = reg ? "moe_expert_gguf_sg_a" : "moe_expert_gguf_m" + std::to_string(tileRows) + "_a";
    auto pass = [&](const Experts &e, const MetalBuffer &input, const MetalBuffer &output) {
      std::vector<MetalBuffer> b{input};
      if (reg)
        b.push_back(moeSums_);
      b.insert(b.end(), {moeTiles_, moeTileCount_, e.seg.plane0, e.seg.plane1Slot(), e.seg.meta, e.seg.plane0,
                         e.seg.plane1Slot(), e.seg.meta, output, output});
      MoeGgufExpertParams ep{e.in, e.outPerExpert, cfg_.experts, e.seg.formatId, e.seg.formatId};
      g.add(kernel, std::move(b), ep, {e.outPerExpert / GGUF_TILE_COLUMNS, tiles, 1},
            {reg ? GGUF_REGISTER_THREADS : GGUF_STAGED_THREADS, 1, 1});
    };
    auto passRowdot = [&](const Experts &e, const MetalBuffer &input, const MetalBuffer &output) {
      MoeGgufExpertParams ep{e.in, e.outPerExpert, cfg_.experts, e.seg.formatId, e.seg.formatId};
      static const bool h2 = std::getenv("INKLING_ROWDOT_H2") && std::atoi(std::getenv("INKLING_ROWDOT_H2")) != 0;
      static const bool v2 = std::getenv("INKLING_ROWDOT_V2") && std::atoi(std::getenv("INKLING_ROWDOT_V2")) != 0;
      const char *rk = h2 ? "inkling_moe_rowdot_h2_exact" : (v2 ? "inkling_moe_rowdot2" : "inkling_moe_rowdot");
      g.add(rk, {input, moeTiles_, moeTileCount_, e.seg.plane0, e.seg.meta, output}, ep,
            {e.outPerExpert / 32, tiles, 1}, {128, 1, 1});
    };
    static const int moePrefillMode = std::getenv("INKLING_MOE_PREFILL_FUSED") ? std::atoi(std::getenv("INKLING_MOE_PREFILL_FUSED")) : 0;
    const bool canSpec = !rowdot && !reg && (tileRows == 32 || tileRows == 64) &&
                         (gu.seg.formatId == GGUF_FMT_IQ4NL || gu.seg.formatId == GGUF_FMT_Q80) &&
                         (dn.seg.formatId == GGUF_FMT_IQ4NL || dn.seg.formatId == GGUF_FMT_Q80) &&
                         (cfg_.ff % GGUF_STAGED_COLUMNS == 0);
    // INKLING_PREFILL_PAIRED (ported from the M5/M6 RC): 32-row IQ4_NL gate/up tiles run gate/up + SiTU as one paired
    // kernel writing the activation (bit-preserving: the BF16 boundary of the separate kernels is kept).
    static const bool pairedEnv = std::getenv("INKLING_PREFILL_PAIRED") != nullptr;
    const bool pairedGu = pairedEnv && canSpec && tileRows == 32 && gu.seg.formatId == GGUF_FMT_IQ4NL &&
                          gu.outPerExpert == 2 * cfg_.ff && cfg_.ff % 32 == 0;
    if (canSpec && (moePrefillMode > 0 || pairedGu)) {
      if (pairedGu) {
        struct InklingPairedParams { MoeGgufExpertParams ep; uint32_t stride; float beta, linearBeta; };
        InklingPairedParams pp{{gu.in, gu.outPerExpert, cfg_.experts, gu.seg.formatId, gu.seg.formatId}, F, cfg_.situBeta,
                               cfg_.situLinearBeta};
        g.add("inkling_m32_paired_situ", {moeIn, moeTiles_, moeTileCount_, gu.seg.plane0, gu.seg.plane1Slot(), gu.seg.meta, moeAct},
              pp, {cfg_.ff / 32, tiles, 1}, {64, 1, 1});
      } else if (moePrefillMode & 1) {
        struct InklingMoeGuSituParams {
          uint32_t input_size, ff, out_stride, experts, format;
          float beta, linear_beta;
        };
        InklingMoeGuSituParams gup{gu.in, cfg_.ff, F, cfg_.experts, gu.seg.formatId, cfg_.situBeta, cfg_.situLinearBeta};
        static const bool moeR4 = std::getenv("INKLING_MOE_R4") && std::atoi(std::getenv("INKLING_MOE_R4")) != 0;
        static const bool moeR24 = std::getenv("INKLING_MOE_R24") && std::atoi(std::getenv("INKLING_MOE_R24")) != 0;
        static const bool moeK64 = std::getenv("INKLING_MOE_K64") && std::atoi(std::getenv("INKLING_MOE_K64")) != 0;
        const char *kgu = tileRows == 64
                              ? (gu.seg.formatId == GGUF_FMT_IQ4NL ? "inkling_moe_gguf_m64_gu_situ_iq4nl"
                                                                   : "inkling_moe_gguf_m64_gu_situ_q80")
                              : (gu.seg.formatId == GGUF_FMT_IQ4NL
                                     ? (moeK64 ? "inkling_moe_gguf_m32_gu_situ_iq4nl_r24_k64" : moeR4 ? "inkling_moe_gguf_m32_gu_situ_iq4nl_r4" : moeR24 ? "inkling_moe_gguf_m32_gu_situ_iq4nl_r24" : "inkling_moe_gguf_m32_gu_situ_iq4nl")
                                     : (moeK64 ? "inkling_moe_gguf_m32_gu_situ_q80_r24_k64" : moeR4 ? "inkling_moe_gguf_m32_gu_situ_q80_r4" : moeR24 ? "inkling_moe_gguf_m32_gu_situ_q80_r24" : "inkling_moe_gguf_m32_gu_situ_q80"));
        g.add(kgu, {moeIn, moeTiles_, moeTileCount_, gu.seg.plane0, gu.seg.plane1Slot(), gu.seg.meta, moeAct}, gup,
              {cfg_.ff / GGUF_STAGED_COLUMNS, tiles, 1}, {GGUF_STAGED_THREADS, 1, 1});
      } else {
        pass(gu, moeIn, moeGu);
        const uint32_t grouped = tiles * tileRows;
        InklingSituParams sp{grouped, cfg_.ff, cfg_.situBeta, cfg_.situLinearBeta, F};
        g.add("inkling_situ_bf16", {moeGu, moeAct}, sp, {ceilDiv(uint64_t(grouped) * cfg_.ff, 256)});
      }
      if (moePrefillMode & 2) {
        MoeGgufExpertParams dnp{dn.in, dn.outPerExpert, cfg_.experts, dn.seg.formatId, dn.seg.formatId};
        static const bool moeR4dn = std::getenv("INKLING_MOE_R4") && std::atoi(std::getenv("INKLING_MOE_R4")) != 0;
        static const bool moeR24dn = std::getenv("INKLING_MOE_R24") && std::atoi(std::getenv("INKLING_MOE_R24")) != 0;
        static const bool moeK64dn = std::getenv("INKLING_MOE_K64") && std::atoi(std::getenv("INKLING_MOE_K64")) != 0;
        const char *kdn = tileRows == 64
                              ? (dn.seg.formatId == GGUF_FMT_IQ4NL ? "inkling_moe_gguf_m64_dn_iq4nl"
                                                                   : "inkling_moe_gguf_m64_dn_q80")
                              : (dn.seg.formatId == GGUF_FMT_IQ4NL
                                     ? (moeK64dn ? "inkling_moe_gguf_m32_dn_iq4nl_r24_k64" : moeR4dn ? "inkling_moe_gguf_m32_dn_iq4nl_r4" : moeR24dn ? "inkling_moe_gguf_m32_dn_iq4nl_r24" : "inkling_moe_gguf_m32_dn_iq4nl")
                                     : (moeK64dn ? "inkling_moe_gguf_m32_dn_q80_r24_k64" : moeR4dn ? "inkling_moe_gguf_m32_dn_q80_r4" : moeR24dn ? "inkling_moe_gguf_m32_dn_q80_r24" : "inkling_moe_gguf_m32_dn_q80"));
        g.add(kdn, {moeAct, moeTiles_, moeTileCount_, dn.seg.plane0, dn.seg.plane1Slot(), dn.seg.meta, moeOut}, dnp,
              {dn.outPerExpert / GGUF_TILE_COLUMNS, tiles, 1}, {GGUF_STAGED_THREADS, 1, 1});
      } else {
        pass(dn, moeAct, moeOut);
      }
    } else {
      if (sgu) {
        struct Params {
          MoeGgufExpertParams ep;
          uint32_t ff, stride;
          float beta, linearBeta;
        };
        Params sp{{gu.in, gu.outPerExpert, cfg_.experts, gu.seg.formatId, gu.seg.formatId}, cfg_.ff, F,
                  cfg_.situBeta, cfg_.situLinearBeta};
        if (directK2 || wideMoe) {
          struct DirectParams {
            Params sgu;
            uint32_t routesPerRow;
          };
          g.add(wideMoe ? "inkling_moe_gu_sgu_direct_wide"
                            : "inkling_moe_gu_sgu_direct_k2",
                {moeXb_, moeTiles_, moeTileCount_, gu.seg.plane0, gu.seg.plane1Slot(), gu.seg.meta, moeAct, moeGrouped_},
                DirectParams{sp, rpr}, {cfg_.ff / 32, tiles, 1}, {wideMoe ? 64u : 128u, 1, 1});
          if (indirect)
            g.gpuIndirectGrid(2);
        } else {
          g.add("inkling_moe_gu_sgu",
                {moeIn, moeTiles_, moeTileCount_, gu.seg.plane0, gu.seg.plane1Slot(), gu.seg.meta, moeAct, moeGu}, sp,
                {cfg_.ff / 32, tiles, 1}, {64, 1, 1});
        }
      } else if (rowdot)
        passRowdot(gu, moeIn, moeGu);
      else
        pass(gu, moeIn, moeGu);
      const uint32_t grouped = tiles * tileRows;
      InklingSituParams sp{grouped, cfg_.ff, cfg_.situBeta, cfg_.situLinearBeta, F};
      // the row-dot passes read live rows only (INKLING_SITU_LIVE=0: every grouped row)
      if (!sgu) {
        if (rowdot && sguSituLive)
          g.add("inkling_situ_live", {moeGu, moeAct, moeTiles_, moeTileCount_}, sp, {ceilDiv(uint64_t(grouped) * cfg_.ff, 256)});
        else
          g.add("inkling_situ_bf16", {moeGu, moeAct}, sp, {ceilDiv(uint64_t(grouped) * cfg_.ff, 256)});
      }
      if (sgd) {
        MoeGgufExpertParams ep{dn.in, dn.outPerExpert, cfg_.experts, dn.seg.formatId, dn.seg.formatId};
        g.add(wideMoe ? "inkling_moe_dn_sgd_wide"
                            : downK2 ? "inkling_moe_dn_sgd_k2" : "inkling_moe_dn_sgd",
              {moeAct, moeTiles_, moeTileCount_, dn.seg.plane0, dn.seg.meta, moeOut}, ep,
              {dn.outPerExpert / 64, tiles, 1}, {downK2 ? 128u : 64u, 1, 1});
        if (indirect)
          g.gpuIndirectGrid(2);
      } else if (rowdot) {
        passRowdot(dn, moeAct, moeOut);
      } else if (reg) {
        g.add("moe_prepare_table16", {moeAct, moeTileCount_, moeIn, moeSums_}, F, {tiles, ceilDiv(F, 256), 1}, {256, 1, 1});
        pass(dn, moeIn, moeOut);
      } else {
        pass(dn, moeAct, moeOut);
      }
    }
    InklingRouteParams cp{rows, cfg_.experts, k, cfg_.weightScale, cfg_.width, rpr};
    static const int opt4VecCombM = std::getenv("INKLING_OPT4_VEC") ? std::atoi(std::getenv("INKLING_OPT4_VEC")) : 0; const bool opt4VecComb = (opt4VecCombM == 1) || ((opt4VecCombM & 8) != 0);
    if (opt4VecComb && cfg_.width % 4 == 0 && k <= 16)
      g.add("inkling_combine_grouped_v4", {moeOut, moeRouteRows_, moeW_, view(moe)}, cp,
            {ceilDiv(cfg_.width / 4, 256), rows, 1}, {256, 1, 1});
    else
      g.add("inkling_combine_grouped", {moeOut, moeRouteRows_, moeW_, view(moe)}, cp,
            {ceilDiv(uint64_t(rows) * cfg_.width, 256)});
  }

  // The DSpark features: inputs of schedule steps 5, 23 and 41, and the
  // final normed hidden state (slot 3).
  void capture(CommandGraph &g, const Act &x, uint32_t slot) {
    if (!drafter_)
      return;
    InklingElementParams p{rows_, cfg_.width, x.stride, 0, 4 * cfg_.width, 0};
    g.add("inkling_copy", {view(x), backend_.view(feat_, uint64_t(slot) * cfg_.width * 4,
                                                  (uint64_t(rows_ - 1) * 4 + 1) * cfg_.width * 4)},
          p, {ceilDiv(uint64_t(rows_) * cfg_.width, 256)});
  }
  // outSlot (INKLING_HEAP_LIVE): visit output goes to a reused slot instead of a new allocation below the mark
  Act layer(CommandGraph &g, uint32_t visit, uint32_t ip, const Act &curIn,
            std::vector<Act> &blocks, std::optional<std::vector<Act>> bank, const Act *outSlot = nullptr) {
    {
      const uint32_t step = step_++;
      if (step == 5 || step == 23 || step == 41)
        capture(g, curIn, step == 5 ? 0 : step == 23 ? 1 : 2);
    }
    if (visitDump_)
      dumpRows(g, curIn, xDump_, visit, cfg_.width);
    // the visit's output lives below the scratch mark (the FFN post conv writes it)
    const Act out = outSlot ? *outSlot : alloc(cfg_.width);
    const uint64_t mark = heap_->mark();
    const bool swa = cfg_.swa[ip];
    const uint32_t kvw = cfg_.kvHeads * cfg_.headDim, qw = cfg_.heads * cfg_.headDim;
    const Act inpSA = curIn;
    std::optional<Act> messages;
    if (bank)
      messages = mix(g, *bank, w(name(ip, "loop_msg_query.weight")), 4);
    Act inputs[3] = {curIn, curIn, curIn};
    if (const Tensor *rq = maybe(name(ip, "attn_res_query.weight"))) {
      std::vector<Act> sources = blocks;
      sources.push_back(curIn);
      const uint32_t q = swa ? 1 : 3;
      const Act mixed = mix(g, sources, *rq, q);
      for (uint32_t j = 0; j < 3; ++j)
        inputs[j] = column(mixed, swa ? 0 : j, cfg_.width);
    }
    static const char *kCtrl[4] = {"q", "k", "v", "ffn"};
    if (messages) {
      const Act ms[3] = {column(*messages, 0, cfg_.width), column(*messages, 1, cfg_.width), column(*messages, 2, cfg_.width)};
      Act ys[3];
      if (controlBatch(g, inputs, ms, ys, 3, ip, kCtrl)) {
        for (uint32_t j = 0; j < 3; ++j)
          inputs[j] = ys[j];
      } else {
        static const bool visit31Sg = [] {
          const char *value = std::getenv("INKLING_PREFILL_VISIT31_SG");
          return value && std::string_view(value) == "1";
        }();
        const bool pinQK = visit31Sg && prefillPhase && visit == 31 && rows_ > 512;
        for (uint32_t j = 0; j < 3; ++j)
          inputs[j] = control(g, inputs[j], ms[j], ip, kCtrl[j], pinQK && j < 2);
      }
    }
    Act in[3];
    int slot[3] = {-1, -1, -1};
    const bool normToSlot = fusedSmall() && fusedPart_.count(name(ip, "attn_q.weight"));
    if (normToSlot) {
      // the normed inputs feed only the fused projections: write them as bf16 slots
      uint32_t storage = 0;
      for (size_t gi = 0; gi < fuseGroups(ip).size(); ++gi)
        storage = std::max(storage, storageRowsFor("blk." + std::to_string(ip) + ".fused" + std::to_string(gi), rows_));
      static const char *kNorm3[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"};
      const int distinct = swa && !messages ? 1 : 3;
      // the three norms in one dispatch (INKLING_NORM3=0: three)
      static const bool norm3 = !std::getenv("INKLING_NORM3") || std::atoi(std::getenv("INKLING_NORM3")) != 0;
      const bool batched = norm3 && distinct == 3 && inputs[1].stride == inputs[0].stride &&
                           inputs[2].stride == inputs[0].stride;
      for (int j = 0; j < 3; ++j) {
        const int src = j < distinct ? j : 0;
        in[j] = inputs[src]; // identity for grouping; the data is in the slot
        slot[j] = src;
        if (j < distinct && !batched)
          rmsnormToSlot(g, inputs[j], j, &w(name(ip, swa ? "attn_norm.weight" : kNorm3[j])), cfg_.eps, storage);
      }
      if (batched) {
        const Tensor *nw[3];
        for (int j = 0; j < 3; ++j)
          nw[j] = &w(name(ip, swa ? "attn_norm.weight" : kNorm3[j]));
        InklingNormBf16Params np{rows_, storage, cfg_.width, inputs[0].stride, cfg_.width, cfg_.eps, 1u};
        g.add("inkling_rmsnorm_bf16_3",
              {view(inputs[0]), view(inputs[1]), view(inputs[2]), nw[0]->buffer, nw[1]->buffer, nw[2]->buffer,
               slotView(0, storage, cfg_.width), slotView(1, storage, cfg_.width), slotView(2, storage, cfg_.width)},
              np, {storage, 3, 1}, {256, 1, 1});
      }
    } else if (swa && messages) {
      for (int j = 0; j < 3; ++j) {
        in[j] = alloc(cfg_.width);
        rmsnorm(g, inputs[j], in[j], &w(name(ip, "attn_norm.weight")), cfg_.eps);
      }
    } else if (swa) {
      in[0] = alloc(cfg_.width);
      rmsnorm(g, inputs[0], in[0], &w(name(ip, "attn_norm.weight")), cfg_.eps);
      in[1] = in[2] = in[0];
    } else {
      static const char *kNorm[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
                                     "attn_v_inp_norm.weight"};
      for (int j = 0; j < 3; ++j) {
        in[j] = alloc(cfg_.width);
        rmsnorm(g, inputs[j], in[j], &w(name(ip, kNorm[j])), cfg_.eps);
      }
    }
    // projections
    const Act q = alloc(qw), kRaw = alloc(kvw), vRaw = alloc(kvw);
    const Act r = alloc(cfg_.heads * cfg_.relDim), sinks = alloc(cfg_.heads), gate = alloc(qw);
    std::optional<Act> kDyn, vDyn;
    std::vector<ProjectionOut> outs{{name(ip, "attn_q.weight"), q, in[0], slot[0]},
                                    {name(ip, "attn_k.weight"), kRaw, in[1], slot[1]},
                                    {name(ip, "attn_v.weight"), vRaw, in[2], slot[2]},
                                    {name(ip, "attn_gate.weight"), gate, in[0], slot[0]},
                                    {name(ip, "attn_rel.weight"), r, in[0], slot[0]},
                                    {name(ip, "attn_sink_proj.weight"), sinks, in[0], slot[0]}};
    if (!swa) {
      kDyn = alloc(cfg_.taps * cfg_.kvHeads);
      vDyn = alloc(cfg_.taps * cfg_.kvHeads);
      outs.push_back({name(ip, "attn_k_conv_proj.weight"), *kDyn, in[1], slot[1]});
      outs.push_back({name(ip, "attn_v_conv_proj.weight"), *vDyn, in[2], slot[2]});
    }
    projectAll(g, rows_, outs);
    const Act oAll = alloc(qw, ceilDiv(rows_, 16) * 16); // the MMA kernel stores whole 16-row tiles
    const Act oPad = segs_.empty() ? Act{} : alloc(qw, uint32_t(segs_.size()) * 16);
    bool deferredUnrotateO = false;
    auto attnRegion = [&](const Act &q, const Act &kRaw, const Act &vRaw, const Act &r, const Act &sinks,
                          const std::optional<Act> &kDyn, const std::optional<Act> &vDyn) {
    auto &hist = lane_->history[visit];
    const auto [k, v] = convKV(g, kRaw, vRaw, w(name(ip, "attn_k_conv.weight")), w(name(ip, "attn_v_conv.weight")),
                               kDyn ? &*kDyn : nullptr, vDyn ? &*vDyn : nullptr, cfg_.kvHeads, hist[0], hist[1]);
    // INKLING_FUSED_TAIL=0: the separate clip, norm and store dispatches
    static const bool fusedTail = !std::getenv("INKLING_FUSED_TAIL") || std::atoi(std::getenv("INKLING_FUSED_TAIL")) != 0;
    const bool tailTq4 = pages_->layout().format == justfit::kv::Format::TQ4;
    if (fusedTail && cfg_.headDim == 128) {
      // q and r clipped in one dispatch; K clipped, V normed and both stored in one (TQ4)
      const Tensor &qs = w(name(ip, "attn_q_clip.weight")), &rs = w(name(ip, "attn_rel_clip.weight"));
      InklingClipPairParams cp{{rows_, cfg_.heads, cfg_.headDim, q.stride, cfg_.qkClip, 1u, !swa ? 1u : 0u},
                               {rows_, cfg_.heads, cfg_.relDim, r.stride, cfg_.relClip, 1u, !swa ? 1u : 0u}};
      g.add("inkling_clip_pair", {view(q), qs.buffer, view(r), rs.buffer, tauNow()}, cp,
            {ceilDiv(uint64_t(rows_) * cfg_.heads * 2, 4)}, {128, 1, 1});
    } else {
      clip(g, q, cfg_.heads, cfg_.headDim, &w(name(ip, "attn_q_clip.weight")), cfg_.qkClip, !swa);
    }
    if (!(fusedTail && cfg_.headDim == 128 && tailTq4)) {
      clip(g, k, cfg_.kvHeads, cfg_.headDim, nullptr, cfg_.qkClip, false);
      rmsnorm(g, Act{v.offset, cfg_.headDim, cfg_.headDim}, Act{v.offset, cfg_.headDim, cfg_.headDim},
              nullptr, cfg_.eps, rows_ * cfg_.kvHeads, cfg_.headDim);
    }
    // per-head rows: v is dense [rows][kv_heads * head_dim]
    if (!(fusedTail && cfg_.headDim == 128))
      clip(g, r, cfg_.heads, cfg_.relDim, &w(name(ip, "attn_rel_clip.weight")), cfg_.relClip, !swa);
    if (fusedTail && cfg_.headDim == 128 && tailTq4) {
      InklingKvPairParams pp{{pagedKv(visit), 0, rows_, kvw, start_, k.stride, tq4Nc() & 1u},
                             {pagedKv(visit), 1, rows_, kvw, start_, v.stride, (tq4Nc() >> 1) & 1u}, cfg_.qkClip, cfg_.eps};
      g.add("inkling_kv_pair_tq4", {view(k), view(v), kvTable(visit)}, pp, {uint64_t(rows_) * cfg_.kvHeads * 2},
            {128, 1, 1});
    } else {
      const bool tq4 = pages_->layout().format == justfit::kv::Format::TQ4;
      InklingKvStoreParams p{pagedKv(visit), 0, rows_, kvw, start_, k.stride, tq4Nc() & 1u};
      InklingKvStoreParams pv{pagedKv(visit), 1, rows_, kvw, start_, v.stride, (tq4Nc() >> 1) & 1u};
      if (tq4) {
        g.add("inkling_kv_store_tq4", {view(k), kvTable(visit)}, p, {uint64_t(rows_) * cfg_.kvHeads}, {128, 1, 1});
        g.add("inkling_kv_store_tq4", {view(v), kvTable(visit)}, pv, {uint64_t(rows_) * cfg_.kvHeads}, {128, 1, 1});
      } else {
        g.add("inkling_kv_store", {view(k), kvTable(visit)}, p, {ceilDiv(uint64_t(rows_) * kvw, 256)});
        g.add("inkling_kv_store", {view(v), kvTable(visit)}, pv, {ceilDiv(uint64_t(rows_) * kvw, 256)});
      }
    }
    const Act o = inSeg_ ? Act{oPad.offset + uint64_t(segIndex_) * 16 * oPad.stride, oPad.cols, oPad.stride} : oAll;
    {
      InklingAttentionParams p{};
      p.kv = pagedKv(visit);
      p.rows = rows_;
      p.heads = cfg_.heads;
      p.kv_heads = cfg_.kvHeads;
      p.head_dim = cfg_.headDim;
      p.rel_dim = cfg_.relDim;
      const Tensor &bias = w(name(ip, "attn_rel_bias.weight"));
      p.extent = static_cast<uint32_t>(bias.dims[1]);
      p.window = swa ? cfg_.window : 0;
      p.start = start_;
      p.q_stride = q.stride;
      p.r_stride = r.stride;
      p.s_stride = sinks.stride;
      p.o_stride = o.stride;
      p.scale = 1.0f / std::sqrt(float(cfg_.headDim));
      p.splits = 1; // the MMA kernel divides its key blocks by splits
      if (cfg_.headDim != 128 || cfg_.relDim > 32)
        throw std::runtime_error("probe attention needs head_dim 128");
      const bool tq4 = pages_->layout().format == justfit::kv::Format::TQ4;
      const uint32_t keySpan = p.window ? std::min(start_ + rows_, p.window) : start_ + rows_;
      static const uint32_t mmaMin = std::getenv("INKLING_MMA_MIN") ? uint32_t(std::atoi(std::getenv("INKLING_MMA_MIN"))) : 512u;
      static const bool skipAttn = std::getenv("INKLING_DEBUG_SKIP_ATTN") != nullptr; // timing experiments only
      if (skipAttn && verify_) {
      } else if (tree_) {
        // a draft tree: the split MMA kernel with the tree's masks and positions
        if (cfg_.heads / cfg_.kvHeads > 4 || rows_ < 2 || rows_ > INKLING_TREE_MAX_ROWS)
          throw std::logic_error("inkling tree verify needs 2..16 rows and G <= 4");
        p.flags |= 2048u;
        // the relative bias as the chain's MMA verify takes it (a per-row table by
        // distance; the kernel picks each key's distance from the tree)
        if (biasTable() && p.extent <= 1024) {
          if (!biasTable_)
            biasTable_ = backend_.allocateBuffer(16ull * cfg_.heads * 1024 * 4, BufferStorage::Shared, "inkling-bias-table");
          g.add("inkling_relbias_table", {view(r), bias.buffer, biasTable_}, p, {ceilDiv(p.extent, 256), cfg_.heads, rows_},
                {256, 1, 1});
          p.flags |= 16u;
          mmaSplitAttention(g, p, q, kvTable(visit), dummy_, biasTable_, view(sinks), o, rows_);
        } else
          mmaSplitAttention(g, p, q, kvTable(visit), view(r), bias.buffer, view(sinks), o, rows_);
      } else if (tq4 && std::getenv("INKLING_PREFILL_CHECK") && std::atoi(std::getenv("INKLING_PREFILL_CHECK")) != 0 &&
                 attnCheck(g, visit, p, q, r, sinks, o, bias)) {
      } else if (rows_ >= 2 && rows_ <= 16 && keySpan > mmaMin && cfg_.heads / cfg_.kvHeads <= 4 && !std::getenv("INKLING_NO_MMA") && !std::getenv("INKLING_NO_VERIFY_MMA") &&
                 attnCheck(g, visit, p, q, r, sinks, o, bias)) {
      } else if (rows_ >= 2 && rows_ <= 16 && keySpan > mmaMin && cfg_.heads / cfg_.kvHeads <= 4 && !std::getenv("INKLING_NO_MMA") && !std::getenv("INKLING_NO_VERIFY_MMA")) {
        if (biasTable() && p.extent <= 1024) {
          if (!biasTable_)
            biasTable_ = backend_.allocateBuffer(16ull * cfg_.heads * 1024 * 4, BufferStorage::Shared, "inkling-bias-table");
          g.add("inkling_relbias_table", {view(r), bias.buffer, biasTable_}, p, {ceilDiv(p.extent, 256), cfg_.heads, rows_},
                {256, 1, 1});
          p.flags |= 16u;
          mmaSplitAttention(g, p, q, kvTable(visit), dummy_, biasTable_, view(sinks), o, rows_);
        } else
          mmaSplitAttention(g, p, q, kvTable(visit), view(r), bias.buffer, view(sinks), o, rows_);
      } else if (rows_ <= 8 && cfg_.heads / cfg_.kvHeads <= 4 && !std::getenv("INKLING_NO_SPLIT")) {
        const uint32_t keys = start_ + rows_;
        const uint32_t span = p.window ? std::min(keys, p.window) : keys;
        p.splits = std::clamp<uint32_t>((span + 255) / 256, 1, 64);
        if (!splitPart_)
          splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared,
                                               "inkling-split");
        g.add(tq4 ? "inkling_attention_split_tq4" : "inkling_attention_split",
              {view(q), kvTable(visit), splitPart_, view(r), bias.buffer, view(sinks), view(o)}, p,
              {p.splits, cfg_.kvHeads, rows_}, {256, 1, 1});
        g.add(tq4 ? "inkling_attention_merge_tq4" : "inkling_attention_merge", {splitPart_, view(o)}, p,
              {rows_, cfg_.heads, 1}, {128, 1, 1});
      } else if (rows_ >= 16 && cfg_.heads / cfg_.kvHeads <= 4 && !std::getenv("INKLING_NO_MMA")) {
        InklingClipParams rp{rows_, cfg_.heads, 128, q.stride, 0, 0, 0};
        const uint32_t G = cfg_.heads / cfg_.kvHeads;
        static const char *naxEnv = std::getenv("INKLING_ATTN_NAX");
        const bool nax = tq4 && (G == 2 || G == 3) && !(p.flags & 2u) &&
                         (naxEnv ? std::atoi(naxEnv) != 0
                                 : justfit::ops::gpuFamilyClass(backend_.capabilities().appleGpuFamily) ==
                                       justfit::ops::GpuFamilyClass::Apple10);
        static const bool opt4Fuse = std::getenv("INKLING_OPT4_FUSE") && std::atoi(std::getenv("INKLING_OPT4_FUSE")) != 0;
        if (tq4 && !(nax && opt4Fuse))
          g.add("inkling_rotate_q", {view(q)}, rp, {uint64_t(rows_) * cfg_.heads}, {128, 1, 1});
        if (nax) {
          static const char *rowsEnv = std::getenv("INKLING_NAX_ROWS");
          static const int naxV3e = std::getenv("INKLING_NAX_V3E") ? std::atoi(std::getenv("INKLING_NAX_V3E")) : 0;
          uint32_t R = rowsEnv ? uint32_t(std::atoi(rowsEnv)) : p.window ? 16u : 32u;
          std::string naxName = "inkling_attention_nax_tq4_g" + std::to_string(G) + "_r" + std::to_string(R);
          if (naxV3e == 1 && (R == 16 || (G == 3 && R == 32))) {
            naxName = "inkling_attention_naxv3e_tq4_g" + std::to_string(G) + "_r" + std::to_string(R);
          } else if (naxV3e == 2 && G == 3) {
            R = 16u; naxName = "inkling_attention_naxv3db_tq4_g3_r16";
          } else if (naxV3e == 3 && G == 3) {
            R = 24u; naxName = "inkling_attention_naxv3db_tq4_g3_r24";
          } else if (naxV3e == 4 && G == 3) {
            R = 32u; naxName = "inkling_attention_naxv3nr_tq4_g3_r32";
          } else if (naxV3e == 5 && G == 3) {
            R = p.window ? 16u : 24u;
            naxName = p.window ? "inkling_attention_naxv3db_tq4_g3_r16" : "inkling_attention_naxv3db_tq4_g3_r24";
          } else if (naxV3e == 6 && G == 3) {
            R = p.window ? 16u : 32u;
            naxName = p.window ? "inkling_attention_naxv3db_tq4_g3_r16" : "inkling_attention_naxv3nr_tq4_g3_r32";
          } else if (naxV3e == 7 && G == 3) {
            R = 16u;
            naxName = "inkling_attention_naxv3c_tq4_g3_r16";
          } else if (naxV3e == 8 && G == 3) {
            R = 16u;
            naxName = "inkling_attention_naxv3ep_tq4_g3_r16";
          }
          const uint32_t rowsPad = ceilDiv(rows_, R) * R;
          const uint64_t qhBytes = uint64_t(cfg_.kvHeads) * rowsPad * G * 128 * 2;
          if (!naxQ_ || naxQ_.sizeBytes() < qhBytes)
            naxQ_ = backend_.allocateBuffer(std::max<uint64_t>(qhBytes, uint64_t(cfg_.kvHeads) * ceilDiv(maxRows_, 24) * 24 * G * 128 * 2),
                                            BufferStorage::Shared, "inkling-nax-q");
          InklingQHalfParams qp{rows_, cfg_.heads, cfg_.kvHeads, q.stride, R};
          if (opt4Fuse)
            g.add("inkling_rotate_q_half_nax", {view(q), naxQ_}, qp, {uint64_t(rowsPad) * cfg_.heads}, {128, 1, 1});
          else
            g.add("inkling_q_half_nax", {view(q), naxQ_}, qp, {ceilDiv(qhBytes / 2, 256)}, {256, 1, 1});
          static const bool naxPd = std::getenv("INKLING_NAX_PD") && std::atoi(std::getenv("INKLING_NAX_PD")) != 0;
          if (naxPd && naxV3e == 1 && p.window && R == 16 && G == 3) {
            const uint32_t keyFirst = p.start + 1 > p.window ? p.start + 1 - p.window : 0;
            const uint32_t pages = (p.start + rows_ - 1) / 32 + 1 - keyFirst / 32;
            const uint64_t pdBytes = uint64_t(2) * cfg_.kvHeads * pages * 32 * 128 * 2;
            if (!splitPart_)
              splitPart_ = backend_.allocateBuffer(uint64_t(16) * cfg_.heads * kMaxSplits * 130 * 4, BufferStorage::Shared, "inkling-split");
            if (pdBytes > splitPart_.sizeBytes())
              throw std::logic_error("window pages exceed the split workspace");
            const MetalBuffer kvd = backend_.view(splitPart_, 0, pdBytes);
            g.add("inkling_swa_window_decode_tq4", {kvTable(visit), kvd}, p, {ceilDiv(uint64_t(pages) * 32 * 16, 256), cfg_.kvHeads, 2},
                  {256, 1, 1});
            g.add("inkling_attention_naxv3epd_tq4_g3_r16",
                  {naxQ_, kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o, ceilDiv(rows_, 16) * 16), kvd}, p,
                  {ceilDiv(rows_, R), cfg_.kvHeads, 1}, {256, 1, 1});
          } else if (glbPd() && naxV3e == 1 && !p.window && R == 16 && G == 3 && !(p.flags & 3u)) {
            addGlobalStripedPd(g, visit, p, r, bias, sinks, o, R);
          } else
            g.add(naxName,
                  {naxQ_, kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o, ceilDiv(rows_, 16) * 16)}, p,
                  {ceilDiv(rows_, R), cfg_.kvHeads, 1}, {256, 1, 1});
        }
        else {
          static const bool always = std::getenv("INKLING_ATTN_RESCALE_ALWAYS") != nullptr;
          static const uint32_t diag = std::getenv("INKLING_ATTN_DIAG") ? uint32_t(std::atoi(std::getenv("INKLING_ATTN_DIAG"))) & 7u : 0u;
          auto mp = p;
          mp.flags |= (always ? 0u : 128u) | (diag << 8);
          g.add(mmaKernel(tq4),
                {view(q), kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o, ceilDiv(rows_, 16) * 16), dummy_}, mp,
                {ceilDiv(rows_, 16), cfg_.kvHeads, 1}, {64ull * (cfg_.heads / cfg_.kvHeads), 1, 1});
        }
        const std::string oNamePre = name(ip, "attn_output.weight");
        if (tq4) {
          if (opt4Fuse && !visitDump_ && !inSeg_ && fusedSmall() && dense_.count(oNamePre))
            deferredUnrotateO = true;
          else
            g.add("inkling_unrotate_o", {view(o)}, rp, {uint64_t(rows_) * cfg_.heads}, {128, 1, 1});
        }
      } else if (rows_ >= 16 && !std::getenv("INKLING_NO_TILED"))
        g.add(tq4 ? "inkling_attention_tiled_tq4" : "inkling_attention_tiled",
              {view(q), kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o)}, p,
              {ceilDiv(rows_, 16), cfg_.heads, 1}, {256, 1, 1});
      else
        g.add(tq4 ? "inkling_attention_tq4" : "inkling_attention",
              {view(q), kvTable(visit), dummy_, view(r), bias.buffer, view(sinks), view(o)}, p,
              {rows_, cfg_.heads, 1}, {512, 1, 1});
    }
    };
    eachSeg([&] {
      attnRegion(seg(q), seg(kRaw), seg(vRaw), seg(r), seg(sinks), kDyn ? std::optional<Act>(seg(*kDyn)) : std::nullopt,
                 vDyn ? std::optional<Act>(seg(*vDyn)) : std::nullopt);
      if (inSeg_) {
        const Act from{oPad.offset + uint64_t(segIndex_) * 16 * oPad.stride, qw, oPad.stride}, to = seg(oAll);
        InklingElementParams cp{rows_, qw, from.stride, 0, to.stride, 0};
        g.add("inkling_copy", {heap_->view(from.offset, uint64_t(rows_ - 1) * from.stride + qw),
                               heap_->view(to.offset, uint64_t(rows_ - 1) * to.stride + qw)},
              cp, {ceilDiv(uint64_t(rows_) * qw, 256)});
      }
    });
    const Act &o = oAll;
    if (visitDump_)
      dumpRows(g, o, attnDump_, visit, qw);
    const Act projected = alloc(cfg_.width);
    const std::string oName = name(ip, "attn_output.weight");
    if (fusedSmall() && dense_.count(oName)) {
      const uint32_t storage = storageRowsFor(oName, rows_);
      InklingGateBf16Params gp{rows_, storage, qw, o.stride, gate.stride, qw};
      if (deferredUnrotateO)
        g.add("inkling_unrotate_o_gate_bf16", {view(o), view(gate), slotView(0, storage, qw)}, gp,
              {uint64_t(storage) * cfg_.heads}, {128, 1, 1});
      else
        g.add("inkling_sigmoid_mul_bf16", {view(o), view(gate), slotView(0, storage, qw)}, gp,
              {ceilDiv(uint64_t(storage) * qw, 256)});
      projectSplit(g, o, rows_, oName, {{0, projected}}, 0);
    } else {
      InklingElementParams p{rows_, qw, o.stride, gate.stride, o.stride, 0};
      g.add("inkling_sigmoid_mul", {view(o), view(gate), view(o)}, p,
            {ceilDiv(uint64_t(rows_) * qw, 256)});
      project(g, o, rows_, oName, projected);
    }
    static const uint32_t dumpVisit = std::getenv("INKLING_DUMP_VISIT") ? uint32_t(std::atoi(std::getenv("INKLING_DUMP_VISIT"))) : 1u;

    // residual: the first layer of each block starts a new stream and the
    // earlier stream joins the mixed blocks (the post conv adds it).
    CommandGraph &g2 = g;
    const bool boundary = ip % cfg_.block == 0;
    if (boundary)
      blocks.push_back(inpSA);
    const Act ffnInp = alloc(cfg_.width);
    eachSeg([&] {
      const Act pj = seg(projected), fi = seg(ffnInp), ia = seg(inpSA);
      conv(g, pj, w(name(ip, "attn_post_conv.weight")), nullptr, 0, lane_->history[visit][2], boundary ? nullptr : &ia, &fi);
    });
    if (visit == dumpVisit)
      dump(g, ffnInp, 50);
    // MoE
    std::vector<Act> sources = blocks;
    sources.push_back(ffnInp);
    Act x = column(mix(g2, sources, w(name(ip, "ffn_res_query.weight")), 1), 0, cfg_.width);
    if (messages) {
      const Act m3 = column(*messages, 3, cfg_.width);
      Act y3;
      if (controlBatch(g2, &x, &m3, &y3, 1, ip, kCtrl + 3))
        x = y3;
      else
        x = control(g2, x, m3, ip, kCtrl[3]);
    }
    const Tensor &router = w(name(ip, "ffn_gate_inp.weight"));
    // the normed rows go straight to bf16 for the router and the experts
    const bool normBf16 = fusedSmall() && !experts_.empty() && rows_ >= floatMin() && router.type == INKLING_FMT_F32;
    // INKLING_HEAP_LIVE: skip f32 normed rows when they go straight to bf16 (nothing reads them)
    const Act xn = heapLive() && normBf16 ? Act{} : alloc(cfg_.width);
    const Act routerLogits = alloc(cfg_.experts);
    if (normBf16) {
      if (!moeSel_)
        allocateMoe();
      InklingNormBf16Params np{rows_, rows_, cfg_.width, x.stride, cfg_.width, cfg_.eps, 1u};
      g2.add("inkling_rmsnorm_bf16", {view(x), w(name(ip, "ffn_norm.weight")).buffer, moeXb_}, np, {rows_}, {256, 1, 1});
      linearFromBf16(g2, moeXb_, rows_, router, routerLogits);
    } else {
      rmsnorm(g2, x, xn, &w(name(ip, "ffn_norm.weight")), cfg_.eps);
      linear(g2, xn, rows_, router, routerLogits);
    }
    const Act moe = alloc(cfg_.width);
    static const bool skipMoe = std::getenv("INKLING_DEBUG_SKIP_MOE") != nullptr; // timing experiments only
    if (skipMoe && verify_) {
    } else if (!experts_.empty())
      groupedMoe(g2, xn, routerLogits, ip, moe, normBf16);
    else {
      InklingRouteParams p{rows_, cfg_.experts, cfg_.topK, cfg_.weightScale, 0, cfg_.topK};
      g2.add("inkling_route",
             {view(routerLogits), w(name(ip, "exp_probs_b.bias")).buffer, ids_, routeW_}, p,
             {ceilDiv(rows_, 4)}, {128, 1, 1});
      const uint32_t pairs = rows_ * cfg_.topK;
      const Act gu{heap_->alloc(uint64_t(pairs) * 2 * cfg_.ff), 2 * cfg_.ff, 2 * cfg_.ff};
      linear(g2, xn, pairs, w(name(ip, "ffn_gate_up_exps.weight")), gu, true, cfg_.topK);
      const Act act{heap_->alloc(uint64_t(pairs) * cfg_.ff), cfg_.ff, cfg_.ff};
      InklingSituParams sp{pairs, cfg_.ff, cfg_.situBeta, cfg_.situLinearBeta, 0};
      g2.add("inkling_situ", {heap_->view(gu.offset, uint64_t(pairs) * 2 * cfg_.ff),
                              heap_->view(act.offset, uint64_t(pairs) * cfg_.ff)},
             sp, {ceilDiv(uint64_t(pairs) * cfg_.ff, 256)});
      const Act dn{heap_->alloc(uint64_t(pairs) * cfg_.width), cfg_.width, cfg_.width};
      linear(g2, act, pairs, w(name(ip, "ffn_down_exps.weight")), dn, true, 1);
      InklingRouteParams cp{rows_, cfg_.experts, cfg_.topK, cfg_.weightScale, cfg_.width, cfg_.topK};
      g2.add("inkling_moe_combine",
             {heap_->view(dn.offset, uint64_t(pairs) * cfg_.width), routeW_, view(moe)}, cp,
             {ceilDiv(uint64_t(rows_) * cfg_.width, 256)});
    }
    if (visit == dumpVisit) {
      dump(g2, ffnInp, 51);
      dump(g2, moe, 53);
    }
    eachSeg([&] {
      const Act m = seg(moe), fi = seg(ffnInp), o2 = seg(out);
      conv(g2, m, w(name(ip, "ffn_post_conv.weight")), nullptr, 0, lane_->history[visit][3], &fi, &o2);
    });
    if (visit == dumpVisit)
      dump(g2, out, 52);
    // the output and the block state pushed this visit (inpSA) live below mark
    heap_->reset(mark);
    return out;
  }

  // Engine GGUF path: repacked dense projections (rows padded to 256) and
  // expert slabs, run by ops::Linear and the grouped MoE kernels.
  struct Dense {
    justfit::ops::Projection proj;
    justfit::ops::Projection proj32; // f32 destination (lm_head)
    uint32_t out = 0, outPadded = 0, in = 0;
  };
  struct FusedPart {
    std::string key;
    uint32_t offset = 0, out = 0;
  };
  std::map<std::string, FusedPart> fusedPart_;
  struct Experts {
    uint64_t bytesPerExpert = 0;
    justfit::ops::QuantizedSegment seg;
    uint32_t outPerExpert = 0, in = 0;
  };
  MetalBackend &backend_;
  bool engine_ = std::getenv("INKLING_ENGINE") ? std::string(std::getenv("INKLING_ENGINE")) != "0" : true;
  std::map<std::string, Dense> dense_;
  std::map<std::string, Experts> experts_;
  std::optional<justfit::ops::Linear> linear_;
  justfit::ops::LinearScratch scratch_;
  MetalBuffer xb_, yb_, yf_, xin_[3], ctrlH_, ctrlCat_, ctrlHb_, dRaw_;
  uint32_t maxStorageRows_ = 0;
  // grouped MoE workspace
  MetalBuffer moeSel_, moeW_, moeTiles_, moeTileCount_, moeGrouped_, moeRouteRows_, moeIn_, moeGu_,
      moeAct_, moeOut_, moeXb_, moeSums_;
  jm::WeightSource source_;
  jm::GgufFile file_;
  Config cfg_;
  std::map<std::string, Tensor> weights_;
  uint32_t maxRows_;
  uint32_t visits_ = 0, globalVisits_ = 0, swaVisits_ = 0, ffPadded_ = 0;
  [[nodiscard]] uint32_t ffWidth() const noexcept { return ffPadded_ ? ffPadded_ : cfg_.ff; }
  std::vector<bool> visitSwa_;
  std::vector<uint32_t> visitKvLayer_;
  uint64_t weightBytes_ = 0;
  uint32_t ringPages_ = kMinRingPages;
  Lane *lane_ = nullptr;
  const justfit::kv::PageStorage *pages_ = nullptr;
  MetalBuffer table_;
  // The visit's KV table: the engine's pages, or the lane's ring.
  const MetalBuffer &kvTable(uint32_t visit) const { return visitSwa_[visit] ? lane_->ringTable : table_; }
  InklingPagedKv pagedKv(uint32_t visit) const { return kvFor(visitSwa_[visit], visitKvLayer_[visit]); }
  // A layer of the lane's ring, or of the engine's pages.
  InklingPagedKv kvFor(bool ring, uint32_t kvLayer) const {
    const auto layout = pages_->layout();
    if (ring) {
      if (lane_->format != layout.format)
        throw std::logic_error("lane ring format differs from the KV pages");
      const justfit::kv::Layout one{1, cfg_.kvHeads, cfg_.headDim, layout.format};
      const auto data = static_cast<uint32_t>(one.dataBytesPerLayerPage());
      const auto scale = static_cast<uint32_t>(one.scaleBytesPerLayerPage());
      const JustFitKvLayer layer = justfit_kv_layer(ringPages_, data, scale, kvLayer);
      return {layer.offset, layer.extent_pages, data, layout.kvHeads * layout.headDimension,
              layout.format == justfit::kv::Format::TQ4 ? scale : 0u};
    }
    const auto layer = pages_->layers()[kvLayer];
    return {layer.offset, layer.extent_pages, static_cast<uint32_t>(layout.dataBytesPerLayerPage()),
            layout.kvHeads * layout.headDimension,
            layout.format == justfit::kv::Format::TQ4 ? static_cast<uint32_t>(layout.scaleBytesPerLayerPage()) : 0u};
  }
  [[nodiscard]] uint32_t ringLayers() const noexcept { return swaVisits_ + (drafter_ && !usesDFlash() ? 2u : 0u); }
  // A verify batch's convolution window: the history plus up to 16 rows (a
  // lookup chain). Sized for 8 rows, a 16-row verify wrote into the next
  // channel's window and its commit read it back: lookup rounds committed
  // corrupt convolution state, and greedy output varied from run to run.
  [[nodiscard]] uint32_t windowStride() const noexcept { return drafter_ ? cfg_.taps - 1 + 2 * kDraftRows : 0u; }
  std::filesystem::path draftDir_;
  std::optional<InklingDFlash> dflash_;
  bool drafter_ = false, verify_ = false;
  uint32_t step_ = 0;
  MetalBuffer feat_, dlogits_, dstate_, dtokens_, dpartial_, dzero_;
  MetalBuffer naxQ_; // NAX prefill attention half Q copy
  MetalBuffer dW1_, dWs_, dFold_, dFoldB_, dFuse_;
  std::optional<Heap> heap_;
  MetalBuffer dummy_, tokens_, tau_, ids_, routeW_, splitPart_, floatIn_, treeBuf_;
  // the draft tree of the verify forward in flight (forwardTree), else null
  const InklingTreeVerify *tree_ = nullptr;
  bool visitDump_ = false;
  MetalBuffer xDump_, attnDump_;
  uint32_t rows_ = 0, start_ = 0;
  MetalBuffer dump_, biasTable_;
  MetalBuffer inject_, capture_;
  std::vector<RowInjection> injections_;
  bool captureEmbedded_ = false;
  bool imageRows_ = false;
  std::vector<uint8_t> embedHost_; // host-resident Q8_0 embedding table (INKLING_HOST_EMBED_COPY=1)
  std::shared_ptr<void> embedMap_;  // G: read-only mapping of the GGUF holding the table (default)
  const uint8_t *embedRows_ = nullptr;
  [[nodiscard]] const uint8_t *hostEmbedRows() const noexcept {
    return embedRows_ ? embedRows_ : (embedHost_.empty() ? nullptr : embedHost_.data());
  }
  uint64_t moeTileBytes_ = 0, profileTiles_ = 0;
  double profileExpertBytes_ = 0;
  std::map<std::string, double> profileBytes_;
  uint64_t finalOffset_ = 0;
};

} // namespace justfit::inkling

