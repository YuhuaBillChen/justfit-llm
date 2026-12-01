// Modified for JustFit: product identity and integration.
#include "model/QwenState.hpp"
#include "model/CompactGdnSeed.hpp"
#include "ops/GDN.hpp"

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace justfit::model {
namespace {

using metal::MetalBuffer;

void *writableContents(const MetalBuffer &buffer, const char *name) {
  void *contents = buffer.contents();
  if (!contents) {
    throw std::logic_error(std::string(name) + " is not CPU-visible");
  }
  return contents;
}

void copyExact(const MetalBuffer &destination, const MetalBuffer &source,
               const char *name) {
  if (destination.sizeBytes() != source.sizeBytes()) {
    throw std::logic_error(std::string(name) + " shape mismatch");
  }
  std::memcpy(writableContents(destination, name),
              writableContents(source, name), destination.sizeBytes());
}

void clear(const MetalBuffer &buffer, const char *name) {
  std::memset(writableContents(buffer, name), 0, buffer.sizeBytes());
}

std::vector<std::span<std::byte>> stateSpans(
    const GdnParityBuffers &gdn, const std::vector<DFlashDraftRingLayer> &draft) {
  std::vector<std::span<std::byte>> spans;
  const auto append = [&](const MetalBuffer &buffer) {
    spans.emplace_back(static_cast<std::byte *>(writableContents(buffer, "state IO")),
                       buffer.sizeBytes());
  };
  append(gdn.stateBase);
  for (const auto &layer : draft) {
    append(layer.keys);
    append(layer.values);
  }
  return spans;
}

class FileOffload final : public StateOffload {
public:
  FileOffload(std::shared_ptr<SlotFile::Operation> operation,
              std::shared_ptr<const CompositeState> state,
              std::shared_ptr<const CompositeState> source)
      : operation_(std::move(operation)), state_(std::move(state)),
        source_(std::move(source)) {}
  // Keep immutable source buffers alive until the worker has stopped.
  ~FileOffload() override { operation_->drain(); }
  bool ready() const noexcept override { return operation_->ready(); }
  bool finish() override {
    const bool success = operation_->wait();
    source_.reset();
    return success;
  }
  const std::shared_ptr<const CompositeState> &state() const noexcept override {
    return state_;
  }
private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::shared_ptr<const CompositeState> state_;
  std::shared_ptr<const CompositeState> source_;
};

class FileRestore final : public StateRestore {
public:
  FileRestore(std::shared_ptr<SlotFile::Operation> operation,
              std::function<void()> committed,
              std::function<std::shared_ptr<const CompositeState>()> snapshot)
      : operation_(std::move(operation)), committed_(std::move(committed)),
        snapshot_(std::move(snapshot)) {}
  ~FileRestore() override { operation_->drain(); }
  bool ready() const noexcept override { return operation_->ready(); }
  void cancel() noexcept override { operation_->cancel(); }
  bool finish() override {
    if (!operation_->wait()) return false;
    committed_();
    finished_ = true;
    return true;
  }
  std::shared_ptr<const CompositeState> snapshot() override {
    return finished_ ? snapshot_() : nullptr;
  }
private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::function<void()> committed_;
  std::function<std::shared_ptr<const CompositeState>()> snapshot_;
  bool finished_ = false;
};

} // namespace

QwenCommitScratch::QwenCommitScratch(metal::MetalBackend &backend,
    std::shared_ptr<StateAllocationTracker> tracker, uint64_t bytes)
    : buffer(backend.allocateBuffer(bytes, metal::BufferStorage::Shared,
                                    "qwen-commit-convolution")),
      tracker_(std::move(tracker)) {
  tracker_->bytes.fetch_add(buffer.allocatedBytes(), std::memory_order_relaxed);
}

QwenCommitScratch::~QwenCommitScratch() {
  tracker_->bytes.fetch_sub(buffer.allocatedBytes(), std::memory_order_relaxed);
}

QwenGdnCell::QwenGdnCell(metal::MetalBackend &backend,
                         std::shared_ptr<StateAllocationTracker> tracker,
                         GdnStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("Qwen state allocation tracker is empty");
  if (!layout.valid())
    throw std::invalid_argument("Qwen GDN state layout is invalid");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  buffers_.stateBase = backend.allocateBuffer(
      layout.cellBytes(), metal::BufferStorage::Shared, label);
  // The cell holds every layer's convolution state, then every layer's
  // recurrent state.
  buffers_.convolutionLayers.resize(layout.layers);
  buffers_.recurrentLayers.resize(layout.layers);
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    buffers_.convolutionLayers[layer] =
        backend.view(buffers_.stateBase,
                     uint64_t{layer} * layout.convolutionLayerBytes(),
                     layout.convolutionLayerBytes());
    buffers_.recurrentLayers[layer] = backend.view(
        buffers_.stateBase,
        layout.convolutionBytes() +
            uint64_t{layer} * layout.recurrentLayerBytes(),
        layout.recurrentLayerBytes());
  }
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.cellBytes()) {
    throw std::logic_error("Qwen GDN allocation is below declared bytes");
  }
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

QwenGdnCell::~QwenGdnCell() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

QwenCompositeState::QwenCompositeState(std::shared_ptr<QwenBufferPool> pool,
                                       QwenCachedBuffers buffers,
                                       CompositeStateLayout layout,
                                       QwenLogicalLengths lengths,
                                       std::shared_ptr<SlotFile> file)
    : pool_(std::move(pool)), buffers_(std::move(buffers)), layout_(layout),
      lengths_(lengths), file_(std::move(file)) {
  if (!pool_ || !buffers_.gdn || !buffers_.draft) {
    throw std::invalid_argument("composite state buffers are empty");
  }
}

QwenCompositeState::QwenCompositeState(CompositeStateLayout layout,
    QwenLogicalLengths lengths, std::shared_ptr<SlotFile> file,
    std::shared_ptr<SlotFile::Slot> disk)
    : layout_(layout), lengths_(lengths), file_(std::move(file)), disk_(std::move(disk)) {}

std::unique_ptr<StateOffload>
QwenCompositeState::offload(std::function<void()> completion) const {
  if (!canOffload()) return {};
  auto disk = file_->acquire();
  if (!disk) return {};
  return writeToDisk(std::move(disk), std::move(completion));
}

std::unique_ptr<StateOffload> QwenCompositeState::writeToDisk(
    std::shared_ptr<SlotFile::Slot> disk,
    std::function<void()> completion) const {
  auto source = shared_from_this();
  auto result = std::shared_ptr<const QwenCompositeState>(
      new QwenCompositeState(layout_, lengths_, file_, disk));
  const auto spans = stateSpans(buffers_.gdn->buffers(), buffers_.draft->layers());
  std::shared_ptr<SlotFile::Operation> operation;
  try {
    operation = file_->write(std::move(disk), {spans.begin(), spans.end()},
                             std::move(completion));
    if (!operation)
      throw std::logic_error("the state file closed with no state write in flight");
    return std::make_unique<FileOffload>(operation, std::move(result),
                                         std::move(source));
  } catch (...) {
    if (operation)
      operation->drain();
    throw;
  }
}

std::unique_ptr<StateOffload>
QwenCompositeState::persist(std::function<void()> completion) const {
  return offload(std::move(completion));
}

void QwenCompositeState::label(std::vector<std::byte> label) const {
  if (disk_)
    file_->label(disk_, std::move(label));
}

QwenCompositeState::~QwenCompositeState() {
  if (!pool_ || !pool_->open)
    return;
  pool_->cells.push_back(std::move(buffers_.gdn));
  pool_->rings.push_back(std::move(buffers_.draft));
}

QwenStateStorage::QwenStateStorage(metal::MetalBackend &backend,
                                   metal::AllocationAdmission admitAllocation,
                                   CompositeStateLayout layout,
                                   std::shared_ptr<SlotFile> file)
    : backend_(backend), admitAllocation_(std::move(admitAllocation)),
      layout_(layout),
      allocations_(std::make_shared<StateAllocationTracker>()),
      pool_(std::make_shared<QwenBufferPool>()) {
  if (!admitAllocation_)
    throw std::invalid_argument("Qwen state allocation admission is required");
  if (!layout_.valid())
    throw std::invalid_argument("Qwen composite state layout is invalid");
  if (compactGdnEnabled()) {
    const auto &shape = layout_.target;
    if (shape.layers != 48 || shape.recurrentGroups != 48 ||
        shape.recurrentRows != 128 || shape.recurrentColumns != 128 ||
        shape.convolutionChannels != 10240)
      throw std::invalid_argument("compact GDN requires 27B, 48 layers and 48x128x128 recurrent state");
    constexpr uint64_t inputBytes = 48ull * 128 * 128 * sizeof(float);
    constexpr uint64_t outputBytes = 8ull * 1024 * 1024;
    metal::MetalBuffer input, output, seed;
    auto admission = admitAllocation_(inputBytes + outputBytes + sizeof(kCompactGdnSeed), [&] {
      input = backend_.allocateBuffer(inputBytes, metal::BufferStorage::Shared, "compact GDN input");
      output = backend_.allocateBuffer(outputBytes, metal::BufferStorage::Shared, "compact GDN output");
      seed = backend_.allocateBuffer(sizeof(kCompactGdnSeed), metal::BufferStorage::Shared, "compact GDN seed");
    });
    if (!admission) throw std::runtime_error("compact GDN scratch admission failed");
    std::memcpy(seed.contents(), kCompactGdnSeed.data(), sizeof(kCompactGdnSeed));
    ops::GDN::setCompactResources(backend_, std::move(input), std::move(output), std::move(seed));
    std::fprintf(stderr, "JUSTFIT_COMPACT_GDN active recurrent_bytes=%llu\n",
                 static_cast<unsigned long long>(shape.recurrentBytes()));
  }
  file_ = std::move(file);
}

QwenStateStorage::~QwenStateStorage() {
  for(auto &assigned:lanes_) {
    assigned.commitScratch = {};
    assigned.scratch.reset();
  }
  pool_->open = false;
  pool_->cells.clear();
  pool_->rings.clear();
  pool_->scratch.clear();
}

const QwenLaneMetadata &QwenStateStorage::metadata(uint32_t index) const {
  return lane(index).metadata;
}

const GdnParityBuffers &QwenStateStorage::current(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.gdn[assigned.metadata.activeParity]->buffers();
}

const GdnParityBuffers &QwenStateStorage::next(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.commitScratch;
}

const std::vector<DFlashDraftRingLayer> &
QwenStateStorage::draft(uint32_t index) const {
  const Lane &assigned = lane(index);
  requireAssigned(assigned);
  return assigned.cells.draft->layers();
}

metal::AllocationResult
QwenStateStorage::tryActivateLane(uint32_t index, uint64_t requestId, uint64_t extraBytes,
                                  const std::function<void()> &allocateExtra) {
  if (!requestId)
    throw std::invalid_argument("request id must be non-zero");
  Lane &current = lane(index);
  if (current.metadata.assigned()) {
    throw std::logic_error("Qwen lane is already assigned");
  }
  Buffers buffers;
  std::shared_ptr<QwenCommitScratch> scratch;
  const bool pooledScratch = !pool_->scratch.empty();
  auto allocate = [&] {
    if (allocateExtra) allocateExtra();
    if (!pooledScratch)
      scratch = std::make_shared<QwenCommitScratch>(
          backend_, allocations_, layout_.commitScratchBytes());
  };
  if (auto admission = acquire(CompositeStateLayout::kLaneGdnCells,
                               "qwen-state-lane-" + std::to_string(index),
                               buffers, extraBytes + (pooledScratch ? 0 : layout_.commitScratchBytes()), allocate);
      !admission)
    return admission;
  if (pooledScratch) {
    scratch = std::move(pool_->scratch.back());
    pool_->scratch.pop_back();
  }
  current.cells = std::move(buffers);
  current.scratch = std::move(scratch);
  current.commitScratch.stateBase = current.scratch->buffer;
  current.commitScratch.convolutionLayers.resize(layout_.target.layers);
  for(uint32_t layer=0;layer<layout_.target.layers;++layer)
    current.commitScratch.convolutionLayers[layer]=backend_.view(current.commitScratch.stateBase,uint64_t{layer}*layout_.target.convolutionLayerBytes(),layout_.target.convolutionLayerBytes());
  current.commitScratch.recurrentLayers=current.cells.gdn[0]->buffers().recurrentLayers;
  current.metadata = {requestId, 0, {}};
  return {};
}

void QwenStateStorage::releaseLane(uint32_t index, uint64_t requestId) {
  Lane &current = lane(index);
  requireAssigned(current);
  if (!requestId || current.metadata.requestId != requestId) {
    throw std::logic_error("Qwen lane owner mismatch");
  }
  current.commitScratch = {};
  pool_->scratch.push_back(std::move(current.scratch));
  // Return the only full cell; convolution scratch has no cache identity.
  for (uint32_t parity = current.cells.gdn.size(); parity > 0;) {
    --parity;
    pool_->cells.push_back(std::move(current.cells.gdn[parity]));
  }
  pool_->rings.push_back(std::move(current.cells.draft));
  current.metadata = {};
}

std::shared_ptr<const QwenCompositeState> QwenStateStorage::park(uint32_t index,
                                                                 uint64_t requestId) {
  Lane &current = lane(index);
  requireAssigned(current);
  if (!requestId || current.metadata.requestId != requestId) {
    throw std::logic_error("Qwen lane owner mismatch");
  }
  validateLengths(current.metadata.lengths, false);
  const uint32_t parity = current.metadata.activeParity;
  current.commitScratch = {};
  pool_->scratch.push_back(std::move(current.scratch));
  QwenCachedBuffers buffers{std::move(current.cells.gdn[parity]),
                            std::move(current.cells.draft)};
  std::shared_ptr<QwenCompositeState> state(new QwenCompositeState(
      pool_, std::move(buffers), layout_, current.metadata.lengths, nullptr));
  state->exact_ = true;
  current.metadata = {};
  return state;
}

void QwenStateStorage::clearForColdStart(uint32_t index) {
  const Lane &target = lane(index);
  requireAssigned(target);
  if (target.metadata.lengths != QwenLogicalLengths{})
    throw std::logic_error("a cold start begins at logical length zero");
  const auto &base=current(index).stateBase;
  clear(base, "cold-start GDN state");
  if (tq4WindowEnabled()) {
    auto *tags=static_cast<std::byte *>(base.contents()) +
               layout_.target.tq4WindowOffset() + JUSTFIT_TQ4_WINDOW_DATA_BYTES;
    std::memset(tags, 0xff, JUSTFIT_TQ4_WINDOW_TAGS * sizeof(uint32_t));
  }
}

std::shared_ptr<const QwenGdnCell>
QwenStateStorage::checkpointGdn(uint32_t index) {
  const auto &source = current(index);
  std::shared_ptr<QwenGdnCell> saved;
  if (!admitAllocation_(layout_.target.cellBytes(), [&] {
        saved = std::shared_ptr<QwenGdnCell>(new QwenGdnCell(
            backend_, allocations_, layout_.target, "qwen-prefill-rollback"));
      })) return {};
  copyExact(saved->buffers().stateBase, source.stateBase, "prefill GDN checkpoint");
  return saved;
}

void QwenStateStorage::restoreGdn(uint32_t index, const QwenGdnCell &saved) {
  copyExact(current(index).stateBase, saved.buffers().stateBase,
            "prefill GDN rollback");
}

uint64_t QwenStateStorage::idleScratchBytes() const noexcept {
  uint64_t bytes = 0;
  for (const auto &scratch : pool_->scratch) bytes += scratch->buffer.allocatedBytes();
  return bytes;
}

void QwenStateStorage::clearDraftRings(uint32_t index) {
  const Lane &target = lane(index);
  requireAssigned(target);
  for (const DFlashDraftRingLayer &layer : target.cells.draft->layers()) {
    clear(layer.keys, "draft ring keys");
    clear(layer.values, "draft ring values");
  }
}

uint64_t QwenStateStorage::releaseOneIdle(bool keepLane) noexcept {
  const uint64_t before = backend_.memoryStats().allocatedBytes;
  if (idleCells() > (keepLane ? CompositeStateLayout::kLaneGdnCells : 0))
    pool_->cells.pop_back();
  else if (idleRings() > (keepLane ? 1U : 0U))
    pool_->rings.pop_back();
  else if (pool_->scratch.size() > (keepLane ? 1U : 0U))
    pool_->scratch.pop_back();
  else
    return 0;
  const uint64_t after = backend_.memoryStats().allocatedBytes;
  return before >= after ? before - after : 0;
}

uint32_t QwenStateStorage::idleCells() const noexcept {
  return static_cast<uint32_t>(pool_->cells.size());
}

uint32_t QwenStateStorage::idleRings() const noexcept {
  return static_cast<uint32_t>(pool_->rings.size());
}

uint64_t QwenStateStorage::missingBytes(uint32_t cells) const noexcept {
  const uint64_t missing = cells - std::min<uint64_t>(pool_->cells.size(), cells);
  return missing * layout_.target.cellBytes() +
         (pool_->rings.empty() ? layout_.draft.ringBytes() : 0);
}

uint32_t QwenStateStorage::statesToActivate() const noexcept {
  // A cached state returns a cell and ring, not convolution scratch. Do not
  // evict it claiming allocation-free activation while growth is paused.
  if (pool_->scratch.empty()) return 0;
  constexpr uint32_t laneCells = CompositeStateLayout::kLaneGdnCells;
  const uint32_t cells = laneCells - std::min(idleCells(), laneCells);
  const uint32_t rings = idleRings() ? 0 : 1;
  return std::max(cells, rings);
}

void QwenStateStorage::updateLengths(uint32_t index,
                                     QwenLogicalLengths lengths) {
  validateLengths(lengths, false);
  Lane &current = lane(index);
  requireAssigned(current);
  current.metadata.lengths = lengths;
}

void QwenStateStorage::swapParity(uint32_t index) {
  Lane &current = lane(index);
  requireAssigned(current);
  // Commit already updated the full FP32 cell and copied its convolution.
  current.metadata.activeParity = 0;
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::snapshot(uint32_t index) {
  return snapshot(index, lane(index).metadata.lengths);
}

std::shared_ptr<const QwenCompositeState>
QwenStateStorage::snapshot(uint32_t index, QwenLogicalLengths lengths) {
  const GdnParityBuffers &gdn = current(index);
  const std::vector<DFlashDraftRingLayer> &ring = draft(index);
  validateLengths(lengths, true);
  Buffers buffers;
  if (!acquire(1, "qwen-state-cache", buffers))
    return nullptr;
  QwenCachedBuffers cached{std::move(buffers.gdn[0]), std::move(buffers.draft)};
  copyExact(cached.gdn->buffers().stateBase, gdn.stateBase,
            "cached GDN state");
  for (uint32_t layer = 0; layer < ring.size(); ++layer) {
    copyExact(cached.draft->layers()[layer].keys, ring[layer].keys,
              "cached draft keys");
    copyExact(cached.draft->layers()[layer].values, ring[layer].values,
              "cached draft values");
  }
  return std::shared_ptr<const QwenCompositeState>(new QwenCompositeState(
      pool_, std::move(cached), layout_, lengths, file_));
}

std::unique_ptr<StateOffload>
QwenStateStorage::snapshotToDisk(uint32_t index, std::function<void()> completion) {
  const Lane &source = lane(index);
  requireAssigned(source);
  validateLengths(source.metadata.lengths, true);
  if (!canSnapshotToDisk())
    return {};
  auto disk = file_->acquire();
  if (!disk) return {};
  auto immutable = snapshot(index);
  if (immutable)
    return immutable->writeToDisk(std::move(disk), std::move(completion));
  // Memory pressure must not remove the direct-to-disk recovery path. No GPU
  // command is in flight at a state publication boundary. If an extra snapshot
  // cannot be admitted, keep the lane unchanged until its live buffers reach
  // disk. This rare fallback trades IO latency for zero additional state RAM.
  auto result = std::shared_ptr<const QwenCompositeState>(new QwenCompositeState(
      layout_, source.metadata.lengths, file_, disk));
  const auto spans = stateSpans(current(index), draft(index));
  std::shared_ptr<SlotFile::Operation> operation;
  try {
    operation = file_->write(std::move(disk), {spans.begin(), spans.end()},
                              std::move(completion));
    if (!operation)
      throw std::logic_error("the state file closed with no state write in flight");
    static_cast<void>(operation->wait());
    return std::make_unique<FileOffload>(operation, std::move(result), nullptr);
  } catch (...) {
    if (operation)
      operation->drain();
    throw;
  }
}

metal::AllocationResult
QwenStateStorage::acquire(uint32_t cells, std::string_view label, Buffers &buffers,
                          uint64_t extraBytes, const std::function<void()> &allocateExtra) {
  const uint32_t pooledCells =
      std::min(cells, static_cast<uint32_t>(pool_->cells.size()));
  const bool pooledRing = !pool_->rings.empty();
  Buffers fresh;
  if (const uint64_t bytes = missingBytes(cells) + extraBytes) {
    const auto admission = admitAllocation_(bytes, [&] {
      if (allocateExtra)
        allocateExtra();
      for (uint32_t cell = pooledCells; cell < cells; ++cell) {
        fresh.gdn[cell] = std::shared_ptr<QwenGdnCell>(new QwenGdnCell(
            backend_, allocations_, layout_.target,
            std::string(label) + "-gdn-" + std::to_string(cell)));
      }
      if (!pooledRing) {
        fresh.draft = std::shared_ptr<DFlashDraftRing>(new DFlashDraftRing(
            backend_, allocations_, layout_.draft,
            std::string(label) + "-draft"));
      }
    });
    // What a driver's refusal left of the attempt goes with `fresh`.
    if (!admission)
      return admission;
  }
  for (uint32_t cell = 0; cell < pooledCells; ++cell) {
    buffers.gdn[cell] = std::move(pool_->cells.back());
    pool_->cells.pop_back();
  }
  for (uint32_t cell = pooledCells; cell < cells; ++cell)
    buffers.gdn[cell] = std::move(fresh.gdn[cell]);
  if (pooledRing) {
    buffers.draft = std::move(pool_->rings.back());
    pool_->rings.pop_back();
  } else {
    buffers.draft = std::move(fresh.draft);
  }
  return {};
}

void QwenStateStorage::restore(uint32_t index, const QwenCompositeState &state,
                               bool restoreDraftState) {
  copyExact(current(index).stateBase, state.buffers_.gdn->buffers().stateBase,
            "restored GDN state");
  if (restoreDraftState) {
    const std::vector<DFlashDraftRingLayer> &ring = draft(index);
    for (uint32_t layer = 0; layer < ring.size(); ++layer) {
      copyExact(ring[layer].keys, state.buffers_.draft->layers()[layer].keys,
                "restored draft keys");
      copyExact(ring[layer].values, state.buffers_.draft->layers()[layer].values,
                "restored draft values");
    }
  }
  restoreLengths(index, state.lengths_, restoreDraftState);
}

void QwenStateStorage::restoreLengths(uint32_t index, QwenLogicalLengths lengths,
                                     bool restoreDraftState) {
  Lane &destination = lane(index);
  if (!restoreDraftState) {
    lengths.draftBase = lengths.targetTokens;
    lengths.draftLength = 0;
  }
  destination.metadata.lengths = lengths;
}

std::unique_ptr<StateRestore> QwenStateStorage::beginRestore(
    uint32_t index, const CompositeState &state, bool restoreDraftState,
    std::function<void()> completion, std::function<void()> committed) {
  const auto *typed = dynamic_cast<const QwenCompositeState *>(&state);
  if (!typed || typed->layout_ != layout_)
    throw std::invalid_argument("incompatible Qwen composite state");
  validateLengths(typed->lengths_, !typed->exact_);
  requireAssigned(lane(index));
  if (!typed->disk_) {
    restore(index, *typed, restoreDraftState);
    committed();
    return {};
  }
  auto spans = stateSpans(current(index), draft(index));
  auto commit = [this, index, lengths = typed->lengths_, restoreDraftState,
                 committed = std::move(committed)] {
    restoreLengths(index, lengths, restoreDraftState);
    committed();
  };
  auto operation = typed->file_->read(typed->disk_, std::move(spans), std::move(completion));
  try {
    return std::make_unique<FileRestore>(operation, std::move(commit),
        [this, index, lengths = typed->lengths_] { return snapshot(index, lengths); });
  } catch (...) {
    operation->drain();
    throw;
  }
}

std::shared_ptr<const CompositeState> QwenStateStorage::adopt(const SlotRecord &record,
                                                              uint32_t tokens) {
  if (adoptOverride)
    return adoptOverride(record, tokens);
  if (!file_)
    throw std::logic_error("Qwen states are taken back only from a disk tier");
  const uint32_t window = std::min(tokens, ExecutionLimits::draftContextTokens);
  const QwenLogicalLengths lengths{tokens, tokens - window, window};
  validateLengths(lengths, true);
  if (record.payloadBytes != layout_.cachedBytes())
    throw std::invalid_argument("a recorded Qwen state does not match the state layout");
  return std::shared_ptr<const CompositeState>(
      new QwenCompositeState(layout_, lengths, file_, file_->adopt(record)));
}

QwenStateStorage::Lane &QwenStateStorage::lane(uint32_t index) {
  if (index >= lanes_.size()) {
    throw std::out_of_range("invalid Qwen lane");
  }
  return lanes_[index];
}

const QwenStateStorage::Lane &QwenStateStorage::lane(uint32_t index) const {
  if (index >= lanes_.size()) {
    throw std::out_of_range("invalid Qwen lane");
  }
  return lanes_[index];
}

void QwenStateStorage::validateLengths(const QwenLogicalLengths &lengths,
                                       bool cacheSnapshot) const {
  if (lengths.draftLength > ExecutionLimits::draftContextTokens ||
      lengths.draftEnd() > lengths.targetTokens) {
    throw std::invalid_argument("invalid draft ring metadata");
  }
  if (cacheSnapshot &&
      (!lengths.targetTokens ||
       !lengths.hasCompleteDraftWindow(ExecutionLimits::draftContextTokens) ||
       lengths.targetTokens % kv::kPageTokens)) {
    throw std::invalid_argument(
        "composite snapshot requires equal page-aligned committed lengths");
  }
}

void QwenStateStorage::requireAssigned(const Lane &current) {
  if (!current.metadata.assigned()) {
    throw std::logic_error("Qwen lane is not assigned");
  }
}

} // namespace justfit::model
