// Modified for JustFit: product identity and integration.
#pragma once

#include "metal/MetalBackend.hpp"
#include "model/DFlashDraft.hpp"
#include "model/Model.hpp"
#include "model/StateLayout.hpp"
#include "model/SlotFile.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace justfit::model {

struct GdnParityBuffers final {
  metal::MetalBuffer stateBase;
  std::vector<metal::MetalBuffer> convolutionLayers;
  std::vector<metal::MetalBuffer> recurrentLayers;
};

// A separately tracked, reusable convolution destination. Cached snapshots
// never retain this scratch; only active lanes and the idle pool do.
class QwenCommitScratch final {
public:
  QwenCommitScratch(metal::MetalBackend &backend,
                    std::shared_ptr<StateAllocationTracker> tracker,
                    uint64_t bytes);
  ~QwenCommitScratch();
  metal::MetalBuffer buffer;
private:
  std::shared_ptr<StateAllocationTracker> tracker_;
};

class QwenGdnCell final {
public:
  ~QwenGdnCell();
  QwenGdnCell(const QwenGdnCell &) = delete;
  QwenGdnCell &operator=(const QwenGdnCell &) = delete;

  [[nodiscard]] const GdnParityBuffers &buffers() const noexcept {
    return buffers_;
  }

private:
  QwenGdnCell(metal::MetalBackend &backend,
              std::shared_ptr<StateAllocationTracker> tracker,
              GdnStateLayout layout,
              std::string_view label);

  std::shared_ptr<StateAllocationTracker> tracker_;
  GdnParityBuffers buffers_;
  uint64_t actualAllocatedBytes_ = 0;

  friend class QwenStateStorage;
};

struct QwenLogicalLengths final {
  uint64_t targetTokens = 0;
  uint64_t draftBase = 0;
  uint32_t draftLength = 0;

  [[nodiscard]] uint64_t draftEnd() const noexcept {
    return draftBase + draftLength;
  }
  [[nodiscard]] bool
  hasCompleteDraftWindow(uint32_t draftCapacity) const noexcept {
    return draftCapacity && draftEnd() == targetTokens &&
           draftLength == std::min<uint64_t>(targetTokens, draftCapacity);
  }

  bool operator==(const QwenLogicalLengths &) const = default;
};

struct QwenLaneMetadata final {
  uint64_t requestId = 0;
  uint32_t activeParity = 0;
  QwenLogicalLengths lengths;

  [[nodiscard]] bool assigned() const noexcept { return requestId != 0; }
};

class QwenStateStorage;

// One GDN cell plus one draft ring: the buffers a cached state occupies.
struct QwenCachedBuffers final {
  std::shared_ptr<QwenGdnCell> gdn;
  std::shared_ptr<DFlashDraftRing> draft;
};

// Free buffers available for reuse: a lane takes one cell, a ring and
// convolution scratch; a cached state takes just a cell and ring. Both return them here; idle buffers are released
// only by reclaim.
struct QwenBufferPool final {
  std::vector<std::shared_ptr<QwenGdnCell>> cells;
  std::vector<std::shared_ptr<DFlashDraftRing>> rings;
  std::vector<std::shared_ptr<QwenCommitScratch>> scratch;
  // Cleared when the storage goes away; late returns then just free.
  bool open = true;
};

// A copy of one lane's committed state, either in RAM (a pooled GDN cell and
// draft ring, returned to the pool when the last reference drops) or on disk
// (one slot of the state file). It cannot be rebuilt from KV pages of either
// format; nothing mutable is exposed.
class QwenCompositeState final : public CompositeState,
                                 public std::enable_shared_from_this<QwenCompositeState> {
public:
  ~QwenCompositeState() override;
  QwenCompositeState(const QwenCompositeState &) = delete;
  QwenCompositeState &operator=(const QwenCompositeState &) = delete;

  [[nodiscard]] uint64_t bytes() const noexcept override {
    return layout_.cachedBytes();
  }
  [[nodiscard]] uint64_t residentBytes() const noexcept override {
    return disk_ ? 0 : bytes();
  }
  [[nodiscard]] bool canOffload() const noexcept override {
    return !disk_ && file_ && file_->writable();
  }
  [[nodiscard]] std::unique_ptr<StateOffload>
  offload(std::function<void()> completion) const override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  persist(std::function<void()> completion) const override;
  void label(std::vector<std::byte> label) const override;

private:
  QwenCompositeState(std::shared_ptr<QwenBufferPool> pool,
                     QwenCachedBuffers buffers, CompositeStateLayout layout,
                     QwenLogicalLengths lengths,
                     std::shared_ptr<SlotFile> file);
  QwenCompositeState(CompositeStateLayout layout, QwenLogicalLengths lengths,
                     std::shared_ptr<SlotFile> file,
                     std::shared_ptr<SlotFile::Slot> disk);
  // Writes immutable buffers directly. The ticket pins this source until IO
  // finishes; disk was reserved before allocating any live-lane snapshot.
  [[nodiscard]] std::unique_ptr<StateOffload>
  writeToDisk(std::shared_ptr<SlotFile::Slot> disk,
              std::function<void()> completion) const;

  std::shared_ptr<QwenBufferPool> pool_;
  QwenCachedBuffers buffers_;
  CompositeStateLayout layout_;
  QwenLogicalLengths lengths_;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<SlotFile::Slot> disk_;
  // A lane's state taken at the exact position its request stopped (park):
  // restored like any RAM state, at a length a page need not divide.
  bool exact_ = false;

  friend class QwenStateStorage;
};

// Live cells keep their buffers; only idle buffers may be reclaimed.
class QwenStateStorage final {
public:
  // The file, when given, holds one state per slot and shares the cache's
  // disk budget.
  QwenStateStorage(metal::MetalBackend &backend,
                   metal::AllocationAdmission admitAllocation,
                   CompositeStateLayout layout,
                   std::shared_ptr<SlotFile> file);

  ~QwenStateStorage();
  QwenStateStorage(const QwenStateStorage &) = delete;
  QwenStateStorage &operator=(const QwenStateStorage &) = delete;

  [[nodiscard]] const QwenLaneMetadata &metadata(uint32_t lane) const;
  // An assigned lane's buffers, read through the cells and the ring it
  // holds: current() is the GDN cell its next transition reads, next() the
  // convolution destination with recurrent views aliasing current; draft()
  // is its draft ring. swapParity() records completion without exchanging cells.
  [[nodiscard]] const GdnParityBuffers &current(uint32_t lane) const;
  [[nodiscard]] const GdnParityBuffers &next(uint32_t lane) const;
  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &draft(uint32_t lane) const;

  // Activation takes pooled buffers and asks the governor once for all the
  // pool lacks, together with `extraBytes` for what else the request's start
  // allocates (`allocateExtra`, run first in the same admission). A start is
  // only useful whole, so a refusal allocates nothing, leaves the pool as it
  // was and retains its cause. Activation resets the logical lengths; a
  // lane that starts from length zero clears its current cell with
  // clearForColdStart before its first transition. Release returns the
  // lane's buffers to the pool.
  [[nodiscard]] metal::AllocationResult
  tryActivateLane(uint32_t lane, uint64_t requestId, uint64_t extraBytes = 0,
                  const std::function<void()> &allocateExtra = {});
  void releaseLane(uint32_t lane, uint64_t requestId);
  // Releases the lane but keeps its state where its request stopped: the
  // current GDN cell and draft ring move, uncopied, into a RAM state at
  // the lane's lengths; convolution scratch returns to the idle pool. A later request
  // that extends the same tokens restores it (beginRestore).
  [[nodiscard]] std::shared_ptr<const QwenCompositeState> park(uint32_t lane,
                                                               uint64_t requestId);
  // A lane that starts at length zero without a restore reads zero recurrent
  // state; its first transition overwrites the other parity.
  void clearForColdStart(uint32_t lane);
  // Ephemeral rollback for a nonzero ANE prefill chunk. Null on admission
  // refusal: the caller must run that chunk on the GPU without offload.
  [[nodiscard]] std::shared_ptr<const QwenGdnCell> checkpointGdn(uint32_t lane);
  void restoreGdn(uint32_t lane, const QwenGdnCell &checkpoint);
  [[nodiscard]] uint64_t idleScratchBytes() const noexcept;
  // A lane whose request found a row that is not finite may hold such rows in
  // its draft rings. Draft attention weighs the ring positions a request has
  // not written by zero, so one would reach the lane's next request as
  // 0 x NaN: the rings are cleared before the lane is released. Its GDN cells
  // and context window need no such care: a start clears or overwrites the
  // cell it reads, and
  // rings are computed only from window rows their request wrote.
  void clearDraftRings(uint32_t lane);

  // Returns one pooled buffer to macOS, a cell before a ring, keeping one
  // lane's cells and ring when keepLane: what a reclaim step for a denied
  // allocation releases. Zero when none is left to give. Active lanes and
  // cached states are never moved or reclaimed.
  [[nodiscard]] uint64_t releaseOneIdle(bool keepLane) noexcept;
  [[nodiscard]] uint32_t idleCells() const noexcept;
  [[nodiscard]] uint32_t idleRings() const noexcept;
  // What activating a lane lacks in the idle pool, in cached states: each
  // holds one GDN cell and one draft ring, a lane two cells and a ring.
  [[nodiscard]] uint32_t statesToActivate() const noexcept;

  // Hot-path metadata operations; neither performs a buffer copy.
  void updateLengths(uint32_t lane, QwenLogicalLengths lengths);
  void swapParity(uint32_t lane);

  // Copies committed state into a pooled or newly admitted cache slot while
  // the lane retains its own cells. Returns nullptr on capacity pressure,
  // with nothing allocated; dropping a cached state makes its slot available
  // for retry.
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  snapshot(uint32_t lane);
  [[nodiscard]] bool canSnapshotToDisk() const noexcept {
    return file_ && file_->writable();
  }
  // Takes an admitted immutable snapshot before writing live state to disk.
  // Null when disk quota cannot be admitted. The ticket retains an admitted
  // snapshot so the lane can change during IO. Without snapshot memory, waits
  // for a direct live-buffer write before returning, preserving recovery.
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint32_t lane, std::function<void()> completion);
  // Restores `state` into the lane's current cell, and into its draft ring
  // when restoreDraftState. A RAM state is copied now, runs `committed` and
  // returns null; a disk state returns the read, whose finish() runs it.
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint32_t lane, const CompositeState &state, bool restoreDraftState,
      std::function<void()> completion, std::function<void()> committed);
  // Takes back the disk copy of a state at `tokens` that an earlier process
  // recorded in a persistent tier's file. A cached state holds a complete
  // draft window, so its lengths follow from its boundary.
  // The state file (null without a disk tier).
  [[nodiscard]] std::shared_ptr<SlotFile> file() const noexcept { return file_; }
  // A model whose lane state is not a Qwen state takes its disk copies back itself.
  std::function<std::shared_ptr<const CompositeState>(const SlotRecord &, uint32_t)> adoptOverride;
  [[nodiscard]] std::shared_ptr<const CompositeState> adopt(const SlotRecord &record,
                                                            uint32_t tokens);

  [[nodiscard]] uint64_t actualAllocatedBytes() const noexcept {
    return allocations_->bytes.load(std::memory_order_relaxed);
  }
  // Writes pin admitted immutable snapshots; no permanent staging buffer.
  [[nodiscard]] uint64_t stagingBytes() const noexcept { return 0; }
  [[nodiscard]] CompositeStateLayout layout() const noexcept { return layout_; }

private:
  struct Buffers final {
    std::array<std::shared_ptr<QwenGdnCell>,
               CompositeStateLayout::kLaneGdnCells>
        gdn;
    std::shared_ptr<DFlashDraftRing> draft;
  };
  struct Lane final {
    QwenLaneMetadata metadata;
    Buffers cells;
    // A carried-convolution destination; recurrent views alias the one
    // full FP32 cell and are written only after target verification.
    GdnParityBuffers commitScratch;
    std::shared_ptr<QwenCommitScratch> scratch;
  };

  [[nodiscard]] Lane &lane(uint32_t index);
  [[nodiscard]] const Lane &lane(uint32_t index) const;
  void validateLengths(const QwenLogicalLengths &lengths,
                       bool cacheSnapshot) const;
  static void requireAssigned(const Lane &lane);
  // `cells` GDN cells and a draft ring: the pool's buffers, and one
  // admission for everything the pool lacks and for the caller's extra. A
  // refusal allocates nothing and takes nothing from the pool.
  [[nodiscard]] metal::AllocationResult
  acquire(uint32_t cells, std::string_view label, Buffers &buffers,
          uint64_t extraBytes = 0, const std::function<void()> &allocateExtra = {});
  // The bytes of the cells and the ring the pool lacks of that.
  [[nodiscard]] uint64_t missingBytes(uint32_t cells) const noexcept;
  void restore(uint32_t lane, const QwenCompositeState &state,
               bool restoreDraftState);
  void restoreLengths(uint32_t lane, QwenLogicalLengths lengths, bool restoreDraft);
  [[nodiscard]] std::shared_ptr<const QwenCompositeState>
  snapshot(uint32_t lane, QwenLogicalLengths lengths);

  metal::MetalBackend &backend_;
  metal::AllocationAdmission admitAllocation_;
  CompositeStateLayout layout_;
  std::shared_ptr<StateAllocationTracker> allocations_;
  std::shared_ptr<QwenBufferPool> pool_;
  std::array<Lane, ExecutionLimits::maximumBatchWidth> lanes_;
  std::shared_ptr<SlotFile> file_;
};

} // namespace justfit::model
