// The engine's runtime for Inkling 2 (inkling2_loop): prefill and decode on
// InklingCore with DSpark drafts, KV in the engine's pages, sampling on the
// CPU. Lane states (convolution histories, sliding-window rings, draft
// features) are published as host-memory composite states, so the engine's
// prefix cache and parked turns reuse a prompt's prefix. No vision, no
// constrained decoding.
#include "model/InklingRuntime.hpp"
#include "model/InklingTreeSampling.hpp"

#include "AwakeClock.hpp"
#include "inkling/InklingCore.hpp"
#include "inkling/InklingTreePolicy.hpp"
#include "model/LookupController.hpp"
#include "model/PhaseResidency.hpp"
#include "ops/InklingVision.hpp"
#include <cstdio>
#include <fstream>
#include "model/PromptLookup.hpp"
#include "model/ThinkingBudget.hpp"
#include "model/InklingState.hpp"
#include "model/QwenState.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <condition_variable>
#include <functional>
#include <optional>
#include <mutex>
#include <random>
#include <thread>
#include <stdexcept>
#include <string>

namespace justfit::model {
namespace {

using metal::BufferStorage;
using metal::MetalBuffer;
using inkling::InklingCore;

constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;

uint32_t inklingTableEntries(const LoadedModel &model) noexcept {
  return (model.maximumContextTokens() + ExecutionLimits::maximumStepTokens + kv::kPageTokens) /
         kv::kPageTokens;
}



// A batch running on the runtime's worker thread; the engine polls ready().
struct AsyncBatch {
  std::mutex mutex;
  std::condition_variable done;
  bool finished = false;
  std::vector<ModelStepResult> results;
  double milliseconds = 0;
};
// A constrained decode batch's mask handshake, run on the engine thread: once
// the worker has forwarded the anchors, the engine forwards the mask requests,
// and wait() selects each constrained lane's next token under its mask.
struct MaskHooks {
  std::function<std::vector<ModelMaskRequest>()> take;
  std::function<bool(uint64_t)> owns;
  std::function<void(uint64_t)> abandon;
  std::function<bool()> masksReady;
  std::function<void(std::vector<ModelStepResult> &)> finish;
};
class AsyncTicket final : public ModelBatchTicket {
public:
  explicit AsyncTicket(std::shared_ptr<AsyncBatch> batch, std::optional<MaskHooks> masks = std::nullopt)
      : batch_(std::move(batch)), masks_(std::move(masks)) {}
  [[nodiscard]] std::vector<ModelMaskRequest> takeMaskRequests() override {
    return masks_ ? masks_->take() : std::vector<ModelMaskRequest>{}; // requests appear while the batch runs
  }
  [[nodiscard]] bool ownsMaskWait(uint64_t id) const noexcept override { return masks_ && masks_->owns(id); }
  void abandonMask(uint64_t id) noexcept override {
    if (masks_)
      masks_->abandon(id);
  }
  [[nodiscard]] bool ready() const noexcept override { return finished() && (!masks_ || masks_->masksReady()); }
  [[nodiscard]] std::vector<ModelStepResult> wait() override {
    std::unique_lock lock(batch_->mutex);
    batch_->done.wait(lock, [&] { return batch_->finished; });
    std::vector<ModelStepResult> results = std::move(batch_->results);
    lock.unlock();
    if (masks_)
      masks_->finish(results);
    return results;
  }
  [[nodiscard]] double wallMilliseconds() const noexcept override {
    std::lock_guard lock(batch_->mutex);
    return batch_->milliseconds;
  }

private:
  bool finished() const noexcept {
    std::lock_guard lock(batch_->mutex);
    return batch_->finished;
  }
  std::shared_ptr<AsyncBatch> batch_;
  std::optional<MaskHooks> masks_;
};


// A disk state's read: finish() verifies and loads it; false (a miss) on any failure.
class InklingDiskRestore final : public StateRestore {
public:
  using Clock = std::chrono::steady_clock;
  InklingDiskRestore(std::shared_ptr<SlotFile::Operation> operation, std::shared_ptr<std::vector<std::byte>> buffer,
                     std::function<bool(std::vector<std::byte> &, double)> commit, Clock::time_point started,
                     std::shared_ptr<std::atomic<int64_t>> landed)
      : operation_(std::move(operation)), buffer_(std::move(buffer)), commit_(std::move(commit)), started_(started),
        landed_(std::move(landed)) {}
  ~InklingDiskRestore() override {
    if (operation_)
      operation_->drain();
  }
  bool ready() const noexcept override { return !operation_ || operation_->ready(); }
  void cancel() noexcept override {
    if (operation_)
      operation_->cancel();
  }
  bool finish() override {
    if (!operation_ || !operation_->wait()) {
      ++inklingStateIo().readFailures;
      std::fprintf(stderr, "Inkling state read: FAILED (%s); a miss\n", operation_ ? "IO" : "mismatch");
      return false;
    }
    const int64_t landed = landed_ ? landed_->load(std::memory_order_relaxed) : 0;
    const auto end = landed ? Clock::time_point(Clock::duration(landed)) : Clock::now();
    return commit_(*buffer_, std::chrono::duration<double, std::milli>(end - started_).count());
  }
  std::shared_ptr<const CompositeState> snapshot() override { return nullptr; }

private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::shared_ptr<std::vector<std::byte>> buffer_;
  std::function<bool(std::vector<std::byte> &, double)> commit_;
  Clock::time_point started_;
  std::shared_ptr<std::atomic<int64_t>> landed_;
};

class InklingRuntime final : public RuntimeModel {
public:
  explicit InklingRuntime(RuntimeContext context)
      : context_(std::move(context)), core_(*context_.model.inkling) {
    if (context_.kvPages.layout().attentionLayers != core_.kvLayout().attentionLayers)
      throw std::invalid_argument("Inkling KV layers differ from the engine's pages");
    core_.allocateArenas();
    core_.printLedger(context_.kvPages.layout().format);
    imageEncoder_ = ops::inklingImageEncoderEnabled() && context_.model.descriptor.hasVision() &&
                    !context_.model.inklingVision.empty();
    if (imageEncoder_)
      core_.enableImageRows();
    // Lanes are elastic: a slot's state is allocated when a request takes it
    // and released by reclaimIdleState; one lane is allocated now (warmup).
    for (uint32_t i = 0; i < kLanes; ++i) {
      Slot slot;
      slot.table = core_.allocatePageTable(inklingTableEntries(context_.model), "inkling-kv-table");
      pageTablesAllocatedBytes_ += slot.table.allocatedBytes();
      slots_.push_back(std::move(slot));
    }
    activate(slots_.front());
  }

  StateAdmission begin(const ModelRequest &request) override {
    std::lock_guard lock(mutex_);
    // thinking_budget with a token mask: the forced close is checked against the mask (budgetAnchor)
    // The tower may be loaded, but its encoder and the row injection are
    // not built yet: an image request is refused, never served as text.
    if (!request.images.empty() && !imageEncoder_)
      throw std::logic_error("Inkling image request reached InklingRuntime::begin without an encoder "
                             "(Engine::submit refuses it)");
    // prefer a slot whose lane is already allocated
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < slots_.size(); ++i)
      if (!slots_[i].request && slots_[i].live)
        order.push_back(i);
    for (uint32_t i = 0; i < slots_.size(); ++i)
      if (!slots_[i].request && !slots_[i].live)
        order.push_back(i);
    for (uint32_t i : order) {
      const bool activatedHere = !slots_[i].live;
      if (!slots_[i].live) {
        try {
          activate(slots_[i]);
        } catch (const std::exception &) {
          return {.failure = StateFailure::ConcurrencyLimit};
        }
      }
      InklingCore::resetLane(slots_[i].lane);
      Request entry;
      entry.prompt.assign(request.prompt.begin(), request.prompt.end());
      entry.maxNewTokens = request.maxNewTokens;
      // Inkling's thinking is a message: the frontend passes <|end_message|>
      // as the close token, and the model then opens its answer message.
      entry.thinkingBudget = {.budget = request.thinkingBudgetTokens, .endToken = request.thinkingEndTokenId, .closed = false,
                         .loop = (request.flags & RequestThinkingLoopDetect) != 0};
      if ((entry.thinkingBudget.budget && (uint64_t{entry.thinkingBudget.budget} + 1 >= entry.maxNewTokens ||
                                           !entry.thinkingBudget.endToken ||
                                           entry.thinkingBudget.endToken >= core_.config().vocabUnpadded)) ||
          (!entry.thinkingBudget.budget && entry.thinkingBudget.endToken && !entry.thinkingBudget.loop) ||
      (entry.thinkingBudget.loop && (!entry.thinkingBudget.endToken || entry.thinkingBudget.endToken >= core_.config().vocabUnpadded))) {
        throw std::invalid_argument("invalid thinking budget or end token");
      }
      entry.sampling = request.sampling;
      entry.ignoreEos = (request.flags & RequestIgnoreEndOfSequence) != 0;
      if (entry.sampling.repetitionPenalty != 1.0F)
        for (uint32_t token : entry.prompt)
          entry.counts.try_emplace(token, 0u);
      entry.constraint = request.constraint;
      entry.rng.seed(request.sampling.seed ? request.sampling.seed : request.id * 0x9E3779B97F4A7C15ull);
      if (!request.images.empty()) {
        if (auto refused = admitImages(request, entry)) {
          // Leave the slot as found: a lane activated for this attempt would be
          // idle, the engine's reclaim would free it as progress and retry at
          // once (a refusal loop); without it the request waits for the
          // engine's resource retry, as a Qwen request does.
          if (activatedHere) {
            slots_[i].lane = InklingCore::Lane{};
            slots_[i].live = false;
          }
          return *refused;
        }
        // G5 encode-first (as Qwen 2.7 Runtime::encodeAdmittedImages): with no other request resident, encode now,
        // before the engine admits this prompt's KV, and free the encoder arena and the vision weights at once: they
        // are needed only until the rows exist, so they never share the budget with this prompt's KV. Otherwise (or
        // JUSTFIT_VISION_ENCODE_FIRST=0) the first prefill step encodes, as before. A failure while the backend stays
        // healthy leaves the rows unencoded for that prefill step.
        if (entry.encoder && requests_.empty() && visionEncodeFirst()) {
          if (worker_.joinable())
            worker_.join();
          try {
            encodeImages(request.id, entry);
            std::fprintf(stderr, "inkling vision: encode-first images=%zu at admission\n", entry.images.size());
          } catch (const std::exception &error) {
            if (!context_.backend.healthy())
              throw;
            entry.imagesEncoded = false;
            std::fprintf(stderr, "inkling vision: encode-first failed (%s); encoding in prefill\n", error.what());
          }
        }
      }
      entry.slot = i;
      slots_[i].request = request.id;
      inklingLaneBegin();
      requests_[request.id] = std::move(entry);
      return {.lane = i};
    }
    return {.failure = StateFailure::ConcurrencyLimit};
  }
  // Suspend keeps the generation state the engine cannot rebuild from tokens; resume restores it on the lane that
  // begin() admits for the recomputed prompt.
  void suspend(uint64_t requestId) override {
    {
      std::lock_guard lock(mutex_);
      auto it = requests_.find(requestId);
      if (it != requests_.end()) {
        const Request &e = it->second;
        suspended_[requestId] = Suspended{e.generatedTokens, e.thinkingBudget, e.counts, e.rng, e.acceptEma, e.lookup,
                                          e.stepCosts};
      }
    }
    endLane(requestId);
  }
  StateAdmission resume(const ModelRequest &request) override {
    StateAdmission admission = begin(request);
    if (admission.granted()) {
      std::lock_guard lock(mutex_);
      auto saved = suspended_.find(request.id);
      auto it = requests_.find(request.id);
      if (saved != suspended_.end() && it != requests_.end()) {
        Request &e = it->second;
        const Suspended &s = saved->second;
        e.generatedTokens = s.generatedTokens;
        e.thinkingBudget = s.thinkingBudget;
        e.counts = s.counts;
        e.rng = s.rng;
        e.acceptEma = s.acceptEma;
        e.lookup = s.lookup;
        e.stepCosts = s.stepCosts;
        suspended_.erase(saved);
      }
    }
    return admission;
  }
  // A RAM state is copied into the request's lane now (null: no disk read).
  std::unique_ptr<StateRestore> beginRestore(uint64_t requestId, uint32_t boundary,
                                             std::shared_ptr<const CompositeState> state, bool,
                                             std::function<void()> completion) override {
    if (worker_.joinable())
      worker_.join();
    const auto *s = dynamic_cast<const InklingState *>(state.get());
    if (!s)
      throw std::logic_error("Inkling restores only Inkling states");
    if (s->onDisk())
      return beginDiskRestore(requestId, boundary, *s, std::move(completion));
    if (s->tokens != boundary)
      throw std::logic_error("Inkling state length differs from the restore boundary");
    Request &entry = request(requestId);
    Slot &slot = slots_[entry.slot];
    if (s->data.size() != InklingCore::laneStateBytes(slot.lane))
      throw std::logic_error("Inkling state size differs from the lane");
    InklingCore::loadLane(slot.lane, s->data.data());
    entry.committed = boundary;
    return nullptr;
  }
  // A disk state: read it, then verify (trailer, label, recomputed SHA-256) and load it in finish().
  // Nothing here throws; a mismatch is a failed restore, which the engine treats as a miss.
  std::unique_ptr<StateRestore> beginDiskRestore(uint64_t requestId, uint32_t boundary, const InklingState &s,
                                                 std::function<void()> completion) {
    using Clock = InklingDiskRestore::Clock;
    const auto started = Clock::now();
    uint64_t laneBytes = 0;
    try {
      laneBytes = InklingCore::laneStateBytes(slots_[request(requestId).slot].lane);
    } catch (const std::exception &) {
    }
    if (!laneBytes || s.tokens != boundary || s.bytes() != laneBytes)
      return std::make_unique<InklingDiskRestore>(nullptr, nullptr, nullptr, started, nullptr);
    auto buffer = std::make_shared<std::vector<std::byte>>(laneBytes + kInklingTrailerBytes);
    auto landed = std::make_shared<std::atomic<int64_t>>(0);
    std::shared_ptr<SlotFile::Operation> operation;
    try {
      operation = s.read(std::span<std::byte>(*buffer), [landed, completion = std::move(completion)] {
        landed->store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
        if (completion)
          completion();
      });
    } catch (const std::exception &) {
    }
    const uint64_t generation = s.generation();
    const InklingDigest expected = s.digest();
    auto commit = [this, requestId, boundary, laneBytes, generation, expected](std::vector<std::byte> &b,
                                                                                double readMs) -> bool {
      auto &io = inklingStateIo();
      const auto t0 = Clock::now();
      InklingStateTrailer trailer;
      std::memcpy(&trailer, b.data() + laneBytes, sizeof(trailer));
      const InklingDigest computed = inklingSha256(b.data(), laneBytes);
      const double verifyMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      const bool ok = std::memcmp(trailer.magic, kInklingStateMagic, sizeof(trailer.magic)) == 0 &&
                      trailer.generation == generation && trailer.tokens == boundary && trailer.bytes == laneBytes &&
                      std::memcmp(trailer.sha256, expected.data(), expected.size()) == 0 && computed == expected;
      std::fprintf(stderr,
                   "Inkling state read: %s %llu+64 B tokens %u gen %llu/%llu sha label %08x trailer %08x computed "
                   "%08x read %.1f ms verify %.1f ms\n",
                   ok ? "verified" : "MISMATCH (a miss)", (unsigned long long)laneBytes, trailer.tokens,
                   (unsigned long long)generation, (unsigned long long)trailer.generation,
                   inklingShortDigest(expected.data()), inklingShortDigest(trailer.sha256),
                   inklingShortDigest(computed.data()), readMs, verifyMs);
      if (!ok) {
        ++io.verifyFailures;
        return false;
      }
      if (worker_.joinable())
        worker_.join();
      try {
        Request &entry = request(requestId);
        Slot &slot = slots_[entry.slot];
        if (InklingCore::laneStateBytes(slot.lane) != laneBytes)
          return false;
        InklingCore::loadLane(slot.lane, b.data());
        entry.committed = boundary;
      } catch (const std::exception &) {
        ++io.readFailures;
        return false;
      }
      ++io.reads;
      io.readBytes += laneBytes + kInklingTrailerBytes;
      io.lastReadMicros = uint64_t(readMs * 1000.0);
      io.lastVerifyMicros = uint64_t(verifyMs * 1000.0);
      return true;
    };
    return std::make_unique<InklingDiskRestore>(std::move(operation), std::move(buffer), std::move(commit), started,
                                                std::move(landed));
  }
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}

  // The batch runs on a worker thread so the engine keeps answering status
  // and admitting requests meanwhile (a prefill chunk takes seconds).
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                           std::function<void()> completion) override {
    if (worker_.joinable())
      worker_.join();
    struct Owned {
      ModelBatchItem item;
      std::vector<uint32_t> pages, tokens;
    };
    auto owned = std::make_shared<std::vector<Owned>>();
    for (const ModelBatchItem &item : items) {
      Owned o{item, {item.pageTable.begin(), item.pageTable.end()}, {item.inputTokens.begin(), item.inputTokens.end()}};
      owned->push_back(std::move(o));
    }
    for (Owned &o : *owned) {
      o.item.pageTable = o.pages;
      o.item.inputTokens = o.tokens;
    }
    auto batch = std::make_shared<AsyncBatch>();
    const WorkKind kind = plan.kind;
    // constrained lanes of a regular decode batch select under a mask (MaskHooks)
    std::vector<uint64_t> masked;
    if (kind == WorkKind::Decode)
      for (const ModelBatchItem &item : items) {
        Request &entry = request(item.requestId);
        if (entry.constraint == ConstraintMode::TokenMask && entry.stage == DecodeStage::Regular) {
          masked.push_back(item.requestId);
          // the round's verify forward and its commit are split across
          // threads, so no other lane's forward may run between them
          static const bool singleOnly = std::getenv("INKLING_MASK_SINGLE_ONLY") != nullptr;
          entry.maskDraft = items.size() == 1 || !singleOnly;
        }
      }
    wake_ = completion;
    worker_ = std::thread([this, owned, batch, kind, completion = std::move(completion)] {
      const auto started = AwakeClock::now();
      std::vector<ModelStepResult> results;
      if (owned->size() >= 2 && InklingCore::sharedVerifyOn()) {
        std::vector<const ModelBatchItem *> its;
        for (const Owned &o : *owned)
          its.push_back(&o.item);
        results = kind == WorkKind::Decode ? decodeShared(its) : prefillShared(its);
      } else
      for (const Owned &o : *owned) {
        try {
          results.push_back(kind == WorkKind::Prefill ? prefill(o.item) : decode(o.item, owned->size() == 1));
        } catch (const std::exception &error) {
          results.push_back({.requestId = o.item.requestId, .failure = error.what()});
        }
      }
      const double ms = std::chrono::duration<double, std::milli>(AwakeClock::now() - started).count();
      {
        std::lock_guard lock(batch->mutex);
        (kind == WorkKind::Prefill ? telemetry_.totalPrefillWallSeconds : telemetry_.totalDecodeWallSeconds) +=
            ms / 1000;
        batch->results = std::move(results);
        batch->milliseconds = ms;
        batch->finished = true;
      }
      batch->done.notify_all();
      if (completion)
        completion();
    });
    if (masked.empty())
      return std::make_unique<AsyncTicket>(std::move(batch));
    return std::make_unique<AsyncTicket>(std::move(batch), maskHooks(std::move(masked)));
  }
  MaskHooks maskHooks(std::vector<uint64_t> ids) {
    auto shared = std::make_shared<std::vector<uint64_t>>(std::move(ids));
    auto each = [this, shared](auto &&f) {
      std::lock_guard lock(mutex_);
      for (uint64_t id : *shared)
        if (auto it = requests_.find(id); it != requests_.end())
          f(id, it->second);
    };
    const uint32_t words = maskWordsPerRow();
    return {
        .take = [each] {
          std::vector<ModelMaskRequest> asked;
          each([&](uint64_t id, Request &entry) {
            if (entry.maskAnchor && !entry.maskAsked && !entry.maskAbandoned) {
              entry.maskAsked = true;
              if (entry.maskTree) {
                // a tree's rows (row 0 the anchor) and parents: Grammar::masks_tree
                const inkling::InklingDraftTree &tree = entry.maskTree->tree;
                asked.push_back({.requestId = id, .simulationTokens = tree.tokens,
                                 .simulationParents = std::vector<uint32_t>(tree.verify.parent, tree.verify.parent + tree.verify.rows)});
                return;
              }
              std::vector<uint32_t> simulation{*entry.maskAnchor};
              if (entry.maskRound)
                simulation.insert(simulation.end(), entry.maskRound->proposal.begin(), entry.maskRound->proposal.end());
              std::vector<uint32_t> parents;
              if (simulation.size() > 8) {
                // a lookup chain past the chain mask request's 8 tokens: the same masks as a chain-shaped tree
                parents.resize(simulation.size());
                for (uint32_t r = 1; r < parents.size(); ++r)
                  parents[r] = r - 1;
              }
              asked.push_back({.requestId = id, .simulationTokens = std::move(simulation), .simulationParents = std::move(parents)});
            }
          });
          return asked;
        },
        .owns = [shared](uint64_t id) { return std::find(shared->begin(), shared->end(), id) != shared->end(); },
        .abandon = [this](uint64_t id) {
          std::lock_guard lock(mutex_);
          if (auto it = requests_.find(id); it != requests_.end())
            it->second.maskAbandoned = true;
          maskCv_.notify_all();
        },
        .masksReady = [each, words] {
          bool ready = true;
          each([&](uint64_t, Request &entry) {
            ready = ready && (!entry.maskAnchor || entry.maskAbandoned || entry.maskWords.size() == uint64_t(maskRows(entry)) * words);
          });
          return ready;
        },
        .finish = [this, shared, words](std::vector<ModelStepResult> &results) {
          for (ModelStepResult &result : results) {
            if (std::find(shared->begin(), shared->end(), result.requestId) == shared->end())
              continue;
            Request &entry = request(result.requestId);
            if (!entry.maskAnchor)
              continue;
            try {
              if (entry.maskRound) {
                result = acceptMasked(result.requestId, entry, words);
                continue;
              }
              if (entry.maskTree) {
                result = acceptMaskedTree(result.requestId, entry, words);
                continue;
              }
              // row 1: the state after the anchor; an abandoned lane admits every token
              std::vector<uint32_t> row1;
              if (!entry.maskAbandoned)
                row1.assign(entry.maskWords.begin() + words, entry.maskWords.begin() + 2 * words);
              const uint32_t committedAnchor = *entry.maskAnchor;
              const uint32_t chosen = selectMasked(entry, row1.empty() ? nullptr : row1.data());
              entry.pending = budgetAnchor(entry, std::span<const uint32_t>(&committedAnchor, 1), chosen,
                                           row1.empty() ? nullptr : row1.data());
              if (entry.generatedTokens < entry.maxNewTokens)
                emitTerminal(entry, result);
            } catch (const std::exception &error) {
              result.failure = error.what();
            }
          }
        },
    };
  }
  ~InklingRuntime() override {
    if (worker_.joinable())
      worker_.join();
  }

  // The request's lane at its committed length (the engine calls this at a
  // page-aligned boundary, between batches).
  // At the host-memory states cap a snapshot is refused: the engine reclaims
  // its oldest state (a disk copy stays) and asks again.
  std::shared_ptr<const CompositeState> snapshot(uint64_t requestId) override {
    return snapshotLane(requestId);
  }
  std::shared_ptr<const CompositeState> snapshotLane(uint64_t requestId) {
    if (worker_.joinable())
      worker_.join();
    Request &entry = request(requestId);
    const Slot &slot = slots_[entry.slot];
    auto state = std::make_shared<InklingState>(InklingCore::laneStateBytes(slot.lane), entry.committed,
                                                context_.stateStorage.file());
    InklingCore::saveLane(slot.lane, state->data.data());
    return state;
  }
  uint64_t snapshotBytes() const noexcept override { return core_.laneSnapshotBytes(context_.kvPages.layout().format); }
  Parked park(uint64_t requestId) override {
    std::shared_ptr<const CompositeState> state;
    uint32_t tokens = 0;
    bool known;
    {
      std::lock_guard lock(mutex_);
      known = requests_.count(requestId) != 0;
    }
    if (known && request(requestId).committed) {
      state = snapshotLane(requestId);
      tokens = request(requestId).committed;
    }
    end(requestId);
    return {std::move(state), tokens};
  }
  // Releases one idle lane's state (keepLane keeps one allocated lane).
  uint64_t reclaimIdleState(bool keepLane, IdleMemory) noexcept override {
    std::lock_guard lock(mutex_);
    uint32_t live = 0;
    for (const Slot &slot : slots_)
      live += slot.live;
    for (Slot &slot : slots_) {
      if (!slot.live || slot.request || (keepLane && live <= 1))
        continue;
      const uint64_t bytes = InklingCore::laneAllocatedBytes(slot.lane);
      slot.lane = InklingCore::Lane{};
      slot.live = false;
      return bytes;
    }
    return 0;
  }
  // The initial mask (one row) or a verify mask: before the anchor (which it
  // must permit), after it, and after each verified proposal.
  std::optional<std::string> provideMask(uint64_t requestId, std::span<const uint32_t> words) override {
    std::lock_guard lock(mutex_);
    auto it = requests_.find(requestId);
    if (it == requests_.end())
      throw std::logic_error("unknown Inkling request");
    Request &entry = it->second;
    const bool initial = entry.stage == DecodeStage::ApplyInitialMask;
    const bool verify = entry.maskAsked && entry.maskAnchor;
    if (entry.constraint != ConstraintMode::TokenMask || (!initial && !verify) || !entry.maskWords.empty())
      throw std::logic_error("request is not waiting for a token mask");
    const uint32_t row = maskWordsPerRow();
    if (words.size() != uint64_t(initial ? 1 : maskRows(entry)) * row)
      return "token mask has the wrong word count";
    for (uint64_t at = 0; at < words.size(); at += row)
      if (std::none_of(words.begin() + at, words.begin() + at + row, [](uint32_t w) { return w != 0; }))
        return "token mask row permits no vocabulary token";
    if (verify && !((words[*entry.maskAnchor / 32] >> (*entry.maskAnchor % 32)) & 1U))
      return "verify mask is not synchronized to the pending anchor";
    entry.maskWords.assign(words.begin(), words.end());
    maskCv_.notify_all();
    return std::nullopt;
  }
  void end(uint64_t requestId) override {
    {
      std::lock_guard lock(mutex_);
      suspended_.erase(requestId);
    }
    endLane(requestId);
  }
  void endLane(uint64_t requestId) {
    std::lock_guard lock(mutex_);
    auto it = requests_.find(requestId);
    if (it == requests_.end())
      return;
    if (it->second.encoder)
      releaseImageState(it->second, "(request ended before its encode)", 0.0);
    if (slots_[it->second.slot].request)
      inklingLaneEnd();
    slots_[it->second.slot].request.reset();
    requests_.erase(it);
  }

  WarmupStepResult warmupPrefill(uint32_t rows) override {
    const auto started = AwakeClock::now();
    std::vector<uint32_t> pages((rows + kv::kPageTokens - 1) / kv::kPageTokens);
    for (uint32_t i = 0; i < pages.size(); ++i)
      pages[i] = i;
    Slot &slot = slots_.front();
    InklingCore::resetLane(slot.lane);
    context_.kvPages.writeEntries(pages, 0, slot.table);
    for (uint32_t at = 0; at < rows; at += core_.maxRows()) {
      const uint32_t n = std::min(core_.maxRows(), rows - at);
      core_.forward(std::vector<uint32_t>(n, 0), at, slot.lane, context_.kvPages, slot.table);
    }
    (void)core_.logits(0, 1);
    return {"real " + std::to_string(rows) + "-row Inkling prefill",
            std::chrono::duration<double>(AwakeClock::now() - started).count(), {}};
  }
  WarmupStepResult warmupDecodeBatch(uint32_t width) override {
    const auto started = AwakeClock::now();
    Slot &slot = slots_.front();
    const std::vector<uint32_t> pages{0};
    for (uint32_t i = 0; i < width; ++i) {
      InklingCore::resetLane(slot.lane);
      context_.kvPages.writeEntries(pages, 0, slot.table);
      core_.forward({1}, 0, slot.lane, context_.kvPages, slot.table);
      (void)core_.logits(0, 1);
    }
    return {"Inkling target decode x" + std::to_string(width),
            std::chrono::duration<double>(AwakeClock::now() - started).count(), {}};
  }
  WarmupStepResult warmupCompositeStateRestore() override {
    const auto started = AwakeClock::now();
    Slot &slot = slots_.front();
    std::vector<std::byte> bytes(InklingCore::laneStateBytes(slot.lane));
    InklingCore::saveLane(slot.lane, bytes.data());
    InklingCore::loadLane(slot.lane, bytes.data());
    return {"Inkling lane state save and restore (" + std::to_string(bytes.size() >> 20) + " MiB)",
            std::chrono::duration<double>(AwakeClock::now() - started).count(), {}};
  }
  ModelMemoryActual actualRuntimeMemory() const override {
    return {.stateActualAllocatedBytes = laneBytes(),
            .sharedPrefillActualAllocatedBytes = core_.arenaBytes(),
            .sharedDecodeActualAllocatedBytes = core_.decodeArenaBytes() + pageTablesAllocatedBytes_};
  }
  ModelTelemetry telemetry() const noexcept override {
    ModelTelemetry result = telemetry_;
    // The vision component's real residency: its allocated bytes while the
    // images hold it, 0 once the phase released it or without vision.
    result.visionWeightResidentBytes = context_.model.descriptor.hasVision() &&
        context_.model.images->componentResident(kVisionWeightComponent)
        ? context_.model.vision.actualAllocatedBytes : 0;
    return result;
  }

private:
  struct Slot {
    InklingCore::Lane lane;
    MetalBuffer table;
    std::optional<uint64_t> request;
    bool live = false; // lane state allocated
  };
  uint64_t pageTablesAllocatedBytes_ = 0;
  void activate(Slot &slot) {
    slot.lane = core_.newLane(context_.kvPages.layout().format, inklingTableEntries(context_.model));
    slot.live = true;
  }
  // A DSpark round between its verify forward and its commit.
  struct Round {
    uint32_t anchor = 0, pos = 0, width = 0;
    std::vector<uint32_t> proposal;
    bool lookupChain = false;
    double lookupMs = 0;
    AwakeClock::time_point tr0, tr1, tr2;
  };
  struct Request {
    std::vector<uint32_t> prompt;
    uint32_t maxNewTokens = 0;
    uint32_t generatedTokens = 0;
    std::optional<uint32_t> pending;
    SamplingParameters sampling;
    bool ignoreEos = false;
    ThinkingBudgetState thinkingBudget;
    ConstraintMode constraint = ConstraintMode::None;
    // A constrained lane's selection waits for its mask: the logits it is
    // selected from (the final prompt row, or the anchor's row), the anchor
    // the verify mask's row 0 must permit, and the mask rows.
    DecodeStage stage = DecodeStage::Regular;
    std::vector<float> maskLogits;
    std::optional<uint32_t> maskAnchor;
    std::vector<uint32_t> maskWords;
    bool maskAsked = false, maskAbandoned = false;
    // a constrained lane alone in its batch verifies DSpark rows under masks
    bool maskDraft = false;
    std::optional<Round> maskRound;
    // a constrained DFlash2 tree round waiting for its tree masks (finishTreeCpu)
    struct MaskTree {
      inkling::InklingDraftTree tree;
      inkling::InklingDFlash::TreeScores scores;
      Round round;
    };
    std::optional<MaskTree> maskTree;
    std::map<uint32_t, uint32_t> counts;
    std::mt19937_64 rng;
    uint32_t slot = 0;
    uint32_t committed = 0;  // tokens with KV and lane state
    double acceptEma = 6.0; // drafts accepted per round, smoothed
    uint32_t retainLimit = 0; // this round's ModelBatchItem::decodeRetainLimit (0 = none)
    std::vector<uint32_t> history; // prompt and committed tokens (prompt lookup)
    LookupController lookup;
    inkling::InklingStepCosts stepCosts;
    bool lookupTail = false;
    struct Image {
      ImageSpan span;
      MetalBuffer pixels; // until encoded
      MetalBuffer rows;   // tokens x width f32, encoded at the first prefill step
    };
    std::vector<Image> images;
    bool imagesEncoded = false;
    std::shared_ptr<ops::InklingVision> encoder; // admitted at begin, freed after the encode
    bool weightsRestored = false;                // this request restored the vision weights
  };

  [[nodiscard]] uint64_t laneBytes() const noexcept {
    uint64_t bytes = 0;
    for (const Slot &slot : slots_)
      if (slot.live)
        bytes += InklingCore::laneAllocatedBytes(slot.lane);
    return bytes;
  }

  Request &request(uint64_t id) {
    std::lock_guard lock(mutex_);
    auto it = requests_.find(id);
    if (it == requests_.end())
      throw std::logic_error("unknown Inkling request");
    return it->second;
  }
  bool isStop(const Request &entry, uint32_t token) const {
    if (entry.ignoreEos)
      return false;
    const auto &stops = core_.config().stops;
    return std::find(stops.begin(), stops.end(), token) != stops.end();
  }
  void bindPages(Slot &slot, const ModelBatchItem &item) {
    if (item.pageTable.size() > inklingTableEntries(context_.model))
      throw std::runtime_error("Inkling KV page table exceeds the context");
    context_.kvPages.writeEntries(item.pageTable, 0, slot.table);
  }
  inkling_sampling::Distribution targetDistribution(const Request &entry, std::span<const float> logits) const {
    const std::span<const uint32_t> stops = entry.ignoreEos ? std::span<const uint32_t>(core_.config().stops)
                                                          : std::span<const uint32_t>{};
    return inkling_sampling::distribution(logits, entry.sampling, entry.counts, stops);
  }
  uint32_t sample(Request &entry, std::span<const float> logits) const {
    auto d = targetDistribution(entry, logits);
    return entry.sampling.temperature <= 0.0F ? d.tokens.front() : inkling_sampling::draw(d, entry.rng);
  }
  uint32_t select(Request &entry, uint32_t row) {
    const std::vector<float> logits = core_.logits(row, 1);
    const uint32_t vocab = core_.config().vocabUnpadded;
    for (uint32_t i = 0; i < vocab; ++i)
      if (!std::isfinite(logits[i]))
        throw std::runtime_error("Inkling logits are not finite");
    const uint32_t token = sample(entry, {logits.data(), vocab});
    ++entry.counts[token];
    return token;
  }
  [[nodiscard]] uint32_t maskWordsPerRow() const noexcept { return (core_.config().vocabUnpadded + 31) / 32; }
  // The next anchor under the thinking budget for a constrained round: the forced close only where `mask` (the state
  // after the committed tokens) permits it; refused, the request is past its thinking and the budget closes.
  uint32_t budgetAnchor(Request &entry, std::span<const uint32_t> committed, uint32_t chosen, const uint32_t *mask) {
    const uint32_t anchor = entry.thinkingBudget.nextAnchor(committed, entry.generatedTokens, chosen);
    if (anchor != chosen && mask && !((mask[anchor / 32] >> (anchor % 32)) & 1U)) {
      entry.thinkingBudget.closed = true;
      return chosen;
    }
    return anchor;
  }
  // Selection under a token mask row (null: every token) from saved logits.
  uint32_t selectMasked(Request &entry, const uint32_t *mask) {
    const uint32_t vocab = core_.config().vocabUnpadded;
    std::vector<float> l(entry.maskLogits.begin(), entry.maskLogits.begin() + vocab);
    for (uint32_t i = 0; i < vocab; ++i) {
      if (!std::isfinite(l[i]))
        throw std::runtime_error("Inkling logits are not finite");
      if (mask && !((mask[i / 32] >> (i % 32)) & 1U))
        l[i] = -std::numeric_limits<float>::infinity();
    }
    const uint32_t token = sample(entry, l);
    ++entry.counts[token];
    entry.maskLogits.clear();
    entry.maskWords.clear();
    entry.maskAnchor.reset();
    entry.maskAsked = entry.maskAbandoned = false;
    return token;
  }
  // A constrained DSpark round: row i's choice is selected under mask row
  // i + 1 (row 0 checks the anchor), accepted while it equals proposal i.
  ModelStepResult acceptMasked(uint64_t requestId, Request &entry, uint32_t words) {
    const Round round = std::move(*entry.maskRound);
    entry.maskRound.reset();
    const uint32_t vocab = core_.config().vocabUnpadded, padded = core_.config().vocab;
    std::vector<uint32_t> target;
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < round.width; ++i) {
      std::vector<float> l(entry.maskLogits.begin() + uint64_t(i) * padded,
                           entry.maskLogits.begin() + uint64_t(i) * padded + vocab);
      const uint32_t *mask = entry.maskAbandoned ? nullptr : entry.maskWords.data() + uint64_t(i + 1) * words;
      for (uint32_t v = 0; v < vocab; ++v) {
        if (!std::isfinite(l[v]))
          throw std::runtime_error("Inkling logits are not finite");
        if (mask && !((mask[v / 32] >> (v % 32)) & 1U))
          l[v] = -std::numeric_limits<float>::infinity();
      }
      target.push_back(sample(entry, l));
      ++entry.counts[target.back()];
      if (i + 1 < round.width && target.back() == round.proposal[i])
        ++accepted;
      else
        break;
    }
    std::vector<uint32_t> masks;
    if (!entry.maskAbandoned)
      masks = std::move(entry.maskWords);
    entry.maskLogits.clear();
    entry.maskWords.clear();
    entry.maskAnchor.reset();
    entry.maskAsked = entry.maskAbandoned = false;
    return commitRound(requestId, entry, slots_[entry.slot], round, target, accepted, nullptr, 0,
                       masks.empty() ? nullptr : masks.data());
  }
  // A constrained DFlash2 tree round, once its masks arrived (an abandoned lane admits every token).
  ModelStepResult acceptMaskedTree(uint64_t requestId, Request &entry, uint32_t words) {
    Request::MaskTree m = std::move(*entry.maskTree);
    entry.maskTree.reset();
    std::vector<float> logits = std::move(entry.maskLogits);
    std::vector<uint32_t> masks;
    if (!entry.maskAbandoned)
      masks = std::move(entry.maskWords);
    entry.maskLogits.clear();
    entry.maskWords.clear();
    entry.maskAnchor.reset();
    entry.maskAsked = entry.maskAbandoned = false;
    (void)words;
    return finishTreeCpu(requestId, entry, slots_[entry.slot], m.tree, m.scores, m.round, 0, logits,
                         masks.empty() ? nullptr : masks.data());
  }
  // The target's token after tree row `row` (its logits, already masked): sample() as the chain's CPU rule
  // (greedy: argmax). The sampled / penalty acceptance rule replaces this.
  uint32_t selectRow(Request &entry, std::span<float> l, uint32_t row, const inkling::InklingDraftTree &tree) {
    (void)row;
    (void)tree;
    return sample(entry, l);
  }
  // A tree round after its verify forward, on CPU logits (rows x padded vocabulary, tree row order) and optional
  // masks ((rows + 1) x words: before the anchor, then after each row's path; Grammar::masks_tree): from the anchor
  // down the tree, each node's target token is selectRow over its logits under mask row node + 1, counted as
  // chosen; the child holding it continues the path. Same commit as finishTree.
  ModelStepResult finishTreeCpu(uint64_t requestId, Request &entry, Slot &slot, const inkling::InklingDraftTree &tree,
                                const inkling::InklingDFlash::TreeScores &scores, const Round &round, uint32_t row0,
                                const std::vector<float> &logits, const uint32_t *masks) {
    const uint32_t width = tree.verify.rows, vocab = core_.config().vocabUnpadded, padded = core_.config().vocab;
    const uint32_t words = maskWordsPerRow();
    InklingTreePath path{};
    path.count = 1;
    std::vector<uint32_t> proposal, target;
    std::vector<uint32_t> chosen(width, 0); // per visited row (trace)
    for (uint32_t row = 0;;) {
      std::vector<float> l(logits.begin() + uint64_t(row) * padded, logits.begin() + uint64_t(row) * padded + vocab);
      const uint32_t *mask = masks ? masks + uint64_t(row + 1) * words : nullptr;
      for (uint32_t v = 0; v < vocab; ++v) {
        if (!std::isfinite(l[v]))
          throw std::runtime_error("Inkling logits are not finite");
        if (mask && !((mask[v / 32] >> (v % 32)) & 1U))
          l[v] = -std::numeric_limits<float>::infinity();
      }
      const uint32_t token = selectRow(entry, l, row, tree);
      ++entry.counts[token];
      target.push_back(token);
      chosen[row] = token;
      if (isStop(entry, token))
        break;
      uint32_t next = 0;
      for (uint32_t r = row + 1; r < width && !next; ++r)
        if (tree.verify.parent[r] == row && tree.tokens[r] == token)
          next = r;
      if (!next)
        break;
      path.path[path.count++] = next;
      proposal.push_back(tree.tokens[next]);
      row = next;
    }
    if (const char *file = std::getenv("INKLING_TREE_TRACE"))
      traceTree(file, requestId, round.pos, round.anchor, vocab, scores, tree, chosen, path);
    return commitRound(requestId, entry, slot,
                       Round{round.anchor, round.pos, width, std::move(proposal), false, round.lookupMs, round.tr0, round.tr1, round.tr2},
                       target, path.count - 1, &path, row0, masks);
  }
  static bool greedyRule(const SamplingParameters &sp) {
    return sp.temperature <= 0.0F && sp.presencePenalty == 0.0F && sp.frequencyPenalty == 0.0F && sp.repetitionPenalty == 1.0F;
  }
  static bool gpuGreedy(const Request &entry) {
    return !entry.ignoreEos && greedyRule(entry.sampling);
  }
  // A tree round's entry condition. Constraint: none, or a token mask on a lane alone in
  // its batch (maskDraft: the masks arrive on the engine thread between the forward and the commit).
  // Non-greedy trees use the chain's CPU sampler through finishTreeCpu. The mask and sampling switches
  // select chain verification for A/B measurements.
  bool treeEligible(const Request &entry, bool shared) const {
    static const bool noSharedSampled = std::getenv("INKLING_G1_NO_SAMPLED_TREE") != nullptr;
    static const bool noMask = std::getenv("INKLING_TREE_NO_MASK") != nullptr;
    static const bool noSampled = std::getenv("INKLING_TREE_NO_SAMPLED") != nullptr;
    const bool constraintOk = entry.constraint == ConstraintMode::None ||
                              (entry.constraint == ConstraintMode::TokenMask && entry.maskDraft && !noMask);
    const bool samplingOk = greedyRule(entry.sampling) || (!noSampled && (!shared || !noSharedSampled));
    return constraintOk && samplingOk;
  }
  // A constrained round's mask request, published before its verify forward (the masks compute meanwhile).
  void publishMask(Request &entry, uint32_t anchor, std::optional<Round> round, std::optional<Request::MaskTree> tree) {
    {
      std::lock_guard lock(mutex_);
      entry.maskAnchor = anchor;
      entry.maskRound = std::move(round);
      entry.maskTree = std::move(tree);
    }
    if (wake_)
      wake_();
  }
  // A constrained lane of a multi-lane batch: wait for its masks, then accept and commit here on the worker.
  ModelStepResult acceptInline(uint64_t requestId, Request &entry, ModelStepResult published) {
    const uint32_t words = maskWordsPerRow();
    {
      std::unique_lock lock(mutex_);
      if (!entry.maskAnchor || (!entry.maskRound && !entry.maskTree))
        return published;
      maskCv_.wait(lock, [&] { return entry.maskAbandoned || entry.maskWords.size() == uint64_t(maskRows(entry)) * words; });
    }
    return entry.maskTree ? acceptMaskedTree(requestId, entry, words) : acceptMasked(requestId, entry, words);
  }
  // Mask rows a waiting lane needs: before the anchor, and after the anchor
  // and each verified proposal.
  static uint32_t maskRows(const Request &entry) {
    return entry.maskTree ? entry.maskTree->tree.verify.rows + 1 : entry.maskRound ? entry.maskRound->width + 1 : 2;
  }
  static bool lookupEnabled() {
    static const bool on = [] {
      const char *e = std::getenv("JUSTFIT_LOOKUP");
      return e && std::string(e) == "1";
    }();
    return on;
  }
  // Prompt lookup for this request's rounds: unconstrained ones, and token-mask ones unless INKLING_NO_LOOKUP_MASK=1
  // (their masks decide acceptance; a refused lookup row takes its parent's mask).
  static bool lookupFor(const Request &entry) {
    static const bool noMask = std::getenv("INKLING_NO_LOOKUP_MASK") != nullptr;
    return lookupEnabled() && (entry.constraint == ConstraintMode::None || (entry.constraint == ConstraintMode::TokenMask && !noMask));
  }
  // A stop token or the last budgeted token is emitted on selection, without
  // a KV row of its own (Runtime::emitTerminalAnchor).
  void emitTerminal(Request &entry, ModelStepResult &result) {
    const bool stop = isStop(entry, *entry.pending);
    if (!stop && entry.maxNewTokens - entry.generatedTokens != 1)
      return;
    result.outputTokens.push_back(*entry.pending);
    result.outputTokensWithoutKv = 1;
    result.finished = stop;
    ++entry.generatedTokens;
  }

  // Images past the restored prefix, admitted as one allocation through the
  // governor: the vision weights if the phase released them, the encoder
  // arena for the largest image, and every image's pixel and row buffers.
  // A denial builds nothing and returns MemoryPressure (the engine reclaims
  // and retries).
  std::optional<StateAdmission> admitImages(const ModelRequest &request, Request &entry) {
    const uint32_t width = core_.config().width;
    WeightImages &images = *context_.model.images;
    std::vector<std::pair<ImageSpan, uint64_t>> staged; // span, pixel offset
    uint64_t pixelAt = 0, buffers = 0;
    uint32_t most = 0;
    for (const ImageSpan &span : request.images) {
      if (span.end() > request.restoredTokens) {
        staged.push_back({span, pixelAt});
        buffers += span.pixelBytes() + uint64_t(span.tokens) * width * 4;
        most = std::max(most, span.tokens);
      }
      pixelAt += span.pixelBytes();
    }
    if (staged.empty()) return std::nullopt;
    const uint64_t weightBytes = images.componentResident(kVisionWeightComponent) ? 0 : images.componentBytes(kVisionWeightComponent);
    const uint64_t arenaBytes = ops::InklingVision::scratchBytes(most);
    const uint64_t total = weightBytes + arenaBytes + buffers;
    std::vector<Request::Image> built;
    std::shared_ptr<ops::InklingVision> encoder;
    bool restored = false;
    const auto allocate = [&] {
      if (weightBytes) {
        images.restoreComponent(kVisionWeightComponent);
        restored = true;
      }
      const uint32_t depth = uint32_t((context_.model.inklingVision.size() - 8) / 18);
      encoder = std::make_shared<ops::InklingVision>(
          context_.backend, ops::InklingVisionWeights::fromSections(context_.model.inklingVision, depth), most);
      for (const auto &[span, at] : staged) {
        Request::Image image{span, context_.backend.allocateBuffer(span.pixelBytes(), BufferStorage::Shared, "inkling-image-pixels"),
                             context_.backend.allocateBuffer(uint64_t(span.tokens) * width * 4, BufferStorage::Shared, "inkling-image-rows")};
        std::memcpy(image.pixels.contents(), request.imagePixels.data() + at, span.pixelBytes());
        built.push_back(std::move(image));
      }
    };
    if (context_.admitAllocation) {
      const auto admission = context_.admitAllocation(total, allocate);
      if (!admission) {
        noteImageRefusal(request.id, total, metal::allocationFailureName(admission.failure));
        return StateAdmission{.failure = StateFailure::MemoryPressure, .allocationFailure = admission.failure};
      }
    } else {
      allocate();
    }
    if (restored) {
      ++telemetry_.visionWeightRestores;
      std::fprintf(stderr, "inkling vision: restored weights bytes=%llu\n", (unsigned long long)weightBytes);
    }
    std::fprintf(stderr, "inkling vision: admitted bytes=%llu (weights %llu, arena %llu, pixels+rows %llu) for %zu images\n",
                 (unsigned long long)total, (unsigned long long)weightBytes, (unsigned long long)arenaBytes,
                 (unsigned long long)buffers, built.size());
    if (refusedImageRequest_ == request.id) {
      std::fprintf(stderr, "inkling vision: image admission granted for request %llu after %u refusals over %.1f s\n",
                   (unsigned long long)request.id, imageRefusals_,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - imageRefusedFirst_).count());
      refusedImageRequest_ = 0;
    }
    telemetry_.visionArenaBytes = arenaBytes;
    entry.images = std::move(built);
    entry.encoder = std::move(encoder);
    entry.weightsRestored = restored;
    return std::nullopt;
  }

  // One waiting image request's refusals: the first is logged, then one line
  // per 5 s, then the grant (admitImages).
  uint64_t refusedImageRequest_ = 0;
  uint32_t imageRefusals_ = 0;
  std::chrono::steady_clock::time_point imageRefusedFirst_, imageRefusedLogged_;
  void noteImageRefusal(uint64_t id, uint64_t bytes, const char *why) {
    const auto now = std::chrono::steady_clock::now();
    if (refusedImageRequest_ != id) {
      refusedImageRequest_ = id;
      imageRefusals_ = 0;
      imageRefusedFirst_ = now;
    }
    if (++imageRefusals_ == 1 || now - imageRefusedLogged_ >= std::chrono::seconds(5)) {
      imageRefusedLogged_ = now;
      std::fprintf(stderr, "inkling vision: image admission refused bytes=%llu (%s); request %llu waits (refusals %u over %.1f s)\n",
                   (unsigned long long)bytes, why, (unsigned long long)id, imageRefusals_,
                   std::chrono::duration<double>(now - imageRefusedFirst_).count());
    }
  }

  static bool visionEncodeFirst() noexcept {
    const char *value = std::getenv("JUSTFIT_VISION_ENCODE_FIRST");
    return !value || std::string_view(value) != "0";
  }

  // Frees what an image request holds beyond its rows: the encoder arena,
  // pixels, and the vision weights it restored (phase mode).
  void releaseImageState(Request &entry, const char *why, double seconds) {
    const bool hadEncoder = bool(entry.encoder);
    entry.encoder.reset();
    telemetry_.visionArenaBytes = 0;
    for (Request::Image &image : entry.images) image.pixels = MetalBuffer{};
    if (entry.weightsRestored && visionPhaseEnabled() &&
        context_.model.images->componentResident(kVisionWeightComponent)) {
      const uint64_t bytes = context_.model.images->releaseComponent(kVisionWeightComponent);
      ++telemetry_.visionWeightReleases;
      std::fprintf(stderr, "inkling vision: released weights bytes=%llu %s (%.1f s encode)\n",
                   (unsigned long long)bytes, why, seconds);
    } else if (hadEncoder) {
      std::fprintf(stderr, "inkling vision: encoder freed %s (%.1f s encode), weights stay resident\n", why, seconds);
    }
    entry.weightsRestored = false;
  }

  // The request's images, on its first prefill step: the tower's weights are
  // restored if the phase released them, each image is encoded on the GPU,
  // and the weights are released again.
  void encodeImages(uint64_t requestId, Request &entry) {
    entry.imagesEncoded = true;
    if (!entry.encoder) return;
    const auto t0 = AwakeClock::now();
    const char *dump = std::getenv("INKLING_IMAGE_DUMP_DIR");
    const uint32_t width = core_.config().width;
    std::fprintf(stderr, "inkling vision: encoder arena bytes=%llu for %u tokens\n",
                 (unsigned long long)entry.encoder->arenaBytes(), entry.encoder->maximumTokens());
    uint32_t index = 0;
    for (Request::Image &image : entry.images) {
      const ImageSpan &s = image.span;
      entry.encoder->encode({s.gridHeight / 2, s.gridWidth / 2, s.sourceHeight, s.sourceWidth}, image.pixels, image.rows);
      ++telemetry_.imageEncodes;
      if (dump) {
        std::ofstream out(std::string(dump) + "/" + std::to_string(requestId) + "-" + std::to_string(index) + ".emb.f32", std::ios::binary);
        out.write(static_cast<const char *>(image.rows.contents()), std::streamsize(uint64_t(s.tokens) * width * 4));
      }
      ++index;
    }
    releaseImageState(entry, ("after " + std::to_string(entry.images.size()) + " images").c_str(),
                      std::chrono::duration<double>(AwakeClock::now() - t0).count());
  }

  ModelStepResult prefill(const ModelBatchItem &item) {
    Request &entry = request(item.requestId);
    Slot &slot = slots_[entry.slot];
    bindPages(slot, item);
    const uint32_t start = static_cast<uint32_t>(item.logicalPosition);
    std::vector<uint32_t> tokens(item.inputTokens.begin(), item.inputTokens.end());
    ModelStepResult result{.requestId = item.requestId,
                           .consumedPromptTokens = static_cast<uint32_t>(tokens.size())};
    const bool completes = start + tokens.size() == entry.prompt.size() && entry.maxNewTokens;
    if (!entry.images.empty() && !entry.imagesEncoded)
      encodeImages(item.requestId, entry);
    for (uint32_t at = 0; at < tokens.size(); at += core_.maxRows()) {
      const uint32_t n = std::min<uint32_t>(core_.maxRows(), static_cast<uint32_t>(tokens.size()) - at);
      if (!entry.images.empty()) {
        const uint32_t a = start + at, b = a + n, width = core_.config().width;
        std::vector<InklingCore::RowInjection> rows;
        for (const Request::Image &image : entry.images) {
          const uint32_t lo = std::max(a, image.span.offset), hi = std::min(b, image.span.end());
          if (lo < hi)
            rows.push_back({lo - a, hi - lo,
                            std::vector<float>(static_cast<const float *>(image.rows.contents()) + uint64_t(lo - image.span.offset) * width,
                                               static_cast<const float *>(image.rows.contents()) + uint64_t(hi - image.span.offset) * width)});
        }
        if (!rows.empty())
          core_.injectRows(std::move(rows));
      }
      core_.prefillPhase = true;
      core_.forward(std::vector<uint32_t>(tokens.begin() + at, tokens.begin() + at + n), start + at, slot.lane,
                    context_.kvPages, slot.table);
      core_.prefillPhase = false;
      // the first token is selected before the drafter reuses the activations
      if (completes && at + n == tokens.size()) {
        if (entry.constraint == ConstraintMode::TokenMask) {
          entry.maskLogits = core_.logits(n - 1, 1);
          entry.stage = result.nextDecodeStage = DecodeStage::ApplyInitialMask;
        } else {
          entry.pending = select(entry, n - 1);
          emitTerminal(entry, result);
        }
      }
      core_.draftAppend(slot.lane, context_.kvPages, slot.table, start + at, n);
      entry.committed = start + at + n;
    }
    telemetry_.targetPrefillRows += tokens.size();
    return result;
  }

  ModelStepResult decode(const ModelBatchItem &item, bool singleton) {
    Request &entry = request(item.requestId);
    entry.retainLimit = item.decodeRetainLimit;
    if (entry.stage == DecodeStage::ApplyInitialMask) {
      // the first token, under the mask the prompt's end asked for
      if (entry.maskWords.size() != maskWordsPerRow())
        throw std::logic_error("Inkling initial selection without its mask");
      ModelStepResult result{.requestId = item.requestId};
      entry.pending = selectMasked(entry, entry.maskWords.data());
      entry.stage = DecodeStage::Regular;
      emitTerminal(entry, result);
      return result;
    }
    if (!entry.pending)
      throw std::logic_error("Inkling decode without an anchor");
    if (entry.constraint == ConstraintMode::TokenMask && entry.maskDraft && core_.hasDraft() &&
        !std::getenv("INKLING_NO_DRAFT") && !std::getenv("INKLING_MASK_TARGET_ONLY")) {
      Slot &slot = slots_[entry.slot];
      bindPages(slot, item);
      ModelStepResult published = speculate(item, entry, slot, *entry.pending, singleton);
      return singleton ? published : acceptInline(item.requestId, entry, std::move(published));
    }
    if (entry.constraint == ConstraintMode::TokenMask) {
      // Target-only: forward the anchor; the engine thread selects the next
      // token once the mask after the anchor arrives (MaskHooks).
      Slot &slot = slots_[entry.slot];
      bindPages(slot, item);
      const uint32_t anchor = *entry.pending;
      core_.forward({anchor}, static_cast<uint32_t>(item.logicalPosition), slot.lane, context_.kvPages, slot.table);
      entry.maskLogits = core_.logits(0, 1); // before the drafter reuses the activations
      core_.draftAppend(slot.lane, context_.kvPages, slot.table, static_cast<uint32_t>(item.logicalPosition), 1);
      entry.committed = static_cast<uint32_t>(item.logicalPosition) + 1;
      {
        std::lock_guard lock(mutex_);
        entry.maskAnchor = anchor;
      }
      if (wake_)
        wake_();
      entry.pending.reset();
      ++entry.generatedTokens;
      return {.requestId = item.requestId, .outputTokens = {anchor}};
    }
    Slot &slot = slots_[entry.slot];
    bindPages(slot, item);
    const uint32_t anchor = *entry.pending;
    if (core_.hasDraft() && !std::getenv("INKLING_NO_DRAFT"))
      return speculate(item, entry, slot, anchor, singleton);
    core_.forward({anchor}, static_cast<uint32_t>(item.logicalPosition), slot.lane, context_.kvPages, slot.table);
    entry.committed = static_cast<uint32_t>(item.logicalPosition) + 1;
    ModelStepResult result{.requestId = item.requestId, .outputTokens = {anchor}};
    ++entry.generatedTokens;
    entry.pending = entry.thinkingBudget.nextAnchor({&anchor, 1}, entry.generatedTokens, select(entry, 0));
    if (entry.generatedTokens < entry.maxNewTokens)
      emitTerminal(entry, result);
    return result;
  }

  // A DSpark round: seven proposals, one verify pass over [anchor, d1..d7],
  // accept the longest prefix the target's own choices agree with.
  ModelStepResult speculate(const ModelBatchItem &item, Request &entry, Slot &slot, uint32_t anchor, bool singleton) {
    entry.retainLimit = item.decodeRetainLimit;
    constexpr uint32_t K = InklingCore::kDraftRows;
    const uint32_t pos = static_cast<uint32_t>(item.logicalPosition);
    const auto tr0 = AwakeClock::now();
    static const double tau = std::getenv("INKLING_CONF_TAU") ? std::atof(std::getenv("INKLING_CONF_TAU")) : 0.3;
    // the drafter stops its Markov steps where the chain would be cut anyway
    static const bool earlyStop = !std::getenv("INKLING_NO_DRAFT_STOP") && !std::getenv("INKLING_FIXED_VERIFY");
    const bool dflash = core_.usesDFlash();
    const char *draftName = dflash ? "dflash2" : "dspark";
    const auto drafts = predrafted_ ? predrafted_->drafts
                                    : core_.draft(slot.lane, context_.kvPages, slot.table, anchor, pos,
                                                  earlyStop && !dflash ? static_cast<float>(tau) : 0.0f);
    const auto tr1 = AwakeClock::now();
    if (std::getenv("INKLING_TRACE_DRAFT")) {
      std::fprintf(stderr, "%s draft pos %u anchor %u:", draftName, pos, anchor);
      if (dflash) {
        for (uint32_t token : drafts)
          std::fprintf(stderr, " %u", token);
      } else {
        const auto pr = predrafted_ ? predrafted_->probs : core_.draftProbs();
        for (uint32_t i = 0; i < drafts.size(); ++i)
          std::fprintf(stderr, " %u/%.9g", drafts[i], double(pr[i]));
      }
      std::fprintf(stderr, "\n");
    }
    // Verify width: each extra row widens the union of experts the MoE layers
    // read, so the chain stops where the drafter's own confidence (the
    // product of its proposals' probabilities) falls below INKLING_CONF_TAU
    // (0.3; at least three rows). INKLING_CONF_TAU=0: from recent acceptance.
    uint32_t width = K;
    if (dflash || std::getenv("INKLING_FIXED_VERIFY")) {
    } else if (tau > 0) {
      const auto probs = predrafted_ ? predrafted_->probs : core_.draftProbs();
      double c = 1;
      uint32_t n = 0;
      while (n + 1 < K && (c *= probs[n]) >= tau)
        ++n;
      width = std::max<uint32_t>(n + 1, 3);
    } else
      width = std::clamp<uint32_t>(static_cast<uint32_t>(std::ceil(entry.acceptEma)) + 2, 2, K);
    // Single-lane tree policy. Shared verification uses the fallback width.
    static const std::string_view treePolicy = []() -> std::string_view {
      if (const char *flag = std::getenv("INKLING_DFLASH_TREE_POLICY"))
        return flag;
      return {};
    }();
    const SamplingParameters &sampling = entry.sampling;
    if (dflash && singleton && (treePolicy == "fixed8" || treePolicy == "adaptive") && treeEligible(entry, preparing_ != nullptr)) {
      const auto now = AwakeClock::now();
      LookupProposal lookup{};
      if (lookupFor(entry)) {
        if (entry.history.empty())
          entry.history = entry.prompt;
        entry.history.push_back(anchor);
        lookup = lookupProposal(entry.history, drafts, 3, 64, 3);
        entry.history.pop_back();
      }
      const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
      const uint32_t cap = entry.thinkingBudget.maximumRetained(entry.generatedTokens, remaining, INKLING_TREE_MAX_ROWS);
      static const bool sampledAdaptive = [] {
        const char *flag = std::getenv("INKLING_SAMPLED_SINGLE_WIDTH");
        return flag && std::string_view(flag) == "adaptive";
      }();
      const bool adaptive = treePolicy == "adaptive" && (greedyRule(sampling) || sampledAdaptive);
      auto bootstrap = inkling::selectInklingTree(core_.dflashTreeScores(), anchor, std::max(cap, 2u) - 1,
                                                  {lookup.tokens.data(), lookup.valid}, lookup.match,
                                                  core_.config().stops, pos, entry.stepCosts, adaptive);
      if (bootstrap.verify.rows >= 2) {
        entry.lookupTail = false;
        return speculateTree(item, entry, slot, anchor, pos, bootstrap.verify.rows,
                             std::chrono::duration<double, std::milli>(AwakeClock::now() - now).count(),
                             tr0, tr1, std::move(bootstrap), &lookup);
      }
    }
    // Prompt lookup (JUSTFIT_LOOKUP=1, as the Qwen presets): the longest
    // earlier occurrence of the context's suffix proposes its continuation.
    // A copied span (two rounds that each emitted 8+ tokens with a fillable
    // tail: LookupController) verifies the lookup chain of up to 16 rows; a
    // draft whose seven proposals agree with the lookup is extended by it.
    std::vector<uint32_t> proposal(drafts.begin(), drafts.begin() + (width - 1));
    const bool lookupOn = lookupFor(entry);
    entry.lookupTail = false;
    bool lookupChain = false;
    const auto tl0 = AwakeClock::now();
    if (lookupOn) {
      const bool wide = entry.lookup.choose(true) == 16;
      if (entry.history.empty())
        entry.history = entry.prompt;
      entry.history.push_back(anchor);
      const LookupProposal l = lookupProposal(entry.history, std::span<const uint32_t>(drafts.data(), drafts.size()));
      entry.history.pop_back();
      static const bool wideChains = !std::getenv("INKLING_LOOKUP_WIDE") || std::atoi(std::getenv("INKLING_LOOKUP_WIDE")) != 0;
      if (l.match && l.valid >= 8 && wide && wideChains) {
        proposal.assign(l.tokens.begin(), l.tokens.begin() + l.valid);
        lookupChain = true;
      } else if (l.match && l.valid >= 8) {
        std::array<uint32_t, 15> tokens = l.tokens;
        entry.lookupTail = retainDraftHead(tokens, std::span<const uint32_t>(drafts.data(), drafts.size()));
        if (entry.lookupTail) {
          proposal.assign(tokens.begin(), tokens.begin() + l.valid);
          lookupChain = true;
        }
      }
      entry.lookupTail = l.match && l.valid >= 8;
      if (lookupChain)
        width = static_cast<uint32_t>(proposal.size()) + 1;
    }
    const double lookupMs = std::chrono::duration<double, std::milli>(AwakeClock::now() - tl0).count();
    // INKLING_DFLASH_TREE=N (2..16): fallback tree width when lookup did not
    // choose a chain. Sampled and penalized trees use at most eight rows.
    static const uint32_t treeRows = [] {
      const char *e = std::getenv("INKLING_DFLASH_TREE");
      return e ? std::clamp<uint32_t>(uint32_t(std::atoi(e)), 0, INKLING_TREE_MAX_ROWS) : 0u;
    }();
    if (dflash && treeRows >= 2 && !lookupChain && treeEligible(entry, preparing_ != nullptr)) {
      const uint32_t rows = greedyRule(sampling) ? treeRows : std::min(treeRows, InklingCore::kDraftRows);
      return speculateTree(item, entry, slot, anchor, pos, rows, lookupMs, tr0, tr1);
    }
    if (preparing_) {
      // G1: the shared batch verifies this round (decodeShared)
      preparing_->rows = {anchor};
      preparing_->rows.insert(preparing_->rows.end(), proposal.begin(), proposal.end());
      preparing_->round = Round{anchor, pos, width, std::move(proposal), lookupChain, lookupMs, tr0, tr1, {}};
      preparing_->ready = true;
      return {.requestId = item.requestId};
    }
    std::vector<uint32_t> rows{anchor};
    rows.insert(rows.end(), proposal.begin(), proposal.end());
    if (entry.constraint == ConstraintMode::TokenMask)
      publishMask(entry, anchor, Round{anchor, pos, width, proposal, lookupChain, lookupMs, tr0, tr1, {}}, std::nullopt);
    {
      // a greedy round's accept needs only the GPU argmax: run it in the verify's command
      // (INKLING_FUSED_ARGMAX=0: its own command)
      static const bool fusedArgmax = !std::getenv("INKLING_FUSED_ARGMAX") || std::atoi(std::getenv("INKLING_FUSED_ARGMAX")) != 0;
      core_.fuseArgmaxIntoNextForward(fusedArgmax && entry.constraint != ConstraintMode::TokenMask &&
                                      gpuGreedy(entry));
    }
    profiled(0, uint32_t(rows.size()), [&] { core_.forward(rows, pos, slot.lane, context_.kvPages, slot.table, true); });
    const auto tr2 = AwakeClock::now();
    if (std::getenv("INKLING_TRACE_DRAFT")) {
      std::fprintf(stderr, "%s verify pos %u rows", draftName, pos);
      for (uint32_t t : rows)
        std::fprintf(stderr, " %u", t);
      std::fprintf(stderr, " feat %016llx\n", static_cast<unsigned long long>(core_.featHash(width)));
    }
    if (entry.constraint == ConstraintMode::TokenMask) {
      // the masks after [anchor, proposals] decide acceptance (MaskHooks);
      // the forward does not depend on them
      entry.maskLogits = core_.logits(0, width);
      {
        std::lock_guard lock(mutex_);
        entry.maskRound->tr2 = tr2;
        entry.pending.reset();
      }
      return {.requestId = item.requestId};
    }
    return finishChain(item.requestId, entry, slot,
                       Round{anchor, pos, width, std::move(proposal), lookupChain, lookupMs, tr0, tr1, tr2}, 0, nullptr);
  }
  // A chain round's accept and commit after its verify forward; its rows start at row0 of that forward.
  // logits (sampled lanes of a shared verify): read before any lane committed.
  ModelStepResult finishChain(uint64_t requestId, Request &entry, Slot &slot, Round round, uint32_t row0,
                              const std::vector<float> *sharedLogits) {
    const uint32_t width = round.width;
    const std::vector<uint32_t> &proposal = round.proposal;
    const uint32_t vocab = core_.config().vocabUnpadded, padded = core_.config().vocab;
    // target choice after row i; accept d_{i+1} while it matches
    std::vector<uint32_t> target;
    uint32_t accepted = 0;
    if (gpuGreedy(entry)) {
      // greedy: the target's choices come back from the GPU
      if (sharedLogits) {
        for (uint32_t i = 0; i < width; ++i) {
          const float *row = sharedLogits->data() + uint64_t(i) * padded;
          target.push_back(uint32_t(std::max_element(row, row + vocab) - row));
        }
      } else
        target = core_.argmaxRows(row0, width);
      while (accepted + 1 < width && target[accepted] == proposal[accepted])
        ++accepted;
      target.resize(accepted + 1);
      for (uint32_t t : target)
        ++entry.counts[t];
    }
    if (target.empty()) {
      // sampled or penalized: each row's target token on the CPU, accepted
      // while it equals the draft
      const std::vector<float> logits = sharedLogits ? *sharedLogits : core_.logits(row0, width);
      for (uint32_t i = 0; i < width; ++i) {
        std::span<const float> row(logits.data() + uint64_t(i) * padded, vocab);
        for (float v : row)
          if (!std::isfinite(v))
            throw std::runtime_error("Inkling logits are not finite");
        target.push_back(sample(entry, row));
        ++entry.counts[target.back()];
        if (i + 1 < width && target.back() == proposal[i])
          ++accepted;
        else
          break;
      }
    }
    return commitRound(requestId, entry, slot, round, target, accepted, nullptr, row0);
  }

  // G1: a decode batch of two or more lanes. Each lane drafts (speculate up to its verify rows); the plain chain
  // rounds verify together, at most InklingCore::kSharedRows rows per forward (lanes in batch order); every lane's
  // choices are read before any lane commits. Other lanes (masks, no anchor, DFlash2, a tree) run alone, as before.
  struct Prepared {
    bool ready = false;
    std::vector<uint32_t> rows;
    Round round;
    std::optional<inkling::InklingDraftTree> tree; // a DFlash2 tree round (else a chain)
    inkling::InklingDFlash::TreeScores scores{};
    std::vector<uint32_t> argmax;                  // a tree round's choices, read before any commit
  };
  Prepared *preparing_ = nullptr;
  int profCount_[2] = {0, 0};
  double profRows_[2] = {0, 0};
  template <class F> void profiled(int cls, uint32_t rows, F &&f) {
    static const int n = std::getenv("INKLING_SHARED_PROFILE") ? std::atoi(std::getenv("INKLING_SHARED_PROFILE")) : 0;
    if (!n || (cls == 0 && rows != 8) || profCount_[cls] >= n || (cls == 1 && profCount_[0] < n)) {
      f();
      return;
    }
    if (profCount_[cls] == 0)
      core_.profileClear();
    core_.profileGate(true);
    struct Off {
      InklingCore &c;
      ~Off() { c.profileGate(false); }
    } off{core_};
    f();
    profRows_[cls] += rows;
    if (++profCount_[cls] == n)
      core_.printProfileTo(stderr, cls ? "shared4" : "solo8", n, profRows_[cls] / n);
  }
  const InklingCore::DraftLaneOut *predrafted_ = nullptr;
  // G1 ragged prefill: lanes with at most 16 new rows (a warm request's tail) run in one forward, at most
  // InklingCore::kSharedRows rows each; every completing lane selects its first token before any drafter append
  // (an append reuses the heap the final rows are in). Longer chunks: prefill(), one lane at a time, as before.
  std::vector<ModelStepResult> prefillShared(const std::vector<const ModelBatchItem *> &items) {
    const size_t n = items.size();
    std::vector<ModelStepResult> results(n);
    std::vector<size_t> tails;
    for (size_t i = 0; i < n; ++i) {
      if (items[i]->inputTokens.size() <= 2 * InklingCore::kDraftRows && !items[i]->inputTokens.empty())
        tails.push_back(i);
      else
        try {
          results[i] = prefill(*items[i]);
        } catch (const std::exception &error) {
          results[i] = {.requestId = items[i]->requestId, .failure = error.what()};
        }
    }
    static const bool trace = std::getenv("INKLING_SHARED_TRACE") != nullptr;
    for (size_t at = 0; at < tails.size();) {
      std::vector<size_t> group;
      uint32_t rows = 0;
      while (at < tails.size() && (group.empty() || rows + items[tails[at]]->inputTokens.size() <= InklingCore::kSharedRows)) {
        rows += uint32_t(items[tails[at]]->inputTokens.size());
        group.push_back(tails[at++]);
      }
      if (group.size() == 1) {
        try {
          results[group[0]] = prefill(*items[group[0]]);
        } catch (const std::exception &error) {
          results[group[0]] = {.requestId = items[group[0]]->requestId, .failure = error.what()};
        }
        continue;
      }
      try {
        const auto t0 = AwakeClock::now();
        std::vector<InklingCore::SharedSegment> segs;
        std::vector<uint32_t> row0;
        uint32_t r = 0;
        for (size_t i : group) {
          const ModelBatchItem &item = *items[i];
          Request &entry = request(item.requestId);
          Slot &slot = slots_[entry.slot];
          bindPages(slot, item);
          segs.push_back({{item.inputTokens.begin(), item.inputTokens.end()}, static_cast<uint32_t>(item.logicalPosition),
                          &slot.lane, slot.table});
          row0.push_back(r);
          r += uint32_t(item.inputTokens.size());
        }
        // EXACT_Q8: a shared short prefill pads like a lone prefill forward
        core_.prefillPhase = true;
        try {
          core_.forwardShared(segs, context_.kvPages, false);
        } catch (...) {
          core_.prefillPhase = false;
          throw;
        }
        core_.prefillPhase = false;
        for (size_t g = 0; g < group.size(); ++g) {
          const ModelBatchItem &item = *items[group[g]];
          Request &entry = request(item.requestId);
          const uint32_t m = uint32_t(segs[g].tokens.size()), start = segs[g].start;
          ModelStepResult result{.requestId = item.requestId, .consumedPromptTokens = m};
          if (start + m == entry.prompt.size() && entry.maxNewTokens) {
            if (entry.constraint == ConstraintMode::TokenMask) {
              entry.maskLogits = core_.logits(row0[g] + m - 1, 1);
              entry.stage = result.nextDecodeStage = DecodeStage::ApplyInitialMask;
            } else {
              entry.pending = select(entry, row0[g] + m - 1);
              emitTerminal(entry, result);
            }
          }
          results[group[g]] = std::move(result);
        }
        for (size_t g = 0; g < group.size(); ++g) {
          Request &entry = request(items[group[g]]->requestId);
          Slot &slot = slots_[entry.slot];
          const uint32_t m = uint32_t(segs[g].tokens.size());
          core_.draftAppend(slot.lane, context_.kvPages, slot.table, segs[g].start, m, row0[g]);
          entry.committed = segs[g].start + m;
        }
        telemetry_.targetPrefillRows += rows;
        if (trace)
          std::fprintf(stderr, "shared prefill lanes %zu rows %u %.1f ms\n", group.size(), rows,
                       std::chrono::duration<double, std::milli>(AwakeClock::now() - t0).count());
      } catch (const std::exception &error) {
        for (size_t i : group)
          results[i] = {.requestId = items[i]->requestId, .failure = error.what()};
      }
    }
    return results;
  }
  std::vector<ModelStepResult> decodeShared(const std::vector<const ModelBatchItem *> &items) {
    const size_t n = items.size();
    std::vector<ModelStepResult> results(n);
    std::vector<Prepared> prep(n);
    std::vector<size_t> chain;
    const auto td0 = AwakeClock::now();
    // v6: the plain lanes' drafts, four lanes per command (INKLING_SHARED_DRAFT=0: each lane drafts alone)
    static const bool sharedDraft = !std::getenv("INKLING_SHARED_DRAFT") || std::atoi(std::getenv("INKLING_SHARED_DRAFT")) != 0;
    std::vector<std::optional<InklingCore::DraftLaneOut>> drafted(n);
    if (sharedDraft) {
      static const double tauD = std::getenv("INKLING_CONF_TAU") ? std::atof(std::getenv("INKLING_CONF_TAU")) : 0.3;
      static const bool earlyStopD = !std::getenv("INKLING_NO_DRAFT_STOP") && !std::getenv("INKLING_FIXED_VERIFY");
      std::vector<size_t> plainIdx;
      std::vector<InklingCore::DraftLaneIn> ins;
      for (size_t i = 0; i < n; ++i) {
        try {
          Request &entry = request(items[i]->requestId);
          if (entry.stage == DecodeStage::Regular && entry.pending && entry.constraint == ConstraintMode::None &&
              core_.hasDraft() && !std::getenv("INKLING_NO_DRAFT")) {
            Slot &slot = slots_[entry.slot];
            bindPages(slot, *items[i]);
            plainIdx.push_back(i);
            ins.push_back({&slot.lane, slot.table, *entry.pending, static_cast<uint32_t>(items[i]->logicalPosition)});
          }
        } catch (const std::exception &) {
        }
      }
      const size_t per = InklingCore::kSharedRows / InklingCore::kDraftRows;
      for (size_t at = 0; plainIdx.size() >= 2 && at < plainIdx.size(); at += per) {
        const size_t m = std::min(per, plainIdx.size() - at);
        try {
          const std::vector<InklingCore::DraftLaneIn> part(ins.begin() + at, ins.begin() + at + m);
          const auto out = core_.usesDFlash() ? core_.draftManyDFlash(part, context_.kvPages)
                                              : core_.draftMany(part, context_.kvPages,
                                                                earlyStopD ? static_cast<float>(tauD) : 0.0f);
          static const bool check = std::getenv("INKLING_SHARED_DRAFT_CHECK") != nullptr;
          if (check && core_.usesDFlash())
            for (size_t j = 0; j < m; ++j) {
              const auto solo = core_.draft(*part[j].lane, context_.kvPages, part[j].table, part[j].anchor, part[j].pos, 0.0f);
              const auto ss = core_.dflashTreeScores();
              constexpr size_t PC = (InklingCore::kDraftRows - 1) * JUSTFIT_DRAFT_CANDIDATES;
              size_t cand = 0;
              double du = 0, de = 0;
              for (size_t k = 0; k < PC; ++k) {
                cand += ss.candidates[k] == out[j].candidates[k];
                du = std::max(du, double(std::fabs(ss.unary[k] - out[j].unary[k])));
              }
              for (size_t k = 0; k < PC * JUSTFIT_DRAFT_CANDIDATES; ++k)
                de = std::max(de, double(std::fabs(ss.edges[k] - out[j].edges[k])));
              std::fprintf(stderr, "shared draft check lanes %zu lane %zu proposals %s candidates %zu/%zu unary %.3g edges %.3g\n",
                           m, j, solo == out[j].drafts ? "same" : "DIFF", cand, PC, du, de);
            }
          for (size_t j = 0; j < m; ++j)
            drafted[plainIdx[at + j]] = out[j];
        } catch (const std::exception &error) {
          // those lanes draft alone (reported once)
          static bool told = false;
          if (!told) {
            told = true;
            std::fprintf(stderr, "shared draft failed, lanes draft alone: %s\n", error.what());
          }
        }
      }
    }
    for (size_t i = 0; i < n; ++i) {
      const ModelBatchItem &item = *items[i];
      try {
        Request &entry = request(item.requestId);
        const bool plain = entry.stage == DecodeStage::Regular && entry.pending &&
                           entry.constraint == ConstraintMode::None && core_.hasDraft() && !std::getenv("INKLING_NO_DRAFT");
        if (!plain) {
          results[i] = decode(item, n == 1);
          continue;
        }
        Slot &slot = slots_[entry.slot];
        bindPages(slot, item);
        preparing_ = &prep[i];
        predrafted_ = drafted[i] ? &*drafted[i] : nullptr;
        struct Reset {
          Prepared *&p;
          const InklingCore::DraftLaneOut *&d;
          ~Reset() { p = nullptr; d = nullptr; }
        } reset{preparing_, predrafted_};
        results[i] = speculate(item, entry, slot, *entry.pending, n == 1);
        if (prep[i].ready)
          chain.push_back(i);
      } catch (const std::exception &error) {
        results[i] = {.requestId = item.requestId, .failure = error.what()};
      }
    }
    static const uint32_t cap = [] {
      const char *e = std::getenv("INKLING_SHARED_ROWS");
      return std::clamp<uint32_t>(e ? uint32_t(std::atoi(e)) : InklingCore::kSharedRows, 2 * InklingCore::kDraftRows,
                                  InklingCore::kSharedRows);
    }();
    static const bool trace = std::getenv("INKLING_SHARED_TRACE") != nullptr;
    auto msf = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const double draftMs = msf(td0, AwakeClock::now());
    static const bool fusedArgmax = !std::getenv("INKLING_FUSED_ARGMAX") || std::atoi(std::getenv("INKLING_FUSED_ARGMAX")) != 0;
    for (size_t at = 0; at < chain.size();) {
      std::vector<size_t> group;
      uint32_t rows = 0;
      while (at < chain.size() && (group.empty() || rows + prep[chain[at]].rows.size() <= cap)) {
        rows += uint32_t(prep[chain[at]].rows.size());
        group.push_back(chain[at++]);
      }
      try {
        const auto t0 = AwakeClock::now();
        bool anyGreedy = false;
        std::vector<InklingCore::SharedSegment> segs;
        std::vector<uint32_t> row0;
        uint32_t r = 0;
        for (size_t i : group) {
          Request &entry = request(items[i]->requestId);
          anyGreedy |= gpuGreedy(entry);
          Slot &slot = slots_[entry.slot];
          segs.push_back({prep[i].rows, prep[i].round.pos, &slot.lane, slot.table,
                          prep[i].tree ? &prep[i].tree->verify : nullptr});
          row0.push_back(r);
          r += uint32_t(prep[i].rows.size());
        }
        // analysis (INKLING_SHARED_KL=1): each lane's own verify forward first (a verify forward leaves the committed
        // state as it was), its logits as the reference; after the shared forward, KL(solo || shared) per row
        static const bool klCheck = std::getenv("INKLING_SHARED_KL") != nullptr;
        std::vector<std::vector<float>> solo;
        if (klCheck && group.size() > 1)
          for (size_t g = 0; g < group.size(); ++g) {
            if (segs[g].tree)
              core_.forwardTree(segs[g].tokens, segs[g].start, *segs[g].lane, context_.kvPages, segs[g].table, *segs[g].tree);
            else
              core_.forward(segs[g].tokens, segs[g].start, *segs[g].lane, context_.kvPages, segs[g].table, true);
            solo.push_back(core_.logits(0, uint32_t(segs[g].tokens.size())));
          }
        core_.fuseArgmaxIntoNextForward(fusedArgmax && anyGreedy);
        if (group.size() == 1 && segs[0].tree)
          core_.forwardTree(segs[0].tokens, segs[0].start, *segs[0].lane, context_.kvPages, segs[0].table, *segs[0].tree);
        else if (group.size() == 1)
          core_.forward(segs[0].tokens, segs[0].start, *segs[0].lane, context_.kvPages, segs[0].table, true);
        else if (group.size() == 4)
          profiled(1, rows, [&] { core_.forwardShared(segs, context_.kvPages); });
        else
          core_.forwardShared(segs, context_.kvPages);
        const auto tr2 = AwakeClock::now();
        double readMs = 0;
        // every lane's choices before any commit (a commit reuses the heap the final rows are in)
        std::vector<std::vector<float>> logits(group.size());
        for (size_t g = 0; g < group.size(); ++g) {
          Request &entry = request(items[group[g]]->requestId);
          const bool greedy = gpuGreedy(entry);
          prep[group[g]].round.tr2 = tr2;
          if (prep[group[g]].tree) {
            if (greedy)
              prep[group[g]].argmax = core_.argmaxRows(row0[g], prep[group[g]].round.width);
            else
              logits[g] = core_.logits(row0[g], prep[group[g]].round.width);
            continue;
          }
          if (!greedy || !fusedArgmax)
            logits[g] = core_.logits(row0[g], prep[group[g]].round.width);
        }
        if (!solo.empty()) {
          const uint32_t vocab = core_.config().vocabUnpadded, padded = core_.config().vocab;
          auto klOf = [vocab](const float *p, const float *q) {
            const float pm = *std::max_element(p, p + vocab), qm = *std::max_element(q, q + vocab);
            double zp = 0, zq = 0;
            for (uint32_t v = 0; v < vocab; ++v) {
              zp += std::exp(double(p[v] - pm));
              zq += std::exp(double(q[v] - qm));
            }
            double kl = 0;
            for (uint32_t v = 0; v < vocab; ++v) {
              const double lp = double(p[v] - pm) - std::log(zp), lq = double(q[v] - qm) - std::log(zq);
              kl += std::exp(lp) * (lp - lq);
            }
            return kl;
          };
          // an outlier row (KL > 1): solo and shared once more, to tell a repeatable difference from a race
          int og = -1;
          uint32_t oi = 0;
          double okl = 1.0;
          std::vector<float> osh;
          for (size_t g = 0; g < group.size(); ++g) {
            const uint32_t w = uint32_t(segs[g].tokens.size());
            const std::vector<float> sh = core_.logits(row0[g], w);
            for (uint32_t i = 0; i < w; ++i) {
              const float *p = solo[g].data() + uint64_t(i) * padded, *q = sh.data() + uint64_t(i) * padded;
              const double kl = klOf(p, q);
              if (kl > okl) {
                okl = kl;
                og = int(g);
                oi = i;
                osh = sh;
              }
              std::fprintf(stderr, "shared kl lane %llu pos %u row %u lanes %zu rows %u kl %.6g argmax %u %u\n",
                           static_cast<unsigned long long>(items[group[g]]->requestId), segs[g].start, i, group.size(), rows, kl,
                           uint32_t(std::max_element(p, p + vocab) - p), uint32_t(std::max_element(q, q + vocab) - q));
            }
          }
          if (og >= 0) {
            const size_t g = size_t(og);
            const uint32_t w = uint32_t(segs[g].tokens.size());
            if (segs[g].tree)
              core_.forwardTree(segs[g].tokens, segs[g].start, *segs[g].lane, context_.kvPages, segs[g].table, *segs[g].tree);
            else
              core_.forward(segs[g].tokens, segs[g].start, *segs[g].lane, context_.kvPages, segs[g].table, true);
            const std::vector<float> s2 = core_.logits(0, w);
            core_.fuseArgmaxIntoNextForward(fusedArgmax && anyGreedy);
            core_.forwardShared(segs, context_.kvPages);
            const std::vector<float> h2 = core_.logits(row0[g], w);
            const uint64_t at = uint64_t(oi) * padded;
            std::fprintf(stderr, "shared kl outlier lane %llu pos %u row %u kl %.6g | solo-solo2 %.6g shared-shared2 %.6g solo2-shared2 %.6g | segments",
                         static_cast<unsigned long long>(items[group[g]]->requestId), segs[g].start, oi, okl,
                         klOf(solo[g].data() + at, s2.data() + at), klOf(osh.data() + at, h2.data() + at),
                         klOf(s2.data() + at, h2.data() + at));
            for (size_t k = 0; k < segs.size(); ++k)
              std::fprintf(stderr, " [lane %llu start %u rows %zu row0 %u%s]", static_cast<unsigned long long>(items[group[k]]->requestId),
                           segs[k].start, segs[k].tokens.size(), row0[k], segs[k].tree ? " tree" : "");
            std::fprintf(stderr, "\n");
          }
        }
        const auto tc0 = AwakeClock::now();
        readMs = msf(tr2, tc0);
        static const bool batchCommit = !std::getenv("INKLING_SHARED_COMMIT") || std::atoi(std::getenv("INKLING_SHARED_COMMIT")) != 0;
        if (batchCommit && group.size() > 1)
          core_.beginCommitBatch();
        struct CommitBatch {
          InklingCore &c;
          bool on;
          ~CommitBatch() { if (on) c.abandonCommitBatch(); }
        } commitGuard{core_, batchCommit && group.size() > 1};
        for (size_t g = 0; g < group.size(); ++g) {
          const size_t i = group[g];
          try {
            Request &entry = request(items[i]->requestId);
            const Round &rd = prep[i].round;
            if (prep[i].tree && !gpuGreedy(entry)) {
              results[i] = finishTreeCpu(items[i]->requestId, entry, slots_[entry.slot], *prep[i].tree,
                                          prep[i].scores, rd, row0[g], logits[g], nullptr);
              continue;
            }
            results[i] = prep[i].tree
                             ? finishTree(items[i]->requestId, entry, slots_[entry.slot], *prep[i].tree, prep[i].scores,
                                          rd.anchor, rd.pos, rd.lookupMs, rd.tr0, rd.tr1, rd.tr2, row0[g], prep[i].argmax)
                             : finishChain(items[i]->requestId, entry, slots_[entry.slot], std::move(prep[i].round), row0[g],
                                           logits[g].empty() ? nullptr : &logits[g]);
          } catch (const std::exception &error) {
            results[i] = {.requestId = items[i]->requestId, .failure = error.what()};
          }
        }
        if (commitGuard.on) {
          commitGuard.on = false;
          core_.endCommitBatch();
        }
        if (trace)
          std::fprintf(stderr, "shared verify lanes %zu rows %u forward+commit %.1f ms batch %zu draft %.1f forward %.1f read %.1f commit %.1f\n",
                       group.size(), rows, msf(t0, AwakeClock::now()), n, draftMs, msf(t0, tr2), readMs,
                       msf(tr2, AwakeClock::now()) - readMs);
      } catch (const std::exception &error) {
        for (size_t i : group)
          results[i] = {.requestId = items[i]->requestId, .failure = error.what()};
      }
    }
    return results;
  }
  // A DFlash2 draft-tree round: verify the tree's rows, then follow the
  // target's greedy choices from the anchor down the tree; the path's rows are
  // kept (InklingCore::commitTree).
  ModelStepResult speculateTree(const ModelBatchItem &item, Request &entry, Slot &slot, uint32_t anchor, uint32_t pos,
                                uint32_t treeRows, double lookupMs, AwakeClock::time_point tr0,
                                AwakeClock::time_point tr1, std::optional<inkling::InklingDraftTree> prepared = {},
                                const LookupProposal *lookup = nullptr) {
    const auto scores = predrafted_ && predrafted_->hasScores() ? predrafted_->scores() : core_.dflashTreeScores();
    // INKLING_TREE_SHAPE=chain (the greedy chain as a tree) or reverse (children
    // worst first): exactness checks against the chain and the best-first tree
    static const std::string shape = std::getenv("INKLING_TREE_SHAPE") ? std::getenv("INKLING_TREE_SHAPE") : "";
    auto tree = prepared ? std::move(*prepared) :
        inkling::buildInklingDraftTree(scores, anchor, treeRows, inkling::kInklingDFlashSoftcap,
                                       shape == "chain", shape == "reverse");
    if (!prepared && shape == "perturb") {
      // mask check: every row off the leftmost path (rows 0, 1, .. while each
      // is its predecessor's child) takes another token; the leftmost path's
      // rows keep their slots, so their results must not change
      uint32_t leftmost = 1;
      while (leftmost < tree.verify.rows && tree.verify.parent[leftmost] == leftmost - 1)
        ++leftmost;
      for (uint32_t r = leftmost; r < tree.verify.rows; ++r)
        tree.tokens[r] = (tree.tokens[r] + 7919u) % 200000u;
    }
    const uint32_t width = tree.verify.rows;
    static const bool dumpVisits = std::getenv("INKLING_TREE_DUMP_VISITS") != nullptr;
    static const long dumpAt = std::getenv("INKLING_TREE_DUMP_POS") ? std::atol(std::getenv("INKLING_TREE_DUMP_POS")) : -1;
    if (preparing_) {
      // G1: the shared batch verifies this tree (decodeShared)
      preparing_->rows = tree.tokens;
      preparing_->tree = std::move(tree);
      preparing_->scores = scores;
      preparing_->round = Round{anchor, pos, width, {}, false, lookupMs, tr0, tr1, {}};
      preparing_->ready = true;
      return {.requestId = item.requestId};
    }
    core_.setVisitDump(dumpVisits && long(pos) == dumpAt);
    const bool masked = entry.constraint == ConstraintMode::TokenMask;
    const bool greedy = gpuGreedy(entry);
    core_.fuseArgmaxIntoNextForward(inkling::InklingCore::treeFastVerify() && !masked && greedy);
    if (masked)
      publishMask(entry, anchor, std::nullopt, Request::MaskTree{tree, scores, Round{anchor, pos, width, {}, false, lookupMs, tr0, tr1, {}}});
    profiled(0, uint32_t(tree.tokens.size()),
             [&] { core_.forwardTree(tree.tokens, pos, slot.lane, context_.kvPages, slot.table, tree.verify); });
    const auto tr2 = AwakeClock::now();
    if (masked) {
      // the masks of the tree's paths decide acceptance (MaskHooks -> acceptMaskedTree); the forward does not
      // depend on them
      entry.maskLogits = core_.logits(0, width);
      {
        std::lock_guard lock(mutex_);
        entry.maskTree->round.tr2 = tr2;
        entry.pending.reset();
      }
      return {.requestId = item.requestId};
    }
    if (!greedy) {
      // sampled / penalized, unconstrained: the walk on this forward's logits now
      auto result = finishTreeCpu(item.requestId, entry, slot, tree, scores,
                                  Round{anchor, pos, width, {}, false, lookupMs, tr0, tr1, tr2}, 0, core_.logits(0, width), nullptr);
      const char *staticFlag = std::getenv("INKLING_DFLASH_TREE_STATIC_COSTS");
      if (prepared && !(staticFlag && std::atoi(staticFlag) != 0))
        entry.stepCosts.observe(width, std::chrono::duration<double, std::milli>(AwakeClock::now() - tr0).count());
      return result;
    }
    auto result = finishTree(item.requestId, entry, slot, tree, scores, anchor, pos, lookupMs, tr0, tr1, tr2, 0,
                             core_.argmaxRows(0, width));
    if (prepared) {
      const double elapsed = std::chrono::duration<double, std::milli>(AwakeClock::now() - tr0).count();
      static const bool staticCosts = [] {
        const char *flag = std::getenv("INKLING_DFLASH_TREE_STATIC_COSTS");
        return flag && std::atoi(flag) != 0;
      }();
      if (!staticCosts)
        entry.stepCosts.observe(width, elapsed);
      if (std::getenv("INKLING_DFLASH_LOOKUP_TRACE")) {
        uint32_t verified = 0, parent = 0, accepted = 0;
        for (uint32_t j = 0; j < lookup->valid; ++j) {
          uint32_t row = parent + 1;
          while (row < width && !(tree.verify.parent[row] == parent && tree.tokens[row] == lookup->tokens[j]))
            ++row;
          if (row == width)
            break;
          ++verified;
          if (j + 1 >= result.outputTokens.size() || result.outputTokens[j + 1] != lookup->tokens[j])
            break;
          ++accepted;
          parent = row;
        }
        std::fprintf(stderr, "P2_TREE id=%llu pos=%u width=%u kept=%zu source=%zu match=%u lookup=%u verified=%u accepted=%u ms=%.6f\n",
                     static_cast<unsigned long long>(item.requestId), pos, width, result.outputTokens.size(), lookup->source,
                     lookup->match, lookup->valid, verified, accepted, elapsed);
      }
    }
    return result;
  }
  // A tree round after its verify forward: follow the target's choices (argmax: rows [row0, row0 + rows) of that
  // forward) from the anchor down the tree, keep the path (G1's split; the walk is P1's).
  ModelStepResult finishTree(uint64_t requestId, Request &entry, Slot &slot, const inkling::InklingDraftTree &tree,
                             const inkling::InklingDFlash::TreeScores &scores, uint32_t anchor, uint32_t pos,
                             double lookupMs, AwakeClock::time_point tr0, AwakeClock::time_point tr1,
                             AwakeClock::time_point tr2, uint32_t row0, const std::vector<uint32_t> &argmax) {
    const uint32_t width = tree.verify.rows;
    InklingTreePath path{};
    path.count = 1;
    std::vector<uint32_t> proposal, target{argmax[0]};
    for (uint32_t row = 0;;) {
      uint32_t next = 0;
      for (uint32_t r = row + 1; r < width && !next; ++r)
        if (tree.verify.parent[r] == row && tree.tokens[r] == argmax[row])
          next = r;
      if (!next)
        break;
      path.path[path.count++] = next;
      proposal.push_back(tree.tokens[next]);
      target.push_back(argmax[next]);
      row = next;
    }
    for (uint32_t t : target)
      ++entry.counts[t];
    if (const char *file = std::getenv("INKLING_TREE_TRACE"))
      traceTree(file, requestId, pos, anchor, core_.config().vocabUnpadded, scores, tree, argmax, path);
    return commitRound(requestId, entry, slot, Round{anchor, pos, width, std::move(proposal), false, lookupMs, tr0, tr1, tr2},
                       target, path.count - 1, &path, row0);
  }
  // INKLING_TREE_TRACE=file: one JSON line per tree round, for an independent
  // replay: the selector's candidates (7 x 16, top-16 of the first 200,058
  // tokens), unary scores and edge tables (7 x 16 x 16, raw: a score is
  // softcap * tanh((unary + edge) / softcap)), the tree's rows, the target's
  // argmax per row and the accepted path.
  static void traceTree(const char *file, uint64_t requestId, uint32_t pos, uint32_t anchor, uint32_t validTokens,
                        const inkling::InklingDFlash::TreeScores &s, const inkling::InklingDraftTree &tree,
                        const std::vector<uint32_t> &argmax, const InklingTreePath &path) {
    FILE *f = std::fopen(file, "a");
    if (!f)
      return;
    constexpr uint32_t C = JUSTFIT_DRAFT_CANDIDATES, P = JUSTFIT_DRAFT_PROPOSAL_TOKENS;
    const auto ints = [&](const char *key, const uint32_t *v, size_t n) {
      std::fprintf(f, ",\"%s\":[", key);
      for (size_t i = 0; i < n; ++i)
        std::fprintf(f, i ? ",%u" : "%u", v[i]);
      std::fputc(']', f);
    };
    const auto floats = [&](const char *key, const float *v, size_t n) {
      std::fprintf(f, ",\"%s\":[", key);
      for (size_t i = 0; i < n; ++i)
        std::fprintf(f, i ? ",%.9g" : "%.9g", double(v[i]));
      std::fputc(']', f);
    };
    std::fprintf(f, "{\"request\":%llu,\"pos\":%u,\"anchor\":%u,\"rows\":%u,\"softcap\":%g,\"valid_tokens\":%u",
                 static_cast<unsigned long long>(requestId), pos, anchor, tree.verify.rows,
                 double(inkling::kInklingDFlashSoftcap), validTokens);
    ints("tokens", tree.tokens.data(), tree.tokens.size());
    ints("parent", tree.verify.parent, tree.verify.rows);
    ints("depth", tree.verify.depth, tree.verify.rows);
    ints("argmax", argmax.data(), argmax.size());
    ints("path", path.path, path.count);
    ints("candidates", s.candidates, P * C);
    floats("unary", s.unary, P * C);
    floats("edges", s.edges, P * C * C);
    std::fputs("}\n", f);
    std::fclose(f);
  }
  // Keep the accepted rows of a verified round and pick the next anchor.
  ModelStepResult commitRound(uint64_t requestId, Request &entry, Slot &slot, const Round &round,
                              const std::vector<uint32_t> &target, uint32_t accepted,
                              const InklingTreePath *treePath = nullptr, uint32_t row0 = 0, const uint32_t *masks = nullptr) {
    const auto &[anchor, pos, width, proposal, lookupChain, lookupMs, tr0, tr1, tr2] = round;
    const bool lookupOn = lookupFor(entry);
    const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
    // rows with KV: anchor, d1..d(keep-1); a thinking budget keeps no row past it
    uint32_t keep = entry.thinkingBudget.maximumRetained(entry.generatedTokens, remaining, accepted + 1);
    if (entry.retainLimit)
      keep = std::min(keep, entry.retainLimit);
    ModelStepResult result{.requestId = requestId};
    result.draftedTokens = width - 1;
    entry.acceptEma = 0.7 * entry.acceptEma + 0.3 * double(accepted);
    result.outputTokens.push_back(anchor);
    bool stopped = false;
    for (uint32_t j = 1; j < keep; ++j) {
      if (isStop(entry, proposal[j - 1])) {
        keep = j;
        stopped = true;
        break;
      }
      result.outputTokens.push_back(proposal[j - 1]);
    }
    if (lookupOn)
      entry.history.insert(entry.history.end(), result.outputTokens.begin(), result.outputTokens.end());
    entry.lookup.observe(entry.lookupTail, keep);
    result.acceptedDraftTokens = keep - 1;
    entry.generatedTokens += keep;
    // INKLING_TREE_DUMP=prefix with INKLING_TREE_DUMP_POS=p: the tree round at
    // position p writes prefix-p-pre.bin (its path's rows before the commit)
    // and prefix-p-post.bin (rows 0 .. keep after it, the histories and ring)
    static const char *dump = std::getenv("INKLING_TREE_DUMP");
    static const long dumpPos = std::getenv("INKLING_TREE_DUMP_POS") ? std::atol(std::getenv("INKLING_TREE_DUMP_POS")) : -1;
    const bool dumping = treePath && dump && long(pos) == dumpPos;
    InklingTreePath kept{};
    if (treePath) {
      kept = *treePath;
      kept.count = keep;
    }
    if (dumping)
      core_.dumpTreeState(std::string(dump) + "-" + std::to_string(pos) + "-pre.bin", slot.lane, context_.kvPages,
                          slot.table, pos, kept);
    if (dumping)
      core_.setVisitDump(false);
    // a chain round's commit and the drafter's append in one command (INKLING_COMMIT_APPEND=0: two)
    static const bool commitAppend = !std::getenv("INKLING_COMMIT_APPEND") || std::atoi(std::getenv("INKLING_COMMIT_APPEND")) != 0;
    if (treePath) {
      core_.commitTree(slot.lane, context_.kvPages, slot.table, pos, kept, true, row0);
    } else if (commitAppend) {
      core_.commitAndAppend(slot.lane, context_.kvPages, slot.table, pos, keep, row0);
    } else {
      core_.commitVerify(slot.lane, keep);
      core_.draftAppend(slot.lane, context_.kvPages, slot.table, pos, keep, row0);
    }
    if (dumping) {
      InklingTreePath slots{};
      slots.count = keep;
      for (uint32_t i = 0; i < keep; ++i)
        slots.path[i] = i;
      core_.dumpTreeState(std::string(dump) + "-" + std::to_string(pos) + "-post.bin", slot.lane, context_.kvPages,
                          slot.table, pos, slots);
    }
    entry.committed = pos + keep;
    if (masks && !stopped) {
      // constrained: target[keep - 1] was selected under mask row (its row) + 1
      const uint32_t row = treePath ? treePath->path[keep - 1] : keep - 1;
      entry.pending = budgetAnchor(entry, result.outputTokens, target[keep - 1], masks + uint64_t(row + 1) * maskWordsPerRow());
    } else
      entry.pending = entry.thinkingBudget.nextAnchor(result.outputTokens, entry.generatedTokens,
                                                      stopped ? proposal[keep - 1] : target[keep - 1]);
    if (entry.generatedTokens < entry.maxNewTokens)
      emitTerminal(entry, result);
    telemetry_.draftContextRowsActive += keep;
    if (std::getenv("INKLING_TRACE")) {
      const auto tr3 = AwakeClock::now();
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      std::fprintf(stderr, "%s round %s lookup %.2f ms width %u pos %u keep %u draft %.1f verify %.1f accept+commit %.1f ms, since last %.1f ms\n",
                   core_.usesDFlash() ? "dflash2" : "dspark", treePath ? "tree" : lookupChain ? "lookup" : "chain", lookupMs, width, pos, keep, ms(tr0, tr1), ms(tr1, tr2), ms(tr2, tr3), lastRound_ ? ms(*lastRound_, tr0) : 0.0);
      lastRound_ = tr3;
    }
    return result;
  }

  std::optional<AwakeClock::time_point> lastRound_;
  RuntimeContext context_;
  InklingCore &core_;
  std::vector<Slot> slots_;
  std::map<uint64_t, Request> requests_;
  struct Suspended {
    uint32_t generatedTokens = 0;
    ThinkingBudgetState thinkingBudget;
    std::map<uint32_t, uint32_t> counts;
    std::mt19937_64 rng;
    double acceptEma = 6.0;
    LookupController lookup;
    inkling::InklingStepCosts stepCosts;
  };
  std::map<uint64_t, Suspended> suspended_; // generation state of suspended requests (guarded by mutex_)
  ModelTelemetry telemetry_{};
  bool imageEncoder_ = false;
  // Guards requests_ and slot ownership between the engine thread and the
  // batch worker (entries are stable: std::map nodes).
  std::mutex mutex_;
  std::thread worker_;
  std::function<void()> wake_;        // the running batch's completion notifier (wakes the engine for mask requests)
  std::condition_variable maskCv_;    // a mask arrived or was abandoned (worker-side accepts)
};

} // namespace

std::unique_ptr<RuntimeModel> createInklingRuntime(RuntimeContext context) {
  return std::make_unique<InklingRuntime>(std::move(context));
}

ModelMemoryPlan plannedInklingMemory(const LoadedModel &model, kv::Format format) {
  inkling::InklingCore &core = *model.inkling;
  core.allocateArenas();
  core.fitHeap(format);
  // Metal's allocation size can exceed buffer.length. Measure one real
  // lane and one of the fixed per-slot page tables, using the runtime geometry.
  const auto lane = core.newLane(format, inklingTableEntries(model));
  const auto table = core.allocatePageTable(inklingTableEntries(model), "inkling-kv-table");
  return {.laneStatePlannedAllocatedBytes = InklingCore::laneAllocatedBytes(lane),
          .sharedPrefillPlannedAllocatedBytes = core.arenaBytes(),
          .sharedDecodePlannedAllocatedBytes = core.decodeArenaBytes() + kLanes * table.allocatedBytes()};
}

uint64_t inklingWeightBytes(const inkling::InklingCore &core) noexcept { return core.weightBytes(); }
uint64_t inklingReleasedBytes(const inkling::InklingCore &core) noexcept { return core.releasedBytes(); }

uint64_t inklingStateBytes(const inkling::InklingCore &core, kv::Format format) noexcept {
  return core.laneSnapshotBytes(format);
}

std::string inklingStateGeometry(const inkling::InklingCore &core, kv::Format format) {
  const auto &c = core.config();
  const kv::Layout page{1, c.kvHeads, c.headDim, format};
  const uint64_t ringBytes = core.ringBytes(format);
  const uint64_t ringPageBytes = uint64_t(core.ringPages()) * page.bytesPerLayerPage();
  return "inkling-state v2 bytes " + std::to_string(core.laneSnapshotBytes(format)) + " visits " +
         std::to_string(core.visits()) + " history_rows " + std::to_string(c.taps - 1) + " kv_width " +
         std::to_string(c.kvHeads * c.headDim) + " width " + std::to_string(c.width) + " ring_pages " +
         std::to_string(core.ringPages()) + " ring_layers " +
         std::to_string(ringPageBytes ? ringBytes / ringPageBytes : 0) + " ring_bytes " + std::to_string(ringBytes) +
         " max_rows " + std::to_string(core.maxRows()) + " kv_format " + std::string(kv::formatName(format)) +
         " page_tokens " + std::to_string(kv::kPageTokens) + " trailer " + std::to_string(kInklingTrailerBytes) +
         " label_tail " + std::to_string(kInklingLabelTailBytes);
}

} // namespace justfit::model
