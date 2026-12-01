// Private SSD Stage 2/3 for JustFit Inkling.
// An Inkling lane's state at a committed length, in host memory or in one slot
// of the state file. A disk payload is the lane bytes (InklingCore::saveLane
// order) followed by a 64-byte trailer: magic, generation, tokens, bytes and
// the SHA-256 of the lane bytes. A persistent slot's record label is the
// engine's StateLabel followed by the generation and the same SHA-256. A read
// whose trailer, label or recomputed digest disagree is a failed restore,
// which the engine treats as a miss; nothing on the disk path throws.
#pragma once

#include "model/Model.hpp"
#include "model/SlotFile.hpp"
#include "model/StateTransfer.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/sysctl.h>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace justfit::model {

struct InklingStateTrailer final {
  char magic[8];
  uint64_t generation;
  uint32_t tokens;
  uint32_t reserved;
  uint64_t bytes;
  uint8_t sha256[32];
};
static_assert(sizeof(InklingStateTrailer) == 64);

struct InklingLabelTail final {
  uint64_t generation;
  uint8_t sha256[32];
};
static_assert(sizeof(InklingLabelTail) == 40);

inline constexpr uint64_t kInklingTrailerBytes = sizeof(InklingStateTrailer);
inline constexpr uint32_t kInklingLabelTailBytes = sizeof(InklingLabelTail);
inline constexpr char kInklingStateMagic[8] = {'I', 'N', 'K', 'S', 'T', '0', '0', '2'};

using InklingDigest = std::array<uint8_t, 32>;

inline InklingDigest inklingSha256(const std::byte *data, uint64_t bytes) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  while (bytes) {
    const CC_LONG step = CC_LONG(std::min<uint64_t>(bytes, uint64_t{1} << 30));
    CC_SHA256_Update(&context, data, step);
    data += step;
    bytes -= step;
  }
  InklingDigest digest{};
  CC_SHA256_Final(digest.data(), &context);
  return digest;
}

inline unsigned inklingShortDigest(const uint8_t *d) noexcept {
  return (unsigned(d[0]) << 24) | (unsigned(d[1]) << 16) | (unsigned(d[2]) << 8) | unsigned(d[3]);
}

// Generations rise across processes (seeded from the wall clock in microseconds).
inline uint64_t inklingNextGeneration() noexcept {
  static std::atomic<uint64_t> generation{uint64_t(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count())};
  return generation.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Whether any Inkling lane holds a request, and since when none has. Disk
// writes (state and KV) start only after the lanes have stayed idle for
// kInklingIdleHoldOffNs: no write starts during a request, nor in the short
// gaps between back-to-back requests.
struct InklingLaneActivity final {
  std::atomic<uint32_t> busy{0};
  std::atomic<int64_t> idleSinceNs{0};
};
inline constexpr int64_t kInklingIdleHoldOffNs = 2'000'000'000;
inline InklingLaneActivity &inklingLaneActivity() {
  static InklingLaneActivity activity;
  return activity;
}
inline int64_t inklingSteadyNs() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
inline bool inklingLanesBusy() noexcept { return inklingLaneActivity().busy.load(std::memory_order_relaxed) != 0; }
inline bool inklingLanesQuiet() noexcept {
  const auto &a = inklingLaneActivity();
  return a.busy.load(std::memory_order_relaxed) == 0 &&
         inklingSteadyNs() - a.idleSinceNs.load(std::memory_order_relaxed) >= kInklingIdleHoldOffNs;
}
inline void inklingLaneBegin() noexcept { inklingLaneActivity().busy.fetch_add(1, std::memory_order_relaxed); }
inline void inklingLaneEnd() noexcept {
  auto &a = inklingLaneActivity();
  if (a.busy.fetch_sub(1, std::memory_order_relaxed) == 1)
    a.idleSinceNs.store(inklingSteadyNs(), std::memory_order_relaxed);
}

// Write gates (Stage 3): the hourly byte budget shared with write-behind,
// and the free space the volume must keep; and the host-memory states cap.
inline uint64_t inklingEnvBytes(const char *name, uint64_t fallback) {
  const char *value = std::getenv(name);
  return value ? std::strtoull(value, nullptr, 10) : fallback;
}
inline uint64_t inklingHourlyBytes() {
  // The same default as WriteBehind::kHourlyBytes (4 GiB/h) unless the test override is set.
  static const uint64_t bytes = inklingEnvBytes("JUSTFIT_TEST_WRITE_BEHIND_HOURLY_BYTES", uint64_t{4} << 30);
  return bytes;
}
inline uint64_t inklingMinFreeBytes() {
  static const uint64_t bytes = inklingEnvBytes("INKLING_STATE_MIN_FREE_BYTES", uint64_t{20} << 30);
  return bytes;
}
inline uint32_t inklingHostStateCap() {
  // Validated defaults: 6 on 24 GiB machines (M4), 8 above (M6).
  static const uint32_t cap = [] {
    uint64_t memory = 0;
    size_t size = sizeof(memory);
    const bool known = ::sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0;
    return uint32_t(inklingEnvBytes("INKLING_HOST_STATES", known && memory <= (uint64_t{24} << 30) ? 6 : 8));
  }();
  return cap;
}
inline std::atomic<uint32_t> &inklingHostStates() {
  static std::atomic<uint32_t> live{0};
  return live;
}

// What /status reports of Inkling state IO.
struct InklingStateIo;
inline InklingStateIo &inklingStateIo();
struct InklingStateIo final {
  std::atomic<uint64_t> writes{0}, writeFailures{0}, writtenBytes{0};
  std::atomic<uint64_t> reads{0}, readFailures{0}, verifyFailures{0}, readBytes{0};
  std::atomic<uint64_t> adopted{0}, adoptRejected{0};
  // The invariant counters: state writes started, or observed landing, while a lane held a request.
  std::atomic<uint64_t> writesStartedWhileBusy{0}, writesLandedWhileBusy{0};
  // States not written: the hourly budget or the free-space floor said no (once per state each);
  // snapshots refused at the host-memory cap.
  std::atomic<uint64_t> skipHourly{0}, skipLowDisk{0}, hostCapRefusals{0};
  // Host-states cap (trim after snapshot): peaks, overshoot episodes, RAM copies dropped.
  std::atomic<uint64_t> hostStatesPeak{0}, hostStatesPeakAfterTrim{0}, hostCapOvershootEpisodes{0}, hostRamTrimmed{0};
  std::atomic<bool> hostOvershooting{false};
  std::atomic<uint64_t> lastHashMicros{0}, lastWriteMicros{0}, lastReadMicros{0}, lastVerifyMicros{0};
};
inline InklingStateIo &inklingStateIo() {
  static InklingStateIo io;
  return io;
}

namespace detail {
using InklingClock = std::chrono::steady_clock;

class InklingFileOffload final : public StateOffload {
public:
  InklingFileOffload(std::shared_ptr<SlotFile::Operation> operation, std::shared_ptr<const CompositeState> state,
                     std::shared_ptr<const CompositeState> source, std::shared_ptr<InklingStateTrailer> trailer,
                     std::shared_ptr<std::atomic<int64_t>> landed, InklingClock::time_point started, double hashMs)
      : operation_(std::move(operation)), state_(std::move(state)), source_(std::move(source)),
        trailer_(std::move(trailer)), landed_(std::move(landed)), started_(started), hashMs_(hashMs) {}
  ~InklingFileOffload() override { operation_->drain(); }
  bool ready() const noexcept override { return operation_->ready(); }
  bool finish() override {
    const bool ok = operation_->wait();
    const int64_t landed = landed_->load(std::memory_order_relaxed);
    const auto end = landed ? InklingClock::time_point(InklingClock::duration(landed)) : InklingClock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - started_).count();
    auto &io = inklingStateIo();
    if (ok) {
      ++io.writes;
      io.writtenBytes += trailer_->bytes + kInklingTrailerBytes;
      io.lastWriteMicros = uint64_t(ms * 1000.0);
    } else {
      ++io.writeFailures;
    }
    std::fprintf(stderr,
                 "Inkling state write: %s %llu+64 B tokens %u gen %llu sha %08x hash %.1f ms hash+write %.1f ms\n",
                 ok ? "ok" : "FAILED", (unsigned long long)trailer_->bytes, trailer_->tokens,
                 (unsigned long long)trailer_->generation, inklingShortDigest(trailer_->sha256), hashMs_, ms);
    source_.reset();
    return ok;
  }
  const std::shared_ptr<const CompositeState> &state() const noexcept override { return state_; }

private:
  std::shared_ptr<SlotFile::Operation> operation_;
  std::shared_ptr<const CompositeState> state_;
  std::shared_ptr<const CompositeState> source_;
  std::shared_ptr<InklingStateTrailer> trailer_;
  std::shared_ptr<std::atomic<int64_t>> landed_;
  InklingClock::time_point started_;
  double hashMs_;
};
} // namespace detail

class InklingState final : public CompositeState, public std::enable_shared_from_this<InklingState> {
public:
  // In host memory (not wired). Writes wait (offloadDeferred) until the
  // lanes have been idle for the hold-off (inklingLanesQuiet).
  InklingState(uint64_t bytes, uint32_t tokens, std::shared_ptr<SlotFile> file = {})
      : data(bytes), tokens(tokens), bytes_(bytes), file_(std::move(file)), host_(true) {
    const uint64_t live = inklingHostStates().fetch_add(1, std::memory_order_relaxed) + 1;
    auto &peak = inklingStateIo().hostStatesPeak;
    for (uint64_t seen = peak.load(); live > seen && !peak.compare_exchange_weak(seen, live);) {
    }
  }
  ~InklingState() override {
    if (host_)
      inklingHostStates().fetch_sub(1, std::memory_order_relaxed);
  }
  // One slot of the state file.
  InklingState(uint64_t bytes, uint32_t tokens, std::shared_ptr<SlotFile> file, std::shared_ptr<SlotFile::Slot> disk,
               uint64_t generation, InklingDigest digest)
      : tokens(tokens), bytes_(bytes), file_(std::move(file)), disk_(std::move(disk)), generation_(generation),
        digest_(digest) {}

  [[nodiscard]] uint64_t bytes() const noexcept override { return bytes_; }
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return disk_ ? 0 : bytes_; }
  [[nodiscard]] bool canOffload() const noexcept override { return writableNow() && !busy() && gatesAllow(); }
  [[nodiscard]] bool offloadDeferred() const noexcept override { return writableNow() && busy(); }
  [[nodiscard]] std::unique_ptr<StateOffload> offload(std::function<void()> completion) const override;
  [[nodiscard]] std::unique_ptr<StateOffload> persist(std::function<void()> completion) const override {
    return offload(std::move(completion));
  }
  void label(std::vector<std::byte> label) const override {
    if (!disk_ || !file_ || !file_->persistent())
      return;
    InklingLabelTail tail{generation_, {}};
    std::memcpy(tail.sha256, digest_.data(), digest_.size());
    const auto *p = reinterpret_cast<const std::byte *>(&tail);
    label.insert(label.end(), p, p + sizeof(tail));
    file_->label(disk_, std::move(label));
  }
  [[nodiscard]] bool onDisk() const noexcept { return bool(disk_); }
  [[nodiscard]] uint64_t generation() const noexcept { return generation_; }
  [[nodiscard]] const InklingDigest &digest() const noexcept { return digest_; }
  // Reads the payload (the lane bytes, then the trailer) into `destination`.
  [[nodiscard]] std::shared_ptr<SlotFile::Operation> read(std::span<std::byte> destination,
                                                          std::function<void()> completion) const {
    return file_->read(disk_, {destination}, std::move(completion));
  }
  // The disk copy an earlier process recorded; a payload or label of another
  // size is not one of this lane's (std::invalid_argument: left behind).
  static std::shared_ptr<const CompositeState> adopt(const std::shared_ptr<SlotFile> &file, uint64_t laneBytes,
                                                      const SlotRecord &record, uint32_t tokens) {
    if (!file || record.payloadBytes != laneBytes + kInklingTrailerBytes ||
        record.label.size() < kInklingLabelTailBytes) {
      ++inklingStateIo().adoptRejected;
      throw std::invalid_argument("a recorded Inkling state does not match this lane");
    }
    InklingLabelTail tail;
    std::memcpy(&tail, record.label.data() + record.label.size() - sizeof(tail), sizeof(tail));
    InklingDigest digest;
    std::memcpy(digest.data(), tail.sha256, digest.size());
    ++inklingStateIo().adopted;
    return std::make_shared<const InklingState>(laneBytes, tokens, file, file->adopt(record), tail.generation, digest);
  }

  std::vector<std::byte> data;
  uint32_t tokens;

private:
  bool writableNow() const noexcept { return !disk_ && file_ && file_->writable(); }
  static bool busy() noexcept { return !inklingLanesQuiet(); }
  // The hourly budget (bytes written by the cache's files in the last hour, plus this state)
  // and the free-space floor (max of INKLING_STATE_MIN_FREE_BYTES and twice the payload).
  bool gatesAllow() const noexcept {
    const uint64_t payload = bytes_ + kInklingTrailerBytes;
    if (file_->lastHourWrittenBytes() + payload > inklingHourlyBytes()) {
      if (!skippedHourly_.exchange(true))
        ++inklingStateIo().skipHourly;
      return false;
    }
    if (file_->freeBytes() < std::max(inklingMinFreeBytes(), 2 * payload)) {
      if (!skippedDisk_.exchange(true))
        ++inklingStateIo().skipLowDisk;
      return false;
    }
    return true;
  }

  uint64_t bytes_;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<SlotFile::Slot> disk_;
  uint64_t generation_ = 0;
  InklingDigest digest_{};
  bool host_ = false;
  mutable std::atomic<bool> skippedHourly_{false}, skippedDisk_{false};
};

inline std::unique_ptr<StateOffload> InklingState::offload(std::function<void()> completion) const {
  if (!canOffload())
    return {};
  auto slot = file_->acquire();
  if (!slot)
    return {};
  using Clock = detail::InklingClock;
  if (inklingLanesBusy())
    ++inklingStateIo().writesStartedWhileBusy;
  const auto started = Clock::now();
  auto trailer = std::make_shared<InklingStateTrailer>();
  std::memcpy(trailer->magic, kInklingStateMagic, sizeof(trailer->magic));
  trailer->generation = inklingNextGeneration();
  trailer->tokens = tokens;
  trailer->reserved = 0;
  trailer->bytes = bytes_;
  const InklingDigest digest = inklingSha256(data.data(), data.size());
  std::memcpy(trailer->sha256, digest.data(), digest.size());
  const double hashMs = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  inklingStateIo().lastHashMicros = uint64_t(hashMs * 1000.0);
  auto result = std::make_shared<const InklingState>(bytes_, tokens, file_, slot, trailer->generation, digest);
  auto landed = std::make_shared<std::atomic<int64_t>>(0);
  std::vector<std::span<const std::byte>> spans{
      std::span<const std::byte>(data.data(), data.size()),
      std::span<const std::byte>(reinterpret_cast<const std::byte *>(trailer.get()), sizeof(InklingStateTrailer))};
  auto operation = file_->write(std::move(slot), std::move(spans), [landed, completion = std::move(completion)] {
    landed->store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    if (inklingLanesBusy())
      ++inklingStateIo().writesLandedWhileBusy;
    if (completion)
      completion();
  });
  if (!operation)
    return {};
  return std::make_unique<detail::InklingFileOffload>(std::move(operation), std::move(result), shared_from_this(),
                                                      std::move(trailer), std::move(landed), started, hashMs);
}

} // namespace justfit::model
