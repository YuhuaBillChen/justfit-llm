// Modified for JustFit: product identity and integration.
#pragma once

// The Inkling 2 vision tower on the GPU (decision D: its own encoder; the
// Qwen tower in ops/Vision.* is untouched). Laid out as the Qwen encoder:
// f32 residual stream, bf16 rows into MPP GEMMs, bf16 per-head Q/K/V planes,
// flash attention. Encoding is a sequence of pieces a caller appends to its
// own commands, interleaved with other work (begin / step); encode() runs
// them one command each.
// Specification: the vision_config of the Inkling 2 Mini MLX checkpoint.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace justfit::ops {

// INKLING_IMAGE_ENCODER=1: serve Inkling image requests through this encoder
// (engine config inklingImageEncoder). Default off.
[[nodiscard]] bool inklingImageEncoderEnabled() noexcept;

struct InklingVisionLayerWeights final {
  metal::MetalBuffer norm1Weight, norm1Bias;
  metal::MetalBuffer qWeight, qBias, kWeight, kBias, vWeight, vBias, outWeight, outBias;
  metal::MetalBuffer scale1;
  metal::MetalBuffer norm2Weight, norm2Bias;
  metal::MetalBuffer fc1Weight, fc1Bias, fc2Weight, fc2Bias;
  metal::MetalBuffer scale2;
};

struct InklingVisionWeights final {
  metal::MetalBuffer patchEmbedding, positionTable, classEmbedding, classPosition;
  metal::MetalBuffer preNormWeight, preNormBias;
  std::vector<InklingVisionLayerWeights> layers;
  metal::MetalBuffer projectionIn, projectionOut;

  // The tower's BF16 sections in model::inklingVisionTensors order (8
  // outside the blocks, 18 per block).
  [[nodiscard]] static InklingVisionWeights fromSections(const std::vector<metal::MetalBuffer> &sections,
                                                         uint32_t depth);
};

struct InklingVisionGeometry final {
  uint32_t blockRows = 0;    // 40-pixel blocks down: LM token rows
  uint32_t blockCols = 0;
  uint32_t sourceHeight = 0; // pixel extents before padding
  uint32_t sourceWidth = 0;
  [[nodiscard]] uint32_t tokens() const noexcept { return blockRows * blockCols; }
  [[nodiscard]] uint32_t patches() const noexcept { return 4 * tokens(); }
  [[nodiscard]] uint32_t sequence() const noexcept { return patches() + 1; }
};

// Optional copies of intermediate tensors (f32), each sized as noted.
struct InklingVisionDumps final {
  metal::MetalBuffer patchEmbedding; // [patches, 1024], before the position add
  metal::MetalBuffer position;       // [patches, 1024], the resampled table
  metal::MetalBuffer hidden;         // [sequence, 1024], after the last block
};

class InklingVision final {
public:
  static constexpr uint32_t kHidden = 1024, kIntermediate = 4096, kHeads = 16, kHeadDimension = 64;
  static constexpr uint32_t kGrid = 32, kMerged = 4096, kOutput = 2304;

  // Rows a stage runs at a time (normalized rows, qkv rows, the MLP's
  // intermediate, patches, the projector's input and hidden), at most: an
  // encoder whose sequence capacity is smaller uses that, in whole 64-row
  // tiles. Only the residual stream, the Q/K/V planes, the attention output
  // and the rotary tables span the sequence (padded to the 128-key tile).
  static constexpr uint32_t kChunkRows = 2048;
  // Query rows one attention piece covers (64 tiles of 64).
  static constexpr uint32_t kQueryRows = 4096;
  // encode() puts pieces into commands of at most this many FLOP (~0.5 s on
  // M4 Pro); a piece larger than it still runs, alone.
  static constexpr uint64_t kCommandFlops = 3'000'000'000'000ull;
  // The scratch arena an encoder sized for maxTokens image tokens takes:
  // with S = 4 maxTokens + 1, P = S rounded up to 128 and C = min(2048, S
  // rounded up to 64): 12,288 P + 512 S + 22,528 C bytes. 0.434 GiB for
  // 8,190 tokens, 3.0 MB for 6.
  [[nodiscard]] static uint64_t scratchBytes(uint32_t maxTokens) noexcept;

  InklingVision(metal::MetalBackend &backend, InklingVisionWeights weights, uint32_t maxTokens);
  InklingVision(const InklingVision &) = delete;
  InklingVision &operator=(const InklingVision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept { return arena_.sizeBytes(); }
  [[nodiscard]] uint32_t maximumTokens() const noexcept { return maxTokens_; }

  // Encodes one image: pixels are uint8 RGB of blockRows*40 x blockCols*40
  // (beyond the extents anything; the encoder pads with -1), embeddings
  // f32 [tokens, 2304].
  //
  // Stepwise (the scheduler's interface): begin() validates and plans the
  // pieces. It writes the arena from the host (the rotary tables, the Q/K/V
  // planes' padding rows), so no command of an earlier image may still be in
  // flight; no GPU work, no allocation (the arena is the constructor's and
  // every image reuses it).
  // step(graph) appends the next piece's dispatches to the caller's graph,
  // neither submitting nor waiting, and returns whether more remain; the
  // caller may put any number of pieces, and other work, in one command,
  // and must keep pixels, embeddings and this encoder alive until the last
  // piece has completed. The embeddings are byte-identical however the
  // pieces are grouped into commands (the probe checks it). The encoder
  // touches only its arena, its weights, the pixels and the embeddings.
  // nextPieceCost() estimates the next piece in FLOP (0 when none is left).
  // cancel() forgets the plan between pieces (no command of it may be in
  // flight); begin() may follow at once. Pieces: patch chunks, the
  // positions / class / pre-LN, per block (qkv chunks, attention query
  // blocks, MLP chunks), the projector chunks: 16 + 1 + 23 x (16 + 8 + 16) +
  // 4 = 941 for 8,190 tokens.
  void begin(const InklingVisionGeometry &geometry, const metal::MetalBuffer &pixels,
             const metal::MetalBuffer &embeddings, const InklingVisionDumps *dumps = nullptr);
  bool step(metal::CommandGraph &graph);
  [[nodiscard]] uint64_t nextPieceCost() const noexcept { return next_ < pieces_.size() ? pieces_[next_].flops : 0; }
  [[nodiscard]] uint32_t piecesLeft() const noexcept { return uint32_t(pieces_.size() - next_); }
  void cancel() noexcept;
  // begin(), then the pieces in commands of up to kCommandFlops, each
  // submitted and waited for.
  void encode(const InklingVisionGeometry &geometry, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings, const InklingVisionDumps *dumps = nullptr);
  // The rotary tables of the last encode, [sequence, 64] each.
  [[nodiscard]] const float *cosTable() const noexcept;
  [[nodiscard]] const float *sinTable() const noexcept;

private:
  struct Piece {
    const char *stage;
    uint64_t flops;
    std::function<void(metal::CommandGraph &)> record;
  };
  void linear(metal::CommandGraph &g, const metal::MetalBuffer &x, uint32_t xStride, const metal::MetalBuffer &w,
              const metal::MetalBuffer *bias, const metal::MetalBuffer *scale, const metal::MetalBuffer &y,
              uint32_t yStride, uint32_t rows, uint32_t inputs, uint32_t outputs, uint32_t mode);
  void gemm(metal::CommandGraph &g, const char *kernel, const metal::MetalBuffer &x, uint32_t xStride,
            const metal::MetalBuffer &w, const metal::MetalBuffer *bias, const metal::MetalBuffer *scale,
            const metal::MetalBuffer &y, uint32_t yStride, uint32_t rows, uint32_t inputs, uint32_t outputs);
  void norm(metal::CommandGraph &g, const char *kernel, const metal::MetalBuffer &x, const metal::MetalBuffer &w,
            const metal::MetalBuffer &b, const metal::MetalBuffer &y, uint32_t rows);
  void copy(metal::CommandGraph &g, const metal::MetalBuffer &from, const metal::MetalBuffer &to, uint64_t floats);
  [[nodiscard]] metal::MetalBuffer bytes(uint64_t offset, uint64_t size) const;
  [[nodiscard]] metal::MetalBuffer rows(const metal::MetalBuffer &base, uint64_t row, uint64_t count,
                                        uint64_t rowBytes) const;

  metal::MetalBackend &backend_;
  InklingVisionWeights weights_;
  uint32_t maxTokens_;
  metal::MetalBuffer arena_;
  uint64_t sequenceCapacity_ = 0;
  uint32_t chunkRows_ = kChunkRows;
  std::vector<Piece> pieces_;
  size_t next_ = 0;
  bool timing_ = false; // INKLING_VISION_TIMING=1: encode() prints per-stage wall time to stderr
};

} // namespace justfit::ops
