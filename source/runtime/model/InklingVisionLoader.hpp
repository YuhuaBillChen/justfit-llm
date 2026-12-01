// Modified for JustFit: product identity and integration.
#pragma once

// The Inkling 2 vision tower's weights (inkling2_vision: 23 pre-LN ViT
// blocks with layer scale, a CLS token, a 32x32 learned position grid and a
// 2x2 merger into the text width), bound from a safetensors checkpoint in
// either naming the tower ships under and planned as a vision/model.bin image
// of BF16 sections. Construction reads only the shards' headers.
// Specification: the vision_config of the Inkling 2 Mini MLX checkpoint.

#include "model/VisionPreparation.hpp"
#include "model/WeightImages.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace justfit::model {

class SafetensorsCheckpoint;

struct InklingVisionLayout final {
  uint32_t depth = 23;
  uint32_t hiddenSize = 1024;
  uint32_t heads = 16;
  uint32_t headDimension = 64;
  uint32_t intermediateSize = 4096;
  uint32_t patchSize = 20;
  uint32_t channels = 3;
  uint32_t spatialMerge = 2;
  uint32_t positionGridSide = 32;
  uint32_t projectionHiddenSize = 4096;
  uint32_t outputHiddenSize = 2304;

  [[nodiscard]] uint32_t patchDimension() const noexcept { return channels * patchSize * patchSize; }
  [[nodiscard]] uint32_t mergedHiddenSize() const noexcept { return hiddenSize * spatialMerge * spatialMerge; }
  bool operator==(const InklingVisionLayout &) const = default;
};

// The checkpoint naming a tower was found under.
enum class InklingVisionNaming : uint8_t {
  // mlx-community and transformers: model.vision_tower.*, merger.linear_{1,2}
  Transformers,
  // thinkingmachines/Inkling-2-Mini: model.visual.backbone.*, proj_{in,out}
  Hf,
};

// One tensor of the tower under each name it has, and its shape (rows x
// columns; columns is 1 for a vector).
struct InklingVisionTensor final {
  std::string transformers, hf, gguf;
  uint32_t rows = 0, columns = 1;
};

// Every tensor of the tower, in image order: 8 outside the blocks and 18 per
// block, 422 for the default layout.
[[nodiscard]] std::vector<InklingVisionTensor> inklingVisionTensors(const InklingVisionLayout &layout);

// Throws unless the layout's widths agree with each other.
void requireInklingVisionLayout(const InklingVisionLayout &layout);

class InklingVisionLoader final {
public:
  // Binds every tensor of the tower from the safetensors shards of
  // directory: all under one naming, BF16, of the planned shape, and no
  // vision tensor left over. Text tensors in the same shards are ignored.
  explicit InklingVisionLoader(const std::filesystem::path &directory, const InklingVisionLayout &layout = {});
  ~InklingVisionLoader();
  InklingVisionLoader(const InklingVisionLoader &) = delete;
  InklingVisionLoader &operator=(const InklingVisionLoader &) = delete;

  [[nodiscard]] const InklingVisionLayout &layout() const noexcept;
  [[nodiscard]] InklingVisionNaming naming() const noexcept;
  // Bytes of the bound source tensors (636,512,256 for the default layout).
  [[nodiscard]] uint64_t sourceBytes() const noexcept;
  [[nodiscard]] size_t tensorCount() const noexcept;
  [[nodiscard]] const vision::Plan &plan() const noexcept;
  // The image of vision/model.bin; values are copied only when it is written.
  [[nodiscard]] ImagePlan image() const;

private:
  struct Planned;
  std::shared_ptr<const Planned> planned_;
};

// The bytes of the image a tower of this layout is written into.
[[nodiscard]] uint64_t inklingVisionImageBytes(const InklingVisionLayout &layout);

// Lowercase hex SHA-256 of a whole file, for checking a downloaded shard
// against the digest its repository publishes.
[[nodiscard]] std::string fileSha256(const std::filesystem::path &path);

} // namespace justfit::model
