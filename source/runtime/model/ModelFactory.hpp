// Modified for JustFit: product identity and integration.
#pragma once

#include "ops/Vision.hpp"
#include "DFlashDraft.hpp"
#include "ModelDescriptor.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "QwenVision.hpp"
#include "ops/PageStorage.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace justfit::ops {
class AneFfn;
} // namespace justfit::ops

namespace justfit::inkling {
class InklingCore;
} // namespace justfit::inkling

namespace justfit::model {

class QwenStateStorage;
class VisionLoader;

using TargetWeights = std::variant<Qwen3_8Weights, Qwen3_6MoeWeights>;

// Allocated weight bytes of an Inkling model (InklingRuntime.cpp).
[[nodiscard]] uint64_t inklingWeightBytes(const inkling::InklingCore &core) noexcept;
[[nodiscard]] uint64_t inklingReleasedBytes(const inkling::InklingCore &core) noexcept;
// One lane's serialized state (StateTrans) and the geometry a disk copy of it
// depends on, for the state slot size and the persistent-cache namespace.
[[nodiscard]] uint64_t inklingStateBytes(const inkling::InklingCore &core, kv::Format format) noexcept;
[[nodiscard]] std::string inklingStateGeometry(const inkling::InklingCore &core, kv::Format format);

struct LoadedModel final {
  ModelDescriptor descriptor;
  // The memory of every image the weights below are views of.
  std::shared_ptr<WeightImages> images;
  TargetWeights target;
  DFlashDraftWeights draft;
  QwenVisionWeights vision;
  std::string manifestFingerprintSha256;
  // An Inkling 2 model runs on its own core instead of the Qwen target,
  // draft and vision weights above, which stay empty.
  std::shared_ptr<inkling::InklingCore> inkling;
  // An Inkling model's vision tower: views of the vision/model.bin
  // component's sections in InklingVisionLoader order, empty without vision.
  std::vector<metal::MetalBuffer> inklingVision;

  [[nodiscard]] const std::string &name() const noexcept {
    return descriptor.name;
  }
  [[nodiscard]] kv::Layout targetKvLayout(kv::Format format) const noexcept {
    auto layout = descriptor.targetKvLayout;
    layout.format = format;
    return layout;
  }
  [[nodiscard]] CompositeStateLayout stateLayout() const noexcept {
    return descriptor.stateLayout;
  }
  [[nodiscard]] uint32_t maximumContextTokens() const noexcept {
    return descriptor.capabilities.maximumContextTokens;
  }
  [[nodiscard]] uint64_t targetActualAllocatedBytes() const noexcept {
    if (inkling)
      return inklingWeightBytes(*inkling);
    return std::visit([](const auto &weights) {
      return weights.actualAllocatedBytes;
    }, target);
  }
  [[nodiscard]] const std::string &targetManifestFingerprint() const noexcept {
    if (inkling)
      return manifestFingerprintSha256;
    return std::visit([](const auto &weights) -> const std::string & {
      return weights.manifestFingerprintSha256;
    }, target);
  }
  [[nodiscard]] std::span<const WeightFileRecord> targetFiles() const noexcept {
    return std::visit([](const auto &weights) ->
                          std::span<const WeightFileRecord> {
      return weights.files;
    }, target);
  }
};

// Model execution resources, which the engine assembles. What a request's
// start allocates is admitted through the state storage.
struct RuntimeContext final {
  metal::MetalBackend &backend;
  const LoadedModel &model;
  kv::PageStorage &kvPages;
  QwenStateStorage &stateStorage;
  const ops::ExecutionPlans &operators;
  // The prefill FFN's Neural Engine split (engine::startAneFfn), if any.
  ops::AneFfn *aneFfn = nullptr;
  metal::AllocationAdmission admitAllocation{};
};

// Validates only the interface between independently defined target and draft
// architectures. Each architecture validates its own tensor and state layout.
void requireCompatibleModel(const LoadedModel &model);

// The bytes of every image the model's weights load into.
[[nodiscard]] uint64_t modelWeightBytes(const std::filesystem::path &root, const ModelDescriptor &descriptor);

// The vision role's upstream source, planned; null for a package's vision
// file or a model without vision.
[[nodiscard]] std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root,
                                                             const ModelDescriptor &descriptor);
// The vision role: written by `loader` when there is one, else read from the
// package's vision file; empty weights for a model without vision.
[[nodiscard]] QwenVisionWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                                  const std::filesystem::path &root,
                                                  const ModelDescriptor &descriptor, const VisionLoader *loader);

// Production loading is selected by the validated descriptor. There
// is one shared engine and DFlash controller; only model execution differs.
[[nodiscard]] LoadedModel
loadModel(metal::MetalBackend &backend,
                 const std::filesystem::path &root,
                 const ModelDescriptor &descriptor);

// The FFN layers of a dense target, which the prefill FFN's Neural Engine
// split (ops::AneFfn) may take; none for another target.
[[nodiscard]] std::vector<ops::SwiGluProjections> aneFfnLayers(const LoadedModel &model);
// Runs `use` on a prefill arena allocated for the call: on the dense FFN's
// buffers of a full chunk and the hidden rows layers alternate between.
void withPrefillArena(
    metal::MetalBackend &backend, const LoadedModel &model, const ops::ExecutionPlans &operators, kv::Format format,
    const std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)> &use);
[[nodiscard]] ModelMemoryPlan
plannedRuntimeMemory(const LoadedModel &model,
                     const ops::ExecutionPlans &operators,
                     kv::Format format);
[[nodiscard]] std::unique_ptr<RuntimeModel>
createRuntime(RuntimeContext context);

} // namespace justfit::model
