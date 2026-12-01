// Modified for JustFit: product identity and integration.
#include "ModelFactory.hpp"
#include "model/AffineTarget.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionLoader.hpp"
#include "model/InklingVisionLoader.hpp"
#include "model/WeightLayout.hpp"

#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "inkling/InklingCore.hpp"

namespace justfit::model {

void requireCompatibleModel(const LoadedModel &model) {
  if (model.descriptor.inkling) {
    if (!model.descriptor.valid() || !model.inkling)
      throw std::invalid_argument("Inkling model is not loaded");
    return;
  }
  if (!model.descriptor.valid() ||
      model.descriptor.draft != model.draft.layout ||
      !std::visit(
          [&](const auto &target) {
            return model.descriptor.target == TargetLayout{target.layout} &&
                   target.layout.vocabularySize ==
                       model.draft.layout.vocabularySize;
          },
          model.target)) {
    throw std::invalid_argument(
        "target and draft model interfaces are incompatible");
  }
}

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (descriptor.visionSource != VisionSource::Mlx && descriptor.visionSource != VisionSource::Gguf)
    return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

QwenVisionWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                    const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                    const VisionLoader *loader) {
  if (loader) return loadQwenVisionWeights(backend, images, *loader);
  if (descriptor.visionSource == VisionSource::Package)
    return loadQwenVisionWeights(backend, images, root / "vision", descriptor.vision);
  return {};
}

namespace {

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_8Layout &layout,
                         const QwenTargetFiles<Qwen3_8Layout> &files) {
  return loadQwen3_8Weights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_6MoeLayout &layout,
                         const QwenTargetFiles<Qwen3_6MoeLayout> &files) {
  return loadQwen3_6MoeWeights(backend, layout, files);
}

template <class Image> uint64_t imageBytes(const std::vector<Image> &images) {
  uint64_t total = 0;
  for (const Image &image : images) total += image.bytes;
  return total;
}

} // namespace

LoadedModel loadModel(metal::MetalBackend &backend,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  if (result.descriptor.inkling) {
    const auto files = findTargetGgufs(root / "target");
    if (files.size() != 1)
      throw std::invalid_argument("an Inkling model needs one target GGUF file");
    const std::filesystem::path draft = root / "draft";
    result.inkling = std::make_shared<inkling::InklingCore>(
        backend, files.front().string(), inkling::inklingPrefillRows(),
        std::filesystem::exists(draft / "mtp.safetensors") || std::filesystem::exists(draft / "model.safetensors")
            ? draft : std::filesystem::path{},
        result.images.get());
    if (result.descriptor.hasVision()) {
      const InklingVisionLoader loader(root / "vision");
      const uint64_t baseline = backend.memoryStats().allocatedBytes;
      WeightFile file = result.images->load(loader.image());
      for (const auto &section : loader.plan().sections)
        result.inklingVision.push_back(
            file.section(uint64_t(section.rows) * section.columns * kBFloat16Bytes, section.mlx));
      file.finish();
      result.vision.files.push_back(file.record());
      result.vision.actualAllocatedBytes = metal::allocationDelta(baseline, backend.memoryStats().allocatedBytes);
      result.vision.tensors.layout.outputHiddenSize = loader.layout().outputHiddenSize;
    }
    result.manifestFingerprintSha256 = result.descriptor.sourceIdentity;
    requireCompatibleModel(result);
    return result;
  }
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written:
  // the vision tower's and the draft's here, the target's by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  std::optional<DraftCheckpointLoader> draft;
  if (result.descriptor.draftFromCheckpoint())
    draft.emplace(images, root / "draft", result.descriptor.draft);
  result.target = std::visit(
      [&](const auto &layout) -> TargetWeights {
        using Layout = std::remove_cvref_t<decltype(layout)>;
        const std::filesystem::path directory = root / "target";
        switch (result.descriptor.targetSource) {
        case TargetSource::Package:
          return readTarget(backend, layout, PackageTargetFiles<Layout>{images, directory, layout});
        case TargetSource::Mlx: {
          AffineTargetLoader loader(images, directory, layout);
          return readTarget(backend, layout, std::ref(loader));
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), layout);
          return readTarget(backend, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      result.descriptor.target);
  result.draft = loadDFlashDraftWeights(
      backend,
      draft ? DraftFiles(std::ref(*draft))
            : DraftFiles(PackageDraftFiles{images, root / "draft", result.descriptor.draft}),
      result.descriptor.draft);
  result.vision = loadVisionWeights(backend, images, root, result.descriptor, vision.get());

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  requireCompatibleModel(result);
  return result;
}

uint64_t modelWeightBytes(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  uint64_t bytes = 0;
  if (descriptor.inkling) {
    // Repacked planes take the GGUF's bytes; rows pad to 256 and the linear
    // workspaces add a little (InklingCore::loadWeights).
    for (const auto &file : findTargetGgufs(root / "target"))
      bytes += std::filesystem::file_size(file);
    if (std::filesystem::exists(root / "draft" / "mtp.safetensors"))
      bytes += 700ull << 20; // Q8_0 projections, the Markov embedding and the folded head
    if (std::filesystem::exists(root / "draft" / "model.safetensors"))
      bytes += imageBytes(draftCheckpointImages(inkling::kInklingDFlashLayout));
    if (descriptor.hasVision())
      bytes += inklingVisionImageBytes({});
    return bytes + (64ull << 20);
  }
  if (descriptor.targetSource == TargetSource::Gguf) {
    OpenGguf source(findTargetGgufs(root / "target"));
    const GgufFile &file = source.file();
    bytes = std::visit(
        [&](const auto &layout) { return imageBytes(gguf::planImages(file, layout)); },
        descriptor.target);
  } else if (descriptor.targetSource == TargetSource::Mlx) {
    bytes = std::visit([](const auto &layout) { return imageBytes(affineTargetImages(layout)); }, descriptor.target);
  }
  if (descriptor.draftFromCheckpoint()) {
    SafetensorsCheckpoint checkpoint(root / "draft");
    bytes += imageBytes(draftCheckpointImages(descriptor.draft, checkpoint.find(kDraftMaskEmbedding) != nullptr));
  }
  if (descriptor.visionSource == VisionSource::Mlx || descriptor.visionSource == VisionSource::Gguf)
    bytes += visionImageBytes(descriptor.vision);
  for (std::string_view directory : {"target", "draft", "vision"}) {
    if (directory == "vision" && descriptor.visionSource != VisionSource::Package) continue;
    if (directory == "draft" && descriptor.draftFromCheckpoint()) continue;
    if (directory == "target" && descriptor.targetSource != TargetSource::Package) continue;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root / directory)) {
      if (!entry.is_regular_file()) continue;
      const uint64_t size = entry.file_size();
      if (size > std::numeric_limits<uint64_t>::max() - bytes) throw std::overflow_error("model weight size overflows");
      bytes += size;
    }
  }
  if (!bytes) throw std::invalid_argument("the model root holds no weight files");
  return bytes;
}

} // namespace justfit::model
