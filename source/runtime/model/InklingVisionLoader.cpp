// Modified for JustFit: product identity and integration.
#include "model/InklingVisionLoader.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <set>

namespace justfit::model {
namespace {

bool isVisionName(std::string_view name) {
  return name.starts_with("model.vision_tower.") || name.starts_with("model.visual.") ||
         name.starts_with("vision_tower.");
}

vision::Plan planOf(const std::vector<InklingVisionTensor> &tensors, const InklingVisionLayout &layout) {
  vision::Plan result{layout.depth, layout.patchSize, 0, {}};
  uint64_t at = kWeightFileAlignment;
  for (const auto &t : tensors) {
    vision::Section s{t.transformers, t.gguf, t.rows, t.columns, t.rows, t.columns};
    s.offset = at;
    at = alignWeightOffset(at + uint64_t(t.rows) * t.columns * kBFloat16Bytes);
    result.sections.push_back(std::move(s));
  }
  result.bytes = at;
  return result;
}

} // namespace

void requireInklingVisionLayout(const InklingVisionLayout &l) {
  if (!l.depth || !l.hiddenSize || !l.heads || !l.headDimension || !l.intermediateSize || !l.patchSize ||
      !l.channels || !l.spatialMerge || !l.positionGridSide || !l.projectionHiddenSize || !l.outputHiddenSize ||
      l.heads * l.headDimension != l.hiddenSize || l.headDimension % 4)
    throw WeightStoreError("Inkling vision layout is inconsistent");
}

std::vector<InklingVisionTensor> inklingVisionTensors(const InklingVisionLayout &l) {
  requireInklingVisionLayout(l);
  std::vector<InklingVisionTensor> out;
  const std::string tf = "model.vision_tower.", hf = "model.visual.";
  const auto add = [&](std::string t, std::string h, std::string g, uint32_t rows, uint32_t columns = 1) {
    out.push_back({tf + std::move(t), hf + std::move(h), std::move(g), rows, columns});
  };
  const uint32_t d = l.hiddenSize;
  add("embeddings.patch_embedding.weight", "backbone.embeddings.patch_embedding.weight", "v.patch_embd.weight", d,
      l.patchDimension());
  add("embeddings.position_embedding.weight", "backbone.embeddings.position_embedding", "v.position_embd.weight",
      l.positionGridSide * l.positionGridSide, d);
  add("embeddings.class_embedding", "backbone.embeddings.class_embedding", "v.class_embd", d);
  add("embeddings.cls_position_embedding", "backbone.embeddings.cls_position_embedding", "v.class_pos_embd", d);
  add("pre_layernorm.weight", "backbone.ln_pre.weight", "v.pre_ln.weight", d);
  add("pre_layernorm.bias", "backbone.ln_pre.bias", "v.pre_ln.bias", d);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const std::string t = "layers." + std::to_string(i) + ".", h = "backbone.layers." + std::to_string(i) + ".",
                      g = "v.blk." + std::to_string(i) + ".";
    const auto pair = [&](const std::string &tn, const std::string &hn, const std::string &gn, uint32_t rows,
                          uint32_t columns) {
      add(t + tn + ".weight", h + hn + ".weight", g + gn + ".weight", rows, columns);
      add(t + tn + ".bias", h + hn + ".bias", g + gn + ".bias", rows);
    };
    pair("layernorm_before", "ln_1", "ln1", d, 1);
    pair("self_attn.q_proj", "self_attn.q_proj", "attn_q", d, d);
    pair("self_attn.k_proj", "self_attn.k_proj", "attn_k", d, d);
    pair("self_attn.v_proj", "self_attn.v_proj", "attn_v", d, d);
    pair("self_attn.out_proj", "self_attn.out_proj", "attn_out", d, d);
    add(t + "lambda_1", h + "ls_1.gamma", g + "ls1.weight", d);
    pair("layernorm_after", "ln_2", "ln2", d, 1);
    pair("mlp.fc1", "mlp.c_fc", "ffn_up", l.intermediateSize, d);
    pair("mlp.fc2", "mlp.c_proj", "ffn_down", d, l.intermediateSize);
    add(t + "lambda_2", h + "ls_2.gamma", g + "ls2.weight", d);
  }
  add("merger.linear_1.weight", "proj_in.weight", "mm.0.weight", l.projectionHiddenSize, l.mergedHiddenSize());
  add("merger.linear_2.weight", "proj_out.weight", "mm.2.weight", l.outputHiddenSize, l.projectionHiddenSize);
  return out;
}

struct InklingVisionLoader::Planned {
  InklingVisionLayout layout;
  InklingVisionNaming naming = InklingVisionNaming::Transformers;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint;
  vision::Plan plan;
  uint64_t sourceBytes = 0;
};

InklingVisionLoader::InklingVisionLoader(const std::filesystem::path &directory, const InklingVisionLayout &layout) {
  auto planned = std::make_shared<Planned>();
  planned->layout = layout;
  const auto tensors = inklingVisionTensors(layout);
  planned->plan = planOf(tensors, layout);
  planned->checkpoint = std::make_unique<SafetensorsCheckpoint>(directory);
  const SafetensorsCheckpoint &checkpoint = *planned->checkpoint;
  // One naming for the whole tower: the first tensor decides, every other
  // must be under the same one.
  if (checkpoint.find(tensors.front().transformers)) planned->naming = InklingVisionNaming::Transformers;
  else if (checkpoint.find(tensors.front().hf)) planned->naming = InklingVisionNaming::Hf;
  else throw WeightStoreError("no Inkling vision tower in " + directory.string() + " (missing " +
                              tensors.front().transformers + " and " + tensors.front().hf + ")");
  const bool hf = planned->naming == InklingVisionNaming::Hf;
  std::set<std::string, std::less<>> used;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &t = tensors[i];
    const std::string &name = hf ? t.hf : t.transformers;
    const std::string &other = hf ? t.transformers : t.hf;
    if (checkpoint.find(other))
      throw WeightStoreError("Inkling vision tower mixes namings: " + name + " and " + other);
    const SourceTensor &tensor = checkpoint.require(name);
    if (tensor.dtype != "BF16")
      throw WeightStoreError("Inkling vision tensor " + name + " is " + tensor.dtype + "; the tower is BF16");
    const std::vector<uint64_t> shape =
        t.columns == 1 ? std::vector<uint64_t>{t.rows} : std::vector<uint64_t>{t.rows, t.columns};
    if (tensor.shape != shape) throw WeightStoreError("Inkling vision tensor shape mismatch: " + name);
    planned->plan.sections[i].inputs.push_back({name, tensor});
    planned->sourceBytes += tensor.bytes;
    used.insert(name);
  }
  for (const std::string &name : checkpoint.names())
    if (isVisionName(name) && !used.contains(name))
      throw WeightStoreError("vision tensor the Inkling tower does not use: " + name);
  planned_ = std::move(planned);
}

InklingVisionLoader::~InklingVisionLoader() = default;
const InklingVisionLayout &InklingVisionLoader::layout() const noexcept { return planned_->layout; }
InklingVisionNaming InklingVisionLoader::naming() const noexcept { return planned_->naming; }
uint64_t InklingVisionLoader::sourceBytes() const noexcept { return planned_->sourceBytes; }
size_t InklingVisionLoader::tensorCount() const noexcept { return planned_->plan.sections.size(); }
const vision::Plan &InklingVisionLoader::plan() const noexcept { return planned_->plan; }

ImagePlan InklingVisionLoader::image() const {
  return {"vision/model.bin", std::string(kVisionMagic), planned_->layout.depth, 0, planned_->plan.bytes,
          [planned = planned_](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
            vision::writeVision(bytes, planned->plan);
            planned->checkpoint->checkUnchanged();
          }};
}

uint64_t inklingVisionImageBytes(const InklingVisionLayout &layout) {
  return planOf(inklingVisionTensors(layout), layout).bytes;
}

std::string fileSha256(const std::filesystem::path &path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw WeightStoreError("cannot open " + path.string());
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  std::vector<uint8_t> buffer(8u << 20);
  for (;;) {
    const ssize_t n = ::read(fd, buffer.data(), buffer.size());
    if (n < 0) {
      ::close(fd);
      throw WeightStoreError("cannot read " + path.string());
    }
    if (n == 0) break;
    CC_SHA256_Update(&context, buffer.data(), CC_LONG(n));
  }
  ::close(fd);
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256_Final(digest.data(), &context);
  std::string hex;
  char two[3];
  for (unsigned char byte : digest) {
    std::snprintf(two, sizeof two, "%02x", byte);
    hex += two;
  }
  return hex;
}

} // namespace justfit::model
