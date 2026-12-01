// Modified for JustFit: product identity and integration.
#pragma once

// Parameter layouts of the Inkling 2 vision tower kernels
// (kernels/shared/inkling_vision.metal), shared by host and shader.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct InklingVisionPatchParams {
  uint32_t block_rows;    // 40-pixel blocks (LM tokens) down
  uint32_t block_cols;    // and across
  uint32_t source_height; // pixel extents before the -1 padding
  uint32_t source_width;
  float rescale;          // 1/255 as a float
  uint32_t patch_start;   // first patch this dispatch writes (row 0 of its output)
  uint32_t patch_count;
  uint32_t pad;
};
static_assert(sizeof(InklingVisionPatchParams) == 32, "Inkling vision patch parameters are 32 bytes");

// y[r, o] (=, gelu, or += scale[o] *) x[r, :] . w[o, :] (+ bias[o]); the f32 inkv_linear and the bf16
// inkv_gemm_* kernels (which take the epilogue from their name, not mode)
struct InklingVisionLinearParams {
  uint32_t rows;
  uint32_t inputs;
  uint32_t outputs;
  uint32_t x_stride;
  uint32_t y_stride;
  uint32_t mode; // 0 store, 1 exact GELU then store, 2 y += scale * value
  uint32_t has_bias;
  uint32_t pad;
};
static_assert(sizeof(InklingVisionLinearParams) == 32, "Inkling vision linear parameters are 32 bytes");

struct InklingVisionNormParams {
  uint32_t width;
  float eps;
};
static_assert(sizeof(InklingVisionNormParams) == 8, "Inkling vision norm parameters are 8 bytes");

struct InklingVisionPosParams {
  uint32_t block_rows;
  uint32_t block_cols;
  uint32_t grid;  // the learned table's side (32)
  uint32_t width; // hidden
  float scale_y;  // grid / (2 * block_rows)
  float scale_x;  // grid / (2 * block_cols)
  uint32_t pad[2];
};
static_assert(sizeof(InklingVisionPosParams) == 32, "Inkling vision position parameters are 32 bytes");

// One chunk of qkv rows into the per-head planes.
struct InklingVisionQkvParams {
  uint32_t row_start; // sequence row of the chunk's first row
  uint32_t count;     // rows in the chunk
  uint32_t padded;    // plane rows (the sequence padded to 128)
  uint32_t pad;
};
static_assert(sizeof(InklingVisionQkvParams) == 16, "Inkling vision qkv parameters are 16 bytes");

struct InklingVisionFlashParams {
  uint32_t sequence;   // keys (and real queries)
  uint32_t padded;     // plane rows
  float scale;         // 1 / sqrt(64)
  uint32_t first_tile; // first 64-query tile of this dispatch
};
static_assert(sizeof(InklingVisionFlashParams) == 16, "Inkling vision attention parameters are 16 bytes");

struct InklingVisionCopyParams {
  uint32_t count;
  uint32_t pad;
};
static_assert(sizeof(InklingVisionCopyParams) == 8, "Inkling vision copy parameters are 8 bytes");
