// Parameter layouts of the Inkling 2 kernels (kernels/shared/inkling.metal),
// shared by the host probe and Metal. Activations are f32, row-major.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// GGUF weight formats the Inkling kernels read (ggml type ids).
#define INKLING_FMT_F32 0u
#define INKLING_FMT_Q8_0 8u
#define INKLING_FMT_IQ4_NL 20u

// Most sources one depth mix reads: the block states plus the current state.
#define INKLING_MIX_SOURCES 8u
// Keys one attention block scores at a time (online softmax across blocks).
#define INKLING_ATTENTION_BLOCK 2048u
// Widest input the threadgroup-staged vector linear accepts.
#define INKLING_VEC_MAX_IN 4608u

// Paged KV (engine kv::PageStorage, BFloat16, one layer per visit): a page's
// keys (values) of a layer are [token][kv_heads * head_dim] bf16 at
// extent + layer_offset (+ extent_pages * data_bytes for values) + index * data_bytes.
struct InklingPagedKv {
  uint32_t layer_offset;
  uint32_t extent_pages;
  uint32_t data_bytes;
  uint32_t width; // kv_heads * head_dim
  // TQ4 (scale_bytes != 0): per token and head, 4-bit codes of the
  // sign-flipped, Hadamard-rotated unit vector (head_dim / 8 words, as the
  // Qwen TQ4 codec: kernels/common/tq4_paging.h) and its half norm. A page's
  // keys are [token][head][words] at extent + layer_offset + index * data_bytes,
  // its key norms [token][head] after every page's keys, then values and
  // value norms likewise.
  uint32_t scale_bytes;
};


// y[row, m] = sum_k x[row, k] * w[m, k] (+ y if accumulate). For experts,
// pairs: row r reads x row (r / x_divisor) and the weight slab of expert
// ids[r], each slab expert_stride bytes.
struct InklingLinearParams {
  uint32_t rows;
  uint32_t in_features;
  uint32_t out_features;
  uint32_t format;
  uint32_t x_stride;      // floats between x rows
  uint32_t y_stride;      // floats between y rows
  uint32_t accumulate;
  uint32_t x_divisor;     // expert pairs: experts per token, else 1
  uint64_t expert_stride; // bytes per expert slab, 0 for a plain matrix
};

struct InklingEmbedParams {
  uint32_t rows;
  uint32_t width;
};

struct InklingNormParams {
  uint32_t rows;
  uint32_t width;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
  uint32_t has_weight;
};

// Per (row, head): x *= scale (optional), then rows longer than threshold
// shrink to it; then x *= tau[row] (optional).
struct InklingClipParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t stride; // floats between rows
  float threshold;
  uint32_t has_scale;
  uint32_t has_tau;
};

// Two clips in one dispatch (inkling_clip_pair).
struct InklingClipPairParams {
  InklingClipParams a;
  InklingClipParams b;
};

// Causal short convolution over one batch of tokens with a carried history.
// out = (x + sum_k w[c,k] x[t-3+k] + dynamic) * out_scale
struct InklingConvParams {
  uint32_t rows;
  uint32_t channels;
  uint32_t taps;      // 4
  uint32_t dynamic;   // input-dependent taps per head (full-attention K, V)
  uint32_t dyn_heads;
  uint32_t dyn_stride; // floats between rows of the dynamic taps
  float out_scale;
  // 0: update the history in place. Otherwise write the window (the taps - 1
  // previous inputs, then every row's input) to `window` at this stride per
  // channel and leave the history for inkling_conv_commit (verify rollback).
  uint32_t window_stride;
  // Optional residual: y = conv(x) + res (res_stride != 0), y rows y_stride
  // floats apart (0: channels).
  uint32_t res_stride;
  uint32_t y_stride;
};

// DFlash2 draft-tree verify (Splash 1.7.2's tree verify, on this runtime's
// chain kernels): verify row r holds a tree node; row 0 is the anchor, every
// row's parent row is smaller. Its logical position is start + depth[r]; it
// attends to the context before start and, among the batch's rows, to the
// rows whose bit is set in ancestors[r] (its path from the anchor, itself
// included). Its short convolutions read its ancestors' inputs.
#define INKLING_TREE_MAX_ROWS 16u
struct InklingTreeVerify {
  uint32_t rows;
  uint32_t depth[INKLING_TREE_MAX_ROWS];
  uint32_t ancestors[INKLING_TREE_MAX_ROWS];
  uint32_t parent[INKLING_TREE_MAX_ROWS];
};

// After a tree verify: the accepted path's rows path[0 .. count) (path[0] = 0,
// ascending) move to rows 0 .. count of their tensor (in order, in place).
struct InklingTreePath {
  uint32_t count;
  uint32_t path[INKLING_TREE_MAX_ROWS];
};
struct InklingConvTreeCommitAllParams {
  uint32_t entries;
  uint32_t keep;          // taps - 1
  uint32_t window_stride;
  uint32_t channels[4];
  InklingTreePath path;
};
struct InklingKvGatherParams {
  InklingPagedKv kv;
  uint32_t start;
  uint32_t heads;
  InklingTreePath path;
};
struct InklingRowsGatherParams {
  uint32_t width; // floats a row
  InklingTreePath path;
};
// Diagnostics (INKLING_TREE_DUMP): the raw KV units of rows start +
// rows.path[i], i < rows.count: [i][K, V][head][unit], a unit a TQ4 word (16)
// and its norm (as its 16 bits), or a pair of bf16 values (64).
struct InklingKvDumpParams {
  InklingPagedKv kv;
  uint32_t start;
  uint32_t heads;
  InklingTreePath rows;
};
// Analysis: the raw TQ4 words (16) and norm bits of keys [start, start +
// count) of a visit, out[((i * 2 + values) * heads + head) * 17 + unit].
struct InklingKvRangeDumpParams {
  InklingPagedKv kv;
  uint32_t start;
  uint32_t count;
  uint32_t heads;
};
// The tree commit of one convolution: the history becomes the last taps - 1
// inputs of (history, path rows' inputs).
struct InklingConvTreeCommitParams {
  uint32_t channels;
  uint32_t keep;
  uint32_t window_stride;
  InklingTreePath path;
};

struct InklingConvCommitParams {
  uint32_t channels;
  uint32_t keep;          // taps - 1
  uint32_t window_stride;
  uint32_t rows;          // committed rows of the verified batch
};

// Every convolution history of a lane committed in one dispatch: entry e
// (visit e / 4, kind e % 4) is the buffer at addresses[e], of channels[e % 4]
// channels; per entry inkling_conv_commit.
struct InklingConvCommitAllParams {
  uint32_t entries;
  uint32_t keep;          // taps - 1
  uint32_t window_stride;
  uint32_t rows;          // committed rows of the verified batch
  uint32_t channels[4];
};

// DSpark draft kernels
struct DsparkFuseParams {
  uint32_t rows;
  uint32_t width;
  uint32_t row_stride; // floats between rows of the features ([4][width] per row)
  float eps;
};
struct DsparkHeadNormParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t stride;     // floats between rows
  uint32_t position;   // of row 0
  float theta;
  float eps;
};
struct DsparkMarkovParams {
  uint32_t step;
  uint32_t c_stride;
  uint32_t rank;       // 256
};
struct DsparkArgmaxParams {
  uint32_t vocab;      // unpadded
  uint32_t padded;     // row stride of the logits
  uint32_t row;        // logits row
  uint32_t partials;
  float softcap;
  uint32_t step;       // draft slot written by the final pass
  // > 0: stop the remaining steps once step >= 1 and the product of the
  // proposals' probabilities falls below it (stop state: [0] product, [1] flag)
  float stop_tau;
};

// Depth attention over sources (state offsets in the activation heap, in
// floats; the last is the current state). One output per query column.
struct InklingMixParams {
  uint32_t rows;
  uint32_t width;
  uint32_t sources;
  uint32_t queries;
  uint32_t source_offset[INKLING_MIX_SOURCES];
  uint32_t out_offset;
  float eps;
};

// RMS norm of f32 rows (optional weight) written as bf16 rows of y_stride
// values; rows [rows, storage_rows) are zero (projection plan padding).
struct InklingNormBf16Params {
  uint32_t rows;
  uint32_t storage_rows;
  uint32_t width;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
  uint32_t has_weight;
};

// Loop control on fused inputs: cat = [rms0(x), rms0(m)] as bf16 (norm2),
// then y = x - tanh(f) x + tanh(g) m with g, f columns [0, width) and
// [width, 2 width) of rows gf_stride floats apart (control2).
struct InklingControl2Params {
  uint32_t rows;
  uint32_t width;
  uint32_t x_stride;
  uint32_t m_stride;
  uint32_t y_stride;
  uint32_t gf_stride;
  float eps;
};

// A loop control of a verify or decode step (rows <= 16) in two dispatches
// after inkling_norm2_bf16: inkling_ctrl_down (h = bf16(cat Wdown^T), one
// threadgroup per rank column) and inkling_ctrl_apply (gain|forget of h,
// then inkling_control2's mix; 32 columns per threadgroup).
struct InklingCtrlParams {
  uint32_t rows;
  uint32_t width;
  uint32_t rank;
  uint32_t x_stride;
  uint32_t m_stride;
  uint32_t y_stride;
};

// Up to three loop controls of one verify or decode step (rows <= 16) in
// three dispatches (inkling_ctrlb_norm, _down, _apply). Control j reads x
// and its message from the activation heap at x_off[j] / m_off[j] (rows of
// x_stride / m_stride floats) and writes y at y_off[j]; cat (bf16 [n][rows][2
// width]) and h (bf16 [n][rows][rank]) are its workspaces.
struct InklingCtrlBatchParams {
  uint32_t rows;
  uint32_t width;
  uint32_t rank;
  uint32_t n;
  uint32_t x_off[3];
  uint32_t m_off[3];
  uint32_t y_off[3];
  uint32_t x_stride;
  uint32_t m_stride;
  uint32_t y_stride;
  float eps;
};

// y (bf16, zero rows [rows, storage_rows)) = a * sigmoid(b)
struct InklingGateBf16Params {
  uint32_t rows;
  uint32_t storage_rows;
  uint32_t width;
  uint32_t a_stride;
  uint32_t b_stride;
  uint32_t y_stride;
};

struct InklingControlParams {
  uint32_t rows;
  uint32_t width;
};

struct InklingAttentionParams {
  InklingPagedKv kv;
  uint32_t rows;       // queries in this batch
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t rel_dim;    // 16
  uint32_t extent;     // relative-bias distances
  uint32_t window;     // 0: causal over everything; else keys with distance < window
  uint32_t start;      // position of the first query
  uint32_t q_stride;   // floats between query rows
  uint32_t r_stride;
  uint32_t s_stride;
  uint32_t o_stride;
  float scale;
  uint32_t splits; // split decode: key-range partitions per (row, KV head)
  // DSpark: bit 0 no sink logit, bit 1 non-causal (every row sees keys up
  // to the batch's last position)
  uint32_t flags;
};

struct InklingKvStoreParams {
  InklingPagedKv kv;
  uint32_t values;
  uint32_t rows;
  uint32_t width; // kv_heads * head_dim
  uint32_t start;
  uint32_t src_stride;
  uint32_t nc; // TQ4 stores (INKLING_TQ4_NC): 1 = the norm-corrected scale, 0 = the norm
};

struct InklingRouteParams {
  uint32_t rows;
  uint32_t experts;
  uint32_t top_k;
  float weight_scale;
  uint32_t width; // combine: output width
  uint32_t routes_per_row; // slots per row in ids/weights (top_k, or top_k + 1 for the engine's grouping)
};

// inkling_route_group: the route (routes_per_row = top_k + 1) and grouping
// (moe_group_routes' MoeGroupParams: rows, top_k, tile_rows, experts) of one step.
struct InklingRouteGroupParams {
  InklingRouteParams route;
  uint32_t tile_rows;
};

// f32 rows (stride x_stride, `rows` valid) <-> dense bf16 rows of `width`
// columns; to_bf16 zero-fills rows [rows, storage_rows).
struct InklingCastParams {
  uint32_t rows;
  uint32_t storage_rows;
  uint32_t width;     // columns copied
  uint32_t f32_stride;
  uint32_t bf16_stride;
};

// A projection's bf16 output columns to its f32 targets in the activation
// heap, every target in one dispatch: target t takes columns
// [src[t], src[t] + cols[t]) of each row to heap[dst[t] + row dst_stride[t]];
// start[t] is its first index in the row's concatenated targets (total).
#define INKLING_CAST_TARGETS 8u
struct InklingCastMultiParams {
  uint32_t rows;
  uint32_t targets;
  uint32_t bf16_stride;
  uint32_t total;
  uint32_t src[INKLING_CAST_TARGETS];
  uint32_t cols[INKLING_CAST_TARGETS];
  uint32_t start[INKLING_CAST_TARGETS];
  uint32_t dst[INKLING_CAST_TARGETS];
  uint32_t dst_stride[INKLING_CAST_TARGETS];
};

// The verify K/V tail of an attention visit in one dispatch (TQ4 pages): K
// clipped (inkling_clip without scale or tau), V's heads rms-normed
// (inkling_rmsnorm without weight), both stored (inkling_kv_store_tq4), each
// step in its own kernel's order of operations.
struct InklingKvPairParams {
  InklingKvStoreParams k;
  InklingKvStoreParams v;
  float k_threshold;
  float v_eps;
};

struct InklingSituParams {
  uint32_t rows;
  uint32_t ff;
  float beta;
  float linear_beta;
  uint32_t out_stride; // output row stride (0: ff); padding columns stay zero
};

struct InklingElementParams {
  uint32_t rows;
  uint32_t width;
  uint32_t a_stride;
  uint32_t b_stride;
  uint32_t y_stride;
  float value;
};

// inkling_q_half_nax: rotated f32 query rows to half for the NAX prefill
// attention, [kv head][rows padded to tile_rows][G][128].
struct InklingQHalfParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t q_stride;
  uint32_t tile_rows;
};

// Striped Global PD attention (INKLING_GLB_PD=1, fixed-512 zero-extra-KV):
// wraps InklingAttentionParams with per-stripe page range inside splitPart_.
struct InklingGlbStripeParams {
  InklingAttentionParams base;
  uint32_t stripe_first;
  uint32_t stripe_pages;
  uint32_t total_pages;
  uint32_t pad0;
};
