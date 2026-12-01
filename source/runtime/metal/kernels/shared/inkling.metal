// Inkling 2 (inkling2_loop) reference kernels for the native port's first
// stage: correctness before speed. Activations f32; weights in their GGUF
// formats (F32, Q8_0, IQ4_NL).
#include "metal/abi/Inkling.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/tq4_paging.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

namespace {

constant float kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113};

// The 32 weights of block `block` of weight row `row` (in_features wide).
inline void loadBlock(device const uchar *w, uint format, uint in_features,
                      uint row, uint block, thread float (&out)[32]) {
  if (format == INKLING_FMT_F32) {
    device const float *src =
        (device const float *)w + ulong(row) * in_features + block * 32u;
    for (uint i = 0; i < 32u; ++i)
      out[i] = src[i];
  } else if (format == INKLING_FMT_Q8_0) {
    const ulong blocks = in_features / 32u;
    device const uchar *b = w + (ulong(row) * blocks + block) * 34u;
    const float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2);
    for (uint i = 0; i < 32u; ++i)
      out[i] = d * float(q[i]);
  } else { // IQ4_NL
    const ulong blocks = in_features / 32u;
    device const uchar *b = w + (ulong(row) * blocks + block) * 18u;
    const float d = float(*(device const half *)b);
    device const uchar *q = b + 2;
    for (uint i = 0; i < 16u; ++i) {
      out[i] = d * kIq4nlValues[q[i] & 15u];
      out[i + 16u] = d * kIq4nlValues[q[i] >> 4];
    }
  }
}

} // namespace

// Four simdgroups per threadgroup, one output feature each, for a tile of up
// to eight rows (one row when rows are expert pairs).
kernel void inkling_linear(device const float *x [[buffer(0)]],
                           device const uchar *w [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           device const uint *ids [[buffer(3)]],
                           constant InklingLinearParams &p [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint m = group.x * 4u + simd;
  if (m >= p.out_features)
    return;
  const bool experts = p.expert_stride != 0;
  const uint tile = experts ? 1u : 8u;
  const uint row0 = group.y * tile;
  if (row0 >= p.rows)
    return;
  const uint count = min(tile, p.rows - row0);
  device const uchar *slab = w;
  if (experts)
    slab = w + ulong(ids[row0]) * p.expert_stride;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint blocks = p.in_features / 32u;
  float wb[32];
  for (uint b = lane; b < blocks; b += 32u) {
    loadBlock(slab, p.format, p.in_features, m, b, wb);
    for (uint r = 0; r < count; ++r) {
      const uint xr = (row0 + r) / p.x_divisor;
      device const float *xs = x + ulong(xr) * p.x_stride + b * 32u;
      float s = 0;
      for (uint i = 0; i < 32u; ++i)
        s += wb[i] * xs[i];
      acc[r] += s;
    }
  }
  for (uint r = 0; r < count; ++r) {
    const float total = simd_sum(acc[r]);
    if (lane == 0) {
      device float *dst = y + ulong(row0 + r) * p.y_stride + m;
      *dst = p.accumulate ? *dst + total : total;
    }
  }
}

// Half of block `block` (16 weights, half h) of weight row `row`.
inline void loadHalf(device const uchar *w, uint format, uint in_features,
                     uint row, uint block, uint h, thread float (&out)[16]) {
  if (format == INKLING_FMT_F32) {
    device const float4 *src = (device const float4 *)(
        (device const float *)w + ulong(row) * in_features + block * 32u + h * 16u);
    for (uint i = 0; i < 4u; ++i) {
      const float4 v = src[i];
      out[4 * i] = v.x; out[4 * i + 1] = v.y; out[4 * i + 2] = v.z; out[4 * i + 3] = v.w;
    }
  } else if (format == INKLING_FMT_Q8_0) {
    device const uchar *b = w + (ulong(row) * (in_features / 32u) + block) * 34u;
    const float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2) + h * 16u;
    for (uint i = 0; i < 16u; ++i)
      out[i] = d * float(q[i]);
  } else { // IQ4_NL: elements 0..15 are low nibbles, 16..31 high nibbles
    device const uchar *b = w + (ulong(row) * (in_features / 32u) + block) * 18u;
    const float d = float(*(device const half *)b);
    device const uchar *q = b + 2;
    if (h == 0)
      for (uint i = 0; i < 16u; ++i)
        out[i] = d * kIq4nlValues[q[i] & 15u];
    else
      for (uint i = 0; i < 16u; ++i)
        out[i] = d * kIq4nlValues[q[i] >> 4];
  }
}

// One x row per threadgroup row (decode and expert pairs). Each simdgroup
// computes four output features; lane pairs split a block, x stays in
// registers across the four rows. Two simdgroups per threadgroup.
kernel void inkling_linear_vec(device const float *x [[buffer(0)]],
                               device const uchar *w [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               device const uint *ids [[buffer(3)]],
                               constant InklingLinearParams &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y;
  if (row >= p.rows)
    return;
  const uint m0 = (group.x * 2u + simd) * 4u;
  if (m0 >= p.out_features)
    return;
  device const float *xr = x + ulong(row / p.x_divisor) * p.x_stride;
  device const uchar *slab = p.expert_stride ? w + ulong(ids[row]) * p.expert_stride : w;
  const uint blocks = p.in_features / 32u;
  const uint h = lane & 1u;
  float acc[4] = {0, 0, 0, 0};
  float wv[16];
  for (uint b = lane >> 1; b < blocks; b += 16u) {
    float xv[16];
    device const float4 *x4 = (device const float4 *)(xr + b * 32u + h * 16u);
    for (uint i = 0; i < 4u; ++i) {
      const float4 v = x4[i];
      xv[4 * i] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
    }
    for (uint r = 0; r < 4u; ++r) {
      const uint m = m0 + r;
      if (m >= p.out_features)
        break;
      loadHalf(slab, p.format, p.in_features, m, b, h, wv);
      float s = 0;
      for (uint i = 0; i < 16u; ++i)
        s += wv[i] * xv[i];
      acc[r] += s;
    }
  }
  for (uint r = 0; r < 4u; ++r) {
    const uint m = m0 + r;
    const float total = simd_sum(acc[r]);
    if (lane == 0 && m < p.out_features) {
      device float *dst = y + ulong(row) * p.y_stride + m;
      *dst = p.accumulate ? *dst + total : total;
    }
  }
}

// inkling_linear_vec, skipped when the DSpark stop flag gate[1] is set (dense rows only).
kernel void inkling_linear_vec_gated(device const float *x [[buffer(0)]],
                               device const uchar *w [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               device const uint *gate [[buffer(3)]],
                               constant InklingLinearParams &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y;
  if (row >= p.rows || gate[1])
    return;
  const uint m0 = (group.x * 2u + simd) * 4u;
  if (m0 >= p.out_features)
    return;
  device const float *xr = x + ulong(row / p.x_divisor) * p.x_stride;
  device const uchar *slab = p.expert_stride ? w : w;
  const uint blocks = p.in_features / 32u;
  const uint h = lane & 1u;
  float acc[4] = {0, 0, 0, 0};
  float wv[16];
  for (uint b = lane >> 1; b < blocks; b += 16u) {
    float xv[16];
    device const float4 *x4 = (device const float4 *)(xr + b * 32u + h * 16u);
    for (uint i = 0; i < 4u; ++i) {
      const float4 v = x4[i];
      xv[4 * i] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
    }
    for (uint r = 0; r < 4u; ++r) {
      const uint m = m0 + r;
      if (m >= p.out_features)
        break;
      loadHalf(slab, p.format, p.in_features, m, b, h, wv);
      float s = 0;
      for (uint i = 0; i < 16u; ++i)
        s += wv[i] * xv[i];
      acc[r] += s;
    }
  }
  for (uint r = 0; r < 4u; ++r) {
    const uint m = m0 + r;
    const float total = simd_sum(acc[r]);
    if (lane == 0 && m < p.out_features) {
      device float *dst = y + ulong(row) * p.y_stride + m;
      *dst = p.accumulate ? *dst + total : total;
    }
  }
}

// One thread per output value of a Q8_0 embedding row gather.
kernel void inkling_embed_q8(device const uint *tokens [[buffer(0)]],
                             device const uchar *w [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant InklingEmbedParams &p [[buffer(3)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  const ulong blocks = p.width / 32u;
  device const uchar *b =
      w + (ulong(tokens[row]) * blocks + col / 32u) * 34u;
  const float d = float(*(device const half *)b);
  y[index] = d * float(((device const char *)(b + 2))[col % 32u]);
}

// One threadgroup (256 threads) per row.
kernel void inkling_rmsnorm(device const float *x [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant InklingNormParams &p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[8];
  device const float *xs = x + ulong(row) * p.x_stride;
  float s = 0;
  for (uint i = tid; i < p.width; i += 256u)
    s += xs[i] * xs[i];
  s = simd_sum(s);
  if (lane == 0)
    partial[simd] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < 8u; ++i)
    total += partial[i];
  const float inv = rsqrt(total / float(p.width) + p.eps);
  device float *ys = y + ulong(row) * p.y_stride;
  for (uint i = tid; i < p.width; i += 256u)
    ys[i] = xs[i] * inv * (p.has_weight ? weight[i] : 1.0f);
}

// One simdgroup per (row, head).
kernel void inkling_clip(device float *x [[buffer(0)]],
                         device const float *scale [[buffer(1)]],
                         device const float *tau [[buffer(2)]],
                         constant InklingClipParams &p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = group * 4u + simd;
  if (unit >= p.rows * p.heads)
    return;
  const uint row = unit / p.heads, head = unit % p.heads;
  device float *v = x + ulong(row) * p.stride + head * p.head_dim;
  float s = 0;
  for (uint i = lane; i < p.head_dim; i += 32u) {
    float value = v[i];
    if (p.has_scale)
      value *= scale[head * p.head_dim + i];
    v[i] = value;
    s += value * value;
  }
  s = simd_sum(s);
  const float norm = sqrt(s) + 1e-6f;
  const float factor = clamp(p.threshold / norm, 0.0f, 1.0f) *
                       (p.has_tau ? tau[row] : 1.0f);
  for (uint i = lane; i < p.head_dim; i += 32u)
    v[i] *= factor;
}

// Two inkling_clip dispatches in one (q and r of a visit): units
// [0, a.rows a.heads) clip x0 by a, the rest x1 by b; per unit inkling_clip.
static inline void inklingClipUnit(device float *x, device const float *scale, device const float *tau,
                                   constant InklingClipParams &p, uint unit, uint lane) {
  const uint row = unit / p.heads, head = unit % p.heads;
  device float *v = x + ulong(row) * p.stride + head * p.head_dim;
  float s = 0;
  for (uint i = lane; i < p.head_dim; i += 32u) {
    float value = v[i];
    if (p.has_scale)
      value *= scale[head * p.head_dim + i];
    v[i] = value;
    s += value * value;
  }
  s = simd_sum(s);
  const float norm = sqrt(s) + 1e-6f;
  const float factor = clamp(p.threshold / norm, 0.0f, 1.0f) *
                       (p.has_tau ? tau[row] : 1.0f);
  for (uint i = lane; i < p.head_dim; i += 32u)
    v[i] *= factor;
}
kernel void inkling_clip_pair(device float *x0 [[buffer(0)]], device const float *scale0 [[buffer(1)]],
                              device float *x1 [[buffer(2)]], device const float *scale1 [[buffer(3)]],
                              device const float *tau [[buffer(4)]], constant InklingClipPairParams &p [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = group * 4u + simd, a = p.a.rows * p.a.heads;
  if (unit < a)
    inklingClipUnit(x0, scale0, tau, p.a, unit, lane);
  else if (unit - a < p.b.rows * p.b.heads)
    inklingClipUnit(x1, scale1, tau, p.b, unit - a, lane);
}

// The bodies of the short convolution kernels, one channel (or one (channel,
// row)) each, shared by the single kernels and the K/V pair kernels (one
// dispatch for a visit's two convolutions of one shape: the same arithmetic per
// channel, bit-identical).
//
// Prefill form of inkling_conv: one thread per (channel, row). The conv reads
// inputs only (no recurrence), so rows are independent: input j < 0 comes from
// the history. Same accumulation order as inkling_conv (bit-identical); the
// history update is inkling_conv_history, after every row has read it.
static inline void inklingConvRow(device const float *x, device const float *weight, device const float *dynamic_taps,
                                  device float *history, device float *y, device const float *res,
                                  constant InklingConvParams &p, uint c, uint t) {
  const uint keep = p.taps - 1u;
  // input at row j (j < 0: history slot keep + j)
  const auto in = [&](int j) {
    return j >= 0 ? x[ulong(j) * p.channels + c] : history[c * keep + uint(int(keep) + j)];
  };
  const float current = x[ulong(t) * p.channels + c];
  float acc = weight[c * p.taps + keep] * current;
  for (uint k = 0; k < keep; ++k)
    acc += weight[c * p.taps + k] * in(int(t) - int(keep) + int(k));
  if (p.dynamic) {
    const uint head = c / (p.channels / p.dyn_heads);
    device const float *taps = dynamic_taps + ulong(t) * p.dyn_stride + head * p.taps;
    acc += taps[0] * current;
    for (uint lag = 1; lag < p.taps; ++lag)
      acc += taps[lag] * in(int(t) - int(lag));
  }
  const float out = (current + acc) * p.out_scale;
  y[ulong(t) * (p.y_stride ? p.y_stride : p.channels) + c] = p.res_stride ? out + res[ulong(t) * p.res_stride + c] : out;
  if (p.window_stride) {
    device float *window = history + ulong(p.channels) * keep + ulong(c) * p.window_stride;
    window[keep + t] = current;
    if (t < keep)
      window[t] = history[c * keep + t];
  }
}
// After the rows form (no window): the history becomes the last taps - 1
// inputs, one thread per channel.
static inline void inklingConvHistory(device const float *x, device float *history, constant InklingConvParams &p,
                                      uint c) {
  const uint keep = p.taps - 1u;
  for (uint i = 0; i < keep; ++i) {
    const int j = int(p.rows) - int(keep) + int(i);
    history[c * keep + i] = j >= 0 ? x[ulong(j) * p.channels + c] : history[c * keep + uint(int(keep) + j)];
  }
}
// One thread per channel walks the batch in order, carrying the history.
// history: [channels][taps - 1], oldest first.
static inline void inklingConvSeq(device const float *x, device const float *weight, device const float *dynamic_taps,
                                  device float *history, device float *y, device const float *res,
                                  constant InklingConvParams &p, uint c) {
  float past[8];
  const uint keep = p.taps - 1u;
  for (uint i = 0; i < keep; ++i)
    past[i] = history[c * keep + i];
  device float *window = p.window_stride ? history + ulong(p.channels) * keep + ulong(c) * p.window_stride : nullptr;
  if (window)
    for (uint i = 0; i < keep; ++i)
      window[i] = past[i];
  const uint head = p.dynamic ? c / (p.channels / p.dyn_heads) : 0u;
  for (uint t = 0; t < p.rows; ++t) {
    const float current = x[ulong(t) * p.channels + c];
    // window[k] = input at t - (taps - 1) + k; window[taps - 1] = current
    float acc = weight[c * p.taps + keep] * current;
    for (uint k = 0; k < keep; ++k)
      acc += weight[c * p.taps + k] * past[k];
    if (p.dynamic) {
      device const float *taps =
          dynamic_taps + ulong(t) * p.dyn_stride + head * p.taps;
      acc += taps[0] * current; // lag 0
      for (uint lag = 1; lag < p.taps; ++lag)
        acc += taps[lag] * past[keep - lag];
    }
    const float out = (current + acc) * p.out_scale;
    y[ulong(t) * (p.y_stride ? p.y_stride : p.channels) + c] = p.res_stride ? out + res[ulong(t) * p.res_stride + c] : out;
    if (window)
      window[keep + t] = current;
    for (uint k = 0; k + 1 < keep; ++k)
      past[k] = past[k + 1];
    if (keep)
      past[keep - 1u] = current;
  }
  if (!window)
    for (uint i = 0; i < keep; ++i)
      history[c * keep + i] = past[i];
}

kernel void inkling_conv_rows(device const float *x [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device const float *dynamic_taps [[buffer(2)]],
                              device float *history [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              device const float *res [[buffer(5)]],
                              constant InklingConvParams &p [[buffer(6)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.channels || gid.y >= p.rows)
    return;
  inklingConvRow(x, weight, dynamic_taps, history, y, res, p, gid.x, gid.y);
}
kernel void inkling_conv_history(device const float *x [[buffer(0)]],
                                 device float *history [[buffer(1)]],
                                 constant InklingConvParams &p [[buffer(2)]],
                                 uint c [[thread_position_in_grid]]) {
  if (c >= p.channels)
    return;
  inklingConvHistory(x, history, p, c);
}
kernel void inkling_conv(device const float *x [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device const float *dynamic_taps [[buffer(2)]],
                         device float *history [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         device const float *res [[buffer(5)]],
                         constant InklingConvParams &p [[buffer(6)]],
                         uint c [[thread_position_in_grid]]) {
  if (c >= p.channels)
    return;
  inklingConvSeq(x, weight, dynamic_taps, history, y, res, p, c);
}

// A visit's K and V convolutions (same channels, taps, dynamic heads, scale
// and window; no residual) in one dispatch: threads [0, channels) run K's,
// [channels, 2 channels) V's, each exactly as the single kernel (Splash 1.7.2
// short_convolution_pair, for this runtime's layout).
kernel void inkling_conv_pair(device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]],
                              device const float *weight0 [[buffer(2)]], device const float *weight1 [[buffer(3)]],
                              device const float *dyn0 [[buffer(4)]], device const float *dyn1 [[buffer(5)]],
                              device float *history0 [[buffer(6)]], device float *history1 [[buffer(7)]],
                              device float *y0 [[buffer(8)]], device float *y1 [[buffer(9)]],
                              constant InklingConvParams &p [[buffer(10)]],
                              uint c [[thread_position_in_grid]]) {
  if (c < p.channels)
    inklingConvSeq(x0, weight0, dyn0, history0, y0, nullptr, p, c);
  else if (c < 2u * p.channels)
    inklingConvSeq(x1, weight1, dyn1, history1, y1, nullptr, p, c - p.channels);
}
kernel void inkling_conv_rows_pair(device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]],
                                   device const float *weight0 [[buffer(2)]], device const float *weight1 [[buffer(3)]],
                                   device const float *dyn0 [[buffer(4)]], device const float *dyn1 [[buffer(5)]],
                                   device float *history0 [[buffer(6)]], device float *history1 [[buffer(7)]],
                                   device float *y0 [[buffer(8)]], device float *y1 [[buffer(9)]],
                                   constant InklingConvParams &p [[buffer(10)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.y >= p.rows)
    return;
  if (gid.x < p.channels)
    inklingConvRow(x0, weight0, dyn0, history0, y0, nullptr, p, gid.x, gid.y);
  else if (gid.x < 2u * p.channels)
    inklingConvRow(x1, weight1, dyn1, history1, y1, nullptr, p, gid.x - p.channels, gid.y);
}
kernel void inkling_conv_history_pair(device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]],
                                      device float *history0 [[buffer(2)]], device float *history1 [[buffer(3)]],
                                      constant InklingConvParams &p [[buffer(4)]],
                                      uint c [[thread_position_in_grid]]) {
  if (c < p.channels)
    inklingConvHistory(x0, history0, p, c);
  else if (c < 2u * p.channels)
    inklingConvHistory(x1, history1, p, c - p.channels);
}

// A draft tree's verify rows (InklingTreeVerify): inklingConvSeq where a
// row's earlier inputs are its ancestors' (lag l: the row l steps up its path,
// or the history past the anchor). A chain (parent r - 1) is inklingConvSeq's
// arithmetic. The window keeps every row's input in row order.
// One row t of a tree's convolution (inklingConvTree's row loop body, unchanged).
static inline void inklingConvTreeRow(device const float *x, device const float *weight, device const float *dynamic_taps,
                                      device float *history, device float *y, device const float *res,
                                      constant InklingConvParams &p, device const InklingTreeVerify *tree, uint c, uint t,
                                      uint keep, uint head, device float *window) {
  const float current = x[ulong(t) * p.channels + c];
  // past[k] = input at lag keep - k
  float past[8];
  uint row = t;
  const uint d = tree->depth[t];
  for (uint lag = 1; lag <= keep; ++lag) {
    if (lag <= d) {
      row = tree->parent[row];
      past[keep - lag] = x[ulong(row) * p.channels + c];
    } else {
      past[keep - lag] = history[c * keep + keep - (lag - d)];
    }
  }
  float acc = weight[c * p.taps + keep] * current;
  for (uint k = 0; k < keep; ++k)
    acc += weight[c * p.taps + k] * past[k];
  if (p.dynamic) {
    device const float *taps = dynamic_taps + ulong(t) * p.dyn_stride + head * p.taps;
    acc += taps[0] * current; // lag 0
    for (uint lag = 1; lag < p.taps; ++lag)
      acc += taps[lag] * past[keep - lag];
  }
  const float out = (current + acc) * p.out_scale;
  y[ulong(t) * (p.y_stride ? p.y_stride : p.channels) + c] = p.res_stride ? out + res[ulong(t) * p.res_stride + c] : out;
  window[keep + t] = current;
}
static inline void inklingConvTree(device const float *x, device const float *weight, device const float *dynamic_taps,
                                   device float *history, device float *y, device const float *res,
                                   constant InklingConvParams &p, device const InklingTreeVerify *tree, uint c) {
  const uint keep = p.taps - 1u;
  device float *window = history + ulong(p.channels) * keep + ulong(c) * p.window_stride;
  for (uint i = 0; i < keep; ++i)
    window[i] = history[c * keep + i];
  const uint head = p.dynamic ? c / (p.channels / p.dyn_heads) : 0u;
  for (uint t = 0; t < p.rows; ++t)
    inklingConvTreeRow(x, weight, dynamic_taps, history, y, res, p, tree, c, t, keep, head, window);
}
// INKLING_CONV_TREE_ROWS=1: one thread a (channel, row), the same row arithmetic (inklingConvTreeRow).
kernel void inkling_conv_tree_rows(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                                   device const float *dynamic_taps [[buffer(2)]], device float *history [[buffer(3)]],
                                   device float *y [[buffer(4)]], device const float *res [[buffer(5)]],
                                   device const InklingTreeVerify *tree [[buffer(6)]],
                                   constant InklingConvParams &p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, t = gid.y;
  if (c >= p.channels || t >= p.rows)
    return;
  const uint keep = p.taps - 1u;
  device float *window = history + ulong(p.channels) * keep + ulong(c) * p.window_stride;
  if (t == 0u)
    for (uint i = 0; i < keep; ++i)
      window[i] = history[c * keep + i];
  const uint head = p.dynamic ? c / (p.channels / p.dyn_heads) : 0u;
  inklingConvTreeRow(x, weight, dynamic_taps, history, y, res, p, tree, c, t, keep, head, window);
}
kernel void inkling_conv_tree(device const float *x [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device const float *dynamic_taps [[buffer(2)]],
                              device float *history [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              device const float *res [[buffer(5)]],
                              device const InklingTreeVerify *tree [[buffer(6)]],
                              constant InklingConvParams &p [[buffer(7)]], // CommandGraph binds params after the buffers
                              uint c [[thread_position_in_grid]]) {
  if (c >= p.channels)
    return;
  inklingConvTree(x, weight, dynamic_taps, history, y, res, p, tree, c);
}
// After a tree verify: the history becomes the last keep inputs of (history,
// the accepted path's rows); the window holds the history copy and every
// row's input (inkling_conv_tree).
kernel void inkling_conv_commit_tree(device float *history [[buffer(0)]],
                                     constant InklingConvTreeCommitParams &p [[buffer(1)]],
                                     uint index [[thread_position_in_grid]]) {
  if (index >= p.channels * p.keep)
    return;
  const uint c = index / p.keep, i = index % p.keep;
  device const float *window = history + ulong(p.channels) * p.keep + ulong(c) * p.window_stride;
  // sequence s: s < keep the old history, then path row s - keep
  const uint s = p.path.count + i;
  history[c * p.keep + i] = s < p.keep ? window[s] : window[p.keep + p.path.path[s - p.keep]];
}
// inkling_conv_commit_tree over every history of a lane: grid (channels * keep, entries); the same copies.
kernel void inkling_conv_commit_tree_all(device const ulong *addresses [[buffer(0)]],
                                         constant InklingConvTreeCommitAllParams &p [[buffer(1)]],
                                         uint2 gid [[thread_position_in_grid]]) {
  const uint e = gid.y;
  if (e >= p.entries)
    return;
  const uint channels = p.channels[e % 4u];
  if (gid.x >= channels * p.keep)
    return;
  device float *history = reinterpret_cast<device float *>(addresses[e]);
  const uint c = gid.x / p.keep, i = gid.x % p.keep;
  device const float *window = history + ulong(channels) * p.keep + ulong(c) * p.window_stride;
  const uint s = p.path.count + i;
  history[c * p.keep + i] = s < p.keep ? window[s] : window[p.keep + p.path.path[s - p.keep]];
}
// After a verify: the history becomes the last `keep` inputs of the first
// `rows` rows (window[rows .. rows + keep)).
kernel void inkling_conv_commit(device float *history [[buffer(0)]],
                                constant InklingConvCommitParams &p [[buffer(1)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.channels * p.keep)
    return;
  const uint c = index / p.keep, i = index % p.keep;
  device const float *window = history + ulong(p.channels) * p.keep + ulong(c) * p.window_stride;
  history[c * p.keep + i] = window[p.rows + i];
}

// inkling_mix as it was (one reduction per source and query): INKLING_MIX_REF=1.
kernel void inkling_mix_ref(device float *heap [[buffer(0)]],
                        device const float *query [[buffer(1)]],
                        constant InklingMixParams &p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[8];
  threadgroup float inv[INKLING_MIX_SOURCES];
  threadgroup float score[INKLING_MIX_SOURCES * 4];
  for (uint s = 0; s < p.sources; ++s) {
    device const float *src = heap + p.source_offset[s] + ulong(row) * p.width;
    float acc = 0;
    for (uint i = tid; i < p.width; i += 256u)
      acc += src[i] * src[i];
    acc = simd_sum(acc);
    if (lane == 0)
      partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float total = 0;
      for (uint i = 0; i < 8u; ++i)
        total += partial[i];
      inv[s] = rsqrt(total / float(p.width) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint q = 0; q < p.queries; ++q) {
    for (uint s = 0; s < p.sources; ++s) {
      device const float *src =
          heap + p.source_offset[s] + ulong(row) * p.width;
      float acc = 0;
      for (uint i = tid; i < p.width; i += 256u)
        acc += src[i] * query[q * p.width + i];
      acc = simd_sum(acc);
      if (lane == 0)
        partial[simd] = acc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float total = 0;
        for (uint i = 0; i < 8u; ++i)
          total += partial[i];
        score[q * INKLING_MIX_SOURCES + s] =
            total * inv[s] * rsqrt(float(p.width));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid == 0) {
    for (uint q = 0; q < p.queries; ++q) {
      float m = -INFINITY;
      for (uint s = 0; s < p.sources; ++s)
        m = max(m, score[q * INKLING_MIX_SOURCES + s]);
      float sum = 0;
      for (uint s = 0; s < p.sources; ++s) {
        const float e = exp(score[q * INKLING_MIX_SOURCES + s] - m);
        score[q * INKLING_MIX_SOURCES + s] = e;
        sum += e;
      }
      for (uint s = 0; s < p.sources; ++s)
        score[q * INKLING_MIX_SOURCES + s] /= sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < p.queries; ++q) {
    device float *out =
        heap + p.out_offset + (ulong(row) * p.queries + q) * p.width;
    for (uint i = tid; i < p.width; i += 256u) {
      float acc = 0;
      for (uint s = 0; s < p.sources; ++s)
        acc += score[q * INKLING_MIX_SOURCES + s] * inv[s] *
               heap[p.source_offset[s] + ulong(row) * p.width + i];
      out[i] = acc;
    }
  }
}

// inkling_conv_commit over every history of a lane (InklingConvCommitAllParams):
// grid (channels * keep, entries).
kernel void inkling_conv_commit_all(device const ulong *addresses [[buffer(0)]],
                                    constant InklingConvCommitAllParams &p [[buffer(1)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint e = gid.y;
  if (e >= p.entries)
    return;
  const uint channels = p.channels[e % 4u];
  if (gid.x >= channels * p.keep)
    return;
  device float *history = reinterpret_cast<device float *>(addresses[e]);
  const uint c = gid.x / p.keep, i = gid.x % p.keep;
  device const float *window = history + ulong(channels) * p.keep + ulong(c) * p.window_stride;
  history[c * p.keep + i] = window[p.rows + i];
}

// One threadgroup (256 threads) per row: rms-normalize each source, score it
// against each query column, softmax over the sources, mix.
// out: [rows][queries][width] at heap + out_offset.
kernel void inkling_mix(device float *heap [[buffer(0)]],
                        device const float *query [[buffer(1)]],
                        constant InklingMixParams &p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float inv[INKLING_MIX_SOURCES];
  threadgroup float score[INKLING_MIX_SOURCES * 4];
  // Every source's sum of squares and query dot in one pass: each thread's
  // sums run over the same elements in the same order as one reduction per
  // (source, query) would, then each is reduced over the simdgroups in order.
  threadgroup float partial[32][INKLING_MIX_SOURCES * 5];
  {
    float sq[INKLING_MIX_SOURCES], dot[4][INKLING_MIX_SOURCES];
    for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
      sq[s] = 0;
      for (uint q = 0; q < 4u; ++q)
        dot[q][s] = 0;
    }
    for (uint i = tid; i < p.width; i += 1024u) {
      float qv[4];
      for (uint q = 0; q < 4u; ++q)
        qv[q] = q < p.queries ? query[q * p.width + i] : 0.0f;
      for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
        if (s >= p.sources)
          break;
        const float x = heap[p.source_offset[s] + ulong(row) * p.width + i];
        sq[s] += x * x;
        for (uint q = 0; q < 4u; ++q)
          if (q < p.queries)
            dot[q][s] += x * qv[q];
      }
    }
    for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
      if (s >= p.sources)
        break;
      const float a = simd_sum(sq[s]);
      if (lane == 0)
        partial[simd][s] = a;
      for (uint q = 0; q < 4u; ++q)
        if (q < p.queries) {
          const float b = simd_sum(dot[q][s]);
          if (lane == 0)
            partial[simd][INKLING_MIX_SOURCES * (1 + q) + s] = b;
        }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.sources) {
    const uint s = tid;
    float total = 0;
    for (uint i = 0; i < 32u; ++i)
      total += partial[i][s];
    const float is = rsqrt(total / float(p.width) + p.eps);
    inv[s] = is;
    for (uint q = 0; q < p.queries; ++q) {
      float t = 0;
      for (uint i = 0; i < 32u; ++i)
        t += partial[i][INKLING_MIX_SOURCES * (1 + q) + s];
      score[q * INKLING_MIX_SOURCES + s] = t * is * rsqrt(float(p.width));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (uint q = 0; q < p.queries; ++q) {
      float m = -INFINITY;
      for (uint s = 0; s < p.sources; ++s)
        m = max(m, score[q * INKLING_MIX_SOURCES + s]);
      float sum = 0;
      for (uint s = 0; s < p.sources; ++s) {
        const float e = exp(score[q * INKLING_MIX_SOURCES + s] - m);
        score[q * INKLING_MIX_SOURCES + s] = e;
        sum += e;
      }
      for (uint s = 0; s < p.sources; ++s)
        score[q * INKLING_MIX_SOURCES + s] /= sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < p.queries; ++q) {
    device float *out =
        heap + p.out_offset + (ulong(row) * p.queries + q) * p.width;
    for (uint i = tid; i < p.width; i += 1024u) {
      float acc = 0;
      for (uint s = 0; s < p.sources; ++s)
        acc += score[q * INKLING_MIX_SOURCES + s] * inv[s] *
               heap[p.source_offset[s] + ulong(row) * p.width + i];
      out[i] = acc;
    }
  }
}

// inkling_mix on 256 threads (INKLING_MIX_THREADS=256, analysis)
kernel void inkling_mix256(device float *heap [[buffer(0)]],
                        device const float *query [[buffer(1)]],
                        constant InklingMixParams &p [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float inv[INKLING_MIX_SOURCES];
  threadgroup float score[INKLING_MIX_SOURCES * 4];
  // Every source's sum of squares and query dot in one pass: each thread's
  // sums run over the same elements in the same order as one reduction per
  // (source, query) would, then each is reduced over the simdgroups in order.
  threadgroup float partial[8][INKLING_MIX_SOURCES * 5];
  {
    float sq[INKLING_MIX_SOURCES], dot[4][INKLING_MIX_SOURCES];
    for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
      sq[s] = 0;
      for (uint q = 0; q < 4u; ++q)
        dot[q][s] = 0;
    }
    for (uint i = tid; i < p.width; i += 256u) {
      float qv[4];
      for (uint q = 0; q < 4u; ++q)
        qv[q] = q < p.queries ? query[q * p.width + i] : 0.0f;
      for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
        if (s >= p.sources)
          break;
        const float x = heap[p.source_offset[s] + ulong(row) * p.width + i];
        sq[s] += x * x;
        for (uint q = 0; q < 4u; ++q)
          if (q < p.queries)
            dot[q][s] += x * qv[q];
      }
    }
    for (uint s = 0; s < INKLING_MIX_SOURCES; ++s) {
      if (s >= p.sources)
        break;
      const float a = simd_sum(sq[s]);
      if (lane == 0)
        partial[simd][s] = a;
      for (uint q = 0; q < 4u; ++q)
        if (q < p.queries) {
          const float b = simd_sum(dot[q][s]);
          if (lane == 0)
            partial[simd][INKLING_MIX_SOURCES * (1 + q) + s] = b;
        }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.sources) {
    const uint s = tid;
    float total = 0;
    for (uint i = 0; i < 8u; ++i)
      total += partial[i][s];
    const float is = rsqrt(total / float(p.width) + p.eps);
    inv[s] = is;
    for (uint q = 0; q < p.queries; ++q) {
      float t = 0;
      for (uint i = 0; i < 8u; ++i)
        t += partial[i][INKLING_MIX_SOURCES * (1 + q) + s];
      score[q * INKLING_MIX_SOURCES + s] = t * is * rsqrt(float(p.width));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (uint q = 0; q < p.queries; ++q) {
      float m = -INFINITY;
      for (uint s = 0; s < p.sources; ++s)
        m = max(m, score[q * INKLING_MIX_SOURCES + s]);
      float sum = 0;
      for (uint s = 0; s < p.sources; ++s) {
        const float e = exp(score[q * INKLING_MIX_SOURCES + s] - m);
        score[q * INKLING_MIX_SOURCES + s] = e;
        sum += e;
      }
      for (uint s = 0; s < p.sources; ++s)
        score[q * INKLING_MIX_SOURCES + s] /= sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint q = 0; q < p.queries; ++q) {
    device float *out =
        heap + p.out_offset + (ulong(row) * p.queries + q) * p.width;
    for (uint i = tid; i < p.width; i += 256u) {
      float acc = 0;
      for (uint s = 0; s < p.sources; ++s)
        acc += score[q * INKLING_MIX_SOURCES + s] * inv[s] *
               heap[p.source_offset[s] + ulong(row) * p.width + i];
      out[i] = acc;
    }
  }
}

// y = a - tanh(f) * a + tanh(g) * b (loop control), one thread per value.
kernel void inkling_control(device const float *a [[buffer(0)]],
                            device const float *b [[buffer(1)]],
                            device const float *g [[buffer(2)]],
                            device const float *f [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant InklingElementParams &p [[buffer(5)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  const float av = a[ulong(row) * p.a_stride + col];
  const float bv = b[ulong(row) * p.b_stride + col];
  const ulong o = ulong(row) * p.width + col;
  y[ulong(row) * p.y_stride + col] = av - tanh(f[o]) * av + tanh(g[o]) * bv;
}

// y = a * sigmoid(b), one thread per value.
kernel void inkling_sigmoid_mul(device const float *a [[buffer(0)]],
                                device const float *b [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant InklingElementParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  const float bv = b[ulong(row) * p.b_stride + col];
  y[ulong(row) * p.y_stride + col] =
      a[ulong(row) * p.a_stride + col] / (1.0f + exp(-bv));
}

// y = a + b, one thread per value.
kernel void inkling_add(device const float *a [[buffer(0)]],
                        device const float *b [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant InklingElementParams &p [[buffer(3)]],
                        uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  y[ulong(row) * p.y_stride + col] =
      a[ulong(row) * p.a_stride + col] + b[ulong(row) * p.b_stride + col];
}

// y = value * tanh(a / value) (logit softcap), one thread per value.
kernel void inkling_softcap(device float *a [[buffer(0)]],
                            constant InklingElementParams &p [[buffer(1)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  device float *v = a + ulong(row) * p.a_stride + col;
  *v = p.value * tanh(*v / p.value);
}

namespace {
// The bf16 row of token position `pos` in the paged KV of one layer.
inline device bfloat *inklingKvRow(device const JustFitKvPage *table, InklingPagedKv kv, uint pos, bool values) {
  const JustFitKvPage entry = table[pos / JUSTFIT_TARGET_KV_BLOCK_TOKENS];
  const uint index = uint(entry) & JUSTFIT_KV_PAGE_INDEX_MASK;
  device uchar *extent = reinterpret_cast<device uchar *>(entry - index);
  const ulong at = ulong(kv.layer_offset) + (values ? ulong(kv.extent_pages) * kv.data_bytes : 0ul) +
                   ulong(index) * kv.data_bytes +
                   ulong(pos % JUSTFIT_TARGET_KV_BLOCK_TOKENS) * kv.width * 2u;
  return reinterpret_cast<device bfloat *>(extent + at);
}
} // namespace

// Writes batch rows of K or V (f32) into a visit's paged KV at position start.
kernel void inkling_kv_store(device const float *src [[buffer(0)]],
                             device const JustFitKvPage *table [[buffer(1)]],
                             constant InklingKvStoreParams &p [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  inklingKvRow(table, p.kv, p.start + row, p.values != 0)[col] =
      bfloat(src[ulong(row) * p.src_stride + col]);
}

// One threadgroup (512 threads, 16 simdgroups) per (query row, head), over
// keys [first, start + row] read from the paged KV in blocks of
// INKLING_ATTENTION_BLOCK with an online softmax. Scores add the relative
// bias minus the query's sink, and a zero-valued sink logit (0) joins the
// softmax. Each simdgroup scores one key at a time (lanes hold four of the
// 128 dimensions); the output splits a block's keys four ways per dimension.
kernel void inkling_attention(device const float *q [[buffer(0)]],
                              device const JustFitKvPage *table [[buffer(1)]],
                              device const float *reserved [[buffer(2)]],
                              device const float *r [[buffer(3)]],
                              device const float *relbias [[buffer(4)]],
                              device const float *sinks [[buffer(5)]],
                              device float *o [[buffer(6)]],
                              constant InklingAttentionParams &p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  (void)reserved;
  const uint row = group.x, head = group.y;
  if (row >= p.rows || head >= p.heads)
    return;
  threadgroup float scores[INKLING_ATTENTION_BLOCK];
  threadgroup float partial[16];
  threadgroup float outPart[4][128];
  const uint pos = p.start + row;
  const uint kvh = head / (p.heads / p.kv_heads);
  const float4 q4 = ((device const float4 *)(q + ulong(row) * p.q_stride + head * p.head_dim))[lane];
  const float rq = lane < p.rel_dim ? r[ulong(row) * p.r_stride + head * p.rel_dim + lane] : 0.0f;
  const float sink = sinks[ulong(row) * p.s_stride + head];
  const uint first = (p.window && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
  const uint keys = pos + 1u - first;
  const uint d = tid % 128u, part = tid / 128u;
  float m = 0.0f;    // running max; the zero sink logit bounds it from below
  float sum = 1.0f;  // exp(0 - m) of the sink at m = 0
  float acc = 0.0f;  // this thread's (part, d) share of the output
  for (uint block = 0; block < keys; block += INKLING_ATTENTION_BLOCK) {
    const uint count = min(INKLING_ATTENTION_BLOCK, keys - block);
    float localMax = -INFINITY;
    for (uint j = simd; j < count; j += 16u) {
      const uint kp = first + block + j;
      const float4 k4 = float4(((device const bfloat4 *)(inklingKvRow(table, p.kv, kp, false) + kvh * p.head_dim))[lane]);
      const uint dist = pos - kp;
      float t = dot(q4, k4) * p.scale;
      if (dist < p.extent && lane < p.rel_dim)
        t += rq * relbias[dist * p.rel_dim + lane];
      const float sc = simd_sum(t) - sink;
      if (lane == 0)
        scores[j] = sc;
      localMax = max(localMax, sc);
    }
    if (lane == 0)
      partial[simd] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float blockMax = -INFINITY;
    for (uint i = 0; i < 16u; ++i)
      blockMax = max(blockMax, partial[i]);
    const float newMax = max(m, blockMax);
    const float rescale = exp(m - newMax);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float localSum = 0;
    for (uint j = tid; j < count; j += 512u) {
      const float e = exp(scores[j] - newMax);
      scores[j] = e;
      localSum += e;
    }
    localSum = simd_sum(localSum);
    if (lane == 0)
      partial[simd] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float blockSum = 0;
    for (uint i = 0; i < 16u; ++i)
      blockSum += partial[i];
    sum = sum * rescale + blockSum;
    acc *= rescale;
    for (uint j = part; j < count; j += 4u)
      acc += scores[j] * float(inklingKvRow(table, p.kv, first + block + j, true)[kvh * p.head_dim + d]);
    m = newMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  outPart[part][d] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0)
    o[ulong(row) * p.o_stride + head * p.head_dim + d] =
        (outPart[0][d] + outPart[1][d] + outPart[2][d] + outPart[3][d]) / sum;
}

// One simdgroup per row: sigmoid router, bias only for the choice, the
// chosen unbiased probabilities renormalized and scaled. Lane l holds
// experts l, l + 32, ... (at most 4 per lane: 128 experts).
kernel void inkling_route(device const float *logits [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device uint *ids [[buffer(2)]],
                          device float *weights [[buffer(3)]],
                          constant InklingRouteParams &p [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group * 4u + simd;
  if (row >= p.rows)
    return;
  device const float *l = logits + ulong(row) * p.experts;
  float prob[4], sel[4];
  for (uint i = 0; i < 4u; ++i) {
    const uint e = lane + 32u * i;
    prob[i] = e < p.experts ? 1.0f / (1.0f + exp(-l[e])) : 0.0f;
    sel[i] = e < p.experts ? prob[i] + bias[e] : -INFINITY;
  }
  float sum = 0;
  uint chosen = 0;
  float chosenProb = 0;
  for (uint k = 0; k < p.top_k; ++k) {
    float best = sel[0];
    uint bestId = lane;
    for (uint i = 1; i < 4u; ++i)
      if (sel[i] > best) {
        best = sel[i];
        bestId = lane + 32u * i;
      }
    const float top = simd_max(best);
    const uint winner = simd_min(best == top ? bestId : 0xffffffffu);
    const float winnerProb = simd_broadcast(prob[(winner - (winner % 32u)) / 32u], winner % 32u);
    if (lane == winner % 32u)
      sel[winner / 32u] = -INFINITY;
    if (lane == k) {
      chosen = winner;
      chosenProb = winnerProb;
    }
    sum += winnerProb;
  }
  if (lane < p.top_k) {
    ids[row * p.routes_per_row + lane] = chosen;
    weights[row * p.routes_per_row + lane] = chosenProb / (sum + 1e-20f) * p.weight_scale;
  } else if (lane < p.routes_per_row) {
    ids[row * p.routes_per_row + lane] = 0;
    weights[row * p.routes_per_row + lane] = 0;
  }
}

// inkling_route, moe_group_routes and inkling_drop_tiles of a verify or
// decode step (rows <= 16) in one threadgroup of 256 threads: simdgroup s
// routes rows s, s + 8, .. exactly as inkling_route's simdgroups do, then the
// threadgroup groups the routed slots exactly as moe_group_routes does, and
// writes no shared-expert tiles (Inkling has none; the drop removed them).
template <bool Ordered, bool Indirect = false>
kernel void inkling_route_group(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                                device uint *ids [[buffer(2)]], device float *weights [[buffer(3)]],
                                device MoeTileDescriptor *tiles [[buffer(4)]], device uint *tile_count [[buffer(5)]],
                                device uint *grouped_routes [[buffer(6)]], device uint *route_rows [[buffer(7)]],
                                constant InklingRouteGroupParams &rg [[buffer(8)]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constant InklingRouteParams &p = rg.route;
  const MoeGroupParams params{p.rows, p.top_k, rg.tile_rows, p.experts};
  for (uint row = simd_group; row < p.rows; row += 8u) {
    device const float *l = logits + ulong(row) * p.experts;
    float prob[4], sel[4];
    for (uint i = 0; i < 4u; ++i) {
      const uint e = lane + 32u * i;
      prob[i] = e < p.experts ? 1.0f / (1.0f + exp(-l[e])) : 0.0f;
      sel[i] = e < p.experts ? prob[i] + bias[e] : -INFINITY;
    }
    float sum = 0;
    uint chosen = 0;
    float chosenProb = 0;
    for (uint k = 0; k < p.top_k; ++k) {
      float best = sel[0];
      uint bestId = lane;
      for (uint i = 1; i < 4u; ++i)
        if (sel[i] > best) {
          best = sel[i];
          bestId = lane + 32u * i;
        }
      const float top = simd_max(best);
      const uint winner = simd_min(best == top ? bestId : 0xffffffffu);
      const float winnerProb = simd_broadcast(prob[(winner - (winner % 32u)) / 32u], winner % 32u);
      if (lane == winner % 32u)
        sel[winner / 32u] = -INFINITY;
      if (lane == k) {
        chosen = winner;
        chosenProb = winnerProb;
      }
      sum += winnerProb;
    }
    if (lane < p.top_k) {
      ids[row * p.routes_per_row + lane] = chosen;
      weights[row * p.routes_per_row + lane] = chosenProb / (sum + 1e-20f) * p.weight_scale;
    } else if (lane < p.routes_per_row) {
      ids[row * p.routes_per_row + lane] = 0;
      weights[row * p.routes_per_row + lane] = 0;
    }
  }
  constexpr uint Slots = JUSTFIT_MOE_EXPERT_SLOTS;
  device const uint *selected = ids;
  const uint routes_per_row = params.top_k + 1;
  const uint routes = params.rows * routes_per_row;
  threadgroup atomic_uint counts[Slots];
  threadgroup atomic_uint cursors[Slots];
  threadgroup uint tile_offsets[Slots];
  threadgroup uint simd_totals[Slots / 32];
  atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (route % routes_per_row != params.top_k) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
  uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  uint prefix = simd_prefix_exclusive_sum(expert_tiles);
  if (lane == 31)
    simd_totals[simd_group] = prefix + expert_tiles;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tile_offset = prefix;
  for (uint group = 0; group < simd_group; ++group)
    tile_offset += simd_totals[group];
  tile_offsets[thread_index] = tile_offset;
  if (thread_index == Slots - 1) {
    const uint count = tile_offset + expert_tiles;
    *tile_count = count;
    if constexpr (Indirect) {
      tile_count[1] = 36u;
      tile_count[2] = count;
      tile_count[3] = 1u;
    }
  }
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{thread_index, min(params.tile_rows, count - tile * params.tile_rows)};
  }
  if (expert_tiles) {
    const uint last = tile_offset + expert_tiles - 1;
    const uint live = count - (expert_tiles - 1) * params.tile_rows;
    for (uint row = tile_offset * params.tile_rows + count;
         row < last * params.tile_rows + moe_matmul_rows(live, params.tile_rows); ++row)
      grouped_routes[row] = ~0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (route % routes_per_row == params.top_k)
      continue;
    uint expert = selected[route];
    uint slot;
    if constexpr (Ordered) {
      // an expert's routes in route order (deterministic grouped rows: the staged tile of INKLING_MOE_SGU / _SGD
      // gives a row the same bits only at the same place; the row-dot passes at any place)
      slot = 0;
      for (uint other = 0; other < route; ++other)
        slot += (other % routes_per_row != params.top_k && selected[other] == expert) ? 1u : 0u;
    } else {
      slot = atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    }
    uint row = tile_offsets[expert] * params.tile_rows + slot;
    grouped_routes[row] = route;
    route_rows[route] = row;
  }
}
using InklingRouteGroupKernel = void(device const float *, device const float *, device uint *, device float *,
                                     device MoeTileDescriptor *, device uint *, device uint *, device uint *,
                                     constant InklingRouteGroupParams &, uint, uint, uint);
template [[host_name("inkling_route_group")]] kernel InklingRouteGroupKernel inkling_route_group<false>;
// INKLING_MOE_SGU / _SGD graphs: the same with an expert's routes in route order
template [[host_name("inkling_route_group_ordered")]] kernel InklingRouteGroupKernel inkling_route_group<true>;
template [[host_name("inkling_route_group_ordered_indirect")]] kernel InklingRouteGroupKernel inkling_route_group<true, true>;

// situ(gate, up) = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb); gate is
// the first half of each gate_up row.
kernel void inkling_situ(device const float *gu [[buffer(0)]],
                         device float *y [[buffer(1)]],
                         constant InklingSituParams &p [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.ff)
    return;
  const uint row = index / p.ff, col = index % p.ff;
  const float g = gu[ulong(row) * 2u * p.ff + col];
  const float u = gu[ulong(row) * 2u * p.ff + p.ff + col];
  const float act = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
  y[index] = act * p.linear_beta * tanh(u / p.linear_beta);
}

// y[t, d] = sum_k w[t, k] * e[t * top_k + k, d].
kernel void inkling_moe_combine(device const float *e [[buffer(0)]],
                                device const float *weights [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant InklingRouteParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  const uint width = p.width;
  if (index >= p.rows * width)
    return;
  const uint row = index / width, col = index % width;
  float acc = 0;
  for (uint k = 0; k < p.top_k; ++k)
    acc += weights[row * p.top_k + k] *
           e[(ulong(row) * p.top_k + k) * width + col];
  y[index] = acc;
}

// y = a, one thread per value.
kernel void inkling_copy(device const float *a [[buffer(0)]],
                         device float *y [[buffer(1)]],
                         constant InklingElementParams &p [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  y[ulong(row) * p.y_stride + col] = a[ulong(row) * p.a_stride + col];
}

kernel void inkling_to_bf16(device const float *x [[buffer(0)]],
                            device bfloat *y [[buffer(1)]],
                            constant InklingCastParams &p [[buffer(2)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.storage_rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  y[ulong(row) * p.bf16_stride + col] =
      row < p.rows ? bfloat(x[ulong(row) * p.f32_stride + col]) : bfloat(0.0f);
}

kernel void inkling_from_bf16(device const bfloat *x [[buffer(0)]],
                              device float *y [[buffer(1)]],
                              constant InklingCastParams &p [[buffer(2)]],
                              uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  y[ulong(row) * p.f32_stride + col] = float(x[ulong(row) * p.bf16_stride + col]);
}

// situ over grouped expert rows: bf16 gate_up [rows][2 ff] -> bf16 [rows][ff].
kernel void inkling_situ_bf16(device const bfloat *gu [[buffer(0)]],
                              device bfloat *y [[buffer(1)]],
                              constant InklingSituParams &p [[buffer(2)]],
                              uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.ff)
    return;
  const uint row = index / p.ff, col = index % p.ff;
  const float g = float(gu[ulong(row) * 2u * p.ff + col]);
  const float u = float(gu[ulong(row) * 2u * p.ff + p.ff + col]);
  const float act = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
  y[ulong(row) * (p.out_stride ? p.out_stride : p.ff) + col] = bfloat(act * p.linear_beta * tanh(u / p.linear_beta));
}

// inkling_situ_bf16 over the live rows of 8-row expert tiles only (the
// row-dot down pass reads no others): grid over every tile row, padding rows
// and tiles past the count exit.
kernel void inkling_situ_live(device const bfloat *gu [[buffer(0)]], device bfloat *y [[buffer(1)]],
                              device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
                              constant InklingSituParams &p [[buffer(4)]], uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.ff)
    return;
  const uint row = index / p.ff, col = index % p.ff;
  if (row / 8u >= *tile_count || row % 8u >= tiles[row / 8u].rows)
    return;
  const float g = float(gu[ulong(row) * 2u * p.ff + col]);
  const float u = float(gu[ulong(row) * 2u * p.ff + p.ff + col]);
  const float act = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
  y[ulong(row) * (p.out_stride ? p.out_stride : p.ff) + col] = bfloat(act * p.linear_beta * tanh(u / p.linear_beta));
}

// y[r, d] = sum_{j < top_k} w[r, j] * e[route_rows[r, j], d] over the
// engine's grouped expert output (bf16).
kernel void inkling_combine_grouped(device const bfloat *e [[buffer(0)]],
                                    device const uint *route_rows [[buffer(1)]],
                                    device const float *weights [[buffer(2)]],
                                    device float *y [[buffer(3)]],
                                    constant InklingRouteParams &p [[buffer(4)]],
                                    uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  float acc = 0;
  for (uint j = 0; j < p.top_k; ++j) {
    const uint slot = row * p.routes_per_row + j;
    acc += weights[slot] * float(e[ulong(route_rows[slot]) * p.width + col]);
  }
  y[ulong(row) * p.width + col] = acc;
}

// ---- TQ4 paged KV (head_dim 128) ----
namespace {
inline device uchar *inklingTq4Extent(device const JustFitKvPage *table, uint pos, thread uint &index) {
  const JustFitKvPage entry = table[pos / JUSTFIT_TARGET_KV_BLOCK_TOKENS];
  index = uint(entry) & JUSTFIT_KV_PAGE_INDEX_MASK;
  return reinterpret_cast<device uchar *>(entry - index);
}
inline device uint *inklingTq4Words(device const JustFitKvPage *table, InklingPagedKv kv, uint pos, uint head,
                                    uint heads, uint words, bool values) {
  uint index;
  device uchar *extent = inklingTq4Extent(table, pos, index);
  const ulong region = ulong(kv.layer_offset) +
                       (values ? ulong(kv.extent_pages) * (kv.data_bytes + kv.scale_bytes) : 0ul);
  const ulong vector = ulong(pos % JUSTFIT_TARGET_KV_BLOCK_TOKENS) * heads + head;
  return reinterpret_cast<device uint *>(extent + region + ulong(index) * kv.data_bytes) + vector * words;
}
inline device half *inklingTq4Norm(device const JustFitKvPage *table, InklingPagedKv kv, uint pos, uint head,
                                   uint heads, bool values) {
  uint index;
  device uchar *extent = inklingTq4Extent(table, pos, index);
  const ulong region = ulong(kv.layer_offset) + ulong(kv.extent_pages) * kv.data_bytes +
                       (values ? ulong(kv.extent_pages) * (kv.data_bytes + kv.scale_bytes) : 0ul);
  const ulong vector = ulong(pos % JUSTFIT_TARGET_KV_BLOCK_TOKENS) * heads + head;
  return reinterpret_cast<device half *>(extent + region + ulong(index) * kv.scale_bytes) + vector;
}
// In-place unnormalized Walsh-Hadamard transform of v[0..128) by 128 threads.
inline void inklingFwht128(threadgroup float *v, uint d) {
  for (uint span = 1; span < 128u; span <<= 1) {
    if ((d & span) == 0 && d < 128u) {
      const float a = v[d], b = v[d + span];
      v[d] = a + b;
      v[d + span] = a - b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
} // namespace

// One threadgroup (128 threads, one per dimension) per (row, KV head):
// quantizes K or V of the row into the visit's TQ4 pages.
kernel void inkling_kv_store_tq4(device const float *src [[buffer(0)]],
                                 device const JustFitKvPage *table [[buffer(1)]],
                                 constant InklingKvStoreParams &p [[buffer(2)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint d [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const uint heads = p.width / 128u;
  const uint row = group / heads, head = group % heads;
  if (row >= p.rows)
    return;
  threadgroup float v[128];
  threadgroup float partial[4];
  const bool values = p.values != 0;
  const float x = src[ulong(row) * p.src_stride + head * 128u + d];
  const float sq = simd_sum(x * x);
  if (lane == 0)
    partial[simd] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float norm = sqrt(partial[0] + partial[1] + partial[2] + partial[3]);
  v[d] = (norm > 0.0f ? x / norm : 0.0f) * justfit_tq4_sign(values, d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  const uint pos = p.start + row;
  float energy = 0.0f;
  if (d < 16u) {
    uint word = 0;
    for (uint nibble = 0; nibble < 8u; ++nibble) {
      const float rotated = v[d * 8u + nibble] * (1.0f / 16.0f);
      uint code = 0;
      for (uint t = 0; t < 15u; ++t)
        code += rotated > JustFitTQ4Midpoints[t];
      word |= code << (nibble * 4u);
      energy += JustFitTQ4Codebook[code] * JustFitTQ4Codebook[code];
    }
    inklingTq4Words(table, p.kv, pos, head, heads, 16u, values)[d] = word;
  }
  if (simd == 0) {
    // INKLING_TQ4_NC (p.nc): the scale that gives the reconstruction the input's norm. The rotated unit vector
    // (unnormalized 128-point Hadamard) / 16 has squared norm 128 / 256 = 1 / 2; its codewords' squared norm is
    // the energy; the read paths scale the codewords by the stored half (K also by 1/8): store norm / sqrt(2 energy).
    energy = simd_sum(energy);
    if (d == 0)
      *inklingTq4Norm(table, p.kv, pos, head, heads, values) =
          half(p.nc != 0u && energy > 0.0f ? norm / sqrt(2.0f * energy) : norm);
  }
}

// The TQ4 store of one (row, head) of 128 threads: x is this thread's
// element; partial is the threadgroup's 4 floats. inkling_kv_store_tq4's body.
static inline void inklingTq4StoreHead(float x, device const JustFitKvPage *table, constant InklingKvStoreParams &p,
                                       uint row, uint head, uint d, uint simd, uint lane, threadgroup float *v,
                                       threadgroup float *partial) {
  const uint heads = p.width / 128u;
  const bool values = p.values != 0;
  const float sq = simd_sum(x * x);
  if (lane == 0)
    partial[simd] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float norm = sqrt(partial[0] + partial[1] + partial[2] + partial[3]);
  v[d] = (norm > 0.0f ? x / norm : 0.0f) * justfit_tq4_sign(values, d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  const uint pos = p.start + row;
  float energy = 0.0f;
  if (d < 16u) {
    uint word = 0;
    for (uint nibble = 0; nibble < 8u; ++nibble) {
      const float rotated = v[d * 8u + nibble] * (1.0f / 16.0f);
      uint code = 0;
      for (uint t = 0; t < 15u; ++t)
        code += rotated > JustFitTQ4Midpoints[t];
      word |= code << (nibble * 4u);
      energy += JustFitTQ4Codebook[code] * JustFitTQ4Codebook[code];
    }
    inklingTq4Words(table, p.kv, pos, head, heads, 16u, values)[d] = word;
  }
  if (simd == 0) {
    // INKLING_TQ4_NC (p.nc): the scale that gives the reconstruction the input's norm. The rotated unit vector
    // (unnormalized 128-point Hadamard) / 16 has squared norm 128 / 256 = 1 / 2; its codewords' squared norm is
    // the energy; the read paths scale the codewords by the stored half (K also by 1/8): store norm / sqrt(2 energy).
    energy = simd_sum(energy);
    if (d == 0)
      *inklingTq4Norm(table, p.kv, pos, head, heads, values) =
          half(p.nc != 0u && energy > 0.0f ? norm / sqrt(2.0f * energy) : norm);
  }
}

// Grid (rows * kv_heads * 2), 128 threads: groups [0, rows * kv_heads) clip
// and store K, the rest rms-norm and store V (InklingKvPairParams). The clip
// factor is computed by one simdgroup over the head as inkling_clip does
// (lane-strided sums, then simd_sum); the V norm's sum is the four simdgroup
// sums in order, as inkling_rmsnorm's over a 128-wide row.
kernel void inkling_kv_pair_tq4(device const float *k [[buffer(0)]], device const float *vsrc [[buffer(1)]],
                                device const JustFitKvPage *table [[buffer(2)]],
                                constant InklingKvPairParams &p [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint d [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint heads = p.k.width / 128u, units = p.k.rows * heads;
  const bool isV = group >= units;
  const uint unit = isV ? group - units : group;
  const uint row = unit / heads, head = unit % heads;
  if (row >= p.k.rows)
    return;
  threadgroup float v[128];
  threadgroup float partial[4];
  float x = 0.0f;
  if (!isV) {
    x = k[ulong(row) * p.k.src_stride + head * 128u + d];
    v[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // every simdgroup computes the head's clip factor as inkling_clip's one simdgroup does
    float s = 0;
    for (uint i = lane; i < 128u; i += 32u) {
      const float value = v[i];
      s += value * value;
    }
    s = simd_sum(s);
    const float norm = sqrt(s) + 1e-6f;
    const float factor = clamp(p.k_threshold / norm, 0.0f, 1.0f) * 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    x *= factor;
    inklingTq4StoreHead(x, table, p.k, row, head, d, simd, lane, v, partial);
  } else {
    x = vsrc[ulong(row) * p.v.src_stride + head * 128u + d];
    const float sq = simd_sum(x * x);
    if (lane == 0)
      partial[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 4u; ++i)
      total += partial[i];
    const float inv = rsqrt(total / 128.0f + p.v_eps);
    x = x * inv * 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inklingTq4StoreHead(x, table, p.v, row, head, d, simd, lane, v, partial);
  }
}

// inkling_from_bf16 over a projection's targets (InklingCastMultiParams).
kernel void inkling_from_bf16_multi(device const bfloat *x [[buffer(0)]], device float *heap [[buffer(1)]],
                                    constant InklingCastMultiParams &p [[buffer(2)]],
                                    uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.total)
    return;
  const uint row = index / p.total, c = index % p.total;
  uint t = 0;
  while (t + 1 < p.targets && c >= p.start[t + 1])
    ++t;
  const uint j = c - p.start[t];
  heap[p.dst[t] + ulong(row) * p.dst_stride[t] + j] = float(x[ulong(row) * p.bf16_stride + p.src[t] + j]);
}

// inkling_attention over TQ4 pages: the query is rotated once (Hadamard of
// the key-signed query); scores read 4-bit codes, values accumulate in the
// rotated domain and are rotated back once.
kernel void inkling_attention_tq4(device const float *q [[buffer(0)]],
                                  device const JustFitKvPage *table [[buffer(1)]],
                                  device const float *reserved [[buffer(2)]],
                                  device const float *r [[buffer(3)]],
                                  device const float *relbias [[buffer(4)]],
                                  device const float *sinks [[buffer(5)]],
                                  device float *o [[buffer(6)]],
                                  constant InklingAttentionParams &p [[buffer(7)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  (void)reserved;
  const uint row = group.x, head = group.y;
  if (row >= p.rows || head >= p.heads)
    return;
  threadgroup float scores[INKLING_ATTENTION_BLOCK];
  threadgroup float partial[16];
  threadgroup float outPart[4][128];
  threadgroup float qr[128];
  const uint pos = p.start + row;
  const uint kvh = head / (p.heads / p.kv_heads);
  const uint d = tid % 128u, part = tid / 128u;
  if (tid < 128u)
    qr[d] = q[ulong(row) * p.q_stride + head * 128u + d] * justfit_tq4_sign(false, d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(qr, tid);
  const float4 q4 = float4(qr[4 * lane], qr[4 * lane + 1], qr[4 * lane + 2], qr[4 * lane + 3]);
  const float rq = lane < p.rel_dim ? r[ulong(row) * p.r_stride + head * p.rel_dim + lane] : 0.0f;
  const float sink = sinks[ulong(row) * p.s_stride + head];
  const uint first = (p.window && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
  const uint keys = pos + 1u - first;
  float m = 0.0f, sum = 1.0f, acc = 0.0f;
  for (uint block = 0; block < keys; block += INKLING_ATTENTION_BLOCK) {
    const uint count = min(INKLING_ATTENTION_BLOCK, keys - block);
    float localMax = -INFINITY;
    for (uint j = simd; j < count; j += 16u) {
      const uint kp = first + block + j;
      const uint word = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, false)[lane >> 1];
      const uint shift = (lane & 1u) * 16u;
      const float4 c = float4(JustFitTQ4Codebook[(word >> shift) & 15u], JustFitTQ4Codebook[(word >> (shift + 4u)) & 15u],
                              JustFitTQ4Codebook[(word >> (shift + 8u)) & 15u], JustFitTQ4Codebook[(word >> (shift + 12u)) & 15u]);
      const float norm = float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, false));
      const uint dist = pos - kp;
      float t = dot(q4, c) * (norm * 0.125f) * p.scale;
      if (dist < p.extent && lane < p.rel_dim)
        t += rq * relbias[dist * p.rel_dim + lane];
      const float sc = simd_sum(t) - sink;
      if (lane == 0)
        scores[j] = sc;
      localMax = max(localMax, sc);
    }
    if (lane == 0)
      partial[simd] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float blockMax = -INFINITY;
    for (uint i = 0; i < 16u; ++i)
      blockMax = max(blockMax, partial[i]);
    const float newMax = max(m, blockMax);
    const float rescale = exp(m - newMax);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float localSum = 0;
    for (uint j = tid; j < count; j += 512u) {
      const float e = exp(scores[j] - newMax);
      scores[j] = e;
      localSum += e;
    }
    localSum = simd_sum(localSum);
    if (lane == 0)
      partial[simd] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float blockSum = 0;
    for (uint i = 0; i < 16u; ++i)
      blockSum += partial[i];
    sum = sum * rescale + blockSum;
    acc *= rescale;
    for (uint j = part; j < count; j += 4u) {
      const uint kp = first + block + j;
      const uint word = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, true)[d >> 3];
      const float norm = float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, true));
      acc += scores[j] * norm * JustFitTQ4Codebook[(word >> ((d & 7u) * 4u)) & 15u];
    }
    m = newMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  outPart[part][d] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 128u)
    qr[d] = outPart[0][d] + outPart[1][d] + outPart[2][d] + outPart[3][d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(qr, tid);
  if (tid < 128u)
    o[ulong(row) * p.o_stride + head * 128u + d] = qr[d] * justfit_tq4_sign(true, d) * 0.125f / sum;
}

// ---- Tiled prefill attention: 16 query rows of one head share each block
// of 32 keys (one page) staged in threadgroup memory. 256 threads. Works on
// BF16 or TQ4 pages; for TQ4 queries, keys and values stay in the rotated
// domain and each output row is rotated back at the end.
template <bool Tq4>
inline void inklingAttentionTiled(device const float *q, device const JustFitKvPage *table, device const float *r,
                                  device const float *relbias, device const float *sinks, device float *o,
                                  constant InklingAttentionParams &p, uint2 group, uint tid,
                                  threadgroup float (&qt)[16][128], threadgroup half (&kt)[32][128],
                                  threadgroup half (&vt)[32][128], threadgroup float (&st)[16][32],
                                  threadgroup float (&rt)[16][16], threadgroup float (&rowState)[16][4]) {
  constexpr uint QR = 16, KB = 32;
  const uint row0 = group.x * QR, head = group.y;
  const uint rows = min(QR, p.rows - row0);
  const uint kvh = head / (p.heads / p.kv_heads);
  // stage queries (rotated for TQ4), relative projections, row state
  for (uint i = tid; i < QR * 128u; i += 256u) {
    const uint qrow = i / 128u, d = i % 128u;
    qt[qrow][d] = qrow < rows ? q[ulong(row0 + qrow) * p.q_stride + head * 128u + d] *
                                    (Tq4 ? justfit_tq4_sign(false, d) : 1.0f)
                              : 0.0f;
  }
  for (uint i = tid; i < QR * 16u; i += 256u) {
    const uint qrow = i / 16u, k = i % 16u;
    rt[qrow][k] = (qrow < rows && k < p.rel_dim) ? r[ulong(row0 + qrow) * p.r_stride + head * p.rel_dim + k] : 0.0f;
  }
  if (tid < QR) {
    rowState[tid][0] = 0.0f; // running max (the zero sink logit)
    rowState[tid][1] = 1.0f; // running sum (exp of the sink at max 0)
    rowState[tid][2] = tid < rows ? sinks[ulong(row0 + tid) * p.s_stride + head] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (Tq4) {
    for (uint qrow = 0; qrow < QR; ++qrow) {
      for (uint span = 1; span < 128u; span <<= 1) {
        if (tid < 128u && (tid & span) == 0) {
          const float a = qt[qrow][tid], b = qt[qrow][tid + span];
          qt[qrow][tid] = a + b;
          qt[qrow][tid + span] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  const uint lastPos = p.start + row0 + rows - 1u;
  const uint firstPos = p.start + row0;
  const uint keyBegin = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  // output: thread owns query row tid / 16, dims (tid % 16) * 8 .. + 8
  const uint orow = tid / 16u, od = (tid % 16u) * 8u;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const float valueScale = Tq4 ? 0.125f : 1.0f;
  for (uint k0 = keyBegin / KB * KB; k0 <= lastPos; k0 += KB) {
    // stage keys and values of positions [k0, k0 + 32)
    for (uint i = tid; i < KB * 128u; i += 256u) {
      const uint j = i / 128u, d = i % 128u, kp = k0 + j;
      float kv = 0.0f, vv = 0.0f;
      if (kp <= lastPos) {
        if (Tq4) {
          const uint kw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, false)[d >> 3];
          const uint vw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, true)[d >> 3];
          kv = JustFitTQ4Codebook[(kw >> ((d & 7u) * 4u)) & 15u] *
               float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, false)) * 0.125f;
          vv = JustFitTQ4Codebook[(vw >> ((d & 7u) * 4u)) & 15u] *
               float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, true));
        } else {
          kv = float(inklingKvRow(table, p.kv, kp, false)[kvh * 128u + d]);
          vv = float(inklingKvRow(table, p.kv, kp, true)[kvh * 128u + d]);
        }
      }
      kt[j][d] = half(kv);
      vt[j][d] = half(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // scores: 512 (row, key) pairs, two per thread
    for (uint pair = tid; pair < QR * KB; pair += 256u) {
      const uint qrow = pair / KB, j = pair % KB;
      const uint pos = p.start + row0 + qrow, kp = k0 + j;
      const uint first = (p.window && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
      float s = -INFINITY;
      if (qrow < rows && kp <= pos && kp >= first) {
        float dotv = 0;
        for (uint d = 0; d < 128u; d += 4u)
          dotv += dot(float4(qt[qrow][d], qt[qrow][d + 1], qt[qrow][d + 2], qt[qrow][d + 3]),
                      float4(kt[j][d], kt[j][d + 1], kt[j][d + 2], kt[j][d + 3]));
        float b = 0;
        const uint dist = pos - kp;
        if (dist < p.extent)
          for (uint k = 0; k < p.rel_dim; ++k)
            b += rt[qrow][k] * relbias[dist * p.rel_dim + k];
        s = dotv * p.scale + b - rowState[qrow][2];
      }
      st[qrow][j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // online softmax per row (16 threads)
    if (tid < QR) {
      float mx = rowState[tid][0];
      for (uint j = 0; j < KB; ++j)
        mx = max(mx, st[tid][j]);
      const float rescale = exp(rowState[tid][0] - mx);
      float sum = rowState[tid][1] * rescale;
      for (uint j = 0; j < KB; ++j) {
        const float e = st[tid][j] == -INFINITY ? 0.0f : exp(st[tid][j] - mx);
        st[tid][j] = e;
        sum += e;
      }
      rowState[tid][0] = mx;
      rowState[tid][1] = sum;
      rowState[tid][3] = rescale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rescale = rowState[orow][3];
    for (uint i = 0; i < 8u; ++i)
      acc[i] *= rescale;
    for (uint j = 0; j < KB; ++j) {
      const float pj = st[orow][j];
      if (pj != 0.0f)
        for (uint i = 0; i < 8u; ++i)
          acc[i] += pj * float(vt[j][od + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = 1.0f / rowState[orow][1];
  if (!Tq4) {
    if (orow < rows)
      for (uint i = 0; i < 8u; ++i)
        o[ulong(row0 + orow) * p.o_stride + head * 128u + od + i] = acc[i] * inv;
    return;
  }
  // TQ4: rotate each output row back (reusing the query tile)
  for (uint i = 0; i < 8u; ++i)
    qt[orow][od + i] = acc[i] * inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint qrow = 0; qrow < QR; ++qrow) {
    for (uint span = 1; span < 128u; span <<= 1) {
      if (tid < 128u && (tid & span) == 0) {
        const float a = qt[qrow][tid], b = qt[qrow][tid + span];
        qt[qrow][tid] = a + b;
        qt[qrow][tid + span] = a - b;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (orow < rows)
    for (uint i = 0; i < 8u; ++i)
      o[ulong(row0 + orow) * p.o_stride + head * 128u + od + i] =
          qt[orow][od + i] * justfit_tq4_sign(true, od + i) * valueScale;
}

#define INKLING_TILED_KERNEL(NAME, TQ4)                                                                         \
  kernel void NAME(device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],      \
                   device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],           \
                   device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],        \
                   device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],           \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {   \
    (void)reserved;                                                                                            \
    threadgroup float qt[16][128];                                                                             \
    threadgroup half kt[32][128];                                                                              \
    threadgroup half vt[32][128];                                                                              \
    threadgroup float st[16][32];                                                                              \
    threadgroup float rt[16][16];                                                                              \
    threadgroup float rowState[16][4];                                                                         \
    inklingAttentionTiled<TQ4>(q, table, r, relbias, sinks, o, p, group, tid, qt, kt, vt, st, rt, rowState);   \
  }
INKLING_TILED_KERNEL(inkling_attention_tiled, false)
INKLING_TILED_KERNEL(inkling_attention_tiled_tq4, true)

// ---- Split decode attention (flash-decoding) with GQA sharing ----
// Grid (splits, kv_heads, rows), 256 threads. Each threadgroup scores one
// key range of one row for all query heads of one KV head; each simdgroup
// runs its own online softmax, merged in threadgroup memory into a partial
// (max, sum, 128 outputs) per (row, head, split). Lanes hold 4 dimensions.
template <bool Tq4>
inline void inklingAttentionSplit(device const float *q, device const JustFitKvPage *table, device float *part,
                                  device const float *r, device const float *relbias, device const float *sinks,
                                  constant InklingAttentionParams &p, uint3 group, uint tid, uint simd, uint lane,
                                  threadgroup float (&qt)[4][128], threadgroup float (&tm)[8][4],
                                  threadgroup float (&ts)[8][4], threadgroup float4 (&ta)[8][4][32]) {
  const uint split = group.x, kvh = group.y, row = group.z;
  const uint G = p.heads / p.kv_heads;
  const uint pos = (p.flags & 2u) ? p.start + p.rows - 1u : p.start + row;
  const uint first = (p.window && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
  const uint keys = pos + 1u - first;
  const uint chunk = (keys + p.splits - 1u) / p.splits;
  const uint kb = first + split * chunk, ke = min(first + keys, kb + chunk);
  for (uint i = tid; i < G * 128u; i += 256u) {
    const uint g = i / 128u, d = i % 128u;
    qt[g][d] = q[ulong(row) * p.q_stride + (kvh * G + g) * 128u + d] * (Tq4 ? justfit_tq4_sign(false, d) : 1.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (Tq4) {
    for (uint span = 1; span < 128u; span <<= 1) {
      for (uint i = tid; i < G * 128u; i += 256u) {
        const uint g = i / 128u, d = i % 128u;
        if ((d & span) == 0) {
          const float a = qt[g][d], b = qt[g][d + span];
          qt[g][d] = a + b;
          qt[g][d + span] = a - b;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  float4 q4[4], acc[4];
  float rq[4], sink[4], m[4], s[4];
  for (uint g = 0; g < 4u; ++g) {
    const bool live = g < G;
    q4[g] = live ? float4(qt[g][4 * lane], qt[g][4 * lane + 1], qt[g][4 * lane + 2], qt[g][4 * lane + 3]) : float4(0);
    rq[g] = (live && lane < p.rel_dim) ? r[ulong(row) * p.r_stride + (kvh * G + g) * p.rel_dim + lane] : 0.0f;
    sink[g] = (live && !(p.flags & 1u)) ? sinks[ulong(row) * p.s_stride + kvh * G + g] : 0.0f;
    m[g] = -INFINITY;
    s[g] = 0.0f;
    acc[g] = float4(0);
  }
  for (uint kp = kb + simd; kp < ke; kp += 8u) {
    float4 k4, v4;
    if (Tq4) {
      const uint shift = (lane & 1u) * 16u;
      const uint kw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, false)[lane >> 1];
      const uint vw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, true)[lane >> 1];
      const float kn = float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, false)) * 0.125f;
      const float vn = float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, true));
      k4 = kn * float4(JustFitTQ4Codebook[(kw >> shift) & 15u], JustFitTQ4Codebook[(kw >> (shift + 4u)) & 15u],
                       JustFitTQ4Codebook[(kw >> (shift + 8u)) & 15u], JustFitTQ4Codebook[(kw >> (shift + 12u)) & 15u]);
      v4 = vn * float4(JustFitTQ4Codebook[(vw >> shift) & 15u], JustFitTQ4Codebook[(vw >> (shift + 4u)) & 15u],
                       JustFitTQ4Codebook[(vw >> (shift + 8u)) & 15u], JustFitTQ4Codebook[(vw >> (shift + 12u)) & 15u]);
    } else {
      k4 = float4(((device const bfloat4 *)(inklingKvRow(table, p.kv, kp, false) + kvh * 128u))[lane]);
      v4 = float4(((device const bfloat4 *)(inklingKvRow(table, p.kv, kp, true) + kvh * 128u))[lane]);
    }
    const uint dist = pos - kp;
    const float rb = (dist < p.extent && lane < p.rel_dim) ? relbias[dist * p.rel_dim + lane] : 0.0f;
    for (uint g = 0; g < 4u; ++g) {
      if (g >= G)
        break;
      const float sc = simd_sum(dot(q4[g], k4) * p.scale + rq[g] * rb) - sink[g];
      const float nm = max(m[g], sc);
      const float c = exp(m[g] - nm), e = exp(sc - nm);
      s[g] = s[g] * c + e;
      acc[g] = acc[g] * c + e * v4;
      m[g] = nm;
    }
  }
  for (uint g = 0; g < 4u; ++g) {
    if (lane == 0) {
      tm[simd][g] = m[g];
      ts[simd][g] = s[g];
    }
    ta[simd][g][lane] = acc[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // merge the eight simdgroups: thread (g, d) for g < G, d < 128
  for (uint i = tid; i < G * 128u; i += 256u) {
    const uint g = i / 128u, d = i % 128u;
    float M = -INFINITY;
    for (uint w = 0; w < 8u; ++w)
      M = max(M, tm[w][g]);
    float S = 0.0f, O = 0.0f;
    if (M != -INFINITY)
      for (uint w = 0; w < 8u; ++w) {
        if (tm[w][g] == -INFINITY)
          continue;
        const float c = exp(tm[w][g] - M);
        S += ts[w][g] * c;
        O += ta[w][g][d / 4u][d % 4u] * c;
      }
    const uint head = kvh * G + g;
    device float *dst = part + ((ulong(row) * p.heads + head) * p.splits + split) * 130u;
    if (d == 0) {
      dst[0] = M;
      dst[1] = S;
    }
    dst[2 + d] = O;
  }
}

#define INKLING_SPLIT_KERNEL(NAME, TQ4)                                                                         \
  kernel void NAME(device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],      \
                   device float *part [[buffer(2)]], device const float *r [[buffer(3)]],                     \
                   device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],        \
                   device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],           \
                   uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],    \
                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {   \
    (void)o;                                                                                                   \
    threadgroup float qt[4][128];                                                                              \
    threadgroup float tm[8][4], ts[8][4];                                                                      \
    threadgroup float4 ta[8][4][32];                                                                           \
    inklingAttentionSplit<TQ4>(q, table, part, r, relbias, sinks, p, group, tid, simd, lane, qt, tm, ts, ta); \
  }
INKLING_SPLIT_KERNEL(inkling_attention_split, false)
INKLING_SPLIT_KERNEL(inkling_attention_split_tq4, true)

// Grid (rows, heads), 128 threads: merges the splits with the zero sink
// logit, normalizes, and for TQ4 rotates the output back.
template <bool Tq4>
inline void inklingAttentionMerge(device const float *part, device float *o, constant InklingAttentionParams &p,
                                  uint2 group, uint d, threadgroup float (&v)[128]) {
  const uint row = group.x, head = group.y;
  const uint G = p.heads / p.kv_heads;
  // packed (flags bit 6): [kv head][ceil(G rows / 8) * 8 combined rows (head-major)][split]
  const ulong slot = (p.flags & 64u) ? ulong(head / G) * ((G * p.rows + 7u) / 8u * 8u) + (head % G) * p.rows + row
                                     : ulong(row) * p.heads + head;
  device const float *base = part + slot * p.splits * 130u;
  const bool sinkLogit = !(p.flags & 1u);
  float M = sinkLogit ? 0.0f : -INFINITY; // the sink logit
  for (uint k = 0; k < p.splits; ++k)
    M = max(M, base[k * 130u]);
  float S = sinkLogit ? exp(0.0f - M) : 0.0f, O = 0.0f;
  for (uint k = 0; k < p.splits; ++k) {
    const float mk = base[k * 130u];
    if (mk == -INFINITY)
      continue;
    const float c = exp(mk - M);
    S += base[k * 130u + 1] * c;
    O += base[k * 130u + 2 + d] * c;
  }
  if (!Tq4) {
    o[ulong(row) * p.o_stride + head * 128u + d] = O / S;
    return;
  }
  v[d] = O / S;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  o[ulong(row) * p.o_stride + head * 128u + d] = v[d] * justfit_tq4_sign(true, d) * 0.125f;
}
kernel void inkling_attention_merge(device const float *part [[buffer(0)]], device float *o [[buffer(1)]],
                                    constant InklingAttentionParams &p [[buffer(2)]],
                                    uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  threadgroup float v[128];
  inklingAttentionMerge<false>(part, o, p, group, d, v);
}
kernel void inkling_attention_merge_tq4(device const float *part [[buffer(0)]], device float *o [[buffer(1)]],
                                        constant InklingAttentionParams &p [[buffer(2)]],
                                        uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  threadgroup float v[128];
  inklingAttentionMerge<true>(part, o, p, group, d, v);
}

// ---------------- DSpark draft ----------------

// One threadgroup (256 threads) per row: softmax(fuse row) mix of the four
// target features, then RMSNorm with weight.
kernel void dspark_fuse(device const float *feat [[buffer(0)]], device const float *fuse [[buffer(1)]],
                        device const float *weight [[buffer(2)]], device float *y [[buffer(3)]],
                        constant DsparkFuseParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[8];
  float a[4], mx = -INFINITY, sum = 0;
  for (uint i = 0; i < 4u; ++i)
    mx = max(mx, fuse[i]);
  for (uint i = 0; i < 4u; ++i)
    sum += a[i] = exp(fuse[i] - mx);
  device const float *f = feat + ulong(row) * p.row_stride;
  float sq = 0;
  for (uint d = tid; d < p.width; d += 256u) {
    float v = 0;
    for (uint i = 0; i < 4u; ++i)
      v += a[i] / sum * f[i * p.width + d];
    y[ulong(row) * p.width + d] = v;
    sq += v * v;
  }
  sq = simd_sum(sq);
  if (lane == 0)
    partial[simd] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < 8u; ++i)
    total += partial[i];
  const float inv = rsqrt(total / float(p.width) + p.eps);
  for (uint d = tid; d < p.width; d += 256u)
    y[ulong(row) * p.width + d] *= inv * weight[d];
}

// One simdgroup per (row, head) of 128 dims: RMSNorm with weight, then
// standard (half-split) RoPE at position + row.
kernel void dspark_head_norm_rope(device float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                                  constant DsparkHeadNormParams &p [[buffer(2)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = group * 4u + simd;
  if (unit >= p.rows * p.heads)
    return;
  const uint row = unit / p.heads, head = unit % p.heads;
  device float *v = x + ulong(row) * p.stride + head * 128u;
  float a[2], b[2], sq = 0;
  for (uint k = 0; k < 2u; ++k) {
    a[k] = v[lane + 32u * k];
    b[k] = v[64u + lane + 32u * k];
    sq += a[k] * a[k] + b[k] * b[k];
  }
  const float inv = rsqrt(simd_sum(sq) / 128.0f + p.eps);
  const float pos = float(p.position + row);
  for (uint k = 0; k < 2u; ++k) {
    const uint i = lane + 32u * k;
    const float x1 = a[k] * inv * weight[i], x2 = b[k] * inv * weight[64u + i];
    const float freq = pow(p.theta, -float(2u * i) / 128.0f);
    const float c = cos(pos * freq), s = sin(pos * freq);
    v[i] = x1 * c - x2 * s;
    v[64u + i] = x2 * c + x1 * s;
  }
}

// y = silu(g) * u over [rows][2 * ff] gate|up halves, f32.
kernel void dspark_swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                          device float *y [[buffer(2)]], constant InklingElementParams &p [[buffer(3)]],
                          uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const float gv = g[index];
  y[index] = gv / (1.0f + exp(-gv)) * u[index];
}

// One threadgroup (256 threads): one rnn_hidden Markov step. raw = Ws @
// [state, w1[prev]] + C[step] + bias; state = sig(gate) state + (1 - sig)
// tanh(cand); latent = tanh(out).
kernel void dspark_markov_step(device float *state [[buffer(0)]], device float *latent [[buffer(1)]],
                               device const bfloat *w1 [[buffer(2)]], device const uint *prev [[buffer(3)]],
                               device const float *ws [[buffer(4)]], device const float *c [[buffer(5)]],
                               device const float *bias [[buffer(6)]], device const uint *stop [[buffer(7)]],
                               constant DsparkMarkovParams &p [[buffer(8)]],
                               uint j [[thread_index_in_threadgroup]]) {
  if (stop[1])
    return;
  threadgroup float in[512];
  const uint R = p.rank;
  in[j] = state[j];
  in[R + j] = float(w1[ulong(*prev) * R + j]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float raw[3];
  for (uint k = 0; k < 3u; ++k) {
    const uint r = k * R + j;
    float acc = c[ulong(p.step) * p.c_stride + r] + bias[r];
    device const float *w = ws + ulong(r) * 2u * R;
    for (uint i = 0; i < 2u * R; ++i)
      acc += w[i] * in[i];
    raw[k] = float(bfloat(acc));
  }
  const float gate = 1.0f / (1.0f + exp(-raw[0]));
  const float next = gate * in[j] + (1.0f - gate) * tanh(raw[1]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  state[j] = next;
  latent[j] = tanh(raw[2]);
}

// dspark_markov_step in two dispatches (INKLING_MARKOV_SPLIT): the three
// pre-activations of every rank column, one simdgroup per output (grid 3 rank
// / 8, 256 threads), then the gate, state and latent (one threadgroup).
kernel void dspark_markov_raw(device const float *state [[buffer(0)]], device float *raw [[buffer(1)]],
                              device const bfloat *w1 [[buffer(2)]], device const uint *prev [[buffer(3)]],
                              device const float *ws [[buffer(4)]], device const float *c [[buffer(5)]],
                              device const float *bias [[buffer(6)]], device const uint *stop [[buffer(7)]],
                              constant DsparkMarkovParams &p [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  if (stop[1])
    return;
  threadgroup float in[512];
  const uint R = p.rank;
  for (uint i = tid; i < R; i += 256u) {
    in[i] = state[i];
    in[R + i] = float(w1[ulong(*prev) * R + i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r = group * 8u + simd;
  if (r >= 3u * R)
    return;
  device const float *w = ws + ulong(r) * 2u * R;
  float acc = 0;
  for (uint i = lane; i < 2u * R; i += 32u)
    acc += w[i] * in[i];
  acc = simd_sum(acc);
  if (lane == 0)
    raw[r] = float(bfloat(c[ulong(p.step) * p.c_stride + r] + bias[r] + acc));
}
kernel void dspark_markov_combine(device float *state [[buffer(0)]], device float *latent [[buffer(1)]],
                                  device const float *raw [[buffer(2)]], device const uint *stop [[buffer(3)]],
                                  constant DsparkMarkovParams &p [[buffer(4)]], uint j [[thread_index_in_threadgroup]]) {
  if (stop[1] || j >= p.rank)
    return;
  const uint R = p.rank;
  const float gate = 1.0f / (1.0f + exp(-raw[j]));
  state[j] = gate * state[j] + (1.0f - gate) * tanh(raw[R + j]);
  latent[j] = tanh(raw[2u * R + j]);
}

// argmax over softcap(logits[row] + fold_b): partial per threadgroup.
kernel void dspark_argmax_partial(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                                  device float4 *partial [[buffer(2)]], device const uint *stop [[buffer(3)]],
                                  constant DsparkArgmaxParams &p [[buffer(4)]],
                                  uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (stop[1])
    return;
  threadgroup float bv[8];
  threadgroup float bs[8];
  threadgroup uint bi[8];
  device const float *l = logits + ulong(p.row) * p.padded;
  float best = -INFINITY;
  uint bestId = 0;
  for (uint v = group * 1024u + tid; v < min(p.vocab, group * 1024u + 1024u); v += 256u) {
    const float x = p.softcap * tanh((l[v] + bias[v]) / p.softcap);
    if (x > best) {
      best = x;
      bestId = v;
    }
  }
  const float m = simd_max(best);
  const uint id = simd_min(best == m ? bestId : 0xffffffffu);
  if (lane == 0) {
    bv[simd] = m;
    bi[simd] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // this group's max, then its sum of exp(x - max) for the top token's probability
  float gm = bv[0];
  for (uint s = 1; s < 8u; ++s)
    gm = max(gm, bv[s]);
  float se = 0;
  for (uint v = group * 1024u + tid; v < min(p.vocab, group * 1024u + 1024u); v += 256u)
    se += exp(p.softcap * tanh((l[v] + bias[v]) / p.softcap) - gm);
  se = simd_sum(se);
  if (lane == 0)
    bs[simd] = se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float mm = bv[0];
    uint ii = bi[0];
    for (uint s = 1; s < 8u; ++s)
      if (bv[s] > mm || (bv[s] == mm && bi[s] < ii)) {
        mm = bv[s];
        ii = bi[s];
      }
    float st = 0;
    for (uint s = 0; s < 8u; ++s)
      st += bs[s];
    partial[group] = float4(mm, as_type<float>(ii), st, 0.0f);
  }
}
// drafts[step] = the argmax; drafts[8 + step] (as float) = its probability
// One simdgroup: each lane takes partials lane, lane + 32, .. (the maximum,
// lowest id on ties, as one thread's scan finds it), then the sum of the
// partials' exp sums at that maximum.
kernel void dspark_argmax_final(device const float4 *partial [[buffer(0)]], device uint *prev [[buffer(1)]],
                                device uint *drafts [[buffer(2)]], device uint *stop [[buffer(3)]],
                                constant DsparkArgmaxParams &p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= 32u || stop[1])
    return;
  float lm = -INFINITY;
  uint lid = 0xffffffffu;
  for (uint g = tid; g < p.partials; g += 32u) {
    const uint gid = as_type<uint>(partial[g].y);
    if (partial[g].x > lm || (partial[g].x == lm && gid < lid)) {
      lm = partial[g].x;
      lid = gid;
    }
  }
  const float m = simd_max(lm);
  const uint id = simd_min(lm == m ? lid : 0xffffffffu);
  float z = 0;
  for (uint g = tid; g < p.partials; g += 32u)
    z += partial[g].z * exp(partial[g].x - m);
  z = simd_sum(z);
  if (tid)
    return;
  *prev = id;
  drafts[p.step] = id;
  drafts[8 + p.step] = as_type<uint>(1.0f / z);
  if (p.stop_tau > 0.0f) {
    const float cum = (p.step == 0 ? 1.0f : as_type<float>(stop[0])) / z;
    stop[0] = as_type<uint>(cum);
    if (p.step >= 1 && cum < p.stop_tau)
      stop[1] = 1u;
  }
}

// ---- Prefill attention on simdgroup matrices, GQA-shared K/V ----
// Grid (ceil(rows / 16), kv_heads), G * 64 threads (G query heads per KV
// head, at most 4). Simdgroup s owns query head kvh * G + s / 2 and rows
// (s % 2) * 8 .. + 8 of the 16-row tile. Each 16-key block of K and V is
// staged once in threadgroup memory for all G heads. Q is read from device
// memory (TQ4: rotated beforehand by inkling_rotate_q); the output holds 16
// rows per tile (callers pad it) and, for TQ4, is rotated back by
// inkling_unrotate_o.
// E: element type of the staged K/V, Q and P matrices (float, or half for
// less threadgroup memory and so more threadgroups per core); scores and
// outputs accumulate in float.
template <bool Tq4, typename E>
inline void inklingAttentionMma(device const float *q, device const JustFitKvPage *table, device const float *r,
                                device const float *relbias, device const float *sinks, device float *o,
                                constant InklingAttentionParams &p, uint3 group, uint tid, uint simd, uint lane,
                                device float *part, threadgroup E (&kt)[16][128], threadgroup E (&vt)[16][128],
                                threadgroup float (&sc)[6][8][16], threadgroup E (&pt)[6][8][16],
                                threadgroup float (&dg)[6][8][8], device const InklingTreeVerify *tree,
                                threadgroup float *cb) {
  typedef simdgroup_matrix<E, 8, 8> mat;
  // flags bit 12: TQ4 codes decode through a threadgroup copy of the codebook
  // (one bank per entry) instead of divergent constant reads; same values
  const bool tgCodebook = Tq4 && (p.flags & 4096u) != 0;
  if (tgCodebook && tid < 16u)
    cb[tid] = JustFitTQ4Codebook[tid];
  const uint G = p.heads / p.kv_heads;
  // flags bit 3: 8-row tiles (one simdgroup per head), for verify batches of <= 8 rows
  const bool eight = (p.flags & 8u) != 0;
  // flags bit 6: the KV head's G heads x rows query rows packed into 8-row
  // tiles, head-major (combined row ci = head-in-group * rows + row), one
  // simdgroup per tile: ceil(G rows / 8) tiles instead of G (split mode only)
  const bool packed = (p.flags & 64u) != 0;
  const uint packedRows = G * p.rows, packedTiles = (packedRows + 7u) / 8u;
  const uint tileRows = packed ? p.rows : eight ? 8u : 16u;
  const uint mmaThreads = packed ? packedTiles * 32u : G * (eight ? 32u : 64u);
  // flags bit 13: a threadgroup of 256 threads whose simdgroups past the MMA
  // ones only decode the K/V blocks (TQ4 decode is the per-block bottleneck)
  const uint threads = (p.flags & 8192u) ? 256u : mmaThreads;
  const bool active = simd * 32u < mmaThreads;
  const uint kvh = group.y, row0 = packed ? 0u : group.x * tileRows;
  const uint g = eight ? simd : simd / 2u, rb = (eight || packed) ? 0u : (simd % 2u) * 8u;
  const uint lastRow = min(row0 + tileRows, p.rows) - 1u;
  const uint lastPos = p.start + lastRow;
  const uint firstPos = p.start + row0;
  // split mode (part != null): this threadgroup takes blocks of the key range
  // and writes an unnormalized partial (max, sum, outputs) per row and head for
  // inkling_attention_merge, which adds the sink.
  const bool split = part != nullptr;
  const bool noncausal = (p.flags & 2u) != 0;
  // flags bit 11: a draft tree (InklingTreeVerify); its keys are every batch
  // row's, its window starts from the tile's first row's logical position
  const bool treeMode = tree != nullptr;
  const uint lastKey = noncausal || treeMode ? p.start + p.rows - 1u : lastPos;
  const uint treeFirst = treeMode ? p.start + tree->depth[min(row0, p.rows - 1u)] : firstPos;
  const uint keyBegin0 = (p.window && treeFirst + 1u > p.window) ? treeFirst + 1u - p.window : 0u;
  const uint blockFirst = (noncausal && p.window && lastKey + 1u > p.window ? lastKey + 1u - p.window : keyBegin0) / 16u;
  const uint blocks = lastKey / 16u + 1u - blockFirst;
  const uint per = (blocks + p.splits - 1u) / p.splits;
  const uint bBegin = blockFirst + min(blocks, group.z * per), bEnd = blockFirst + min(blocks, group.z * per + per);
  // this lane's softmax slice: row lr of the simdgroup's 8, columns lc .. lc + 4
  const uint lr = lane / 4u, lc = (lane % 4u) * 4u;
  const uint ci = simd * 8u + lr; // packed: this lane's combined row
  const uint head = packed ? kvh * G + min(ci / p.rows, G - 1u) : kvh * G + g;
  const uint qrow = packed ? ci % p.rows : row0 + rb + lr;
  const bool rowLive = active && (packed ? ci < packedRows : qrow < p.rows);
  const uint pos = noncausal ? lastKey : treeMode ? p.start + (rowLive ? tree->depth[qrow] : 0u) : p.start + qrow;
  const uint treeAncestors = treeMode && rowLive ? tree->ancestors[qrow] : 0u;
  const uint first = (p.window && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
  const float sink = (rowLive && !(p.flags & 1u)) ? sinks[ulong(qrow) * p.s_stride + head] : 0.0f;
  // flags bit 4: relbias is a per-(row, head) bias table [rows][heads][extent]
  // (inkling_relbias_table), else the [extent][rel_dim] projection applied to r
  const bool biasTable = (p.flags & 16u) != 0;
  float rq[16];
  for (uint k = 0; k < 16u; ++k)
    rq[k] = (rowLive && !biasTable && k < p.rel_dim) ? r[ulong(qrow) * p.r_stride + head * p.rel_dim + k] : 0.0f;
  float m = split ? -INFINITY : 0.0f, l = split ? 0.0f : 1.0f; // whole range: the zero sink logit
  mat qf[16];
  simdgroup_float8x8 of[16];
  device const float *qbase = q + ulong(row0 + rb) * p.q_stride + head * 128u;
  // Q through threadgroup memory (the K staging: two simdgroups' 8 x 128 at a time)
  threadgroup E *qs = &kt[0][0];
  const uint simds = mmaThreads / 32u;
  for (uint base = 0; base < simds; base += 2u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd >= base && simd < base + 2u)
      for (uint i = lane; i < 8u * 128u; i += 32u) {
        if (packed) {
          const uint c = simd * 8u + i / 128u;
          qs[(simd - base) * 1024u + i] =
              c < packedRows ? E(q[ulong(c % p.rows) * p.q_stride + (kvh * G + c / p.rows) * 128u + i % 128u]) : E(0.0f);
        } else
          qs[(simd - base) * 1024u + i] = E(qbase[ulong(i / 128u) * p.q_stride + i % 128u]);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd >= base && simd < base + 2u)
      for (uint d = 0; d < 16u; ++d)
        simdgroup_load(qf[d], qs + (simd - base) * 1024u + d * 8u, 128);
  }
  for (uint d = 0; d < 16u; ++d)
    of[d] = simdgroup_float8x8(0.0f);
  for (uint b = bBegin; b < bEnd; ++b) {
    const uint k0 = b * 16u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (Tq4) {
      // one 32-bit word (8 codes) of a key or value per thread step
      for (uint i = tid; i < 2u * 16u * 16u; i += threads) {
        const bool isV = i >= 256u;
        const uint jw = i & 255u, j = jw / 16u, w = jw % 16u, kp = k0 + j;
        threadgroup E *dst = isV ? &vt[j][w * 8u] : &kt[j][w * 8u];
        // flags bit 8 (diagnostic, wrong results): no TQ4 reads or decode
        if (kp <= lastKey && !(p.flags & 256u)) {
          const uint word = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, isV)[w];
          const float nrm = float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, isV)) * (isV ? 1.0f : 0.125f);
          if (tgCodebook)
            for (uint e = 0; e < 8u; ++e)
              dst[e] = E(cb[(word >> (e * 4u)) & 15u] * nrm);
          else
            for (uint e = 0; e < 8u; ++e)
              dst[e] = E(JustFitTQ4Codebook[(word >> (e * 4u)) & 15u] * nrm);
        } else {
          for (uint e = 0; e < 8u; ++e)
            dst[e] = E(0.0f);
        }
      }
    } else
    for (uint i = tid; i < 16u * 128u; i += threads) {
      const uint j = i / 128u, d = i % 128u, kp = k0 + j;
      float kv = 0.0f, vv = 0.0f;
      if (kp <= lastKey) {
        if (Tq4) {
          const uint kw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, false)[d >> 3];
          const uint vw = inklingTq4Words(table, p.kv, kp, kvh, p.kv_heads, 16u, true)[d >> 3];
          kv = JustFitTQ4Codebook[(kw >> ((d & 7u) * 4u)) & 15u] *
               float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, false)) * 0.125f;
          vv = JustFitTQ4Codebook[(vw >> ((d & 7u) * 4u)) & 15u] *
               float(*inklingTq4Norm(table, p.kv, kp, kvh, p.kv_heads, true));
        } else {
          kv = float(inklingKvRow(table, p.kv, kp, false)[kvh * 128u + d]);
          vv = float(inklingKvRow(table, p.kv, kp, true)[kvh * 128u + d]);
        }
      }
      kt[j][d] = E(kv);
      vt[j][d] = E(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active)
      continue;
    // S (8 x 16) = Q K^T. flags bit 14: the two key halves and four partial
    // sums over d interleaved (independent MMA chains), summed at the end.
    if (p.flags & 16384u) {
      simdgroup_float8x8 s0[4], s1[4];
      for (uint a = 0; a < 4u; ++a) {
        s0[a] = simdgroup_float8x8(0.0f);
        s1[a] = simdgroup_float8x8(0.0f);
      }
#pragma unroll
      for (uint d0 = 0; d0 < 16u; d0 += 4u) {
#pragma unroll
        for (uint a = 0; a < 4u; ++a) {
          mat k0f, k1f;
          simdgroup_load(k0f, &kt[0][(d0 + a) * 8u], 128, ulong2(0, 0), true);
          simdgroup_load(k1f, &kt[8][(d0 + a) * 8u], 128, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(s0[a], qf[d0 + a], k0f, s0[a]);
          simdgroup_multiply_accumulate(s1[a], qf[d0 + a], k1f, s1[a]);
        }
      }
      thread vec<float, 2> &e0 = reinterpret_cast<thread vec<float, 2> &>(s0[0].thread_elements());
      thread vec<float, 2> &e1 = reinterpret_cast<thread vec<float, 2> &>(s1[0].thread_elements());
      for (uint a = 1; a < 4u; ++a) {
        e0 += reinterpret_cast<thread vec<float, 2> &>(s0[a].thread_elements());
        e1 += reinterpret_cast<thread vec<float, 2> &>(s1[a].thread_elements());
      }
      simdgroup_store(s0[0], &sc[simd][0][0], 16);
      simdgroup_store(s1[0], &sc[simd][0][8], 16);
    } else
    for (uint t = 0; t < 2u; ++t) {
      simdgroup_float8x8 s(0.0f);
      for (uint d = 0; d < 16u; ++d) {
        mat kf;
        simdgroup_load(kf, &kt[t * 8u][d * 8u], 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s, qf[d], kf, s);
      }
      simdgroup_store(s, &sc[simd][0][t * 8u], 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // bias, mask and online softmax over this lane's four scores
    float v4[4], mx = -INFINITY;
    for (uint c = 0; c < 4u; ++c) {
      const uint kp = k0 + lc + c;
      float sv = -INFINITY;
      // a tree row sees the context before start and its own path's rows, at
      // their logical positions
      const bool treeKey = treeMode && kp >= p.start;
      const bool visible = treeKey ? kp < p.start + p.rows && ((treeAncestors >> (kp - p.start)) & 1u) != 0u
                                   : kp <= pos && kp >= first;
      if (rowLive && visible) {
        sv = sc[simd][lr][lc + c] * p.scale - sink;
        const uint dist = treeKey ? pos - (p.start + tree->depth[kp - p.start]) : pos - kp;
        if (dist < p.extent) {
          if (biasTable) {
            sv += relbias[(ulong(qrow) * p.heads + head) * p.extent + dist];
          } else {
            float b = 0;
            for (uint k = 0; k < 16u; ++k)
              b += rq[k] * relbias[dist * p.rel_dim + k];
            sv += b;
          }
        }
      }
      v4[c] = sv;
      mx = max(mx, sv);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 2));
    const float nm = max(m, mx);
    const float rescale = nm == -INFINITY ? 1.0f : exp(m - nm);
    float ps = 0;
    for (uint c = 0; c < 4u; ++c) {
      // flags bit 10 (diagnostic, wrong results): no exp
      const float e = v4[c] == -INFINITY ? 0.0f : (p.flags & 1024u) ? v4[c] - nm : exp(v4[c] - nm);
      pt[simd][lr][lc + c] = E(e);
      ps += e;
    }
    ps += simd_shuffle_xor(ps, 1);
    ps += simd_shuffle_xor(ps, 2);
    l = l * rescale + ps;
    m = nm;
    // diag(rescale) for the output rows. flags bit 7: only when a row's
    // maximum moved (every rescale 1: of * 1 is of, the same bits); bit 9
    // (diagnostic, wrong results): never
    const bool rescaleRows = !(p.flags & 512u) && (!(p.flags & 128u) || simd_any(rescale != 1.0f));
    simdgroup_float8x8 df;
    if (rescaleRows) {
      for (uint i = lane; i < 64u; i += 32u)
        dg[simd][i / 8u][i % 8u] = 0.0f;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane % 4u == 0)
        dg[simd][lr][lr] = rescale;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_load(df, &dg[simd][0][0], 8);
    } else
      simdgroup_barrier(mem_flags::mem_threadgroup);
    mat pf0, pf1;
    simdgroup_load(pf0, &pt[simd][0][0], 16);
    simdgroup_load(pf1, &pt[simd][0][8], 16);
    for (uint d = 0; d < 16u; ++d) {
      mat v0, v1;
      simdgroup_load(v0, &vt[0][d * 8u], 128);
      simdgroup_load(v1, &vt[8][d * 8u], 128);
      if (rescaleRows)
        simdgroup_multiply(of[d], df, of[d]);
      simdgroup_multiply_accumulate(of[d], pf0, v0, of[d]);
      simdgroup_multiply_accumulate(of[d], pf1, v1, of[d]);
    }
  }
  if (!active)
    return;
  if (split) {
    // packed: partials [kv head][packedTiles * 8 combined rows][split]
    const ulong rowStride = packed ? ulong(p.splits) * 130u : ulong(p.heads) * p.splits * 130u;
    device float *pb = packed ? part + (ulong(kvh) * packedTiles * 8u + simd * 8u) * p.splits * 130u + group.z * 130u
                              : part + (ulong(row0 + rb) * p.heads + head) * p.splits * 130u + group.z * 130u;
    if (lane % 4u == 0) {
      pb[lr * rowStride] = m;
      pb[lr * rowStride + 1] = l;
    }
    for (uint d = 0; d < 16u; ++d)
      simdgroup_store(of[d], pb + 2 + d * 8u, rowStride);
    return;
  }
  // normalize rows and store 8 rows (the output is padded to the tile)
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < 64u; i += 32u)
    dg[simd][i / 8u][i % 8u] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane % 4u == 0)
    dg[simd][lr][lr] = 1.0f / l;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 nf;
  simdgroup_load(nf, &dg[simd][0][0], 8);
  device float *obase = o + ulong(row0 + rb) * p.o_stride + head * 128u;
  for (uint d = 0; d < 16u; ++d) {
    simdgroup_multiply(of[d], nf, of[d]);
    simdgroup_store(of[d], obase + d * 8u, p.o_stride);
  }
}

#define INKLING_MMA_KERNEL(NAME, TQ4, E)                                                                           \
  kernel void NAME(device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],      \
                   device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],           \
                   device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],        \
                   device float *o [[buffer(6)]], device float *part [[buffer(7)]],                           \
                   constant InklingAttentionParams &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]], \
                   uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],    \
                   uint lane [[thread_index_in_simdgroup]]) {                                                 \
    threadgroup E kt[16][128], vt[16][128];                                                                    \
    threadgroup float sc[6][8][16];                                                                            \
    threadgroup E pt[6][8][16];                                                                                \
    threadgroup float dg[6][8][8];                                                                             \
    threadgroup float cb[16];                                                                                  \
    inklingAttentionMma<TQ4, E>(q, table, r, relbias, sinks, o, p, group, tid, simd, lane,                     \
                                p.splits > 1 || (p.flags & 4u) ? part : nullptr, kt, vt, sc, pt, dg,           \
                                (p.flags & 2048u) ? (device const InklingTreeVerify *)reserved : nullptr, cb); \
  }
INKLING_MMA_KERNEL(inkling_attention_mma, false, float)
INKLING_MMA_KERNEL(inkling_attention_mma_tq4, true, float)
INKLING_MMA_KERNEL(inkling_attention_mmah, false, half)
INKLING_MMA_KERNEL(inkling_attention_mmah_tq4, true, half)

// Prefill attention on the tensor units (Apple10 matmul2d): a threadgroup of
// 8 simdgroups takes 16 query rows of one KV head, its G query heads fused as
// M = 16 G rows (fused row = row * G + head in group, as
// tq4_attention_tile.h), and walks the causal (or windowed) key range in
// 32-key pages: S = Q K^T and O += P V on matmul2d, the softmax with Inkling's
// sink, relative bias and window on the threadgroup, rescaling the running
// output when a row maximum moves. Q is in the TQ4 rotated domain
// (inkling_rotate_q) and O stays there (inkling_unrotate_o). Whole key range
// (no split): the zero sink logit starts every row (max 0, sum 1).
template <uint G, uint R>
inline void inklingAttentionNax(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                device const float *relbias, device const float *sinks, device float *o,
                                constant InklingAttentionParams &p, uint2 group, uint tid, uint simd, uint lane,
                                threadgroup half *kv, threadgroup float *sc,
                                threadgroup half *pr, threadgroup float *stats, threadgroup atomic_uint *rescale, threadgroup float *cb) {
  using namespace mpp::tensor_ops;
  (void)simd;
  (void)lane;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  // Q tile [M][D] from the half copy (inkling_q_half_nax: [kv head][rows][G][128])
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f; // the zero sink logit
    rowSum[i] = 1.0f;
  }
  if (tid < 16u)
    cb[tid] = JustFitTQ4Codebook[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values = tensor(kv, dextents<int, 2>{N, D}, array<int, 2>{1, N});
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(values), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (running.is_valid_element(i))
      running[i] = 0.0f;
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  // softmax lanes: fused rows tid / 4 + 64 pass, 8 keys from sc0
  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes], rq[Passes][16];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
    for (uint k = 0; k < 16u; ++k)
      rq[ps][k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;
  }
  for (uint page = keyFirst / N; page <= lastPos / N; ++page) {
    const uint k0 = page * N;
    // the page's words and norms (a 32-key page is one KV page: one table read)
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
    // K page, token-major [N][D]
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half *dst = kv + j * D + w * 8u;
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uint word = kWords[vec * 16u + w];
        const float nrm = float(kNorms[vec]) * 0.125f;
        for (uint e = 0; e < 8u; ++e)
          dst[e] = half(cb[(word >> (e * 4u)) & 15u] * nrm);
      } else {
        for (uint e = 0; e < 8u; ++e)
          dst[e] = half(0.0f);
      }
    }
    if (tid == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto keys = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keys), float>();
      auto keySlice = keys.slice<D, N>(0, 0);
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M)
        break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      for (uint c = 0; c < 8u; ++c) {
        const uint kp = k0 + sc0 + c;
        float sv = -INFINITY;
        if (srowLive && kp <= spos && kp >= sfirst) {
          sv = sc[sf * N + sc0 + c] * p.scale - sink;
          const uint dist = spos - kp;
          if (dist < p.extent) {
            float b = 0;
            for (uint k = 0; k < 16u; ++k)
              b += rq[ps][k] * relbias[dist * p.rel_dim + k];
            sv += b;
          }
        }
        v[c] = sv;
        mx = max(mx, sv);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        pr[sf * N + sc0 + c] = half(e);
        psum += e;
      }
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(rescale, 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    // V page, dimension-major [D][N]
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uint word = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift)[vec * 16u + w];
        const float nrm = float(reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift)[vec]);
        for (uint e = 0; e < 8u; ++e)
          kv[(w * 8u + e) * N + j] = half(cb[(word >> (e * 4u)) & 15u] * nrm);
      } else {
        for (uint e = 0; e < 8u; ++e)
          kv[(w * 8u + e) * N + j] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto valueSlice = values.slice<N, D>(0, 0);
    pv.run(probSlice, valueSlice, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}
template <uint G, uint R>
inline void inklingAttentionNaxSplit(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                device const float *relbias, device const float *sinks, device float *o,
                                constant InklingAttentionParams &p, uint3 group, uint tid, uint simd, uint lane, device float *part,
                                threadgroup half *kv, threadgroup float *sc,
                                threadgroup half *pr, threadgroup float *stats, threadgroup atomic_uint *rescale, threadgroup float *cb) {
  using namespace mpp::tensor_ops;
  (void)simd;
  (void)lane;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  // Q tile [M][D] from the half copy (inkling_q_half_nax: [kv head][rows][G][128])
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = -INFINITY; // a split's partial: the merge adds the zero sink logit
    rowSum[i] = 0.0f;
  }
  if (tid < 16u)
    cb[tid] = JustFitTQ4Codebook[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values = tensor(kv, dextents<int, 2>{N, D}, array<int, 2>{1, N});
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(values), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (running.is_valid_element(i))
      running[i] = 0.0f;
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  // softmax lanes: fused rows tid / 4 + 64 pass, 8 keys from sc0
  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes], rq[Passes][16];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
    for (uint k = 0; k < 16u; ++k)
      rq[ps][k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;
  }
  const uint pFirst = keyFirst / N, pages = lastPos / N + 1u - pFirst, per = (pages + p.splits - 1u) / p.splits;
  const uint pBegin = pFirst + min(pages, group.z * per), pEnd = pFirst + min(pages, group.z * per + per);
  for (uint page = pBegin; page < pEnd; ++page) {
    const uint k0 = page * N;
    // the page's words and norms (a 32-key page is one KV page: one table read)
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
    // K page, token-major [N][D]
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half *dst = kv + j * D + w * 8u;
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uint word = kWords[vec * 16u + w];
        const float nrm = float(kNorms[vec]) * 0.125f;
        for (uint e = 0; e < 8u; ++e)
          dst[e] = half(cb[(word >> (e * 4u)) & 15u] * nrm);
      } else {
        for (uint e = 0; e < 8u; ++e)
          dst[e] = half(0.0f);
      }
    }
    if (tid == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto keys = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keys), float>();
      auto keySlice = keys.slice<D, N>(0, 0);
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M)
        break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      for (uint c = 0; c < 8u; ++c) {
        const uint kp = k0 + sc0 + c;
        float sv = -INFINITY;
        if (srowLive && kp <= spos && kp >= sfirst) {
          sv = sc[sf * N + sc0 + c] * p.scale - sink;
          const uint dist = spos - kp;
          if (dist < p.extent) {
            float b = 0;
            for (uint k = 0; k < 16u; ++k)
              b += rq[ps][k] * relbias[dist * p.rel_dim + k];
            sv += b;
          }
        }
        v[c] = sv;
        mx = max(mx, sv);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        pr[sf * N + sc0 + c] = half(e);
        psum += e;
      }
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(rescale, 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    // V page, dimension-major [D][N]
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uint word = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift)[vec * 16u + w];
        const float nrm = float(reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift)[vec]);
        for (uint e = 0; e < 8u; ++e)
          kv[(w * 8u + e) * N + j] = half(cb[(word >> (e * 4u)) & 15u] * nrm);
      } else {
        for (uint e = 0; e < 8u; ++e)
          kv[(w * 8u + e) * N + j] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto valueSlice = values.slice<N, D>(0, 0);
    pv.run(probSlice, valueSlice, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // partials as inkling_attention_merge reads them: [row][head][split] of (max, sum, 128 outputs)
  (void)o;
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      part[((ulong(row0 + row) * p.heads + head) * p.splits + group.z) * 130u + 2u + d] = running[i];
  }
  for (uint f = tid; f < M; f += 256u) {
    const uint row = f / G, head = kvh * G + f % G;
    if (row < rows) {
      device float *pb = part + ((ulong(row0 + row) * p.heads + head) * p.splits + group.z) * 130u;
      pb[0] = rowMax[f];
      pb[1] = rowSum[f];
    }
  }
}
// inklingAttentionNax over a key-range partition (group.z of p.splits, in
// 32-key pages) writing inkling_attention_merge's partials: verify batches.
#define INKLING_NAXS_KERNEL(G, R)                                                                                 \
  kernel void inkling_attention_naxs_tq4_g##G##_r##R(                                                             \
      device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                       \
      device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],                            \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                         \
      device float *o [[buffer(6)]], device float *part [[buffer(7)]],                                            \
      constant InklingAttentionParams &p [[buffer(8)]],                                                           \
      uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                    \
    (void)reserved;                                                                                               \
    threadgroup half kv[32 * 128];                                                                                \
    threadgroup float sc[R * G * 32];                                                                             \
    threadgroup half pr[R * G * 32];                                                                              \
    threadgroup float stats[3 * R * G];                                                                           \
    threadgroup atomic_uint rescale;                                                                              \
    threadgroup float cb[16];                                                                                     \
    inklingAttentionNaxSplit<G, R>(qh, table, r, relbias, sinks, o, p, group, tid, simd, lane, part, kv, sc, pr,  \
                                   stats, &rescale, cb);                                                          \
  }
INKLING_NAXS_KERNEL(2, 16)
INKLING_NAXS_KERNEL(3, 16)
#undef INKLING_NAXS_KERNEL

#define INKLING_NAX_KERNEL(G, R)                                                                                  \
  kernel void inkling_attention_nax_tq4_g##G##_r##R(                                                              \
      device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                       \
      device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],                            \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                         \
      device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],                            \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                    \
    (void)reserved;                                                                                               \
    threadgroup half kv[32 * 128];                                                                                \
    threadgroup float sc[R * G * 32];                                                                             \
    threadgroup half pr[R * G * 32];                                                                              \
    threadgroup float stats[3 * R * G];                                                                           \
    threadgroup atomic_uint rescale;                                                                              \
    threadgroup float cb[16];                                                                                     \
    inklingAttentionNax<G, R>(qh, table, r, relbias, sinks, o, p, group, tid, simd, lane, kv, sc, pr, stats,       \
                              &rescale, cb);                                                                      \
  }
INKLING_NAX_KERNEL(2, 16)
INKLING_NAX_KERNEL(3, 16)
INKLING_NAX_KERNEL(2, 32)
INKLING_NAX_KERNEL(3, 32)
#undef INKLING_NAX_KERNEL
// The NAX prefill Q copy: rotated f32 query rows to half, [kv head][rows padded to R][G][128].
kernel void inkling_q_half_nax(device const float *q [[buffer(0)]], device half *qh [[buffer(1)]],
                               constant InklingQHalfParams &p [[buffer(2)]], uint index [[thread_position_in_grid]]) {
  const uint R = p.tile_rows, G = p.heads / p.kv_heads, rowsPad = (p.rows + R - 1u) / R * R;
  const uint d = index % 128u, rest = index / 128u, hg = rest % G, rest2 = rest / G, row = rest2 % rowsPad, kvh = rest2 / rowsPad;
  if (kvh >= p.kv_heads)
    return;
  qh[index] = row < p.rows ? half(q[ulong(row) * p.q_stride + (kvh * G + hg) * 128u + d]) : half(0.0f);
}

// TQ4: q rows into the rotated domain in place (key signs, Hadamard), and
// outputs back (Hadamard, value signs, 1/sqrt(128)). One threadgroup of 128
// per (row, head).
kernel void inkling_rotate_q(device float *x [[buffer(0)]], constant InklingClipParams &p [[buffer(1)]],
                             uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  threadgroup float v[128];
  const uint row = group / p.heads, head = group % p.heads;
  device float *xs = x + ulong(row) * p.stride + head * 128u;
  v[d] = xs[d] * justfit_tq4_sign(false, d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  xs[d] = v[d];
}
kernel void inkling_unrotate_o(device float *x [[buffer(0)]], constant InklingClipParams &p [[buffer(1)]],
                               uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  threadgroup float v[128];
  const uint row = group / p.heads, head = group % p.heads;
  device float *xs = x + ulong(row) * p.stride + head * 128u;
  v[d] = xs[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  xs[d] = v[d] * justfit_tq4_sign(true, d) * 0.125f;
}

// bias[row][head][d] = sum_k r[row, head * rel_dim + k] * proj[d][k] for d < extent
kernel void inkling_relbias_table(device const float *r [[buffer(0)]],
                                  device const float *proj [[buffer(1)]],
                                  device float *table [[buffer(2)]],
                                  constant InklingAttentionParams &p [[buffer(3)]],
                                  uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, head = gid.y, row = gid.z;
  if (d >= p.extent || row >= p.rows)
    return;
  device const float *rr = r + ulong(row) * p.r_stride + head * p.rel_dim;
  device const float *pp = proj + ulong(d) * p.rel_dim;
  float b = 0;
  for (uint k = 0; k < p.rel_dim; ++k)
    b += rr[k] * pp[k];
  table[(ulong(row) * p.heads + head) * p.extent + d] = b;
}

// *count -= value: drops the trailing shared-expert tiles of the engine's grouping
kernel void inkling_drop_tiles(device uint *count [[buffer(0)]], constant InklingElementParams &p [[buffer(1)]],
                               uint index [[thread_position_in_grid]]) {
  if (index == 0)
    *count -= uint(p.value);
}

// Analysis: copies `rows` bf16 K (or V) rows of a visit from position `start` to f32.
kernel void inkling_kv_dump(device const JustFitKvPage *table [[buffer(0)]], device float *out [[buffer(1)]],
                            constant InklingKvStoreParams &p [[buffer(2)]], uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  out[index] = float(inklingKvRow(table, p.kv, p.start + row, p.values != 0)[col]);
}

// ---- fused small ops (fewer dispatches per visit) ----
// RMS norm (optional weight) of f32 rows into bf16 rows; one threadgroup of 256 per row.
kernel void inkling_rmsnorm_bf16(device const float *x [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device bfloat *y [[buffer(2)]],
                                 constant InklingNormBf16Params &p [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.storage_rows)
    return;
  device bfloat *ys = y + ulong(row) * p.y_stride;
  if (row >= p.rows) {
    for (uint i = tid; i < p.width; i += 256u)
      ys[i] = bfloat(0.0f);
    return;
  }
  threadgroup float partial[8];
  device const float *xs = x + ulong(row) * p.x_stride;
  float s = 0;
  for (uint i = tid; i < p.width; i += 256u)
    s += xs[i] * xs[i];
  s = simd_sum(s);
  if (lane == 0)
    partial[simd] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < 8u; ++i)
    total += partial[i];
  const float inv = rsqrt(total / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += 256u)
    ys[i] = bfloat(xs[i] * inv * (p.has_weight ? weight[i] : 1.0f));
}

// Three inkling_rmsnorm_bf16 of one shape in one dispatch: grid (storage rows, 3).
kernel void inkling_rmsnorm_bf16_3(device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]],
                                   device const float *x2 [[buffer(2)]], device const float *w0 [[buffer(3)]],
                                   device const float *w1 [[buffer(4)]], device const float *w2 [[buffer(5)]],
                                   device bfloat *y0 [[buffer(6)]], device bfloat *y1 [[buffer(7)]],
                                   device bfloat *y2 [[buffer(8)]], constant InklingNormBf16Params &p [[buffer(9)]],
                                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, j = group.y;
  if (row >= p.storage_rows || j >= 3u)
    return;
  device const float *x = j == 0 ? x0 : j == 1 ? x1 : x2;
  device const float *weight = j == 0 ? w0 : j == 1 ? w1 : w2;
  device bfloat *ys = (j == 0 ? y0 : j == 1 ? y1 : y2) + ulong(row) * p.y_stride;
  if (row >= p.rows) {
    for (uint i = tid; i < p.width; i += 256u)
      ys[i] = bfloat(0.0f);
    return;
  }
  threadgroup float partial[8];
  device const float *xs = x + ulong(row) * p.x_stride;
  float s = 0;
  for (uint i = tid; i < p.width; i += 256u)
    s += xs[i] * xs[i];
  s = simd_sum(s);
  if (lane == 0)
    partial[simd] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < 8u; ++i)
    total += partial[i];
  const float inv = rsqrt(total / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += 256u)
    ys[i] = bfloat(xs[i] * inv * (p.has_weight ? weight[i] : 1.0f));
}

// cat[row] = [rms0(x[row]), rms0(m[row])] as bf16 [rows][2 width]; one threadgroup of 256 per row.
kernel void inkling_norm2_bf16(device const float *x [[buffer(0)]],
                               device const float *m [[buffer(1)]],
                               device bfloat *cat [[buffer(2)]],
                               constant InklingControl2Params &p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float partial[2][8];
  device const float *xs = x + ulong(row) * p.x_stride;
  device const float *ms = m + ulong(row) * p.m_stride;
  float sx = 0, sm = 0;
  for (uint i = tid; i < p.width; i += 256u) {
    sx += xs[i] * xs[i];
    sm += ms[i] * ms[i];
  }
  sx = simd_sum(sx);
  sm = simd_sum(sm);
  if (lane == 0) {
    partial[0][simd] = sx;
    partial[1][simd] = sm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tx = 0, tm = 0;
  for (uint i = 0; i < 8u; ++i) {
    tx += partial[0][i];
    tm += partial[1][i];
  }
  const float ix = rsqrt(tx / float(p.width) + p.eps), im = rsqrt(tm / float(p.width) + p.eps);
  device bfloat *out = cat + ulong(row) * 2u * p.width;
  for (uint i = tid; i < p.width; i += 256u) {
    out[i] = bfloat(xs[i] * ix);
    out[p.width + i] = bfloat(ms[i] * im);
  }
}

// Grid (rank), 256 threads: h[r][c] = bf16(sum_k cat[r][k] w[c][k]) over
// K = 2 width (cat: bf16 [rows][K]; w: f32 [rank][K]).
kernel void inkling_ctrl_down(device const bfloat *cat [[buffer(0)]], device const float *w [[buffer(1)]],
                              device bfloat *h [[buffer(2)]], constant InklingCtrlParams &p [[buffer(3)]],
                              uint c [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint K = 2u * p.width;
  float acc[16];
  for (uint r = 0; r < 16u; ++r)
    acc[r] = 0.0f;
  device const float *wc = w + ulong(c) * K;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const float4 wv = *reinterpret_cast<device const float4 *>(wc + k);
    for (uint r = 0; r < 16u; ++r) {
      if (r >= p.rows)
        break;
      const float4 xv = float4(*reinterpret_cast<device const bfloat4 *>(cat + ulong(r) * K + k));
      acc[r] += dot(wv, xv);
    }
  }
  threadgroup float partial[8][16];
  for (uint r = 0; r < 16u; ++r) {
    if (r >= p.rows)
      break;
    const float a = simd_sum(acc[r]);
    if (lane == 0)
      partial[simd][r] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.rows) {
    float total = 0;
    for (uint i = 0; i < 8u; ++i)
      total += partial[i][tid];
    h[ulong(tid) * p.rank + c] = bfloat(total);
  }
}

// Grid (width / 32), 256 threads (8 simdgroups x 4 columns): G and F of each
// column from h (bf16 [rows][rank]) and the gain|forget weights (f32
// [2 width][rank]), then y = x - tanh(F) x + tanh(G) m (inkling_control2).
kernel void inkling_ctrl_apply(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]],
                               device const bfloat *h [[buffer(2)]], device const float *w [[buffer(3)]],
                               device float *y [[buffer(4)]], constant InklingCtrlParams &p [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint parts = p.rank / 32u; // 1 to 4
  float hv[16][4];
  for (uint r = 0; r < 16u; ++r) {
    if (r >= p.rows)
      break;
    for (uint j = 0; j < 4u; ++j)
      hv[r][j] = j < parts ? float(h[ulong(r) * p.rank + lane + 32u * j]) : 0.0f;
  }
  for (uint i = 0; i < 4u; ++i) {
    const uint c = tg * 32u + simd * 4u + i;
    if (c >= p.width)
      break;
    float gw[4], fw[4];
    for (uint j = 0; j < 4u; ++j) {
      gw[j] = j < parts ? w[ulong(c) * p.rank + lane + 32u * j] : 0.0f;
      fw[j] = j < parts ? w[ulong(p.width + c) * p.rank + lane + 32u * j] : 0.0f;
    }
    for (uint r = 0; r < 16u; ++r) {
      if (r >= p.rows)
        break;
      float g = 0, f = 0;
      for (uint j = 0; j < 4u; ++j) {
        g += gw[j] * hv[r][j];
        f += fw[j] * hv[r][j];
      }
      g = simd_sum(g);
      f = simd_sum(f);
      if (lane == 0) {
        const float av = x[ulong(r) * p.x_stride + c];
        const float bv = m[ulong(r) * p.m_stride + c];
        y[ulong(r) * p.y_stride + c] = av - tanh(f) * av + tanh(g) * bv;
      }
    }
  }
}

// Grid (rows, n), 256 threads: cat[j][row] = [bf16(norm x), bf16(norm m)]
// (inkling_norm2_bf16 per control).
kernel void inkling_ctrlb_norm(device const float *heap [[buffer(0)]], device bfloat *cat [[buffer(1)]],
                               constant InklingCtrlBatchParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x, j = group.y;
  if (row >= p.rows || j >= p.n)
    return;
  threadgroup float partial[2][8];
  device const float *xs = heap + p.x_off[j] + ulong(row) * p.x_stride;
  device const float *ms = heap + p.m_off[j] + ulong(row) * p.m_stride;
  float sx = 0, sm = 0;
  for (uint i = tid; i < p.width; i += 256u) {
    sx += xs[i] * xs[i];
    sm += ms[i] * ms[i];
  }
  sx = simd_sum(sx);
  sm = simd_sum(sm);
  if (lane == 0) {
    partial[0][simd] = sx;
    partial[1][simd] = sm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tx = 0, tm = 0;
  for (uint i = 0; i < 8u; ++i) {
    tx += partial[0][i];
    tm += partial[1][i];
  }
  const float ix = rsqrt(tx / float(p.width) + p.eps), im = rsqrt(tm / float(p.width) + p.eps);
  device bfloat *out = cat + (ulong(j) * p.rows + row) * 2u * p.width;
  for (uint i = tid; i < p.width; i += 256u) {
    out[i] = bfloat(xs[i] * ix);
    out[p.width + i] = bfloat(ms[i] * im);
  }
}

// Grid (rank / 4, n, 4), 256 threads: four rank columns c of control j over
// quarter z of K = 2 width: hp[z][j][r][c] = sum_k cat[j][r][k] w_j[c][k]
// (f32 partials; inkling_ctrlb_apply adds the quarters in order and rounds to
// bf16).
kernel void inkling_ctrlb_down(device const bfloat *cat [[buffer(0)]], device float *hp [[buffer(1)]],
                               device const float *w0 [[buffer(2)]], device const float *w1 [[buffer(3)]],
                               device const float *w2 [[buffer(4)]], constant InklingCtrlBatchParams &p [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = group.y, c0 = group.x * 4u, K = 2u * p.width, quarter = K / 4u, z = group.z;
  if (j >= p.n)
    return;
  device const float *w = j == 0 ? w0 : j == 1 ? w1 : w2;
  device const bfloat *x = cat + ulong(j) * p.rows * K;
  float acc[4][16];
  for (uint c = 0; c < 4u; ++c)
    for (uint r = 0; r < 16u; ++r)
      acc[c][r] = 0.0f;
  for (uint k = z * quarter + tid * 4u; k < (z + 1u) * quarter; k += 1024u) {
    float4 wv[4];
    for (uint c = 0; c < 4u; ++c)
      wv[c] = *reinterpret_cast<device const float4 *>(w + ulong(c0 + c) * K + k);
    for (uint r = 0; r < 16u; ++r) {
      if (r >= p.rows)
        break;
      const float4 xv = float4(*reinterpret_cast<device const bfloat4 *>(x + ulong(r) * K + k));
      for (uint c = 0; c < 4u; ++c)
        acc[c][r] += dot(wv[c], xv);
    }
  }
  threadgroup float partial[8][4][16];
  for (uint r = 0; r < 16u; ++r) {
    if (r >= p.rows)
      break;
    for (uint c = 0; c < 4u; ++c) {
      const float a = simd_sum(acc[c][r]);
      if (lane == 0)
        partial[simd][c][r] = a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 4u * p.rows) {
    const uint c = tid % 4u, r = tid / 4u;
    float total = 0;
    for (uint i = 0; i < 8u; ++i)
      total += partial[i][c][r];
    hp[((ulong(z) * 3u + j) * p.rows + r) * p.rank + c0 + c] = total;
  }
}

// Grid (width / 32, n), 256 threads: lane l owns column c = 32 group + l of
// control j, simdgroup s rows s, s + 8; G and F of the column from h and the
// gain|forget weights (f32 [2 width][rank]), then y = x - tanh(F) x + tanh(G) m.
kernel void inkling_ctrlb_apply(device float *heap [[buffer(0)]], device const float *hp [[buffer(1)]],
                                device const float *g0 [[buffer(2)]], device const float *g1 [[buffer(3)]],
                                device const float *g2 [[buffer(4)]], constant InklingCtrlBatchParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = group.y, c = group.x * 32u + lane;
  if (j >= p.n)
    return;
  threadgroup float hs[16 * 128];
  for (uint i = tid; i < p.rows * p.rank; i += 256u) {
    float v = 0;
    for (uint z = 0; z < 4u; ++z)
      v += hp[(ulong(z) * 3u + j) * p.rows * p.rank + i];
    hs[i] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= p.width)
    return;
  device const float *w = j == 0 ? g0 : j == 1 ? g1 : g2;
  device const float4 *wg = reinterpret_cast<device const float4 *>(w + ulong(c) * p.rank);
  device const float4 *wf = reinterpret_cast<device const float4 *>(w + ulong(p.width + c) * p.rank);
  for (uint r = simd; r < p.rows; r += 8u) {
    threadgroup const float4 *hr = reinterpret_cast<threadgroup const float4 *>(hs + r * p.rank);
    float gs = 0, fs = 0;
    for (uint k = 0; k < p.rank / 4u; ++k) {
      const float4 hv = hr[k];
      gs += dot(wg[k], hv);
      fs += dot(wf[k], hv);
    }
    const float av = heap[p.x_off[j] + ulong(r) * p.x_stride + c];
    const float bv = heap[p.m_off[j] + ulong(r) * p.m_stride + c];
    heap[p.y_off[j] + ulong(r) * p.y_stride + c] = av - tanh(fs) * av + tanh(gs) * bv;
  }
}

kernel void inkling_ctrlb_down_bw(device const bfloat *cat [[buffer(0)]], device float *hp [[buffer(1)]],
                               device const bfloat *w0 [[buffer(2)]], device const bfloat *w1 [[buffer(3)]],
                               device const bfloat *w2 [[buffer(4)]], constant InklingCtrlBatchParams &p [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = group.y, c0 = group.x * 4u, K = 2u * p.width, quarter = K / 4u, z = group.z;
  if (j >= p.n)
    return;
  device const bfloat *w = j == 0 ? w0 : j == 1 ? w1 : w2;
  device const bfloat *x = cat + ulong(j) * p.rows * K;
  float acc[4][16];
  for (uint c = 0; c < 4u; ++c)
    for (uint r = 0; r < 16u; ++r)
      acc[c][r] = 0.0f;
  for (uint k = z * quarter + tid * 4u; k < (z + 1u) * quarter; k += 1024u) {
    float4 wv[4];
    for (uint c = 0; c < 4u; ++c)
      wv[c] = float4(*reinterpret_cast<device const bfloat4 *>(w + ulong(c0 + c) * K + k));
    for (uint r = 0; r < 16u; ++r) {
      if (r >= p.rows)
        break;
      const float4 xv = float4(*reinterpret_cast<device const bfloat4 *>(x + ulong(r) * K + k));
      for (uint c = 0; c < 4u; ++c)
        acc[c][r] += dot(wv[c], xv);
    }
  }
  threadgroup float partial[8][4][16];
  for (uint r = 0; r < 16u; ++r) {
    if (r >= p.rows)
      break;
    for (uint c = 0; c < 4u; ++c) {
      const float a = simd_sum(acc[c][r]);
      if (lane == 0)
        partial[simd][c][r] = a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 4u * p.rows) {
    const uint c = tid % 4u, r = tid / 4u;
    float total = 0;
    for (uint i = 0; i < 8u; ++i)
      total += partial[i][c][r];
    hp[((ulong(z) * 3u + j) * p.rows + r) * p.rank + c0 + c] = total;
  }
}

// Grid (width / 32, n), 256 threads: lane l owns column c = 32 group + l of
// control j, simdgroup s rows s, s + 8; G and F of the column from h and the
// gain|forget weights (f32 [2 width][rank]), then y = x - tanh(F) x + tanh(G) m.
kernel void inkling_ctrlb_apply_bw(device float *heap [[buffer(0)]], device const float *hp [[buffer(1)]],
                                device const bfloat *g0 [[buffer(2)]], device const bfloat *g1 [[buffer(3)]],
                                device const bfloat *g2 [[buffer(4)]], constant InklingCtrlBatchParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = group.y, c = group.x * 32u + lane;
  if (j >= p.n)
    return;
  threadgroup float hs[16 * 128];
  for (uint i = tid; i < p.rows * p.rank; i += 256u) {
    float v = 0;
    for (uint z = 0; z < 4u; ++z)
      v += hp[(ulong(z) * 3u + j) * p.rows * p.rank + i];
    hs[i] = float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= p.width)
    return;
  device const bfloat *w = j == 0 ? g0 : j == 1 ? g1 : g2;
  device const bfloat4 *wg = reinterpret_cast<device const bfloat4 *>(w + ulong(c) * p.rank);
  device const bfloat4 *wf = reinterpret_cast<device const bfloat4 *>(w + ulong(p.width + c) * p.rank);
  for (uint r = simd; r < p.rows; r += 8u) {
    threadgroup const float4 *hr = reinterpret_cast<threadgroup const float4 *>(hs + r * p.rank);
    float gs = 0, fs = 0;
    for (uint k = 0; k < p.rank / 4u; ++k) {
      const float4 hv = hr[k];
      gs += dot(float4(wg[k]), hv);
      fs += dot(float4(wf[k]), hv);
    }
    const float av = heap[p.x_off[j] + ulong(r) * p.x_stride + c];
    const float bv = heap[p.m_off[j] + ulong(r) * p.m_stride + c];
    heap[p.y_off[j] + ulong(r) * p.y_stride + c] = av - tanh(fs) * av + tanh(gs) * bv;
  }
}

// y = x - tanh(f) x + tanh(g) m, g and f the two column halves of gf.
kernel void inkling_control2(device const float *x [[buffer(0)]],
                             device const float *m [[buffer(1)]],
                             device const float *gf [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             constant InklingControl2Params &p [[buffer(4)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  const float av = x[ulong(row) * p.x_stride + col];
  const float bv = m[ulong(row) * p.m_stride + col];
  device const float *r = gf + ulong(row) * p.gf_stride;
  y[ulong(row) * p.y_stride + col] = av - tanh(r[p.width + col]) * av + tanh(r[col]) * bv;
}

// y (bf16 rows of bf16_stride, zero past rows up to storage_rows) = a * sigmoid(b)
kernel void inkling_sigmoid_mul_bf16(device const float *a [[buffer(0)]],
                                     device const float *b [[buffer(1)]],
                                     device bfloat *y [[buffer(2)]],
                                     constant InklingGateBf16Params &p [[buffer(3)]],
                                     uint index [[thread_position_in_grid]]) {
  if (index >= p.storage_rows * p.width)
    return;
  const uint row = index / p.width, col = index % p.width;
  float v = 0.0f;
  if (row < p.rows) {
    const float bv = b[ulong(row) * p.b_stride + col];
    v = a[ulong(row) * p.a_stride + col] / (1.0f + exp(-bv));
  }
  y[ulong(row) * p.y_stride + col] = bfloat(v);
}

// After a tree verify: the accepted path's KV rows (positions start +
// path[i]) move to start + i, K and V, every head; one thread a (head, unit)
// walks the path in order (a row moves only after it was read).
kernel void inkling_kv_gather(device const JustFitKvPage *table [[buffer(0)]],
                              constant InklingKvGatherParams &p [[buffer(1)]],
                              uint index [[thread_position_in_grid]]) {
  const bool tq4 = p.kv.scale_bytes != 0u;
  // per head: 16 words + the norm (TQ4), or 64 bfloat pairs (bf16), K then V
  const uint units = tq4 ? 17u : 64u;
  if (index >= 2u * p.heads * units)
    return;
  const bool values = index >= p.heads * units;
  const uint head = (index % (p.heads * units)) / units, unit = index % units;
  for (uint i = 1; i < p.path.count; ++i) {
    const uint from = p.start + p.path.path[i], to = p.start + i;
    if (from == to)
      continue;
    if (tq4) {
      if (unit < 16u)
        inklingTq4Words(table, p.kv, to, head, p.heads, 16u, values)[unit] =
            inklingTq4Words(table, p.kv, from, head, p.heads, 16u, values)[unit];
      else
        *inklingTq4Norm(table, p.kv, to, head, p.heads, values) = *inklingTq4Norm(table, p.kv, from, head, p.heads, values);
    } else {
      device bfloat *dst = inklingKvRow(table, p.kv, to, values) + head * 128u + unit * 2u;
      device const bfloat *src = inklingKvRow(table, p.kv, from, values) + head * 128u + unit * 2u;
      dst[0] = src[0];
      dst[1] = src[1];
    }
  }
}
// The accepted path's rows of a [rows][width] float tensor to rows 0 .. count.
kernel void inkling_rows_gather(device float *rows [[buffer(0)]],
                                constant InklingRowsGatherParams &p [[buffer(1)]],
                                uint col [[thread_position_in_grid]]) {
  if (col >= p.width)
    return;
  for (uint i = 1; i < p.path.count; ++i)
    if (p.path.path[i] != i)
      rows[ulong(i) * p.width + col] = rows[ulong(p.path.path[i]) * p.width + col];
}

kernel void inkling_kv_range_dump(device const JustFitKvPage *table [[buffer(0)]], device uint *out [[buffer(1)]],
                                  constant InklingKvRangeDumpParams &p [[buffer(2)]],
                                  uint index [[thread_position_in_grid]]) {
  const uint perKey = 2u * p.heads * 17u;
  if (index >= p.count * perKey)
    return;
  const uint i = index / perKey, rem = index % perKey;
  const bool values = rem >= p.heads * 17u;
  const uint head = (rem % (p.heads * 17u)) / 17u, unit = rem % 17u, pos = p.start + i;
  out[index] = unit < 16u ? inklingTq4Words(table, p.kv, pos, head, p.heads, 16u, values)[unit]
                          : uint(as_type<ushort>(*inklingTq4Norm(table, p.kv, pos, head, p.heads, values)));
}

kernel void inkling_tree_kv_dump(device const JustFitKvPage *table [[buffer(0)]],
                                 device uint *out [[buffer(1)]],
                                 constant InklingKvDumpParams &p [[buffer(2)]],
                            uint index [[thread_position_in_grid]]) {
  const bool tq4 = p.kv.scale_bytes != 0u;
  const uint units = tq4 ? 17u : 64u, perRow = 2u * p.heads * units;
  if (index >= p.rows.count * perRow)
    return;
  const uint i = index / perRow, rem = index % perRow;
  const bool values = rem >= p.heads * units;
  const uint head = (rem % (p.heads * units)) / units, unit = rem % units;
  const uint pos = p.start + p.rows.path[i];
  if (tq4) {
    out[index] = unit < 16u ? inklingTq4Words(table, p.kv, pos, head, p.heads, 16u, values)[unit]
                            : uint(as_type<ushort>(*inklingTq4Norm(table, p.kv, pos, head, p.heads, values)));
  } else {
    device const ushort *row = reinterpret_cast<device const ushort *>(inklingKvRow(table, p.kv, pos, values) + head * 128u);
    out[index] = uint(row[unit * 2u]) | (uint(row[unit * 2u + 1u]) << 16);
  }
}

// NAX V3-EXACT: Token-major V (zero bank conflict) + 4 barriers/page + hoisted bias/interior
// + 256-entry pair LUT, WITH exact FP32 scale multiply (matching stock nax half(cb * nrm))
// and exact exp() (no fast::exp).
template <uint G, uint R>
inline void inklingAttentionNaxV3Exact(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                       device const float *relbias, device const float *sinks, device float *o,
                                       constant InklingAttentionParams &p, uint2 group, uint tid,
                                       threadgroup half *kv, threadgroup float *sc,
                                       threadgroup half *pr, threadgroup float *stats, threadgroup atomic_uint *rescale, threadgroup float2 *cb2) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f;
    rowSum[i] = 1.0f;
  }
  cb2[tid] = float2(JustFitTQ4Codebook[tid & 15u], JustFitTQ4Codebook[tid >> 4]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values.slice<D, N>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes], rq[Passes][16];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
    for (uint k = 0; k < 16u; ++k)
      rq[ps][k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;
  }
  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  for (uint page = pBegin; page <= pEnd; ++page) {
    if (page > pBegin)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = page * N;
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(kWords[vec * 16u + w]);
        const float nrm = float(kNorms[vec]) * 0.125f;
        dst4[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        dst4[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
      }
    }
    if (tid == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto keys = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto keySlice = keys.slice<D, N>(0, 0);
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keySlice), float>();
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool pageMaybeBias = (k0 + 31u + p.extent) > firstPos;
    const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
    const bool pageInterior = (k0 + 31u) <= firstPos && k0 >= lastKeyFirst;
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M)
        break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += rq[ps][k] * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(rescale, 1u, memory_order_relaxed);
      }
    }
    device const uint *vWords = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
    device const half *vNorms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(vWords[vec * 16u + w]);
        const float nrm = float(vNorms[vec]);
        dst4[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        dst4[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    pv.run(probSlice, valueSlice0, running);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}

#define INKLING_NAX_V3E_KERNEL(G, R)                                                                                \
  kernel void inkling_attention_naxv3e_tq4_g##G##_r##R(                                                             \
      device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                         \
      device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],                              \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                           \
      device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],                              \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                     \
    (void)reserved;                                                                                                 \
    threadgroup half kv[32 * 128];                                                                                  \
    threadgroup float sc[R * G * 32];                                                                               \
    threadgroup half pr[R * G * 32];                                                                                \
    threadgroup float stats[3 * R * G];                                                                             \
    threadgroup atomic_uint rescale;                                                                                \
    threadgroup float2 cb2[256];                                                                                     \
    inklingAttentionNaxV3Exact<G, R>(qh, table, r, relbias, sinks, o, p, group, tid, kv, sc, pr, stats, &rescale, cb2); \
  }
INKLING_NAX_V3E_KERNEL(2, 16)
INKLING_NAX_V3E_KERNEL(3, 16)
INKLING_NAX_V3E_KERNEL(3, 32)
#undef INKLING_NAX_V3E_KERNEL


// =========================================================================
// M4 OPT4 ZERO-DRIFT KERNELS:
//  1. inklingAttentionNaxV3DB: 2-barrier/page double-buffered kv_k + kv_v,
//     no rq[Passes][16] register bloat, prefetch V[p]+K[p+1] before softmax.
//  2. inklingAttentionNaxV3NoRq: single-buffered R=32 without rq reg bloat.
//  3. inkling_rotate_q_half_nax: fused rotate_q + q_half_nax.
//  4. inkling_unrotate_o_gate_bf16: fused unrotate_o + sigmoid_mul_bf16.
//  5. inkling_from_bf16_multi_v4, inkling_combine_grouped_v4, inkling_control2_v4.
// =========================================================================

template <uint G, uint R, bool UseCb2>
inline void inklingAttentionNaxV3DB(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                    device const float *relbias, device const float *sinks, device float *o,
                                    constant InklingAttentionParams &p, uint2 group, uint tid,
                                    threadgroup half *kv_k, threadgroup half *kv_v,
                                    threadgroup float *sc, threadgroup half *pr,
                                    threadgroup float *stats, threadgroup atomic_uint *rescale,
                                    threadgroup float2 *cb2, threadgroup float *cb1) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats;
  threadgroup float *rowSum = stats + M;
  threadgroup float *prevScale0 = stats + 2 * M;
  threadgroup float *prevScale1 = stats + 3 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;

  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f;
    rowSum[i] = 1.0f;
  }
  if constexpr (UseCb2) {
    cb2[tid] = float2(JustFitTQ4Codebook[tid & 15u], JustFitTQ4Codebook[tid >> 4]);
  } else {
    if (tid < 16u) cb1[tid] = JustFitTQ4Codebook[tid];
  }
  if (tid < 2u) {
    atomic_store_explicit(&rescale[tid], 0u, memory_order_relaxed);
  }

  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);

  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto unpack2 = [&](uchar b, float nrm) -> half2 {
    if constexpr (UseCb2) {
      return half2(cb2[b] * nrm);
    } else {
      return half2(float2(cb1[b & 15u], cb1[b >> 4]) * nrm);
    }
  };

  // Preload K[pBegin] into kv_k
  {
    const uint k0 = pBegin * N;
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv_k + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(kWords[vec * 16u + w]);
        const float nrm = float(kNorms[vec]) * 0.125f;
        dst4[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        dst4[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  auto keys = tensor(kv_k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto keySlice = keys.slice<D, N>(0, 0);
  auto values = tensor(kv_v, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice = values.slice<D, N>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;

  for (uint page = pBegin; page <= pEnd; ++page) {
    const uint cur = page & 1u, nxt = cur ^ 1u;
    threadgroup float *prevScaleCur = cur ? prevScale1 : prevScale0;

    // 1) QK^T using kv_k[page] -> sc
    {
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keySlice), float>();
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    // Barrier 1: sc ready; kv_k[page] consumed; prev iter pv.run finished so kv_v, pr, prevScale[nxt], rescale[nxt] free.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Issue global loads for V[page] and K[page+1] into registers BEFORE softmax ALU
    const uint k0 = page * N;
    uint vw0 = 0, vw1 = 0, nkw0 = 0, nkw1 = 0;
    half vn0 = 0.0h, vn1 = 0.0h, nkn0 = 0.0h, nkn1 = 0.0h;
    const uint j0 = tid / 16u, w0 = tid % 16u;
    const uint j1 = (tid + 256u) / 16u, w1 = (tid + 256u) % 16u;
    const bool vLive0 = (k0 + j0) <= lastPos;
    const bool vLive1 = (k0 + j1) <= lastPos;
    {
      uint pageIndex;
      device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
      device const uint *vWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes + valueShift);
      device const half *vNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes + valueShift);
      if (vLive0) {
        const ulong vec = ulong(j0) * p.kv_heads + kvh;
        vw0 = vWords[vec * 16u + w0];
        vn0 = vNorms[vec];
      }
      if (vLive1) {
        const ulong vec = ulong(j1) * p.kv_heads + kvh;
        vw1 = vWords[vec * 16u + w1];
        vn1 = vNorms[vec];
      }
    }
    const bool hasNext = page < pEnd;
    const uint nk0 = (page + 1u) * N;
    const bool kLive0 = hasNext && ((nk0 + j0) <= lastPos);
    const bool kLive1 = hasNext && ((nk0 + j1) <= lastPos);
    if (hasNext) {
      uint nPageIndex;
      device uchar *nExtent = inklingTq4Extent(table, nk0, nPageIndex);
      device const uint *nkWords = reinterpret_cast<device const uint *>(nExtent + p.kv.layer_offset + ulong(nPageIndex) * p.kv.data_bytes);
      device const half *nkNorms = reinterpret_cast<device const half *>(nExtent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(nPageIndex) * p.kv.scale_bytes);
      if (kLive0) {
        const ulong vec = ulong(j0) * p.kv_heads + kvh;
        nkw0 = nkWords[vec * 16u + w0];
        nkn0 = nkNorms[vec];
      }
      if (kLive1) {
        const ulong vec = ulong(j1) * p.kv_heads + kvh;
        nkw1 = nkWords[vec * 16u + w1];
        nkn1 = nkNorms[vec];
      }
    }

    // 3) Reset next rescale flag & run exact online softmax while V/K loads land
    if (tid == 0u)
      atomic_store_explicit(&rescale[nxt], 0u, memory_order_relaxed);

    const bool pageInterior = (k0 >= lastKeyFirst) && (k0 + N - 1u <= firstPos);
    const bool pageMaybeBias = (p.extent > 0u) && (k0 + N + p.extent > firstPos);
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M) break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        const uint shead = kvh * G + sf % G;
        device const float *rr = (srowLive && pageMaybeBias) ? (r + ulong(row0 + srow) * p.r_stride + shead * p.rel_dim) : nullptr;
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += (k < p.rel_dim ? rr[k] : 0.0f) * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0u) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScaleCur[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(&rescale[cur], 1u, memory_order_relaxed);
      }
    }

    // 4) Unpack already-prefetched V[page] into kv_v and K[page+1] into kv_k
    {
      threadgroup half4 *vd0 = reinterpret_cast<threadgroup half4 *>(kv_v + j0 * D + w0 * 8u);
      if (vLive0) {
        const uchar4 b = as_type<uchar4>(vw0);
        const float nrm = float(vn0);
        vd0[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        vd0[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else {
        vd0[0] = half4(0.0h); vd0[1] = half4(0.0h);
      }
      threadgroup half4 *vd1 = reinterpret_cast<threadgroup half4 *>(kv_v + j1 * D + w1 * 8u);
      if (vLive1) {
        const uchar4 b = as_type<uchar4>(vw1);
        const float nrm = float(vn1);
        vd1[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        vd1[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else {
        vd1[0] = half4(0.0h); vd1[1] = half4(0.0h);
      }
    }
    if (hasNext) {
      threadgroup half4 *kd0 = reinterpret_cast<threadgroup half4 *>(kv_k + j0 * D + w0 * 8u);
      if (kLive0) {
        const uchar4 b = as_type<uchar4>(nkw0);
        const float nrm = float(nkn0) * 0.125f;
        kd0[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        kd0[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else {
        kd0[0] = half4(0.0h); kd0[1] = half4(0.0h);
      }
      threadgroup half4 *kd1 = reinterpret_cast<threadgroup half4 *>(kv_k + j1 * D + w1 * 8u);
      if (kLive1) {
        const uchar4 b = as_type<uchar4>(nkw1);
        const float nrm = float(nkn1) * 0.125f;
        kd1[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        kd1[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else {
        kd1[0] = half4(0.0h); kd1[1] = half4(0.0h);
      }
    }

    // Barrier 2: pr, kv_v[page], kv_k[page+1], prevScaleCur, rescale[cur], and cleared rescale[nxt] are ready.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5) Rescale running and PV using kv_v[page] — NO Barrier 3 needed before next qk.run!
    if (atomic_load_explicit(&rescale[cur], memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScaleCur[running.get_multidimensional_index(i)[1]];
      }
    }
    pv.run(probSlice, valueSlice, running);
  }

  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}

kernel void inkling_attention_naxv3db_tq4_g3_r16(
    device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],
    device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)reserved;
  threadgroup half kv_k[32 * 128];
  threadgroup half kv_v[32 * 128];
  threadgroup float sc[16 * 3 * 32];
  threadgroup half pr[16 * 3 * 32];
  threadgroup float stats[4 * 16 * 3];
  threadgroup atomic_uint rescale[2];
  threadgroup float2 cb2[256];
  threadgroup float cb1[1];
  inklingAttentionNaxV3DB<3, 16, true>(qh, table, r, relbias, sinks, o, p, group, tid, kv_k, kv_v, sc, pr, stats, rescale, cb2, cb1);
}

kernel void inkling_attention_naxv3db_tq4_g3_r24(
    device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],
    device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)reserved;
  threadgroup half kv_k[32 * 128];
  threadgroup half kv_v[32 * 128];
  threadgroup float sc[24 * 3 * 32];
  threadgroup half pr[24 * 3 * 32];
  threadgroup float stats[4 * 24 * 3];
  threadgroup atomic_uint rescale[2];
  threadgroup float2 cb2[1];
  threadgroup float cb1[16];
  inklingAttentionNaxV3DB<3, 24, false>(qh, table, r, relbias, sinks, o, p, group, tid, kv_k, kv_v, sc, pr, stats, rescale, cb2, cb1);
}

// Single-buffered V3E without rq[Passes][16] register bloat (for R=32 M=96 on Apple9)
template <uint G, uint R>
inline void inklingAttentionNaxV3NoRq(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                      device const float *relbias, device const float *sinks, device float *o,
                                      constant InklingAttentionParams &p, uint2 group, uint tid,
                                      threadgroup half *kv, threadgroup float *sc,
                                      threadgroup half *pr, threadgroup float *stats, threadgroup atomic_uint *rescale, threadgroup float2 *cb2) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f;
    rowSum[i] = 1.0f;
  }
  cb2[tid] = float2(JustFitTQ4Codebook[tid & 15u], JustFitTQ4Codebook[tid >> 4]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values.slice<D, N>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
  }
  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  for (uint page = pBegin; page <= pEnd; ++page) {
    if (page > pBegin)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = page * N;
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(kWords[vec * 16u + w]);
        const float nrm = float(kNorms[vec]) * 0.125f;
        dst4[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        dst4[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
      }
    }
    if (tid == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(valueSlice0), float>();
      qk.run(querySlice, valueSlice0, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j0 = tid / 16u, w0 = tid % 16u;
    const uint j1 = (tid + 256u) / 16u, w1 = (tid + 256u) % 16u;
    const bool vLive0 = (k0 + j0) <= lastPos, vLive1 = (k0 + j1) <= lastPos;
    uint vw0 = 0, vw1 = 0; half vn0 = 0.0h, vn1 = 0.0h;
    device const uint *vWords = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
    device const half *vNorms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
    if (vLive0) { const ulong vec = ulong(j0) * p.kv_heads + kvh; vw0 = vWords[vec * 16u + w0]; vn0 = vNorms[vec]; }
    if (vLive1) { const ulong vec = ulong(j1) * p.kv_heads + kvh; vw1 = vWords[vec * 16u + w1]; vn1 = vNorms[vec]; }

    const bool pageInterior = (k0 >= lastKeyFirst) && (k0 + N - 1u <= firstPos);
    const bool pageMaybeBias = (p.extent > 0u) && (k0 + N + p.extent > firstPos);
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M) break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        const uint shead = kvh * G + sf % G;
        device const float *rr = (srowLive && pageMaybeBias) ? (r + ulong(row0 + srow) * p.r_stride + shead * p.rel_dim) : nullptr;
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += (k < p.rel_dim ? rr[k] : 0.0f) * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0u) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(rescale, 1u, memory_order_relaxed);
      }
    }
    {
      threadgroup half4 *vd0 = reinterpret_cast<threadgroup half4 *>(kv + j0 * D + w0 * 8u);
      if (vLive0) { const uchar4 b = as_type<uchar4>(vw0); const float nrm = float(vn0); vd0[0] = half4(half2(cb2[b.x]*nrm), half2(cb2[b.y]*nrm)); vd0[1] = half4(half2(cb2[b.z]*nrm), half2(cb2[b.w]*nrm)); }
      else { vd0[0] = half4(0.0h); vd0[1] = half4(0.0h); }
      threadgroup half4 *vd1 = reinterpret_cast<threadgroup half4 *>(kv + j1 * D + w1 * 8u);
      if (vLive1) { const uchar4 b = as_type<uchar4>(vw1); const float nrm = float(vn1); vd1[0] = half4(half2(cb2[b.x]*nrm), half2(cb2[b.y]*nrm)); vd1[1] = half4(half2(cb2[b.z]*nrm), half2(cb2[b.w]*nrm)); }
      else { vd1[0] = half4(0.0h); vd1[1] = half4(0.0h); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    pv.run(probSlice, valueSlice0, running);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}

kernel void inkling_attention_naxv3nr_tq4_g3_r32(
    device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],
    device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)reserved;
  threadgroup half kv[32 * 128];
  threadgroup float sc[32 * 3 * 32];
  threadgroup half pr[32 * 3 * 32];
  threadgroup float stats[3 * 32 * 3];
  threadgroup atomic_uint rescale;
  threadgroup float2 cb2[256];
  inklingAttentionNaxV3NoRq<3, 32>(qh, table, r, relbias, sinks, o, p, group, tid, kv, sc, pr, stats, &rescale, cb2);
}

// Fused inkling_rotate_q + inkling_q_half_nax
kernel void inkling_rotate_q_half_nax(device const float *q [[buffer(0)]], device half *qh [[buffer(1)]],
                                      constant InklingQHalfParams &p [[buffer(2)]],
                                      uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint R = p.tile_rows, G = p.heads / p.kv_heads, rowsPad = (p.rows + R - 1u) / R * R;
  const uint row = group / p.heads, head = group % p.heads;
  const uint kvh = head / G, hg = head % G;
  const ulong outIdx = ((ulong(kvh) * rowsPad + row) * G + hg) * 128u + d;
  if (row >= p.rows) {
    qh[outIdx] = half(0.0f);
    return;
  }
  threadgroup float v[128];
  v[d] = q[ulong(row) * p.q_stride + head * 128u + d] * justfit_tq4_sign(false, d);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  qh[outIdx] = half(v[d]);
}

// Fused inkling_unrotate_o + inkling_sigmoid_mul_bf16
kernel void inkling_unrotate_o_gate_bf16(device const float *o [[buffer(0)]],
                                         device const float *gate [[buffer(1)]],
                                         device bfloat *y [[buffer(2)]],
                                         constant InklingGateBf16Params &p [[buffer(3)]],
                                         uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint heads = p.width / 128u;
  const uint row = group / heads, head = group % heads;
  const uint col = head * 128u + d;
  if (row >= p.rows) {
    if (row < p.storage_rows)
      y[ulong(row) * p.y_stride + col] = bfloat(0.0f);
    return;
  }
  threadgroup float v[128];
  v[d] = o[ulong(row) * p.a_stride + col];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inklingFwht128(v, d);
  const float u = v[d] * justfit_tq4_sign(true, d) * 0.125f;
  const float gv = gate[ulong(row) * p.b_stride + col];
  y[ulong(row) * p.y_stride + col] = bfloat(u / (1.0f + exp(-gv)));
}

// Vectorized 2D inkling_from_bf16_multi_v4: bfloat4 -> float4
kernel void inkling_from_bf16_multi_v4(device const bfloat4 *x [[buffer(0)]], device float4 *heap [[buffer(1)]],
                                       constant InklingCastMultiParams &p [[buffer(2)]],
                                       uint2 gid [[thread_position_in_grid]]) {
  const uint total4 = p.total >> 2;
  const uint c4 = gid.x, row = gid.y;
  if (c4 >= total4 || row >= p.rows)
    return;
  const uint c = c4 << 2;
  uint t = 0;
  while (t + 1 < p.targets && c >= p.start[t + 1])
    ++t;
  const uint j4 = (c - p.start[t]) >> 2;
  const bfloat4 v = x[ulong(row) * (p.bf16_stride >> 2) + (p.src[t] >> 2) + j4];
  heap[(p.dst[t] >> 2) + ulong(row) * (p.dst_stride[t] >> 2) + j4] = float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

// Vectorized 2D inkling_combine_grouped_v4: bfloat4 -> float4, TG route cache
kernel void inkling_combine_grouped_v4(device const bfloat4 *e [[buffer(0)]],
                                       device const uint *route_rows [[buffer(1)]],
                                       device const float *weights [[buffer(2)]],
                                       device float4 *y [[buffer(3)]],
                                       constant InklingRouteParams &p [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.y;
  const uint width4 = p.width >> 2;
  const uint col4 = group.x * 256u + tid;
  threadgroup uint rr[16];
  threadgroup float rw[16];
  if (tid < p.top_k) {
    const uint slot = row * p.routes_per_row + tid;
    rr[tid] = route_rows[slot];
    rw[tid] = weights[slot];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (col4 >= width4 || row >= p.rows)
    return;
  float4 acc = float4(0.0f);
  for (uint j = 0; j < p.top_k; ++j) {
    const bfloat4 v = e[ulong(rr[j]) * width4 + col4];
    const float w = rw[j];
    acc += float4(w * float(v.x), w * float(v.y), w * float(v.z), w * float(v.w));
  }
  y[ulong(row) * width4 + col4] = acc;
}

// Vectorized 2D inkling_control2_v4: float4
kernel void inkling_control2_v4(device const float4 *x [[buffer(0)]],
                                device const float4 *m [[buffer(1)]],
                                device const float4 *gf [[buffer(2)]],
                                device float4 *y [[buffer(3)]],
                                constant InklingControl2Params &p [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint width4 = p.width >> 2;
  const uint c4 = gid.x, row = gid.y;
  if (c4 >= width4 || row >= p.rows)
    return;
  const float4 av = x[ulong(row) * (p.x_stride >> 2) + c4];
  const float4 bv = m[ulong(row) * (p.m_stride >> 2) + c4];
  device const float4 *r = gf + ulong(row) * (p.gf_stride >> 2);
  const float4 gv = r[c4];
  const float4 fv = r[width4 + c4];
  y[ulong(row) * (p.y_stride >> 2) + c4] = float4(
      av.x - tanh(fv.x) * av.x + tanh(gv.x) * bv.x,
      av.y - tanh(fv.y) * av.y + tanh(gv.y) * bv.y,
      av.z - tanh(fv.z) * av.z + tanh(gv.z) * bv.z,
      av.w - tanh(fv.w) * av.w + tanh(gv.w) * bv.w);
}

// Compact <16KB TG mem V3E (R=16, G=3): aliases pr inside sc, uses cb1[16], no rq reg array.
kernel void inkling_attention_naxv3c_tq4_g3_r16(
    device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],
    device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)reserved;
  using namespace mpp::tensor_ops;
  constexpr uint G = 3, R = 16;
  constexpr ushort M = R * G, N = 32, D = 128;
  threadgroup half kv[32 * 128];       // 8192 B
  threadgroup float sc[M * 32];        // 6144 B (also holds pr[M*32] = 3072 B after softmax read)
  threadgroup float stats[3 * M];      // 576 B
  threadgroup atomic_uint rescale;     // 4 B
  threadgroup float cb1[16];           // 64 B -> Total = 14,980 B (< 16 KB!)
  threadgroup half *pr = reinterpret_cast<threadgroup half *>(sc);

  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) { rowMax[i] = 0.0f; rowSum[i] = 1.0f; }
  if (tid < 16u) cb1[tid] = JustFitTQ4Codebook[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  auto values = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values.slice<D, N>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;

  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
  const uint sc0 = (tid % 4u) * 8u;
  const uint sf = tid / 4u;
  const uint srow = sf / G, shead = kvh * G + sf % G;
  const bool liveRow = (sf < M) && (srow < rows);
  const float sink = liveRow ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  auto unpack2 = [&](uchar b, float nrm) -> half2 { return half2(float2(cb1[b & 15u], cb1[b >> 4]) * nrm); };

  for (uint page = pBegin; page <= pEnd; ++page) {
    if (page > pBegin)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = page * N;
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(kWords[vec * 16u + w]);
        const float nrm = float(kNorms[vec]) * 0.125f;
        dst4[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        dst4[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else { dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); }
    }
    if (tid == 0) atomic_store_explicit(&rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(valueSlice0), float>();
      qk.run(querySlice, valueSlice0, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute p8 in registers while reading sc, AND load V into kv
    half p8[8];
    if (sf < M) {
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const bool pageMaybeBias = (k0 + 31u + p.extent) > firstPos;
      const bool pageInterior = (k0 + 31u) <= firstPos && k0 >= lastKeyFirst;
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && liveRow) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        device const float *rr = (liveRow && pageMaybeBias) ? (r + ulong(row0 + srow) * p.r_stride + shead * p.rel_dim) : nullptr;
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (liveRow && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += (k < p.rel_dim ? rr[k] : 0.0f) * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0u) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f) atomic_store_explicit(&rescale, 1u, memory_order_relaxed);
      }
    }
    // Load V into kv while all threads finish reading sc
    device const uint *vWords = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
    device const half *vNorms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(kv + j * D + w * 8u);
      if (kp <= lastPos) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uchar4 b = as_type<uchar4>(vWords[vec * 16u + w]);
        const float nrm = float(vNorms[vec]);
        dst4[0] = half4(unpack2(b.x, nrm), unpack2(b.y, nrm));
        dst4[1] = half4(unpack2(b.z, nrm), unpack2(b.w, nrm));
      } else { dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); }
    }
    // Barrier so all sc reads are done before writing pr into sc
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sf < M) {
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i)) continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    pv.run(probSlice, valueSlice0, running);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i)) continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows) o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}

// Exact V3E-1 (20.0 KB TG mem, 2 TGs/core on Apple9) + register prefetch of V[page] before softmax and K[page+1] before pv.run.
kernel void inkling_attention_naxv3ep_tq4_g3_r16(
    device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],
    device float *o [[buffer(6)]], constant InklingAttentionParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)reserved;
  using namespace mpp::tensor_ops;
  constexpr uint G = 3, R = 16;
  constexpr ushort M = R * G, N = 32, D = 128;
  threadgroup half kv[32 * 128];
  threadgroup float sc[R * G * 32];
  threadgroup half pr[R * G * 32];
  threadgroup float stats[3 * R * G];
  threadgroup atomic_uint rescale;
  threadgroup float2 cb2[256];

  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f;
    rowSum[i] = 1.0f;
  }
  cb2[tid] = float2(JustFitTQ4Codebook[tid & 15u], JustFitTQ4Codebook[tid >> 4]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values.slice<D, N>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;

  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
  const uint sc0 = (tid % 4u) * 8u;
  const uint sf = tid / 4u, srow = sf / G, shead = kvh * G + sf % G;
  const bool live = sf < M && srow < rows;
  const float sinkP = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
  float rq[16];
  for (uint k = 0; k < 16u; ++k)
    rq[k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;

  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  const uint j0 = tid / 16u, w0 = tid % 16u;
  const uint j1 = (tid + 256u) / 16u, w1 = (tid + 256u) % 16u;
  const ulong vec0 = ulong(j0) * p.kv_heads + kvh;
  const ulong vec1 = ulong(j1) * p.kv_heads + kvh;

  // Prefetch K[pBegin]
  uint kw0 = 0, kw1 = 0;
  half kn0 = 0.0h, kn1 = 0.0h;
  device const uint *curKWords = nullptr;
  device const half *curKNorms = nullptr;
  {
    const uint k0 = pBegin * N;
    uint pageIndex;
    device uchar *extent = inklingTq4Extent(table, k0, pageIndex);
    curKWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    curKNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    if ((k0 + j0) <= lastPos) { kw0 = curKWords[vec0 * 16u + w0]; kn0 = curKNorms[vec0]; }
    if ((k0 + j1) <= lastPos) { kw1 = curKWords[vec1 * 16u + w1]; kn1 = curKNorms[vec1]; }
  }

  for (uint page = pBegin; page <= pEnd; ++page) {
    if (page > pBegin)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = page * N;
    // Unpack already-prefetched K[page] into kv
    {
      threadgroup half4 *d0 = reinterpret_cast<threadgroup half4 *>(kv + j0 * D + w0 * 8u);
      if ((k0 + j0) <= lastPos) {
        const uchar4 b = as_type<uchar4>(kw0); const float nrm = float(kn0) * 0.125f;
        d0[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        d0[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }
      threadgroup half4 *d1 = reinterpret_cast<threadgroup half4 *>(kv + j1 * D + w1 * 8u);
      if ((k0 + j1) <= lastPos) {
        const uchar4 b = as_type<uchar4>(kw1); const float nrm = float(kn1) * 0.125f;
        d1[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        d1[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }
    }
    if (tid == 0)
      atomic_store_explicit(&rescale, 0u, memory_order_relaxed);
    // Issue V[page] loads BEFORE qk.run so qk.run hides V latency!
    device const uint *vWords = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(curKWords) + valueShift);
    device const half *vNorms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(curKNorms) + valueShift);
    uint vw0 = 0, vw1 = 0; half vn0 = 0.0h, vn1 = 0.0h;
    if ((k0 + j0) <= lastPos) { vw0 = vWords[vec0 * 16u + w0]; vn0 = vNorms[vec0]; }
    if ((k0 + j1) <= lastPos) { vw1 = vWords[vec1 * 16u + w1]; vn1 = vNorms[vec1]; }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto keys = tensor(kv, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto keySlice = keys.slice<D, N>(0, 0);
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keySlice), float>();
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax (exact V3E-1)
    const bool pageMaybeBias = (k0 + 31u + p.extent) > firstPos;
    const bool pageInterior = (k0 + 31u) <= firstPos && k0 >= lastKeyFirst;
    if (sf < M) {
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP;
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += rq[k] * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(&rescale, 1u, memory_order_relaxed);
      }
    }

    // Unpack already-prefetched V[page] into kv
    {
      threadgroup half4 *d0 = reinterpret_cast<threadgroup half4 *>(kv + j0 * D + w0 * 8u);
      if ((k0 + j0) <= lastPos) {
        const uchar4 b = as_type<uchar4>(vw0); const float nrm = float(vn0);
        d0[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        d0[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else { d0[0] = half4(0.0h); d0[1] = half4(0.0h); }
      threadgroup half4 *d1 = reinterpret_cast<threadgroup half4 *>(kv + j1 * D + w1 * 8u);
      if ((k0 + j1) <= lastPos) {
        const uchar4 b = as_type<uchar4>(vw1); const float nrm = float(vn1);
        d1[0] = half4(half2(cb2[b.x] * nrm), half2(cb2[b.y] * nrm));
        d1[1] = half4(half2(cb2[b.z] * nrm), half2(cb2[b.w] * nrm));
      } else { d1[0] = half4(0.0h); d1[1] = half4(0.0h); }
    }
    // Prefetch K[page+1] BEFORE pv.run so pv.run hides next-K latency!
    if (page < pEnd) {
      const uint nk0 = (page + 1u) * N;
      uint nPageIndex;
      device uchar *nExtent = inklingTq4Extent(table, nk0, nPageIndex);
      curKWords = reinterpret_cast<device const uint *>(nExtent + p.kv.layer_offset + ulong(nPageIndex) * p.kv.data_bytes);
      curKNorms = reinterpret_cast<device const half *>(nExtent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(nPageIndex) * p.kv.scale_bytes);
      if ((nk0 + j0) <= lastPos) { kw0 = curKWords[vec0 * 16u + w0]; kn0 = curKNorms[vec0]; }
      if ((nk0 + j1) <= lastPos) { kw1 = curKWords[vec1 * 16u + w1]; kn1 = curKNorms[vec1]; }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    pv.run(probSlice, valueSlice0, running);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}


// =========================================================================
// M5->M4 PORT: SWA Window Pre-Decode (INKLING_NAX_PD=1, zero extra arena)
// Each SWA window is unpacked once per step (ported from the M5 path).
// =========================================================================

// Grid (words / 256, kv heads, 2: K then V), 256 threads: the visit's window
// pages [first row's window start, last row] as V3E decodes them, token-major
// half [kv head][page][32][128]; keys past the last row are zero.
kernel void inkling_swa_window_decode_tq4(device const JustFitKvPage *table [[buffer(0)]], device half *kvd [[buffer(1)]],
                                          constant InklingAttentionParams &p [[buffer(2)]],
                                          uint3 gid [[thread_position_in_grid]]) {
  constexpr uint N = 32, D = 128;
  const uint keyFirst = (p.window && p.start + 1u > p.window) ? p.start + 1u - p.window : 0u;
  const uint first = keyFirst / N, last = p.start + p.rows - 1u, pages = last / N + 1u - first;
  const uint i = gid.x, kvh = gid.y, isV = gid.z;
  if (i >= pages * N * 16u || kvh >= p.kv_heads)
    return;
  const uint slot = i / (N * 16u), j = (i / 16u) % N, w = i % 16u, page = first + slot, kp = page * N + j;
  device half4 *dst4 = reinterpret_cast<device half4 *>(kvd + ((ulong(isV) * p.kv_heads + kvh) * pages + slot) * N * D + j * D + w * 8u);
  if (kp > last) {
    dst4[0] = half4(0.0h);
    dst4[1] = half4(0.0h);
    return;
  }
  uint pageIndex;
  device uchar *extent = inklingTq4Extent(table, page * N, pageIndex);
  device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
  device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
  const ulong valueShift = isV ? ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes) : 0ul;
  device const uint *words = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
  device const half *norms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
  const ulong vec = ulong(j) * p.kv_heads + kvh;
  const uchar4 b = as_type<uchar4>(words[vec * 16u + w]);
  const float nrm = isV ? float(norms[vec]) : float(norms[vec]) * 0.125f;
  const float2 c0 = float2(JustFitTQ4Codebook[b.x & 15u], JustFitTQ4Codebook[b.x >> 4]);
  const float2 c1 = float2(JustFitTQ4Codebook[b.y & 15u], JustFitTQ4Codebook[b.y >> 4]);
  const float2 c2 = float2(JustFitTQ4Codebook[b.z & 15u], JustFitTQ4Codebook[b.z >> 4]);
  const float2 c3 = float2(JustFitTQ4Codebook[b.w & 15u], JustFitTQ4Codebook[b.w >> 4]);
  dst4[0] = half4(half2(c0 * nrm), half2(c1 * nrm));
  dst4[1] = half4(half2(c2 * nrm), half2(c3 * nrm));
}

template <uint G, uint R>
inline void inklingAttentionNaxV3ExactPD(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                         device const float *relbias, device const float *sinks, device float *o,
                                         constant InklingAttentionParams &p, uint2 group, uint tid,
                                         device const half *kvd, threadgroup float *sc,
                                         threadgroup half *pr, threadgroup float *stats, threadgroup atomic_uint *rescale) {
  (void)table;
  using namespace mpp::tensor_ops;
  constexpr ushort M = R * G, N = 32, D = 128;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  for (uint i = tid; i < M; i += 256u) {
    rowMax[i] = 0.0f;
    rowSum[i] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values0 = tensor(const_cast<device half *>(kvd), dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values0.slice<D, N>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (runningFull || running.is_valid_element(i))
      running[i] = 0.0f;
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint keyFirst = (p.window && firstPos + 1u > p.window) ? firstPos + 1u - p.window : 0u;
  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes], rq[Passes][16];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
    for (uint k = 0; k < 16u; ++k)
      rq[ps][k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;
  }
  const uint pBegin = keyFirst / N, pEnd = lastPos / N;
  const uint wKeyFirst = (p.window && p.start + 1u > p.window) ? p.start + 1u - p.window : 0u;
  const uint wFirst = wKeyFirst / N, wPages = (p.start + p.rows - 1u) / N + 1u - wFirst;
  device const half *kd = kvd + ulong(kvh) * wPages * N * D;
  device const half *vd = kvd + (ulong(p.kv_heads) + kvh) * wPages * N * D;
  for (uint page = pBegin; page <= pEnd; ++page) {
    const uint k0 = page * N;
    if (tid == 0)
      atomic_store_explicit(&rescale[page & 1u], 0u, memory_order_relaxed);
    {
      auto keys = tensor(const_cast<device half *>(kd) + ulong(page - wFirst) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto keySlice = keys.slice<D, N>(0, 0);
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keySlice), float>();
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool pageMaybeBias = (k0 + 31u + p.extent) > firstPos;
    const uint lastKeyFirst = (p.window && lastPos + 1u > p.window) ? lastPos + 1u - p.window : 0u;
    const bool pageInterior = (k0 + 31u) <= firstPos && k0 >= lastKeyFirst;
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M)
        break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const uint sfirst = (p.window && spos + 1u > p.window) ? spos + 1u - p.window : 0u;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos && kp >= sfirst) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += rq[ps][k] * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(&rescale[page & 1u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&rescale[page & 1u], memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    auto vt = tensor(const_cast<device half *>(vd) + ulong(page - wFirst) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto vs = vt.slice<D, N>(0, 0);
    pv.run(probSlice, vs, running);
  }
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    if (!runningFull && !running.is_valid_element(i))
      continue;
    const auto c = running.get_multidimensional_index(i);
    const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
    if (row < rows)
      o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
  }
}

#define INKLING_NAX_PD_KERNEL(G, R)                                                                                       \
  kernel void inkling_attention_naxv3epd_tq4_g##G##_r##R(                                                                 \
      device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                               \
      device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],                                    \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                                 \
      device float *o [[buffer(6)]], device const half *kvd [[buffer(7)]], constant InklingAttentionParams &p [[buffer(8)]], \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                           \
    (void)reserved;                                                                                                       \
    threadgroup float sc[R * G * 32];                                                                                     \
    threadgroup half pr[R * G * 32];                                                                                      \
    threadgroup float stats[3 * R * G];                                                                                   \
    threadgroup atomic_uint rescale[2];                                                                                   \
    inklingAttentionNaxV3ExactPD<G, R>(qh, table, r, relbias, sinks, o, p, group, tid, kvd, sc, pr, stats, rescale);      \
  }
INKLING_NAX_PD_KERNEL(3, 16)
#undef INKLING_NAX_PD_KERNEL

// Striped Global PD: pre-decode [stripe_first, stripe_first + stripe_pages) of
// TQ4 K and V into half [2][kv_heads][stripe_pages][32][128] inside splitPart_.
kernel void inkling_glb_stripe_decode_tq4(device const JustFitKvPage *table [[buffer(0)]], device half *kvd [[buffer(1)]],
                                          constant InklingGlbStripeParams &sp [[buffer(2)]],
                                          uint3 gid [[thread_position_in_grid]]) {
  constexpr uint N = 32, D = 128;
  const InklingAttentionParams p = sp.base;
  const uint first = sp.stripe_first, pages = sp.stripe_pages, last = p.start + p.rows - 1u;
  const uint i = gid.x, kvh = gid.y, isV = gid.z;
  if (i >= pages * N * 16u || kvh >= p.kv_heads)
    return;
  const uint slot = i / (N * 16u), j = (i / 16u) % N, w = i % 16u, page = first + slot, kp = page * N + j;
  device half4 *dst4 = reinterpret_cast<device half4 *>(kvd + ((ulong(isV) * p.kv_heads + kvh) * pages + slot) * N * D + j * D + w * 8u);
  if (kp > last) {
    dst4[0] = half4(0.0h);
    dst4[1] = half4(0.0h);
    return;
  }
  uint pageIndex;
  device uchar *extent = inklingTq4Extent(table, page * N, pageIndex);
  device const uint *kWords = reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
  device const half *kNorms = reinterpret_cast<device const half *>(extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
  const ulong valueShift = isV ? ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes) : 0ul;
  device const uint *words = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
  device const half *norms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
  const ulong vec = ulong(j) * p.kv_heads + kvh;
  const uchar4 b = as_type<uchar4>(words[vec * 16u + w]);
  const float nrm = isV ? float(norms[vec]) : float(norms[vec]) * 0.125f;
  const float2 c0 = float2(JustFitTQ4Codebook[b.x & 15u], JustFitTQ4Codebook[b.x >> 4]);
  const float2 c1 = float2(JustFitTQ4Codebook[b.y & 15u], JustFitTQ4Codebook[b.y >> 4]);
  const float2 c2 = float2(JustFitTQ4Codebook[b.z & 15u], JustFitTQ4Codebook[b.z >> 4]);
  const float2 c3 = float2(JustFitTQ4Codebook[b.w & 15u], JustFitTQ4Codebook[b.w >> 4]);
  dst4[0] = half4(half2(c0 * nrm), half2(c1 * nrm));
  dst4[1] = half4(half2(c2 * nrm), half2(c3 * nrm));
}

// Striped Global PD attention (9.8 KB TG mem, identical inner loop to naxv3epd):
// carries exact sequential online softmax state (rowMax, rowSum, running) across
// stripes via mlBuf (<=96 KiB tail of splitPart_) and existing o on heap_.
template <uint G, uint R>
inline void inklingAttentionNaxV3ExactGlbPD(device const half *qh, device const JustFitKvPage *table, device const float *r,
                                            device const float *relbias, device const float *sinks, device float *o,
                                            device const half *kvd, device float *ml,
                                            constant InklingGlbStripeParams &sp, uint2 group, uint tid,
                                            threadgroup float *sc, threadgroup half *pr, threadgroup float *stats,
                                            threadgroup atomic_uint *rescale) {
  (void)table;
  using namespace mpp::tensor_ops;
  constexpr ushort M = R * G, N = 32, D = 128;
  const InklingAttentionParams p = sp.base;
  const uint kvh = group.y, row0 = group.x * R;
  const uint rows = min(R, p.rows - min(p.rows, row0));
  const uint firstPos = p.start + row0, lastPos = p.start + row0 + max(rows, 1u) - 1u;
  const uint pEnd = lastPos / N;
  const uint stripeFirst = sp.stripe_first;
  const uint stripeEnd = stripeFirst + sp.stripe_pages;
  if (stripeFirst > pEnd)
    return;
  const uint tileEnd = min(stripeEnd - 1u, pEnd);
  const bool isFirst = (stripeFirst == 0u);
  const bool isLast = (stripeEnd > pEnd);

  threadgroup float *rowMax = stats, *rowSum = stats + M, *prevScale = stats + 2 * M;
  const uint rowsPad = (p.rows + R - 1u) / R * R;
  device half *qt = const_cast<device half *>(qh) + (ulong(kvh) * rowsPad + row0) * G * D;
  if (isFirst) {
    for (uint i = tid; i < M; i += 256u) {
      rowMax[i] = 0.0f;
      rowSum[i] = 1.0f;
    }
  } else {
    for (uint i = tid; i < M; i += 256u) {
      const uint r0 = i / G, h0 = kvh * G + i % G;
      if (r0 < rows) {
        const ulong idx = (ulong(row0 + r0) * p.heads + h0) * 2u;
        rowMax[i] = ml[idx];
        rowSum[i] = ml[idx + 1u];
      } else {
        rowMax[i] = 0.0f;
        rowSum[i] = 1.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto queries = tensor(qt, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto scoreTensor = tensor(sc, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probTensor = tensor(pr, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto probSlice = probTensor.slice<N, M>(0, 0);
  auto querySlice = queries.slice<D, M>(0, 0);
  constexpr auto qkDesc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  matmul2d<pvDesc, execution_simdgroups<8>> pv;
  auto values0 = tensor(const_cast<device half *>(kvd), dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto valueSlice0 = values0.slice<D, N>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(probSlice), decltype(valueSlice0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(M) * D;
  if (isFirst) {
    for (ushort i = 0; i < running.get_capacity(); ++i)
      if (runningFull || running.is_valid_element(i))
        running[i] = 0.0f;
  } else {
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      if (!runningFull && !running.is_valid_element(i))
        continue;
      const auto c = running.get_multidimensional_index(i);
      const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
      running[i] = row < rows ? o[ulong(row0 + row) * p.o_stride + head * 128u + d] : 0.0f;
    }
  }

  constexpr uint Passes = (M * 4u + 255u) / 256u;
  const uint sc0 = (tid % 4u) * 8u;
  float sinkP[Passes], rq[Passes][16];
  for (uint ps = 0; ps < Passes; ++ps) {
    const uint sf = tid / 4u + 64u * ps, srow = sf / G, shead = kvh * G + sf % G;
    const bool live = sf < M && srow < rows;
    sinkP[ps] = live ? sinks[ulong(row0 + srow) * p.s_stride + shead] : 0.0f;
    for (uint k = 0; k < 16u; ++k)
      rq[ps][k] = (live && k < p.rel_dim) ? r[ulong(row0 + srow) * p.r_stride + shead * p.rel_dim + k] : 0.0f;
  }

  const uint wPages = sp.stripe_pages;
  device const half *kd = kvd + ulong(kvh) * wPages * N * D;
  device const half *vd = kvd + (ulong(p.kv_heads) + kvh) * wPages * N * D;
  for (uint page = stripeFirst; page <= tileEnd; ++page) {
    const uint k0 = page * N;
    if (tid == 0)
      atomic_store_explicit(&rescale[page & 1u], 0u, memory_order_relaxed);
    {
      auto keys = tensor(const_cast<device half *>(kd) + ulong(page - stripeFirst) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto keySlice = keys.slice<D, N>(0, 0);
      auto pageScores = qk.template get_destination_cooperative_tensor<decltype(querySlice), decltype(keySlice), float>();
      qk.run(querySlice, keySlice, pageScores);
      pageScores.store(scoreTensor.slice<N, M>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool pageMaybeBias = (k0 + 31u + p.extent) > firstPos;
    const bool pageInterior = (k0 + 31u) <= firstPos;
    for (uint ps = 0; ps < Passes; ++ps) {
      const uint sf = tid / 4u + 64u * ps;
      if (sf >= M)
        break;
      const uint srow = sf / G;
      const bool srowLive = srow < rows;
      const uint spos = p.start + row0 + srow;
      const float sink = sinkP[ps];
      float v[8], mx = -INFINITY;
      if (pageInterior && !pageMaybeBias && srowLive) {
        threadgroup const float4 *sc4 = reinterpret_cast<threadgroup const float4 *>(sc + sf * N + sc0);
        const float4 a = sc4[0] * p.scale - sink;
        const float4 b = sc4[1] * p.scale - sink;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
      } else {
        for (uint c = 0; c < 8u; ++c) {
          const uint kp = k0 + sc0 + c;
          float sv = -INFINITY;
          if (srowLive && kp <= spos) {
            sv = sc[sf * N + sc0 + c] * p.scale - sink;
            if (pageMaybeBias) {
              const uint dist = spos - kp;
              if (dist < p.extent) {
                float b = 0;
                for (uint k = 0; k < 16u; ++k)
                  b += rq[ps][k] * relbias[dist * p.rel_dim + k];
                sv += b;
              }
            }
          }
          v[c] = sv;
          mx = max(mx, sv);
        }
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float m0 = rowMax[sf], nm = max(m0, mx);
      float psum = 0;
      half p8[8];
      for (uint c = 0; c < 8u; ++c) {
        const float e = v[c] == -INFINITY ? 0.0f : exp(v[c] - nm);
        p8[c] = half(e);
        psum += e;
      }
      threadgroup half4 *pr4 = reinterpret_cast<threadgroup half4 *>(pr + sf * N + sc0);
      pr4[0] = half4(p8[0], p8[1], p8[2], p8[3]);
      pr4[1] = half4(p8[4], p8[5], p8[6], p8[7]);
      psum += simd_shuffle_xor(psum, 1);
      psum += simd_shuffle_xor(psum, 2);
      if (sc0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        prevScale[sf] = scale;
        rowSum[sf] = rowSum[sf] * scale + psum;
        rowMax[sf] = nm;
        if (scale != 1.0f)
          atomic_store_explicit(&rescale[page & 1u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&rescale[page & 1u], memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!runningFull && !running.is_valid_element(i))
          continue;
        running[i] *= prevScale[running.get_multidimensional_index(i)[1]];
      }
    }
    auto vt = tensor(const_cast<device half *>(vd) + ulong(page - stripeFirst) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto vs = vt.slice<D, N>(0, 0);
    pv.run(probSlice, vs, running);
  }

  if (isLast) {
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      if (!runningFull && !running.is_valid_element(i))
        continue;
      const auto c = running.get_multidimensional_index(i);
      const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
      if (row < rows)
        o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i] / rowSum[f];
    }
  } else {
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      if (!runningFull && !running.is_valid_element(i))
        continue;
      const auto c = running.get_multidimensional_index(i);
      const uint d = c[0], f = c[1], row = f / G, head = kvh * G + f % G;
      if (row < rows)
        o[ulong(row0 + row) * p.o_stride + head * 128u + d] = running[i];
    }
    for (uint i = tid; i < M; i += 256u) {
      const uint r0 = i / G, h0 = kvh * G + i % G;
      if (r0 < rows) {
        const ulong idx = (ulong(row0 + r0) * p.heads + h0) * 2u;
        ml[idx] = rowMax[i];
        ml[idx + 1u] = rowSum[i];
      }
    }
  }
}

#define INKLING_NAX_GLB_PD_KERNEL(G, R)                                                                                          \
  kernel void inkling_attention_naxv3epd_glb_tq4_g##G##_r##R(                                                                    \
      device const half *qh [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                                      \
      device const float *reserved [[buffer(2)]], device const float *r [[buffer(3)]],                                           \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                                        \
      device float *o [[buffer(6)]], device const half *kvd [[buffer(7)]], device float *ml [[buffer(8)]],                       \
      constant InklingGlbStripeParams &sp [[buffer(9)]],                                                                         \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {                                  \
    (void)reserved;                                                                                                              \
    threadgroup float sc[R * G * 32];                                                                                            \
    threadgroup half pr[R * G * 32];                                                                                             \
    threadgroup float stats[3 * R * G];                                                                                          \
    threadgroup atomic_uint rescale[2];                                                                                          \
    inklingAttentionNaxV3ExactGlbPD<G, R>(qh, table, r, relbias, sinks, o, kvd, ml, sp, group, tid, sc, pr, stats, rescale);     \
  }
INKLING_NAX_GLB_PD_KERNEL(3, 16)
#undef INKLING_NAX_GLB_PD_KERNEL
