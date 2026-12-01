// Modified for JustFit: product identity and integration.
// Inkling 2 vision tower (inkling2_vision). The layers follow the Qwen
// vision encoder (vision.metal): an f32 residual stream, LayerNorm to bf16
// rows, MPP cooperative-tensor GEMMs (bf16 inputs and weights, f32
// accumulation, hand-written epilogues), per-head bf16 Q/K/V planes padded to
// the 128-key tile and a non-causal flash attention. The patch embedding,
// positions, class token and pre-LN stay f32 (the correctness kernels).
// Specification:
// the vision_config of the Inkling 2 Mini MLX checkpoint (tower in shard 4).
#include "metal/abi/InklingVision.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define kHead 64u

// GELU with the exact (erf) form: 0.5 x (1 + erf(x)), erfc from the
// Abramowitz-Stegun 7.1.26 rational form (absolute error < 1.5e-7).
static inline float inkv_gelu(float x) {
  const float z = fabs(x) * 0.70710678118654752f;
  const float t = 1.0f / (1.0f + 0.3275911f * z);
  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float erfc = poly * precise::exp(-z * z);
  return x >= 0.0f ? 0.5f * x * (2.0f - erfc) : 0.5f * x * erfc;
}

static inline float inkv_table(device const bfloat *table, uint grid, uint width, uint i, uint j, uint d) {
  return float(table[(ulong(i) * grid + j) * width + d]);
}

// uint8 RGB padded to 40-pixel blocks -> normalized patches [P, 1200] in
// merge-block-major order (token, then its 2x2 patches), each patch HWC.
kernel void inkv_patchify(device const uchar *pixels [[buffer(0)]],
                          device float *patches [[buffer(1)]],
                          constant InklingVisionPatchParams &p [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
  if (index >= p.patch_count * 1200)
    return;
  const uint patch = p.patch_start + index / 1200, e = index % 1200;
  const uint token = patch / 4, sub = patch % 4;
  const uint br = token / p.block_cols, bc = token % p.block_cols;
  const uint py = e / 60, px = (e / 3) % 20, c = e % 3;
  const uint y = br * 40 + (sub / 2) * 20 + py, x = bc * 40 + (sub % 2) * 20 + px;
  const float raw = (y < p.source_height && x < p.source_width)
                        ? float(pixels[(ulong(y) * p.block_cols * 40 + x) * 3 + c])
                        : -1.0f;
  patches[index] = (raw * p.rescale - 0.5f) / 0.5f;
}

// 16x16 output tiles; the dot product sums 16-input partials into blocks
// of 16 partials before the running total.
kernel void inkv_linear(device const float *x [[buffer(0)]],
                        device const bfloat *w [[buffer(1)]],
                        device const bfloat *bias [[buffer(2)]],
                        device const bfloat *scale [[buffer(3)]],
                        device float *y [[buffer(4)]],
                        constant InklingVisionLinearParams &p [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint3 tid [[thread_position_in_threadgroup]]) {
  threadgroup float xs[16][17];
  threadgroup float ws[16][17];
  const uint row = group.y * 16 + tid.y, col = group.x * 16 + tid.x;
  float total = 0.0f, block = 0.0f;
  uint tiles = 0;
  for (uint k0 = 0; k0 < p.inputs; k0 += 16) {
    const uint xk = k0 + tid.x;
    xs[tid.y][tid.x] = (row < p.rows && xk < p.inputs) ? x[ulong(row) * p.x_stride + xk] : 0.0f;
    const uint wo = group.x * 16 + tid.y;
    ws[tid.y][tid.x] = (wo < p.outputs && xk < p.inputs) ? float(w[ulong(wo) * p.inputs + xk]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float partial = 0.0f;
    for (uint k = 0; k < 16; ++k)
      partial = fma(xs[tid.y][k], ws[tid.x][k], partial);
    block += partial;
    if (++tiles == 16) {
      total += block;
      block = 0.0f;
      tiles = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  total += block;
  if (row >= p.rows || col >= p.outputs)
    return;
  float value = total;
  if (p.has_bias)
    value += float(bias[col]);
  const ulong at = ulong(row) * p.y_stride + col;
  if (p.mode == 1)
    y[at] = inkv_gelu(value);
  else if (p.mode == 2)
    y[at] += float(scale[col]) * value;
  else
    y[at] = value;
}

// LayerNorm of 1024-wide rows (256 threads, 4 values each); in place allowed.
kernel void inkv_layernorm(device const float *x [[buffer(0)]],
                           device const bfloat *w [[buffer(1)]],
                           device const bfloat *b [[buffer(2)]],
                           device float *y [[buffer(3)]],
                           constant InklingVisionNormParams &p [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  const ulong base = ulong(row) * p.width;
  float v[4];
  float s = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    v[i] = x[base + t + i * 256];
    s += v[i];
  }
  s = simd_sum(s);
  if (lane == 0)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint j = 0; j < 8; ++j)
    total += part[j];
  const float mean = total / float(p.width);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (lane == 0)
    part[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = 0.0f;
  for (uint j = 0; j < 8; ++j)
    total += part[j];
  const float inv = 1.0f / precise::sqrt(total / float(p.width) + p.eps);
  for (uint i = 0; i < 4; ++i) {
    const uint c = t + i * 256;
    y[base + c] = (v[i] - mean) * inv * float(w[c]) + float(b[c]);
  }
}

// The learned 32x32 table resampled to the image's patch grid (bilinear,
// align_corners=False, no antialias, rows first), added to the patch rows
// (hidden rows 1..P) and written to pos_out.
kernel void inkv_posemb(device const bfloat *table [[buffer(0)]],
                        device float *hidden [[buffer(1)]],
                        device float *pos_out [[buffer(2)]],
                        constant InklingVisionPosParams &p [[buffer(3)]],
                        uint index [[thread_position_in_grid]]) {
  const uint count = p.block_rows * p.block_cols * 4;
  if (index >= count * p.width)
    return;
  const uint patch = index / p.width, d = index % p.width;
  const uint token = patch / 4, sub = patch % 4;
  const uint r = (token / p.block_cols) * 2 + sub / 2, c = (token % p.block_cols) * 2 + sub % 2;
  const uint last = p.grid - 1;
  const float sy = max((float(r) + 0.5f) * p.scale_y - 0.5f, 0.0f);
  const float sx = max((float(c) + 0.5f) * p.scale_x - 0.5f, 0.0f);
  const float fy = floor(sy), fx = floor(sx);
  const float wy1 = sy - fy, wx1 = sx - fx;
  const uint y0 = min(uint(fy), last), y1 = min(uint(fy) + 1, last);
  const uint x0 = min(uint(fx), last), x1 = min(uint(fx) + 1, last);
  const float a0 = inkv_table(table, p.grid, p.width, y0, x0, d) * (1.0f - wy1) + inkv_table(table, p.grid, p.width, y1, x0, d) * wy1;
  const float a1 = inkv_table(table, p.grid, p.width, y0, x1, d) * (1.0f - wy1) + inkv_table(table, p.grid, p.width, y1, x1, d) * wy1;
  const float value = a0 * (1.0f - wx1) + a1 * wx1;
  hidden[ulong(1 + patch) * p.width + d] += value;
  pos_out[ulong(patch) * p.width + d] = value;
}

// Row 0: the class token plus its position.
kernel void inkv_cls(device const bfloat *cls [[buffer(0)]],
                     device const bfloat *cls_pos [[buffer(1)]],
                     device float *hidden [[buffer(2)]],
                     constant InklingVisionCopyParams &p [[buffer(3)]],
                     uint index [[thread_position_in_grid]]) {
  if (index < p.count)
    hidden[index] = float(cls[index]) + float(cls_pos[index]);
}

// Plain float copy (diagnostic dumps).
kernel void inkv_copy(device const float *a [[buffer(0)]],
                      device float *y [[buffer(1)]],
                      constant InklingVisionCopyParams &p [[buffer(2)]],
                      uint index [[thread_position_in_grid]]) {
  if (index < p.count)
    y[index] = a[index];
}

// LayerNorm of 1024-wide f32 rows to bf16 rows (same statistics as
// inkv_layernorm).
kernel void inkv_layernorm_bf16(device const float *x [[buffer(0)]],
                                device const bfloat *w [[buffer(1)]],
                                device const bfloat *b [[buffer(2)]],
                                device bfloat *y [[buffer(3)]],
                                constant InklingVisionNormParams &p [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  const ulong base = ulong(row) * p.width;
  float v[4];
  float s = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    v[i] = x[base + t + i * 256];
    s += v[i];
  }
  s = simd_sum(s);
  if (lane == 0)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint j = 0; j < 8; ++j)
    total += part[j];
  const float mean = total / float(p.width);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
  q = simd_sum(q);
  if (lane == 0)
    part[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = 0.0f;
  for (uint j = 0; j < 8; ++j)
    total += part[j];
  const float inv = 1.0f / precise::sqrt(total / float(p.width) + p.eps);
  for (uint i = 0; i < 4; ++i) {
    const uint c = t + i * 256;
    y[base + c] = bfloat((v[i] - mean) * inv * float(w[c]) + float(b[c]));
  }
}

// f32 rows to bf16 rows (the projector's merged input), count values.
kernel void inkv_to_bf16(device const float *a [[buffer(0)]],
                         device bfloat *y [[buffer(1)]],
                         constant InklingVisionCopyParams &p [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
  if (index < p.count)
    y[index] = bfloat(a[index]);
}

enum InkvEpilogue { InkvStore, InkvGelu, InkvScaledResidual };

// y[r, o] for one 64-row x 128-output tile: x (bf16, row stride x_stride)
// times w (bf16 [outputs, inputs]) transposed, f32 accumulation in 128-wide
// K chunks (inputs a multiple of 128), then bias, and: store, exact GELU and
// store, or y += scale[o] * value (the layer scale into the f32 residual).
// Rows at or past p.rows are not stored.
template <InkvEpilogue Epilogue, typename Output>
inline void inkv_gemm_tile(device const bfloat *x, device const bfloat *w, device const bfloat *bias,
                           device const bfloat *scale, device Output *y, constant InklingVisionLinearParams &p,
                           uint row_origin, uint output_origin) {
  constexpr ushort TileM = 64, TileN = 128, BK = 128;
  auto a = tensor(const_cast<device bfloat *>(x) + ulong(row_origin) * p.x_stride,
                  dextents<int, 2>{int(p.inputs), TileM}, array<int, 2>{1, int(p.x_stride)});
  auto b = tensor(const_cast<device bfloat *>(w) + ulong(output_origin) * p.inputs,
                  dextents<int, 2>{int(p.inputs), TileN}, array<int, 2>{1, int(p.inputs)});
  constexpr auto descriptor =
      matmul2d_descriptor(TileM, TileN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<8>> operation;
  auto a0 = a.template slice<BK, TileM>(0, 0);
  auto b0 = b.template slice<BK, TileN>(0, 0);
  auto accumulated = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < accumulated.get_capacity(); ++i)
    accumulated[i] = 0.0f;
  for (uint chunk = 0; chunk < p.inputs / BK; ++chunk) {
    auto a_slice = a.template slice<BK, TileM>(chunk * BK, 0);
    auto b_slice = b.template slice<BK, TileN>(chunk * BK, 0);
    operation.run(a_slice, b_slice, accumulated);
    threadgroup_barrier(mem_flags::mem_none);
  }
#pragma unroll
  for (ushort i = 0; i < accumulated.get_capacity(); ++i) {
    auto index = accumulated.get_multidimensional_index(i);
    const uint row = row_origin + index[1], col = output_origin + index[0];
    if (row >= p.rows)
      continue;
    float value = accumulated[i];
    if (p.has_bias)
      value += float(bias[col]);
    const ulong at = ulong(row) * p.y_stride + col;
    if constexpr (Epilogue == InkvGelu)
      y[at] = Output(inkv_gelu(value));
    else if constexpr (Epilogue == InkvScaledResidual)
      y[at] = Output(float(y[at]) + float(scale[col]) * value);
    else
      y[at] = Output(value);
  }
}

#define INKV_GEMM_KERNEL(name, epilogue, output_type)                                                             \
  kernel void name(device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],                    \
                   device const bfloat *bias [[buffer(2)]], device const bfloat *scale [[buffer(3)]],             \
                   device output_type *y [[buffer(4)]], constant InklingVisionLinearParams &p [[buffer(5)]],     \
                   uint2 group [[threadgroup_position_in_grid]]) {                                                \
    inkv_gemm_tile<epilogue, output_type>(x, w, bias, scale, y, p, group.x * 64, group.y * 128);                 \
  }

INKV_GEMM_KERNEL(inkv_gemm_bf16, InkvStore, bfloat)
INKV_GEMM_KERNEL(inkv_gemm_gelu_bf16, InkvGelu, bfloat)
INKV_GEMM_KERNEL(inkv_gemm_residual, InkvScaledResidual, float)
INKV_GEMM_KERNEL(inkv_gemm_f32, InkvStore, float)

// One chunk of q | k | v rows (bf16 [count, 3072], biases added) to the
// per-head planes [16, padded, 64]: q and k rotated (axial 2D, interleaved
// pairs (a, b) -> (a cos - b sin, b cos + a sin), f32 tables [sequence, 64]),
// v copied. Rows past the sequence are never written: the planes' padding
// rows are zeroed once per encode.
kernel void inkv_qkv_prepare(device const bfloat *qkv [[buffer(0)]],
                             device const float *cos_table [[buffer(1)]],
                             device const float *sin_table [[buffer(2)]],
                             device bfloat *queries [[buffer(3)]],
                             device bfloat *keys [[buffer(4)]],
                             device bfloat *values [[buffer(5)]],
                             constant InklingVisionQkvParams &p [[buffer(6)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.count * 512)
    return;
  const uint local = index / 512, pair = index % 512;
  const uint token = p.row_start + local;
  const uint head = pair / 32, i = pair % 32;
  const uint col = head * kHead + 2 * i;
  device const bfloat *row = qkv + ulong(local) * 3072;
  const ulong angle = ulong(token) * kHead + 2 * i;
  const float c0 = cos_table[angle], c1 = cos_table[angle + 1];
  const float s0 = sin_table[angle], s1 = sin_table[angle + 1];
  const ulong plane = (ulong(head) * p.padded + token) * kHead + 2 * i;
  float a = float(row[col]), b = float(row[col + 1]);
  queries[plane] = bfloat(a * c0 - b * s0);
  queries[plane + 1] = bfloat(b * c1 + a * s1);
  a = float(row[1024 + col]);
  b = float(row[1024 + col + 1]);
  keys[plane] = bfloat(a * c0 - b * s0);
  keys[plane + 1] = bfloat(b * c1 + a * s1);
  values[plane] = row[2048 + col];
  values[plane + 1] = row[2048 + col + 1];
}

// Non-causal flash attention over the per-head planes (the Qwen encoder's
// vision_attention with head dimension 64): 64 queries x 128-key tiles,
// fp32 scores and softmax state, bf16 probabilities into the PV matmul.
// Grid {query tiles of this dispatch, 16 heads}; the output is written as
// bf16 rows [padded, 1024] (head h in columns 64h..64h+63). M x N = 8192
// scores fill the 32 KiB of threadgroup memory; 64 x 128 (the Qwen shape)
// measured 19.9 s at 8,190 tokens on M4 Pro, 128 x 64 21.8 s (S1f round 3).
template <ushort M, ushort N>
inline void inkv_flash(device bfloat *queries, device bfloat *keys, device bfloat *values, device bfloat *output,
                       constant InklingVisionFlashParams &params, threadgroup float *score_storage, uint2 group,
                       uint simd_lane, uint simd_group) {
  constexpr ushort D = kHead;
  constexpr ushort RowsPerSimdgroup = M / 8, ColumnsPerLane = N / 32;
  threadgroup bfloat *probabilities = reinterpret_cast<threadgroup bfloat *>(score_storage);
  threadgroup float *row_sum = score_storage + M * N / 2;
  threadgroup float *previous_scale = row_sum + M;
  float running_max[RowsPerSimdgroup];
  float running_sum[RowsPerSimdgroup];
  for (ushort i = 0; i < RowsPerSimdgroup; ++i) {
    running_max[i] = -INFINITY;
    running_sum[i] = 0.0f;
  }
  const uint head = group.y;
  const uint query_start = (params.first_tile + group.x) * M;
  const ulong plane = ulong(head) * params.padded * D;
  device bfloat *q = queries + plane + ulong(query_start) * D;
  device bfloat *k = keys + plane;
  device bfloat *v = values + plane;
  device bfloat *out = output + ulong(query_start) * 1024 + head * D;
  const uint context = params.sequence;
  const uint tiles = (context + N - 1) / N;

  auto qt = tensor(q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  constexpr auto qk_descriptor = matmul2d_descriptor(M, N, D, false, true, false);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  auto q0 = qt.template slice<D, M>(0, 0);
  auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.template slice<N, M>(0, 0);
  auto st = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto s0 = st.template slice<N, M>(0, 0);
  auto first_v = tensor(v, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto first_v0 = first_v.template slice<D, N>(0, 0);
  constexpr auto pv_descriptor = matmul2d_descriptor(M, D, N, false, false, false);
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    running[i] = 0.0f;
  for (uint tile = 0; tile < tiles; ++tile) {
    auto kt = tensor(k + ulong(tile) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto k0 = kt.template slice<D, N>(0, 0);
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    qk.run(q0, k0, scores);
    scores.store(s0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float exponents[RowsPerSimdgroup][ColumnsPerLane];
    float scales[RowsPerSimdgroup];
    for (ushort i = 0; i < RowsPerSimdgroup; ++i) {
      const ushort row = simd_group * RowsPerSimdgroup + i;
      float local[ColumnsPerLane];
      float tile_max = -INFINITY;
      for (ushort j = 0; j < ColumnsPerLane; ++j) {
        const uint column = simd_lane + j * 32;
        const float score = score_storage[row * N + column] * params.scale;
        local[j] = tile * N + column < context ? score : -INFINITY;
        tile_max = max(tile_max, local[j]);
      }
      tile_max = simd_max(tile_max);
      const float next_max = max(running_max[i], tile_max);
      const float scale = fast::exp(running_max[i] - next_max);
      float tile_sum = 0.0f;
      for (ushort j = 0; j < ColumnsPerLane; ++j) {
        exponents[i][j] = fast::exp(local[j] - next_max);
        tile_sum += exponents[i][j];
      }
      tile_sum = simd_sum(tile_sum);
      scales[i] = scale;
      running_sum[i] = running_sum[i] * scale + tile_sum;
      running_max[i] = next_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < RowsPerSimdgroup; ++i) {
      const ushort row = simd_group * RowsPerSimdgroup + i;
      if (simd_lane == 0) {
        previous_scale[row] = scales[i];
        row_sum[row] = running_sum[i];
      }
      for (ushort j = 0; j < ColumnsPerLane; ++j)
        probabilities[row * N + simd_lane + j * 32] = bfloat(exponents[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto vt = tensor(v + ulong(tile) * N * D, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto v0 = vt.template slice<D, N>(0, 0);
    auto partial = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    pv.run(p0, v0, partial);
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      auto index = running.get_multidimensional_index(i);
      running[i] = running[i] * previous_scale[index[1]] + partial[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto ot = tensor(out, dextents<int, 2>{D, M}, array<int, 2>{1, 1024});
  auto converted = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), bfloat>();
  for (ushort i = 0; i < running.get_capacity(); ++i) {
    auto index = running.get_multidimensional_index(i);
    converted[i] = bfloat(running[i] / row_sum[index[1]]);
  }
  converted.store(ot.template slice<D, M>(0, 0));
}

#define INKV_FLASH_KERNEL(name, m, n)                                                                              \
  kernel void name(device bfloat *queries [[buffer(0)]], device bfloat *keys [[buffer(1)]],                       \
                   device bfloat *values [[buffer(2)]], device bfloat *output [[buffer(3)]],                      \
                   constant InklingVisionFlashParams &params [[buffer(4)]],                                       \
                   uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],   \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                          \
    threadgroup float score_storage[m * n];                                                                        \
    inkv_flash<m, n>(queries, keys, values, output, params, score_storage, group, simd_lane, simd_group);         \
  }

INKV_FLASH_KERNEL(inkv_flash_attention, 64, 128)
