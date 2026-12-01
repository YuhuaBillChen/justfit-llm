// Inkling MoE experts for decode/verify tiles (8-row grouped tiles of
// kernels/shared/moe.metal): a row-dot over the tile's live rows only, fp32
// FMAs, no MMA. At ~2.3 live rows per expert an 8-row MMA spends ~70% of
// its work on padding rows (the MoE kernel survey,
// Qwegn,
// mlx-dspark and MLX all run row-dots at this size).
//
// A simdgroup owns 8 consecutive output columns; lane = 4 column + c reads
// chunk c (8 elements) of the column's 32-input group, so per group the
// simdgroup reads one contiguous 128 (IQ4_NL) or 256 (Q8_0) byte run of the
// GGUF image. Chunk c holds pairs p = 0..3 at elements e0 = 16 (p >> 1) +
// 4c + 2 (p & 1) and e0 + 1 (metal/abi/QuantFormat.h). Each lane keeps L
// partial sums; the four chunk lanes of a column are summed at the end.
#include <metal_stdlib>
using namespace metal;
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/QuantTables.h"

namespace {
template <uint Fmt, ushort L>
inline void inkling_rowdot(device const bfloat *input, device const uchar *w0, device const uchar *meta,
                           device bfloat *output, constant MoeGgufExpertParams &p, uint expert, uint tile,
                           uint col0, uint lane, threadgroup const float2 *lut) {
  const uint K = p.input_size, N = p.output_size, groups = K / 32u;
  constexpr uint P0 = Fmt == GGUF_FMT_Q80 ? 32u : 16u;
  const uint col = col0 + lane / 4u, c = lane % 4u;
  const ulong expertRows = ulong(expert) * N;
  // column col, group g: ((col / T) * groups + g) * T + col % T
  const ulong colBase = ulong(col / QUANT_TILE_ROWS) * groups * QUANT_TILE_ROWS + col % QUANT_TILE_ROWS;
  device const uchar *wcol = w0 + (expertRows * groups) * P0 + colBase * P0 + (Fmt == GGUF_FMT_Q80 ? 8u : 4u) * c;
  device const half *dcol = reinterpret_cast<device const half *>(meta + (expertRows * groups) * 2u) + colBase;
  device const bfloat *x = input + ulong(tile) * 8u * K + 4u * c;
  float acc[L];
#pragma unroll
  for (ushort r = 0; r < L; ++r)
    acc[r] = 0.0f;
#pragma unroll(2)
  for (uint g = 0; g < groups; ++g) {
    const ulong at = ulong(g) * QUANT_TILE_ROWS;
    const float d = float(dcol[at]);
    float2 w[4];
    if constexpr (Fmt == GGUF_FMT_Q80) {
      const uint2 v = *reinterpret_cast<device const uint2 *>(wcol + at * P0);
      const char4 lo = as_type<char4>(v.x), hi = as_type<char4>(v.y);
      w[0] = float2(lo.x, lo.y) * d;
      w[1] = float2(lo.z, lo.w) * d;
      w[2] = float2(hi.x, hi.y) * d;
      w[3] = float2(hi.z, hi.w) * d;
    } else {
      const uchar4 b = as_type<uchar4>(*reinterpret_cast<device const uint *>(wcol + at * P0));
      w[0] = lut[b.x] * d;
      w[1] = lut[b.y] * d;
      w[2] = lut[b.z] * d;
      w[3] = lut[b.w] * d;
    }
#pragma unroll
    for (ushort r = 0; r < L; ++r) {
      device const bfloat *xg = x + ulong(r) * K + g * 32u;
      const float2 x0 = float2(*reinterpret_cast<device const bfloat2 *>(xg));
      const float2 x1 = float2(*reinterpret_cast<device const bfloat2 *>(xg + 2));
      const float2 x2 = float2(*reinterpret_cast<device const bfloat2 *>(xg + 16));
      const float2 x3 = float2(*reinterpret_cast<device const bfloat2 *>(xg + 18));
      acc[r] = fma(w[0].x, x0.x, fma(w[0].y, x0.y, fma(w[1].x, x1.x, fma(w[1].y, x1.y, acc[r]))));
      acc[r] = fma(w[2].x, x2.x, fma(w[2].y, x2.y, fma(w[3].x, x3.x, fma(w[3].y, x3.y, acc[r]))));
    }
  }
#pragma unroll
  for (ushort r = 0; r < L; ++r) {
    float s = acc[r];
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    if (c == 0)
      output[(ulong(tile) * 8u + r) * N + col] = bfloat(s);
  }
}
} // namespace

// Grid (N / 32, tiles), 128 threads (4 simdgroups x 8 columns). The tile's
// live-row count picks the specialization; the routed format the decode
// (IQ4_NL or Q8_0; the host checks the formats).
kernel void inkling_moe_rowdot(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device const uchar *w0 [[buffer(3)]],
                               device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                               constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 lut[256];
  for (uint i = tid; i < 256u; i += 128u)
    lut[i] = float2(float(kIQ4NLValues[i & 15u]), float(kIQ4NLValues[i >> 4]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor t = tiles[group.y];
  const uint col0 = group.x * 32u + simd * 8u;
  const bool q8 = p.routed_format == GGUF_FMT_Q80;
#define INKLING_ROWDOT_CASE(n)                                                                                        \
  case n:                                                                                                             \
    if (q8)                                                                                                           \
      inkling_rowdot<GGUF_FMT_Q80, n>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);               \
    else                                                                                                              \
      inkling_rowdot<GGUF_FMT_IQ4NL, n>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);             \
    break;
  switch (min(t.rows, 8u)) {
    INKLING_ROWDOT_CASE(1)
    INKLING_ROWDOT_CASE(2)
    INKLING_ROWDOT_CASE(3)
    INKLING_ROWDOT_CASE(4)
    INKLING_ROWDOT_CASE(5)
    INKLING_ROWDOT_CASE(6)
    INKLING_ROWDOT_CASE(7)
    INKLING_ROWDOT_CASE(8)
  default:
    break;
  }
#undef INKLING_ROWDOT_CASE
}

// Variant 2 (INKLING_ROWDOT_V2=1, analysis): half2 pair table (one bank per
// entry), the group scale applied once per row after the group's dot, and
// four groups' weights loaded ahead of their FMAs.
namespace {
template <uint Fmt, ushort L>
inline void inkling_rowdot2(device const bfloat *input, device const uchar *w0, device const uchar *meta,
                            device bfloat *output, constant MoeGgufExpertParams &p, uint expert, uint tile,
                            uint col0, uint lane, threadgroup const half2 *lut) {
  const uint K = p.input_size, N = p.output_size, groups = K / 32u;
  constexpr uint P0 = Fmt == GGUF_FMT_Q80 ? 32u : 16u;
  const uint col = col0 + lane / 4u, c = lane % 4u;
  const ulong expertRows = ulong(expert) * N;
  const ulong colBase = ulong(col / QUANT_TILE_ROWS) * groups * QUANT_TILE_ROWS + col % QUANT_TILE_ROWS;
  device const uchar *wcol = w0 + (expertRows * groups) * P0 + colBase * P0 + (Fmt == GGUF_FMT_Q80 ? 8u : 4u) * c;
  device const half *dcol = reinterpret_cast<device const half *>(meta + (expertRows * groups) * 2u) + colBase;
  device const bfloat *x = input + ulong(tile) * 8u * K + 4u * c;
  float acc[L];
#pragma unroll
  for (ushort r = 0; r < L; ++r)
    acc[r] = 0.0f;
  constexpr uint U = 4;
  for (uint g0 = 0; g0 < groups; g0 += U) {
    float dd[U];
    uint2 vq[U];
#pragma unroll
    for (uint u = 0; u < U; ++u) {
      const uint g = min(g0 + u, groups - 1u);
      const ulong at = ulong(g) * QUANT_TILE_ROWS;
      dd[u] = float(dcol[at]);
      if constexpr (Fmt == GGUF_FMT_Q80)
        vq[u] = *reinterpret_cast<device const uint2 *>(wcol + at * P0);
      else
        vq[u] = uint2(*reinterpret_cast<device const uint *>(wcol + at * P0), 0u);
    }
#pragma unroll
    for (uint u = 0; u < U; ++u) {
      const uint g = g0 + u;
      if (g >= groups)
        break;
      float2 w[4];
      if constexpr (Fmt == GGUF_FMT_Q80) {
        const char4 lo = as_type<char4>(vq[u].x), hi = as_type<char4>(vq[u].y);
        w[0] = float2(lo.x, lo.y);
        w[1] = float2(lo.z, lo.w);
        w[2] = float2(hi.x, hi.y);
        w[3] = float2(hi.z, hi.w);
      } else {
        const uchar4 b = as_type<uchar4>(vq[u].x);
        w[0] = float2(lut[b.x]);
        w[1] = float2(lut[b.y]);
        w[2] = float2(lut[b.z]);
        w[3] = float2(lut[b.w]);
      }
#pragma unroll
      for (ushort r = 0; r < L; ++r) {
        device const bfloat *xg = x + ulong(r) * K + g * 32u;
        const float4 xa = float4(*reinterpret_cast<device const bfloat4 *>(xg));
        const float4 xb = float4(*reinterpret_cast<device const bfloat4 *>(xg + 16));
        float s = w[0].x * xa.x;
        s = fma(w[0].y, xa.y, s);
        s = fma(w[1].x, xa.z, s);
        s = fma(w[1].y, xa.w, s);
        s = fma(w[2].x, xb.x, s);
        s = fma(w[2].y, xb.y, s);
        s = fma(w[3].x, xb.z, s);
        s = fma(w[3].y, xb.w, s);
        acc[r] = fma(dd[u], s, acc[r]);
      }
    }
  }
#pragma unroll
  for (ushort r = 0; r < L; ++r) {
    float s = acc[r];
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    if (c == 0)
      output[(ulong(tile) * 8u + r) * N + col] = bfloat(s);
  }
}
} // namespace

kernel void inkling_moe_rowdot2(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                device const uint *tile_count [[buffer(2)]], device const uchar *w0 [[buffer(3)]],
                                device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 lut[256];
  for (uint i = tid; i < 256u; i += 128u)
    lut[i] = half2(half(kIQ4NLValues[i & 15u]), half(kIQ4NLValues[i >> 4]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor t = tiles[group.y];
  const uint col0 = group.x * 32u + simd * 8u;
  const bool q8 = p.routed_format == GGUF_FMT_Q80;
#define INKLING_ROWDOT2_CASE(n)                                                                                       \
  case n:                                                                                                             \
    if (q8)                                                                                                           \
      inkling_rowdot2<GGUF_FMT_Q80, n>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);              \
    else                                                                                                              \
      inkling_rowdot2<GGUF_FMT_IQ4NL, n>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);            \
    break;
  switch (min(t.rows, 8u)) {
    INKLING_ROWDOT2_CASE(1)
    INKLING_ROWDOT2_CASE(2)
    INKLING_ROWDOT2_CASE(3)
    INKLING_ROWDOT2_CASE(4)
    INKLING_ROWDOT2_CASE(5)
    INKLING_ROWDOT2_CASE(6)
    INKLING_ROWDOT2_CASE(7)
    INKLING_ROWDOT2_CASE(8)
  default:
    break;
  }
#undef INKLING_ROWDOT2_CASE
}

namespace {
template <uint Fmt, ushort L>
inline void inkling_rowdot_h2_exact_impl(device const bfloat *input, device const uchar *w0, device const uchar *meta,
                                         device bfloat *output, constant MoeGgufExpertParams &p, uint expert, uint tile,
                                         uint col0, uint lane, threadgroup const half2 *lut_h2) {
  const uint K = p.input_size, N = p.output_size, groups = K / 32u;
  constexpr uint P0 = Fmt == GGUF_FMT_Q80 ? 32u : 16u;
  const uint col = col0 + lane / 4u, c = lane % 4u;
  const ulong expertRows = ulong(expert) * N;
  const ulong colBase = ulong(col / QUANT_TILE_ROWS) * groups * QUANT_TILE_ROWS + col % QUANT_TILE_ROWS;
  device const uchar *wcol = w0 + (expertRows * groups) * P0 + colBase * P0 + (Fmt == GGUF_FMT_Q80 ? 8u : 4u) * c;
  device const half *dcol = reinterpret_cast<device const half *>(meta + (expertRows * groups) * 2u) + colBase;
  device const bfloat *x = input + ulong(tile) * 8u * K + 4u * c;
  float acc[L];
#pragma unroll
  for (ushort r = 0; r < L; ++r)
    acc[r] = 0.0f;
#pragma unroll(2)
  for (uint g = 0; g < groups; ++g) {
    const ulong at = ulong(g) * QUANT_TILE_ROWS;
    const float d = float(dcol[at]);
    float2 w[4];
    if constexpr (Fmt == GGUF_FMT_Q80) {
      const uint2 v = *reinterpret_cast<device const uint2 *>(wcol + at * P0);
      const char4 lo = as_type<char4>(v.x), hi = as_type<char4>(v.y);
      w[0] = float2(lo.x, lo.y) * d;
      w[1] = float2(lo.z, lo.w) * d;
      w[2] = float2(hi.x, hi.y) * d;
      w[3] = float2(hi.z, hi.w) * d;
    } else {
      const uchar4 b = as_type<uchar4>(*reinterpret_cast<device const uint *>(wcol + at * P0));
      w[0] = float2(lut_h2[b.x]) * d;
      w[1] = float2(lut_h2[b.y]) * d;
      w[2] = float2(lut_h2[b.z]) * d;
      w[3] = float2(lut_h2[b.w]) * d;
    }
#pragma unroll
    for (ushort r = 0; r < L; ++r) {
      device const bfloat *xg = x + ulong(r) * K + g * 32u;
      const float4 xa = float4(*reinterpret_cast<device const bfloat4 *>(xg));
      const float4 xb = float4(*reinterpret_cast<device const bfloat4 *>(xg + 16));
      acc[r] = fma(w[0].x, xa.x, fma(w[0].y, xa.y, fma(w[1].x, xa.z, fma(w[1].y, xa.w, acc[r]))));
      acc[r] = fma(w[2].x, xb.x, fma(w[2].y, xb.y, fma(w[3].x, xb.z, fma(w[3].y, xb.w, acc[r]))));
    }
  }
#pragma unroll
  for (ushort r = 0; r < L; ++r) {
    float s = acc[r];
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    if (c == 0)
      output[(ulong(tile) * 8u + r) * N + col] = bfloat(s);
  }
}
} // namespace

kernel void inkling_moe_rowdot_h2_exact(device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device const uchar *w0 [[buffer(3)]],
                                        device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                        constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 lut[256];
  if (group.y >= *tile_count) return;
  const bool q8 = p.routed_format == GGUF_FMT_Q80;
  if (!q8) {
    for (uint i = tid; i < 256u; i += 128u)
      lut[i] = half2(half(kIQ4NLValues[i & 15u]), half(kIQ4NLValues[i >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const MoeTileDescriptor t = tiles[group.y];
  const uint col0 = group.x * 32u + simd * 8u;
  switch (min(t.rows, 8u)) {
  case 1: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 1>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 1>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 2: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 2>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 2>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 3: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 3>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 3>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 4: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 4>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 4>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 5: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 5>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 5>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 6: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 6>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 6>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 7: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 7>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 7>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  case 8: if (q8) inkling_rowdot_h2_exact_impl<GGUF_FMT_Q80, 8>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut);
          else    inkling_rowdot_h2_exact_impl<GGUF_FMT_IQ4NL, 8>(input, w0, meta, output, p, t.expert, group.y, col0, lane, lut); break;
  default: break;
  }
}
