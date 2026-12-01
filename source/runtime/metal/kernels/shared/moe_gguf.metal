// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h); the Apple9 register form is in
// kernels/decode/linear_gguf_sgmatrix.metal.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): threadgroup (x, y) computes
// 64 columns of grouped tile y with the weights of the tile's expert (moe_gguf_segment), in the format the tile picks
// at run time: on a 16-core M5 Pro one run-time-format dispatch over two segments is within -11..+8% of a dispatch
// per format (23040x2048 Q4_K and 92160x512 Q5_K, one to four lanes). aux is the gate of the up pass.
// Two simdgroups each stream their own 32 columns through the decode tile, grid (N / 64, tiles), on 8-row tiles
// (decode steps, short prefill chunks) or 32-row tiles (longer chunks, ops::moeGgufPrefillTile), where a tile runs the
// 8-, 16- or 32-row matmul that holds its live rows (moe_live_rows): an expert's last tile is mostly partial. On the
// 35B's real prefill routes the 32-row tiles take 17-30% less time than 64-row tiles sharing one 64-column stage over
// four 16-row simdgroups (512 and 2048 rows, 16-core M5 Pro).
template <ushort Rows, GgufEpilogue Ep>
inline void moe_gguf_expert_tile(device bfloat *input, device const MoeTileDescriptor *tiles, device const uint *tile_count,
                                 device uchar *w0, device uchar *w1, device uchar *meta, device uchar *sw0, device uchar *sw1,
                                 device uchar *smeta, device bfloat *output, device bfloat *aux,
                                 constant MoeGgufExpertParams &p, uint2 group, uint simd_lane, uint simd_group,
                                 threadgroup half *stage, threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const MoeGgufSegment s = moe_gguf_segment(tile.expert, p, w0, w1, meta, sw0, sw1, smeta);
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out = ulong(group.y) * Rows * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl,
                                            simd_group * 32 + simd_lane, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, acc);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}
template <ushort Rows, GgufEpilogue Ep>
kernel void moe_expert_gguf(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                            device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                            device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                            device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                            constant MoeGgufExpertParams &p [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Ep>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, p, group,
                                 simd_lane, simd_group, stage, tl);
}
using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                 device bfloat *, device bfloat *, constant MoeGgufExpertParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_m8_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpNone>;
template [[host_name("moe_expert_gguf_m8_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpUpWithGate>;
template [[host_name("moe_expert_gguf_m32_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone>;
template [[host_name("moe_expert_gguf_m32_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate>;


template <ushort Max, ushort Mode, typename Run>
inline void inkling_moe_live_rows(uint rows, Run run) {
  if constexpr (Mode == 2 && 4 < Max) {
    if (rows <= 4u) return run(integral_constant<ushort, 4>{});
  }
  if constexpr (8 < Max) {
    if (rows <= 8u) return run(integral_constant<ushort, 8>{});
  }
  if constexpr (Mode == 2 && 12 < Max) {
    if (rows <= 12u) return run(integral_constant<ushort, 12>{});
  }
  if constexpr (16 < Max) {
    if (rows <= 16u) return run(integral_constant<ushort, 16>{});
  }
  if constexpr (Mode == 2 && 20 < Max) {
    if (rows <= 20u) return run(integral_constant<ushort, 20>{});
  }
  if constexpr (Mode >= 1 && 24 < Max) {
    if (rows <= 24u) return run(integral_constant<ushort, 24>{});
  }
  if constexpr (Mode == 2 && 28 < Max) {
    if (rows <= 28u) return run(integral_constant<ushort, 28>{});
  }
  run(integral_constant<ushort, Max>{});
}

struct InklingMoeGuSituParams {
  uint input_size;
  uint ff;          // half of gu output (1152)
  uint out_stride;  // F (aligned ff)
  uint experts;
  uint format;
  float beta;
  float linear_beta;
};

#pragma clang fp reassociate(on)
inline bfloat inkling_situ_eval(float g, float u, float beta, float linear_beta) {
  const float act = beta * tanh(g / beta) / (1.0f + exp(-g));
  return bfloat(act * linear_beta * tanh(u / linear_beta));
}
#pragma clang fp reassociate(off)

template <class F, ushort Rows, ushort Mode>
inline void inkling_moe_gu_situ_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                     device const uint *tile_count, device uchar *w0, device uchar *w1,
                                     device uchar *meta, device bfloat *output,
                                     constant InklingMoeGuSituParams &p, uint2 group,
                                     uint simd_lane, uint simd_group, threadgroup half *stage,
                                     threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint full_out = 2u * p.ff;
  const ulong row_base = ulong(tile.expert) * full_out;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out_base = ulong(group.y) * Rows * p.out_stride;
  const uint col0 = group.x * GGUF_STAGED_COLUMNS;
  const uint origin = simd_group ? (p.ff + col0) : col0;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *my_park = reinterpret_cast<threadgroup bfloat *>(my);
  const auto run = [&](auto rows_c) {
    constexpr ushort R = decltype(rows_c)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, acc);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      my_park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
    });
  };
  inkling_moe_live_rows<Rows, Mode>(tile.rows, run);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat *gate_park = reinterpret_cast<threadgroup bfloat *>(stage);
  threadgroup bfloat *up_park = reinterpret_cast<threadgroup bfloat *>(stage + kStagedSimdgroupStage);
  for (uint row = simd_group; row < tile.rows; row += 2u) {
    const float g = float(gate_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    const float u = float(up_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    output[out_base + ulong(row) * p.out_stride + col0 + simd_lane] =
        inkling_situ_eval(g, u, p.beta, p.linear_beta);
  }
}

template <class F, ushort Rows, ushort Mode>
kernel void inkling_moe_gguf_gu_situ(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                     device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]],
                                     constant InklingMoeGuSituParams &p [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_gu_situ_tile<F, Rows, Mode>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

template <class F, ushort Rows, ushort Mode>
inline void inkling_moe_dn_spec_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                     device const uint *tile_count, device uchar *w0, device uchar *w1,
                                     device uchar *meta, device bfloat *output,
                                     constant MoeGgufExpertParams &p, uint2 group,
                                     uint simd_lane, uint simd_group, threadgroup half *stage,
                                     threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const ulong row_base = ulong(tile.expert) * p.output_size;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out_base = ulong(group.y) * Rows * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  const auto run = [&](auto rows_c) {
    constexpr ushort R = decltype(rows_c)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, acc);
    if (tile.rows == R) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        output[out_base + ulong(row) * p.output_size + origin + column] = bfloat(v);
      });
      return;
    }
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < tile.rows; ++row)
      output[out_base + ulong(row) * p.output_size + origin + simd_lane] = park[row * GGUF_STAGED_COLUMNS + simd_lane];
  };
  inkling_moe_live_rows<Rows, Mode>(tile.rows, run);
}

template <class F, ushort Rows, ushort Mode>
kernel void inkling_moe_gguf_dn_spec(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                     device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]],
                                     constant MoeGgufExpertParams &p [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_dn_spec_tile<F, Rows, Mode>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

using InklingMoeGuSituKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                    device uchar *, device uchar *, device uchar *, device bfloat *,
                                    constant InklingMoeGuSituParams &, uint2, uint, uint);
using InklingMoeDnSpecKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                    device uchar *, device uchar *, device uchar *, device bfloat *,
                                    constant MoeGgufExpertParams &, uint2, uint, uint);
template [[host_name("inkling_moe_gguf_m32_gu_situ_iq4nl")]]     kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ<FmtIQ4NL, 32, 0>;
template [[host_name("inkling_moe_gguf_m32_gu_situ_q80")]]       kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ<FmtQ80, 32, 0>;
template [[host_name("inkling_moe_gguf_m32_gu_situ_iq4nl_r24")]] kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ<FmtIQ4NL, 32, 1>;
template [[host_name("inkling_moe_gguf_m32_gu_situ_q80_r24")]]   kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ<FmtQ80, 32, 1>;
template [[host_name("inkling_moe_gguf_m32_dn_iq4nl")]]          kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec<FmtIQ4NL, 32, 0>;
template [[host_name("inkling_moe_gguf_m32_dn_q80")]]            kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec<FmtQ80, 32, 0>;
template [[host_name("inkling_moe_gguf_m32_dn_iq4nl_r24")]]      kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec<FmtIQ4NL, 32, 1>;
template [[host_name("inkling_moe_gguf_m32_dn_q80_r24")]]        kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec<FmtQ80, 32, 1>;

template <class F>
inline void inkling_moe_gu_situ_m64_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                         device const uint *tile_count, device uchar *w0, device uchar *w1,
                                         device uchar *meta, device bfloat *output,
                                         constant InklingMoeGuSituParams &p, uint2 group,
                                         uint simd_lane, uint simd_group, threadgroup half *stage,
                                         threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint full_out = 2u * p.ff;
  const ulong row_base = ulong(tile.expert) * full_out;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x0 = input + ulong(group.y) * 64u * p.input_size;
  const ulong out_base = ulong(group.y) * 64u * p.out_stride;
  const uint col0 = group.x * GGUF_STAGED_COLUMNS;
  const uint origin = simd_group ? (p.ff + col0) : col0;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *my_park = reinterpret_cast<threadgroup bfloat *>(my);
  if (tile.rows <= 32u) {
    const auto run1 = [&](auto rows_c) {
      constexpr ushort R = decltype(rows_c)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x0, p.input_size, my);
      gguf_zero(acc);
      staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x0, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        my_park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
      });
    };
    inkling_moe_live_rows<32, 1>(tile.rows, run1);
  } else {
    device bfloat *x1 = x0 + 32u * p.input_size;
    const uint rem = tile.rows - 32u;
    const auto run2 = [&](auto rows1_c) {
      constexpr ushort R1 = decltype(rows1_c)::value;
      auto acc0 = staged_accumulator<32, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x0, p.input_size, my);
      auto acc1 = staged_accumulator<R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x1, p.input_size, my);
      gguf_zero(acc0);
      gguf_zero(acc1);
      staged_accumulate_dual<F, 32, R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x0, x1, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP,
          acc0, acc1);
      gguf_elements(acc0, [&](uint row, uint column, float v) {
        my_park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
      });
      gguf_elements(acc1, [&](uint row, uint column, float v) {
        my_park[(32u + row) * GGUF_STAGED_COLUMNS + column] = bfloat(v);
      });
    };
    inkling_moe_live_rows<32, 1>(rem, run2);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat *gate_park = reinterpret_cast<threadgroup bfloat *>(stage);
  threadgroup bfloat *up_park = reinterpret_cast<threadgroup bfloat *>(stage + kStagedSimdgroupStage);
  for (uint row = simd_group; row < tile.rows; row += 2u) {
    const float g = float(gate_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    const float u = float(up_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    output[out_base + ulong(row) * p.out_stride + col0 + simd_lane] =
        inkling_situ_eval(g, u, p.beta, p.linear_beta);
  }
}

template <class F>
kernel void inkling_moe_gguf_m64_gu_situ(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                         device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                         device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                         device bfloat *output [[buffer(6)]],
                                         constant InklingMoeGuSituParams &p [[buffer(7)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint simd_lane [[thread_index_in_simdgroup]],
                                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_gu_situ_m64_tile<F>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

template <class F>
inline void inkling_moe_dn_m64_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                    device const uint *tile_count, device uchar *w0, device uchar *w1,
                                    device uchar *meta, device bfloat *output,
                                    constant MoeGgufExpertParams &p, uint2 group,
                                    uint simd_lane, uint simd_group, threadgroup half *stage,
                                    threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const ulong row_base = ulong(tile.expert) * p.output_size;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x0 = input + ulong(group.y) * 64u * p.input_size;
  const ulong out_base = ulong(group.y) * 64u * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  if (tile.rows <= 32u) {
    const auto run1 = [&](auto rows_c) {
      constexpr ushort R = decltype(rows_c)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x0, p.input_size, my);
      gguf_zero(acc);
      staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x0, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, acc);
      if (tile.rows == R) {
        gguf_elements(acc, [&](uint row, uint column, float v) {
          output[out_base + ulong(row) * p.output_size + origin + column] = bfloat(v);
        });
        return;
      }
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
      });
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint row = 0; row < tile.rows; ++row)
        output[out_base + ulong(row) * p.output_size + origin + simd_lane] = park[row * GGUF_STAGED_COLUMNS + simd_lane];
    };
    inkling_moe_live_rows<32, 1>(tile.rows, run1);
  } else {
    device bfloat *x1 = x0 + 32u * p.input_size;
    const uint rem = tile.rows - 32u;
    const auto run2 = [&](auto rows1_c) {
      constexpr ushort R1 = decltype(rows1_c)::value;
      auto acc0 = staged_accumulator<32, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x0, p.input_size, my);
      auto acc1 = staged_accumulator<R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x1, p.input_size, my);
      gguf_zero(acc0);
      gguf_zero(acc1);
      staged_accumulate_dual<F, 32, R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x0, x1, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP,
          acc0, acc1);
      gguf_elements(acc0, [&](uint row, uint column, float v) {
        output[out_base + ulong(row) * p.output_size + origin + column] = bfloat(v);
      });
      if (rem == R1) {
        gguf_elements(acc1, [&](uint row, uint column, float v) {
          output[out_base + ulong(32u + row) * p.output_size + origin + column] = bfloat(v);
        });
        return;
      }
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      gguf_elements(acc1, [&](uint row, uint column, float v) {
        park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
      });
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint row = 0; row < rem; ++row)
        output[out_base + ulong(32u + row) * p.output_size + origin + simd_lane] = park[row * GGUF_STAGED_COLUMNS + simd_lane];
    };
    inkling_moe_live_rows<32, 1>(rem, run2);
  }
}

template <class F>
kernel void inkling_moe_gguf_m64_dn(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                    device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                    device bfloat *output [[buffer(6)]],
                                    constant MoeGgufExpertParams &p [[buffer(7)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_dn_m64_tile<F>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

template [[host_name("inkling_moe_gguf_m64_gu_situ_iq4nl")]] kernel InklingMoeGuSituKernel inkling_moe_gguf_m64_gu_situ<FmtIQ4NL>;
template [[host_name("inkling_moe_gguf_m64_gu_situ_q80")]]   kernel InklingMoeGuSituKernel inkling_moe_gguf_m64_gu_situ<FmtQ80>;
template [[host_name("inkling_moe_gguf_m64_dn_iq4nl")]]      kernel InklingMoeDnSpecKernel inkling_moe_gguf_m64_dn<FmtIQ4NL>;
template [[host_name("inkling_moe_gguf_m64_dn_q80")]]        kernel InklingMoeDnSpecKernel inkling_moe_gguf_m64_dn<FmtQ80>;


// KS=64 variants of m32_gu_situ_r24 and m32_dn_r24: half barriers, 2x deeper matmul2d(R, 32, 64), 17 KB TG mem (<=24 KB).
template <class F, ushort Rows, ushort Mode, ushort KS>
inline void inkling_moe_gu_situ_ks_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                        device const uint *tile_count, device uchar *w0, device uchar *w1,
                                        device uchar *meta, device bfloat *output,
                                        constant InklingMoeGuSituParams &p, uint2 group,
                                        uint simd_lane, uint simd_group, threadgroup half *stage,
                                        threadgroup half2 *tl) {
  constexpr uint kSgStage = 2u * GGUF_STAGED_COLUMNS * KS;
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint full_out = 2u * p.ff;
  const ulong row_base = ulong(tile.expert) * full_out;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out_base = ulong(group.y) * Rows * p.out_stride;
  const uint col0 = group.x * GGUF_STAGED_COLUMNS;
  const uint origin = simd_group ? (p.ff + col0) : col0;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kSgStage;
  threadgroup bfloat *my_park = reinterpret_cast<threadgroup bfloat *>(my);
  const auto run = [&](auto rows_c) {
    constexpr ushort R = decltype(rows_c)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, KS>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<F, R, GGUF_STAGED_COLUMNS, KS>(
        x, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / KS, acc);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      my_park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
    });
  };
  inkling_moe_live_rows<Rows, Mode>(tile.rows, run);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat *gate_park = reinterpret_cast<threadgroup bfloat *>(stage);
  threadgroup bfloat *up_park = reinterpret_cast<threadgroup bfloat *>(stage + kSgStage);
  for (uint row = simd_group; row < tile.rows; row += 2u) {
    const float g = float(gate_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    const float u = float(up_park[row * GGUF_STAGED_COLUMNS + simd_lane]);
    output[out_base + ulong(row) * p.out_stride + col0 + simd_lane] =
        inkling_situ_eval(g, u, p.beta, p.linear_beta);
  }
}

template <class F, ushort Rows, ushort Mode, ushort KS>
kernel void inkling_moe_gguf_gu_situ_ks(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                        device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                        device bfloat *output [[buffer(6)]],
                                        constant InklingMoeGuSituParams &p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[2 * 2 * GGUF_STAGED_COLUMNS * KS];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_gu_situ_ks_tile<F, Rows, Mode, KS>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

template <class F, ushort Rows, ushort Mode, ushort KS>
inline void inkling_moe_dn_spec_ks_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                        device const uint *tile_count, device uchar *w0, device uchar *w1,
                                        device uchar *meta, device bfloat *output,
                                        constant MoeGgufExpertParams &p, uint2 group,
                                        uint simd_lane, uint simd_group, threadgroup half *stage,
                                        threadgroup half2 *tl) {
  constexpr uint kSgStage = 2u * GGUF_STAGED_COLUMNS * KS;
  if (group.y >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const ulong row_base = ulong(tile.expert) * p.output_size;
  const ulong groups = p.input_size / 32u;
  device uchar *ew0 = w0 + row_base * groups * F::P0;
  device uchar *ew1 = w1 + row_base * groups * F::P1;
  device uchar *emeta = meta + row_base * (groups / F::MetaGroups) * F::MetaBytes;
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out_base = ulong(group.y) * Rows * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  quant_pair_table<F>(tl, simd_group * 32u + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half *my = stage + simd_group * kSgStage;
  const auto run = [&](auto rows_c) {
    constexpr ushort R = decltype(rows_c)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, KS>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<F, R, GGUF_STAGED_COLUMNS, KS>(
        x, ew0, ew1, emeta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / KS, acc);
    if (tile.rows == R) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        output[out_base + ulong(row) * p.output_size + origin + column] = bfloat(v);
      });
      return;
    }
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < tile.rows; ++row)
      output[out_base + ulong(row) * p.output_size + origin + simd_lane] = park[row * GGUF_STAGED_COLUMNS + simd_lane];
  };
  inkling_moe_live_rows<Rows, Mode>(tile.rows, run);
}

template <class F, ushort Rows, ushort Mode, ushort KS>
kernel void inkling_moe_gguf_dn_spec_ks(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                        device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                        device bfloat *output [[buffer(6)]],
                                        constant MoeGgufExpertParams &p [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[2 * 2 * GGUF_STAGED_COLUMNS * KS];
  threadgroup half2 tl[(F::Kind == QuantCodebook || quant_has_table<F>::value) ? kQuantPairTableEntries : 1];
  inkling_moe_dn_spec_ks_tile<F, Rows, Mode, KS>(input, tiles, tile_count, w0, w1, meta, output, p, group, simd_lane, simd_group, stage, tl);
}

template [[host_name("inkling_moe_gguf_m32_gu_situ_iq4nl_r24_k64")]] kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ_ks<FmtIQ4NL, 32, 1, 64>;
template [[host_name("inkling_moe_gguf_m32_gu_situ_q80_r24_k64")]]   kernel InklingMoeGuSituKernel inkling_moe_gguf_gu_situ_ks<FmtQ80, 32, 1, 64>;
template [[host_name("inkling_moe_gguf_m32_dn_iq4nl_r24_k64")]]      kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec_ks<FmtIQ4NL, 32, 1, 64>;
template [[host_name("inkling_moe_gguf_m32_dn_q80_r24_k64")]]        kernel InklingMoeDnSpecKernel inkling_moe_gguf_dn_spec_ks<FmtQ80, 32, 1, 64>;

// Ported from the M5/M6 release-candidate path (INKLING_PREFILL_PAIRED).
// Two simdgroups project matching gate/up columns. Preserve the BF16
// boundary of the separate kernels before evaluating the activation.
struct InklingPairedProjection {
  MoeGgufExpertParams ep;
  uint stride;
  float beta, linearBeta;
};
kernel void inkling_m32_paired_situ(device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]], device const uint *count [[buffer(2)]],
    device uchar *w0 [[buffer(3)]], device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
    device bfloat *output [[buffer(6)]], constant InklingPairedProjection &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= *count) return;
  const auto tile = tiles[group.y];
  const auto s = moe_gguf_segment(tile.expert, p.ep, w0, w1, meta, w0, w1, meta);
  const uint ff = p.ep.output_size / 2;
  const uint col = group.x * GGUF_STAGED_COLUMNS;
  device bfloat *x = input + ulong(group.y) * 32 * p.ep.input_size;
  threadgroup half stages[kStagedStages];
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(stages + sg * kStagedSimdgroupStage);
  threadgroup half *stage = stages + sg * kStagedSimdgroupStage;
  quant_pair_table<FmtIQ4NL>(table, sg * 32 + lane, 64);
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.ep.input_size, stage);
    gguf_zero(acc);
    staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, s.w0, s.w1, s.meta, p.ep.input_size, col + sg * ff, stage, table, lane, 0,
        p.ep.input_size / GGUF_STAGED_STEP, acc);
    gguf_elements(acc, [&](uint row, uint j, float v) {
      park[row * GGUF_STAGED_COLUMNS + j] = bfloat(v);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) {
#pragma clang fp reassociate(on)
      threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stages);
      for (uint row = 0; row < tile.rows; ++row) {
        const uint index = row * GGUF_STAGED_COLUMNS + lane;
        const float g = float(gate[index]), u = float(park[index]);
        const float a = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
        output[(ulong(group.y) * 32 + row) * p.stride + col + lane] = bfloat(a * p.linearBeta * tanh(u / p.linearBeta));
      }
    }
  };
  moe_live_rows<32>(tile.rows, run);
}
