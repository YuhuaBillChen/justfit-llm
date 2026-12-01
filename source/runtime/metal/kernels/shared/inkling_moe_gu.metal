// INKLING_MOE_SGU=1 (research, default off): the Inkling MoE gate/up pass of IQ4_NL experts with the activation in
// one dispatch, after Splash 1.7.2's moe_expert_gguf_gate_up (kernels/shared/moe_gguf.metal there): threadgroup
// (x, y) runs a gate simdgroup and an up simdgroup on the same 32 columns x of tile y, grid (ff / 32, tiles), 64
// threads. A tile of at most 2 live rows runs the column tile (each lane one column, its groups decoded through the
// pair table, fp32 sums of its live rows), a tile of more the 8-row staged tile (matmul2d on a half stage). Each
// simdgroup parks its sums as bf16 (the bf16 gate/up boundary of the row-dot pass), then all 64 threads write
// situ(gate, up) = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb) as bf16, inkling_situ_live's expression.
// InklingSguParams.ep is the gate/up tensor's (input K, output 2 ff); the activation rows have `stride` columns.
// WritePre (not instantiated; analysis builds) also writes the bf16 gate/up values to `pre`.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

struct InklingSguParams {
  MoeGgufExpertParams ep;
  uint ff;
  uint stride;
  float beta, linear_beta;
};

namespace {
constant constexpr ushort kSguColumnRows = 2;

// The column tile: lane `simd_lane` owns column `column` of the expert's gate/up tensor (IQ4_NL, the engine's plane
// layout: column-group (col, g) at ((col / T) groups + g) T + col % T, 16 index bytes in plane 0, a half d in meta).
inline void sgu_column(device const bfloat *x, uint rows, uint K, device const uchar *w0, device const uchar *meta,
                       uint column, threadgroup const half2 *tl, thread float (&sums)[kSguColumnRows]) {
  const uint groups = K / 32u;
  const ulong base = ulong(column / QUANT_TILE_ROWS) * groups * QUANT_TILE_ROWS + column % QUANT_TILE_ROWS;
  device const uchar *wc = w0 + base * 16u;
  device const half *dc = reinterpret_cast<device const half *>(meta) + base;
  sums[0] = 0.0f;
  sums[1] = 0.0f;
  uint4 q = *reinterpret_cast<device const uint4 *>(wc);
  half d = dc[0];
  for (uint g = 0; g < groups; ++g) {
    const uint4 qg = q;
    const float dg = float(d);
    if (g + 1u < groups) {
      q = *reinterpret_cast<device const uint4 *>(wc + ulong(g + 1u) * QUANT_TILE_ROWS * 16u);
      d = dc[ulong(g + 1u) * QUANT_TILE_ROWS];
    }
    // the group's 32 weights (codebook values; d applied once per group and row)
    float2 w[16];
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
#pragma unroll
      for (ushort p = 0; p < 4; ++p)
        w[c * 4 + p] = float2(tl[(qg[c] >> (8u * p)) & 255u]);
#pragma unroll
    for (ushort r = 0; r < kSguColumnRows; ++r) {
      if (r >= rows)
        break;
      device const bfloat *xg = x + ulong(r) * K + g * 32u;
      float s = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c)
#pragma unroll
        for (ushort p = 0; p < 4; ++p) {
          // pair p of chunk c: elements e0 = 16 (p >> 1) + 4c + 2 (p & 1), e0 + 1
          const float2 xv = float2(*reinterpret_cast<device const bfloat2 *>(xg + 16u * (p >> 1) + 4u * c + 2u * (p & 1u)));
          s = s + w[c * 4 + p].x * xv.x;
          s = s + w[c * 4 + p].y * xv.y;
        }
      sums[r] = sums[r] + s * dg;
    }
  }
}
} // namespace

template <bool WritePre>
kernel void inkling_moe_gu_sgu(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                               device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                               device bfloat *act [[buffer(6)]], device bfloat *pre [[buffer(7)]],
                               constant InklingSguParams &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup bfloat park[2][8 * 32];
  (void)w1; // IQ4_NL has no second plane
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint thread_index = simd_group * 32u + simd_lane;
  quant_pair_table<FmtIQ4NL>(tl, thread_index, 64u);
  const bool up = simd_group == 1u;
  const uint K = p.ep.input_size, N = p.ep.output_size, ff = p.ff;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  const uint origin = (up ? ff : 0u) + group.x * 32u;
  device bfloat *x = input + ulong(group.y) * 8u * K;
  threadgroup bfloat *my = park[up ? 1 : 0];
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    sgu_column(x, tile.rows, K, ew0, emeta, origin + simd_lane, tl, sums);
    for (uint r = 0; r < tile.rows; ++r)
      my[r * 32u + simd_lane] = bfloat(sums[r]);
  } else {
    threadgroup half *st = stage + simd_group * kStagedSimdgroupStage;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, st);
      gguf_zero(acc);
      staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, ew0, ew0, emeta, K, origin, st, tl, simd_lane, 0,
                                                                         K / GGUF_STAGED_STEP, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < 8u)
          my[row * 32u + column] = bfloat(v);
      });
    };
    moe_live_rows<8>(tile.rows, run);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < tile.rows * 32u; i += 64u) {
    const uint row = i / 32u, c = i % 32u;
    const float g = float(park[0][i]), u = float(park[1][i]);
    const ulong grow = ulong(group.y) * 8u + row;
    if (WritePre) {
      pre[grow * 2u * ff + group.x * 32u + c] = park[0][i];
      pre[grow * 2u * ff + ff + group.x * 32u + c] = park[1][i];
    }
    const float a = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
    act[grow * p.stride + group.x * 32u + c] = bfloat(a * p.linear_beta * tanh(u / p.linear_beta));
  }
}
using InklingSguKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                              device uchar *, device uchar *, device bfloat *, device bfloat *,
                              constant InklingSguParams &, uint2, uint, uint);
template [[host_name("inkling_moe_gu_sgu")]] kernel InklingSguKernel inkling_moe_gu_sgu<false>;

// INKLING_MOE_SGD=1 (research, default off): the IQ4_NL down pass in the same scheme, one dispatch: threadgroup
// (x, y) runs two simdgroups on columns 64 x .. + 64 of tile y (32 each), grid (N / 64, tiles), 64 threads; a tile of
// at most 2 live rows on the column tile, more on the 8-row staged tile; bf16 outputs of the live rows, as the row-dot.
kernel void inkling_moe_dn_sgd(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                               device uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                               constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  quant_pair_table<FmtIQ4NL>(tl, simd_group * 32u + simd_lane, 64u);
  const uint K = p.input_size, N = p.output_size;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  const uint origin = group.x * 64u + simd_group * 32u;
  device bfloat *x = input + ulong(group.y) * 8u * K;
  const ulong out = ulong(group.y) * 8u * N;
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    sgu_column(x, tile.rows, K, ew0, emeta, origin + simd_lane, tl, sums);
    for (uint r = 0; r < tile.rows; ++r)
      output[out + ulong(r) * N + origin + simd_lane] = bfloat(sums[r]);
  } else {
    threadgroup half *st = stage + simd_group * kStagedSimdgroupStage;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, st);
      gguf_zero(acc);
      staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, ew0, ew0, emeta, K, origin, st, tl, simd_lane, 0,
                                                                         K / GGUF_STAGED_STEP, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < tile.rows)
          output[out + ulong(row) * N + origin + column] = bfloat(v);
      });
    };
    moe_live_rows<8>(tile.rows, run);
  }
}

// ---- private screen (moe-k2): the SGU/SGD passes over two K partitions, after Splash 1.7.4's m8k2 tiles
// (moe_expert_gguf_gate_up / _down with Partitions = 2): twice the simdgroups on the same 32 columns, simdgroup
// s on partition s / 2 of K; each parks its fp32 sums, the partitions are added in order (p0 + p1), then rounded to
// bf16 as before. Summation order changes (two partial sums), so not bitwise to the one-partition passes.
namespace {
template <bool Direct>
inline void sgu_column_range(device const bfloat *x, uint rows, uint K, device const uchar *w0, device const uchar *meta,
                             uint column, uint g0, uint g1, threadgroup const half2 *tl, thread float (&sums)[kSguColumnRows],
                             thread const uint *sourceRows) {
  const uint groups = K / 32u;
  const ulong base = ulong(column / QUANT_TILE_ROWS) * groups * QUANT_TILE_ROWS + column % QUANT_TILE_ROWS;
  device const uchar *wc = w0 + base * 16u;
  device const half *dc = reinterpret_cast<device const half *>(meta) + base;
  sums[0] = 0.0f;
  sums[1] = 0.0f;
  uint4 q = *reinterpret_cast<device const uint4 *>(wc + ulong(g0) * QUANT_TILE_ROWS * 16u);
  half d = dc[ulong(g0) * QUANT_TILE_ROWS];
  for (uint g = g0; g < g1; ++g) {
    const uint4 qg = q;
    const float dg = float(d);
    if (g + 1u < g1) {
      q = *reinterpret_cast<device const uint4 *>(wc + ulong(g + 1u) * QUANT_TILE_ROWS * 16u);
      d = dc[ulong(g + 1u) * QUANT_TILE_ROWS];
    }
    float2 w[16];
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
#pragma unroll
      for (ushort p = 0; p < 4; ++p)
        w[c * 4 + p] = float2(tl[(qg[c] >> (8u * p)) & 255u]);
#pragma unroll
    for (ushort r = 0; r < kSguColumnRows; ++r) {
      if (r >= rows)
        break;
      device const bfloat *xg = x + ulong(Direct ? sourceRows[r] : r) * K + g * 32u;
      float s = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c)
#pragma unroll
        for (ushort p = 0; p < 4; ++p) {
          const float2 xv = float2(*reinterpret_cast<device const bfloat2 *>(xg + 16u * (p >> 1) + 4u * c + 2u * (p & 1u)));
          s = s + w[c * 4 + p].x * xv.x;
          s = s + w[c * 4 + p].y * xv.y;
        }
      sums[r] = sums[r] + s * dg;
    }
  }
}
} // namespace

struct InklingSguDirectParams { InklingSguParams sgu; uint routes_per_row; };

kernel void inkling_moe_gu_sgu_direct_k2(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                  device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                  device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]],
                                  device bfloat *act [[buffer(6)]], device const uint *routes [[buffer(7)]],
                                  constant InklingSguDirectParams &params [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                                  uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[2 * kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup float part[4][8 * 32];
  threadgroup bfloat park[2][8 * 32];
  (void)w1;
  constant InklingSguParams &p = params.sgu;
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint thread_index = simd_group * 32u + simd_lane;
  quant_pair_table<FmtIQ4NL>(tl, thread_index, 128u);
  const bool up = (simd_group & 1u) != 0u;
  const uint partition = simd_group >> 1;
  const uint K = p.ep.input_size, N = p.ep.output_size, ff = p.ff;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  const uint origin = (up ? ff : 0u) + group.x * 32u;
  uint sourceRows[8];
  for (uint r = 0; r < tile.rows; ++r)
    sourceRows[r] = routes[group.y * 8u + r] / params.routes_per_row;
  device bfloat *x = input;
  threadgroup float *mine = part[simd_group];
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    const uint half_groups = uint(groups) / 2u;
    sgu_column_range<true>(x, tile.rows, K, ew0, emeta, origin + simd_lane, partition ? half_groups : 0u,
                     partition ? uint(groups) : half_groups, tl, sums, sourceRows);
    for (uint r = 0; r < tile.rows; ++r)
      mine[r * 32u + simd_lane] = sums[r];
  } else {
    threadgroup half *st = stage + simd_group * kStagedSimdgroupStage;
    const uint steps = K / GGUF_STAGED_STEP, half_steps = steps / 2u;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, st);
      gguf_zero(acc);
      staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, ew0, ew0, emeta, K, origin, st, tl, simd_lane,
                                                                         partition ? half_steps : 0u,
                                                                         partition ? steps : half_steps, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < 8u)
          mine[row * 32u + column] = v;
      });
    };
    // Run all original input rows and select only this expert's routes.
    moe_live_rows<8>(8u, run);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < 2u * tile.rows * 32u; i += 128u) {
    const uint u = i / (tile.rows * 32u), j = i % (tile.rows * 32u);
    const uint source = (tile.rows <= kSguColumnRows ? j / 32u : sourceRows[j / 32u]) * 32u + j % 32u;
    park[u][j] = bfloat(part[u][source] + part[2u + u][source]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < tile.rows * 32u; i += 128u) {
    const uint row = i / 32u, c = i % 32u;
    const float g = float(park[0][i]), u = float(park[1][i]);
    const ulong grow = ulong(group.y) * 8u + row;
    const float a = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
    act[grow * p.stride + group.x * 32u + c] = bfloat(a * p.linear_beta * tanh(u / p.linear_beta));
  }
}

kernel void inkling_moe_dn_sgd_k2(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                  device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                  device uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                  constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                  uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[2 * kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup float part[4][8 * 32];
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint thread_index = simd_group * 32u + simd_lane;
  quant_pair_table<FmtIQ4NL>(tl, thread_index, 128u);
  const uint half_ = simd_group & 1u, partition = simd_group >> 1;
  const uint K = p.input_size, N = p.output_size;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  const uint origin = group.x * 64u + half_ * 32u;
  device bfloat *x = input + ulong(group.y) * 8u * K;
  const ulong out = ulong(group.y) * 8u * N;
  threadgroup float *mine = part[simd_group];
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    const uint half_groups = uint(groups) / 2u;
    sgu_column_range<false>(x, tile.rows, K, ew0, emeta, origin + simd_lane, partition ? half_groups : 0u,
                     partition ? uint(groups) : half_groups, tl, sums, nullptr);
    for (uint r = 0; r < tile.rows; ++r)
      mine[r * 32u + simd_lane] = sums[r];
  } else {
    threadgroup half *st = stage + simd_group * kStagedSimdgroupStage;
    const uint steps = K / GGUF_STAGED_STEP, half_steps = steps / 2u;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, st);
      gguf_zero(acc);
      staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, ew0, ew0, emeta, K, origin, st, tl, simd_lane,
                                                                         partition ? half_steps : 0u,
                                                                         partition ? steps : half_steps, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < 8u)
          mine[row * 32u + column] = v;
      });
    };
    moe_live_rows<8>(tile.rows, run);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < 2u * tile.rows * 32u; i += 128u) {
    const uint h = i / (tile.rows * 32u), j = i % (tile.rows * 32u), row = j / 32u, c = j % 32u;
    output[out + ulong(row) * N + group.x * 64u + h * 32u + c] = bfloat(part[h][j] + part[2u + h][j]);
  }
}

kernel void inkling_moe_gu_sgu_direct_wide(device bfloat *input [[buffer(0)]],
                                  device const MoeTileDescriptor *tiles [[buffer(1)]],
                                  device const uint *tile_count [[buffer(2)]],
                                  device uchar *w0 [[buffer(3)]], device uchar *w1 [[buffer(4)]],
                                  device uchar *meta [[buffer(5)]], device bfloat *act [[buffer(6)]],
                                  device const uint *routes [[buffer(7)]],
                                  constant InklingSguDirectParams &params [[buffer(8)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup bfloat park[2][16 * GGUF_STAGED_COLUMNS];
  (void)w1;
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  const uint thread_index = sg * 32u + lane;
  quant_pair_table<FmtIQ4NL>(tl, thread_index, 64u);
  constant InklingSguParams &p = params.sgu;
  const uint K = p.ep.input_size, N = p.ep.output_size;
  const uint origin = (sg ? p.ff : 0u) + group.x * 32u;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  uint sourceRows[16];
  for (uint r = 0; r < tile.rows; ++r)
    sourceRows[r] = routes[group.y * 16u + r] / params.routes_per_row;
  threadgroup bfloat *my = park[sg];
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    sgu_column_range<true>(input, tile.rows, K, ew0, emeta, origin + lane, 0u, uint(groups), tl, sums, sourceRows);
    for (uint r = 0; r < tile.rows; ++r)
      my[r * 32u + lane] = bfloat(sums[r]);
  } else {
    threadgroup half *st = stage + sg * kStagedSimdgroupStage;
    auto acc = staged_accumulator<16, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, K, st);
    gguf_zero(acc);
    staged_accumulate<FmtIQ4NL, 16, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        input, ew0, ew0, emeta, K, origin, st, tl, lane, 0u, K / GGUF_STAGED_STEP, acc);
    gguf_elements(acc, [&](uint row, uint column, float value) { my[row * 32u + column] = bfloat(value); });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index; i < tile.rows * 32u; i += 64u) {
    const uint row = i / 32u, col = i % 32u;
    const uint q = (tile.rows <= kSguColumnRows ? row : sourceRows[row]) * 32u + col;
    const float g = float(park[0][q]), u = float(park[1][q]);
    const ulong out = ulong(group.y) * 16u + row;
    const float a = p.beta * tanh(g / p.beta) / (1.0f + exp(-g));
    act[out * p.stride + group.x * 32u + col] = bfloat(a * p.linear_beta * tanh(u / p.linear_beta));
  }
}

kernel void inkling_moe_dn_sgd_wide(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                               device uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                               constant MoeGgufExpertParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages];
  threadgroup half2 tl[kQuantPairTableEntries];
  if (group.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.y];
  quant_pair_table<FmtIQ4NL>(tl, simd_group * 32u + simd_lane, 64u);
  const uint K = p.input_size, N = p.output_size;
  const ulong groups = K / 32u;
  device uchar *ew0 = w0 + ulong(tile.expert) * N * groups * 16u;
  device uchar *emeta = meta + ulong(tile.expert) * N * groups * 2u;
  const uint origin = group.x * 64u + simd_group * 32u;
  device bfloat *x = input + ulong(group.y) * 16u * K;
  const ulong out = ulong(group.y) * 16u * N;
  if (tile.rows <= kSguColumnRows) {
    float sums[kSguColumnRows];
    sgu_column(x, tile.rows, K, ew0, emeta, origin + simd_lane, tl, sums);
    for (uint r = 0; r < tile.rows; ++r)
      output[out + ulong(r) * N + origin + simd_lane] = bfloat(sums[r]);
  } else {
    threadgroup half *st = stage + simd_group * kStagedSimdgroupStage;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, st);
      gguf_zero(acc);
      staged_accumulate<FmtIQ4NL, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, ew0, ew0, emeta, K, origin, st, tl, simd_lane, 0,
                                                                         K / GGUF_STAGED_STEP, acc);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        if (row < tile.rows)
          output[out + ulong(row) * N + origin + column] = bfloat(v);
      });
    };
    moe_live_rows<16>(tile.rows, run);
  }
}
