// INKLING_F24_I8QK (M5 private research, default off): the global F24 verify tile (G = 3, rows <= 8, no window) with
// S = Q K^T in int8 on the tensor units (matmul2d, 8 simdgroups, int32 sums). Each threadgroup quantizes its 24 fused
// Q rows into threadgroup int8 once (per-row scale max|q| / 127); per 32-key page the TQ4 codes are mapped to int8
// (round(127 cb / max|cb|)) in threadgroup memory with per-key scales norm * max|cb| / (127 * 8). The scores are the
// int32 sums times both scales, then F24's softmax with the relative bias, its V decode and PV products, and its
// partials for inkling_attention_merge_tq4. Same pages, splits and merge; no buffer beyond F24's.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "metal/abi/Inkling.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/tq4_paging.h"

namespace {
inline device uchar *i8Extent(device const JustFitKvPage *table, uint pos, thread uint &index) {
  const JustFitKvPage entry = table[pos / JUSTFIT_TARGET_KV_BLOCK_TOKENS];
  index = uint(entry) & JUSTFIT_KV_PAGE_INDEX_MASK;
  return reinterpret_cast<device uchar *>(entry - index);
}
inline ushort i8Row(uint lane) { return ushort(((lane >> 2) & 4) | ((lane >> 1) & 3)); }
inline ushort i8Col(uint lane) { return ushort((((lane >> 2) & 2) << 1) | ((lane & 1) << 1)); }
constant float kCbMax = 0.168522835f;
} // namespace

template <bool Tree, bool Wide = false>
inline void inklingAttention24I8(
    device const float *q, device const JustFitKvPage *table, device const InklingTreeVerify *tree,
    device const float *r, device const float *relbias, device const float *sinks, device float *part,
    constant InklingAttentionParams &p, uint3 group, uint tid, uint simd, uint lane,
    threadgroup half (&kv)[32][128], threadgroup int8_t (&kq)[32 * 128], threadgroup int8_t (&q8)[24 * 128],
    threadgroup int (&sci)[24 * 32], threadgroup half (&pt)[32][32], threadgroup float (&mrow)[32],
    threadgroup float (&lrow)[32], threadgroup float (&srow)[32], threadgroup float (&cb)[16],
    threadgroup float (&kscale)[32], threadgroup float (&qscale)[24], threadgroup int8_t (&cb8)[16]) {
  using namespace mpp::tensor_ops;
  constexpr uint G = 3, N = 32;
  typedef simdgroup_matrix<half, 8, 8> hmat;
  const uint kvh = group.y, z = group.z;
  const uint rowBase = Wide ? group.x * 8u : 0u;
  // The tile still sees every key of the original tree, including ancestors
  // whose physical row is in its sibling query tile.
  const uint M = G * (Wide ? min(8u, p.rows - rowBase) : p.rows);
  const uint last = p.start + p.rows - 1u;
  const uint pages = last / N + 1u, per = (pages + p.splits - 1u) / p.splits;
  const uint pBegin = min(pages, z * per), pEnd = min(pages, z * per + per);
  if (tid < 16u) {
    cb[tid] = JustFitTQ4Codebook[tid];
    cb8[tid] = int8_t(rint(JustFitTQ4Codebook[tid] / kCbMax * 127.0f));
  }
  if (tid < 32u) {
    mrow[tid] = -INFINITY;
    lrow[tid] = 0.0f;
    srow[tid] = 1.0f;
  }
  // Q rows -> int8 (per fused row scale): 8 threads a row, 16 dimensions each
  if (tid < 192u) {
    const uint f = tid / 8u, d0 = (tid % 8u) * 16u, row = f / G + rowBase, head = kvh * G + f % G;
    float v[16], m = 0.0f;
    for (uint i = 0; i < 16u; ++i) {
      v[i] = f < M ? q[ulong(row) * p.q_stride + head * 128u + d0 + i] : 0.0f;
      m = max(m, fabs(v[i]));
    }
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    const float sc = m > 0.0f ? m / 127.0f : 1.0f;
    for (uint i = 0; i < 16u; ++i)
      q8[f * 128u + d0 + i] = int8_t(clamp(rint(v[i] / sc), -127.0f, 127.0f));
    if (tid % 8u == 0u)
      qscale[f] = sc;
  }
  const uint rt = simd / 2u, half2i = simd % 2u;
  const bool mma = simd < 6u && rt * 8u < M;
  simdgroup_float8x8 of[8];
  for (uint t = 0; t < 8u; ++t)
    of[t] = simdgroup_float8x8(0.0f);
  const uint sf = tid / 8u, c0 = (tid % 8u) * 4u;
  const bool sLive = sf < M;
  const uint sRow = sf / G + rowBase, sHead = kvh * G + sf % G;
  const uint sPos = p.start + (Tree ? (sLive ? tree->depth[sRow] : 0u) : sRow);
  const uint ancestors = Tree && sLive ? tree->ancestors[sRow] : 0u;
  const float sink = sLive && !(p.flags & 1u) ? sinks[ulong(sRow) * p.s_stride + sHead] : 0.0f;
  float rq[16];
  for (uint k = 0; k < 16u; ++k)
    rq[k] = (sLive && k < p.rel_dim) ? r[ulong(sRow) * p.r_stride + sHead * p.rel_dim + k] : 0.0f;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  auto qtensor = tensor(&q8[0], dextents<int, 2>{128, 24}, array<int, 2>{1, 128});
  auto qslice = qtensor.slice<128, 24>(0, 0);
  auto ktensor = tensor(&kq[0], dextents<int, 2>{128, 32}, array<int, 2>{1, 128});
  auto kslice = ktensor.slice<128, 32>(0, 0);
  auto stensor = tensor(&sci[0], dextents<int, 2>{32, 24}, array<int, 2>{1, 32});
  constexpr auto qkDesc = matmul2d_descriptor(24, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<qkDesc, execution_simdgroups<8>> qk;
  for (uint page = pBegin; page < pEnd; ++page) {
    const uint k0 = page * N;
    uint pageIndex;
    device uchar *extent = i8Extent(table, k0, pageIndex);
    device const uint *kWords =
        reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(
        extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the last page's scores, PV and K codes are consumed
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup int8_t *dst = &kq[j * 128u + w * 8u];
      if (kp <= last) {
        const ulong vec = ulong(j) * p.kv_heads + kvh;
        const uint word = kWords[vec * 16u + w];
        for (uint e = 0; e < 8u; ++e)
          dst[e] = cb8[(word >> (e * 4u)) & 15u];
        if (w == 0u)
          kscale[j] = float(kNorms[vec]) * kCbMax / (127.0f * 8.0f);
      } else {
        for (uint e = 0; e < 8u; ++e)
          dst[e] = 0;
        if (w == 0u)
          kscale[j] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto s = qk.template get_destination_cooperative_tensor<decltype(qslice), decltype(kslice), int>();
      qk.run(qslice, kslice, s);
      s.store(stensor.slice<32, 24>(0, 0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      float v4[4], mx = -INFINITY;
      const float qs = sLive ? qscale[sf] : 0.0f;
      for (uint c = 0; c < 4u; ++c) {
        const uint kp = k0 + c0 + c;
        float sv = -INFINITY;
        const bool treeKey = Tree && kp >= p.start && kp <= last;
        const bool visible = treeKey ? (ancestors & (1u << (kp - p.start))) != 0u : kp <= sPos;
        const uint pos = treeKey ? p.start + tree->depth[kp - p.start] : kp;
        if (sLive && visible) {
          sv = float(sci[sf * 32u + c0 + c]) * qs * kscale[c0 + c] * p.scale - sink;
          const uint dist = sPos - pos;
          if (dist < p.extent) {
            float b = 0;
            for (uint k = 0; k < 16u; ++k)
              b += rq[k] * relbias[dist * p.rel_dim + k];
            sv += b;
          }
        }
        v4[c] = sv;
        mx = max(mx, sv);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      mx = max(mx, simd_shuffle_xor(mx, 4));
      const float m0 = mrow[sf], nm = max(m0, mx);
      float ps = 0;
      for (uint c = 0; c < 4u; ++c) {
        const float e = v4[c] == -INFINITY ? 0.0f : exp(v4[c] - nm);
        pt[sf][c0 + c] = half(e);
        ps += e;
      }
      ps += simd_shuffle_xor(ps, 1);
      ps += simd_shuffle_xor(ps, 2);
      ps += simd_shuffle_xor(ps, 4);
      if (c0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        srow[sf] = scale;
        lrow[sf] = lrow[sf] * scale + ps;
        mrow[sf] = nm;
      }
    }
    {
      device const uint *vWords = reinterpret_cast<device const uint *>(reinterpret_cast<device const uchar *>(kWords) + valueShift);
      device const half *vNorms = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(kNorms) + valueShift);
      for (uint i = tid; i < N * 16u; i += 256u) {
        const uint j = i / 16u, w = i % 16u, kp = k0 + j;
        threadgroup half *dst = &kv[j][w * 8u];
        if (kp <= last) {
          const ulong vec = ulong(j) * p.kv_heads + kvh;
          const uint word = vWords[vec * 16u + w];
          const float nrm = float(vNorms[vec]);
          for (uint e = 0; e < 8u; ++e)
            dst[e] = half(cb[(word >> (e * 4u)) & 15u] * nrm);
        } else {
          for (uint e = 0; e < 8u; ++e)
            dst[e] = half(0.0f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mma) {
      const float scale = srow[rt * 8u + i8Row(lane)];
      if (simd_any(scale != 1.0f))
        for (uint t = 0; t < 8u; ++t) {
          thread vec<float, 2> &e = reinterpret_cast<thread vec<float, 2> &>(of[t].thread_elements());
          e *= scale;
        }
      hmat pf[4];
      for (uint k = 0; k < 4u; ++k)
        simdgroup_load(pf[k], &pt[rt * 8u][k * 8u], 32);
      for (uint t = 0; t < 8u; ++t) {
        const uint dt = half2i * 8u + t;
        for (uint k = 0; k < 4u; ++k) {
          hmat vf;
          simdgroup_load(vf, &kv[k * 8u][dt * 8u], 128);
          simdgroup_multiply_accumulate(of[t], pf[k], vf, of[t]);
        }
      }
    }
  }
  if (tid < M) {
    const uint row = tid / G + rowBase, head = kvh * G + tid % G;
    device float *pb = part + ((ulong(row) * p.heads + head) * p.splits + z) * 130u;
    pb[0] = mrow[tid];
    pb[1] = lrow[tid];
  }
  if (!mma)
    return;
  const uint fr = rt * 8u + i8Row(lane), fc = i8Col(lane);
  if (fr >= M)
    return;
  const uint row = fr / G + rowBase, head = kvh * G + fr % G;
  device float *pb = part + ((ulong(row) * p.heads + head) * p.splits + z) * 130u + 2u;
  for (uint t = 0; t < 8u; ++t) {
    const vec<float, 2> e = reinterpret_cast<thread vec<float, 2> &>(of[t].thread_elements());
    const uint d = (half2i * 8u + t) * 8u + fc;
    pb[d] = e[0];
    pb[d + 1] = e[1];
  }
}

kernel void inkling_attention_f24i8_tq4_g3(
    device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const InklingTreeVerify *tree [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]], device float *o [[buffer(6)]],
    device float *part [[buffer(7)]], constant InklingAttentionParams &p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)o;
  threadgroup half kv[32][128];
  threadgroup int8_t kq[32 * 128], q8[24 * 128], cb8[16];
  threadgroup int sci[24 * 32];
  threadgroup half pt[32][32];
  threadgroup float mrow[32], lrow[32], srow[32], cb[16], kscale[32], qscale[24];
  inklingAttention24I8<false>(q, table, tree, r, relbias, sinks, part, p, group, tid, simd, lane, kv, kq, q8, sci, pt,
                             mrow, lrow, srow, cb, kscale, qscale, cb8);
}

kernel void inkling_attention_f24i8_tq4_g3_tree(
    device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const InklingTreeVerify *tree [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]], device float *o [[buffer(6)]],
    device float *part [[buffer(7)]], constant InklingAttentionParams &p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)o;
  threadgroup half kv[32][128];
  threadgroup int8_t kq[32 * 128], q8[24 * 128], cb8[16];
  threadgroup int sci[24 * 32];
  threadgroup half pt[32][32];
  threadgroup float mrow[32], lrow[32], srow[32], cb[16], kscale[32], qscale[24];
  inklingAttention24I8<true>(q, table, tree, r, relbias, sinks, part, p, group, tid, simd, lane, kv, kq, q8, sci, pt,
                             mrow, lrow, srow, cb, kscale, qscale, cb8);
}

kernel void inkling_attention_f24i8_tq4_g3_tree_wide(
    device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],
    device const InklingTreeVerify *tree [[buffer(2)]], device const float *r [[buffer(3)]],
    device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]], device float *o [[buffer(6)]],
    device float *part [[buffer(7)]], constant InklingAttentionParams &p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)o;
  threadgroup half kv[32][128];
  threadgroup int8_t kq[32 * 128], q8[24 * 128], cb8[16];
  threadgroup int sci[24 * 32];
  threadgroup half pt[32][32];
  threadgroup float mrow[32], lrow[32], srow[32], cb[16], kscale[32], qscale[24];
  inklingAttention24I8<true, true>(q, table, tree, r, relbias, sinks, part, p, group, tid, simd, lane, kv, kq, q8, sci, pt,
                             mrow, lrow, srow, cb, kscale, qscale, cb8);
}
