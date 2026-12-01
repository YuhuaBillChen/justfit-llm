// Inkling verify attention over TQ4 pages as one fused-row tile per KV head
// (INKLING_ATTN_F24, prototype): the G query heads of the KV head times the
// batch's rows (<= 8) are M = G rows fused row-major (fused row f = row G +
// head in group; 24 live of 32 at G = 3, 8 rows), and a threadgroup of 256
// threads walks one key split of the history in 32-key pages. Per page: the
// K page decoded once (half, rotated domain, norm / 8) into threadgroup
// memory; S = Q K^T on simdgroup matrices (6 simdgroups: two 8 x 8 score
// tiles each, half inputs, f32 accumulation); the scores scaled, less the
// row's sink, plus its relative bias below the extent, masked (causal,
// window, past the batch) and taken into the rows' online softmax by all
// eight simdgroups (8 threads a row, 4 keys a thread), while the V page is
// decoded (half, norm) into the same memory; then O += P V (6 simdgroups,
// 8 output tiles each, rescaled when a row maximum moved). The split's rows
// are written as inkling_attention_merge_tq4's partials (max, sum, 128
// unnormalized outputs, rotated domain), which adds the zero sink logit,
// normalizes and rotates back. Model and FP64 oracle:
// run/inkling-attn24-20261125/model.py.
#include <metal_stdlib>
using namespace metal;
#include "metal/abi/Inkling.h"
#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/tq4_paging.h"

namespace {
// The page of position `pos` (32 tokens a KV page) and its index in the extent.
inline device uchar *attn24Extent(device const JustFitKvPage *table, uint pos, thread uint &index) {
  const JustFitKvPage entry = table[pos / JUSTFIT_TARGET_KV_BLOCK_TOKENS];
  index = uint(entry) & JUSTFIT_KV_PAGE_INDEX_MASK;
  return reinterpret_cast<device uchar *>(entry - index);
}
// simdgroup_matrix lane -> element mapping: a lane holds M[fm][fn], M[fm][fn + 1].
inline ushort attn24Row(uint lane) { return ushort(((lane >> 2) & 4) | ((lane >> 1) & 3)); }
inline ushort attn24Col(uint lane) { return ushort((((lane >> 2) & 2) << 1) | ((lane & 1) << 1)); }

template <uint G, bool Tree, bool Wide = false>
inline void inklingAttention24(device const float *q, device const JustFitKvPage *table,
                               device const InklingTreeVerify *tree, device const float *r,
                               device const float *relbias, device const float *sinks, device float *part,
                               constant InklingAttentionParams &p, uint3 group, uint tid, uint simd, uint lane,
                               threadgroup half (&kv)[32][128], threadgroup float (&sc)[32][32],
                               threadgroup half (&pt)[32][32], threadgroup float (&mrow)[32],
                               threadgroup float (&lrow)[32], threadgroup float (&srow)[32], threadgroup float (&cb)[16]) {
  typedef simdgroup_matrix<half, 8, 8> hmat;
  constexpr uint N = 32;
  const uint kvh = group.y, z = group.z;
  const uint rowBase = Wide ? group.x * 8u : 0u;
  // The tile still sees every key of the original tree, including ancestors
  // whose physical row is in its sibling query tile.
  const uint M = G * (Wide ? min(8u, p.rows - rowBase) : p.rows); // live fused rows
  const uint last = p.start + p.rows - 1u;
  const uint keyFirst = (p.window && p.start + 1u > p.window) ? p.start + 1u - p.window : 0u;
  const uint pFirst = keyFirst / N, pages = last / N + 1u - pFirst, per = (pages + p.splits - 1u) / p.splits;
  const uint pBegin = pFirst + min(pages, z * per), pEnd = pFirst + min(pages, z * per + per);
  if (tid < 16u)
    cb[tid] = JustFitTQ4Codebook[tid];
  if (tid < 32u) {
    mrow[tid] = -INFINITY;
    lrow[tid] = 0.0f;
    srow[tid] = 1.0f;
  }
  // Q (rotated, f32) -> half [32 fused rows][128] through kv, then each MMA simdgroup's fragments
  for (uint i = tid; i < 32u * 128u; i += 256u) {
    const uint f = i / 128u, d = i % 128u;
    kv[f][d] = f < M ? half(q[ulong(f / G + rowBase) * p.q_stride + (kvh * G + f % G) * 128u + d]) : half(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // MMA simdgroups 0..5: row tile rt = simd / 2 (live when rt * 8 < M); QK key tiles 2 (simd % 2) + {0, 1};
  // PV output dimension tiles 8 (simd % 2) .. + 8
  const uint rt = simd / 2u, half2i = simd % 2u;
  const bool mma = simd < 6u && rt * 8u < M;
  hmat qf[16];
  if (mma)
    for (uint d = 0; d < 16u; ++d)
      simdgroup_load(qf[d], &kv[rt * 8u][d * 8u], 128);
  simdgroup_float8x8 of[8];
  for (uint t = 0; t < 8u; ++t)
    of[t] = simdgroup_float8x8(0.0f);
  // softmax lanes: fused row sf = tid / 8, keys c0 .. c0 + 4
  const uint sf = tid / 8u, c0 = (tid % 8u) * 4u;
  const bool sLive = sf < M;
  const uint sRow = sf / G + rowBase, sHead = kvh * G + sf % G;
  const uint sPos = p.start + (Tree ? (sLive ? tree->depth[sRow] : 0u) : sRow);
  const uint ancestors = Tree && sLive ? tree->ancestors[sRow] : 0u;
  const uint sFirst = (p.window && sPos + 1u > p.window) ? sPos + 1u - p.window : 0u;
  const float sink = sLive && !(p.flags & 1u) ? sinks[ulong(sRow) * p.s_stride + sHead] : 0.0f;
  float rq[16];
  for (uint k = 0; k < 16u; ++k)
    rq[k] = (sLive && k < p.rel_dim) ? r[ulong(sRow) * p.r_stride + sHead * p.rel_dim + k] : 0.0f;
  const ulong valueShift = ulong(p.kv.extent_pages) * (p.kv.data_bytes + p.kv.scale_bytes);
  for (uint page = pBegin; page < pEnd; ++page) {
    const uint k0 = page * N;
    uint pageIndex;
    device uchar *extent = attn24Extent(table, k0, pageIndex);
    device const uint *kWords =
        reinterpret_cast<device const uint *>(extent + p.kv.layer_offset + ulong(pageIndex) * p.kv.data_bytes);
    device const half *kNorms = reinterpret_cast<device const half *>(
        extent + p.kv.layer_offset + ulong(p.kv.extent_pages) * p.kv.data_bytes + ulong(pageIndex) * p.kv.scale_bytes);
    threadgroup_barrier(mem_flags::mem_threadgroup); // the last page's PV is done with kv
    // K page, token-major [32][128]: two words (16 values) a thread
    for (uint i = tid; i < N * 16u; i += 256u) {
      const uint j = i / 16u, w = i % 16u, kp = k0 + j;
      threadgroup half *dst = &kv[j][w * 8u];
      if (kp <= last) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mma) {
      for (uint t = 0; t < 2u; ++t) {
        const uint kt = half2i * 2u + t;
        simdgroup_float8x8 s(0.0f);
        for (uint d = 0; d < 16u; ++d) {
          hmat kf;
          simdgroup_load(kf, &kv[kt * 8u][d * 8u], 128, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(s, qf[d], kf, s);
        }
        simdgroup_store(s, &sc[rt * 8u][kt * 8u], 32);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // scores ready; K no longer read
    // softmax of this thread's 4 keys of its fused row
    {
      float v4[4], mx = -INFINITY;
      for (uint c = 0; c < 4u; ++c) {
        const uint kp = k0 + c0 + c;
        float sv = -INFINITY;
        const bool treeKey = Tree && kp >= p.start && kp <= last;
        const bool visible = treeKey ? (ancestors & (1u << (kp - p.start))) != 0u : kp <= sPos;
        const uint pos = treeKey ? p.start + tree->depth[kp - p.start] : kp;
        if (sLive && visible && pos >= sFirst) {
          sv = sc[sf][c0 + c] * p.scale - sink;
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
      // every lane of the row has read mrow[sf] (the shuffles above): lane c0 == 0 updates it
      if (c0 == 0) {
        const float scale = nm == m0 ? 1.0f : exp(m0 - nm);
        srow[sf] = scale;
        lrow[sf] = lrow[sf] * scale + ps;
        mrow[sf] = nm;
      }
    }
    // V page into kv (QK finished at the barrier above)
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
    threadgroup_barrier(mem_flags::mem_threadgroup); // P, the rows' scales and V ready
    if (mma) {
      // rescale the running rows whose maximum moved: this lane's elements are row attn24Row(lane)
      const float scale = srow[rt * 8u + attn24Row(lane)];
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
  // the split's partials: [row][head][split] of (max, sum, outputs)
  if (tid < M) {
    const uint row = tid / G + rowBase, head = kvh * G + tid % G;
    device float *pb = part + ((ulong(row) * p.heads + head) * p.splits + z) * 130u;
    pb[0] = mrow[tid];
    pb[1] = lrow[tid];
  }
  if (!mma)
    return;
  const uint fr = rt * 8u + attn24Row(lane), fc = attn24Col(lane);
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
} // namespace

// Grid (1, kv heads, splits), 256 threads. Bindings as inkling_attention_mma*:
// q (rotated), the page table, reserved, r, relbias, sinks, o (unused),
// partials, then InklingAttentionParams.
#define INKLING_ATTN24_KERNEL(G, TREE, WIDE, SUFFIX)                                                                                  \
  kernel void inkling_attention_f24_tq4_g##G##SUFFIX(                                                                     \
      device const float *q [[buffer(0)]], device const JustFitKvPage *table [[buffer(1)]],                       \
      device const InklingTreeVerify *tree [[buffer(2)]], device const float *r [[buffer(3)]],                            \
      device const float *relbias [[buffer(4)]], device const float *sinks [[buffer(5)]],                         \
      device float *o [[buffer(6)]], device float *part [[buffer(7)]],                                            \
      constant InklingAttentionParams &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],             \
      uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]]) {                                                                  \
    (void)o;                                                                                                      \
    threadgroup half kv[32][128];                                                                                 \
    threadgroup float sc[32][32];                                                                                 \
    threadgroup half pt[32][32];                                                                                  \
    threadgroup float mrow[32], lrow[32], srow[32], cb[16];                                                       \
    inklingAttention24<G, TREE, WIDE>(q, table, tree, r, relbias, sinks, part, p, group, tid, simd, lane, kv, sc, pt, mrow, lrow,   \
                          srow, cb);                                                                              \
  }
INKLING_ATTN24_KERNEL(3, false, false, )
INKLING_ATTN24_KERNEL(2, false, false, )
INKLING_ATTN24_KERNEL(3, true, false, _tree)
INKLING_ATTN24_KERNEL(3, true, true, _tree_wide)
INKLING_ATTN24_KERNEL(2, true, false, _tree)
INKLING_ATTN24_KERNEL(2, true, true, _tree_wide)
#undef INKLING_ATTN24_KERNEL
