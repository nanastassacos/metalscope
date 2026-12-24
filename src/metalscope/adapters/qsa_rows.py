"""Every prompt row a traced prefill reads, scored on oMLX's own kernels (Qwen4 35B A3B, Flash Next: Qwen Sparse
Attention, QSA): the same six attention records as the capture's general path (adapters.generic._window / _scores ->
CaptureSession._attn_records), at ~19 / 20 / 37 ms per 1,000 rows at 8k / 30k / 100k keys against that path's
1.1-1.25 s. A window of rows at a time, each layer evaluated on its own (``attn_records``), in four steps:

  1. selection: each row's top 512 key blocks as oMLX's prefill attended them: the ``selected_blocks`` its sparse
     attention kernels were handed (qsa_fast's ``_nax_sparse_gqa_attention`` / ``_native_sparse_gqa_attention``,
     wrapped to note them while a traced prefill's attention call runs: ``taking``), the engine's own arrays (no copy)
     held until the step's records are built. Rows they did not run (a query chunk under their 24 rows, both kernels
     off, oMLX's dense rows before the crossover) are recomputed from the layer's own indexer and block bank, as the
     engine would: every block below the crossover, else oMLX's native indexer-score and top-k kernels on 32+ rows,
     else qsa_fast's batched_causal_block_selection;
  2. scores: a tensor-unit kernel (oMLX's qsa_nax Q K^T, below) reads each row's own blocks and tail straight from
     the cache's bf16 keys, no gather, no float32 copy (bf16 x bf16 products summed in fp32): the scaled logits
     z [H, R, NS], NS = 2,052 slots (512 blocks of 4, then the tail block's 4; -inf where a row does not attend);
  3. stats: one threadgroup per row reads its z once: each head's softmax, the heads' mean W [R, NS], their mean
     entropy, and W's top A slots (a radix select on the float bits in threadgroup memory);
  4. the layers' mean row: a threadgroup per row adds the layers' W at their positions into a scratch row [key_width(S)]
     (atomics), takes each touched position once and runs the entropy and the top ATTN_ALL over those alone.

Used where it serves the layer (``usable``: QSA's 512 blocks of 4, bf16 queries and keys of 256 in an array, a GPU with
tensor units); anywhere else the general path scores a prefill's last capture.PROMPT_ATTN_MAX rows. Decode rows (and an
MTP verify window's up to capture.BATCH_MAX_TOKENS) keep the general path: their selection follows oMLX's decode steps,
which differ from a prefill's; a longer verify window attends as a prompt chunk does (CaptureSession.reads_rows).

The scores kernel (``_SCORES``) is adapted from oMLX's qsa_nax kernel, ``_ATTN_SOURCE`` in
omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py (oMLX 0.8.7, 0.8.9), Copyright the oMLX
authors, licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0; SPDX:
Apache-2.0). Copied as it is: its threadgroup layout (a threadgroup per row and KV head, the head group's heads the rows
of a 16-row tensor-unit tile, two simdgroups splitting the head dim), the fragment index math, the row's walk over its
chronological blocks and tail 8 blocks a step, the bf16 query and key loads and the 16x32x32 ``matmul2d`` with the two
simdgroups' partial scores added through threadgroup memory. Changed: the online softmax and P V are dropped; each
step's scaled logits are written to z. The rest of this file is metalscope's (MIT).
"""

from __future__ import annotations

import functools
import logging
import sys
import weakref
from typing import Optional

import mlx.core as mx

from ..capture import ATTN_ALL, key_width, pad_rows

log = logging.getLogger("metalscope")

TOPK, RATIO = 512, 4
NS = TOPK * RATIO + RATIO           # 2,052 slots a row: 512 blocks of 4, then the tail block's (0-3 tokens)
STATS_TG = 256
MEAN_TG = 1024
# A traced prefill's rows go through attn_records this many at a time (CaptureSession._attn_reductions), fewer where the
# mean row's scratch [w, key_width(S)] float32 would pass SCRATCH_MAX bytes (100k keys: ~650 rows; 262k: 256).
WINDOW = 1024
SCRATCH_MAX = 256 << 20
EVAL_EACH_LAYER = 512               # windows this wide are evaluated a layer at a time (memory: one layer's z)

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

# The k largest positive values a threadgroup holds (each thread N of them in v; 0: none), by a radix select on the
# float bits (a positive float's bits order as it does), 8 bits a pass: every value above the threshold ``thr`` is
# taken and ``take_eq`` of those equal to it (ties: any of them). Fewer than k positive: all of them.
_TOPK_HEADER = _HEADER + r"""
template <int N>
inline void topk_threshold(thread const float* v, int k, threadgroup atomic_uint* hist, threadgroup int* sh,
                           uint t, uint tg, thread uint& thr, thread int& take_eq) {
  uint prefix = 0u, mask = 0u;
  int kk = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint b = t; b < 256; b += tg) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N; ++i) {
      const uint bits = as_type<uint>(v[i]);
      if (v[i] > 0.0f && (bits & mask) == prefix) {
        atomic_fetch_add_explicit(&hist[(bits >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      int cum = 0, b = 255;
      for (; b > 0; --b) {
        const int c = int(atomic_load_explicit(&hist[b], memory_order_relaxed));
        if (cum + c >= kk) break;
        cum += c;
      }
      sh[0] = b;
      sh[1] = kk - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= uint(sh[0]) << shift;
    mask |= 255u << shift;
    kk = sh[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  thr = prefix;
  take_eq = kk;
}

// Writes the k chosen (id, value) pairs of topk_threshold, unordered, then -1 / 0 up to k.
template <int N>
inline void topk_write(thread const float* v, thread const int* id, int k, uint thr, int take_eq,
                       threadgroup atomic_int* cnt, uint t, uint tg, device int* out_id, device float* out_v) {
  if (t == 0) {
    atomic_store_explicit(&cnt[0], 0, memory_order_relaxed);
    atomic_store_explicit(&cnt[1], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < N; ++i) {
    if (!(v[i] > 0.0f)) continue;
    const uint bits = as_type<uint>(v[i]);
    bool take = bits > thr;
    if (!take && bits == thr) take = atomic_fetch_add_explicit(&cnt[1], 1, memory_order_relaxed) < take_eq;
    if (take) {
      const int j = atomic_fetch_add_explicit(&cnt[0], 1, memory_order_relaxed);
      out_id[j] = id[i];
      out_v[j] = v[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = atomic_load_explicit(&cnt[0], memory_order_relaxed);
  for (int j = int(t); j < k; j += int(tg)) {
    if (j >= n) {
      out_id[j] = -1;
      out_v[j] = 0.0f;
    }
  }
}
"""

# Adapted from oMLX's qsa_nax kernel (Apache-2.0: the module docstring says what is copied). A threadgroup per (row, KV
# head), the head group's 8 heads the rows of a 16-row tensor-unit tile, two simdgroups splitting D, 8 blocks (32 keys)
# a step along the row's chronological selection then its tail. Instead of the online softmax and P V, each step's
# scaled logits go to z: the simdgroup of half dh writes fragment dh (blocks 4 dh .. 4 dh + 3 of the step).
_SCORES = r"""
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int NSL = TOPK * 4 + 4;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const int R = params[2];
    const float sc = scale[0];
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;
    device float* z0 = z + (size_t(h0) * R + tq) * NSL;
    device float* z1 = z + (size_t(h1) * R + tq) * NSL;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // This lane's columns fn..fn+3 of fragment dh: the four tokens of block u, the first nvis of them visible.
      const int u = step * SB + 4 * dh + (fn >> 2);
      if (u < U) {
        const int slot = u < nsel ? 4 * u : 4 * TOPK;
        vec<float, 4> a, b;
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[dh];
          a[j] = ok ? s[dh][j] * sc : -INFINITY;
          b[j] = ok ? s[dh][4 + j] * sc : -INFINITY;
        }
        *(device vec<float, 4>*)(z0 + slot) = a;
        if (r1_ok) {
          *(device vec<float, 4>*)(z1 + slot) = b;
        }
      }
    }

    // Slots no step wrote: the blocks past the selection's (a row under the crossover), the tail when it has none.
    const int lo = 4 * nsel, hi = ntail > 0 ? 4 * TOPK : NSL;
    const int tid = int(dh) * 32 + int(lane);
    for (int g = 0; g < GQA; ++g) {
      device float* zg = z + (size_t(kvh * GQA + g) * R + tq) * NSL;
      for (int i = lo + tid; i < hi; i += 64) {
        zg[i] = -INFINITY;
      }
    }
"""

# A threadgroup per row: each head's logits read once (NPT a thread), its softmax's max and sum through the
# threadgroup, its probabilities summed into the row's W and its entropy into the row's.
_STATS = r"""
    constexpr int NPT = (NSL + TG - 1) / TG;
    threadgroup float red[TG / 32];
    const int r = int(threadgroup_position_in_grid.x);
    const int t = int(thread_position_in_threadgroup.x);
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int R = int(z_shape[1]);
    float w[NPT];
    UNROLL for (int i = 0; i < NPT; ++i) {
      w[i] = 0.0f;
    }
    float e = 0.0f;
    for (int h = 0; h < H; ++h) {
      const device float* zr = z + (size_t(h) * R + r) * NSL;
      float v[NPT];
      float m = -INFINITY;
      UNROLL for (int i = 0; i < NPT; ++i) {
        const int j = t + i * TG;
        v[i] = j < NSL ? zr[j] : -INFINITY;
        m = max(m, v[i]);
      }
      m = simd_max(m);
      if (lane == 0) red[sg] = m;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      m = red[0];
      UNROLL for (int k = 1; k < TG / 32; ++k) m = max(m, red[k]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float l = 0.0f;
      UNROLL for (int i = 0; i < NPT; ++i) {
        l += metal::precise::exp(v[i] - m);
      }
      l = simd_sum(l);
      if (lane == 0) red[sg] = l;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      l = red[0];
      UNROLL for (int k = 1; k < TG / 32; ++k) l += red[k];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float lse = m + metal::precise::log(l);
      UNROLL for (int i = 0; i < NPT; ++i) {
        if (v[i] > -INFINITY) {
          const float lp = v[i] - lse;
          const float pr = metal::precise::exp(lp);
          w[i] += pr;
          e -= pr * lp;
        }
      }
    }
    e = simd_sum(e);
    if (lane == 0) red[sg] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int id[NPT];
    UNROLL for (int i = 0; i < NPT; ++i) {
      const int j = t + i * TG;
      w[i] = w[i] / float(H);
      id[i] = j;
      if (j < NSL) W[size_t(r) * NSL + j] = w[i];
    }
    if (t == 0) {
      float s = red[0];
      UNROLL for (int k = 1; k < TG / 32; ++k) s += red[k];
      ent[r] = s / float(H);
    }
    // The row's top K slots by W.
    threadgroup atomic_uint hist[256];
    threadgroup int sh[2];
    threadgroup atomic_int cnt[2];
    uint thr;
    int take_eq;
    topk_threshold<NPT>(w, K, hist, sh, uint(t), uint(TG), thr, take_eq);
    topk_write<NPT>(w, id, K, thr, take_eq, cnt, uint(t), uint(TG), tid + size_t(r) * K, tw + size_t(r) * K);
"""

# The layers' mean row of a window: a threadgroup per row adds each layer's W at its slots' positions into the row's
# scratch acc [S] (atomics), then takes each touched position once (an atomic exchange back to 0: one thread gets its
# sum), so the entropy and the top K run over the touched positions alone, not all S.
_MEAN = r"""
    constexpr int E = LL * NSL;
    constexpr int NC = (E + TG - 1) / TG;
    threadgroup float red[TG / 32];
    threadgroup atomic_uint hist[256];
    threadgroup int sh[2];
    threadgroup atomic_int cnt[2];
    const int r = int(threadgroup_position_in_grid.x);
    const uint t = thread_position_in_threadgroup.x;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int end = params[0], S = params[1], R = params[2];
    const int p = end - R + r;
    const int complete = (p + 1) >> 2;
    device atomic<float>* a = (device atomic<float>*)(acc + size_t(r) * S);
    auto pos_of = [&](int l, int s) -> int {
      return s < 4 * TOPK ? sel[(size_t(l) * R + r) * TOPK + (s >> 2)] * 4 + (s & 3) : complete * 4 + (s - 4 * TOPK);
    };
    for (int e = int(t); e < E; e += TG) {
      const int l = e / NSL, s = e - l * NSL;
      const float w = W[(size_t(l) * R + r) * NSL + s];
      if (w > 0.0f) atomic_fetch_add_explicit(&a[pos_of(l, s)], w, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    float v[NC];
    int ps[NC];
    float ent_part = 0.0f;
    UNROLL for (int i = 0; i < NC; ++i) {
      const int e = int(t) + i * TG;
      v[i] = 0.0f;
      ps[i] = -1;
      if (e < E) {
        const int l = e / NSL, s = e - l * NSL;
        if (W[(size_t(l) * R + r) * NSL + s] > 0.0f) {
          const int pos = pos_of(l, s);
          const float got = atomic_exchange_explicit(&a[pos], 0.0f, memory_order_relaxed);
          if (got > 0.0f) {
            const float m = got / float(LL);
            v[i] = m;
            ps[i] = pos;
            ent_part -= m * metal::precise::log(m);
          }
        }
      }
    }
    ent_part = simd_sum(ent_part);
    if (lane == 0) red[sg] = ent_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float s = red[0];
      for (int k = 1; k < TG / 32; ++k) s += red[k];
      ent[r] = s;
    }
    uint thr;
    int take_eq;
    topk_threshold<NC>(v, K, hist, sh, t, uint(TG), thr, take_eq);
    topk_write<NC>(v, ps, K, thr, take_eq, cnt, t, uint(TG), src + size_t(r) * K, wt + size_t(r) * K);
"""


@functools.cache
def _scores_kernel():
    return mx.fast.metal_kernel(name="metalscope_qsa_row_scores", input_names=["q", "k", "sel", "params", "scale"],
                                output_names=["z"], source=_SCORES, header=_HEADER, ensure_row_contiguous=False)


@functools.cache
def _stats_kernel():
    return mx.fast.metal_kernel(name="metalscope_qsa_row_stats", input_names=["z"],
                                output_names=["W", "ent", "tid", "tw"], source=_STATS, header=_TOPK_HEADER,
                                ensure_row_contiguous=True)


@functools.cache
def _mean_kernel():
    return mx.fast.metal_kernel(name="metalscope_qsa_mean_row", input_names=["W", "sel", "params"],
                                output_names=["acc", "src", "wt", "ent"], source=_MEAN, header=_TOPK_HEADER,
                                ensure_row_contiguous=True, atomic_outputs=False)


def row_scores(q: mx.array, K: mx.array, sel: mx.array, q_offset: int, scale: float) -> mx.array:
    """q [1, H, R, 256] bf16 (rows at positions q_offset..), K [1, Hk, kL, 256] bf16 (a cache's view), sel [R, 512]
    int32 chronological blocks: the scaled logits z [H, R, NS] float32, -inf where a row does not attend."""
    H, R = q.shape[1], q.shape[2]
    Hk = K.shape[1]
    params = mx.array([q_offset, K.shape[2], R], dtype=mx.int32)
    sel = mx.contiguous(sel)            # the kernel reads it row-major (a broadcast canonical one is not)
    return _scores_kernel()(inputs=[q, K, sel, params, mx.array([scale], dtype=mx.float32)],
                            template=[("GQA", H // Hk), ("TOPK", TOPK)], grid=(R * 64, Hk, 1),
                            threadgroup=(64, 1, 1), output_shapes=[(H, R, NS)], output_dtypes=[mx.float32])[0]


def row_stats(z: mx.array, A: int) -> tuple:
    """z [H, R, NS] -> the heads' mean softmax W [R, NS], their mean entropy [R] (nats), and W's top A slots
    [R, A] (unordered; -1 / 0 past the positive ones) and weights."""
    H, R, n = z.shape
    return _stats_kernel()(inputs=[z], template=[("H", H), ("NSL", n), ("TG", STATS_TG), ("K", A)],
                           grid=(R * STATS_TG, 1, 1), threadgroup=(STATS_TG, 1, 1),
                           output_shapes=[(R, n), (R,), (R, A), (R, A)],
                           output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32])


def mean_row(W: mx.array, sel: mx.array, end: int, k: int, width: int) -> tuple:
    """The layers' mean row of a window's R rows (keys ending at ``end``) from each layer's W [L, R, NS] and blocks
    sel [L, R, 512]: its top k positions [R, k] (unordered; -1 / 0 past the positive ones), weights, and entropy [R].
    ``width``: the scratch rows' (at least ``end``)."""
    L, R, n = W.shape
    _, src, wt, ent = _mean_kernel()(
        inputs=[W, sel, mx.array([end, width, R], dtype=mx.int32)],
        template=[("LL", L), ("NSL", n), ("TG", MEAN_TG), ("K", k), ("TOPK", TOPK)],
        grid=(R * MEAN_TG, 1, 1), threadgroup=(MEAN_TG, 1, 1), output_shapes=[(R, width), (R, k), (R, k), (R,)],
        output_dtypes=[mx.float32, mx.int32, mx.float32, mx.float32], init_value=0)
    return src, wt, ent


def head_weights(z: mx.array, tid: mx.array) -> mx.array:
    """Each head's softmax weight [H, R, A] at the slots ``tid`` [R, A] (row_stats' top A; 0 at -1) of the logits z
    [H, R, NS] row_stats read: their mean over the heads is the slots' W."""
    p = mx.exp(mx.take_along_axis(z, mx.broadcast_to(mx.maximum(tid, 0)[None], (z.shape[0], *tid.shape)), axis=-1)
               - mx.logsumexp(z, axis=-1, keepdims=True))
    return mx.where(tid[None] >= 0, p, 0)


def _ordered(ids: mx.array, w: mx.array, hw: Optional[mx.array] = None) -> tuple:
    """Top-k lists heaviest first, -1 where the weight is 0 (capture._heaviest's form); ``hw`` [.., heads, k] (each
    head's weight on them), in their order."""
    order = mx.argsort(-w, axis=-1)
    ids, w = mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(w, order, axis=-1)
    if hw is not None:
        hw = mx.take_along_axis(hw, mx.broadcast_to(mx.expand_dims(order, -2), hw.shape), axis=-1)
    return mx.where(w > 0, ids, -1), w, hw


def slot_position(tid: mx.array, sel: mx.array, end: int) -> mx.array:
    """Slot ids [.., R, k] -> key positions, for rows whose keys end at ``end`` (sel [.., R, 512])."""
    R = sel.shape[-2]
    complete = ((mx.arange(end - R, end, dtype=mx.int32) + 1) // RATIO)[:, None]
    t = mx.maximum(tid, 0)
    blk = mx.take_along_axis(sel, mx.minimum(t // RATIO, TOPK - 1), axis=-1)
    return mx.where(t < TOPK * RATIO, blk * RATIO + t % RATIO, complete * RATIO + t - TOPK * RATIO)


@functools.cache
def _native():
    """oMLX's native indexer-score and top-k kernels (its prefill's), or None."""
    try:
        from omlx.custom_kernels.sparse_index import fast as native
        ok = native.is_native_available() and native.has_symbol("qsa_indexer_scores") and \
            native.has_symbol("qsa_topk_indices")
        return native if ok else None
    except Exception:
        return None


def sibling(ix, name: str):
    """The vendored model package's module ``name`` (qsa_fast, qsa_nax), beside the indexer's own."""
    return sys.modules.get(type(ix).__module__.rsplit(".", 1)[0] + "." + name)


def index_queries(ix, qk: mx.array, end: int, position_ids) -> mx.array:
    """The indexer's queries [1, heads, R, hd] of R rows whose keys end at ``end``, from their projection ``qk``
    [1, R, ...] as the call made it: the head split, q_layernorm and RoPE, as the layer makes them."""
    R, hd = qk.shape[1], ix.head_dim
    qk = qk.reshape(1, R, ix.n_heads + ix.kv_heads, hd)
    q = ix.q_layernorm(qk[:, :, :ix.n_heads]).transpose(0, 2, 1, 3)
    return ix._apply_rope(q, mx.arange(end - R, end)[None] if position_ids is None else position_ids)


def batched_selection(ix, q: mx.array, pooled: mx.array, end: int) -> tuple:
    """qsa_fast's batched_causal_block_selection (oMLX's gathered prompt path) for the R rows of ``q`` (index_queries)
    whose keys end at ``end``, over the pooled block bank's completed blocks: (keys [R, n], valid [R, n])."""
    R, ratio = q.shape[2], ix.compress_ratio
    keys, valid = sibling(ix, "qsa_fast").batched_causal_block_selection(
        q, pooled[:, :end // ratio], mx.arange(end - R + 1, end + 1)[None], compress_ratio=ratio,
        block_topk=ix.block_topk, indexer_head_dim=ix.head_dim)
    return keys[0], valid[0]


# The engine's selection: qsa_fast's contiguous_causal_gathered_qsa (oMLX's prefill past the crossover) hands each query
# chunk's ``selected_blocks`` [1, n, 512] (ascending; canonical below the crossover) and ``q_offset`` (its first row's
# position) to these by their module names, the first that does not return None runs the chunk.
_KERNELS = ("_nax_sparse_gqa_attention", "_native_sparse_gqa_attention")
# (weak reference to the session, layer) of the last traced prefill call (taking): oMLX runs every forward on its one
# MLX thread. Weak: a closed session (its tracer, and through it the model) is not kept alive by this module.
_taking = None


def _noting(fn):
    """``fn`` as it is, noting the selection of a chunk it ran into the carry list generic._keeping_queries opened for
    the call under way (``("taken", layer)``; popped at the call's end, so a later call, or one that raised, notes
    nothing): (q_offset, blocks [n, 512] int32, the engine's array). Arguments and output untouched; the cost a chunk,
    outside a traced prefill, a None check or one dict lookup."""
    @functools.wraps(fn)
    def run(*a, **k):
        out = fn(*a, **k)
        at = _taking
        if at is not None and out is not None and (session := at[0]()) is not None:
            into = session.carry.get(("taken", at[1]))
            if into is not None:
                try:            # never in the forward's way: rows not noted are recomputed
                    blocks = a[3] if len(a) > 3 else k["selected_blocks"]
                    into.append((int(k["q_offset"]), blocks[0]))
                except Exception:
                    pass
        return out
    run._metalscope_noting = True
    return run


@functools.cache
def _noted(qsa) -> bool:
    """qsa_fast's sparse attention kernels wrapped (_noting), once a module; False (logged) when oMLX lacks one: every
    row's selection is then recomputed."""
    missing = [n for n in _KERNELS if not callable(getattr(qsa, n, None))]
    if missing:
        log.warning("metalscope: prompt rows' QSA selection recomputed: qsa_fast lacks %s (an oMLX update renamed "
                    "them?)", ", ".join(missing))
        return False
    for n in _KERNELS:
        if not getattr(getattr(qsa, n), "_metalscope_noting", False):
            setattr(qsa, n, _noting(getattr(qsa, n)))
    return True


def taking(session, i: int, attn) -> None:
    """generic.install_attention's ``select.rows.taking``: at a traced prefill's attention call of layer ``i`` (its
    queries made, its attention to come), the selections oMLX's kernels run are noted into ``session.carry[("taken",
    i)]`` (generic opens it; scorer reads it)."""
    global _taking
    qsa = sibling(getattr(attn, "indexer", None), "qsa_fast")
    if qsa is not None and _noted(qsa):
        _taking = (weakref.ref(session), i)


def _engines(taken, S: int) -> tuple:
    """The first unbroken run of the call's noted selections (``taken``: (q_offset, blocks [n, 512]) in call order):
    (its first position p0, its end p1, the run's (q_offset, blocks)); (S, S, []) with none."""
    p0 = p1 = taken[0][0] if taken else S
    run = []
    for off, blocks in taken or ():
        if off != p1:
            break
        run.append((off, blocks))
        p1 += blocks.shape[0]
    return p0, p1, run


def _rows_of(run: list, u: int, v: int) -> mx.array:
    """Rows at positions u..v-1 of a run of noted chunks (_engines; all within it): blocks [v - u, 512] int32."""
    parts = [b[max(u, o) - o:min(v, o + b.shape[0]) - o] for o, b in run if o < v and o + b.shape[0] > u]
    return (parts[0] if len(parts) == 1 else mx.concatenate(parts)).astype(mx.int32)


def select_blocks(ix, qk: mx.array, pooled: mx.array, position_ids, end: int) -> mx.array:
    """The chronological top-512 blocks [R, 512] int32 of R rows whose keys end at ``end`` (the last at end - 1), from
    their indexer projection ``qk`` [1, R, ...] as the call made it and the layer's pooled block bank; every block
    (0, 1, ..) for a row under the crossover. By oMLX's native score and top-k kernels (its prefill's) for 32+ rows,
    else qsa_fast.batched_causal_block_selection (what the general path picks with)."""
    R = qk.shape[1]
    ratio, topk = ix.compress_ratio, ix.block_topk
    canonical = mx.broadcast_to(mx.arange(TOPK, dtype=mx.int32)[None], (R, TOPK))
    if end // ratio <= topk:
        return canonical
    q = index_queries(ix, qk, end, position_ids)                                         # [1, heads, R, hd]
    nat = _native()
    if nat is not None and R >= 32 and q.dtype == pooled.dtype:
        scores = nat.qsa_indexer_scores(q, pooled[:, None, :end // ratio], mask_ratio=ratio, mask_q_offset=end - R)
        ranked = nat.qsa_topk_indices(scores, topk).astype(mx.int32)[0]
        complete = mx.arange(end - R + 1, end + 1) // ratio
        return mx.where((complete <= topk)[:, None], canonical, ranked)
    keys, _ = batched_selection(ix, q, pooled, end)
    return (keys[:, :TOPK * RATIO:RATIO] // RATIO).astype(mx.int32)


def usable(attn, q: mx.array, keys) -> bool:
    """Whether the kernels serve this attention call: QSA's 512 blocks of 4, bf16 queries and keys of 256 (an array:
    not a quantized cache's) on a multiple of KV heads, 8 to 16 heads a KV head (the tile's rows: a simdgroup's 8, then
    up to 8 more), and a GPU with tensor units (qsa_nax.nax_available, oMLX's own check)."""
    ix = getattr(attn, "indexer", None)
    if not (ix is not None and (getattr(ix, "compress_ratio", None), getattr(ix, "block_topk", None)) == (RATIO, TOPK)
            and isinstance(keys, mx.array) and q.dtype == mx.bfloat16 and keys.dtype == mx.bfloat16
            and q.shape[-1] == 256 and keys.shape[-1] == 256 and q.shape[1] % keys.shape[1] == 0
            and 8 <= q.shape[1] // keys.shape[1] <= 16 and keys.shape[0] == 1):
        return False
    return _tensor_units(sibling(ix, "qsa_nax")) and sibling(ix, "qsa_fast") is not None


@functools.cache
def _tensor_units(qsa_nax) -> bool:
    """Whether the GPU has tensor units, as oMLX's qsa_nax finds it, asked once; False (logged) when it cannot be."""
    try:
        return bool(qsa_nax.nax_available())
    except Exception:
        log.exception("metalscope: prompt rows scored by the general path: oMLX's tensor-unit check failed")
        return False


def scorer(attn, x: mx.array, cache, position_ids, q: mx.array, keys: mx.array, S: int, R: int, taken=None):
    """At the call (generic._score_attention, a traced prefill's): what scores its last R rows at the step's end, the
    rows' selection the engine's where it was noted (``taken``: taking), else recomputed from the R rows' index
    projection (lazy: made only for rows that need it). ``scores(a, b, A, heads)`` -> (W [b - a, NS], ent [b - a],
    top A slots and weights [b - a, A], blocks [b - a, 512], S_w, with ``heads`` each head's weight on those slots
    [H, b - a, A] (head_weights), else None) for rows a..b-1, their keys ending at S_w = S - R + b; its
    ``records`` builds a window's records from every layer's (attn_records), ``window`` its rows, ``width`` the mean
    row's scratch rows (key_width of the call's keys: every window's scratch one size, which MLX's pool reuses)."""
    ix = attn.indexer
    qk = ix.index_qk_proj(x[:, -R:])
    pos = None if position_ids is None else position_ids[..., -R:]
    pooled = cache.pooled_indexer_keys(ix.compress_ratio, ix.k_layernorm, ix._apply_rope, cache_tag=ix)
    scale = attn.scale
    q = q[:, :, -R:]
    p0, p1, noted = _engines(taken, S)

    def scores(a: int, b: int, A: int, heads: bool = False):
        end, lo = S - R + b, S - R + a
        # The window's positions cut where the noted run starts and ends: each piece the engine's, or recomputed.
        cuts = sorted({lo, end, min(max(p0, lo), end), min(max(p1, lo), end)})
        sel = [_rows_of(noted, u, v) if p0 <= u and v <= p1 else
               select_blocks(ix, qk[:, u - lo + a:v - lo + a], pooled,
                             None if pos is None else pos[..., u - lo + a:v - lo + a], v)
               for u, v in zip(cuts, cuts[1:])]
        sel = sel[0] if len(sel) == 1 else mx.concatenate(sel)
        z = row_scores(q[:, :, a:b], keys, sel, end - (b - a), scale)
        W, ent, tid, tw = row_stats(z, A)
        return W, ent, tid, tw, sel, end, head_weights(z, tid) if heads else None
    scores.records = attn_records
    scores.width = key_width(S)
    scores.window = max(64, min(WINDOW, SCRATCH_MAX // (4 * scores.width)))
    return scores


def attn_records(got: dict, A: int, layers: list, T: int, a: int, heads: bool = False) -> list:
    """CaptureSession._attn_records for a window: rows a..a+T-1 of each layer's kept rows (``got[l][0]`` a ``scorer``),
    evaluated. The six records: [na, 1, T, A] sources and weights, [na, 1, T] entropy; [1, T, ATTN_ALL] the layers' mean
    row's sources and weights, [1, T] its entropy; with ``heads`` a seventh, each head's weight on the layer's sources
    [na, 1, T, H, A], float16 from each layer's (as saved: half the memory held to the eval)."""
    parts = []
    for l in layers:
        p = got[l][0](a, a + T, A, heads)
        parts.append((*p[:6], p[6].astype(mx.float16)) if heads else p)
        if T >= EVAL_EACH_LAYER:        # a wide window's selection scores and logits freed layer by layer: memory
            mx.eval([x for x in parts[-1] if isinstance(x, mx.array)])
    end = parts[0][5]
    W = mx.stack([p[0] for p in parts])                                     # [L, T, NS]
    ent = mx.stack([p[1] for p in parts])
    sel = mx.stack([p[4] for p in parts])
    hw = mx.stack([p[6] for p in parts]).transpose(0, 2, 1, 3) if heads else None     # [L, T, H, A]
    src, w, hw = _ordered(slot_position(mx.stack([p[2] for p in parts]), sel, end), mx.stack([p[3] for p in parts]), hw)
    asrc, aw, aent = mean_row(W, sel, end, ATTN_ALL, got[layers[0]][0].width)
    asrc, aw, _ = _ordered(asrc, aw)
    recs = [src[:, None], w[:, None], ent[:, None], asrc[None], aw[None], aent[None]]
    if heads:
        recs.append(hw[:, None])
    mx.eval(recs)
    return pad_rows(recs, T)
