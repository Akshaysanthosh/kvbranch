"""Fused Metal kernel: decode attention of N branches against one shared prefix.

Every query row that shares a KV head (rep query heads x N branches) is handled by the
same threadgroup, so each prefix K/V row is read from device memory once per step,
not once per branch. The prefix is split into chunks for parallelism
("flash decoding"), and the partial results are merged with log-sum-exp.

Layouts (all row-contiguous):
  q    : (Hkv, M, D) float32, already multiplied by the softmax scale. M = rep * N.
  k, v : (Hkv, P, D) model dtype (bf16/fp16).
Outputs per chunk c:
  acc  : (C, Hkv, M, D) float32  unnormalized sum of p * v
  mrow : (C, Hkv, M)    float32  running max of scores
  lrow : (C, Hkv, M)    float32  sum of exp(score - max)
"""

import mlx.core as mx

THREADS = 1024  # 32 simdgroups
TILE = 32  # keys staged in threadgroup memory at a time

_SOURCE = """
    const uint chunk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int P = meta[0];
    const int CH = meta[1];
    const int start = chunk * CH;
    const int end = min(start + CH, P);
    const uint NCH = threadgroups_per_grid.x;
    const uint HKV = threadgroups_per_grid.y;

    constexpr int E = D / 32;
    threadgroup T ks[TILE * D];
    threadgroup T vs[TILE * D];

    float qr[ROWS][E];
    float acc[ROWS][E];
    float mrun[ROWS];
    float lrun[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        int m = sg + r * 32;
        for (int e = 0; e < E; ++e) {
            qr[r][e] = (m < M) ? q[((size_t)h * M + m) * D + lane * E + e] : 0.0f;
            acc[r][e] = 0.0f;
        }
        mrun[r] = -INFINITY;
        lrun[r] = 0.0f;
    }

    for (int t0 = start; t0 < end; t0 += TILE) {
        const int nk = min(TILE, end - t0);
        for (int i = tid; i < TILE * D; i += THREADS) {
            int j = i / D;
            size_t src = ((size_t)h * P + t0 + j) * D + (i % D);
            ks[i] = (j < nk) ? k[src] : T(0);
            vs[i] = (j < nk) ? v[src] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < ROWS; ++r) {
            int m = sg + r * 32;
            if (m >= M) break;
            for (int j = 0; j < nk; ++j) {
                float s = 0.0f;
                for (int e = 0; e < E; ++e) s += qr[r][e] * float(ks[j * D + lane * E + e]);
                s = simd_sum(s);
                float mn = max(mrun[r], s);
                float corr = metal::exp(mrun[r] - mn);
                float p = metal::exp(s - mn);
                lrun[r] = lrun[r] * corr + p;
                for (int e = 0; e < E; ++e)
                    acc[r][e] = acc[r][e] * corr + p * float(vs[j * D + lane * E + e]);
                mrun[r] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int r = 0; r < ROWS; ++r) {
        int m = sg + r * 32;
        if (m >= M) break;
        size_t row = ((size_t)chunk * HKV + h) * M + m;
        for (int e = 0; e < E; ++e) out_acc[row * D + lane * E + e] = acc[r][e];
        if (lane == 0) { out_m[row] = mrun[r]; out_l[row] = lrun[r]; }
    }
"""

_kernel = mx.fast.metal_kernel(
    name="cascade_prefix_decode_v1",
    input_names=["q", "k", "v", "meta"],
    output_names=["out_acc", "out_m", "out_l"],
    source=_SOURCE,
)


def prefix_attention(q, k, v, chunk=1024):
    """q: (Hkv, M, D) float32 pre-scaled; k, v: (Hkv, P, D). Returns (o (Hkv,M,D) f32, lse (Hkv,M,1))."""
    Hkv, M, D = q.shape
    P = k.shape[1]
    assert D % 32 == 0
    n_chunks = (P + chunk - 1) // chunk
    rows = (M + 31) // 32
    acc, m, l = _kernel(
        inputs=[q, k, v, mx.array([P, chunk], dtype=mx.int32)],
        template=[("T", k.dtype), ("D", D), ("M", M), ("ROWS", rows), ("TILE", TILE),
                  ("THREADS", THREADS)],
        grid=(THREADS * n_chunks, Hkv, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(n_chunks, Hkv, M, D), (n_chunks, Hkv, M), (n_chunks, Hkv, M)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    # merge chunks
    gmax = mx.max(m, axis=0)  # (Hkv, M)
    w = mx.exp(m - gmax)  # (C, Hkv, M)
    lsum = mx.sum(l * w, axis=0)
    o = mx.sum(acc * w[..., None], axis=0) / lsum[..., None]
    lse = (gmax + mx.log(lsum))[..., None]
    return o, lse


# ======================================================================================
# v2: tiles on Apple's 8x8 simdgroup matrix units.
# One simdgroup owns 8 query rows. Per tile of BK keys it computes S = Q K^T and
# O = diag(corr) O + P V with simdgroup_multiply_accumulate.
# ======================================================================================
BK = 16

_HEADER_V2 = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"

_SOURCE_V2 = """
    const uint chunk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int P = meta[0];
    const int CH = meta[1];
    const int start = chunk * CH;
    const int end = min(start + CH, P);
    const uint HKV = threadgroups_per_grid.y;
    constexpr int NT = SG * 32;
    constexpr int DB = D / 8;

    threadgroup float ks[BK * D];
    threadgroup float vs[BK * D];
    threadgroup float S[SG * 8 * BK];
    threadgroup float diag[SG * 64];
    threadgroup float* Ss = S + sg * 8 * BK;
    threadgroup float* Dg = diag + sg * 64;

    simdgroup_float8x8 qf[DB];
    simdgroup_float8x8 of[DB];
    const device float* qrow = q + ((size_t)h * M8 + sg * 8) * D;
    for (int d = 0; d < DB; ++d) {
        simdgroup_load(qf[d], qrow + d * 8, D);
        of[d] = simdgroup_float8x8(0);
    }
    for (int i = lane; i < 64; i += 32) Dg[i] = 0.0f;
    float mrun = -INFINITY;
    float lrun = 0.0f;

    for (int t0 = start; t0 < end; t0 += BK) {
        const int nk = min(BK, end - t0);
        for (int i = tid; i < BK * D; i += NT) {
            int j = i / D;
            size_t src = ((size_t)h * P + t0 + j) * D + (i % D);
            ks[i] = (j < nk) ? float(k[src]) : 0.0f;
            vs[i] = (j < nk) ? float(v[src]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kt = 0; kt < BK / 8; ++kt) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0);
            for (int d = 0; d < DB; ++d) {
                simdgroup_float8x8 kf;
                simdgroup_load(kf, ks + kt * 8 * D + d * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf[d], kf, acc);
            }
            simdgroup_store(acc, Ss + kt * 8, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 8) {
            threadgroup float* srow = Ss + lane * BK;
            float mn = mrun;
            for (int j = 0; j < nk; ++j) mn = max(mn, srow[j]);
            float corr = metal::exp(mrun - mn);
            float sum = 0.0f;
            for (int j = 0; j < BK; ++j) {
                float p = (j < nk) ? metal::exp(srow[j] - mn) : 0.0f;
                srow[j] = p;
                sum += p;
            }
            lrun = lrun * corr + sum;
            mrun = mn;
            Dg[lane * 9] = corr;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dg;
        simdgroup_load(dg, Dg, 8);
        for (int d = 0; d < DB; ++d) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, dg, of[d]);
            of[d] = tmp;
        }
        for (int kt = 0; kt < BK / 8; ++kt) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, Ss + kt * 8, BK);
            for (int d = 0; d < DB; ++d) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vs + kt * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(of[d], pf, vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* orow = out_acc + (((size_t)chunk * HKV + h) * M8 + sg * 8) * D;
    for (int d = 0; d < DB; ++d) simdgroup_store(of[d], orow + d * 8, D);
    if (lane < 8) {
        size_t row = ((size_t)chunk * HKV + h) * M8 + sg * 8 + lane;
        out_m[row] = mrun;
        out_l[row] = lrun;
    }
"""

_kernel_v2 = mx.fast.metal_kernel(
    name="cascade_prefix_decode_v2",
    input_names=["q", "k", "v", "meta"],
    output_names=["out_acc", "out_m", "out_l"],
    source=_SOURCE_V2,
    header=_HEADER_V2,
)


def _merge(acc, m, l):
    gmax = mx.max(m, axis=0)
    w = mx.exp(m - gmax)
    lsum = mx.sum(l * w, axis=0)
    o = mx.sum(acc * w[..., None], axis=0) / lsum[..., None]
    return o, (gmax + mx.log(lsum))[..., None]


def prefix_attention_v2(q, k, v, chunk=512):
    """Same contract as prefix_attention, using simdgroup matrix tiles."""
    Hkv, M, D = q.shape
    P = k.shape[1]
    M8 = (M + 7) // 8 * 8
    if M8 != M:
        q = mx.concatenate([q, mx.zeros((Hkv, M8 - M, D), q.dtype)], axis=1)
    SG = M8 // 8
    n_chunks = (P + chunk - 1) // chunk
    acc, m, l = _kernel_v2(
        inputs=[q, k, v, mx.array([P, chunk], dtype=mx.int32)],
        template=[("T", k.dtype), ("D", D), ("M8", M8), ("SG", SG), ("BK", BK)],
        grid=(32 * SG * n_chunks, Hkv, 1),
        threadgroup=(32 * SG, 1, 1),
        output_shapes=[(n_chunks, Hkv, M8, D), (n_chunks, Hkv, M8), (n_chunks, Hkv, M8)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    o, lse = _merge(acc, m, l)
    return o[:, :M], lse[:, :M]


# ======================================================================================
# v3: no threadgroup staging. Each simdgroup loads K/V fragments straight from device
# memory into its 8x8 matrix registers (lane -> element map as in MLX's mma.h), keeps
# softmax state per row inside the fragments, and owns 8 query rows x every KS-th
# 8-key tile of the chunk. Partials from all (chunk, key-split) pairs are merged in MLX.
# Fragment layout: lane holds (fm, fn) and (fm, fn+1) with
#   fm = (lane/4 & 4) + (lane/2 % 4),  fn = (lane/4 & 2) * 2 + (lane % 2) * 2.
# Lanes sharing a row differ in lane bits 0 and 3, so row reductions use xor 1 and 8.
# ======================================================================================
_SOURCE_V3 = """
    const uint chunk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint HKV = threadgroups_per_grid.y;
    const uint NCH = threadgroups_per_grid.x;
    const int P = meta[0];
    const int CH = meta[1];
    const int start = chunk * CH;
    const int end = min(start + CH, P);
    constexpr int DB = D / 8;

    const uint rg = sg % SGR;      // which 8-row group
    const uint ks = sg / SGR;      // which key split
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_float8x8 qf[DB];
    simdgroup_float8x8 of[DB];
    const device float* qrow = q + ((size_t)h * M8 + rg * 8) * D;
    for (int d = 0; d < DB; ++d) {
        simdgroup_load(qf[d], qrow + d * 8, D);
        of[d] = simdgroup_float8x8(0);
    }
    float mrun = -INFINITY;
    float lrun = 0.0f;
    const device T* kh = k + (size_t)h * P * D;
    const device T* vh = v + (size_t)h * P * D;

    for (int t0 = start + ks * 8; t0 < end; t0 += 8 * KS) {
        // S = Q K^T for 8 rows x 8 keys
        simdgroup_float8x8 s = simdgroup_float8x8(0);
        const int ka = t0 + fn, kb = t0 + fn + 1;
        const bool va = ka < end, vb = kb < end;
        for (int d = 0; d < DB; ++d) {
            simdgroup_float8x8 kf;
            thread auto& ke = kf.thread_elements();
            // K^T element (row = dim d*8+fm, col = key fn / fn+1)
            ke[0] = va ? float(kh[(size_t)ka * D + d * 8 + fm]) : 0.0f;
            ke[1] = vb ? float(kh[(size_t)kb * D + d * 8 + fm]) : 0.0f;
            simdgroup_multiply_accumulate(s, qf[d], kf, s);
        }
        thread auto& se = s.thread_elements();
        float s0 = va ? se[0] : -INFINITY;
        float s1 = vb ? se[1] : -INFINITY;
        float tmax = max(s0, s1);
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        const float mn = max(mrun, tmax);
        const float corr = metal::exp(mrun - mn);
        const float p0 = metal::exp(s0 - mn);
        const float p1 = metal::exp(s1 - mn);
        float psum = p0 + p1;
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        lrun = lrun * corr + psum;
        mrun = mn;
        se[0] = p0;
        se[1] = p1;

        // O = corr * O + P V
        const int vr = t0 + fm;
        const bool vv = vr < end;
        for (int d = 0; d < DB; ++d) {
            thread auto& oe = of[d].thread_elements();
            oe[0] *= corr;
            oe[1] *= corr;
            simdgroup_float8x8 vf;
            thread auto& ve = vf.thread_elements();
            const device T* vp = vh + (size_t)vr * D + d * 8 + fn;
            ve[0] = vv ? float(vp[0]) : 0.0f;
            ve[1] = vv ? float(vp[1]) : 0.0f;
            simdgroup_multiply_accumulate(of[d], s, vf, of[d]);
        }
    }

    // partial index: (chunk * KS + ks)
    const size_t part = (size_t)chunk * KS + ks;
    device float* orow = out_acc + ((part * HKV + h) * M8 + rg * 8) * D;
    for (int d = 0; d < DB; ++d) simdgroup_store(of[d], orow + d * 8, D);
    if ((lane & 9) == 0) {
        size_t row = (part * HKV + h) * M8 + rg * 8 + fm;
        out_m[row] = mrun;
        out_l[row] = lrun;
    }
"""

_kernel_v3 = mx.fast.metal_kernel(
    name="cascade_prefix_decode_v3",
    input_names=["q", "k", "v", "meta"],
    output_names=["out_acc", "out_m", "out_l"],
    source=_SOURCE_V3,
    header=_HEADER_V2,
)


def prefix_attention_v3(q, k, v, chunk=2048, ks=8):
    """Same contract as prefix_attention. ks = key splits (simdgroups per row group)."""
    Hkv, M, D = q.shape
    P = k.shape[1]
    M8 = (M + 7) // 8 * 8
    if M8 != M:
        q = mx.concatenate([q, mx.zeros((Hkv, M8 - M, D), q.dtype)], axis=1)
    SGR = M8 // 8
    while SGR * ks * 32 > 1024:
        ks //= 2
    n_chunks = (P + chunk - 1) // chunk
    parts = n_chunks * ks
    acc, m, l = _kernel_v3(
        inputs=[q, k, v, mx.array([P, chunk], dtype=mx.int32)],
        template=[("T", k.dtype), ("D", D), ("M8", M8), ("SGR", SGR), ("KS", ks)],
        grid=(32 * SGR * ks * n_chunks, Hkv, 1),
        threadgroup=(32 * SGR * ks, 1, 1),
        output_shapes=[(parts, Hkv, M8, D), (parts, Hkv, M8), (parts, Hkv, M8)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    o, lse = _merge(acc, m, l)
    return o[:, :M], lse[:, :M]


# ======================================================================================
# v4: coalesced 16-byte cooperative loads of a BK-key K/V tile into threadgroup memory
# (kept in the model dtype, padded rows to avoid bank conflicts), then each simdgroup
# (8 query rows) computes BK/8 independent score fragments and the P.V update from it.
# ======================================================================================
_SOURCE_V4 = """
    const uint chunk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint HKV = threadgroups_per_grid.y;
    const int P = meta[0];
    const int CH = meta[1];
    const int start = chunk * CH;
    const int end = min(start + CH, P);
    constexpr int DB = D / 8;
    constexpr int NT = SG * 32;
    constexpr int LD = D + 8;
    constexpr int KT = BK / 8;
    constexpr int VEC = 8;                 // elements per 16-byte load
    constexpr int VPR = D / VEC;           // vectors per K row

    threadgroup T ks[BK * LD];
    threadgroup T vs[BK * LD];

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_float8x8 qf[DB];
    simdgroup_float8x8 of[DB];
    const device float* qrow = q + ((size_t)h * M8 + sg * 8) * D;
    for (int d = 0; d < DB; ++d) {
        simdgroup_load(qf[d], qrow + d * 8, D);
        of[d] = simdgroup_float8x8(0);
    }
    float mrun = -INFINITY;
    float lrun = 0.0f;
    const device T* kh = k + (size_t)h * P * D;
    const device T* vh = v + (size_t)h * P * D;

    for (int t0 = start; t0 < end; t0 += BK) {
        const int nk = min(BK, end - t0);
        for (int i = tid; i < BK * VPR; i += NT) {
            const int r = i / VPR, c = (i % VPR) * VEC;
            vec<ushort, VEC> kv8 = vec<ushort, VEC>(0), vv8 = vec<ushort, VEC>(0);
            if (r < nk) {
                kv8 = *((const device vec<ushort, VEC>*)(kh + (size_t)(t0 + r) * D + c));
                vv8 = *((const device vec<ushort, VEC>*)(vh + (size_t)(t0 + r) * D + c));
            }
            *((threadgroup vec<ushort, VEC>*)(ks + r * LD + c)) = kv8;
            *((threadgroup vec<ushort, VEC>*)(vs + r * LD + c)) = vv8;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[KT];
        for (int kt = 0; kt < KT; ++kt) s[kt] = simdgroup_float8x8(0);
        for (int d = 0; d < DB; ++d) {
            for (int kt = 0; kt < KT; ++kt) {
                simdgroup_float8x8 kf;
                thread auto& ke = kf.thread_elements();
                ke[0] = float(ks[(kt * 8 + fn) * LD + d * 8 + fm]);
                ke[1] = float(ks[(kt * 8 + fn + 1) * LD + d * 8 + fm]);
                simdgroup_multiply_accumulate(s[kt], qf[d], kf, s[kt]);
            }
        }

        float tmax = -INFINITY;
        for (int kt = 0; kt < KT; ++kt) {
            thread auto& se = s[kt].thread_elements();
            if (kt * 8 + fn >= nk) se[0] = -INFINITY;
            if (kt * 8 + fn + 1 >= nk) se[1] = -INFINITY;
            tmax = max(tmax, max(se[0], se[1]));
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        const float mn = max(mrun, tmax);
        const float corr = metal::exp(mrun - mn);
        float psum = 0.0f;
        for (int kt = 0; kt < KT; ++kt) {
            thread auto& se = s[kt].thread_elements();
            se[0] = metal::exp(se[0] - mn);
            se[1] = metal::exp(se[1] - mn);
            psum += se[0] + se[1];
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        lrun = lrun * corr + psum;
        mrun = mn;

        for (int d = 0; d < DB; ++d) {
            thread auto& oe = of[d].thread_elements();
            oe[0] *= corr;
            oe[1] *= corr;
            for (int kt = 0; kt < KT; ++kt) {
                simdgroup_float8x8 vf;
                thread auto& ve = vf.thread_elements();
                ve[0] = float(vs[(kt * 8 + fm) * LD + d * 8 + fn]);
                ve[1] = float(vs[(kt * 8 + fm) * LD + d * 8 + fn + 1]);
                simdgroup_multiply_accumulate(of[d], s[kt], vf, of[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* orow = out_acc + (((size_t)chunk * HKV + h) * M8 + sg * 8) * D;
    for (int d = 0; d < DB; ++d) simdgroup_store(of[d], orow + d * 8, D);
    if ((lane & 9) == 0) {
        size_t row = ((size_t)chunk * HKV + h) * M8 + sg * 8 + fm;
        out_m[row] = mrun;
        out_l[row] = lrun;
    }
"""

_kernel_v4 = mx.fast.metal_kernel(
    name="cascade_prefix_decode_v4",
    input_names=["q", "k", "v", "meta"],
    output_names=["out_acc", "out_m", "out_l"],
    source=_SOURCE_V4,
    header=_HEADER_V2,
)


def prefix_attention_v4(q, k, v, chunk=512, bk=32):
    """Same contract as prefix_attention. Requires a 2-byte dtype for k/v and D % 8 == 0."""
    Hkv, M, D = q.shape
    P = k.shape[1]
    assert k.dtype in (mx.bfloat16, mx.float16)
    M8 = (M + 7) // 8 * 8
    if M8 != M:
        q = mx.concatenate([q, mx.zeros((Hkv, M8 - M, D), q.dtype)], axis=1)
    SG = M8 // 8
    n_chunks = (P + chunk - 1) // chunk
    acc, m, l = _kernel_v4(
        inputs=[q, k, v, mx.array([P, chunk], dtype=mx.int32)],
        template=[("T", k.dtype), ("D", D), ("M8", M8), ("SG", SG), ("BK", bk)],
        grid=(32 * SG * n_chunks, Hkv, 1),
        threadgroup=(32 * SG, 1, 1),
        output_shapes=[(n_chunks, Hkv, M8, D), (n_chunks, Hkv, M8), (n_chunks, Hkv, M8)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    o, lse = _merge(acc, m, l)
    return o[:, :M], lse[:, :M]
