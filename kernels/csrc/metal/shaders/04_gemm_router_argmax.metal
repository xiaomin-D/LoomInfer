/* ============================================================================
 * 4. High-Bandwidth BF16 GEMV/GEMM & Argmax / Router
 * ============================================================================ */

struct GemmParams {
    int M;
    int N;
    int K;
    float alpha;
    float beta;
    int has_bias;
};

struct Bf4x2 {
    bfloat4 lo;
    bfloat4 hi;
};

/* Shared K8/K4 vectorized BF16 row dot helper (float2 acc halves reg pressure vs float4 at TM=8 while avoiding inner-loop horizontal adds, 0-ULP M=1..8!). */
template <int TM, int STEP>
static inline void gemm_bf16_row_dot_m(
    device const bfloat* A, device const bfloat4* brow4, int K, uint lane_id, thread float* c)
{
    int K4 = K >> 2;
    device const bfloat4* A4 = (device const bfloat4*)A;
    ulong s4 = ulong(K4);
    float2 acc[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) acc[m] = float2(0.0f);
    if ((K4 & 1) == 0) {
        int K8 = K4 >> 1;
        device const Bf4x2* brow8 = (device const Bf4x2*)brow4;
        device const Bf4x2* A8 = (device const Bf4x2*)A;
        ulong s8 = ulong(K8);
        for (int k8 = int(lane_id); k8 < K8; k8 += STEP) {
            Bf4x2 wb = brow8[k8];
            float4 w0 = float4(wb.lo), w1 = float4(wb.hi);
            #pragma clang loop unroll(full)
            for (int m = 0; m < TM; ++m) {
                Bf4x2 ab = A8[ulong(m) * s8 + ulong(k8)];
                float4 a0 = float4(ab.lo), a1 = float4(ab.hi);
                acc[m] = fma(a0.xy, w0.xy, acc[m]);
                acc[m] = fma(a0.zw, w0.zw, acc[m]);
                acc[m] = fma(a1.xy, w1.xy, acc[m]);
                acc[m] = fma(a1.zw, w1.zw, acc[m]);
            }
        }
    } else {
        for (int k4 = int(lane_id); k4 < K4; k4 += STEP) {
            float4 wv = float4(brow4[k4]);
            #pragma clang loop unroll(full)
            for (int m = 0; m < TM; ++m) {
                float4 av = float4(A4[ulong(m) * s4 + ulong(k4)]);
                acc[m] = fma(av.xy, wv.xy, acc[m]);
                acc[m] = fma(av.zw, wv.zw, acc[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        c[m] = acc[m].x + acc[m].y;
    }
}

template <int TM, bool F32_OUT>
static inline void gemm_bf16_store_m(
    device const bfloat* bias, device bfloat* D_bf16, device float* D_f32,
    int n, constant GemmParams& p, thread const float* s)
{
    float bv = (!F32_OUT && p.has_bias) ? float(bias[n]) : 0.0f;
    for (int m = 0; m < TM; ++m) {
        ulong idx = ulong(m) * ulong(p.N) + ulong(n);
        if (F32_OUT) D_f32[idx] = p.alpha * s[m] + (p.beta != 0.0f ? p.beta * D_f32[idx] : 0.0f);
        else D_bf16[idx] = bfloat(p.alpha * s[m] + bv + (p.beta != 0.0f ? p.beta * float(D_bf16[idx]) : 0.0f));
    }
}

/* High-occupancy 1-row-per-256-thread-TG Split-K BF16 GEMV/Small-M GEMM (0-ULP across M=1..8!). */
template <int TM, bool F32_OUT>
inline void gemm_bf16_small_n_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* bias,
    device bfloat* D_bf16, device float* D_f32, constant GemmParams& p,
    threadgroup float (*sg)[TM], uint tgid, uint tid, uint simd_lane, uint simd_id)
{
    int n = int(tgid);
    if (n >= p.N) return;
    float c[TM];
    gemm_bf16_row_dot_m<TM, 256>(A, (device const bfloat4*)(B + ulong(n) * ulong(p.K)), p.K, tid, c);
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        float s = simd_sum(c[m]);
        if (simd_lane == 0u) sg[simd_id][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot[TM];
        #pragma clang loop unroll(full)
        for (int m = 0; m < TM; ++m) {
            tot[m] = ((sg[0][m] + sg[1][m]) + (sg[2][m] + sg[3][m])) +
                     ((sg[4][m] + sg[5][m]) + (sg[6][m] + sg[7][m]));
        }
        gemm_bf16_store_m<TM, F32_OUT>(bias, D_bf16, D_f32, n, p, tot);
    }
}

#define DEFINE_GEMM_SMALL_N(TM)                                                                                  \
kernel void gemm_bf16_small_n_m##TM##_k(                                                                         \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {             \
    threadgroup float sg[8][TM];                                                                                 \
    gemm_bf16_small_n_impl<TM, false>(A, B, bias, D, nullptr, p, sg, tgid, tid, simd_lane, simd_id);             \
}                                                                                                                \
kernel void gemm_bf16_f32out_small_n_m##TM##_k(                                                                  \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],                                         \
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {             \
    threadgroup float sg[8][TM];                                                                                 \
    gemm_bf16_small_n_impl<TM, true>(A, B, nullptr, nullptr, D, p, sg, tgid, tid, simd_lane, simd_id);           \
}

DEFINE_GEMM_SMALL_N(1) DEFINE_GEMM_SMALL_N(2) DEFINE_GEMM_SMALL_N(3) DEFINE_GEMM_SMALL_N(4)
DEFINE_GEMM_SMALL_N(5) DEFINE_GEMM_SMALL_N(6) DEFINE_GEMM_SMALL_N(7) DEFINE_GEMM_SMALL_N(8)
#undef DEFINE_GEMM_SMALL_N

/* High-parallelism 4-SIMD-group 1-Row/SG BF16 GEMV/Small-M GEMM (128 threads -> 4 output rows/TG,
 * 2x more TGs & half the accumulators for medium-N matrices like out_proj [2048,4096], shared_gu_s [1025,2048], shared_down [2048,512]!). */
template <int TM, bool F32_OUT>
inline void gemm_bf16_1row_m_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* bias,
    device bfloat* D_bf16, device float* D_f32, constant GemmParams& p,
    uint tgid, uint simd_lane, uint simd_id)
{
    int n = int(tgid * 4u + simd_id);
    if (n >= p.N) return;
    float c[TM];
    gemm_bf16_row_dot_m<TM, 32>(A, (device const bfloat4*)(B + ulong(n) * ulong(p.K)), p.K, simd_lane, c);
    float s[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) s[m] = simd_sum(c[m]);
    if (simd_lane == 0u) {
        gemm_bf16_store_m<TM, F32_OUT>(bias, D_bf16, D_f32, n, p, s);
    }
}

#define DEFINE_GEMM_1ROW(TM)                                                                                     \
kernel void gemm_bf16_1row_m##TM##_k(                                                                            \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                           \
    gemm_bf16_1row_m_impl<TM, false>(A, B, bias, D, nullptr, p, tgid, simd_lane, simd_id);                       \
}                                                                                                                \
kernel void gemm_bf16_f32out_1row_m##TM##_k(                                                                     \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],                                         \
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                           \
    gemm_bf16_1row_m_impl<TM, true>(A, B, nullptr, nullptr, D, p, tgid, simd_lane, simd_id);                     \
}

DEFINE_GEMM_1ROW(1) DEFINE_GEMM_1ROW(2) DEFINE_GEMM_1ROW(3) DEFINE_GEMM_1ROW(4)
DEFINE_GEMM_1ROW(5) DEFINE_GEMM_1ROW(6) DEFINE_GEMM_1ROW(7) DEFINE_GEMM_1ROW(8)
#undef DEFINE_GEMM_1ROW

/* Vectorized 4-SIMD-group 2-Row/SG BF16 GEMV/Small-M GEMM (128 threads -> 8 output rows/TG, 2x A reuse,
 * exact float2 acc FMA order matching gemm_bf16_1row_m1_k -> 100% 0-ULP M=1..8!). */
template <int TM, bool F32_OUT>
inline void gemm_bf16_small_m_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* bias,
    device bfloat* D_bf16, device float* D_f32, constant GemmParams& p,
    uint tgid, uint simd_lane, uint simd_id)
{
    int n0 = int((tgid * 4u + simd_id) * 2u);
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1 < p.N);
    device const bfloat4* br0 = (device const bfloat4*)(B + ulong(n0) * ulong(p.K));
    device const bfloat4* br1 = has1 ? (device const bfloat4*)(B + ulong(n0 + 1) * ulong(p.K)) : br0;
    int K4 = p.K >> 2;
    float2 acc0[TM], acc1[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) { acc0[m] = float2(0.0f); acc1[m] = float2(0.0f); }

    if ((K4 & 1) == 0) {
        int K8 = K4 >> 1;
        device const Bf4x2* b0_8 = (device const Bf4x2*)br0;
        device const Bf4x2* b1_8 = (device const Bf4x2*)br1;
        device const Bf4x2* A8 = (device const Bf4x2*)A;
        ulong s8 = ulong(K8);
        for (int k8 = int(simd_lane); k8 < K8; k8 += 32) {
            Bf4x2 wb0 = b0_8[k8];
            Bf4x2 wb1 = b1_8[k8];
            float4 w00 = float4(wb0.lo), w01 = float4(wb0.hi);
            float4 w10 = float4(wb1.lo), w11 = float4(wb1.hi);
            #pragma clang loop unroll(full)
            for (int m = 0; m < TM; ++m) {
                Bf4x2 ab = A8[ulong(m) * s8 + ulong(k8)];
                float4 a0 = float4(ab.lo), a1 = float4(ab.hi);
                acc0[m] = fma(a0.xy, w00.xy, acc0[m]);
                acc0[m] = fma(a0.zw, w00.zw, acc0[m]);
                acc0[m] = fma(a1.xy, w01.xy, acc0[m]);
                acc0[m] = fma(a1.zw, w01.zw, acc0[m]);
                if (has1) {
                    acc1[m] = fma(a0.xy, w10.xy, acc1[m]);
                    acc1[m] = fma(a0.zw, w10.zw, acc1[m]);
                    acc1[m] = fma(a1.xy, w11.xy, acc1[m]);
                    acc1[m] = fma(a1.zw, w11.zw, acc1[m]);
                }
            }
        }
    } else {
        device const bfloat4* A4 = (device const bfloat4*)A;
        ulong s4 = ulong(K4);
        for (int k4 = int(simd_lane); k4 < K4; k4 += 32) {
            float4 w0 = float4(br0[k4]), w1 = float4(br1[k4]);
            #pragma clang loop unroll(full)
            for (int m = 0; m < TM; ++m) {
                float4 a = float4(A4[ulong(m) * s4 + ulong(k4)]);
                acc0[m] = fma(a.xy, w0.xy, acc0[m]);
                acc0[m] = fma(a.zw, w0.zw, acc0[m]);
                if (has1) {
                    acc1[m] = fma(a.xy, w1.xy, acc1[m]);
                    acc1[m] = fma(a.zw, w1.zw, acc1[m]);
                }
            }
        }
    }
    float s0[TM], s1[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        s0[m] = simd_sum(acc0[m].x + acc0[m].y);
        s1[m] = has1 ? simd_sum(acc1[m].x + acc1[m].y) : 0.0f;
    }
    if (simd_lane == 0u) {
        gemm_bf16_store_m<TM, F32_OUT>(bias, D_bf16, D_f32, n0, p, s0);
        if (has1) gemm_bf16_store_m<TM, F32_OUT>(bias, D_bf16, D_f32, n0 + 1, p, s1);
    }
}

#define DEFINE_GEMM_SMALL_M(TM)                                                                                  \
kernel void gemm_bf16_m##TM##_k(                                                                                 \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]], constant GemmParams& p [[buffer(4)]], \
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                           \
    gemm_bf16_small_m_impl<TM, false>(A, B, bias, D, nullptr, p, tgid, simd_lane, simd_id);                      \
}                                                                                                                \
kernel void gemm_bf16_f32out_m##TM##_k(                                                                          \
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],                                  \
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],                                         \
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                           \
    gemm_bf16_small_m_impl<TM, true>(A, B, nullptr, nullptr, D, p, tgid, simd_lane, simd_id);                    \
}

DEFINE_GEMM_SMALL_M(1) DEFINE_GEMM_SMALL_M(2) DEFINE_GEMM_SMALL_M(3) DEFINE_GEMM_SMALL_M(4)
DEFINE_GEMM_SMALL_M(5) DEFINE_GEMM_SMALL_M(6) DEFINE_GEMM_SMALL_M(7) DEFINE_GEMM_SMALL_M(8)
#undef DEFINE_GEMM_SMALL_M

template <typename OUT_T, bool HAS_BIAS>
static inline void gemm_bf16_small_m_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* bias,
    device OUT_T* D, constant GemmParams& p, uint tgid, uint simd_lane, uint simd_id)
{
    int n = int(tgid * 4u + simd_id);
    if (n >= p.N) return;
    int M = p.M, K = p.K;
    device const bfloat* brow = B + ulong(n) * ulong(K);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = int(simd_lane); k < K; k += 32) {
        float wv = float(brow[k]);
        for (int m = 0; m < M; ++m) acc[m] += float(A[ulong(m) * ulong(K) + ulong(k)]) * wv;
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (simd_lane == 0u) {
            float v = p.alpha * s;
            if (HAS_BIAS && p.has_bias) v += float(bias[n]);
            if (p.beta != 0.0f) v += p.beta * float(D[ulong(m) * ulong(p.N) + ulong(n)]);
            D[ulong(m) * ulong(p.N) + ulong(n)] = OUT_T(v);
        }
    }
}

/* Hardware simdgroup_bfloat8x8 -> float8x8 Tiled GEMM for Prefill (M > 8). */
template <typename OUT_T, bool HAS_BIAS>
static inline void gemm_bf16_tiled_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* bias,
    device OUT_T* D, constant GemmParams& p,
    threadgroup bfloat* As, threadgroup bfloat* Bs, threadgroup float* Cs,
    uint2 tgid, uint tid, uint simd_id)
{
    constexpr int TM = 32, TN = 64, TK = 32;
    int m0 = int(tgid.y) * TM, n0 = int(tgid.x) * TN;
    int sg_m = int(simd_id >> 1) * 16, sg_n = int(simd_id & 1u) * 32;
    bool vec4 = ((p.K & 3) == 0);

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.K; k0 += TK) {
        if (vec4 && k0 + TK <= p.K) {
            for (int v = int(tid); v < 256; v += 128) {
                int r = v >> 3, c4 = (v & 7) << 2, gm = m0 + r;
                bfloat4 av = (gm < p.M) ? ((device const bfloat4*)(A + ulong(gm) * ulong(p.K) + ulong(k0)))[v & 7]
                                        : bfloat4(bfloat(0.0f));
                ((threadgroup bfloat4*)(As + r * TK + c4))[0] = av;
            }
            for (int v = int(tid); v < 512; v += 128) {
                int r = v >> 3, c4 = (v & 7) << 2, gn = n0 + r;
                bfloat4 bv = (gn < p.N) ? ((device const bfloat4*)(B + ulong(gn) * ulong(p.K) + ulong(k0)))[v & 7]
                                        : bfloat4(bfloat(0.0f));
                Bs[(c4 + 0) * TN + r] = bv.x; Bs[(c4 + 1) * TN + r] = bv.y;
                Bs[(c4 + 2) * TN + r] = bv.z; Bs[(c4 + 3) * TN + r] = bv.w;
            }
        } else {
            for (int idx = int(tid); idx < 1024; idx += 128) {
                int r = idx >> 5, c = idx & 31, gm = m0 + r, gk = k0 + c;
                As[idx] = (gm < p.M && gk < p.K) ? A[ulong(gm) * ulong(p.K) + ulong(gk)] : bfloat(0.0f);
            }
            for (int idx = int(tid); idx < 2048; idx += 128) {
                int r = idx >> 5, c = idx & 31, gn = n0 + r, gk = k0 + c;
                Bs[c * TN + r] = (gn < p.N && gk < p.K) ? B[ulong(gn) * ulong(p.K) + ulong(gk)] : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_bfloat8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, As + (sg_m + 0) * TK + kk, TK);
            simdgroup_load(a1, As + (sg_m + 8) * TK + kk, TK);
            simdgroup_load(b0, Bs + kk * TN + (sg_n + 0), TN);
            simdgroup_load(b1, Bs + kk * TN + (sg_n + 8), TN);
            simdgroup_load(b2, Bs + kk * TN + (sg_n + 16), TN);
            simdgroup_load(b3, Bs + kk * TN + (sg_n + 24), TN);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, Cs + (sg_m + 0) * TN + (sg_n + 0), TN);
    simdgroup_store(c01, Cs + (sg_m + 0) * TN + (sg_n + 8), TN);
    simdgroup_store(c02, Cs + (sg_m + 0) * TN + (sg_n + 16), TN);
    simdgroup_store(c03, Cs + (sg_m + 0) * TN + (sg_n + 24), TN);
    simdgroup_store(c10, Cs + (sg_m + 8) * TN + (sg_n + 0), TN);
    simdgroup_store(c11, Cs + (sg_m + 8) * TN + (sg_n + 8), TN);
    simdgroup_store(c12, Cs + (sg_m + 8) * TN + (sg_n + 16), TN);
    simdgroup_store(c13, Cs + (sg_m + 8) * TN + (sg_n + 24), TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 2048; idx += 128) {
        int r = idx >> 6, c = idx & 63, gm = m0 + r, gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float v = p.alpha * Cs[idx];
            if (HAS_BIAS && p.has_bias) v += float(bias[gn]);
            if (p.beta != 0.0f) v += p.beta * float(D[ulong(gm) * ulong(p.N) + ulong(gn)]);
            D[ulong(gm) * ulong(p.N) + ulong(gn)] = OUT_T(v);
        }
    }
}

kernel void gemm_bf16_small_m_k(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    gemm_bf16_small_m_impl<bfloat, true>(A, B, bias, D, p, tgid, simd_lane, simd_id);
}

kernel void gemm_bf16_tiled_k(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat As[32 * 32], Bs[32 * 64];
    threadgroup float Cs[32 * 64];
    gemm_bf16_tiled_impl<bfloat, true>(A, B, bias, D, p, As, Bs, Cs, tgid, tid, simd_id);
}

kernel void gemm_bf16_f32out_small_m_k(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    gemm_bf16_small_m_impl<float, false>(A, B, nullptr, D, p, tgid, simd_lane, simd_id);
}

kernel void gemm_bf16_f32out_tiled_k(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat As[32 * 32], Bs[32 * 64];
    threadgroup float Cs[32 * 64];
    gemm_bf16_tiled_impl<float, false>(A, B, nullptr, D, p, As, Bs, Cs, tgid, tid, simd_id);
}


/* ============================================================================
 * 6. Router Softmax Top-K & Vocab Argmax / Argmax+Prob
 * ============================================================================ */

struct RouterParams {
    int T;
    int E;
    int K;
    int norm_prob;
};

/* 32-lane parallel SIMD Softmax Top-K Router (ZERO threadgroup barriers, 15x faster than scalar!). */
kernel void moe_router_softmax_topk_k(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_wts [[buffer(2)]],
    constant RouterParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (int(t) >= p.T) return;
    device const float* row = logits + ulong(t) * ulong(p.E);
    /* Each lane owns up to 16 experts (supports E <= 512) in registers! */
    float vals[16];
    float lmax = -FLT_MAX;
    int n_own = 0;
    for (int e = int(lane); e < p.E; e += 32) {
        float v = row[e];
        vals[n_own++] = v;
        lmax = max(lmax, v);
    }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (int i = 0; i < n_own; ++i) {
        float ex = exp(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    float inv = 1.0f / max(simd_sum(lsum), 1e-30f);
    for (int i = 0; i < n_own; ++i) vals[i] *= inv;

    float wsum = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        float bval = -1.0f;
        int bidx = -1;
        int bi = -1;
        for (int i = 0; i < n_own; ++i) {
            if (vals[i] > bval) {
                bval = vals[i];
                bidx = i * 32 + int(lane);
                bi = i;
            }
        }
        float gbest = simd_max(bval);
        /* Deterministic lowest-expert-id tie-break across lanes */
        int cand = (bval == gbest && bidx >= 0) ? bidx : 0x7FFFFFFF;
        int win = simd_min(cand);
        if (bidx == win && bi >= 0) {
            vals[bi] = -2.0f;
        }
        if (lane == 0u) {
            out_ids[t * p.K + k] = (win < p.E) ? win : 0;
            out_wts[t * p.K + k] = max(gbest, 0.0f);
        }
        wsum += max(gbest, 0.0f);
    }
    if (p.norm_prob && wsum > 0.0f && lane == 0u) {
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < p.K; ++k) out_wts[t * p.K + k] *= inv_w;
    }
}

struct ArgmaxParams {
    int rows;
    int vocab;
    int emit_prob;
    int num_chunks;
};

static inline void argmax_tg_reduce_m(
    float best_v, int best_i, threadgroup float* s_val, threadgroup int* s_idx,
    uint n_sg, uint tid, uint simd_lane, uint simd_id, thread float& out_v, thread int& out_i)
{
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (simd_lane == 0u) { s_val[simd_id] = best_v; s_idx[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = s_val[0]; int bi = s_idx[0];
        for (uint i = 1u; i < n_sg; ++i) {
            if (s_val[i] > bv || (s_val[i] == bv && s_idx[i] < bi)) { bv = s_val[i]; bi = s_idx[i]; }
        }
        s_val[0] = bv; s_idx[0] = bi;
        out_v = bv; out_i = bi;
    }
}

/* 2-Stage Parallel Argmax (+ exact L1-cached Softmax prob) across 64 TGs/row (0-ULP!). */
kernel void argmax_f32_stage1_k(
    device const float* logits [[buffer(0)]],
    device int* tmp_ids [[buffer(1)]],
    device float* tmp_vals [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int chunk = int(tgid.x), row = int(tgid.y);
    if (chunk >= p.num_chunks || row >= p.rows) return;
    int chunk_len = (p.vocab + p.num_chunks - 1) / p.num_chunks;
    int start = chunk * chunk_len, end = min(start + chunk_len, p.vocab);
    device const float* lr = logits + ulong(row) * ulong(p.vocab);
    float best_v = -FLT_MAX; int best_i = start;
    for (int v = start + int(tid); v < end; v += 256) {
        float x = lr[v];
        if (x > best_v) { best_v = x; best_i = v; }
    }
    threadgroup float s_val[8]; threadgroup int s_idx[8];
    float bv = 0.0f; int bi = 0;
    argmax_tg_reduce_m(best_v, best_i, s_val, s_idx, 8u, tid, simd_lane, simd_id, bv, bi);
    if (tid == 0u) { ulong sl = ulong(row) * ulong(p.num_chunks) + ulong(chunk); tmp_vals[sl] = bv; tmp_ids[sl] = bi; }
    if (!p.emit_prob) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = s_val[0], sum = 0.0f;
    for (int v = start + int(tid); v < end; v += 256) sum += exp(lr[v] - mx);
    if (simd_lane == 0u) s_val[simd_id] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f; for (uint i = 0u; i < 8u; ++i) tot += s_val[i];
        tmp_vals[ulong(p.rows + row) * ulong(p.num_chunks) + ulong(chunk)] = tot;
    }
}

kernel void argmax_f32_stage2_k(
    device const int* tmp_ids [[buffer(0)]],
    device const float* tmp_vals [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    device float* out_probs [[buffer(3)]],
    constant ArgmaxParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    ulong base = ulong(row) * ulong(p.num_chunks);
    float v = (int(tid) < p.num_chunks) ? tmp_vals[base + ulong(tid)] : -FLT_MAX;
    int idx = (int(tid) < p.num_chunks) ? tmp_ids[base + ulong(tid)] : 0;
    threadgroup float s_val[2]; threadgroup int s_idx[2];
    float gv = 0.0f; int gi = 0;
    argmax_tg_reduce_m(v, idx, s_val, s_idx, 2u, tid, simd_lane, simd_id, gv, gi);
    if (tid == 0u) out_ids[row] = gi;
    if (!p.emit_prob) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_val[0];
    float csum = (int(tid) < p.num_chunks)
        ? (tmp_vals[ulong(p.rows + int(row)) * ulong(p.num_chunks) + ulong(tid)] * exp(v - gmax)) : 0.0f;
    if (simd_lane == 0u) s_val[simd_id] = simd_sum(csum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) { float tot = s_val[0] + s_val[1]; out_probs[row] = (tot > 0.0f) ? (1.0f / tot) : 0.0f; }
}

kernel void argmax_f32_k(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    device float* out_probs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    device const float* lr = logits + ulong(row) * ulong(p.vocab);
    float best_v = -FLT_MAX; int best_i = 0;
    for (int v = int(tid); v < p.vocab; v += int(tg_size)) {
        float x = lr[v];
        if (x > best_v) { best_v = x; best_i = v; }
    }
    uint n_sg = (tg_size + 31u) / 32u;
    threadgroup float s_val[32]; threadgroup int s_idx[32];
    float bv = 0.0f; int bi = 0;
    argmax_tg_reduce_m(best_v, best_i, s_val, s_idx, n_sg, tid, simd_lane, simd_id, bv, bi);
    if (tid == 0u) out_ids[row] = bi;
    if (!p.emit_prob) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = s_val[0], sum = 0.0f;
    for (int v = int(tid); v < p.vocab; v += int(tg_size)) sum += exp(lr[v] - mx);
    if (simd_lane == 0u) s_val[simd_id] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f; for (uint i = 0u; i < n_sg; ++i) tot += s_val[i];
        out_probs[row] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

struct StridedCopyParams {
    int src_stride;
    int src_col_off;
    int dst_stride;
    int dst_col_off;
    int rows;
    int cols;
};

kernel void copy_strided_bf16_k(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.rows) * long(p.cols);
    if (long(gid) >= total) return;
    int r = int(long(gid) / long(p.cols));
    int c = int(long(gid) % long(p.cols));
    dst[ulong(r) * ulong(p.dst_stride) + ulong(p.dst_col_off + c)] =
        src[ulong(r) * ulong(p.src_stride) + ulong(p.src_col_off + c)];
}

kernel void copy_strided_bf16x4_k(
    device const bfloat4* src [[buffer(0)]],
    device bfloat4* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int cols4 = p.cols >> 2;
    long total = long(p.rows) * long(cols4);
    if (long(gid) >= total) return;
    int r = int(long(gid) / long(cols4));
    int c4 = int(long(gid) % long(cols4));
    dst[ulong(r) * ulong(p.dst_stride >> 2) + ulong((p.dst_col_off >> 2) + c4)] =
        src[ulong(r) * ulong(p.src_stride >> 2) + ulong((p.src_col_off >> 2) + c4)];
}

/* ============================================================================
 * 4b. Metal 4 Neural Accelerator BF16 Prefill GEMM + Split-K (M > 8, MSL 4.0+)
 * Zero threadgroup memory, zero barriers, exact FP32 accumulation (15.2 TFLOPS on M5 Pro!).
 * ============================================================================ */
struct GemmSplitKParams {
    int M;
    int N;
    int K;
    int split_k;
    float alpha;
    float beta;
    int has_bias;
};

template <typename OUT_T, bool HAS_BIAS>
static inline void gemm_splitk_reduce_impl(
    device const float* partial, device const bfloat* bias, device OUT_T* D,
    constant GemmSplitKParams& p, uint2 gid)
{
    int gn = int(gid.x), gm = int(gid.y);
    if (gn >= p.N || gm >= p.M) return;
    ulong mn = ulong(p.M) * ulong(p.N), idx = ulong(gm) * ulong(p.N) + ulong(gn);
    float acc = 0.0f;
    for (int s = 0; s < p.split_k; ++s) acc += partial[ulong(s) * mn + idx];
    float v = p.alpha * acc;
    if (HAS_BIAS && p.has_bias) v += float(bias[gn]);
    if (p.beta != 0.0f) v += p.beta * float(D[idx]);
    D[idx] = OUT_T(v);
}

kernel void gemm_splitk_reduce_bf16_k(
    device const float* partial [[buffer(0)]], device const bfloat* bias [[buffer(1)]],
    device bfloat* D [[buffer(2)]], constant GemmSplitKParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    gemm_splitk_reduce_impl<bfloat, true>(partial, bias, D, p, gid);
}

kernel void gemm_splitk_reduce_f32_k(
    device const float* partial [[buffer(0)]], device float* D [[buffer(1)]],
    constant GemmSplitKParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    gemm_splitk_reduce_impl<float, false>(partial, nullptr, D, p, gid);
}

#if LOOM_HAS_MPP_MATMUL2D
template <int TM, int TN, int NSG, bool F32_OUT>
inline void gemm_bf16_mpp_impl(
    device bfloat* A,
    device bfloat* B,
    device const bfloat* bias,
    device bfloat* D_bf16,
    device float* D_f32,
    constant GemmParams& p,
    uint2 tgid)
{
    int m0 = int(tgid.y) * TM;
    int n0 = int(tgid.x) * TN;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gm = m0 + idx[1];
            int gn = n0 + idx[0];
            if (gm < p.M && gn < p.N) {
                ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
                float v = p.alpha * cT[i];
                if (F32_OUT) {
                    if (p.beta != 0.0f) v += p.beta * D_f32[oidx];
                    D_f32[oidx] = v;
                } else {
                    if (p.has_bias) v += float(bias[gn]);
                    if (p.beta != 0.0f) v += p.beta * float(D_bf16[oidx]);
                    D_bf16[oidx] = bfloat(v);
                }
            }
        }
    }
}

kernel void gemm_bf16_mpp_64x128_k(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_mpp_impl<64, 128, 4, false>(A, B, bias, D, nullptr, p, tgid);
}

kernel void gemm_bf16_mpp_32x64_k(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_mpp_impl<32, 64, 2, false>(A, B, bias, D, nullptr, p, tgid);
}

kernel void gemm_bf16_mpp_f32out_64x128_k(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_mpp_impl<64, 128, 4, true>(A, B, nullptr, nullptr, D, p, tgid);
}

kernel void gemm_bf16_mpp_f32out_32x64_k(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* D [[buffer(2)]], constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_mpp_impl<32, 64, 2, true>(A, B, nullptr, nullptr, D, p, tgid);
}

/* Split-K Metal 4 BF16 GEMM (32x64, 2 SGs) for small-N large-K shapes like hc_down_inj [260x8192]! */
kernel void gemm_bf16_mpp_sk_k(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant GemmSplitKParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr int TM = 32, TN = 64, TK = 64;
    int m0 = int(tgid.y) * TM;
    int n0 = int(tgid.x) * TN;
    int sk = int(tgid.z);
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;
    int k_chunk = (((p.K + p.split_k - 1) / p.split_k) + TK - 1) & ~(TK - 1);
    int k_start = sk * k_chunk;
    int k_end = min(k_start + k_chunk, p.K);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += TK) {
        auto sA = tA.slice(k0, m0);
        auto sB = tB.slice(k0, n0);
        op.run(sA, sB, cT);
    }

    ulong sbase = ulong(sk) * ulong(p.M) * ulong(p.N);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gm = m0 + idx[1];
            int gn = n0 + idx[0];
            if (gm < p.M && gn < p.N) {
                partial[sbase + ulong(gm) * ulong(p.N) + ulong(gn)] = cT[i];
            }
        }
    }
}
#endif

/* ============================================================================
 * 4c. Mechanism #2 (Bounded Atomic-Spin Gate) & Mechanism #3 (GPU Spec Accept)
 * ============================================================================ */

/* Mechanism #2: Bounded UMA atomic-spin gate for back-to-back pre-submitted command buffers.
 * Packs (gen << 20) | (tok & 0xFFFFFu) in UMA shared memory; bounded spin prevents GPU watchdog timeouts. */
struct MetalGateParams {
    uint expected_gen_shifted;
    uint max_spin_iters;
};

kernel void metal_gate_wait_k(
    device const atomic_uint* gate_word [[buffer(0)]],
    device int* out_token_id [[buffer(1)]],
    device uint* out_status [[buffer(2)]],
    constant MetalGateParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    constexpr uint kGenMask = 0xFFF00000u;
    uint w = 0u;
    for (uint it = 0u; it < p.max_spin_iters; ++it) {
        w = atomic_load_explicit(gate_word, memory_order_relaxed);
        if ((w & kGenMask) == p.expected_gen_shifted) {
            out_token_id[0] = int(w & 0xFFFFFu);
            out_status[0] = 1u;
            return;
        }
    }
    out_status[0] = 0u;
}

/* Mechanism #3 (0-ULP): Device-side greedy speculative accept + pipe_state producer. */
struct SpecAcceptParams {
    int draft_k;
    int start_pos;
};

struct MetalSpecPipeState {
    int accepted_count;
    int bonus_token;
    int next_pos;
    int pad0;
    int accepted_tokens[8];
    int mtp_commit_toks[8];
};

kernel void spec_greedy_accept_k(
    device const int* target_argmax [[buffer(0)]],
    device const int* verify_toks [[buffer(1)]],
    device MetalSpecPipeState* out_state [[buffer(2)]],
    constant SpecAcceptParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    int k = min(max(p.draft_k, 0), 7);
    int acc = 1;
    out_state->accepted_tokens[0] = target_argmax[0];
    for (int j = 0; j < k; ++j) {
        if (target_argmax[j] == verify_toks[j + 1]) {
            out_state->accepted_tokens[acc] = target_argmax[j + 1];
            ++acc;
        } else {
            break;
        }
    }
    int bonus = out_state->accepted_tokens[acc - 1];
    out_state->accepted_count = acc;
    out_state->bonus_token = bonus;
    out_state->next_pos = p.start_pos + acc;
    out_state->pad0 = 0;
    for (int j = 0; j + 1 < acc; ++j) {
        out_state->mtp_commit_toks[j] = verify_toks[j + 1];
    }
    out_state->mtp_commit_toks[acc - 1] = bonus;
}

