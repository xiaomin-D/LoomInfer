/* ============================================================================
 * 5. Group-32 FP8 (W8A16) & NVFP4 (W4A16) Linear + Fused Top-K MoE Kernels
 * ============================================================================ */

/* Weight format tags shared across unified Linear & MoE templates:
 *   0 = NVFP4 (E2M1 4-bit, block-16 FP8 scale + per-tensor scale2 * 2^22)
 *   1 = FP8 Block-BMxBK (FP8 E4M3, F32 block scale * 2^8)
 *   2 = FP8 Group-32 (FP8 E4M3, FP16 group-32 scale * 2^8) */
constant constexpr int kFmtNvfp4  = 0;
constant constexpr int kFmtFp8Blk = 1;
constant constexpr int kFmtFp8G32 = 2;

static inline void decode_e2m1_16_f4(uint2 u, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
    w0 = float4(decode_e2m1x4_h_raw(u.x & 0xFFFFu));
    w1 = float4(decode_e2m1x4_h_raw(u.x >> 16));
    w2 = float4(decode_e2m1x4_h_raw(u.y & 0xFFFFu));
    w3 = float4(decode_e2m1x4_h_raw(u.y >> 16));
}

static inline void decode_fp8_16_f4(uint4 q, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
    w0 = float4(decode_fp8x4_h_raw(q.x));
    w1 = float4(decode_fp8x4_h_raw(q.y));
    w2 = float4(decode_fp8x4_h_raw(q.z));
    w3 = float4(decode_fp8x4_h_raw(q.w));
}

static inline float dot_fp8_block16_reg(uint4 q, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 p = fma(x3, float4(decode_fp8x4_h_raw(q.w)),
               fma(x2, float4(decode_fp8x4_h_raw(q.z)),
               fma(x1, float4(decode_fp8x4_h_raw(q.y)),
                   x0 * float4(decode_fp8x4_h_raw(q.x)))));
    return (p.x + p.y) + (p.z + p.w);
}

static inline void decode_nvfp4_32_to_bf4(uint4 q, ushort sb, float s2_x22, threadgroup bfloat4* dst) {
    float sc0 = decode_fp8_scaled(uchar(sb & 255u)) * s2_x22;
    float sc1 = decode_fp8_scaled(uchar(sb >> 8)) * s2_x22;
    dst[0] = bfloat4(float4(decode_e2m1x4_h_raw(q.x & 0xFFFFu)) * sc0);
    dst[1] = bfloat4(float4(decode_e2m1x4_h_raw(q.x >> 16)) * sc0);
    dst[2] = bfloat4(float4(decode_e2m1x4_h_raw(q.y & 0xFFFFu)) * sc0);
    dst[3] = bfloat4(float4(decode_e2m1x4_h_raw(q.y >> 16)) * sc0);
    dst[4] = bfloat4(float4(decode_e2m1x4_h_raw(q.z & 0xFFFFu)) * sc1);
    dst[5] = bfloat4(float4(decode_e2m1x4_h_raw(q.z >> 16)) * sc1);
    dst[6] = bfloat4(float4(decode_e2m1x4_h_raw(q.w & 0xFFFFu)) * sc1);
    dst[7] = bfloat4(float4(decode_e2m1x4_h_raw(q.w >> 16)) * sc1);
}

struct Fp8G32LinearParams {
    int M;
    int N;
    int K;
    float beta;
};

struct Nvfp4LinearParams {
    int M;
    int N;
    int K;
    float scale2;
};

/* Unified Small-N Split-K W8A16 (FP8 G32, 8-SG/256T) & W4A16 (NVFP4, 8-SG/256T) GEMM (TM=1..8, 0-ULP!).
 * Uses half4 weights (half the register file -> full occupancy at TM=8!) and 256 threads/TG (2x parallelism for small N!). */
template <bool IS_FP4, int TM, bool F32_OUT>
static inline void linear_small_n_tm_impl(
    device const bfloat* A,
    device const uchar* Bw,
    device const half* Bsf_h,
    device const uchar* Bsf_u,
    device bfloat* D_bf16,
    device float* D_f32,
    int N, int K, float beta, float scale2,
    threadgroup float (*sg)[TM],
    uint tgid, uint tid, uint simd_lane, uint simd_id)
{
    int n = int(tgid);
    if (n >= N) return;
    int nblk16 = K >> 4;
    constexpr int kThreads = 256;
    device const uint2* wr4 = IS_FP4 ? (device const uint2*)(Bw + ulong(n) * ulong(K >> 1)) : nullptr;
    device const uchar* sr4 = IS_FP4 ? (Bsf_u + ulong(n) * ulong(nblk16)) : nullptr;
    device const uint4* wr8 = IS_FP4 ? nullptr : (device const uint4*)(Bw + ulong(n) * ulong(K));
    device const half*  sr8 = IS_FP4 ? nullptr : (Bsf_h + ulong(n) * ulong(K >> 5));
    float s2_x22 = scale2 * 4194304.0f;

    float c[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) c[m] = 0.0f;

    for (int blk = int(tid); blk < nblk16; blk += kThreads) {
        float sc;
        half4 w0, w1, w2, w3;
        if (IS_FP4) {
            sc = decode_fp8_scaled(sr4[blk]) * s2_x22;
            decode_e2m1_16_h4(wr4[blk], w0, w1, w2, w3);
        } else {
            sc = float(sr8[blk >> 1]);
            uint4 q = wr8[blk];
            w0 = decode_fp8x4_h_raw(q.x); w1 = decode_fp8x4_h_raw(q.y);
            w2 = decode_fp8x4_h_raw(q.z); w3 = decode_fp8x4_h_raw(q.w);
        }
        int abase = blk << 2;
        #pragma clang loop unroll(full)
        for (int m = 0; m < TM; ++m) {
            device const bfloat4* am = (device const bfloat4*)(A + ulong(m) * ulong(K));
            float4 p0 = fma(float4(am[abase + 3]), float4(w3),
                        fma(float4(am[abase + 2]), float4(w2),
                        fma(float4(am[abase + 1]), float4(w1),
                            float4(am[abase + 0]) * float4(w0))));
            c[m] = fma((p0.x + p0.y) + (p0.z + p0.w), sc, c[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        float s = simd_sum(c[m]);
        if (simd_lane == 0u) sg[simd_id][m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma clang loop unroll(full)
        for (int m = 0; m < TM; ++m) {
            float v = ((sg[0][m] + sg[1][m]) + (sg[2][m] + sg[3][m])) +
                      ((sg[4][m] + sg[5][m]) + (sg[6][m] + sg[7][m]));
            ulong idx = ulong(m) * ulong(N) + ulong(n);
            if (F32_OUT) D_f32[idx] = v;
            else {
                if (!IS_FP4 && beta != 0.0f) v += beta * float(D_bf16[idx]);
                D_bf16[idx] = bfloat(v);
            }
        }
    }
}

/* Unified Zero-Barrier 8-row/TG (2 rows/SG, 2x A reuse, 8-elem half-block -> 16 weight floats!) W8A16 & W4A16 GEMM (M=1..8, 0-ULP!). */
template <bool IS_FP4, int TM, bool F32_OUT>
static inline void linear_tm_impl(
    device const bfloat* A,
    device const uchar* Bw,
    device const half* Bsf_h,
    device const uchar* Bsf_u,
    device bfloat* D_bf16,
    device float* D_f32,
    int N, int K, float beta, float scale2,
    uint tgid, uint simd_lane, uint simd_id)
{
    int n0 = int((tgid * 4u + simd_id) * 2u);
    if (n0 >= N) return;
    bool has1 = (n0 + 1 < N);
    int nblk16 = K >> 4;
    float s2_x22 = scale2 * 4194304.0f;

    device const uint2* wr4_0 = IS_FP4 ? (device const uint2*)(Bw + ulong(n0) * ulong(K >> 1)) : nullptr;
    device const uchar* sr4_0 = IS_FP4 ? (Bsf_u + ulong(n0) * ulong(nblk16)) : nullptr;
    device const uint2* wr4_1 = (IS_FP4 && has1) ? (device const uint2*)(Bw + ulong(n0 + 1) * ulong(K >> 1)) : wr4_0;
    device const uchar* sr4_1 = (IS_FP4 && has1) ? (Bsf_u + ulong(n0 + 1) * ulong(nblk16)) : sr4_0;

    device const uint4* wr8_0 = IS_FP4 ? nullptr : (device const uint4*)(Bw + ulong(n0) * ulong(K));
    device const half*  sr8_0 = IS_FP4 ? nullptr : (Bsf_h + ulong(n0) * ulong(K >> 5));
    device const uint4* wr8_1 = (!IS_FP4 && has1) ? (device const uint4*)(Bw + ulong(n0 + 1) * ulong(K)) : wr8_0;
    device const half*  sr8_1 = (!IS_FP4 && has1) ? (Bsf_h + ulong(n0 + 1) * ulong(K >> 5)) : sr8_0;

    float c0[TM], c1[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) { c0[m] = 0.0f; c1[m] = 0.0f; }

    for (int blk = int(simd_lane); blk < nblk16; blk += 32) {
        float sc0, sc1;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        if (IS_FP4) {
            sc0 = decode_fp8_scaled(sr4_0[blk]) * s2_x22;
            sc1 = decode_fp8_scaled(sr4_1[blk]) * s2_x22;
            decode_e2m1_16_h4(wr4_0[blk], w00, w01, w02, w03);
            decode_e2m1_16_h4(wr4_1[blk], w10, w11, w12, w13);
        } else {
            sc0 = float(sr8_0[blk >> 1]);
            sc1 = float(sr8_1[blk >> 1]);
            uint4 q0 = wr8_0[blk], q1 = wr8_1[blk];
            w00 = decode_fp8x4_h_raw(q0.x); w01 = decode_fp8x4_h_raw(q0.y);
            w02 = decode_fp8x4_h_raw(q0.z); w03 = decode_fp8x4_h_raw(q0.w);
            w10 = decode_fp8x4_h_raw(q1.x); w11 = decode_fp8x4_h_raw(q1.y);
            w12 = decode_fp8x4_h_raw(q1.z); w13 = decode_fp8x4_h_raw(q1.w);
        }
        int abase = blk << 2;
        #pragma clang loop unroll(full)
        for (int m = 0; m < TM; ++m) {
            device const bfloat4* am = (device const bfloat4*)(A + ulong(m) * ulong(K));
            float4 a = float4(am[abase + 0]); float4 p0 = a * float4(w00), p1 = a * float4(w10);
            a = float4(am[abase + 1]); p0 = fma(a, float4(w01), p0); p1 = fma(a, float4(w11), p1);
            a = float4(am[abase + 2]); p0 = fma(a, float4(w02), p0); p1 = fma(a, float4(w12), p1);
            a = float4(am[abase + 3]); p0 = fma(a, float4(w03), p0); p1 = fma(a, float4(w13), p1);
            c0[m] = fma((p0.x + p0.y) + (p0.z + p0.w), sc0, c0[m]);
            c1[m] = fma((p1.x + p1.y) + (p1.z + p1.w), sc1, c1[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        float s0 = simd_sum(c0[m]), s1 = has1 ? simd_sum(c1[m]) : 0.0f;
        if (simd_lane == 0u) {
            ulong idx0 = ulong(m) * ulong(N) + ulong(n0);
            if (F32_OUT) {
                D_f32[idx0] = s0;
                if (has1) D_f32[idx0 + 1u] = s1;
            } else {
                float v0 = s0;
                if (!IS_FP4 && beta != 0.0f) v0 += beta * float(D_bf16[idx0]);
                D_bf16[idx0] = bfloat(v0);
                if (has1) {
                    float v1 = s1;
                    if (!IS_FP4 && beta != 0.0f) v1 += beta * float(D_bf16[idx0 + 1u]);
                    D_bf16[idx0 + 1u] = bfloat(v1);
                }
            }
        }
    }
}

#define DEFINE_FP8_G32_TM(TM)                                                                                  \
kernel void fp8_g32_small_n_m##TM##_bf16_k(                                                                    \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const half* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],                                      \
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                  \
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                         \
    threadgroup float sg[8][TM];                                                                               \
    linear_small_n_tm_impl<false, TM, false>(A, Bw, Bsf, nullptr, D, nullptr, p.N, p.K, p.beta, 0.0f, sg, tgid, tid, simd_lane, simd_id); \
}                                                                                                              \
kernel void fp8_g32_small_n_m##TM##_f32out_k(                                                                  \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const half* Bsf [[buffer(2)]], device float* D [[buffer(3)]],                                       \
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                  \
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                         \
    threadgroup float sg[8][TM];                                                                               \
    linear_small_n_tm_impl<false, TM, true>(A, Bw, Bsf, nullptr, nullptr, D, p.N, p.K, 0.0f, 0.0f, sg, tgid, tid, simd_lane, simd_id); \
}                                                                                                              \
kernel void fp8_g32_m##TM##_bf16_k(                                                                            \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const half* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],                                      \
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                  \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    linear_tm_impl<false, TM, false>(A, Bw, Bsf, nullptr, D, nullptr, p.N, p.K, p.beta, 0.0f, tgid, simd_lane, simd_id); \
}                                                                                                              \
kernel void fp8_g32_m##TM##_f32out_k(                                                                          \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const half* Bsf [[buffer(2)]], device float* D [[buffer(3)]],                                       \
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                  \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    linear_tm_impl<false, TM, true>(A, Bw, Bsf, nullptr, nullptr, D, p.N, p.K, 0.0f, 0.0f, tgid, simd_lane, simd_id); \
}

DEFINE_FP8_G32_TM(1) DEFINE_FP8_G32_TM(2) DEFINE_FP8_G32_TM(3) DEFINE_FP8_G32_TM(4)
DEFINE_FP8_G32_TM(5) DEFINE_FP8_G32_TM(6) DEFINE_FP8_G32_TM(7) DEFINE_FP8_G32_TM(8)
#undef DEFINE_FP8_G32_TM

/* Lean 1-Row/SG NVFP4 W4A16 GEMV/Small-M GEMM (uint4 32-elem coalesced loads, decode-once half4, 0-ULP M=1..8!). */
template <int TM, bool F32_OUT>
static inline void nvfp4_1row_tm_impl(
    device const bfloat* A,
    device const uchar* Bw,
    device const uchar* Bsf_u,
    device bfloat* D_bf16,
    device float* D_f32,
    int N, int K, float scale2,
    uint tgid, uint simd_lane, uint simd_id)
{
    int n = int(tgid * 4u + simd_id);
    if (n >= N) return;
    int nblk16 = K >> 4;
    float s2_x22 = scale2 * 4194304.0f;
    device const bfloat4* A4 = (device const bfloat4*)A;
    ulong s4 = ulong(K >> 2);
    float c[TM];
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) c[m] = 0.0f;

    if ((K & 31) == 0) {
        int nblk32 = K >> 5;
        device const uint4* wr = (device const uint4*)(Bw + ulong(n) * ulong(K >> 1));
        device const ushort* sr = (device const ushort*)(Bsf_u + ulong(n) * ulong(nblk16));
        for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
            uint4 q = wr[b32];
            ushort sb = sr[b32];
            float sc0 = decode_fp8_scaled(uchar(sb & 255u)) * s2_x22;
            float sc1 = decode_fp8_scaled(uchar(sb >> 8)) * s2_x22;
            int ab = b32 << 3;
            {
                half4 w0, w1, w2, w3;
                decode_e2m1_16_h4(uint2(q.x, q.y), w0, w1, w2, w3);
                float4 f0 = float4(w0), f1 = float4(w1), f2 = float4(w2), f3 = float4(w3);
                #pragma clang loop unroll(full)
                for (int m = 0; m < TM; ++m) {
                    ulong idx = ulong(m) * s4 + ulong(ab);
                    float4 p = fma(float4(A4[idx + 3u]), f3,
                               fma(float4(A4[idx + 2u]), f2,
                               fma(float4(A4[idx + 1u]), f1,
                                   float4(A4[idx + 0u]) * f0)));
                    c[m] = fma((p.x + p.y) + (p.z + p.w), sc0, c[m]);
                }
            }
            {
                half4 w0, w1, w2, w3;
                decode_e2m1_16_h4(uint2(q.z, q.w), w0, w1, w2, w3);
                float4 f0 = float4(w0), f1 = float4(w1), f2 = float4(w2), f3 = float4(w3);
                #pragma clang loop unroll(full)
                for (int m = 0; m < TM; ++m) {
                    ulong idx = ulong(m) * s4 + ulong(ab + 4);
                    float4 p = fma(float4(A4[idx + 3u]), f3,
                               fma(float4(A4[idx + 2u]), f2,
                               fma(float4(A4[idx + 1u]), f1,
                                   float4(A4[idx + 0u]) * f0)));
                    c[m] = fma((p.x + p.y) + (p.z + p.w), sc1, c[m]);
                }
            }
        }
    } else {
        device const uint2* wr = (device const uint2*)(Bw + ulong(n) * ulong(K >> 1));
        device const uchar* sr = Bsf_u + ulong(n) * ulong(nblk16);
        for (int blk = int(simd_lane); blk < nblk16; blk += 32) {
            float sc = decode_fp8_scaled(sr[blk]) * s2_x22;
            half4 w0, w1, w2, w3;
            decode_e2m1_16_h4(wr[blk], w0, w1, w2, w3);
            int ab = blk << 2;
            #pragma clang loop unroll(full)
            for (int m = 0; m < TM; ++m) {
                ulong idx = ulong(m) * s4 + ulong(ab);
                float4 p = fma(float4(A4[idx + 3u]), float4(w3),
                           fma(float4(A4[idx + 2u]), float4(w2),
                           fma(float4(A4[idx + 1u]), float4(w1),
                               float4(A4[idx + 0u]) * float4(w0))));
                c[m] = fma((p.x + p.y) + (p.z + p.w), sc, c[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int m = 0; m < TM; ++m) {
        float s = simd_sum(c[m]);
        if (simd_lane == 0u) {
            ulong idx = ulong(m) * ulong(N) + ulong(n);
            if (F32_OUT) D_f32[idx] = s;
            else D_bf16[idx] = bfloat(s);
        }
    }
}

#define DEFINE_NVFP4_TM(TM)                                                                                    \
kernel void nvfp4_small_n_m##TM##_bf16_k(                                                                      \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],                                     \
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                   \
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                         \
    threadgroup float sg[8][TM];                                                                               \
    linear_small_n_tm_impl<true, TM, false>(A, Bw, nullptr, Bsf, D, nullptr, p.N, p.K, 0.0f, p.scale2, sg, tgid, tid, simd_lane, simd_id); \
}                                                                                                              \
kernel void nvfp4_small_n_m##TM##_f32out_k(                                                                    \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],                                      \
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                   \
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],                    \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                         \
    threadgroup float sg[8][TM];                                                                               \
    linear_small_n_tm_impl<true, TM, true>(A, Bw, nullptr, Bsf, nullptr, D, p.N, p.K, 0.0f, p.scale2, sg, tgid, tid, simd_lane, simd_id); \
}                                                                                                              \
kernel void nvfp4_m##TM##_bf16_k(                                                                              \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],                                     \
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                   \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    nvfp4_1row_tm_impl<TM, false>(A, Bw, Bsf, D, nullptr, p.N, p.K, p.scale2, tgid, simd_lane, simd_id);       \
}                                                                                                              \
kernel void nvfp4_m##TM##_f32out_k(                                                                            \
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],                                \
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],                                      \
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],                   \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {           \
    nvfp4_1row_tm_impl<TM, true>(A, Bw, Bsf, nullptr, D, p.N, p.K, p.scale2, tgid, simd_lane, simd_id);        \
}

DEFINE_NVFP4_TM(1) DEFINE_NVFP4_TM(2) DEFINE_NVFP4_TM(3) DEFINE_NVFP4_TM(4)
DEFINE_NVFP4_TM(5) DEFINE_NVFP4_TM(6) DEFINE_NVFP4_TM(7) DEFINE_NVFP4_TM(8)
#undef DEFINE_NVFP4_TM

/* Hardware simdgroup_bfloat8x8 Tiled Group-32 FP8 W8A16 GEMM for Prefill (M > 8). */
template <bool F32_OUT>
static inline void fp8_g32_linear_tiled_impl(
    device const bfloat* A, device const uchar* Bw, device const half* Bsf,
    device bfloat* D_bf16, device float* D_f32, constant Fp8G32LinearParams& p,
    threadgroup bfloat* As, threadgroup bfloat* Bs, threadgroup float* Cs,
    uint2 tgid, uint tid, uint simd_id)
{
    constexpr int TM = 32, TN = 64, TK = 32;
    int m0 = int(tgid.y) * TM, n0 = int(tgid.x) * TN;
    int sg_m = int(simd_id >> 1) * 16, sg_n = int(simd_id & 1u) * 32;
    int nblk32 = p.K >> 5;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;

    int br = int(tid >> 1), bhalf = int(tid & 1u), gn_b = n0 + br, b_kb = bhalf * 16;
    for (int k0 = 0; k0 < p.K; k0 += TK) {
        for (int v = int(tid); v < 256; v += 128) {
            int r = v >> 3, c4 = (v & 7) << 2, gm = m0 + r;
            ((threadgroup bfloat4*)(As + r * TK + c4))[0] = (gm < p.M)
                ? ((device const bfloat4*)(A + ulong(gm) * ulong(p.K) + ulong(k0)))[v & 7]
                : bfloat4(bfloat(0.0f));
        }
        if (gn_b < p.N) {
            float sc = float(Bsf[ulong(gn_b) * ulong(nblk32) + ulong(k0 >> 5)]);
            uint4 q = ((device const uint4*)(Bw + ulong(gn_b) * ulong(p.K) + ulong(k0)))[bhalf];
            float4 w0, w1, w2, w3;
            decode_fp8_16_f4(q, w0, w1, w2, w3);
            store_16_transposed_m(Bs, TN, b_kb, br, w0 * sc, w1 * sc, w2 * sc, w3 * sc);
        } else {
            for (int i = 0; i < 16; ++i) Bs[(b_kb + i) * TN + br] = bfloat(0.0f);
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
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, Cs + (sg_m + 0) * TN + (sg_n + 0), TN);  simdgroup_store(c01, Cs + (sg_m + 0) * TN + (sg_n + 8), TN);
    simdgroup_store(c02, Cs + (sg_m + 0) * TN + (sg_n + 16), TN); simdgroup_store(c03, Cs + (sg_m + 0) * TN + (sg_n + 24), TN);
    simdgroup_store(c10, Cs + (sg_m + 8) * TN + (sg_n + 0), TN);  simdgroup_store(c11, Cs + (sg_m + 8) * TN + (sg_n + 8), TN);
    simdgroup_store(c12, Cs + (sg_m + 8) * TN + (sg_n + 16), TN); simdgroup_store(c13, Cs + (sg_m + 8) * TN + (sg_n + 24), TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 2048; idx += 128) {
        int gm = m0 + (idx >> 6), gn = n0 + (idx & 63);
        if (gm < p.M && gn < p.N) {
            ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
            if (F32_OUT) D_f32[oidx] = Cs[idx];
            else {
                float v = Cs[idx];
                if (p.beta != 0.0f) v += p.beta * float(D_bf16[oidx]);
                D_bf16[oidx] = bfloat(v);
            }
        }
    }
}

kernel void fp8_g32_tiled_bf16_k(
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const half* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Fp8G32LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat As[32 * 32], Bs[32 * 64]; threadgroup float Cs[32 * 64];
    fp8_g32_linear_tiled_impl<false>(A, Bw, Bsf, D, nullptr, p, As, Bs, Cs, tgid, tid, simd_id);
}

kernel void fp8_g32_tiled_f32out_k(
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const half* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Fp8G32LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat As[32 * 32], Bs[32 * 64]; threadgroup float Cs[32 * 64];
    fp8_g32_linear_tiled_impl<true>(A, Bw, Bsf, nullptr, D, p, As, Bs, Cs, tgid, tid, simd_id);
}

/* Hardware simdgroup_bfloat8x8 Tiled NVFP4 W4A16 GEMM for Prefill (M > 8). */
template <bool F32_OUT>
static inline void nvfp4_linear_tiled_impl(
    device const bfloat* A, device const uchar* Bw, device const uchar* Bsf,
    device bfloat* D_bf16, device float* D_f32, constant Nvfp4LinearParams& p,
    threadgroup bfloat* As, threadgroup bfloat* Bs, threadgroup float* Cs,
    uint2 tgid, uint tid, uint simd_id)
{
    constexpr int TM = 32, TN = 32, TK = 32;
    int m0 = int(tgid.y) * TM, n0 = int(tgid.x) * TN;
    int sg_m = int(simd_id >> 1) * 16, sg_n = int(simd_id & 1u) * 16;
    ulong w_stride = ulong(p.K >> 1), s_stride = ulong(p.K >> 4);
    float s2_x22 = p.scale2 * 4194304.0f;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;

    for (int k0 = 0; k0 < p.K; k0 += TK) {
        for (int idx = int(tid); idx < 1024; idx += 128) {
            int gm = m0 + (idx >> 5), gk = k0 + (idx & 31);
            As[idx] = (gm < p.M && gk < p.K) ? A[ulong(gm) * ulong(p.K) + ulong(gk)] : bfloat(0.0f);
        }
        if (tid < 64u) {
            int r = int(tid >> 1), wb = int(tid & 1u), gn = n0 + r, kb = wb * 16;
            if (gn < p.N) {
                int blk = (k0 >> 4) + wb;
                float sc = decode_fp8_scaled(Bsf[ulong(gn) * s_stride + ulong(blk)]) * s2_x22;
                uint2 q = ((device const uint2*)(Bw + ulong(gn) * w_stride))[blk];
                float4 w0, w1, w2, w3;
                decode_e2m1_16_f4(q, w0, w1, w2, w3);
                store_16_transposed_m(Bs, TN, kb, r, w0 * sc, w1 * sc, w2 * sc, w3 * sc);
            } else {
                for (int i = 0; i < 16; ++i) Bs[(kb + i) * TN + r] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * TK + kk, TK);
            simdgroup_load(a1, As + (sg_m + 8) * TK + kk, TK);
            simdgroup_load(b0, Bs + kk * TN + (sg_n + 0), TN);
            simdgroup_load(b1, Bs + kk * TN + (sg_n + 8), TN);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, Cs + (sg_m + 0) * TN + (sg_n + 0), TN); simdgroup_store(c01, Cs + (sg_m + 0) * TN + (sg_n + 8), TN);
    simdgroup_store(c10, Cs + (sg_m + 8) * TN + (sg_n + 0), TN); simdgroup_store(c11, Cs + (sg_m + 8) * TN + (sg_n + 8), TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 1024; idx += 128) {
        int gm = m0 + (idx >> 5), gn = n0 + (idx & 31);
        if (gm < p.M && gn < p.N) {
            ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn);
            if (F32_OUT) D_f32[oidx] = Cs[idx];
            else D_bf16[oidx] = bfloat(Cs[idx]);
        }
    }
}

kernel void nvfp4_tiled_bf16_k(
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat As[32 * 32], Bs[32 * 32]; threadgroup float Cs[32 * 32];
    nvfp4_linear_tiled_impl<false>(A, Bw, Bsf, D, nullptr, p, As, Bs, Cs, tgid, tid, simd_id);
}

kernel void nvfp4_tiled_f32out_k(
    device const bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat As[32 * 32], Bs[32 * 32]; threadgroup float Cs[32 * 32];
    nvfp4_linear_tiled_impl<true>(A, Bw, Bsf, nullptr, D, p, As, Bs, Cs, tgid, tid, simd_id);
}

#if LOOM_HAS_MPP_MATMUL2D
/* Unified Metal 4 Neural Accelerator Prefill GEMM for Group-32 FP8 (regular & Split-K) and NVFP4! */
template <bool IS_FP4, int TM, int TN, bool F32_OUT, bool IS_SPLIT_K>
static inline void linear_mpp_impl(
    device bfloat* A, device const uchar* Bw,
    device const half* Bsf_h, device const uchar* Bsf_u,
    device bfloat* D_bf16, device float* D_f32,
    threadgroup bfloat* Bs,
    int M, int N, int K, float beta, float scale2, int split_k,
    uint3 tgid, uint tid)
{
    constexpr int TK = 32;
    int m0 = int(tgid.y) * TM, n0 = int(tgid.x) * TN, sk = IS_SPLIT_K ? int(tgid.z) : 0;
    if (IS_SPLIT_K && (m0 >= M || n0 >= N || sk >= split_k)) return;
    int k_chunk = IS_SPLIT_K ? ((((K + split_k - 1) / split_k) + TK - 1) & ~(TK - 1)) : K;
    int k_start = IS_SPLIT_K ? (sk * k_chunk) : 0;
    int k_end   = IS_SPLIT_K ? min(k_start + k_chunk, K) : K;
    float s2_x22 = scale2 * 4194304.0f;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tBs = tensor<threadgroup bfloat, extents<int, TK, TN>, tensor_inline>(Bs, extents<int, TK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto mA0 = tA.slice(0, m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tBs), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    int br = int(tid), gn = n0 + br;
    device const uint4* b_row = (gn < N) ? (device const uint4*)(Bw + ulong(gn) * ulong(IS_FP4 ? (K >> 1) : K)) : nullptr;
    device const half*  sf_h  = (!IS_FP4 && gn < N) ? (Bsf_h + ulong(gn) * ulong(K >> 5)) : nullptr;
    device const ushort* sf_u = (IS_FP4 && gn < N) ? (device const ushort*)(Bsf_u + ulong(gn) * ulong(K >> 4)) : nullptr;
    threadgroup bfloat4* bs_row = (threadgroup bfloat4*)(Bs + br * TK);

    for (int k0 = k_start; k0 < k_end; k0 += TK) {
        if (b_row != nullptr) {
            int g = k0 >> 5;
            if (IS_FP4) decode_nvfp4_32_to_bf4(b_row[g], sf_u[g], s2_x22, bs_row);
            else        decode_fp8_32_to_bf4(b_row[g * 2], b_row[g * 2 + 1], float(sf_h[g]), bs_row);
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) bs_row[j] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k0, m0);
        op.run(sA, tBs, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong sbase = IS_SPLIT_K ? (ulong(sk) * ulong(M) * ulong(N)) : 0ul;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gm = m0 + idx[1], gn_o = n0 + idx[0];
            if (gm < M && gn_o < N) {
                ulong oidx = sbase + ulong(gm) * ulong(N) + ulong(gn_o);
                if (F32_OUT || IS_SPLIT_K) D_f32[oidx] = cT[i];
                else {
                    float v = cT[i];
                    if (!IS_FP4 && beta != 0.0f) v += beta * float(D_bf16[oidx]);
                    D_bf16[oidx] = bfloat(v);
                }
            }
        }
    }
}

kernel void fp8_g32_mpp_64x64_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const half* Bsf [[buffer(2)]],
    device bfloat* D [[buffer(3)]], constant Fp8G32LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<false, 64, 64, false, false>(A, Bw, Bsf, nullptr, D, nullptr, Bs, p.M, p.N, p.K, p.beta, 0.0f, 1, uint3(tgid, 0u), tid);
}
kernel void fp8_g32_mpp_64x64_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const half* Bsf [[buffer(2)]],
    device float* D [[buffer(3)]], constant Fp8G32LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<false, 64, 64, true, false>(A, Bw, Bsf, nullptr, nullptr, D, Bs, p.M, p.N, p.K, 0.0f, 0.0f, 1, uint3(tgid, 0u), tid);
}
kernel void fp8_g32_mpp_32x64_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const half* Bsf [[buffer(2)]],
    device bfloat* D [[buffer(3)]], constant Fp8G32LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<false, 32, 64, false, false>(A, Bw, Bsf, nullptr, D, nullptr, Bs, p.M, p.N, p.K, p.beta, 0.0f, 1, uint3(tgid, 0u), tid);
}
kernel void fp8_g32_mpp_32x64_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const half* Bsf [[buffer(2)]],
    device float* D [[buffer(3)]], constant Fp8G32LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<false, 32, 64, true, false>(A, Bw, Bsf, nullptr, nullptr, D, Bs, p.M, p.N, p.K, 0.0f, 0.0f, 1, uint3(tgid, 0u), tid);
}
kernel void fp8_g32_mpp_sk_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const half* Bsf [[buffer(2)]],
    device float* partial [[buffer(3)]], constant GemmSplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<false, 32, 64, true, true>(A, Bw, Bsf, nullptr, nullptr, partial, Bs, p.M, p.N, p.K, 0.0f, 0.0f, p.split_k, tgid, tid);
}
kernel void nvfp4_mpp_64x64_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const uchar* Bsf [[buffer(2)]],
    device bfloat* D [[buffer(3)]], constant Nvfp4LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<true, 64, 64, false, false>(A, Bw, nullptr, Bsf, D, nullptr, Bs, p.M, p.N, p.K, 0.0f, p.scale2, 1, uint3(tgid, 0u), tid);
}
kernel void nvfp4_mpp_64x64_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]], device const uchar* Bsf [[buffer(2)]],
    device float* D [[buffer(3)]], constant Nvfp4LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat Bs[64 * 32];
    linear_mpp_impl<true, 64, 64, true, false>(A, Bw, nullptr, Bsf, nullptr, D, Bs, p.M, p.N, p.K, 0.0f, p.scale2, 1, uint3(tgid, 0u), tid);
}

/* Direct-A Half-Bs Metal 4 Neural Accelerator FP8-G32 Linear for M=1..8 (TN=16, TK=128, 2 SGs, 0-ULP M-invariant!).
 * 64 threads load 16 rows x 4 groups of 32 FP8 bytes = 64 groups (1 group/thread, 4 KiB TG SRAM -> 2x occupancy!)
 * directly into threadgroup half Bs[16*128] and run matmul2d(8, 16, 128) on Metal 4 tensor ops. */
template <bool F32_OUT>
static inline void fp8_g32_mpp_h_8x16x128_impl(
    device bfloat* A, device const uchar* Bw, device const half* Bsf,
    device bfloat* D_bf16, device float* D_f32, threadgroup half* Bs,
    constant Fp8G32LinearParams& p, uint tgid, uint tid)
{
    constexpr int TN = 16, TK = 128;
    int n0 = int(tgid) * TN, nblk32 = p.K >> 5;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto tBs = tensor<threadgroup half, extents<int, TK, TN>, tensor_inline>(Bs, extents<int, TK, TN>());
    constexpr auto desc = matmul2d_descriptor(8, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA0 = tA.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tBs), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    int r = int(tid >> 2), g = int(tid & 3u), gn = n0 + r;
    threadgroup half4* dst = (threadgroup half4*)(Bs + r * TK) + g * 8;
    device const uchar* brow = (gn < p.N) ? (Bw + ulong(gn) * ulong(p.K)) : nullptr;
    device const half*  srow = (gn < p.N) ? (Bsf + ulong(gn) * ulong(nblk32)) : nullptr;

    for (int k0 = 0; k0 < p.K; k0 += TK) {
        if (brow != nullptr) {
            int grp = (k0 >> 5) + g;
            half sc = srow[grp];
            device const uint4* bq = (device const uint4*)(brow + ulong(k0)) + g * 2;
            uint4 q0 = bq[0], q1 = bq[1];
            dst[0] = decode_fp8x4_h_raw(q0.x) * sc;
            dst[1] = decode_fp8x4_h_raw(q0.y) * sc;
            dst[2] = decode_fp8x4_h_raw(q0.z) * sc;
            dst[3] = decode_fp8x4_h_raw(q0.w) * sc;
            dst[4] = decode_fp8x4_h_raw(q1.x) * sc;
            dst[5] = decode_fp8x4_h_raw(q1.y) * sc;
            dst[6] = decode_fp8x4_h_raw(q1.z) * sc;
            dst[7] = decode_fp8x4_h_raw(q1.w) * sc;
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k0, 0);
        op.run(sA, tBs, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gm = idx[1], gn_o = n0 + idx[0];
            if (gm < p.M && gn_o < p.N) {
                ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn_o);
                if (F32_OUT) D_f32[oidx] = cT[i];
                else {
                    float v = cT[i];
                    if (p.beta != 0.0f) v += p.beta * float(D_bf16[oidx]);
                    D_bf16[oidx] = bfloat(v);
                }
            }
        }
    }
}

kernel void fp8_g32_mpp_h_8x16x128_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const half* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    fp8_g32_mpp_h_8x16x128_impl<false>(A, Bw, Bsf, D, nullptr, Bs, p, tgid, tid);
}

kernel void fp8_g32_mpp_h_8x16x128_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const half* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Fp8G32LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    fp8_g32_mpp_h_8x16x128_impl<true>(A, Bw, Bsf, nullptr, D, Bs, p, tgid, tid);
}

/* Vectorized Direct-A Half-Bs Metal 4 Neural Accelerator NVFP4 Linear (0-ULP exact half Bs!):
 * Uses exact 2^-8 * E2M1 * E4M3 half dequantization (decode_fp8_h_x64 * decode_e2m1_16_h4)
 * with scale2 * 256.0f folded once at epilogue. Requires TN * (TK / 32) == kSGs * 32. */
template <int TM, int TN, int TK, int kSGs, bool F32_OUT>
static inline void nvfp4_mpp_h_tile_impl(
    device bfloat* A, device const uchar* Bw, device const uchar* Bsf,
    device bfloat* D_bf16, device float* D_f32, threadgroup half* Bs,
    constant Nvfp4LinearParams& p, uint2 tgid, uint tid)
{
    int m0 = int(tgid.y) * TM;
    int n0 = int(tgid.x) * TN;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto tBs = tensor<threadgroup half, extents<int, TK, TN>, tensor_inline>(Bs, extents<int, TK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<kSGs>> op;
    auto sA0 = tA.slice(0, m0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tBs), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr int kGroupsPerRow = TK >> 5;
    int r = int(tid) / kGroupsPerRow;
    int g = int(tid) - r * kGroupsPerRow;
    int gn = n0 + r;
    threadgroup half4* dst = (threadgroup half4*)(Bs + r * TK) + g * 8;
    device const uint4* brow = (gn < p.N) ? (device const uint4*)(Bw + ulong(gn) * ulong(p.K >> 1)) : nullptr;
    device const ushort* srow = (gn < p.N) ? (device const ushort*)(Bsf + ulong(gn) * ulong(p.K >> 4)) : nullptr;

    for (int k0 = 0; k0 < p.K; k0 += TK) {
        if (brow != nullptr) {
            int grp = (k0 >> 5) + g;
            ushort sb = srow[grp];
            half sc0 = decode_fp8_h_x64(uchar(sb & 255u));
            half sc1 = decode_fp8_h_x64(uchar(sb >> 8));
            uint4 q = brow[grp];
            half4 w0, w1, w2, w3;
            decode_e2m1_16_h4(uint2(q.x, q.y), w0, w1, w2, w3);
            dst[0] = w0 * sc0;
            dst[1] = w1 * sc0;
            dst[2] = w2 * sc0;
            dst[3] = w3 * sc0;
            decode_e2m1_16_h4(uint2(q.z, q.w), w0, w1, w2, w3);
            dst[4] = w0 * sc1;
            dst[5] = w1 * sc1;
            dst[6] = w2 * sc1;
            dst[7] = w3 * sc1;
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k0, m0);
        op.run(sA, tBs, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s2_x256 = p.scale2 * 256.0f;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gm = m0 + idx[1], gn_o = n0 + idx[0];
            if (gm < p.M && gn_o < p.N) {
                float v = cT[i] * s2_x256;
                ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn_o);
                if (F32_OUT) D_f32[oidx] = v;
                else D_bf16[oidx] = bfloat(v);
            }
        }
    }
}

kernel void nvfp4_mpp_h_8x16x128_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    nvfp4_mpp_h_tile_impl<8, 16, 128, 2, false>(A, Bw, Bsf, D, nullptr, Bs, p, uint2(tgid, 0u), tid);
}

kernel void nvfp4_mpp_h_8x16x128_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    nvfp4_mpp_h_tile_impl<8, 16, 128, 2, true>(A, Bw, Bsf, nullptr, D, Bs, p, uint2(tgid, 0u), tid);
}

kernel void nvfp4_mpp_h_16x16x128_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    nvfp4_mpp_h_tile_impl<16, 16, 128, 2, false>(A, Bw, Bsf, D, nullptr, Bs, p, tgid, tid);
}

kernel void nvfp4_mpp_h_16x16x128_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[16 * 128];
    nvfp4_mpp_h_tile_impl<16, 16, 128, 2, true>(A, Bw, Bsf, nullptr, D, Bs, p, tgid, tid);
}

kernel void nvfp4_mpp_h_16x32x128_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[32 * 128];
    nvfp4_mpp_h_tile_impl<16, 32, 128, 4, false>(A, Bw, Bsf, D, nullptr, Bs, p, tgid, tid);
}

kernel void nvfp4_mpp_h_16x32x128_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[32 * 128];
    nvfp4_mpp_h_tile_impl<16, 32, 128, 4, true>(A, Bw, Bsf, nullptr, D, Bs, p, tgid, tid);
}

kernel void nvfp4_mpp_h_32x64x64_bf16_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device bfloat* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    nvfp4_mpp_h_tile_impl<32, 64, 64, 4, false>(A, Bw, Bsf, D, nullptr, Bs, p, tgid, tid);
}

kernel void nvfp4_mpp_h_32x64x64_f32out_k(
    device bfloat* A [[buffer(0)]], device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]], device float* D [[buffer(3)]],
    constant Nvfp4LinearParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Bs[64 * 64];
    nvfp4_mpp_h_tile_impl<32, 64, 64, 4, true>(A, Bw, Bsf, nullptr, D, Bs, p, tgid, tid);
}
#endif

/* ============================================================================
 * 5a. Slab-Indexed NVFP4 & Native FP8 (B128x128 / G32) Fused Top-K MoE Kernels
 * ============================================================================ */

struct MetalExpertDesc {
    ulong gate_w_off; ulong gate_sf_off; float gate_s2; float pad0;
    ulong up_w_off;   ulong up_sf_off;   float up_s2;   float pad1;
    ulong down_w_off; ulong down_sf_off; float down_s2; float pad2;
};

struct MetalFp8ExpertDesc {
    ulong gate_w_off; ulong gate_sf_off;
    ulong up_w_off;   ulong up_sf_off;
    ulong down_w_off; ulong down_sf_off;
};

struct MoeNvfp4Params    { int T; int top_k; int D; int I; };
struct MoeSplitParams    { int T; int top_k; int D; int I; int phase; };
struct MoeGroupParams    { int T; int top_k; int E; int D; int I; };
struct MoeFp8Params      { int T; int top_k; int D; int I; int bm; int bk; };
struct MoeFp8GroupParams { int T; int top_k; int E; int D; int I; int bm; int bk; };

struct MoeSmallTDedup {
    int num_uniq; int num_cnt1; int num_cnt2; int num_multi;
    int uniq_eid[64];
    int uniq_cnt[64];
    uchar uniq_slots[64 * 8];
    uchar cnt1_u[64];
    uchar cnt2_u[64];
    uchar multi_u[64];
    uint ind_gu_cnt1[4];
    uint ind_dn_cnt1[4];
    uint ind_gu_cnt2[4];
    uint ind_dn_cnt2[4];
    uint ind_gu_multi[4];
    uint ind_dn_multi[4];
};

struct MoeDedupParams {
    int total_slots; int num_experts;
    int gx_gu1; int gx_dn1;
    int gx_gu2; int gx_dn2;
    int gx_gum; int gx_dnm;
};

/* Normalized per-expert descriptor used inside unified FMT templates. */
struct MoeDescNorm {
    ulong gate_w_off, gate_sf_off, up_w_off, up_sf_off, down_w_off, down_sf_off;
    float gate_s2, up_s2, down_s2;
};

static inline MoeDescNorm norm_desc_nvfp4(MetalExpertDesc d) {
    return { d.gate_w_off, d.gate_sf_off, d.up_w_off, d.up_sf_off, d.down_w_off, d.down_sf_off,
             d.gate_s2 * 4194304.0f, d.up_s2 * 4194304.0f, d.down_s2 * 4194304.0f };
}
static inline MoeDescNorm norm_desc_fp8(MetalFp8ExpertDesc d) {
    return { d.gate_w_off, d.gate_sf_off, d.up_w_off, d.up_sf_off, d.down_w_off, d.down_sf_off,
             1.0f, 1.0f, 1.0f };
}

template <bool IsG32F16>
static inline float load_fp8_moe_scale_m(
    device const uchar* slab, ulong sf_off, int row, int k_elem, int K, int bm, int bk)
{
    if (IsG32F16) {
        return float(((device const half*)(slab + sf_off))[ulong(row) * ulong(K >> 5) + ulong(k_elem >> 5)]);
    }
    device const float* sf = (device const float*)(slab + sf_off);
    int scols = (bk == 128) ? ((K + 127) >> 7) : ((K + bk - 1) / bk);
    int sr = (bm == 128) ? (row >> 7) : (row / bm);
    int sc = (bk == 128) ? (k_elem >> 7) : (k_elem / bk);
    return sf[ulong(sr) * ulong(scols) + ulong(sc)] * 256.0f;
}

template <int FMT>
static inline float moe_blk16_scale_m(
    device const uchar* slab, ulong sf_off, int row, int blk, int K, int bm, int bk)
{
    if (FMT == kFmtNvfp4) {
        return decode_fp8_scaled(slab[sf_off + ulong(row) * ulong(K >> 4) + ulong(blk)]);
    }
    if (FMT == kFmtFp8Blk && bm == 128 && bk == 128) {
        int scols128 = (K + 127) >> 7;
        return ((device const float*)(slab + sf_off))[ulong(row >> 7) * ulong(scols128) + ulong(blk >> 3)] * 256.0f;
    }
    return load_fp8_moe_scale_m<FMT == kFmtFp8G32>(slab, sf_off, row, blk << 4, K, bm, bk);
}

/* Unified 1-slot 2-row/SG Gate+Up+SwiGLU core (NVFP4 / FP8-Blk / FP8-G32, 0-spill, 0-ULP!). */
template <int FMT>
static inline void moe_gu_1slot_2rows_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    int tok_idx, ulong mid_base, int n_base, int D, int I, int bm, int bk,
    device bfloat* mid, uint simd_lane)
{
    int nblk = D >> 4;
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (D >> 1) : D);
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(tok_idx) * ulong(D));
    device const uchar* gw0 = slab + d.gate_w_off + ulong(n_base) * w_stride;
    device const uchar* uw0 = slab + d.up_w_off   + ulong(n_base) * w_stride;
    bool has1 = (n_base + 1 < I);
    device const uchar* gw1 = has1 ? (gw0 + w_stride) : gw0;
    device const uchar* uw1 = has1 ? (uw0 + w_stride) : uw0;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (FMT == kFmtNvfp4 && (D & 31) == 0) {
        /* 16-byte coalesced uint4 + 2-byte ushort scale loads (32 elems/iter -> 2x fewer mem ops, 0-ULP M-invariant!). */
        int nblk32 = D >> 5;
        device const uint4* gw0_4 = (device const uint4*)gw0;
        device const uint4* uw0_4 = (device const uint4*)uw0;
        device const uint4* gw1_4 = (device const uint4*)gw1;
        device const uint4* uw1_4 = (device const uint4*)uw1;
        device const ushort* gsf0 = (device const ushort*)(slab + d.gate_sf_off + ulong(n_base) * ulong(nblk));
        device const ushort* usf0 = (device const ushort*)(slab + d.up_sf_off   + ulong(n_base) * ulong(nblk));
        device const ushort* gsf1 = has1 ? (device const ushort*)(slab + d.gate_sf_off + ulong(n_base + 1) * ulong(nblk)) : gsf0;
        device const ushort* usf1 = has1 ? (device const ushort*)(slab + d.up_sf_off   + ulong(n_base + 1) * ulong(nblk)) : usf0;
        for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
            int xb = b32 << 3;
            uint4 gq0 = gw0_4[b32], uq0 = uw0_4[b32];
            ushort gs0 = gsf0[b32], us0 = usf0[b32];
            uint4 gq1 = has1 ? gw1_4[b32] : uint4(0u);
            uint4 uq1 = has1 ? uw1_4[b32] : uint4(0u);
            ushort gs1 = has1 ? gsf1[b32] : ushort(0u);
            ushort us1 = has1 ? usf1[b32] : ushort(0u);
            float4 x0 = float4(xr4[xb + 0]), x1 = float4(xr4[xb + 1]), x2 = float4(xr4[xb + 2]), x3 = float4(xr4[xb + 3]);
            ga0 = fma(dot_e2m1_block16_reg(uint2(gq0.x, gq0.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs0 & 255u)), ga0);
            ua0 = fma(dot_e2m1_block16_reg(uint2(uq0.x, uq0.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(us0 & 255u)), ua0);
            if (has1) {
                ga1 = fma(dot_e2m1_block16_reg(uint2(gq1.x, gq1.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs1 & 255u)), ga1);
                ua1 = fma(dot_e2m1_block16_reg(uint2(uq1.x, uq1.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(us1 & 255u)), ua1);
            }
            float4 x4 = float4(xr4[xb + 4]), x5 = float4(xr4[xb + 5]), x6 = float4(xr4[xb + 6]), x7 = float4(xr4[xb + 7]);
            ga0 = fma(dot_e2m1_block16_reg(uint2(gq0.z, gq0.w), x4, x5, x6, x7), decode_fp8_scaled(uchar(gs0 >> 8)), ga0);
            ua0 = fma(dot_e2m1_block16_reg(uint2(uq0.z, uq0.w), x4, x5, x6, x7), decode_fp8_scaled(uchar(us0 >> 8)), ua0);
            if (has1) {
                ga1 = fma(dot_e2m1_block16_reg(uint2(gq1.z, gq1.w), x4, x5, x6, x7), decode_fp8_scaled(uchar(gs1 >> 8)), ga1);
                ua1 = fma(dot_e2m1_block16_reg(uint2(uq1.z, uq1.w), x4, x5, x6, x7), decode_fp8_scaled(uchar(us1 >> 8)), ua1);
            }
        }
    } else {
    for (int blk = int(simd_lane); blk < nblk; blk += 32) {
        int xb = blk << 2;
        float4 x0 = float4(xr4[xb]), x1 = float4(xr4[xb + 1]), x2 = float4(xr4[xb + 2]), x3 = float4(xr4[xb + 3]);
        float gsc0 = moe_blk16_scale_m<FMT>(slab, d.gate_sf_off, n_base, blk, D, bm, bk);
        float usc0 = moe_blk16_scale_m<FMT>(slab, d.up_sf_off,   n_base, blk, D, bm, bk);
        if (FMT == kFmtNvfp4) {
            ga0 = fma(dot_e2m1_block16_reg(((device const uint2*)gw0)[blk], x0, x1, x2, x3), gsc0, ga0);
            ua0 = fma(dot_e2m1_block16_reg(((device const uint2*)uw0)[blk], x0, x1, x2, x3), usc0, ua0);
        } else {
            ga0 = fma(dot_fp8_block16_reg(((device const uint4*)gw0)[blk], x0, x1, x2, x3), gsc0, ga0);
            ua0 = fma(dot_fp8_block16_reg(((device const uint4*)uw0)[blk], x0, x1, x2, x3), usc0, ua0);
        }
        if (has1) {
            float gsc1 = moe_blk16_scale_m<FMT>(slab, d.gate_sf_off, n_base + 1, blk, D, bm, bk);
            float usc1 = moe_blk16_scale_m<FMT>(slab, d.up_sf_off,   n_base + 1, blk, D, bm, bk);
            if (FMT == kFmtNvfp4) {
                ga1 = fma(dot_e2m1_block16_reg(((device const uint2*)gw1)[blk], x0, x1, x2, x3), gsc1, ga1);
                ua1 = fma(dot_e2m1_block16_reg(((device const uint2*)uw1)[blk], x0, x1, x2, x3), usc1, ua1);
            } else {
                ga1 = fma(dot_fp8_block16_reg(((device const uint4*)gw1)[blk], x0, x1, x2, x3), gsc1, ga1);
                ua1 = fma(dot_fp8_block16_reg(((device const uint4*)uw1)[blk], x0, x1, x2, x3), usc1, ua1);
            }
        }
    }
    }
    float gv0 = simd_sum(ga0) * d.gate_s2, uv0 = simd_sum(ua0) * d.up_s2;
    float gv1 = has1 ? (simd_sum(ga1) * d.gate_s2) : 0.0f;
    float uv1 = has1 ? (simd_sum(ua1) * d.up_s2)   : 0.0f;
    if (simd_lane == 0u) {
        mid[mid_base] = bfloat(silu_f(gv0) * uv0);
        if (has1) mid[mid_base + 1u] = bfloat(silu_f(gv1) * uv1);
    }
}

/* Unified single-row CNT-token projection core (shared by uniq & grouped small-cnt Gate/Up/Down!).
 * Returns raw simd_sum(acc[j]) so callers apply exact 0-ULP M-invariant scaling (e.g. wt * down_s2). */
template <int FMT, int CNT>
static inline void moe_proj_row_cnt_m(
    device const bfloat4* const xr[CNT],
    device const uchar* slab, ulong w_off, ulong sf_off,
    int row, int K, int bm, int bk,
    uint simd_lane, thread float out_v[CNT])
{
    int nblk = K >> 4;
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (K >> 1) : K);
    device const uchar* wr = slab + w_off + ulong(row) * w_stride;
    float acc[CNT];
    #pragma clang loop unroll(full)
    for (int j = 0; j < CNT; ++j) acc[j] = 0.0f;

    for (int blk = int(simd_lane); blk < nblk; blk += 32) {
        float sc = moe_blk16_scale_m<FMT>(slab, sf_off, row, blk, K, bm, bk);
        float4 w0, w1, w2, w3;
        if (FMT == kFmtNvfp4) decode_e2m1_16_f4(((device const uint2*)wr)[blk], w0, w1, w2, w3);
        else                  decode_fp8_16_f4(((device const uint4*)wr)[blk], w0, w1, w2, w3);
        int xb = blk << 2;
        #pragma clang loop unroll(full)
        for (int j = 0; j < CNT; ++j) {
            float4 p4 = fma(float4(xr[j][xb + 3]), w3,
                        fma(float4(xr[j][xb + 2]), w2,
                        fma(float4(xr[j][xb + 1]), w1,
                            float4(xr[j][xb + 0]) * w0)));
            acc[j] = fma((p4.x + p4.y) + (p4.z + p4.w), sc, acc[j]);
        }
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < CNT; ++j) out_v[j] = simd_sum(acc[j]);
}

template <int FMT>
static inline void moe_down_park_2rows_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    ulong slot, float wt, int n_base, int D, int I, int bm, int bk,
    device float* partial_out, uint simd_lane)
{
    device const bfloat4* mr0 = (device const bfloat4*)(mid + slot * ulong(I));
    float w_s2 = wt * d.down_s2;
    ulong pbase = slot * ulong(D) + ulong(n_base);
    int nblk = I >> 4;
    if (nblk == 32) {
        /* Zero-reload single-block fast path for I==512 (exact 0-ULP match with moe_proj_row_cnt_m!). */
        ulong w_stride = ulong((FMT == kFmtNvfp4) ? (I >> 1) : I);
        int blk = int(simd_lane);
        int xb = blk << 2;
        float4 m0 = float4(mr0[xb + 0]), m1 = float4(mr0[xb + 1]), m2 = float4(mr0[xb + 2]), m3 = float4(mr0[xb + 3]);
        for (int r = 0; r < 2; ++r) {
            int row = n_base + r;
            if (row >= D) break;
            float sc = moe_blk16_scale_m<FMT>(slab, d.down_sf_off, row, blk, I, bm, bk);
            device const uchar* wr = slab + d.down_w_off + ulong(row) * w_stride;
            float dot16 = (FMT == kFmtNvfp4)
                ? dot_e2m1_block16_reg(((device const uint2*)wr)[blk], m0, m1, m2, m3)
                : dot_fp8_block16_reg(((device const uint4*)wr)[blk], m0, m1, m2, m3);
            float s = simd_sum(dot16 * sc);
            if (simd_lane == 0u) partial_out[pbase + ulong(r)] = s * w_s2;
        }
        return;
    }
    device const bfloat4* mr[1] = { mr0 };
    for (int r = 0; r < 2; ++r) {
        int row = n_base + r;
        if (row >= D) break;
        float v[1];
        moe_proj_row_cnt_m<FMT, 1>(mr, slab, d.down_w_off, d.down_sf_off, row, I, bm, bk, simd_lane, v);
        if (simd_lane == 0u) partial_out[pbase + ulong(r)] = v[0] * w_s2;
    }
}

/* Fused single-pass Gate+Up+SwiGLU for CNT tokens sharing an expert (half4 weights + streamed float4 a -> 2x lower reg pressure, 0-ULP!). */
template <int FMT, int CNT, bool FROM_PAIRS>
static inline void moe_multi_gu_cnt_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    device const uchar* u_slots, device const uint* d_pairs, int off,
    device bfloat* mid, int top_k, int D, int I, int bm, int bk,
    int n_start, int n_end, uint simd_lane)
{
    ulong slots[CNT];
    device const bfloat4* xr[CNT];
    #pragma clang loop unroll(full)
    for (int j = 0; j < CNT; ++j) {
        ulong t, sl;
        if (FROM_PAIRS) {
            uint pk = d_pairs[off + j];
            t = ulong(pk >> 8);
            sl = t * ulong(top_k) + ulong(pk & 0xFFu);
        } else {
            sl = ulong(u_slots[j]);
            t = sl / ulong(top_k);
        }
        slots[j] = sl;
        xr[j] = (device const bfloat4*)(x + t * ulong(D));
    }
    int nblk = D >> 4;
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (D >> 1) : D);
    for (int row = n_start; row < n_end; ++row) {
        device const uchar* gwr = slab + d.gate_w_off + ulong(row) * w_stride;
        device const uchar* uwr = slab + d.up_w_off   + ulong(row) * w_stride;
        float gacc[CNT], uacc[CNT];
        #pragma clang loop unroll(full)
        for (int j = 0; j < CNT; ++j) { gacc[j] = 0.0f; uacc[j] = 0.0f; }

        if (FMT == kFmtNvfp4 && (D & 31) == 0) {
            int nblk32 = D >> 5;
            device const uint4* gw_4 = (device const uint4*)gwr;
            device const uint4* uw_4 = (device const uint4*)uwr;
            device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * ulong(nblk));
            device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * ulong(nblk));
            for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
                uint4 gq = gw_4[b32], uq = uw_4[b32];
                ushort gs = gsf[b32], us = usf[b32];
                float gsc_a = decode_fp8_scaled(uchar(gs & 255u)), gsc_b = decode_fp8_scaled(uchar(gs >> 8));
                float usc_a = decode_fp8_scaled(uchar(us & 255u)), usc_b = decode_fp8_scaled(uchar(us >> 8));
                int xb = b32 << 3;
                /* Decode-Once SWAR block-16 weights across all CNT tokens (cuts E2M1 unpack ALU CNT*2.2x, 0-ULP exact!). */
                {
                    half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                    decode_e2m1_16_h4(uint2(gq.x, gq.y), gw0, gw1, gw2, gw3);
                    decode_e2m1_16_h4(uint2(uq.x, uq.y), uw0, uw1, uw2, uw3);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < CNT; ++j) {
                        float4 a = float4(xr[j][xb + 0]); float4 gp = a * float4(gw0), up = a * float4(uw0);
                        a = float4(xr[j][xb + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
                        a = float4(xr[j][xb + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
                        a = float4(xr[j][xb + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
                        gacc[j] = fma((gp.x + gp.y) + (gp.z + gp.w), gsc_a, gacc[j]);
                        uacc[j] = fma((up.x + up.y) + (up.z + up.w), usc_a, uacc[j]);
                    }
                }
                {
                    half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                    decode_e2m1_16_h4(uint2(gq.z, gq.w), gw0, gw1, gw2, gw3);
                    decode_e2m1_16_h4(uint2(uq.z, uq.w), uw0, uw1, uw2, uw3);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < CNT; ++j) {
                        float4 a = float4(xr[j][xb + 4]); float4 gp = a * float4(gw0), up = a * float4(uw0);
                        a = float4(xr[j][xb + 5]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
                        a = float4(xr[j][xb + 6]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
                        a = float4(xr[j][xb + 7]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
                        gacc[j] = fma((gp.x + gp.y) + (gp.z + gp.w), gsc_b, gacc[j]);
                        uacc[j] = fma((up.x + up.y) + (up.z + up.w), usc_b, uacc[j]);
                    }
                }
            }
        } else {
        for (int blk = int(simd_lane); blk < nblk; blk += 32) {
            float gsc = moe_blk16_scale_m<FMT>(slab, d.gate_sf_off, row, blk, D, bm, bk);
            float usc = moe_blk16_scale_m<FMT>(slab, d.up_sf_off,   row, blk, D, bm, bk);
            half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            if (FMT == kFmtNvfp4) {
                uint2 gq = ((device const uint2*)gwr)[blk], uq = ((device const uint2*)uwr)[blk];
                gw0 = decode_e2m1x4_h_raw(gq.x & 0xFFFFu); gw1 = decode_e2m1x4_h_raw(gq.x >> 16);
                gw2 = decode_e2m1x4_h_raw(gq.y & 0xFFFFu); gw3 = decode_e2m1x4_h_raw(gq.y >> 16);
                uw0 = decode_e2m1x4_h_raw(uq.x & 0xFFFFu); uw1 = decode_e2m1x4_h_raw(uq.x >> 16);
                uw2 = decode_e2m1x4_h_raw(uq.y & 0xFFFFu); uw3 = decode_e2m1x4_h_raw(uq.y >> 16);
            } else {
                uint4 gq = ((device const uint4*)gwr)[blk], uq = ((device const uint4*)uwr)[blk];
                gw0 = decode_fp8x4_h_raw(gq.x); gw1 = decode_fp8x4_h_raw(gq.y);
                gw2 = decode_fp8x4_h_raw(gq.z); gw3 = decode_fp8x4_h_raw(gq.w);
                uw0 = decode_fp8x4_h_raw(uq.x); uw1 = decode_fp8x4_h_raw(uq.y);
                uw2 = decode_fp8x4_h_raw(uq.z); uw3 = decode_fp8x4_h_raw(uq.w);
            }
            int xb = blk << 2;
            #pragma clang loop unroll(full)
            for (int j = 0; j < CNT; ++j) {
                float4 a = float4(xr[j][xb + 0]); float4 gp = a * float4(gw0), up = a * float4(uw0);
                a = float4(xr[j][xb + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
                a = float4(xr[j][xb + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
                a = float4(xr[j][xb + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
                gacc[j] = fma((gp.x + gp.y) + (gp.z + gp.w), gsc, gacc[j]);
                uacc[j] = fma((up.x + up.y) + (up.z + up.w), usc, uacc[j]);
            }
        }
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < CNT; ++j) {
            float gv = simd_sum(gacc[j]);
            float uv = simd_sum(uacc[j]);
            if (simd_lane == 0u) {
                mid[slots[j] * ulong(I) + ulong(row)] = bfloat(silu_f(gv * d.gate_s2) * (uv * d.up_s2));
            }
        }
    }
}

template <int FMT, int CNT, bool FROM_PAIRS>
static inline void moe_multi_dn_cnt_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    device const uchar* u_slots, device const uint* d_pairs, int off,
    device const float* topk_wts, device float* partial_out,
    int top_k, int D, int I, int bm, int bk,
    int n_start, int n_end, uint simd_lane)
{
    ulong slots[CNT];
    float w_s2[CNT];
    device const bfloat4* mr[CNT];
    #pragma clang loop unroll(full)
    for (int j = 0; j < CNT; ++j) {
        ulong sl;
        if (FROM_PAIRS) {
            uint pk = d_pairs[off + j];
            sl = ulong(pk >> 8) * ulong(top_k) + ulong(pk & 0xFFu);
        } else {
            sl = ulong(u_slots[j]);
        }
        slots[j] = sl;
        w_s2[j] = topk_wts[sl] * d.down_s2;
        mr[j] = (device const bfloat4*)(mid + sl * ulong(I));
    }
    int nblk = I >> 4;
    if (nblk == 32) {
        /* Zero-loop single-block I==512 fast path (100% 0-ULP bit-identical to T=1!):
         * Compact bfloat4 preload for CNT<=4 + half4 weights keeps register file minimal for high Apple GPU occupancy! */
        ulong w_stride = ulong((FMT == kFmtNvfp4) ? (I >> 1) : I);
        int blk = int(simd_lane);
        int xb = blk << 2;
        if (CNT <= 4) {
            bfloat4 m0[CNT], m1[CNT], m2[CNT], m3[CNT];
            #pragma clang loop unroll(full)
            for (int j = 0; j < CNT; ++j) {
                m0[j] = mr[j][xb + 0]; m1[j] = mr[j][xb + 1];
                m2[j] = mr[j][xb + 2]; m3[j] = mr[j][xb + 3];
            }
            for (int row = n_start; row < n_end; ++row) {
                float sc = moe_blk16_scale_m<FMT>(slab, d.down_sf_off, row, blk, I, bm, bk);
                device const uchar* wr = slab + d.down_w_off + ulong(row) * w_stride;
                half4 w0, w1, w2, w3;
                if (FMT == kFmtNvfp4) {
                    decode_e2m1_16_h4(((device const uint2*)wr)[blk], w0, w1, w2, w3);
                } else {
                    uint4 q = ((device const uint4*)wr)[blk];
                    w0 = decode_fp8x4_h_raw(q.x); w1 = decode_fp8x4_h_raw(q.y);
                    w2 = decode_fp8x4_h_raw(q.z); w3 = decode_fp8x4_h_raw(q.w);
                }
                #pragma clang loop unroll(full)
                for (int j = 0; j < CNT; ++j) {
                    float4 p4 = fma(float4(m3[j]), float4(w3),
                                fma(float4(m2[j]), float4(w2),
                                fma(float4(m1[j]), float4(w1),
                                    float4(m0[j]) * float4(w0))));
                    float v = simd_sum(((p4.x + p4.y) + (p4.z + p4.w)) * sc);
                    if (simd_lane == 0u) partial_out[slots[j] * ulong(D) + ulong(row)] = v * w_s2[j];
                }
            }
            return;
        }
        for (int row = n_start; row < n_end; ++row) {
            float sc = moe_blk16_scale_m<FMT>(slab, d.down_sf_off, row, blk, I, bm, bk);
            device const uchar* wr = slab + d.down_w_off + ulong(row) * w_stride;
            half4 w0, w1, w2, w3;
            if (FMT == kFmtNvfp4) {
                decode_e2m1_16_h4(((device const uint2*)wr)[blk], w0, w1, w2, w3);
            } else {
                uint4 q = ((device const uint4*)wr)[blk];
                w0 = decode_fp8x4_h_raw(q.x); w1 = decode_fp8x4_h_raw(q.y);
                w2 = decode_fp8x4_h_raw(q.z); w3 = decode_fp8x4_h_raw(q.w);
            }
            #pragma clang loop unroll(full)
            for (int j = 0; j < CNT; ++j) {
                float4 p4 = fma(float4(mr[j][xb + 3]), float4(w3),
                            fma(float4(mr[j][xb + 2]), float4(w2),
                            fma(float4(mr[j][xb + 1]), float4(w1),
                                float4(mr[j][xb + 0]) * float4(w0))));
                float v = simd_sum(((p4.x + p4.y) + (p4.z + p4.w)) * sc);
                if (simd_lane == 0u) partial_out[slots[j] * ulong(D) + ulong(row)] = v * w_s2[j];
            }
        }
        return;
    }
    for (int row = n_start; row < n_end; ++row) {
        float v[CNT];
        moe_proj_row_cnt_m<FMT, CNT>(mr, slab, d.down_w_off, d.down_sf_off, row, I, bm, bk, simd_lane, v);
        #pragma clang loop unroll(full)
        for (int j = 0; j < CNT; ++j) {
            if (simd_lane == 0u) partial_out[slots[j] * ulong(D) + ulong(row)] = v[j] * w_s2[j];
        }
    }
}

template <int FMT>
static inline void moe_uniq_gu_dispatch(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    device const uchar* u_slots, int cnt, device bfloat* mid,
    int top_k, int D, int I, int bm, int bk, int n_base, uint simd_lane)
{
    if (cnt == 1) {
        int slot = int(u_slots[0]);
        moe_gu_1slot_2rows_impl<FMT>(x, slab, d, slot / top_k, ulong(slot) * ulong(I) + ulong(n_base),
                                     n_base, D, I, bm, bk, mid, simd_lane);
        return;
    }
    int n_end = min(n_base + 2, I);
    switch (cnt) {
        case 2: moe_multi_gu_cnt_impl<FMT, 2, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 3: moe_multi_gu_cnt_impl<FMT, 3, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 4: moe_multi_gu_cnt_impl<FMT, 4, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 5: moe_multi_gu_cnt_impl<FMT, 5, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 6: moe_multi_gu_cnt_impl<FMT, 6, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 7: moe_multi_gu_cnt_impl<FMT, 7, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        default: moe_multi_gu_cnt_impl<FMT, 8, false>(x, slab, d, u_slots, nullptr, 0, mid, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
    }
}

template <int FMT>
static inline void moe_uniq_dn_dispatch(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    device const uchar* u_slots, int cnt, device const float* topk_wts,
    device float* partial_out, int top_k, int D, int I, int bm, int bk, int n_base, uint simd_lane)
{
    int n_end = min(n_base + 4, D);
    switch (cnt) {
        case 1: moe_multi_dn_cnt_impl<FMT, 1, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 2: moe_multi_dn_cnt_impl<FMT, 2, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 3: moe_multi_dn_cnt_impl<FMT, 3, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 4: moe_multi_dn_cnt_impl<FMT, 4, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 5: moe_multi_dn_cnt_impl<FMT, 5, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 6: moe_multi_dn_cnt_impl<FMT, 6, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        case 7: moe_multi_dn_cnt_impl<FMT, 7, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
        default: moe_multi_dn_cnt_impl<FMT, 8, false>(mid, slab, d, u_slots, nullptr, 0, topk_wts, partial_out, top_k, D, I, bm, bk, n_base, n_end, simd_lane); break;
    }
}

/* Unified NVFP4/FP8 Down Accum / Split (phase 0 = accum-only, 1 = hit park, 2 = miss+reduce). */
template <bool IS_SPLIT>
static inline void nvfp4_moe_down_accum_split_impl(
    device const bfloat* mid, device const uchar* slab, device const MetalExpertDesc* descs,
    device const int* topk_ids, device const float* topk_wts,
    device float* partial_out, device bfloat* out,
    int T, int top_k, int D, int I, int phase,
    uint2 tgid, uint simd_lane, uint simd_id)
{
    int n_base = int((tgid.x * 4u + simd_id) * 2u), t = int(tgid.y);
    if (n_base >= D || t >= T) return;
    bool has1 = (n_base + 1 < D);
    int nblk = I >> 4;
    ulong w_stride = ulong(I >> 1), s_stride = ulong(nblk);
    float tot0 = 0.0f, tot1 = 0.0f;

    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
        ulong slot = ulong(t) * ulong(top_k) + ulong(k_idx);
        int eid = topk_ids[slot];
        float wt = topk_wts[slot];
        if (wt == 0.0f) continue;
        if (eid < 0) {
            if (IS_SPLIT && phase == 2 && simd_lane == 0u) {
                ulong pbase = slot * ulong(D) + ulong(n_base);
                tot0 += partial_out[pbase];
                if (has1) tot1 += partial_out[pbase + 1u];
            }
            continue;
        }
        MetalExpertDesc d = descs[eid];
        float w_s2 = wt * (d.down_s2 * 4194304.0f);
        device const bfloat4* mr4 = (device const bfloat4*)(mid + slot * ulong(I));
        device const uint2* dw0 = (device const uint2*)(slab + d.down_w_off + ulong(n_base) * w_stride);
        device const uchar* ds0 = slab + d.down_sf_off + ulong(n_base) * s_stride;
        device const uint2* dw1 = has1 ? (device const uint2*)(slab + d.down_w_off + ulong(n_base + 1) * w_stride) : dw0;
        device const uchar* ds1 = has1 ? (slab + d.down_sf_off + ulong(n_base + 1) * s_stride) : ds0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int blk = int(simd_lane); blk < nblk; blk += 32) {
            int mb = blk << 2;
            float4 m0 = float4(mr4[mb]), m1 = float4(mr4[mb + 1]), m2 = float4(mr4[mb + 2]), m3 = float4(mr4[mb + 3]);
            a0 = fma(dot_e2m1_block16_reg(dw0[blk], m0, m1, m2, m3), decode_fp8_scaled(ds0[blk]), a0);
            if (has1) a1 = fma(dot_e2m1_block16_reg(dw1[blk], m0, m1, m2, m3), decode_fp8_scaled(ds1[blk]), a1);
        }
        float v0 = simd_sum(a0) * w_s2, v1 = has1 ? (simd_sum(a1) * w_s2) : 0.0f;
        if (IS_SPLIT && phase == 1) {
            if (simd_lane == 0u) {
                ulong pbase = slot * ulong(D) + ulong(n_base);
                partial_out[pbase] = v0;
                if (has1) partial_out[pbase + 1u] = v1;
            }
        } else if (simd_lane == 0u) {
            tot0 += v0;
            if (has1) tot1 += v1;
        }
    }
    if ((!IS_SPLIT || phase == 2) && simd_lane == 0u) {
        ulong out_base = ulong(t) * ulong(D) + ulong(n_base);
        out[out_base] = bfloat(tot0);
        if (has1) out[out_base + 1u] = bfloat(tot1);
    }
}

/* Unified simdgroup_bfloat8x8 Grouped MoE Gate+Up & Down (NVFP4 / FP8-Blk / FP8-G32, non-MPP fallback). */
template <int FMT>
static inline void moe_grouped_gu_sg_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device bfloat* mid,
    threadgroup bfloat* Xs, threadgroup bfloat* Wg, threadgroup bfloat* Wu,
    threadgroup float* Gout, threadgroup float* Uout,
    threadgroup int* s_t, threadgroup int* s_k,
    int top_k, int D, int I, int bm, int bk, int n0, uint tid, uint simd_id)
{
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (D >> 1) : D);
    int sg_n = int(simd_id) * 8;
    bool is_up = (tid >= 64u);
    uint t64 = tid & 63u;
    int wr = int(t64 >> 1), wb = int(t64 & 1u), gn = n0 + wr;
    ulong w_off = is_up ? d.up_w_off : d.gate_w_off;
    ulong sf_off = is_up ? d.up_sf_off : d.gate_sf_off;
    float s2 = is_up ? d.up_s2 : d.gate_s2;
    device const uchar* w_row = (gn < I) ? (slab + w_off + ulong(gn) * w_stride) : nullptr;
    threadgroup bfloat* Wdst = is_up ? Wu : Wg;

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        int mc = min(8, cnt - p0);
        if (tid < 8u) {
            if (int(tid) < mc) {
                uint pk = d_pairs[off + p0 + int(tid)];
                s_t[tid] = int(pk >> 8); s_k[tid] = int(pk & 0xFFu);
            } else { s_t[tid] = 0; s_k[tid] = 0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), cu = cg;
        for (int k0 = 0; k0 < D; k0 += 32) {
            if (tid < 64u) {
                int xr = int(tid >> 3), xc4 = int(tid & 7u) << 2;
                ((threadgroup bfloat4*)(Xs + xr * 32 + xc4))[0] = (xr < mc)
                    ? ((device const bfloat4*)(x + ulong(s_t[xr]) * ulong(D) + ulong(k0)))[tid & 7u]
                    : bfloat4(bfloat(0.0f));
            }
            int kb = wb * 16;
            if (w_row != nullptr) {
                int blk16 = (k0 >> 4) + wb;
                float sc = moe_blk16_scale_m<FMT>(slab, sf_off, gn, blk16, D, bm, bk) * s2;
                float4 v0, v1, v2, v3;
                if (FMT == kFmtNvfp4) decode_e2m1_16_f4(((device const uint2*)w_row)[blk16], v0, v1, v2, v3);
                else                  decode_fp8_16_f4(((device const uint4*)w_row)[blk16], v0, v1, v2, v3);
                store_16_transposed_m(Wdst, 32, kb, wr, v0 * sc, v1 * sc, v2 * sc, v3 * sc);
            } else {
                for (int i = 0; i < 16; ++i) Wdst[(kb + i) * 32 + wr] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_bfloat8x8 a, bg, bu;
                simdgroup_load(a, Xs + kk, 32);
                simdgroup_load(bg, Wg + kk * 32 + sg_n, 32);
                simdgroup_load(bu, Wu + kk * 32 + sg_n, 32);
                simdgroup_multiply_accumulate(cg, a, bg, cg);
                simdgroup_multiply_accumulate(cu, a, bu, cu);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(cg, Gout + sg_n, 32); simdgroup_store(cu, Uout + sg_n, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < 256; idx += 128) {
            int mr = idx >> 5, out_n = n0 + (idx & 31);
            if (mr < mc && out_n < I) {
                mid[(ulong(s_t[mr]) * ulong(top_k) + ulong(s_k[mr])) * ulong(I) + ulong(out_n)] =
                    bfloat(silu_f(Gout[idx]) * Uout[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int FMT>
static inline void moe_grouped_dn_sg_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device const float* topk_wts,
    device float* partial_out,
    threadgroup bfloat* Ms, threadgroup bfloat* Wd, threadgroup float* Dout,
    threadgroup int* s_slot, threadgroup float* s_wt,
    int top_k, int D, int I, int bm, int bk,
    int n0, uint tid, uint simd_id)
{
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (I >> 1) : I);
    int sg_n = int(simd_id) * 16;
    int wr = int(tid >> 1), wb = int(tid & 1u), gn = n0 + wr;
    device const uchar* d_row = (gn < D) ? (slab + d.down_w_off + ulong(gn) * w_stride) : nullptr;

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        int mc = min(8, cnt - p0);
        if (tid < 8u) {
            if (int(tid) < mc) {
                uint pk = d_pairs[off + p0 + int(tid)];
                int sl = int(pk >> 8) * top_k + int(pk & 0xFFu);
                s_slot[tid] = sl; s_wt[tid] = topk_wts[sl];
            } else { s_slot[tid] = 0; s_wt[tid] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cd0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), cd1 = cd0;
        for (int k0 = 0; k0 < I; k0 += 32) {
            if (tid < 64u) {
                int mr = int(tid >> 3), mc4 = int(tid & 7u) << 2;
                ((threadgroup bfloat4*)(Ms + mr * 32 + mc4))[0] = (mr < mc)
                    ? ((device const bfloat4*)(mid + ulong(s_slot[mr]) * ulong(I) + ulong(k0)))[tid & 7u]
                    : bfloat4(bfloat(0.0f));
            }
            int kb = wb * 16;
            if (d_row != nullptr) {
                int blk16 = (k0 >> 4) + wb;
                float sc = moe_blk16_scale_m<FMT>(slab, d.down_sf_off, gn, blk16, I, bm, bk) * d.down_s2;
                float4 v0, v1, v2, v3;
                if (FMT == kFmtNvfp4) decode_e2m1_16_f4(((device const uint2*)d_row)[blk16], v0, v1, v2, v3);
                else                  decode_fp8_16_f4(((device const uint4*)d_row)[blk16], v0, v1, v2, v3);
                store_16_transposed_m(Wd, 64, kb, wr, v0 * sc, v1 * sc, v2 * sc, v3 * sc);
            } else {
                for (int i = 0; i < 16; ++i) Wd[(kb + i) * 64 + wr] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_bfloat8x8 a, b0, b1;
                simdgroup_load(a, Ms + kk, 32);
                simdgroup_load(b0, Wd + kk * 64 + (sg_n + 0), 64);
                simdgroup_load(b1, Wd + kk * 64 + (sg_n + 8), 64);
                simdgroup_multiply_accumulate(cd0, a, b0, cd0);
                simdgroup_multiply_accumulate(cd1, a, b1, cd1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(cd0, Dout + (sg_n + 0), 64); simdgroup_store(cd1, Dout + (sg_n + 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < 512; idx += 128) {
            int mr = idx >> 6, out_n = n0 + (idx & 63);
            if (mr < mc && out_n < D) partial_out[ulong(s_slot[mr]) * ulong(D) + ulong(out_n)] = Dout[idx] * s_wt[mr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if LOOM_HAS_MPP_MATMUL2D
template <int FMT>
static inline void moe_mpp_load_w32_m(
    device const uchar* slab, device const uint4* w_row, ulong sf_off,
    int gn, int k0, int K, int bm, int bk, float s2, threadgroup bfloat4* dst)
{
    if (w_row != nullptr) {
        int g = k0 >> 5;
        if (FMT == kFmtNvfp4) {
            ushort sb = ((device const ushort*)(slab + sf_off + ulong(gn) * ulong(K >> 4)))[g];
            decode_nvfp4_32_to_bf4(w_row[g], sb, s2, dst);
        } else {
            float sc = moe_blk16_scale_m<FMT>(slab, sf_off, gn, k0 >> 4, K, bm, bk);
            decode_fp8_32_to_bf4(w_row[g * 2], w_row[g * 2 + 1], sc, dst);
        }
    } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) dst[j] = bfloat4(bfloat(0.0f));
    }
}

/* Unified Metal 4 Neural Accelerator Grouped Gate+Up+SwiGLU pass (BM=8 or BM=16, NVFP4 / FP8-Blk / FP8-G32!). */
template <int FMT, int BM>
static inline void moe_grouped_gu_mpp_pass(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device bfloat* mid,
    int top_k, int D, int I, int bm, int bk, int n0,
    threadgroup bfloat* Xs, threadgroup bfloat* Wg, threadgroup bfloat* Wu,
    threadgroup int* s_t, threadgroup ulong* s_slot, uint tid)
{
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (D >> 1) : D);
    int br = int(tid), gn = n0 + br;
    device const uint4* gw_row = (gn < I) ? (device const uint4*)(slab + d.gate_w_off + ulong(gn) * w_stride) : nullptr;
    device const uint4* uw_row = (gn < I) ? (device const uint4*)(slab + d.up_w_off   + ulong(gn) * w_stride) : nullptr;
    threadgroup bfloat4* wg_dst = (threadgroup bfloat4*)(Wg + br * 32);
    threadgroup bfloat4* wu_dst = (threadgroup bfloat4*)(Wu + br * 32);
    auto tXs = tensor<threadgroup bfloat, extents<int, 32, BM>, tensor_inline>(Xs, extents<int, 32, BM>());
    auto tWg = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>(Wg, extents<int, 32, 64>());
    auto tWu = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>(Wu, extents<int, 32, 64>());
    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;

    for (int p0 = 0; p0 < cnt; p0 += BM) {
        int mc = min(BM, cnt - p0);
        if (tid < uint(BM)) {
            if (int(tid) < mc) {
                uint pk = d_pairs[off + p0 + int(tid)];
                int t = int(pk >> 8), k = int(pk & 0xFFu);
                s_t[tid] = t; s_slot[tid] = ulong(t) * ulong(top_k) + ulong(k);
            } else { s_t[tid] = 0; s_slot[tid] = 0ul; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cgT = op.template get_destination_cooperative_tensor<decltype(tXs), decltype(tWg), float>();
        auto cuT = op.template get_destination_cooperative_tensor<decltype(tXs), decltype(tWu), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cgT.get_capacity(); ++i) if (cgT.is_valid_element(i)) { cgT[i] = 0.0f; cuT[i] = 0.0f; }

        for (int k0 = 0; k0 < D; k0 += 32) {
            for (int v = int(tid); v < BM * 8; v += 64) {
                int xr = v >> 3, xc = v & 7;
                ((threadgroup bfloat4*)Xs)[v] = (xr < mc)
                    ? ((device const bfloat4*)(x + ulong(s_t[xr]) * ulong(D) + ulong(k0)))[xc]
                    : bfloat4(bfloat(0.0f));
            }
            moe_mpp_load_w32_m<FMT>(slab, gw_row, d.gate_sf_off, gn, k0, D, bm, bk, d.gate_s2, wg_dst);
            moe_mpp_load_w32_m<FMT>(slab, uw_row, d.up_sf_off,   gn, k0, D, bm, bk, d.up_s2,   wu_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tXs, tWg, cgT);
            op.run(tXs, tWu, cuT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cgT.get_capacity(); ++i) {
            if (cgT.is_valid_element(i)) {
                auto idx = cgT.get_multidimensional_index(i);
                int mr = idx[1], out_n = n0 + idx[0];
                if (mr < mc && out_n < I) mid[s_slot[mr] * ulong(I) + ulong(out_n)] = bfloat(silu_f(cgT[i]) * cuT[i]);
            }
        }
        if (BM == 16) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Unified Metal 4 Neural Accelerator Grouped Down-Proj pass (BM=8 or BM=16, NVFP4 / FP8-Blk / FP8-G32!). */
template <int FMT, int BM>
static inline void moe_grouped_dn_mpp_pass(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device const float* topk_wts,
    device float* partial_out, int top_k, int D, int I, int bm, int bk, int n0,
    threadgroup bfloat* Ms, threadgroup bfloat* Wd,
    threadgroup ulong* s_slot, threadgroup float* s_wt, uint tid)
{
    ulong w_stride = ulong((FMT == kFmtNvfp4) ? (I >> 1) : I);
    int br = int(tid), gn = n0 + br;
    device const uint4* dw_row = (gn < D) ? (device const uint4*)(slab + d.down_w_off + ulong(gn) * w_stride) : nullptr;
    threadgroup bfloat4* wd_dst = (threadgroup bfloat4*)(Wd + br * 32);
    auto tMs = tensor<threadgroup bfloat, extents<int, 32, BM>, tensor_inline>(Ms, extents<int, 32, BM>());
    auto tWd = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>(Wd, extents<int, 32, 64>());
    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;

    for (int p0 = 0; p0 < cnt; p0 += BM) {
        int mc = min(BM, cnt - p0);
        if (tid < uint(BM)) {
            if (int(tid) < mc) {
                uint pk = d_pairs[off + p0 + int(tid)];
                ulong sl = ulong(pk >> 8) * ulong(top_k) + ulong(pk & 0xFFu);
                s_slot[tid] = sl; s_wt[tid] = topk_wts[sl];
            } else { s_slot[tid] = 0ul; s_wt[tid] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cdT = op.template get_destination_cooperative_tensor<decltype(tMs), decltype(tWd), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cdT.get_capacity(); ++i) if (cdT.is_valid_element(i)) cdT[i] = 0.0f;

        for (int k0 = 0; k0 < I; k0 += 32) {
            for (int v = int(tid); v < BM * 8; v += 64) {
                int mr = v >> 3, mc4 = v & 7;
                ((threadgroup bfloat4*)Ms)[v] = (mr < mc)
                    ? ((device const bfloat4*)(mid + s_slot[mr] * ulong(I) + ulong(k0)))[mc4]
                    : bfloat4(bfloat(0.0f));
            }
            moe_mpp_load_w32_m<FMT>(slab, dw_row, d.down_sf_off, gn, k0, I, bm, bk, d.down_s2, wd_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tMs, tWd, cdT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cdT.get_capacity(); ++i) {
            if (cdT.is_valid_element(i)) {
                auto idx = cdT.get_multidimensional_index(i);
                int mr = idx[1], out_n = n0 + idx[0];
                if (mr < mc && out_n < D) partial_out[s_slot[mr] * ulong(D) + ulong(out_n)] = cdT[i] * s_wt[mr];
            }
        }
        if (BM == 16) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int FMT>
static inline void moe_grouped_gu_mpp_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device bfloat* mid,
    threadgroup bfloat* Xs, threadgroup bfloat* Wg, threadgroup bfloat* Wu,
    threadgroup int* s_t, threadgroup ulong* s_slot,
    int top_k, int D, int I, int bm, int bk, int n0,
    uint tid, uint simd_lane, uint simd_id)
{
    if (cnt <= 2) {
        int n_start = n0 + int(simd_id) * 32, n_end = min(n_start + 32, I);
        if (n_start >= n_end) return;
        if (cnt == 1) moe_multi_gu_cnt_impl<FMT, 1, true>(x, slab, d, nullptr, d_pairs, off, mid, top_k, D, I, bm, bk, n_start, n_end, simd_lane);
        else          moe_multi_gu_cnt_impl<FMT, 2, true>(x, slab, d, nullptr, d_pairs, off, mid, top_k, D, I, bm, bk, n_start, n_end, simd_lane);
        return;
    }
    if (cnt <= 8) moe_grouped_gu_mpp_pass<FMT, 8>(x, slab, d, cnt, off, d_pairs, mid, top_k, D, I, bm, bk, n0, Xs, Wg, Wu, s_t, s_slot, tid);
    else          moe_grouped_gu_mpp_pass<FMT, 16>(x, slab, d, cnt, off, d_pairs, mid, top_k, D, I, bm, bk, n0, Xs, Wg, Wu, s_t, s_slot, tid);
}

template <int FMT>
static inline void moe_grouped_dn_mpp_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    int cnt, int off, device const uint* d_pairs, device const float* topk_wts,
    device float* partial_out,
    threadgroup bfloat* Ms, threadgroup bfloat* Wd,
    threadgroup ulong* s_slot, threadgroup float* s_wt,
    int top_k, int D, int I, int bm, int bk, int n0,
    uint tid, uint simd_lane, uint simd_id)
{
    if (cnt <= 2) {
        int n_start = n0 + int(simd_id) * 32, n_end = min(n_start + 32, D);
        if (n_start >= n_end) return;
        if (cnt == 1) moe_multi_dn_cnt_impl<FMT, 1, true>(mid, slab, d, nullptr, d_pairs, off, topk_wts, partial_out, top_k, D, I, bm, bk, n_start, n_end, simd_lane);
        else          moe_multi_dn_cnt_impl<FMT, 2, true>(mid, slab, d, nullptr, d_pairs, off, topk_wts, partial_out, top_k, D, I, bm, bk, n_start, n_end, simd_lane);
        return;
    }
    if (cnt <= 8) moe_grouped_dn_mpp_pass<FMT, 8>(mid, slab, d, cnt, off, d_pairs, topk_wts, partial_out, top_k, D, I, bm, bk, n0, Ms, Wd, s_slot, s_wt, tid);
    else          moe_grouped_dn_mpp_pass<FMT, 16>(mid, slab, d, cnt, off, d_pairs, topk_wts, partial_out, top_k, D, I, bm, bk, n0, Ms, Wd, s_slot, s_wt, tid);
}
#endif

/* ---- Exported NVFP4 MoE Kernels ---- */

kernel void nvfp4_moe_gate_up_swiglu_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int n_base = int((tgid.x * 4u + simd_id) * 2u), t = int(tgid.y), k_idx = int(tgid.z);
    if (n_base >= p.I || k_idx >= p.top_k || t >= p.T) return;
    int eid = topk_ids[t * p.top_k + k_idx];
    if (eid < 0) return;
    ulong mid_base = (ulong(t) * ulong(p.top_k) + ulong(k_idx)) * ulong(p.I) + ulong(n_base);
    moe_gu_1slot_2rows_impl<kFmtNvfp4>(x, slab, norm_desc_nvfp4(descs[eid]), t, mid_base, n_base, p.D, p.I, 0, 0, mid, simd_lane);
}

kernel void nvfp4_moe_down_accum_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant MoeNvfp4Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    nvfp4_moe_down_accum_split_impl<false>(mid, slab, descs, topk_ids, topk_wts, nullptr, out, p.T, p.top_k, p.D, p.I, 0, tgid, simd_lane, simd_id);
}

kernel void moe_small_t_dedup_k(
    device const int* topk_ids [[buffer(0)]],
    device MoeSmallTDedup* out [[buffer(1)]],
    constant MoeDedupParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    /* 64-thread parallel SRAM deduplication + 2-SG prefix scan (6x faster than serial thread-0 loop!). */
    threadgroup int s_ids[64], s_head_u[64];
    threadgroup uint s_sg0_tot;
    int my_eid = (int(tid) < p.total_slots) ? topk_ids[tid] : -1;
    if (my_eid >= p.num_experts) my_eid = -1;
    s_ids[tid] = my_eid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int rank = 0, head_j = int(tid);
    if (my_eid >= 0) {
        for (int j = 0; j < int(tid); ++j) {
            if (s_ids[j] == my_eid) {
                if ((rank & 7) == 0) head_j = j;
                ++rank;
            }
        }
        if ((rank & 7) == 0) head_j = int(tid);
    }
    int pos = rank & 7;
    uint is_head = (my_eid >= 0 && pos == 0) ? 1u : 0u;
    uint p_sg = simd_prefix_exclusive_sum(is_head);
    if (tid == 31u) s_sg0_tot = p_sg + is_head;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint u = p_sg + ((simd_id == 1u) ? s_sg0_tot : 0u);
    if (tid == 63u) out->num_uniq = int(u + is_head);
    if (is_head != 0u) s_head_u[tid] = int(u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_eid >= 0) {
        int my_u = s_head_u[head_j];
        out->uniq_slots[my_u * 8 + pos] = uchar(tid);
        if (is_head != 0u) {
            int cnt = 1;
            for (int j = int(tid) + 1; j < p.total_slots && cnt < 8; ++j) {
                if (s_ids[j] == my_eid) ++cnt;
            }
            out->uniq_eid[my_u] = my_eid;
            out->uniq_cnt[my_u] = cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        int nu = out->num_uniq;
        int n1 = 0, n2 = 0, nm = 0;
        for (int idx = 0; idx < nu; ++idx) {
            int c = out->uniq_cnt[idx];
            if (c == 1) out->cnt1_u[n1++] = uchar(idx);
            else if (c == 2) out->cnt2_u[n2++] = uchar(idx);
            else if (c >= 3) out->multi_u[nm++] = uchar(idx);
        }
        out->num_cnt1 = n1;
        out->num_cnt2 = n2;
        out->num_multi = nm;
        out->ind_gu_cnt1[0]  = (n1 > 0) ? uint(p.gx_gu1) : 0u; out->ind_gu_cnt1[1]  = uint(n1); out->ind_gu_cnt1[2]  = (n1 > 0) ? 1u : 0u; out->ind_gu_cnt1[3]  = 0u;
        out->ind_dn_cnt1[0]  = (n1 > 0) ? uint(p.gx_dn1) : 0u; out->ind_dn_cnt1[1]  = uint(n1); out->ind_dn_cnt1[2]  = (n1 > 0) ? 1u : 0u; out->ind_dn_cnt1[3]  = 0u;
        out->ind_gu_cnt2[0]  = (n2 > 0) ? uint(p.gx_gu2) : 0u; out->ind_gu_cnt2[1]  = uint(n2); out->ind_gu_cnt2[2]  = (n2 > 0) ? 1u : 0u; out->ind_gu_cnt2[3]  = 0u;
        out->ind_dn_cnt2[0]  = (n2 > 0) ? uint(p.gx_dn2) : 0u; out->ind_dn_cnt2[1]  = uint(n2); out->ind_dn_cnt2[2]  = (n2 > 0) ? 1u : 0u; out->ind_dn_cnt2[3]  = 0u;
        out->ind_gu_multi[0] = (nm > 0) ? uint(p.gx_gum) : 0u; out->ind_gu_multi[1] = uint(nm); out->ind_gu_multi[2] = (nm > 0) ? 1u : 0u; out->ind_gu_multi[3] = 0u;
        out->ind_dn_multi[0] = (nm > 0) ? uint(p.gx_dnm) : 0u; out->ind_dn_multi[1] = uint(nm); out->ind_dn_multi[2] = (nm > 0) ? 1u : 0u; out->ind_dn_multi[3] = 0u;
    }
}

/* Ultra-lean 1-row/SG NVFP4 Gate+Up+SwiGLU for cnt==1 slots (4 DRAM streams/SG, minimal regs, 2-iter prefetch for D==2048!).
 * Exact 0-ULP FMA order matching moe_gu_1slot_2rows_impl and moe_multi_gu_cnt_impl! */
static inline void moe_gu_1slot_1row_nvfp4_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    int tok_idx, ulong mid_idx, int row, int D, device bfloat* mid, uint simd_lane)
{
    int nblk = D >> 4;
    ulong w_stride = ulong(D >> 1);
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(tok_idx) * ulong(D));
    device const uchar* gw = slab + d.gate_w_off + ulong(row) * w_stride;
    device const uchar* uw = slab + d.up_w_off   + ulong(row) * w_stride;
    float ga = 0.0f, ua = 0.0f;

    if (D == 2048) {
        /* Unrolled 2-iteration prefetch: issues ALL 2 KiB of gate+up DRAM loads per SG before first FMA! */
        device const uint4* gw4 = (device const uint4*)gw;
        device const uint4* uw4 = (device const uint4*)uw;
        device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * 128ul);
        device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * 128ul);
        int b0 = int(simd_lane);
        int b1 = b0 + 32;
        uint4 gq0 = gw4[b0], uq0 = uw4[b0], gq1 = gw4[b1], uq1 = uw4[b1];
        ushort gs0 = gsf[b0], us0 = usf[b0], gs1 = gsf[b1], us1 = usf[b1];

        int xb0 = b0 << 3;
        float4 x0 = float4(xr4[xb0 + 0]), x1 = float4(xr4[xb0 + 1]), x2 = float4(xr4[xb0 + 2]), x3 = float4(xr4[xb0 + 3]);
        ga = fma(dot_e2m1_block16_reg(uint2(gq0.x, gq0.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs0 & 255u)), ga);
        ua = fma(dot_e2m1_block16_reg(uint2(uq0.x, uq0.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(us0 & 255u)), ua);
        x0 = float4(xr4[xb0 + 4]); x1 = float4(xr4[xb0 + 5]); x2 = float4(xr4[xb0 + 6]); x3 = float4(xr4[xb0 + 7]);
        ga = fma(dot_e2m1_block16_reg(uint2(gq0.z, gq0.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs0 >> 8)), ga);
        ua = fma(dot_e2m1_block16_reg(uint2(uq0.z, uq0.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(us0 >> 8)), ua);

        int xb1 = b1 << 3;
        x0 = float4(xr4[xb1 + 0]); x1 = float4(xr4[xb1 + 1]); x2 = float4(xr4[xb1 + 2]); x3 = float4(xr4[xb1 + 3]);
        ga = fma(dot_e2m1_block16_reg(uint2(gq1.x, gq1.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs1 & 255u)), ga);
        ua = fma(dot_e2m1_block16_reg(uint2(uq1.x, uq1.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(us1 & 255u)), ua);
        x0 = float4(xr4[xb1 + 4]); x1 = float4(xr4[xb1 + 5]); x2 = float4(xr4[xb1 + 6]); x3 = float4(xr4[xb1 + 7]);
        ga = fma(dot_e2m1_block16_reg(uint2(gq1.z, gq1.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs1 >> 8)), ga);
        ua = fma(dot_e2m1_block16_reg(uint2(uq1.z, uq1.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(us1 >> 8)), ua);
    } else if ((D & 31) == 0) {
        int nblk32 = D >> 5;
        device const uint4* gw4 = (device const uint4*)gw;
        device const uint4* uw4 = (device const uint4*)uw;
        device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * ulong(nblk));
        device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * ulong(nblk));
        for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
            int xb = b32 << 3;
            uint4 gq = gw4[b32], uq = uw4[b32];
            ushort gs = gsf[b32], us = usf[b32];
            float4 x0 = float4(xr4[xb + 0]), x1 = float4(xr4[xb + 1]), x2 = float4(xr4[xb + 2]), x3 = float4(xr4[xb + 3]);
            ga = fma(dot_e2m1_block16_reg(uint2(gq.x, gq.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs & 255u)), ga);
            ua = fma(dot_e2m1_block16_reg(uint2(uq.x, uq.y), x0, x1, x2, x3), decode_fp8_scaled(uchar(us & 255u)), ua);
            x0 = float4(xr4[xb + 4]); x1 = float4(xr4[xb + 5]); x2 = float4(xr4[xb + 6]); x3 = float4(xr4[xb + 7]);
            ga = fma(dot_e2m1_block16_reg(uint2(gq.z, gq.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(gs >> 8)), ga);
            ua = fma(dot_e2m1_block16_reg(uint2(uq.z, uq.w), x0, x1, x2, x3), decode_fp8_scaled(uchar(us >> 8)), ua);
        }
    } else {
        for (int blk = int(simd_lane); blk < nblk; blk += 32) {
            int xb = blk << 2;
            float4 x0 = float4(xr4[xb]), x1 = float4(xr4[xb + 1]), x2 = float4(xr4[xb + 2]), x3 = float4(xr4[xb + 3]);
            float gsc = decode_fp8_scaled(slab[d.gate_sf_off + ulong(row) * ulong(nblk) + ulong(blk)]);
            float usc = decode_fp8_scaled(slab[d.up_sf_off   + ulong(row) * ulong(nblk) + ulong(blk)]);
            ga = fma(dot_e2m1_block16_reg(((device const uint2*)gw)[blk], x0, x1, x2, x3), gsc, ga);
            ua = fma(dot_e2m1_block16_reg(((device const uint2*)uw)[blk], x0, x1, x2, x3), usc, ua);
        }
    }
    float gv = simd_sum(ga) * d.gate_s2;
    float uv = simd_sum(ua) * d.up_s2;
    if (simd_lane == 0u) {
        mid[mid_idx] = bfloat(silu_f(gv) * uv);
    }
}

/* 4-Row MLP-Pipelined NVFP4 Down-Park for cnt==1 slots (issues 4 row DRAM loads BEFORE first simd_sum!).
 * Exact 0-ULP bit-identical to moe_multi_dn_cnt_impl<kFmtNvfp4, 1>! */
static inline void moe_dn_1slot_mlp4_nvfp4_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    ulong slot, float wt, int n_base, int n_end, int D, int I,
    device float* partial_out, uint simd_lane)
{
    device const bfloat4* mr = (device const bfloat4*)(mid + slot * ulong(I));
    float w_s2 = wt * d.down_s2;
    int nblk = I >> 4;
    if (nblk == 32) {
        int blk = int(simd_lane);
        int xb = blk << 2;
        float4 m0 = float4(mr[xb + 0]), m1 = float4(mr[xb + 1]), m2 = float4(mr[xb + 2]), m3 = float4(mr[xb + 3]);
        ulong w_stride = ulong(I >> 1);
        ulong p_slot = slot * ulong(D);
        int row = n_base;
        for (; row + 3 < n_end; row += 4) {
            device const uint2* w0 = (device const uint2*)(slab + d.down_w_off + ulong(row + 0) * w_stride);
            device const uint2* w1 = (device const uint2*)(slab + d.down_w_off + ulong(row + 1) * w_stride);
            device const uint2* w2 = (device const uint2*)(slab + d.down_w_off + ulong(row + 2) * w_stride);
            device const uint2* w3 = (device const uint2*)(slab + d.down_w_off + ulong(row + 3) * w_stride);
            uint2 u0 = w0[blk], u1 = w1[blk], u2 = w2[blk], u3 = w3[blk];
            float s0 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 0) * 32ul + ulong(blk)]);
            float s1 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 1) * 32ul + ulong(blk)]);
            float s2 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 2) * 32ul + ulong(blk)]);
            float s3 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 3) * 32ul + ulong(blk)]);
            float v0 = simd_sum(dot_e2m1_block16_reg(u0, m0, m1, m2, m3) * s0);
            float v1 = simd_sum(dot_e2m1_block16_reg(u1, m0, m1, m2, m3) * s1);
            float v2 = simd_sum(dot_e2m1_block16_reg(u2, m0, m1, m2, m3) * s2);
            float v3 = simd_sum(dot_e2m1_block16_reg(u3, m0, m1, m2, m3) * s3);
            if (simd_lane == 0u) {
                partial_out[p_slot + ulong(row + 0)] = v0 * w_s2;
                partial_out[p_slot + ulong(row + 1)] = v1 * w_s2;
                partial_out[p_slot + ulong(row + 2)] = v2 * w_s2;
                partial_out[p_slot + ulong(row + 3)] = v3 * w_s2;
            }
        }
        for (; row < n_end; ++row) {
            device const uint2* wr = (device const uint2*)(slab + d.down_w_off + ulong(row) * w_stride);
            float sc = decode_fp8_scaled(slab[d.down_sf_off + ulong(row) * 32ul + ulong(blk)]);
            float v = simd_sum(dot_e2m1_block16_reg(wr[blk], m0, m1, m2, m3) * sc);
            if (simd_lane == 0u) partial_out[p_slot + ulong(row)] = v * w_s2;
        }
        return;
    }
    device const bfloat4* mra[1] = { mr };
    for (int row = n_base; row < n_end; ++row) {
        float v[1];
        moe_proj_row_cnt_m<kFmtNvfp4, 1>(mra, slab, d.down_w_off, d.down_sf_off, row, I, 0, 0, simd_lane, v);
        if (simd_lane == 0u) partial_out[slot * ulong(D) + ulong(row)] = v[0] * w_s2;
    }
}

/* Split-Occupancy Unique-Expert NVFP4 MoE Kernels (zero-switch cnt==1 vs cnt>=2):
 * ~75% of unique experts at T=8 have cnt==1; isolating them from the cnt=2..8 switch keeps register
 * footprint minimal so Apple GPU packs max concurrent SIMDgroups across cold UMA DRAM! */
kernel void nvfp4_moe_gu_1row_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x * 4u + simd_id), t = int(tgid.y), k_idx = int(tgid.z);
    if (row >= p.I || k_idx >= p.top_k || t >= p.T) return;
    int eid = topk_ids[t * p.top_k + k_idx];
    if (eid < 0) return;
    ulong mid_idx = (ulong(t) * ulong(p.top_k) + ulong(k_idx)) * ulong(p.I) + ulong(row);
    moe_gu_1slot_1row_nvfp4_impl(x, slab, norm_desc_nvfp4(descs[eid]), t, mid_idx, row, p.D, mid, simd_lane);
}

kernel void nvfp4_moe_dn_mlp4_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],
    constant MoeNvfp4Params& p [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int n_base = int((tgid.x * 4u + simd_id) * 8u), t = int(tgid.y), k_idx = int(tgid.z);
    if (n_base >= p.D || t >= p.T || k_idx >= p.top_k) return;
    ulong slot = ulong(t) * ulong(p.top_k) + ulong(k_idx);
    int eid = topk_ids[slot];
    float wt = topk_wts[slot];
    if (eid < 0) return;
    int n_end = min(n_base + 8, p.D);
    if (wt == 0.0f) {
        if (simd_lane == 0u) {
            for (int r = n_base; r < n_end; ++r) partial_out[slot * ulong(p.D) + ulong(r)] = 0.0f;
        }
        return;
    }
    moe_dn_1slot_mlp4_nvfp4_impl(mid, slab, norm_desc_nvfp4(descs[eid]), slot, wt,
                                 n_base, n_end, p.D, p.I, partial_out, simd_lane);
}

/* Ultra-lean 1-row/SG NVFP4 Gate+Up+SwiGLU for cnt==2 shared experts (2-iter DRAM prefetch for D==2048, 0-ULP!). */
static inline void moe_gu_2slots_1row_nvfp4_impl(
    device const bfloat* x, device const uchar* slab, MoeDescNorm d,
    ulong sl0, ulong sl1, int t0, int t1, int row, int D, int I,
    device bfloat* mid, uint simd_lane)
{
    int nblk = D >> 4;
    ulong w_stride = ulong(D >> 1);
    device const bfloat4* xr0 = (device const bfloat4*)(x + ulong(t0) * ulong(D));
    device const bfloat4* xr1 = (device const bfloat4*)(x + ulong(t1) * ulong(D));
    device const uchar* gw = slab + d.gate_w_off + ulong(row) * w_stride;
    device const uchar* uw = slab + d.up_w_off   + ulong(row) * w_stride;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;

    if (D == 2048) {
        device const uint4* gw4 = (device const uint4*)gw;
        device const uint4* uw4 = (device const uint4*)uw;
        device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * 128ul);
        device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * 128ul);
        int b0 = int(simd_lane);
        int b1 = b0 + 32;
        uint4 gq0 = gw4[b0], uq0 = uw4[b0], gq1 = gw4[b1], uq1 = uw4[b1];
        ushort gs0 = gsf[b0], us0 = usf[b0], gs1 = gsf[b1], us1 = usf[b1];

        int xb0 = b0 << 3;
        float g0a = decode_fp8_scaled(uchar(gs0 & 255u)), u0a = decode_fp8_scaled(uchar(us0 & 255u));
        float g0b = decode_fp8_scaled(uchar(gs0 >> 8)),   u0b = decode_fp8_scaled(uchar(us0 >> 8));
        /* Decode-Once SWAR block-16 weights shared across both tokens (cuts unpack ALU 4.4x, 0-ULP exact!). */
        {
            half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            decode_e2m1_16_h4(uint2(gq0.x, gq0.y), gw0, gw1, gw2, gw3);
            decode_e2m1_16_h4(uint2(uq0.x, uq0.y), uw0, uw1, uw2, uw3);
            float4 a = float4(xr0[xb0 + 0]); float4 gp = a * float4(gw0), up = a * float4(uw0);
            a = float4(xr0[xb0 + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr0[xb0 + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr0[xb0 + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga0 = fma((gp.x + gp.y) + (gp.z + gp.w), g0a, ga0);
            ua0 = fma((up.x + up.y) + (up.z + up.w), u0a, ua0);
            a = float4(xr1[xb0 + 0]); gp = a * float4(gw0); up = a * float4(uw0);
            a = float4(xr1[xb0 + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr1[xb0 + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr1[xb0 + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga1 = fma((gp.x + gp.y) + (gp.z + gp.w), g0a, ga1);
            ua1 = fma((up.x + up.y) + (up.z + up.w), u0a, ua1);
        }
        {
            half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            decode_e2m1_16_h4(uint2(gq0.z, gq0.w), gw0, gw1, gw2, gw3);
            decode_e2m1_16_h4(uint2(uq0.z, uq0.w), uw0, uw1, uw2, uw3);
            float4 a = float4(xr0[xb0 + 4]); float4 gp = a * float4(gw0), up = a * float4(uw0);
            a = float4(xr0[xb0 + 5]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr0[xb0 + 6]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr0[xb0 + 7]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga0 = fma((gp.x + gp.y) + (gp.z + gp.w), g0b, ga0);
            ua0 = fma((up.x + up.y) + (up.z + up.w), u0b, ua0);
            a = float4(xr1[xb0 + 4]); gp = a * float4(gw0); up = a * float4(uw0);
            a = float4(xr1[xb0 + 5]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr1[xb0 + 6]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr1[xb0 + 7]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga1 = fma((gp.x + gp.y) + (gp.z + gp.w), g0b, ga1);
            ua1 = fma((up.x + up.y) + (up.z + up.w), u0b, ua1);
        }

        int xb1 = b1 << 3;
        float g1a = decode_fp8_scaled(uchar(gs1 & 255u)), u1a = decode_fp8_scaled(uchar(us1 & 255u));
        float g1b = decode_fp8_scaled(uchar(gs1 >> 8)),   u1b = decode_fp8_scaled(uchar(us1 >> 8));
        {
            half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            decode_e2m1_16_h4(uint2(gq1.x, gq1.y), gw0, gw1, gw2, gw3);
            decode_e2m1_16_h4(uint2(uq1.x, uq1.y), uw0, uw1, uw2, uw3);
            float4 a = float4(xr0[xb1 + 0]); float4 gp = a * float4(gw0), up = a * float4(uw0);
            a = float4(xr0[xb1 + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr0[xb1 + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr0[xb1 + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga0 = fma((gp.x + gp.y) + (gp.z + gp.w), g1a, ga0);
            ua0 = fma((up.x + up.y) + (up.z + up.w), u1a, ua0);
            a = float4(xr1[xb1 + 0]); gp = a * float4(gw0); up = a * float4(uw0);
            a = float4(xr1[xb1 + 1]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr1[xb1 + 2]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr1[xb1 + 3]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga1 = fma((gp.x + gp.y) + (gp.z + gp.w), g1a, ga1);
            ua1 = fma((up.x + up.y) + (up.z + up.w), u1a, ua1);
        }
        {
            half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            decode_e2m1_16_h4(uint2(gq1.z, gq1.w), gw0, gw1, gw2, gw3);
            decode_e2m1_16_h4(uint2(uq1.z, uq1.w), uw0, uw1, uw2, uw3);
            float4 a = float4(xr0[xb1 + 4]); float4 gp = a * float4(gw0), up = a * float4(uw0);
            a = float4(xr0[xb1 + 5]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr0[xb1 + 6]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr0[xb1 + 7]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga0 = fma((gp.x + gp.y) + (gp.z + gp.w), g1b, ga0);
            ua0 = fma((up.x + up.y) + (up.z + up.w), u1b, ua0);
            a = float4(xr1[xb1 + 4]); gp = a * float4(gw0); up = a * float4(uw0);
            a = float4(xr1[xb1 + 5]); gp = fma(a, float4(gw1), gp); up = fma(a, float4(uw1), up);
            a = float4(xr1[xb1 + 6]); gp = fma(a, float4(gw2), gp); up = fma(a, float4(uw2), up);
            a = float4(xr1[xb1 + 7]); gp = fma(a, float4(gw3), gp); up = fma(a, float4(uw3), up);
            ga1 = fma((gp.x + gp.y) + (gp.z + gp.w), g1b, ga1);
            ua1 = fma((up.x + up.y) + (up.z + up.w), u1b, ua1);
        }
    } else if ((D & 31) == 0) {
        int nblk32 = D >> 5;
        device const uint4* gw4 = (device const uint4*)gw;
        device const uint4* uw4 = (device const uint4*)uw;
        device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * ulong(nblk));
        device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * ulong(nblk));
        for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
            int xb = b32 << 3;
            uint4 gq = gw4[b32], uq = uw4[b32];
            ushort gs = gsf[b32], us = usf[b32];
            float ga_s = decode_fp8_scaled(uchar(gs & 255u)), ua_s = decode_fp8_scaled(uchar(us & 255u));
            float gb_s = decode_fp8_scaled(uchar(gs >> 8)),   ub_s = decode_fp8_scaled(uchar(us >> 8));
            float4 x0 = float4(xr0[xb + 0]), x1 = float4(xr0[xb + 1]), x2 = float4(xr0[xb + 2]), x3 = float4(xr0[xb + 3]);
            ga0 = fma(dot_e2m1_block16_reg(uint2(gq.x, gq.y), x0, x1, x2, x3), ga_s, ga0);
            ua0 = fma(dot_e2m1_block16_reg(uint2(uq.x, uq.y), x0, x1, x2, x3), ua_s, ua0);
            x0 = float4(xr0[xb + 4]); x1 = float4(xr0[xb + 5]); x2 = float4(xr0[xb + 6]); x3 = float4(xr0[xb + 7]);
            ga0 = fma(dot_e2m1_block16_reg(uint2(gq.z, gq.w), x0, x1, x2, x3), gb_s, ga0);
            ua0 = fma(dot_e2m1_block16_reg(uint2(uq.z, uq.w), x0, x1, x2, x3), ub_s, ua0);
            x0 = float4(xr1[xb + 0]); x1 = float4(xr1[xb + 1]); x2 = float4(xr1[xb + 2]); x3 = float4(xr1[xb + 3]);
            ga1 = fma(dot_e2m1_block16_reg(uint2(gq.x, gq.y), x0, x1, x2, x3), ga_s, ga1);
            ua1 = fma(dot_e2m1_block16_reg(uint2(uq.x, uq.y), x0, x1, x2, x3), ua_s, ua1);
            x0 = float4(xr1[xb + 4]); x1 = float4(xr1[xb + 5]); x2 = float4(xr1[xb + 6]); x3 = float4(xr1[xb + 7]);
            ga1 = fma(dot_e2m1_block16_reg(uint2(gq.z, gq.w), x0, x1, x2, x3), gb_s, ga1);
            ua1 = fma(dot_e2m1_block16_reg(uint2(uq.z, uq.w), x0, x1, x2, x3), ub_s, ua1);
        }
    } else {
        for (int blk = int(simd_lane); blk < nblk; blk += 32) {
            int xb = blk << 2;
            uint2 gq = ((device const uint2*)gw)[blk], uq = ((device const uint2*)uw)[blk];
            float gsc = decode_fp8_scaled(slab[d.gate_sf_off + ulong(row) * ulong(nblk) + ulong(blk)]);
            float usc = decode_fp8_scaled(slab[d.up_sf_off   + ulong(row) * ulong(nblk) + ulong(blk)]);
            float4 x0 = float4(xr0[xb]), x1 = float4(xr0[xb + 1]), x2 = float4(xr0[xb + 2]), x3 = float4(xr0[xb + 3]);
            ga0 = fma(dot_e2m1_block16_reg(gq, x0, x1, x2, x3), gsc, ga0);
            ua0 = fma(dot_e2m1_block16_reg(uq, x0, x1, x2, x3), usc, ua0);
            x0 = float4(xr1[xb]); x1 = float4(xr1[xb + 1]); x2 = float4(xr1[xb + 2]); x3 = float4(xr1[xb + 3]);
            ga1 = fma(dot_e2m1_block16_reg(gq, x0, x1, x2, x3), gsc, ga1);
            ua1 = fma(dot_e2m1_block16_reg(uq, x0, x1, x2, x3), usc, ua1);
        }
    }
    float gv0 = simd_sum(ga0) * d.gate_s2, uv0 = simd_sum(ua0) * d.up_s2;
    float gv1 = simd_sum(ga1) * d.gate_s2, uv1 = simd_sum(ua1) * d.up_s2;
    if (simd_lane == 0u) {
        mid[sl0 * ulong(I) + ulong(row)] = bfloat(silu_f(gv0) * uv0);
        mid[sl1 * ulong(I) + ulong(row)] = bfloat(silu_f(gv1) * uv1);
    }
}

/* 4-Row MLP-Pipelined NVFP4 Down-Park for cnt==2 shared experts (4 row DRAM loads BEFORE first simd_sum, 0-ULP!). */
static inline void moe_dn_2slots_mlp4_nvfp4_impl(
    device const bfloat* mid, device const uchar* slab, MoeDescNorm d,
    ulong sl0, ulong sl1, float wt0, float wt1, int n_base, int n_end, int D, int I,
    device float* partial_out, uint simd_lane)
{
    device const bfloat4* mr0 = (device const bfloat4*)(mid + sl0 * ulong(I));
    device const bfloat4* mr1 = (device const bfloat4*)(mid + sl1 * ulong(I));
    float ws0 = wt0 * d.down_s2;
    float ws1 = wt1 * d.down_s2;
    int nblk = I >> 4;
    if (nblk == 32) {
        int blk = int(simd_lane);
        int xb = blk << 2;
        bfloat4 a0 = mr0[xb + 0], a1 = mr0[xb + 1], a2 = mr0[xb + 2], a3 = mr0[xb + 3];
        bfloat4 b0 = mr1[xb + 0], b1 = mr1[xb + 1], b2 = mr1[xb + 2], b3 = mr1[xb + 3];
        ulong w_stride = ulong(I >> 1);
        ulong p0 = sl0 * ulong(D), p1 = sl1 * ulong(D);
        int row = n_base;
        for (; row + 3 < n_end; row += 4) {
            device const uint2* w0 = (device const uint2*)(slab + d.down_w_off + ulong(row + 0) * w_stride);
            device const uint2* w1 = (device const uint2*)(slab + d.down_w_off + ulong(row + 1) * w_stride);
            device const uint2* w2 = (device const uint2*)(slab + d.down_w_off + ulong(row + 2) * w_stride);
            device const uint2* w3 = (device const uint2*)(slab + d.down_w_off + ulong(row + 3) * w_stride);
            uint2 u0 = w0[blk], u1 = w1[blk], u2 = w2[blk], u3 = w3[blk];
            float s0 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 0) * 32ul + ulong(blk)]);
            float s1 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 1) * 32ul + ulong(blk)]);
            float s2 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 2) * 32ul + ulong(blk)]);
            float s3 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 3) * 32ul + ulong(blk)]);

            half4 dw0, dw1, dw2, dw3;
            decode_e2m1_16_h4(u0, dw0, dw1, dw2, dw3);
            float4 pa = fma(float4(a3), float4(dw3), fma(float4(a2), float4(dw2), fma(float4(a1), float4(dw1), float4(a0) * float4(dw0))));
            float4 pb = fma(float4(b3), float4(dw3), fma(float4(b2), float4(dw2), fma(float4(b1), float4(dw1), float4(b0) * float4(dw0))));
            float r0a = simd_sum(((pa.x + pa.y) + (pa.z + pa.w)) * s0);
            float r0b = simd_sum(((pb.x + pb.y) + (pb.z + pb.w)) * s0);
            decode_e2m1_16_h4(u1, dw0, dw1, dw2, dw3);
            pa = fma(float4(a3), float4(dw3), fma(float4(a2), float4(dw2), fma(float4(a1), float4(dw1), float4(a0) * float4(dw0))));
            pb = fma(float4(b3), float4(dw3), fma(float4(b2), float4(dw2), fma(float4(b1), float4(dw1), float4(b0) * float4(dw0))));
            float r1a = simd_sum(((pa.x + pa.y) + (pa.z + pa.w)) * s1);
            float r1b = simd_sum(((pb.x + pb.y) + (pb.z + pb.w)) * s1);
            decode_e2m1_16_h4(u2, dw0, dw1, dw2, dw3);
            pa = fma(float4(a3), float4(dw3), fma(float4(a2), float4(dw2), fma(float4(a1), float4(dw1), float4(a0) * float4(dw0))));
            pb = fma(float4(b3), float4(dw3), fma(float4(b2), float4(dw2), fma(float4(b1), float4(dw1), float4(b0) * float4(dw0))));
            float r2a = simd_sum(((pa.x + pa.y) + (pa.z + pa.w)) * s2);
            float r2b = simd_sum(((pb.x + pb.y) + (pb.z + pb.w)) * s2);
            decode_e2m1_16_h4(u3, dw0, dw1, dw2, dw3);
            pa = fma(float4(a3), float4(dw3), fma(float4(a2), float4(dw2), fma(float4(a1), float4(dw1), float4(a0) * float4(dw0))));
            pb = fma(float4(b3), float4(dw3), fma(float4(b2), float4(dw2), fma(float4(b1), float4(dw1), float4(b0) * float4(dw0))));
            float r3a = simd_sum(((pa.x + pa.y) + (pa.z + pa.w)) * s3);
            float r3b = simd_sum(((pb.x + pb.y) + (pb.z + pb.w)) * s3);
            if (simd_lane == 0u) {
                partial_out[p0 + ulong(row + 0)] = r0a * ws0; partial_out[p1 + ulong(row + 0)] = r0b * ws1;
                partial_out[p0 + ulong(row + 1)] = r1a * ws0; partial_out[p1 + ulong(row + 1)] = r1b * ws1;
                partial_out[p0 + ulong(row + 2)] = r2a * ws0; partial_out[p1 + ulong(row + 2)] = r2b * ws1;
                partial_out[p0 + ulong(row + 3)] = r3a * ws0; partial_out[p1 + ulong(row + 3)] = r3b * ws1;
            }
        }
        for (; row < n_end; ++row) {
            device const uint2* wr = (device const uint2*)(slab + d.down_w_off + ulong(row) * w_stride);
            uint2 u = wr[blk];
            float sc = decode_fp8_scaled(slab[d.down_sf_off + ulong(row) * 32ul + ulong(blk)]);
            float ra = simd_sum(dot_e2m1_block16_reg(u, float4(a0), float4(a1), float4(a2), float4(a3)) * sc);
            float rb = simd_sum(dot_e2m1_block16_reg(u, float4(b0), float4(b1), float4(b2), float4(b3)) * sc);
            if (simd_lane == 0u) {
                partial_out[p0 + ulong(row)] = ra * ws0;
                partial_out[p1 + ulong(row)] = rb * ws1;
            }
        }
        return;
    }
    device const bfloat4* mra[2] = { mr0, mr1 };
    for (int row = n_base; row < n_end; ++row) {
        float v[2];
        moe_proj_row_cnt_m<kFmtNvfp4, 2>(mra, slab, d.down_w_off, d.down_sf_off, row, I, 0, 0, simd_lane, v);
        if (simd_lane == 0u) {
            partial_out[sl0 * ulong(D) + ulong(row)] = v[0] * ws0;
            partial_out[sl1 * ulong(D) + ulong(row)] = v[1] * ws1;
        }
    }
}

/* Zero-spill register-chunked 2-slot helper for cnt>=4 (0 stack arrays, 0-ULP!). */
static inline void acc_e2m1_blk16_c2(
    uint2 q, float sc, int xb, bool has1,
    device const bfloat4* x0, device const bfloat4* x1,
    thread float& a0, thread float& a1)
{
    half4 w0, w1, w2, w3;
    decode_e2m1_16_h4(q, w0, w1, w2, w3);
    float4 p = fma(float4(x0[xb + 3]), float4(w3), fma(float4(x0[xb + 2]), float4(w2), fma(float4(x0[xb + 1]), float4(w1), float4(x0[xb + 0]) * float4(w0))));
    a0 = fma((p.x + p.y) + (p.z + p.w), sc, a0);
    if (has1) {
        p = fma(float4(x1[xb + 3]), float4(w3), fma(float4(x1[xb + 2]), float4(w2), fma(float4(x1[xb + 1]), float4(w1), float4(x1[xb + 0]) * float4(w0))));
        a1 = fma((p.x + p.y) + (p.z + p.w), sc, a1);
    }
}

static inline void dn_row_decode_once_cnt(
    uint2 u, float sc, int row, int xb, int cnt, int D, float down_s2,
    device const uchar* u_slots, device const bfloat* mid,
    device const float* topk_wts, device float* partial_out, uint simd_lane)
{
    half4 w0, w1, w2, w3;
    decode_e2m1_16_h4(u, w0, w1, w2, w3);
    for (int j = 0; j < cnt; ++j) {
        ulong sl = ulong(u_slots[j]);
        device const bfloat4* mr = (device const bfloat4*)(mid + sl * 512ul);
        float4 p4 = fma(float4(mr[xb + 3]), float4(w3),
                    fma(float4(mr[xb + 2]), float4(w2),
                    fma(float4(mr[xb + 1]), float4(w1),
                        float4(mr[xb + 0]) * float4(w0))));
        float v = simd_sum(((p4.x + p4.y) + (p4.z + p4.w)) * sc);
        if (simd_lane == 0u) partial_out[sl * ulong(D) + ulong(row)] = v * (topk_wts[sl] * down_s2);
    }
}

kernel void nvfp4_moe_uniq_gu_cnt1_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y), row = int(tgid.x * 4u + simd_id);
    if (b >= dedup->num_cnt1 || row >= p.I) return;
    int u = int(dedup->cnt1_u[b]);
    int slot = int(dedup->uniq_slots[u * 8]);
    moe_gu_1slot_1row_nvfp4_impl(x, slab, norm_desc_nvfp4(descs[dedup->uniq_eid[u]]),
                                 slot / p.top_k, ulong(slot) * ulong(p.I) + ulong(row),
                                 row, p.D, mid, simd_lane);
}

kernel void nvfp4_moe_uniq_gu_cnt2_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y), row = int(tgid.x * 4u + simd_id);
    if (b >= dedup->num_cnt2 || row >= p.I) return;
    int u = int(dedup->cnt2_u[b]);
    int s0 = int(dedup->uniq_slots[u * 8 + 0]);
    int s1 = int(dedup->uniq_slots[u * 8 + 1]);
    moe_gu_2slots_1row_nvfp4_impl(x, slab, norm_desc_nvfp4(descs[dedup->uniq_eid[u]]),
                                  ulong(s0), ulong(s1), s0 / p.top_k, s1 / p.top_k,
                                  row, p.D, p.I, mid, simd_lane);
}

static inline void acc_e2m1_1tok_m(
    float4 f0, float4 f1, float4 f2, float4 f3, float sc, int xb, int tok,
    device const bfloat4* x4, ulong d4, thread float& acc)
{
    ulong base = ulong(tok) * d4 + ulong(xb);
    float4 p = fma(float4(x4[base + 3u]), f3,
               fma(float4(x4[base + 2u]), f2,
               fma(float4(x4[base + 1u]), f1,
                   float4(x4[base + 0u]) * f0)));
    acc = fma((p.x + p.y) + (p.z + p.w), sc, acc);
}

/* Decode-once block-16 NVFP4 dot across up to 4 tokens (8 live acc regs -> 2x GPU occupancy, 0-ULP!). */
static inline void acc_e2m1_blk16_u4_m(
    uint2 q, float sc, int xb, int n, device const bfloat4* x4, ulong d4,
    int t0, int t1, int t2, int t3,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3)
{
    half4 w0, w1, w2, w3;
    decode_e2m1_16_h4(q, w0, w1, w2, w3);
    float4 f0 = float4(w0), f1 = float4(w1), f2 = float4(w2), f3 = float4(w3);
    acc_e2m1_1tok_m(f0, f1, f2, f3, sc, xb, t0, x4, d4, a0);
    if (n >= 2) acc_e2m1_1tok_m(f0, f1, f2, f3, sc, xb, t1, x4, d4, a1);
    if (n >= 3) acc_e2m1_1tok_m(f0, f1, f2, f3, sc, xb, t2, x4, d4, a2);
    if (n >= 4) acc_e2m1_1tok_m(f0, f1, f2, f3, sc, xb, t3, x4, d4, a3);
}

static inline void emit_moe_mid_1tok_m(
    ulong slot, int row, int I, float ga, float ua, float gate_s2, float up_s2,
    device bfloat* mid, uint simd_lane)
{
    float gv = simd_sum(ga) * gate_s2;
    float uv = simd_sum(ua) * up_s2;
    if (simd_lane == 0u) mid[slot * ulong(I) + ulong(row)] = bfloat(silu_f(gv) * uv);
}

/* Lean 4-token-chunked 1-Row/SG Decode-Once NVFP4 Gate+Up+SwiGLU for cnt=3..8 (low reg count -> max occupancy, 0-ULP!). */
kernel void nvfp4_moe_uniq_gu_multi_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device bfloat* mid [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y);
    if (b >= dedup->num_multi) return;
    int u = int(dedup->multi_u[b]);
    int c = min(dedup->uniq_cnt[u], 8);
    threadgroup int s_tok[8];
    threadgroup ulong s_slot[8];
    if (int(tid) < c) {
        ulong sl = ulong(dedup->uniq_slots[u * 8 + int(tid)]);
        s_slot[tid] = sl;
        s_tok[tid] = int(sl / ulong(p.top_k));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = int(tgid.x * 4u + simd_id);
    if (row >= p.I) return;
    MoeDescNorm d = norm_desc_nvfp4(descs[dedup->uniq_eid[u]]);
    device const bfloat4* x4 = (device const bfloat4*)x;
    ulong d4 = ulong(p.D >> 2);
    int nblk = p.D >> 4, nblk32 = p.D >> 5;
    bool aligned32 = ((p.D & 31) == 0);
    device const uint4* gw4 = (device const uint4*)(slab + d.gate_w_off + ulong(row) * ulong(p.D >> 1));
    device const uint4* uw4 = (device const uint4*)(slab + d.up_w_off   + ulong(row) * ulong(p.D >> 1));
    device const ushort* gsf = (device const ushort*)(slab + d.gate_sf_off + ulong(row) * ulong(nblk));
    device const ushort* usf = (device const ushort*)(slab + d.up_sf_off   + ulong(row) * ulong(nblk));

    for (int j0 = 0; j0 < c; j0 += 4) {
        int n = min(4, c - j0);
        int t0 = s_tok[j0 + 0];
        int t1 = (n >= 2) ? s_tok[j0 + 1] : t0;
        int t2 = (n >= 3) ? s_tok[j0 + 2] : t0;
        int t3 = (n >= 4) ? s_tok[j0 + 3] : t0;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        if (aligned32) {
            for (int b32 = int(simd_lane); b32 < nblk32; b32 += 32) {
                uint4 gq = gw4[b32], uq = uw4[b32];
                ushort gs = gsf[b32], us = usf[b32];
                int xb = b32 << 3;
                acc_e2m1_blk16_u4_m(uint2(gq.x, gq.y), decode_fp8_scaled(uchar(gs & 255u)), xb + 0, n, x4, d4, t0, t1, t2, t3, g0, g1, g2, g3);
                acc_e2m1_blk16_u4_m(uint2(uq.x, uq.y), decode_fp8_scaled(uchar(us & 255u)), xb + 0, n, x4, d4, t0, t1, t2, t3, u0, u1, u2, u3);
                acc_e2m1_blk16_u4_m(uint2(gq.z, gq.w), decode_fp8_scaled(uchar(gs >> 8)),   xb + 4, n, x4, d4, t0, t1, t2, t3, g0, g1, g2, g3);
                acc_e2m1_blk16_u4_m(uint2(uq.z, uq.w), decode_fp8_scaled(uchar(us >> 8)),   xb + 4, n, x4, d4, t0, t1, t2, t3, u0, u1, u2, u3);
            }
        } else {
            device const uint2* gw2 = (device const uint2*)gw4;
            device const uint2* uw2 = (device const uint2*)uw4;
            device const uchar* gsf1 = (device const uchar*)gsf;
            device const uchar* usf1 = (device const uchar*)usf;
            for (int blk = int(simd_lane); blk < nblk; blk += 32) {
                int xb = blk << 2;
                acc_e2m1_blk16_u4_m(gw2[blk], decode_fp8_scaled(gsf1[blk]), xb, n, x4, d4, t0, t1, t2, t3, g0, g1, g2, g3);
                acc_e2m1_blk16_u4_m(uw2[blk], decode_fp8_scaled(usf1[blk]), xb, n, x4, d4, t0, t1, t2, t3, u0, u1, u2, u3);
            }
        }
        emit_moe_mid_1tok_m(s_slot[j0 + 0], row, p.I, g0, u0, d.gate_s2, d.up_s2, mid, simd_lane);
        if (n >= 2) emit_moe_mid_1tok_m(s_slot[j0 + 1], row, p.I, g1, u1, d.gate_s2, d.up_s2, mid, simd_lane);
        if (n >= 3) emit_moe_mid_1tok_m(s_slot[j0 + 2], row, p.I, g2, u2, d.gate_s2, d.up_s2, mid, simd_lane);
        if (n >= 4) emit_moe_mid_1tok_m(s_slot[j0 + 3], row, p.I, g3, u3, d.gate_s2, d.up_s2, mid, simd_lane);
    }
}

kernel void nvfp4_moe_uniq_dn_cnt1_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],
    constant MoeNvfp4Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y), n_base = int((tgid.x * 4u + simd_id) * 8u);
    if (b >= dedup->num_cnt1 || n_base >= p.D) return;
    int u = int(dedup->cnt1_u[b]);
    ulong slot = ulong(dedup->uniq_slots[u * 8]);
    float wt = topk_wts[slot];
    int n_end = min(n_base + 8, p.D);
    if (wt == 0.0f) {
        if (simd_lane == 0u) {
            for (int r = n_base; r < n_end; ++r) partial_out[slot * ulong(p.D) + ulong(r)] = 0.0f;
        }
        return;
    }
    moe_dn_1slot_mlp4_nvfp4_impl(mid, slab, norm_desc_nvfp4(descs[dedup->uniq_eid[u]]),
                                 slot, wt, n_base, n_end, p.D, p.I, partial_out, simd_lane);
}

kernel void nvfp4_moe_uniq_dn_cnt2_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],
    constant MoeNvfp4Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y), n_base = int((tgid.x * 4u + simd_id) * 8u);
    if (b >= dedup->num_cnt2 || n_base >= p.D) return;
    int u = int(dedup->cnt2_u[b]);
    ulong s0 = ulong(dedup->uniq_slots[u * 8 + 0]);
    ulong s1 = ulong(dedup->uniq_slots[u * 8 + 1]);
    moe_dn_2slots_mlp4_nvfp4_impl(mid, slab, norm_desc_nvfp4(descs[dedup->uniq_eid[u]]),
                                  s0, s1, topk_wts[s0], topk_wts[s1],
                                  n_base, min(n_base + 8, p.D), p.D, p.I, partial_out, simd_lane);
}

/* Zero-TG-bloat 4-row MLP + 4-token ILP-pipelined decode-once NVFP4 Down-Park for cnt=3..8 (96B TG mem, 0-ULP!). */
static inline float dn_1tok_dot16_m(
    float4 f0, float4 f1, float4 f2, float4 f3, float sc, ulong sl, int xb, device const bfloat4* mid4)
{
    ulong mb = sl * 128ul + ulong(xb);
    float4 p4 = fma(float4(mid4[mb + 3u]), f3,
                fma(float4(mid4[mb + 2u]), f2,
                fma(float4(mid4[mb + 1u]), f1,
                    float4(mid4[mb + 0u]) * f0)));
    return ((p4.x + p4.y) + (p4.z + p4.w)) * sc;
}

static inline void dn_row_l1_cnt_m(
    uint2 u, float sc, int row, int xb, int c, int D,
    device const bfloat4* mid4, threadgroup const ulong* s_slot,
    threadgroup const float* s_ws, device float* partial_out, uint simd_lane)
{
    half4 w0, w1, w2, w3;
    decode_e2m1_16_h4(u, w0, w1, w2, w3);
    float4 f0 = float4(w0), f1 = float4(w1), f2 = float4(w2), f3 = float4(w3);
    int j = 0;
    for (; j + 3 < c; j += 4) {
        ulong sl0 = s_slot[j + 0], sl1 = s_slot[j + 1], sl2 = s_slot[j + 2], sl3 = s_slot[j + 3];
        float d0 = dn_1tok_dot16_m(f0, f1, f2, f3, sc, sl0, xb, mid4);
        float d1 = dn_1tok_dot16_m(f0, f1, f2, f3, sc, sl1, xb, mid4);
        float d2 = dn_1tok_dot16_m(f0, f1, f2, f3, sc, sl2, xb, mid4);
        float d3 = dn_1tok_dot16_m(f0, f1, f2, f3, sc, sl3, xb, mid4);
        float v0 = simd_sum(d0);
        float v1 = simd_sum(d1);
        float v2 = simd_sum(d2);
        float v3 = simd_sum(d3);
        if (simd_lane == 0u) {
            partial_out[sl0 * ulong(D) + ulong(row)] = v0 * s_ws[j + 0];
            partial_out[sl1 * ulong(D) + ulong(row)] = v1 * s_ws[j + 1];
            partial_out[sl2 * ulong(D) + ulong(row)] = v2 * s_ws[j + 2];
            partial_out[sl3 * ulong(D) + ulong(row)] = v3 * s_ws[j + 3];
        }
    }
    for (; j < c; ++j) {
        ulong sl = s_slot[j];
        float v = simd_sum(dn_1tok_dot16_m(f0, f1, f2, f3, sc, sl, xb, mid4));
        if (simd_lane == 0u) partial_out[sl * ulong(D) + ulong(row)] = v * s_ws[j];
    }
}

kernel void nvfp4_moe_uniq_dn_multi_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],
    constant MoeNvfp4Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int b = int(tgid.y);
    if (b >= dedup->num_multi) return;
    int u = int(dedup->multi_u[b]);
    int c = min(dedup->uniq_cnt[u], 8);
    MoeDescNorm d = norm_desc_nvfp4(descs[dedup->uniq_eid[u]]);

    if (p.I == 512) {
        threadgroup ulong s_slot[8];
        threadgroup float s_ws[8];
        if (int(tid) < c) {
            ulong sl = ulong(dedup->uniq_slots[u * 8 + int(tid)]);
            s_slot[tid] = sl;
            s_ws[tid] = topk_wts[sl] * d.down_s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_base = int((tgid.x * 4u + simd_id) * 4u);
        if (n_base >= p.D) return;
        int n_end = min(n_base + 4, p.D);
        int blk = int(simd_lane);
        int xb = blk << 2;
        device const bfloat4* mid4 = (device const bfloat4*)mid;
        int row = n_base;
        if (row + 3 < n_end) {
            uint2 u0 = ((device const uint2*)(slab + d.down_w_off + ulong(row + 0) * 256ul))[blk];
            uint2 u1 = ((device const uint2*)(slab + d.down_w_off + ulong(row + 1) * 256ul))[blk];
            uint2 u2 = ((device const uint2*)(slab + d.down_w_off + ulong(row + 2) * 256ul))[blk];
            uint2 u3 = ((device const uint2*)(slab + d.down_w_off + ulong(row + 3) * 256ul))[blk];
            float s0 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 0) * 32ul + ulong(blk)]);
            float s1 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 1) * 32ul + ulong(blk)]);
            float s2 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 2) * 32ul + ulong(blk)]);
            float s3 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row + 3) * 32ul + ulong(blk)]);
            dn_row_l1_cnt_m(u0, s0, row + 0, xb, c, p.D, mid4, s_slot, s_ws, partial_out, simd_lane);
            dn_row_l1_cnt_m(u1, s1, row + 1, xb, c, p.D, mid4, s_slot, s_ws, partial_out, simd_lane);
            dn_row_l1_cnt_m(u2, s2, row + 2, xb, c, p.D, mid4, s_slot, s_ws, partial_out, simd_lane);
            dn_row_l1_cnt_m(u3, s3, row + 3, xb, c, p.D, mid4, s_slot, s_ws, partial_out, simd_lane);
            return;
        }
        for (; row < n_end; ++row) {
            uint2 u0 = ((device const uint2*)(slab + d.down_w_off + ulong(row) * 256ul))[blk];
            float s0 = decode_fp8_scaled(slab[d.down_sf_off + ulong(row) * 32ul + ulong(blk)]);
            dn_row_l1_cnt_m(u0, s0, row, xb, c, p.D, mid4, s_slot, s_ws, partial_out, simd_lane);
        }
        return;
    }

    int n_base = int((tgid.x * 4u + simd_id) * 4u);
    if (n_base >= p.D) return;
    int n_end = min(n_base + 4, p.D);
    device const uchar* u_slots = dedup->uniq_slots + u * 8;
    for (int j = 0; j < c; ++j) {
        ulong sl = ulong(u_slots[j]);
        float wt = topk_wts[sl];
        if (wt == 0.0f) {
            if (simd_lane == 0u) {
                for (int r = n_base; r < n_end; ++r) partial_out[sl * ulong(p.D) + ulong(r)] = 0.0f;
            }
            continue;
        }
        moe_dn_1slot_mlp4_nvfp4_impl(mid, slab, d, sl, wt, n_base, n_end, p.D, p.I, partial_out, simd_lane);
    }
}

template <typename FVec, typename BfVec, int SHIFT>
static inline void nvfp4_moe_reduce_impl(
    device const FVec* partial_out, device const int* topk_ids,
    device const float* topk_wts, device BfVec* out, constant MoeSplitParams& p, uint2 gid)
{
    int d = int(gid.x), t = int(gid.y), Ds = p.D >> SHIFT;
    if (d >= Ds || t >= p.T) return;
    FVec sum = FVec(0.0f);
    for (int k = 0; k < p.top_k; ++k) {
        ulong slot = ulong(t) * ulong(p.top_k) + ulong(k);
        if (topk_wts[slot] == 0.0f || (p.phase == 0 && topk_ids[slot] < 0)) continue;
        sum += partial_out[slot * ulong(Ds) + ulong(d)];
    }
    out[ulong(t) * ulong(Ds) + ulong(d)] = BfVec(sum);
}

kernel void nvfp4_moe_reduce_k(
    device const float* partial_out [[buffer(0)]], device const int* topk_ids [[buffer(1)]],
    device const float* topk_wts [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant MoeSplitParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    nvfp4_moe_reduce_impl<float, bfloat, 0>(partial_out, topk_ids, topk_wts, out, p, gid);
}

kernel void nvfp4_moe_reduce_vec4_k(
    device const float4* partial_out [[buffer(0)]], device const int* topk_ids [[buffer(1)]],
    device const float* topk_wts [[buffer(2)]], device bfloat4* out [[buffer(3)]],
    constant MoeSplitParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    nvfp4_moe_reduce_impl<float4, bfloat4, 2>(partial_out, topk_ids, topk_wts, out, p, gid);
}

kernel void nvfp4_moe_group_sort_k(
    device const int* topk_ids [[buffer(0)]], device int* d_cnt [[buffer(1)]],
    device int* d_off [[buffer(2)]], device uint* d_pairs [[buffer(3)]],
    constant MoeGroupParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_int s_cnt[512], s_cur[512];
    for (int e = int(tid); e < p.E; e += 256) atomic_store_explicit(&s_cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int total = p.T * p.top_k;
    for (int i = int(tid); i < total; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < p.E) atomic_fetch_add_explicit(&s_cnt[eid], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int acc = 0;
        for (int e = 0; e < p.E; ++e) {
            int c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            d_cnt[e] = c; d_off[e] = acc;
            atomic_store_explicit(&s_cur[e], acc, memory_order_relaxed);
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < total; i += 256) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < p.E) {
            int pos = atomic_fetch_add_explicit(&s_cur[eid], 1, memory_order_relaxed);
            uint t = uint(i / p.top_k), k = uint(i - int(t) * p.top_k);
            d_pairs[pos] = (t << 8) | (k & 0xFFu);
        }
    }
}

kernel void nvfp4_moe_grouped_gate_up_swiglu_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],
    device bfloat* mid [[buffer(6)]], constant MoeGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 32;
    if (cnt <= 0 || n0 >= p.I) return;
    threadgroup bfloat Xs[8 * 32], Wg[32 * 32], Wu[32 * 32];
    threadgroup float Gout[8 * 32], Uout[8 * 32];
    threadgroup int s_t[8], s_k[8];
    moe_grouped_gu_sg_impl<kFmtNvfp4>(x, slab, norm_desc_nvfp4(descs[eid]), cnt, d_off[eid], d_pairs, mid,
                                      Xs, Wg, Wu, Gout, Uout, s_t, s_k, p.top_k, p.D, p.I, 0, 0, n0, tid, simd_id);
}

kernel void nvfp4_moe_grouped_down_park_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],
    device const float* topk_wts [[buffer(6)]], device float* partial_out [[buffer(7)]],
    constant MoeGroupParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;
    if (cnt <= 0 || n0 >= p.D) return;
    threadgroup bfloat Ms[8 * 32], Wd[32 * 64]; threadgroup float Dout[8 * 64];
    threadgroup int s_slot[8]; threadgroup float s_wt[8];
    moe_grouped_dn_sg_impl<kFmtNvfp4>(mid, slab, norm_desc_nvfp4(descs[eid]), cnt, d_off[eid], d_pairs, topk_wts, partial_out,
                                      Ms, Wd, Dout, s_slot, s_wt, p.top_k, p.D, p.I, 0, 0, n0, tid, simd_id);
}

#if LOOM_HAS_MPP_MATMUL2D
kernel void nvfp4_moe_grouped_gate_up_mpp_k(
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],
    device bfloat* mid [[buffer(6)]], constant MoeGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;
    if (cnt <= 0 || n0 >= p.I) return;
    threadgroup bfloat Xs[16 * 32], Wg[64 * 32], Wu[64 * 32];
    threadgroup int s_t[16]; threadgroup ulong s_slot[16];
    moe_grouped_gu_mpp_impl<kFmtNvfp4>(x, slab, norm_desc_nvfp4(descs[eid]), cnt, d_off[eid], d_pairs, mid,
                                       Xs, Wg, Wu, s_t, s_slot, p.top_k, p.D, p.I, 0, 0, n0, tid, simd_lane, simd_id);
}

kernel void nvfp4_moe_grouped_down_mpp_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],
    device const float* topk_wts [[buffer(6)]], device float* partial_out [[buffer(7)]],
    constant MoeGroupParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;
    if (cnt <= 0 || n0 >= p.D) return;
    threadgroup bfloat Ms[16 * 32], Wd[64 * 32];
    threadgroup ulong s_slot[16]; threadgroup float s_wt[16];
    moe_grouped_dn_mpp_impl<kFmtNvfp4>(mid, slab, norm_desc_nvfp4(descs[eid]), cnt, d_off[eid], d_pairs, topk_wts, partial_out,
                                       Ms, Wd, s_slot, s_wt, p.top_k, p.D, p.I, 0, 0, n0, tid, simd_lane, simd_id);
}
#endif

kernel void nvfp4_moe_down_split_k(
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],
    device const MetalExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant MoeSplitParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    nvfp4_moe_down_accum_split_impl<true>(mid, slab, descs, topk_ids, topk_wts, partial_out, out, p.T, p.top_k, p.D, p.I, p.phase, tgid, simd_lane, simd_id);
}

/* ---- Stacked BF16 MoE (Qwen4 MTP layer) ---- */

kernel void bf16_moe_gate_up_swiglu_k(
    device const bfloat* x [[buffer(0)]], device const bfloat* gate_up [[buffer(1)]],
    device const int* topk_ids [[buffer(2)]], device bfloat* mid [[buffer(3)]],
    constant MoeNvfp4Params& p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int n_base = int((tgid.x * 4u + simd_id) * 2u), k_idx = int(tgid.y), t = int(tgid.z);
    if (n_base >= p.I || k_idx >= p.top_k || t >= p.T) return;
    bool has1 = (n_base + 1 < p.I);
    ulong mid_base = (ulong(t) * ulong(p.top_k) + ulong(k_idx)) * ulong(p.I) + ulong(n_base);
    int eid = topk_ids[t * p.top_k + k_idx];
    if (eid < 0) {
        if (simd_lane == 0u) { mid[mid_base] = bfloat(0.0f); if (has1) mid[mid_base + 1u] = bfloat(0.0f); }
        return;
    }
    ulong exp_stride = ulong(2 * p.I) * ulong(p.D);
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(t) * ulong(p.D));
    device const bfloat4* g0 = (device const bfloat4*)(gate_up + ulong(eid) * exp_stride + ulong(n_base) * ulong(p.D));
    device const bfloat4* u0 = (device const bfloat4*)(gate_up + ulong(eid) * exp_stride + ulong(p.I + n_base) * ulong(p.D));
    device const bfloat4* g1 = has1 ? (g0 + (p.D >> 2)) : g0;
    device const bfloat4* u1 = has1 ? (u0 + (p.D >> 2)) : u0;
    int D8 = p.D >> 3;
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (int j8 = int(simd_lane); j8 < D8; j8 += 32) {
        int j4 = j8 << 1;
        float4 xv0 = float4(xr4[j4]), xv1 = float4(xr4[j4 + 1]);
        ga0 += dot(xv0, float4(g0[j4])) + dot(xv1, float4(g0[j4 + 1]));
        ua0 += dot(xv0, float4(u0[j4])) + dot(xv1, float4(u0[j4 + 1]));
        if (has1) {
            ga1 += dot(xv0, float4(g1[j4])) + dot(xv1, float4(g1[j4 + 1]));
            ua1 += dot(xv0, float4(u1[j4])) + dot(xv1, float4(u1[j4 + 1]));
        }
    }
    float gv0 = simd_sum(ga0), uv0 = simd_sum(ua0);
    float gv1 = has1 ? simd_sum(ga1) : 0.0f, uv1 = has1 ? simd_sum(ua1) : 0.0f;
    if (simd_lane == 0u) {
        mid[mid_base] = bfloat(silu_f(gv0) * uv0);
        if (has1) mid[mid_base + 1u] = bfloat(silu_f(gv1) * uv1);
    }
}

kernel void bf16_moe_down_accum_k(
    device const bfloat* mid [[buffer(0)]], device const bfloat* down [[buffer(1)]],
    device const int* topk_ids [[buffer(2)]], device const float* topk_wts [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant MoeNvfp4Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int n_base = int((tgid.x * 4u + simd_id) * 2u), t = int(tgid.y);
    if (n_base >= p.D || t >= p.T) return;
    bool has1 = (n_base + 1 < p.D);
    ulong exp_stride = ulong(p.D) * ulong(p.I);
    int I8 = p.I >> 3;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int k_idx = 0; k_idx < p.top_k; ++k_idx) {
        int eid = topk_ids[t * p.top_k + k_idx];
        float wt = topk_wts[t * p.top_k + k_idx];
        if (eid < 0 || wt == 0.0f) continue;
        device const bfloat4* mr4 = (device const bfloat4*)(mid + (ulong(t) * ulong(p.top_k) + ulong(k_idx)) * ulong(p.I));
        device const bfloat4* d0 = (device const bfloat4*)(down + ulong(eid) * exp_stride + ulong(n_base) * ulong(p.I));
        device const bfloat4* d1 = has1 ? (d0 + (p.I >> 2)) : d0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int j8 = int(simd_lane); j8 < I8; j8 += 32) {
            int j4 = j8 << 1;
            float4 mv0 = float4(mr4[j4]), mv1 = float4(mr4[j4 + 1]);
            a0 += dot(mv0, float4(d0[j4])) + dot(mv1, float4(d0[j4 + 1]));
            if (has1) a1 += dot(mv0, float4(d1[j4])) + dot(mv1, float4(d1[j4 + 1]));
        }
        tot0 += simd_sum(a0) * wt;
        if (has1) tot1 += simd_sum(a1) * wt;
    }
    if (simd_lane == 0u) {
        ulong out_base = ulong(t) * ulong(p.D) + ulong(n_base);
        out[out_base] = bfloat(tot0);
        if (has1) out[out_base + 1u] = bfloat(tot1);
    }
}

/* ---- Exported Native FP8 MoE Kernels (Block-128x128 & Group-32) ---- */

#define DEFINE_FP8_MOE_KERNELS(TAG, FMT)                                                                            \
kernel void fp8_moe_gate_up_swiglu_##TAG##_k(                                                                       \
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                   \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],                 \
    device bfloat* mid [[buffer(4)]], constant MoeFp8Params& p [[buffer(5)]],                                       \
    uint3 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                              \
    int n_base = int((tgid.x * 4u + simd_id) * 2u), t = int(tgid.y), k_idx = int(tgid.z);                           \
    if (n_base >= p.I || k_idx >= p.top_k || t >= p.T) return;                                                      \
    int eid = topk_ids[t * p.top_k + k_idx];                                                                        \
    if (eid < 0) return;                                                                                            \
    ulong mid_base = (ulong(t) * ulong(p.top_k) + ulong(k_idx)) * ulong(p.I) + ulong(n_base);                       \
    moe_gu_1slot_2rows_impl<FMT>(x, slab, norm_desc_fp8(descs[eid]), t, mid_base, n_base, p.D, p.I, p.bm, p.bk, mid, simd_lane); \
}                                                                                                                   \
kernel void fp8_moe_down_park_##TAG##_k(                                                                            \
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                 \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* topk_ids [[buffer(3)]],                 \
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],                            \
    constant MoeFp8Params& p [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],                            \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {                \
    int n_base = int((tgid.x * 4u + simd_id) * 2u), t = int(tgid.y), k_idx = int(tgid.z);                           \
    if (n_base >= p.D || t >= p.T || k_idx >= p.top_k) return;                                                      \
    ulong slot = ulong(t) * ulong(p.top_k) + ulong(k_idx);                                                          \
    int eid = topk_ids[slot]; float wt = topk_wts[slot];                                                            \
    if (eid < 0 || wt == 0.0f) return;                                                                              \
    moe_down_park_2rows_impl<FMT>(mid, slab, norm_desc_fp8(descs[eid]), slot, wt, n_base, p.D, p.I, p.bm, p.bk, partial_out, simd_lane); \
}                                                                                                                   \
kernel void fp8_moe_uniq_gate_up_##TAG##_k(                                                                         \
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                   \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],         \
    device bfloat* mid [[buffer(4)]], constant MoeFp8Params& p [[buffer(5)]],                                       \
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                              \
    int u = int(tgid.y), n_base = int((tgid.x * 4u + simd_id) * 2u);                                                \
    if (u >= dedup->num_uniq || n_base >= p.I) return;                                                              \
    moe_uniq_gu_dispatch<FMT>(x, slab, norm_desc_fp8(descs[dedup->uniq_eid[u]]),                                    \
                              dedup->uniq_slots + u * 8, dedup->uniq_cnt[u], mid, p.top_k, p.D, p.I, p.bm, p.bk, n_base, simd_lane); \
}                                                                                                                   \
kernel void fp8_moe_uniq_down_park_##TAG##_k(                                                                       \
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                 \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const MoeSmallTDedup* dedup [[buffer(3)]],         \
    device const float* topk_wts [[buffer(4)]], device float* partial_out [[buffer(5)]],                            \
    constant MoeFp8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],                            \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {                \
    int u = int(tgid.y), n_base = int((tgid.x * 4u + simd_id) * 4u);                                                \
    if (u >= dedup->num_uniq || n_base >= p.D) return;                                                              \
    moe_uniq_dn_dispatch<FMT>(mid, slab, norm_desc_fp8(descs[dedup->uniq_eid[u]]),                                  \
                              dedup->uniq_slots + u * 8, dedup->uniq_cnt[u], topk_wts, partial_out, p.top_k, p.D, p.I, p.bm, p.bk, n_base, simd_lane); \
}                                                                                                                   \
kernel void fp8_moe_grouped_gate_up_##TAG##_k(                                                                      \
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                   \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],                    \
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],                                \
    device bfloat* mid [[buffer(6)]], constant MoeFp8GroupParams& p [[buffer(7)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                          \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                              \
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 32;                                                 \
    if (cnt <= 0 || n0 >= p.I) return;                                                                              \
    threadgroup bfloat Xs[8 * 32], Wg[32 * 32], Wu[32 * 32]; threadgroup float Gout[8 * 32], Uout[8 * 32];          \
    threadgroup int s_t[8], s_k[8];                                                                                 \
    moe_grouped_gu_sg_impl<FMT>(x, slab, norm_desc_fp8(descs[eid]), cnt, d_off[eid], d_pairs, mid,                  \
                                Xs, Wg, Wu, Gout, Uout, s_t, s_k, p.top_k, p.D, p.I, p.bm, p.bk, n0, tid, simd_id); \
}                                                                                                                   \
kernel void fp8_moe_grouped_down_##TAG##_k(                                                                         \
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                 \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],                    \
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],                                \
    device const float* topk_wts [[buffer(6)]], device float* partial_out [[buffer(7)]],                            \
    constant MoeFp8GroupParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],                       \
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {                    \
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;                                                 \
    if (cnt <= 0 || n0 >= p.D) return;                                                                              \
    threadgroup bfloat Ms[8 * 32], Wd[32 * 64]; threadgroup float Dout[8 * 64];                                     \
    threadgroup int s_slot[8]; threadgroup float s_wt[8];                                                           \
    moe_grouped_dn_sg_impl<FMT>(mid, slab, norm_desc_fp8(descs[eid]), cnt, d_off[eid], d_pairs, topk_wts, partial_out, \
                                Ms, Wd, Dout, s_slot, s_wt, p.top_k, p.D, p.I, p.bm, p.bk, n0, tid, simd_id);       \
}

DEFINE_FP8_MOE_KERNELS(blk, kFmtFp8Blk)
DEFINE_FP8_MOE_KERNELS(g32, kFmtFp8G32)
#undef DEFINE_FP8_MOE_KERNELS

#if LOOM_HAS_MPP_MATMUL2D
#define DEFINE_FP8_MOE_MPP(TAG, FMT)                                                                                \
kernel void fp8_moe_grouped_gate_up_mpp_##TAG##_k(                                                                  \
    device const bfloat* x [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                   \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],                    \
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],                                \
    device bfloat* mid [[buffer(6)]], constant MoeFp8GroupParams& p [[buffer(7)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                          \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {                \
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;                                                 \
    if (cnt <= 0 || n0 >= p.I) return;                                                                              \
    threadgroup bfloat Xs[16 * 32], Wg[64 * 32], Wu[64 * 32]; threadgroup int s_t[16]; threadgroup ulong s_slot[16]; \
    moe_grouped_gu_mpp_impl<FMT>(x, slab, norm_desc_fp8(descs[eid]), cnt, d_off[eid], d_pairs, mid,                 \
                                 Xs, Wg, Wu, s_t, s_slot, p.top_k, p.D, p.I, p.bm, p.bk, n0, tid, simd_lane, simd_id); \
}                                                                                                                   \
kernel void fp8_moe_grouped_down_mpp_##TAG##_k(                                                                     \
    device const bfloat* mid [[buffer(0)]], device const uchar* slab [[buffer(1)]],                                 \
    device const MetalFp8ExpertDesc* descs [[buffer(2)]], device const int* d_cnt [[buffer(3)]],                    \
    device const int* d_off [[buffer(4)]], device const uint* d_pairs [[buffer(5)]],                                \
    device const float* topk_wts [[buffer(6)]], device float* partial_out [[buffer(7)]],                            \
    constant MoeFp8GroupParams& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],                       \
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],                         \
    uint simd_id [[simdgroup_index_in_threadgroup]]) {                                                              \
    int eid = int(tgid.y), cnt = d_cnt[eid], n0 = int(tgid.x) * 64;                                                 \
    if (cnt <= 0 || n0 >= p.D) return;                                                                              \
    threadgroup bfloat Ms[16 * 32], Wd[64 * 32]; threadgroup ulong s_slot[16]; threadgroup float s_wt[16];          \
    moe_grouped_dn_mpp_impl<FMT>(mid, slab, norm_desc_fp8(descs[eid]), cnt, d_off[eid], d_pairs, topk_wts, partial_out, \
                                 Ms, Wd, s_slot, s_wt, p.top_k, p.D, p.I, p.bm, p.bk, n0, tid, simd_lane, simd_id); \
}

DEFINE_FP8_MOE_MPP(blk, kFmtFp8Blk)
DEFINE_FP8_MOE_MPP(g32, kFmtFp8G32)
#undef DEFINE_FP8_MOE_MPP
#endif
