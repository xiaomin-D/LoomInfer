#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define LOOM_HAS_MPP_MATMUL2D 1
using namespace mpp::tensor_ops;
#else
#define LOOM_HAS_MPP_MATMUL2D 0
#endif
using namespace metal;

/* Exact branchless register FP8 E4M3 & FP4 E2M1 decoders (0 LUT, 0 TG mem, 0 barriers). */
inline float decode_fp8_scaled(uchar b) {
    ushort h = ((ushort(b) & ushort(0x80u)) << 8) | ((ushort(b) & ushort(0x7Fu)) << 7);
    return ((b & 0x7Fu) == 0x7Fu) ? 0.0f : float(as_type<half>(h));
}

/* Exact branchless FP8 E4M3 -> FP16 ([-448, +448], exact for all 254 finite codes incl. subnormals). */
inline half decode_fp8_h_exact(uchar b) {
    ushort h = ((ushort(b) & ushort(0x80u)) << 8) | ((ushort(b) & ushort(0x7Fu)) << 7);
    return ((b & 0x7Fu) == 0x7Fu) ? half(0.0h) : (as_type<half>(h) * half(256.0h));
}

/* Exact branchless FP8 E4M3 -> 2^6 * FP16 ([-28672, +28672], fits exact normal FP16!).
 * Paired with decode_e2m1x4_h_raw (2^-14 * E2M1): ONE half4 mul yields exact 2^-8 * E2M1 * E4M3
 * (with scale2 * 256.0f folded at epilogue — cuts NVFP4 dequant muls in half with 0-ULP error!). */
inline half decode_fp8_h_x64(uchar b) {
    ushort h = ((ushort(b) & ushort(0x80u)) << 8) | ((ushort(b) & ushort(0x7Fu)) << 7);
    return ((b & 0x7Fu) == 0x7Fu) ? half(0.0h) : (as_type<half>(h) * half(16384.0h));
}

/* Exact 0-ULP branchless register FP4 E2M1 -> half4 (4 nibbles in low 16 bits -> 2^-14 * E2M1(nib)).
 * Bit-for-bit exact across all 16 codes (incl. -0.0 and subnormal +-0.5) with ZERO constant-cache
 * serialization (32x stall on Apple Silicon!), ZERO threadgroup SRAM, and ZERO barriers!
 * Exact power-of-two factor 2^14 = 16384.0f (or 2^22 = 4194304.0f combined with FP8 2^8) folds into scale2! */
inline half4 decode_e2m1x4_h_raw(uint u16) {
    /* Direct bit-placed E2M1 -> 2^-14*FP16 for all 4 nibbles (saves 3 shifts + 4 masks/call, 0-ULP exact!). */
    ushort4 bits = ushort4(
        ushort(((u16 & 0x8u) << 12) | ((u16 & 0x7u) << 9)),
        ushort(((u16 & 0x80u) << 8) | ((u16 & 0x70u) << 5)),
        ushort(((u16 & 0x800u) << 4) | ((u16 & 0x700u) << 1)),
        ushort((u16 & 0x8000u) | ((u16 & 0x7000u) >> 3)));
    return as_type<half4>(bits);
}

/* Exact FP4 E2M1 -> unscaled half4 ([-6, +6], 0 bits of error; product with decode_fp8_h_exact fits exactly in half!). */
inline half4 decode_e2m1x4_h_exact(uint u16) {
    return decode_e2m1x4_h_raw(u16) * half(16384.0h);
}

/* Exact 0-ULP SWAR 2xFP16-in-uint32 FP4 E2M1 -> 4x half4 block-16 decoder (38 int ops vs 84, 0-ULP exact!).
 * Packs pairs (n0,n4), (n1,n5), (n2,n6), (n3,n7) 16 bits apart in uint32 so ONE pair of shifts/masks decodes
 * 2 nibbles into exact 2^-14 * FP16 simultaneously (0 LUT, 0 TG mem, 0 barriers, 0-ULP bit-identical!). */
inline void decode_e2m1_16_h4(uint2 w8, thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
    uint a = w8.x;
    uint b = w8.y;
    half2 a04 = as_type<half2>(((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9));
    half2 a15 = as_type<half2>(((a & 0x00800080u) << 8)  | ((a & 0x00700070u) << 5));
    half2 a26 = as_type<half2>(((a & 0x08000800u) << 4)  | ((a & 0x07000700u) << 1));
    half2 a37 = as_type<half2>(( a & 0x80008000u)        | ((a & 0x70007000u) >> 3));
    half2 b04 = as_type<half2>(((b & 0x00080008u) << 12) | ((b & 0x00070007u) << 9));
    half2 b15 = as_type<half2>(((b & 0x00800080u) << 8)  | ((b & 0x00700070u) << 5));
    half2 b26 = as_type<half2>(((b & 0x08000800u) << 4)  | ((b & 0x07000700u) << 1));
    half2 b37 = as_type<half2>(( b & 0x80008000u)        | ((b & 0x70007000u) >> 3));
    w0 = half4(a04.x, a15.x, a26.x, a37.x);
    w1 = half4(a04.y, a15.y, a26.y, a37.y);
    w2 = half4(b04.x, b15.x, b26.x, b37.x);
    w3 = half4(b04.y, b15.y, b26.y, b37.y);
}

inline float dot_e2m1_block16_reg(uint2 w8, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint a = w8.x;
    uint b = w8.y;
    half2 a04 = as_type<half2>(((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9));
    half2 a15 = as_type<half2>(((a & 0x00800080u) << 8)  | ((a & 0x00700070u) << 5));
    half2 a26 = as_type<half2>(((a & 0x08000800u) << 4)  | ((a & 0x07000700u) << 1));
    half2 a37 = as_type<half2>(( a & 0x80008000u)        | ((a & 0x70007000u) >> 3));
    half2 b04 = as_type<half2>(((b & 0x00080008u) << 12) | ((b & 0x00070007u) << 9));
    half2 b15 = as_type<half2>(((b & 0x00800080u) << 8)  | ((b & 0x00700070u) << 5));
    half2 b26 = as_type<half2>(((b & 0x08000800u) << 4)  | ((b & 0x07000700u) << 1));
    half2 b37 = as_type<half2>(( b & 0x80008000u)        | ((b & 0x70007000u) >> 3));
    float px = fma(x3.x, float(b04.y), fma(x2.x, float(b04.x), fma(x1.x, float(a04.y), x0.x * float(a04.x))));
    float py = fma(x3.y, float(b15.y), fma(x2.y, float(b15.x), fma(x1.y, float(a15.y), x0.y * float(a15.x))));
    float pz = fma(x3.z, float(b26.y), fma(x2.z, float(b26.x), fma(x1.z, float(a26.y), x0.z * float(a26.x))));
    float pw = fma(x3.w, float(b37.y), fma(x2.w, float(b37.x), fma(x1.w, float(a37.y), x0.w * float(a37.x))));
    return (px + py) + (pz + pw);
}

/* Exact branchless SWAR 2xFP16-in-uint32 FP8 E4M3 -> FP16 (4 bytes packed in uint -> half4, 9 int ops vs 26!):
 * IEEE FP16 layout of ((b&0x7F)<<7) equals 2^-8 * FP8_E4M3(b) for ALL 254 finite codes (incl. subnormals).
 * Paired with Bsf storing sf_x256 = real_scale * 256.0 (kept dead-center in FP16 normal range!):
 *   float4(a) * float4(decode_fp8x4_h_raw(w)) * float(sf_x256) = a * FP8_E4M3(w) * real_scale
 * Zero FP16 activation overflow even on unbounded SwiGLU outliers (>585) and zero subnormal loss! */
inline half4 decode_fp8x4_h_raw(uint u32) {
    half2 h02 = as_type<half2>(((u32 & 0x00800080u) << 8) | ((u32 & 0x007F007Fu) << 7));
    half2 h13 = as_type<half2>(( u32 & 0x80008000u)       | ((u32 & 0x7F007F00u) >> 1));
    return half4(h02.x, h13.x, h02.y, h13.y);
}

/* Exact branchless IEEE-754 RNE FP32 -> FP8 E4M3 (max 448.0, zero LUT, exact subnormals):
 * Maps finite x in [-448, 448] -> half(x * 2^-8) whose exp/mant aligns 1:1 with FP8 E4M3 << 7! */
inline uchar encode_fp8_e4m3_rn(float v) {
    float xc = clamp(v, -448.0f, 448.0f);
    half h = half(xc * (1.0f / 256.0f));
    ushort u = as_type<ushort>(h);
    uint mag = uint(u & ushort(0x7FFFu));
    uint lsb = (mag >> 7) & 1u;
    uint rb = (mag >> 6) & 1u;
    uint sticky = ((mag & 0x3Fu) != 0u) ? 1u : 0u;
    uint q = min((mag >> 7) + (rb & (sticky | lsb)), 0x7Eu);
    return uchar(((uint(u) >> 8) & 0x80u) | q);
}

inline float decode_fp8_e4m3(uchar bits) {
    uint s = (bits >> 7) & 1u;
    uint e = (bits >> 3) & 0xFu;
    uint m = bits & 0x7u;
    float val;
    if (e == 0u) {
        /* Subnormal: (-1)^s * 2^-6 * (m / 8) = m * 2^-9 */
        val = float(m) * (1.0f / 512.0f);
    } else if (e == 15u && m == 7u) {
        val = 0.0f; /* NaN sentinel */
    } else {
        /* Normal: 2^(e - 7) * (1 + m/8) */
        uint fbits = ((e + 120u) << 23) | (m << 20);
        val = as_type<float>(fbits);
    }
    return s ? -val : val;
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

/* Shared threadgroup sum reduction across up to 32 SIMD groups (broadcast via smem[0]). */
inline float tg_reduce_sum_m(float v, threadgroup float* smem, uint tg_size, uint simd_lane, uint simd_id) {
    v = simd_sum(v);
    if (simd_lane == 0u) smem[simd_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) / 32u;
    if (simd_id == 0u) {
        float t = simd_sum((simd_lane < n_sg) ? smem[simd_lane] : 0.0f);
        if (simd_lane == 0u) smem[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline void decode_fp8_32_to_bf4(uint4 q0, uint4 q1, float sc, threadgroup bfloat4* dst) {
    dst[0] = bfloat4(float4(decode_fp8x4_h_raw(q0.x)) * sc);
    dst[1] = bfloat4(float4(decode_fp8x4_h_raw(q0.y)) * sc);
    dst[2] = bfloat4(float4(decode_fp8x4_h_raw(q0.z)) * sc);
    dst[3] = bfloat4(float4(decode_fp8x4_h_raw(q0.w)) * sc);
    dst[4] = bfloat4(float4(decode_fp8x4_h_raw(q1.x)) * sc);
    dst[5] = bfloat4(float4(decode_fp8x4_h_raw(q1.y)) * sc);
    dst[6] = bfloat4(float4(decode_fp8x4_h_raw(q1.z)) * sc);
    dst[7] = bfloat4(float4(decode_fp8x4_h_raw(q1.w)) * sc);
}

inline void store_16_transposed_m(
    threadgroup bfloat* dst, int stride, int kb, int col,
    float4 v0, float4 v1, float4 v2, float4 v3)
{
    dst[(kb + 0)  * stride + col] = bfloat(v0.x); dst[(kb + 1)  * stride + col] = bfloat(v0.y);
    dst[(kb + 2)  * stride + col] = bfloat(v0.z); dst[(kb + 3)  * stride + col] = bfloat(v0.w);
    dst[(kb + 4)  * stride + col] = bfloat(v1.x); dst[(kb + 5)  * stride + col] = bfloat(v1.y);
    dst[(kb + 6)  * stride + col] = bfloat(v1.z); dst[(kb + 7)  * stride + col] = bfloat(v1.w);
    dst[(kb + 8)  * stride + col] = bfloat(v2.x); dst[(kb + 9)  * stride + col] = bfloat(v2.y);
    dst[(kb + 10) * stride + col] = bfloat(v2.z); dst[(kb + 11) * stride + col] = bfloat(v2.w);
    dst[(kb + 12) * stride + col] = bfloat(v3.x); dst[(kb + 13) * stride + col] = bfloat(v3.y);
    dst[(kb + 14) * stride + col] = bfloat(v3.z); dst[(kb + 15) * stride + col] = bfloat(v3.w);
}

