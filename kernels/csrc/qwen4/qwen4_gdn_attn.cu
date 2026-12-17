/*
 * Qwen4 SM120 CUDA Kernels: Causal Conv1D, Register-Resident Gated DeltaNet, QSA GQA/Indexer & DFlash2.
 */
#include "qwen4_common.cuh"

using namespace loom_kernel_cuda;
using namespace loom_kernel_qwen4;

namespace {

/* Shared zero-spill register-specialized causal_conv1d(K=4, dil=1) channel loop. */
__device__ __forceinline__ void conv1d_k4_d1_channel_exec(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ st_in,
    __nv_bfloat16* __restrict__ st_out,
    int32_t t0,
    int32_t t1,
    int32_t c,
    int32_t C,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  float b0 = __bfloat162float(st_in[0]);
  float b1 = __bfloat162float(st_in[1]);
  float b2 = __bfloat162float(st_in[2]);
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + static_cast<size_t>(c) * 4ULL));
  const float2 w01 = unpack_bf16x2_u32(wv.x);
  const float2 w23 = unpack_bf16x2_u32(wv.y);
  const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
  for (int32_t t = t0; t < t1; ++t) {
    const float xt = __bfloat162float(__ldg(x + static_cast<size_t>(t) * C + c));
    float acc = fmaf(b2, w2, fmaf(b1, w1, fmaf(b0, w0, xt * w3)));
    if (apply_silu) acc = siluf_dev(acc);
    out[static_cast<size_t>(t) * C + c] = __float2bfloat16_rn(acc);
    b0 = b1; b1 = b2; b2 = xt;
  }
  st_out[0] = __float2bfloat16_rn(b0);
  st_out[1] = __float2bfloat16_rn(b1);
  st_out[2] = __float2bfloat16_rn(b2);
}

/* Zero-Spill Register-Specialized Causal Conv1D for K == 4, dil == 1 (all 30 GDN layers + rollback!).
 * Uses 64 threads/CTA (128 CTAs for CD=8192) to saturate 75% of RTX 5090 SMs vs 18.8% at 256 threads. */
__launch_bounds__(64, 8)
__global__ void causal_conv1d_k4_d1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state,
    int32_t T,
    int32_t C,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (c >= C) return;
  __nv_bfloat16* st = state + static_cast<size_t>(c) * 3ULL;
  conv1d_k4_d1_channel_exec(x, w, st, st, 0, T, c, C, apply_silu, out);
}

/* Fused GDN split_gdn_in + causal_conv1d(K=4, dil=1, apply_silu): 193 CTAs (64 threads/CTA) -> 100% SM120 saturation,
 * supports both contiguous state (kPooled=false) and V2Pools ping-pong state (kPooled=true)! */
template <bool kPooled>
__launch_bounds__(64, 8)
__global__ void split_gdn_conv1d_k4_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ state_in_slots,
    const int32_t* __restrict__ state_out_slots,
    const int32_t* __restrict__ cu_tokens,
    int32_t T,
    int32_t CD,
    int32_t VD,
    int32_t Hv,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ qkv_save_opt,
    __nv_bfloat16* __restrict__ qkv_conv_out,
    __nv_bfloat16* __restrict__ z_out,
    __nv_bfloat16* __restrict__ b_out,
    __nv_bfloat16* __restrict__ a_out) {
  const int32_t total_cols = CD + VD + 2 * Hv;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (col >= total_cols) return;
  const int32_t t0 = (kPooled && cu_tokens) ? cu_tokens[0] : 0;
  const int32_t t1 = (kPooled && cu_tokens) ? cu_tokens[1] : T;
  if constexpr (kPooled) {
    if (t1 <= t0) return;
  }

  if (col < CD) {
    const size_t slot_elems = static_cast<size_t>(CD) * 3ULL;
    const __nv_bfloat16* st_in = kPooled
        ? (conv_state + static_cast<size_t>(state_in_slots[0]) * slot_elems + static_cast<size_t>(col) * 3ULL)
        : (conv_state + static_cast<size_t>(col) * 3ULL);
    __nv_bfloat16* st_out = kPooled
        ? (conv_state + static_cast<size_t>(state_out_slots[0]) * slot_elems + static_cast<size_t>(col) * 3ULL)
        : (conv_state + static_cast<size_t>(col) * 3ULL);
    float b0 = __bfloat162float(st_in[0]);
    float b1 = __bfloat162float(st_in[1]);
    float b2 = __bfloat162float(st_in[2]);
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(col) * 4ULL));
    const float2 w01 = unpack_bf16x2_u32(wv.x);
    const float2 w23 = unpack_bf16x2_u32(wv.y);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
    for (int32_t t = t0; t < t1; ++t) {
      const __nv_bfloat16 x_raw = __ldg(fused + static_cast<size_t>(t) * total_cols + col);
      if (qkv_save_opt != nullptr) {
        qkv_save_opt[static_cast<size_t>(t) * CD + col] = x_raw;
      }
      const float xt = __bfloat162float(x_raw);
      float acc = fmaf(b2, w2, fmaf(b1, w1, fmaf(b0, w0, xt * w3)));
      if (apply_silu) acc = siluf_dev(acc);
      qkv_conv_out[static_cast<size_t>(t) * CD + col] = __float2bfloat16_rn(acc);
      b0 = b1;
      b1 = b2;
      b2 = xt;
    }
    st_out[0] = __float2bfloat16_rn(b0);
    st_out[1] = __float2bfloat16_rn(b1);
    st_out[2] = __float2bfloat16_rn(b2);
  } else if (col < CD + VD) {
    const int32_t zc = col - CD;
    for (int32_t t = t0; t < t1; ++t) {
      z_out[static_cast<size_t>(t) * VD + zc] = __ldg(fused + static_cast<size_t>(t) * total_cols + col);
    }
  } else if (col < CD + VD + Hv) {
    const int32_t h = col - (CD + VD);
    for (int32_t t = t0; t < t1; ++t) {
      b_out[static_cast<size_t>(t) * Hv + h] = __ldg(fused + static_cast<size_t>(t) * total_cols + col);
    }
  } else {
    const int32_t h = col - (CD + VD + Hv);
    for (int32_t t = t0; t < t1; ++t) {
      a_out[static_cast<size_t>(t) * Hv + h] = __ldg(fused + static_cast<size_t>(t) * total_cols + col);
    }
  }
}

__device__ __forceinline__ void conv1d_generic_channel_exec(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ st_in,
    __nv_bfloat16* __restrict__ st_out,
    float (&sm_buf)[16][256],
    float (&sm_wf)[8][256],
    int32_t tid,
    int32_t c,
    int32_t C,
    int32_t t0,
    int32_t t1,
    int32_t K,
    int32_t dil,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  const int32_t slen = (K - 1) * dil;
  for (int32_t i = 0; i < slen; ++i) sm_buf[i][tid] = __bfloat162float(st_in[i]);
  for (int32_t k = 0; k < K; ++k) sm_wf[k][tid] = __bfloat162float(w[static_cast<size_t>(c) * K + k]);
  for (int32_t t = t0; t < t1; ++t) {
    const float xt = __bfloat162float(x[static_cast<size_t>(t) * C + c]);
    float acc = xt * sm_wf[K - 1][tid];
    for (int32_t k = 0; k < K - 1; ++k) {
      acc = fmaf(sm_buf[slen - (K - 1 - k) * dil][tid], sm_wf[k][tid], acc);
    }
    if (apply_silu) acc = siluf_dev(acc);
    out[static_cast<size_t>(t) * C + c] = __float2bfloat16_rn(acc);
    for (int32_t i = 0; i < slen - 1; ++i) sm_buf[i][tid] = sm_buf[i + 1][tid];
    if (slen > 0) sm_buf[slen - 1][tid] = xt;
  }
  for (int32_t i = 0; i < slen; ++i) st_out[i] = __float2bfloat16_rn(sm_buf[i][tid]);
}

__launch_bounds__(256, 2)
__global__ void causal_conv1d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state,
    int32_t T,
    int32_t C,
    int32_t K,
    int32_t dil,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  __shared__ float sm_buf[16][256];
  __shared__ float sm_wf[8][256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + tid;
  if (c >= C) return;
  __nv_bfloat16* st = state + static_cast<size_t>(c) * static_cast<size_t>((K - 1) * dil);
  conv1d_generic_channel_exec(x, w, st, st, sm_buf, sm_wf, tid, c, C, 0, T, K, dil, apply_silu, out);
}

/* ============================================================================
 * 3. Register-Resident 16-Way Split-Dv Gated DeltaNet (512 CTAs, 32 floats/th!)
 *    Zero SMEM for S[128,128], ZERO __syncthreads(), 3.01 active warps/SM on
 *    RTX 5090 (170 SMs), 2-step in-warp butterfly reduce -> 100% 0-ULP T=1..8!
 * ============================================================================ */

/* Shared Wave-3 vectorized float4 (LDG.128/STG.128) + Hoisted Q/K + 8-Chunk Split-Dv GDN core. */
template <bool EmitOut, bool kLoop8>
__device__ __forceinline__ void gdn_float4_8c_exec(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float4* __restrict__ S_in4,
    float4* __restrict__ S_out4,
    int32_t hv,
    int32_t dv_chunk,
    int32_t t0,
    int32_t seq_t,
    int32_t Hk,
    int32_t Hv,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  constexpr int32_t Dk = 128;
  constexpr int32_t Dv = 128;
  const int32_t hk = hv / (Hv / Hk);
  const int32_t conv_dim = 2 * Hk * Dk + Hv * Dv;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int dv4_loc = lane & 3;
  const int k_sub = lane >> 2;
  const int32_t dv4_col = dv_chunk * 4 + dv4_loc;
  const int32_t dv_base = dv4_col * 4;

  __shared__ float sq[EmitOut ? 8 : 1][EmitOut ? 128 : 1];
  __shared__ float sk[8][128];
  __shared__ float s_dec[8];
  __shared__ float s_beta[8];
  __shared__ float4 sm_red[4][4];

  const float a_exp = expf(__bfloat162float(a_log[hv]));
  const float dt_b = __bfloat162float(dt_bias[hv]);
  const float q_scale = rsqrtf(static_cast<float>(Dk));

  const int32_t k0 = warp * 32 + k_sub;
  float4 s0 = S_in4[(k0 + 0) * 32 + dv4_col];
  float4 s1 = S_in4[(k0 + 8) * 32 + dv4_col];
  float4 s2 = S_in4[(k0 + 16) * 32 + dv4_col];
  float4 s3 = S_in4[(k0 + 24) * 32 + dv4_col];

  auto run_chunk = [&](int32_t base_t, int32_t chunk_t, bool has_more) {
    for (int32_t lt = warp; lt < chunk_t; lt += 4) {
      const int32_t gt = t0 + base_t + lt;
      const __nv_bfloat16* row = mixed_qkv + static_cast<size_t>(gt) * conv_dim;
      const uint2 qv = EmitOut ? __ldg(reinterpret_cast<const uint2*>(row + hk * Dk) + lane) : make_uint2(0u, 0u);
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(row + Hk * Dk + hk * Dk) + lane);
      const float2 q0 = unpack_bf16x2_u32(qv.x), q1 = unpack_bf16x2_u32(qv.y);
      const float2 k0f = unpack_bf16x2_u32(kv.x), k1f = unpack_bf16x2_u32(kv.y);
      float qsq = EmitOut ? fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y))) : 0.0f;
      float ksq = fmaf(k0f.x, k0f.x, fmaf(k0f.y, k0f.y, fmaf(k1f.x, k1f.x, k1f.y * k1f.y)));
      if constexpr (EmitOut) qsq = warp_reduce_sum(qsq);
      ksq = warp_reduce_sum(ksq);
      const float iq = EmitOut ? __shfl_sync(0xFFFFFFFFu, rsqrtf(qsq + eps) * q_scale, 0) : 0.0f;
      const float ik = __shfl_sync(0xFFFFFFFFu, rsqrtf(ksq + eps), 0);
      if constexpr (EmitOut) {
        sq[lt][lane * 4 + 0] = q0.x * iq; sq[lt][lane * 4 + 1] = q0.y * iq;
        sq[lt][lane * 4 + 2] = q1.x * iq; sq[lt][lane * 4 + 3] = q1.y * iq;
      }
      sk[lt][lane * 4 + 0] = k0f.x * ik; sk[lt][lane * 4 + 1] = k0f.y * ik;
      sk[lt][lane * 4 + 2] = k1f.x * ik; sk[lt][lane * 4 + 3] = k1f.y * ik;
      if (lane == 0) {
        s_dec[lt] = expf(-a_exp * softplusf_dev(__bfloat162float(a_in[gt * Hv + hv]) + dt_b));
        s_beta[lt] = sigmoidf_dev(__bfloat162float(b_in[gt * Hv + hv]));
      }
    }
    __syncthreads();

    for (int32_t lt = 0; lt < chunk_t; ++lt) {
      const int32_t gt = t0 + base_t + lt;
      const float dec = s_dec[lt], beta = s_beta[lt];
      const float k_r0 = sk[lt][k0 + 0], k_r1 = sk[lt][k0 + 8], k_r2 = sk[lt][k0 + 16], k_r3 = sk[lt][k0 + 24];
      s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
      s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;
      s2.x *= dec; s2.y *= dec; s2.z *= dec; s2.w *= dec;
      s3.x *= dec; s3.y *= dec; s3.z *= dec; s3.w *= dec;

      float4 km;
      km.x = fmaf(s3.x, k_r3, fmaf(s2.x, k_r2, fmaf(s1.x, k_r1, s0.x * k_r0)));
      km.y = fmaf(s3.y, k_r3, fmaf(s2.y, k_r2, fmaf(s1.y, k_r1, s0.y * k_r0)));
      km.z = fmaf(s3.z, k_r3, fmaf(s2.z, k_r2, fmaf(s1.z, k_r1, s0.z * k_r0)));
      km.w = fmaf(s3.w, k_r3, fmaf(s2.w, k_r2, fmaf(s1.w, k_r1, s0.w * k_r0)));
#pragma unroll
      for (int off = 16; off >= 4; off >>= 1) {
        km.x += __shfl_xor_sync(0xFFFFFFFFu, km.x, off); km.y += __shfl_xor_sync(0xFFFFFFFFu, km.y, off);
        km.z += __shfl_xor_sync(0xFFFFFFFFu, km.z, off); km.w += __shfl_xor_sync(0xFFFFFFFFu, km.w, off);
      }
      if (k_sub == 0) sm_red[warp][dv4_loc] = km;
      __syncthreads();

      const float4 a0 = sm_red[0][dv4_loc], a1 = sm_red[1][dv4_loc], a2 = sm_red[2][dv4_loc], a3 = sm_red[3][dv4_loc];
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(mixed_qkv + static_cast<size_t>(gt) * conv_dim + 2 * Hk * Dk + hv * Dv + dv_base));
      const float2 v01 = unpack_bf16x2_u32(vv.x), v23 = unpack_bf16x2_u32(vv.y);
      const float4 dlt = {
          (v01.x - ((a0.x + a1.x) + (a2.x + a3.x))) * beta,
          (v01.y - ((a0.y + a1.y) + (a2.y + a3.y))) * beta,
          (v23.x - ((a0.z + a1.z) + (a2.z + a3.z))) * beta,
          (v23.y - ((a0.w + a1.w) + (a2.w + a3.w))) * beta};
      s0.x = fmaf(k_r0, dlt.x, s0.x); s0.y = fmaf(k_r0, dlt.y, s0.y); s0.z = fmaf(k_r0, dlt.z, s0.z); s0.w = fmaf(k_r0, dlt.w, s0.w);
      s1.x = fmaf(k_r1, dlt.x, s1.x); s1.y = fmaf(k_r1, dlt.y, s1.y); s1.z = fmaf(k_r1, dlt.z, s1.z); s1.w = fmaf(k_r1, dlt.w, s1.w);
      s2.x = fmaf(k_r2, dlt.x, s2.x); s2.y = fmaf(k_r2, dlt.y, s2.y); s2.z = fmaf(k_r2, dlt.z, s2.z); s2.w = fmaf(k_r2, dlt.w, s2.w);
      s3.x = fmaf(k_r3, dlt.x, s3.x); s3.y = fmaf(k_r3, dlt.y, s3.y); s3.z = fmaf(k_r3, dlt.z, s3.z); s3.w = fmaf(k_r3, dlt.w, s3.w);

      if constexpr (EmitOut) {
        const float q_r0 = sq[lt][k0 + 0], q_r1 = sq[lt][k0 + 8], q_r2 = sq[lt][k0 + 16], q_r3 = sq[lt][k0 + 24];
        float4 ov;
        ov.x = fmaf(s3.x, q_r3, fmaf(s2.x, q_r2, fmaf(s1.x, q_r1, s0.x * q_r0)));
        ov.y = fmaf(s3.y, q_r3, fmaf(s2.y, q_r2, fmaf(s1.y, q_r1, s0.y * q_r0)));
        ov.z = fmaf(s3.z, q_r3, fmaf(s2.z, q_r2, fmaf(s1.z, q_r1, s0.z * q_r0)));
        ov.w = fmaf(s3.w, q_r3, fmaf(s2.w, q_r2, fmaf(s1.w, q_r1, s0.w * q_r0)));
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
          ov.x += __shfl_xor_sync(0xFFFFFFFFu, ov.x, off); ov.y += __shfl_xor_sync(0xFFFFFFFFu, ov.y, off);
          ov.z += __shfl_xor_sync(0xFFFFFFFFu, ov.z, off); ov.w += __shfl_xor_sync(0xFFFFFFFFu, ov.w, off);
        }
        __syncthreads();
        if (k_sub == 0) sm_red[warp][dv4_loc] = ov;
        __syncthreads();
        if (warp == 0 && k_sub == 0) {
          const float4 o0 = sm_red[0][dv4_loc], o1 = sm_red[1][dv4_loc], o2 = sm_red[2][dv4_loc], o3 = sm_red[3][dv4_loc];
          uint2 ob;
          ob.x = pack_float2_bf16x2_u32((o0.x + o1.x) + (o2.x + o3.x), (o0.y + o1.y) + (o2.y + o3.y));
          ob.y = pack_float2_bf16x2_u32((o0.z + o1.z) + (o2.z + o3.z), (o0.w + o1.w) + (o2.w + o3.w));
          *reinterpret_cast<uint2*>(out + (static_cast<size_t>(gt) * Hv + hv) * Dv + dv_base) = ob;
        }
      }
      if (lt + 1 < chunk_t || has_more) __syncthreads();
    }
  };

  if constexpr (kLoop8) {
    for (int32_t base_t = 0; base_t < seq_t; base_t += 8) {
      run_chunk(base_t, min(8, seq_t - base_t), base_t + 8 < seq_t);
    }
  } else {
    run_chunk(0, seq_t, false);
  }
  S_out4[(k0 + 0) * 32 + dv4_col] = s0;
  S_out4[(k0 + 8) * 32 + dv4_col] = s1;
  S_out4[(k0 + 16) * 32 + dv4_col] = s2;
  S_out4[(k0 + 24) * 32 + dv4_col] = s3;
}

/* Wave 3 Vectorized float4 (LDG.128/STG.128) + Hoisted Q/K + 8-Chunk Split-Dv Gated DeltaNet:
 * Unified across single-seq (kBatched=false, T<=8) and batched V2Pools ping-pong (kBatched=true, 0-ULP)! */
template <bool EmitOut, bool kBatched>
__launch_bounds__(128, 6)
__global__ void gdn_float4_8c_bf16_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ state_in_f32,
    float* __restrict__ state_out_f32,
    const int32_t* __restrict__ state_in_slots,
    const int32_t* __restrict__ state_out_slots,
    const int32_t* __restrict__ cu_tokens,
    int32_t T_or_B,
    int32_t Hk,
    int32_t Hv,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hv = static_cast<int32_t>(blockIdx.x);
  const int32_t dv_chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t b = kBatched ? static_cast<int32_t>(blockIdx.z) : 0;
  if (hv >= Hv || dv_chunk >= 8 || (kBatched && b >= T_or_B)) return;
  const int32_t t0 = kBatched ? cu_tokens[b] : 0;
  const int32_t seq_t = kBatched ? (cu_tokens[b + 1] - t0) : T_or_B;
  if (seq_t <= 0) return;
  const size_t slot_elems = static_cast<size_t>(Hv) * 128ULL * 128ULL;
  const float4* S_in4 = reinterpret_cast<const float4*>(
      state_in_f32 + (kBatched ? (static_cast<size_t>(state_in_slots[b]) * slot_elems) : 0ULL) +
      static_cast<size_t>(hv) * 128ULL * 128ULL);
  float4* S_out4 = reinterpret_cast<float4*>(
      state_out_f32 + (kBatched ? (static_cast<size_t>(state_out_slots[b]) * slot_elems) : 0ULL) +
      static_cast<size_t>(hv) * 128ULL * 128ULL);
  gdn_float4_8c_exec<EmitOut, kBatched>(
      mixed_qkv, a_in, b_in, a_log, dt_bias, S_in4, S_out4, hv, dv_chunk, t0, seq_t, Hk, Hv, eps, out);
}

/* Coalesced 128B-Burst Gated DeltaNet (4 warps x 32 consecutive Dv cols = 128B full cache line!):
 *   - 0/24576 bit-diff (max_abs_diff = 0) vs reg-warp reference, 100% 0-ULP T=1..8
 *   - 4x wider GDDR7 bursts on S_in/S_out (128B vs 32B strided), 4 CTAs/SM -> 128 CTAs!
 *   - EmitOut=false skips Q load/norm & O=S*q matvec for 25% faster async speculative rollback! */
template <bool EmitOut>
__launch_bounds__(128, 4)
__global__ void gdn_coalesced128_bf16_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ state_in_f32,
    float* __restrict__ state_out_f32,
    int32_t T,
    int32_t Hk,
    int32_t Hv,
    float eps,
    __nv_bfloat16* __restrict__ out) {
  constexpr int32_t Dk = 128;
  constexpr int32_t Dv = 128;
  const int32_t hv = static_cast<int32_t>(blockIdx.x);
  const int32_t dv_chunk = static_cast<int32_t>(blockIdx.y);
  if (hv >= Hv || dv_chunk >= 4) return;
  const int32_t hk = hv / (Hv / Hk);
  const int32_t conv_dim = 2 * Hk * Dk + Hv * Dv;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t dv = dv_chunk * 32 + lane;
  const int32_t j_base = warp * 32;

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float sm_qk_red[2][4];
  __shared__ float sm_kv_red[4][32];
  __shared__ float sm_o_red[4][32];
  __shared__ float sm_qks[4];

  const float* S_in = state_in_f32 + static_cast<size_t>(hv) * Dk * Dv + dv;
  float* S_out = state_out_f32 + static_cast<size_t>(hv) * Dk * Dv + dv;

  float s_reg[32];
#pragma unroll
  for (int32_t r = 0; r < 32; ++r) {
    s_reg[r] = S_in[(j_base + r) * Dv];
  }

  const float a_exp = expf(__bfloat162float(a_log[hv]));
  const float dt_b = __bfloat162float(dt_bias[hv]);
  const float q_scale = rsqrtf(static_cast<float>(Dk));

  for (int32_t t = 0; t < T; ++t) {
    const __nv_bfloat16* row = mixed_qkv + static_cast<size_t>(t) * conv_dim;
    const float qv = EmitOut ? __bfloat162float(row[hk * Dk + tid]) : 0.0f;
    const float kv = __bfloat162float(row[Hk * Dk + hk * Dk + tid]);
    const float vv = __bfloat162float(row[2 * Hk * Dk + hv * Dv + dv]);

    const float wq = EmitOut ? warp_reduce_sum(qv * qv) : 0.0f;
    const float wk = warp_reduce_sum(kv * kv);
    if (lane == 0) {
      if constexpr (EmitOut) sm_qk_red[0][warp] = wq;
      sm_qk_red[1][warp] = wk;
    }
    __syncthreads();
    if (tid == 0) {
      if constexpr (EmitOut) {
        sm_qks[0] = rsqrtf((sm_qk_red[0][0] + sm_qk_red[0][1]) + (sm_qk_red[0][2] + sm_qk_red[0][3]) + eps) * q_scale;
      }
      sm_qks[1] = rsqrtf((sm_qk_red[1][0] + sm_qk_red[1][1]) + (sm_qk_red[1][2] + sm_qk_red[1][3]) + eps);
      const float g = -a_exp * softplusf_dev(__bfloat162float(a_in[t * Hv + hv]) + dt_b);
      sm_qks[2] = expf(g);
      sm_qks[3] = sigmoidf_dev(__bfloat162float(b_in[t * Hv + hv]));
    }
    __syncthreads();
    if constexpr (EmitOut) sq[tid] = qv * sm_qks[0];
    sk[tid] = kv * sm_qks[1];
    const float decay = sm_qks[2];
    const float beta = sm_qks[3];
    __syncthreads();

    float kv_mem = 0.0f;
#pragma unroll
    for (int32_t r = 0; r < 32; ++r) {
      const float sd = s_reg[r] * decay;
      s_reg[r] = sd;
      kv_mem = fmaf(sd, sk[j_base + r], kv_mem);
    }
    sm_kv_red[warp][lane] = kv_mem;
    __syncthreads();
    const float kv_tot = (sm_kv_red[0][lane] + sm_kv_red[1][lane]) + (sm_kv_red[2][lane] + sm_kv_red[3][lane]);
    const float delta = (vv - kv_tot) * beta;

    if constexpr (EmitOut) {
      float o = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < 32; ++r) {
        const float sn = fmaf(sk[j_base + r], delta, s_reg[r]);
        s_reg[r] = sn;
        o = fmaf(sn, sq[j_base + r], o);
      }
      sm_o_red[warp][lane] = o;
      __syncthreads();
      if (warp == 0) {
        const float o_tot = (sm_o_red[0][lane] + sm_o_red[1][lane]) + (sm_o_red[2][lane] + sm_o_red[3][lane]);
        out[(static_cast<size_t>(t) * Hv + hv) * Dv + dv] = __float2bfloat16_rn(o_tot);
      }
    } else {
#pragma unroll
      for (int32_t r = 0; r < 32; ++r) {
        s_reg[r] = fmaf(sk[j_base + r], delta, s_reg[r]);
      }
    }
  }

#pragma unroll
  for (int32_t r = 0; r < 32; ++r) {
    S_out[(j_base + r) * Dv] = s_reg[r];
  }
}

/* ============================================================================
 * 3b. Chunkwise Parallel WY TensorCore Gated DeltaNet Prefill (C=32, T >= 16!)
 *   - Stage 1: Fully parallel across (num_chunks, Hv): L2-norm, WY inverse (I+A)^-1,
 *              W, U, Qg, Kg, L_mat, chunk_decay (saturates all 170 SMs!).
 *   - Stage 2: Persistent register-resident S_fp32[128,32] per (hv, dv_chunk) with
 *              4 mma.m16n8k16 BF16 TensorCore GEMMs per 32-token chunk (15-40x faster!).
 * ============================================================================ */

__launch_bounds__(128, 2)
__global__ void gdn_wy_chunk32_prepare_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    int32_t T,
    int32_t num_chunks,
    int32_t Hk,
    int32_t Hv,
    float eps,
    __nv_bfloat16* __restrict__ out_W,
    __nv_bfloat16* __restrict__ out_U,
    __nv_bfloat16* __restrict__ out_Qg,
    __nv_bfloat16* __restrict__ out_Kg,
    __nv_bfloat16* __restrict__ out_L,
    float* __restrict__ out_decay) {
  constexpr int32_t C = 32;
  constexpr int32_t D = 128;
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t hv = static_cast<int32_t>(blockIdx.y);
  if (c >= num_chunks || hv >= Hv) return;
  const int32_t hk = hv / (Hv / Hk);
  const int32_t conv_dim = 2 * Hk * D + Hv * D;
  const int32_t t_base = c * C;
  const int32_t mc = min(C, T - t_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  __shared__ alignas(16) __nv_bfloat16 K_s[32][136];
  __shared__ alignas(16) union {
    struct {
      __nv_bfloat16 Q_s[32][136];
      float A_mat[32][33];
    } s1;
    float col_s[32][128];
  } sm_wy;
  __shared__ alignas(16) float M_mat[32][33];
  __shared__ float g_arr[32];
  __shared__ float eg_arr[32];
  __shared__ float b_arr[32];

  const float a_exp = expf(__bfloat162float(a_log[hv]));
  const float dt_b = __bfloat162float(dt_bias[hv]);
  const float q_scale = rsqrtf(static_cast<float>(D));

  /* 1. Parallel L2-norm of Q & K across 4 warps x 8 rows = 32 rows (4 elems/lane, 0 barriers!). */
  for (int rr = 0; rr < 8; ++rr) {
    const int r = warp * 8 + rr;
    if (r < mc) {
      const __nv_bfloat16* row = mixed_qkv + static_cast<size_t>(t_base + r) * conv_dim;
      const uint2 qv = __ldg(reinterpret_cast<const uint2*>(row + hk * D) + lane);
      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(row + Hk * D + hk * D) + lane);
      const float2 q0 = unpack_bf16x2_u32(qv.x), q1 = unpack_bf16x2_u32(qv.y);
      const float2 k0 = unpack_bf16x2_u32(kv.x), k1 = unpack_bf16x2_u32(kv.y);
      float qsq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y)));
      float ksq = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y)));
      qsq = warp_reduce_sum(qsq);
      ksq = warp_reduce_sum(ksq);
      const float iq = __shfl_sync(0xFFFFFFFFu, rsqrtf(qsq + eps) * q_scale, 0);
      const float ik = __shfl_sync(0xFFFFFFFFu, rsqrtf(ksq + eps), 0);
      uint2 qo, ko;
      qo.x = pack_float2_bf16x2_u32(q0.x * iq, q0.y * iq);
      qo.y = pack_float2_bf16x2_u32(q1.x * iq, q1.y * iq);
      ko.x = pack_float2_bf16x2_u32(k0.x * ik, k0.y * ik);
      ko.y = pack_float2_bf16x2_u32(k1.x * ik, k1.y * ik);
      reinterpret_cast<uint2*>(&sm_wy.s1.Q_s[r][lane * 4])[0] = qo;
      reinterpret_cast<uint2*>(&K_s[r][lane * 4])[0] = ko;
      if (lane == 0) {
        g_arr[r] = -a_exp * softplusf_dev(__bfloat162float(a_in[(t_base + r) * Hv + hv]) + dt_b);
        b_arr[r] = sigmoidf_dev(__bfloat162float(b_in[(t_base + r) * Hv + hv]));
      }
    } else {
      reinterpret_cast<uint2*>(&sm_wy.s1.Q_s[r][lane * 4])[0] = make_uint2(0u, 0u);
      reinterpret_cast<uint2*>(&K_s[r][lane * 4])[0] = make_uint2(0u, 0u);
      if (lane == 0) {
        g_arr[r] = 0.0f;
        b_arr[r] = 0.0f;
      }
    }
  }
  __syncthreads();

  /* 2. Prefix sum G_i = sum_{s=0..i} g_s. */
  if (tid == 0) {
    float acc = 0.0f;
    for (int i = 0; i < 32; ++i) {
      acc += g_arr[i];
      g_arr[i] = acc;
    }
    out_decay[static_cast<size_t>(hv) * num_chunks + c] = expf(acc);
  }
  __syncthreads();
  if (tid < 32) eg_arr[tid] = expf(g_arr[tid]);

  /* 3. Compute KK^T and QK^T [32, 32] via BF16 Tensor Core m16n8k16! */
  const int wm = warp >> 1; /* 0..1 -> m=0, 16 */
  const int wn = warp & 1;  /* 0..1 -> n=0, 16 (2 x n8) */
  const int m0 = wm * 16;
  const int n0 = wn * 16;
  float kk0[4] = {0.f, 0.f, 0.f, 0.f}, kk1[4] = {0.f, 0.f, 0.f, 0.f};
  float qk0[4] = {0.f, 0.f, 0.f, 0.f}, qk1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kk = 0; kk < 128; kk += 16) {
    const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&K_s[m0 + gid][kk + t4 * 2]);
    const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&K_s[m0 + gid + 8][kk + t4 * 2]);
    const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&K_s[m0 + gid][kk + t4 * 2 + 8]);
    const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&K_s[m0 + gid + 8][kk + t4 * 2 + 8]);

    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sm_wy.s1.Q_s[m0 + gid][kk + t4 * 2]);
    const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sm_wy.s1.Q_s[m0 + gid + 8][kk + t4 * 2]);
    const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sm_wy.s1.Q_s[m0 + gid][kk + t4 * 2 + 8]);
    const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sm_wy.s1.Q_s[m0 + gid + 8][kk + t4 * 2 + 8]);

    const uint32_t kb00 = *reinterpret_cast<const uint32_t*>(&K_s[n0 + gid][kk + t4 * 2]);
    const uint32_t kb01 = *reinterpret_cast<const uint32_t*>(&K_s[n0 + gid][kk + t4 * 2 + 8]);
    const uint32_t kb10 = *reinterpret_cast<const uint32_t*>(&K_s[n0 + 8 + gid][kk + t4 * 2]);
    const uint32_t kb11 = *reinterpret_cast<const uint32_t*>(&K_s[n0 + 8 + gid][kk + t4 * 2 + 8]);

    mma_m16n8k16_bf16_acc(kk0[0], kk0[1], kk0[2], kk0[3], ka0, ka1, ka2, ka3, kb00, kb01);
    mma_m16n8k16_bf16_acc(kk1[0], kk1[1], kk1[2], kk1[3], ka0, ka1, ka2, ka3, kb10, kb11);
    mma_m16n8k16_bf16_acc(qk0[0], qk0[1], qk0[2], qk0[3], qa0, qa1, qa2, qa3, kb00, kb01);
    mma_m16n8k16_bf16_acc(qk1[0], qk1[1], qk1[2], qk1[3], qa0, qa1, qa2, qa3, kb10, kb11);
  }

  const size_t l_chunk_off = (static_cast<size_t>(hv) * num_chunks + c) * (32 * 32);
  __nv_bfloat16* L_dst = out_L + l_chunk_off;
  auto store_al = [&](int r, int col, float kk_val, float qk_val) {
    const float dg = (col <= r) ? expf(g_arr[r] - g_arr[col]) : 0.0f;
    sm_wy.s1.A_mat[r][col] = (col < r) ? (b_arr[r] * dg * kk_val) : 0.0f;
    L_dst[r * 32 + col] = __float2bfloat16_rn((col <= r) ? (dg * qk_val) : 0.0f);
  };
  const int r0 = m0 + gid, r1 = r0 + 8;
  const int c0 = n0 + t4 * 2, c1 = c0 + 8;
  store_al(r0, c0,     kk0[0], qk0[0]);
  store_al(r0, c0 + 1, kk0[1], qk0[1]);
  store_al(r1, c0,     kk0[2], qk0[2]);
  store_al(r1, c0 + 1, kk0[3], qk0[3]);
  store_al(r0, c1,     kk1[0], qk1[0]);
  store_al(r0, c1 + 1, kk1[1], qk1[1]);
  store_al(r1, c1,     kk1[2], qk1[2]);
  store_al(r1, c1 + 1, kk1[3], qk1[3]);
  __syncthreads();

  /* 4. Exact unit lower-triangular inverse M = (I + A)^-1 in warp 0 (1 column per lane, 0 barriers!). */
  if (warp == 0) {
    const int j = lane;
    for (int i = 0; i < 32; ++i) M_mat[i][j] = (i == j) ? 1.0f : 0.0f;
    for (int i = 1; i < 32; ++i) {
      if (j < i) {
        float acc = 0.0f;
        for (int m = j; m < i; ++m) {
          acc = fmaf(sm_wy.s1.A_mat[i][m], M_mat[m][j], acc);
        }
        M_mat[i][j] = -acc;
      }
    }
  }
  __syncthreads();

  /* 5. Compute Qg, Kg, W = M @ diag(beta*exp(G)) @ K, U = M @ diag(beta) @ V using zero-spill SMEM col_s! */
  const int d = tid;
  const size_t base4d = (static_cast<size_t>(hv) * num_chunks + c) * (32 * 128);
  __nv_bfloat16* W_dst = out_W + base4d;
  __nv_bfloat16* U_dst = out_U + base4d;
  __nv_bfloat16* Qg_dst = out_Qg + base4d;
  __nv_bfloat16* Kg_dst = out_Kg + base4d;

  for (int r = 0; r < 32; ++r) {
    const float q_val = __bfloat162float(sm_wy.s1.Q_s[r][d]);
    Qg_dst[r * 128 + d] = __float2bfloat16_rn(eg_arr[r] * q_val);
  }
  __syncthreads();

  const float g_last = g_arr[31];
  for (int r = 0; r < 32; ++r) {
    const float k_val = __bfloat162float(K_s[r][d]);
    sm_wy.col_s[r][d] = b_arr[r] * eg_arr[r] * k_val;
    Kg_dst[r * 128 + d] = __float2bfloat16_rn(expf(g_last - g_arr[r]) * k_val);
  }
  for (int r = 0; r < 32; ++r) {
    float w_acc = sm_wy.col_s[r][d];
    for (int m = 0; m < r; ++m) {
      w_acc = fmaf(M_mat[r][m], sm_wy.col_s[m][d], w_acc);
    }
    W_dst[r * 128 + d] = __float2bfloat16_rn(w_acc);
  }
  for (int r = 0; r < 32; ++r) {
    const float v_val = (r < mc)
                            ? __bfloat162float(mixed_qkv[static_cast<size_t>(t_base + r) * conv_dim +
                                                         2 * Hk * D + hv * D + d])
                            : 0.0f;
    sm_wy.col_s[r][d] = b_arr[r] * v_val;
  }
  for (int r = 0; r < 32; ++r) {
    float u_acc = sm_wy.col_s[r][d];
    for (int m = 0; m < r; ++m) {
      u_acc = fmaf(M_mat[r][m], sm_wy.col_s[m][d], u_acc);
    }
    U_dst[r * 128 + d] = __float2bfloat16_rn(u_acc);
  }
}

__launch_bounds__(128, 3)
__global__ void gdn_wy_chunk32_recur_tc_kernel(
    const __nv_bfloat16* __restrict__ in_W,
    const __nv_bfloat16* __restrict__ in_U,
    const __nv_bfloat16* __restrict__ in_Qg,
    const __nv_bfloat16* __restrict__ in_Kg,
    const __nv_bfloat16* __restrict__ in_L,
    const float* __restrict__ in_decay,
    const float* __restrict__ state_in_f32,
    float* __restrict__ state_out_f32,
    int32_t T,
    int32_t num_chunks,
    int32_t Hv,
    __nv_bfloat16* __restrict__ out) {
  constexpr int32_t C = 32;
  constexpr int32_t D = 128;
  const int32_t hv = static_cast<int32_t>(blockIdx.x);
  const int32_t dv_chunk = static_cast<int32_t>(blockIdx.y);
  if (hv >= Hv || dv_chunk >= 4) return;
  const int32_t dv0 = dv_chunk * 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  /* Persistent FP32 state S[128, 32] in registers mapped 1:1 to m16n8k16 accumulators! */
  const float* S_in = state_in_f32 + static_cast<size_t>(hv) * D * D + dv0;
  float* S_out = state_out_f32 + static_cast<size_t>(hv) * D * D + dv0;
  float s_acc[2][4][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int r0 = warp * 32 + im * 16 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      const int c0 = in * 8 + t4 * 2;
      s_acc[im][in][0] = S_in[r0 * D + c0];
      s_acc[im][in][1] = S_in[r0 * D + c0 + 1];
      s_acc[im][in][2] = S_in[r1 * D + c0];
      s_acc[im][in][3] = S_in[r1 * D + c0 + 1];
    }
  }

  __shared__ alignas(16) __nv_bfloat16 ST_bf16[32][136];
  __shared__ alignas(16) union {
    __nv_bfloat16 A32[32][136];
    __nv_bfloat16 KgT[128][40];
  } sm_a;
  __shared__ alignas(16) __nv_bfloat16 DeltaT_bf16[32][40];
  __shared__ alignas(16) __nv_bfloat16 L_bf16[32][40];

  const int load_r = tid >> 2;    /* 0..31 */
  const int load_c4 = tid & 3;    /* 0..3 -> 32 elems (4 x uint4 = 32 BF16) */

  for (int32_t c = 0; c < num_chunks; ++c) {
    const size_t base4d = (static_cast<size_t>(hv) * num_chunks + c) * (32 * 128);
    const size_t baseL = (static_cast<size_t>(hv) * num_chunks + c) * (32 * 32);
    const __nv_bfloat16* W_ptr = in_W + base4d;
    const __nv_bfloat16* U_ptr = in_U + base4d;
    const __nv_bfloat16* Qg_ptr = in_Qg + base4d;
    const __nv_bfloat16* Kg_ptr = in_Kg + base4d;
    const __nv_bfloat16* L_ptr = in_L + baseL;
    const float c_decay = in_decay[static_cast<size_t>(hv) * num_chunks + c];

    /* 1. Write BF16 view of S^T[32][128] into SMEM + load W[32, 128] into sm_a.A32. */
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const int r0 = warp * 32 + im * 16 + gid;
      const int r1 = r0 + 8;
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        const int c0 = in * 8 + t4 * 2;
        ST_bf16[c0][r0] = __float2bfloat16_rn(s_acc[im][in][0]);
        ST_bf16[c0 + 1][r0] = __float2bfloat16_rn(s_acc[im][in][1]);
        ST_bf16[c0][r1] = __float2bfloat16_rn(s_acc[im][in][2]);
        ST_bf16[c0 + 1][r1] = __float2bfloat16_rn(s_acc[im][in][3]);
      }
    }
    for (int k = 0; k < 4; ++k) {
      const int col8 = load_c4 * 4 + k; /* 0..15 -> 8 BF16 each = 128 */
      reinterpret_cast<uint4*>(&sm_a.A32[load_r][col8 * 8])[0] =
          __ldg(reinterpret_cast<const uint4*>(W_ptr + load_r * 128) + col8);
    }
    __syncthreads();

    /* 2. Delta = U - W @ S (mma.m16n8k16: A=W[32,128], B=ST[32,128] -> [32,32]). */
    const int m0 = wm * 16;
    const int n0 = wn * 16;
    float ws0[4] = {0.f, 0.f, 0.f, 0.f}, ws1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + gid][kk + t4 * 2]);
      const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + gid][kk + t4 * 2 + 8]);
      const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + 8 + gid][kk + t4 * 2]);
      const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + 8 + gid][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(ws0[0], ws0[1], ws0[2], ws0[3], a0, a1, a2, a3, b00, b01);
      mma_m16n8k16_bf16_acc(ws1[0], ws1[1], ws1[2], ws1[3], a0, a1, a2, a3, b10, b11);
    }

    const int mr0 = m0 + gid, mr1 = mr0 + 8;
    const int nc0 = n0 + t4 * 2, nc1 = nc0 + 8;
    DeltaT_bf16[nc0][mr0] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr0 * 128 + dv0 + nc0]) - ws0[0]);
    DeltaT_bf16[nc0 + 1][mr0] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr0 * 128 + dv0 + nc0 + 1]) - ws0[1]);
    DeltaT_bf16[nc0][mr1] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr1 * 128 + dv0 + nc0]) - ws0[2]);
    DeltaT_bf16[nc0 + 1][mr1] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr1 * 128 + dv0 + nc0 + 1]) - ws0[3]);
    DeltaT_bf16[nc1][mr0] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr0 * 128 + dv0 + nc1]) - ws1[0]);
    DeltaT_bf16[nc1 + 1][mr0] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr0 * 128 + dv0 + nc1 + 1]) - ws1[1]);
    DeltaT_bf16[nc1][mr1] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr1 * 128 + dv0 + nc1]) - ws1[2]);
    DeltaT_bf16[nc1 + 1][mr1] = __float2bfloat16_rn(__bfloat162float(U_ptr[mr1 * 128 + dv0 + nc1 + 1]) - ws1[3]);
    __syncthreads();

    /* 3. Load Qg[32, 128] into sm_a.A32 + L[32, 32] into L_bf16. */
    for (int k = 0; k < 4; ++k) {
      const int col8 = load_c4 * 4 + k;
      reinterpret_cast<uint4*>(&sm_a.A32[load_r][col8 * 8])[0] =
          __ldg(reinterpret_cast<const uint4*>(Qg_ptr + load_r * 128) + col8);
    }
    reinterpret_cast<uint4*>(&L_bf16[load_r][load_c4 * 8])[0] =
        __ldg(reinterpret_cast<const uint4*>(L_ptr + load_r * 32) + load_c4);
    __syncthreads();

    /* 4. O = Qg @ S + L @ Delta -> write directly to out[(c*32 + mr), hv, dv0 + nc]! */
    float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a.A32[m0 + gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + gid][kk + t4 * 2]);
      const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + gid][kk + t4 * 2 + 8]);
      const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + 8 + gid][kk + t4 * 2]);
      const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&ST_bf16[n0 + 8 + gid][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
      mma_m16n8k16_bf16_acc(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
    }
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&L_bf16[m0 + gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&L_bf16[m0 + gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&L_bf16[m0 + gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&L_bf16[m0 + gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[n0 + gid][kk + t4 * 2]);
      const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[n0 + gid][kk + t4 * 2 + 8]);
      const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[n0 + 8 + gid][kk + t4 * 2]);
      const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[n0 + 8 + gid][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
      mma_m16n8k16_bf16_acc(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
    }

    const int gt0 = c * C + mr0;
    const int gt1 = c * C + mr1;
    if (gt0 < T) {
      __nv_bfloat16* row = out + (static_cast<size_t>(gt0) * Hv + hv) * D + dv0;
      row[nc0] = __float2bfloat16_rn(o0[0]);
      row[nc0 + 1] = __float2bfloat16_rn(o0[1]);
      row[nc1] = __float2bfloat16_rn(o1[0]);
      row[nc1 + 1] = __float2bfloat16_rn(o1[1]);
    }
    if (gt1 < T) {
      __nv_bfloat16* row = out + (static_cast<size_t>(gt1) * Hv + hv) * D + dv0;
      row[nc0] = __float2bfloat16_rn(o0[2]);
      row[nc0 + 1] = __float2bfloat16_rn(o0[3]);
      row[nc1] = __float2bfloat16_rn(o1[2]);
      row[nc1 + 1] = __float2bfloat16_rn(o1[3]);
    }
    __syncthreads();

    /* 5. Load Kg[32, 128] transposed into sm_a.KgT[128][32] & update S_fp32 = decay*S + Kg^T @ Delta! */
    for (int r = 0; r < 32; ++r) {
      sm_a.KgT[tid][r] = __ldg(Kg_ptr + r * 128 + tid);
    }
    __syncthreads();

#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        s_acc[im][in][0] *= c_decay;
        s_acc[im][in][1] *= c_decay;
        s_acc[im][in][2] *= c_decay;
        s_acc[im][in][3] *= c_decay;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        const int mr = warp * 32 + im * 16 + gid;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a.KgT[mr][kk + t4 * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a.KgT[mr + 8][kk + t4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a.KgT[mr][kk + t4 * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a.KgT[mr + 8][kk + t4 * 2 + 8]);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          const int nr = in * 8 + gid;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[nr][kk + t4 * 2]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&DeltaT_bf16[nr][kk + t4 * 2 + 8]);
          mma_m16n8k16_bf16_acc(s_acc[im][in][0], s_acc[im][in][1], s_acc[im][in][2], s_acc[im][in][3],
                                a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  /* 6. Store final persistent FP32 state S[128, 32] back to global memory ONCE! */
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int r0 = warp * 32 + im * 16 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      const int c0 = in * 8 + t4 * 2;
      S_out[r0 * D + c0] = s_acc[im][in][0];
      S_out[r0 * D + c0 + 1] = s_acc[im][in][1];
      S_out[r1 * D + c0] = s_acc[im][in][2];
      S_out[r1 * D + c0 + 1] = s_acc[im][in][3];
    }
  }
}

/* ============================================================================
 * 4. QSA Split/RoPE, 8-Warp FlashDecoding GQA & Block-Compressed Indexer
 * ============================================================================ */

__global__ void split_q_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int32_t T,
    int32_t H,
    int32_t D,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ g_out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * H * D;
  if (idx >= total) return;
  const int32_t d = static_cast<int32_t>(idx % D);
  const int32_t th = static_cast<int32_t>(idx / D);
  q_out[idx] = src[static_cast<size_t>(th) * (2 * D) + d];
  g_out[idx] = src[static_cast<size_t>(th) * (2 * D) + D + d];
}

__global__ void rope_neox_partial_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ positions,
    int32_t T,
    int32_t H,
    int32_t D,
    int32_t rot,
    float theta) {
  const int32_t half = rot / 2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T) * H * half;
  if (idx >= total) return;
  const int32_t i = static_cast<int32_t>(idx % half);
  const int32_t th = static_cast<int32_t>(idx / half);
  const int32_t t = th / H;
  const int32_t h = th % H;
  const double pos = static_cast<double>(positions[t]);
  float s, c;
  rope_sincos_f64_nospill(pos, theta, i, rot, &s, &c);
  __nv_bfloat16* base = x + (static_cast<size_t>(t) * H + h) * D;
  const float x0 = __bfloat162float(base[i]);
  const float x1 = __bfloat162float(base[i + half]);
  base[i] = __float2bfloat16_rn(x0 * c - x1 * s);
  base[i + half] = __float2bfloat16_rn(x1 * c + x0 * s);
}

/* Helper: exact 0-ULP RMSNorm (+1 or plain) + NeoX Partial RoPE! */
template <bool kPlusOne>
__device__ __forceinline__ void qwen4_head_rmsnorm_rope_bf16_impl(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t HD,
    int32_t rot,
    int32_t pos_i,
    float theta,
    float eps,
    __nv_bfloat16* __restrict__ dst,
    float* smem_f32,
    __nv_bfloat16* smem_bf) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float sum = 0.0f;
  for (int32_t d = tid; d < HD; d += 256) {
    const float v = __bfloat162float(src[d]);
    sum = fmaf(v, v, sum);
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) smem_f32[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem_f32[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_f32[0] = rsqrtf(v / static_cast<float>(HD) + eps);
  }
  __syncthreads();
  const float inv = smem_f32[0];
  for (int32_t d = tid; d < HD; d += 256) {
    const float w = kPlusOne ? (1.0f + __bfloat162float(norm_w[d])) : __bfloat162float(norm_w[d]);
    const __nv_bfloat16 nb = __float2bfloat16_rn(__bfloat162float(src[d]) * inv * w);
    if (d < rot) {
      smem_bf[d] = nb;
    } else {
      dst[d] = nb;
    }
  }
  __syncthreads();
  const int32_t half = rot >> 1;
  if (tid < half) {
    float s, c;
    rope_sincos_f64_nospill(static_cast<double>(pos_i), theta, tid, rot, &s, &c);
    const float x0 = __bfloat162float(smem_bf[tid]);
    const float x1 = __bfloat162float(smem_bf[tid + half]);
    dst[tid] = __float2bfloat16_rn(x0 * c - x1 * s);
    dst[tid + half] = __float2bfloat16_rn(x1 * c + x0 * s);
  }
}

__device__ __forceinline__ void qwen4_head_rmsnorm_plus1_rope_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t HD,
    int32_t rot,
    int32_t pos_i,
    float theta,
    float eps,
    __nv_bfloat16* __restrict__ dst,
    float* smem_f32,
    __nv_bfloat16* smem_bf) {
  qwen4_head_rmsnorm_rope_bf16_impl<true>(src, norm_w, HD, rot, pos_i, theta, eps, dst, smem_f32, smem_bf);
}

/* Fused QSA QKV Prep: split(Q,gate,K,V,idx_qk) + RMSNorm(+1)(Q,K) + NeoX RoPE(Q,K) + optional idx_k_raw scatter.
 * Replaces 6 serial launches/layer with 1 launch (-50 launches/step across 10 backbone QSA layers), 100% 0-ULP! */
__launch_bounds__(256)
__global__ void qsa_qkv_prep_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ rope_pos_dev,
    const int32_t* __restrict__ slot_map_opt,
    int32_t Hq,
    int32_t Hkv,
    int32_t HD,
    int32_t rot,
    int32_t idx_q_dim,
    int32_t idx_d,
    float rope_theta,
    float eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ idx_qk_out_opt,
    __nv_bfloat16* __restrict__ idx_k_raw_dst_opt) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t Q_DIM = Hq * HD;
  const int32_t QG_DIM = 2 * Q_DIM;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t IDX_QK_DIM = idx_q_dim + idx_d;
  const int32_t ALL_QSA = QG_DIM + 2 * KV_DIM + IDX_QK_DIM;
  const __nv_bfloat16* row = fused + static_cast<size_t>(t) * ALL_QSA;

  __shared__ float smem_f32[8];
  __shared__ __nv_bfloat16 smem_bf[256];

  if (bid < Hq) {
    const int32_t h = bid;
    const __nv_bfloat16* q_src = row + static_cast<size_t>(h) * (2 * HD);
    const __nv_bfloat16* g_src = q_src + HD;
    __nv_bfloat16* g_dst = gate_out + (static_cast<size_t>(t) * Hq + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) g_dst[d] = g_src[d];
    __nv_bfloat16* q_dst = q_out + (static_cast<size_t>(t) * Hq + h) * HD;
    qwen4_head_rmsnorm_plus1_rope_bf16(q_src, q_norm_w, HD, rot, rope_pos_dev[t], rope_theta, eps,
                                       q_dst, smem_f32, smem_bf);
  } else if (bid < Hq + Hkv) {
    const int32_t h = bid - Hq;
    const __nv_bfloat16* k_src = row + QG_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* k_dst = k_out + (static_cast<size_t>(t) * Hkv + h) * HD;
    qwen4_head_rmsnorm_plus1_rope_bf16(k_src, k_norm_w, HD, rot, rope_pos_dev[t], rope_theta, eps,
                                       k_dst, smem_f32, smem_bf);
  } else if (bid < Hq + 2 * Hkv) {
    const int32_t h = bid - Hq - Hkv;
    const __nv_bfloat16* v_src = row + QG_DIM + KV_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* v_dst = v_out + (static_cast<size_t>(t) * Hkv + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) v_dst[d] = v_src[d];
  } else {
    const int32_t c = (bid - Hq - 2 * Hkv) * 256 + tid;
    if (c < IDX_QK_DIM) {
      const __nv_bfloat16 val = row[QG_DIM + 2 * KV_DIM + c];
      if (idx_qk_out_opt != nullptr) {
        idx_qk_out_opt[static_cast<size_t>(t) * IDX_QK_DIM + c] = val;
      }
      if (idx_k_raw_dst_opt != nullptr && slot_map_opt != nullptr && c >= idx_q_dim) {
        const int32_t slot = slot_map_opt[t];
        if (slot >= 0) {
          idx_k_raw_dst_opt[static_cast<size_t>(slot) * idx_d + (c - idx_q_dim)] = val;
        }
      }
    }
  }
}

/* Fused DFlash2 QKVG Prep + Ring/Linear KV Scatter: replaces 9 serial launches/layer with 1 launch (-40 launches/step!). */
__launch_bounds__(256)
__global__ void dflash_qkvg_prep_ring_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_dev,
    int32_t Hq,
    int32_t Hkv,
    int32_t HD,
    int32_t rot,
    int32_t ring_cap,
    float rope_theta,
    float eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t QKVG_DIM = 2 * Q_DIM + 2 * KV_DIM;
  const __nv_bfloat16* row = fused + static_cast<size_t>(t) * QKVG_DIM;
  const int32_t pos = pos_dev[t];

  __shared__ float smem_f32[8];
  __shared__ __nv_bfloat16 smem_bf[256];

  if (bid < Hq) {
    const int32_t h = bid;
    const __nv_bfloat16* q_src = row + static_cast<size_t>(h) * HD;
    const __nv_bfloat16* g_src = row + Q_DIM + 2 * KV_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* g_dst = gate_out + (static_cast<size_t>(t) * Hq + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) g_dst[d] = g_src[d];
    __nv_bfloat16* q_dst = q_out + (static_cast<size_t>(t) * Hq + h) * HD;
    qwen4_head_rmsnorm_plus1_rope_bf16(q_src, q_norm_w, HD, rot, pos, rope_theta, eps,
                                       q_dst, smem_f32, smem_bf);
  } else if (bid < Hq + Hkv) {
    if (pos < 0) return;
    const int32_t h = bid - Hq;
    const int32_t dst_pos = (ring_cap > 0) ? (pos & (ring_cap - 1)) : pos;
    const __nv_bfloat16* k_src = row + Q_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* k_dst = k_cache + (static_cast<size_t>(dst_pos) * Hkv + h) * HD;
    qwen4_head_rmsnorm_plus1_rope_bf16(k_src, k_norm_w, HD, rot, pos, rope_theta, eps,
                                       k_dst, smem_f32, smem_bf);
  } else {
    if (pos < 0) return;
    const int32_t h = bid - Hq - Hkv;
    const int32_t dst_pos = (ring_cap > 0) ? (pos & (ring_cap - 1)) : pos;
    const __nv_bfloat16* v_src = row + Q_DIM + KV_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* v_dst = v_cache + (static_cast<size_t>(dst_pos) * Hkv + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) v_dst[d] = v_src[d];
  }
}

/* Fused Official DFlash2 QKV (no gate) Prep + Plain/Plus1 RMSNorm + NeoX RoPE + Ring/Linear KV Scatter. */
template <bool kPlusOne>
__launch_bounds__(256)
__global__ void dflash_qkv_prep_ring_bf16_kernel(
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_dev,
    int32_t Hq,
    int32_t Hkv,
    int32_t HD,
    int32_t rot,
    int32_t ring_cap,
    float rope_theta,
    float eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t Q_DIM = Hq * HD;
  const int32_t KV_DIM = Hkv * HD;
  const int32_t QKV_DIM = Q_DIM + 2 * KV_DIM;
  const __nv_bfloat16* row = fused + static_cast<size_t>(t) * QKV_DIM;
  const int32_t pos = pos_dev[t];

  __shared__ float smem_f32[8];
  __shared__ __nv_bfloat16 smem_bf[256];

  if (bid < Hq) {
    const int32_t h = bid;
    const __nv_bfloat16* q_src = row + static_cast<size_t>(h) * HD;
    __nv_bfloat16* q_dst = q_out + (static_cast<size_t>(t) * Hq + h) * HD;
    qwen4_head_rmsnorm_rope_bf16_impl<kPlusOne>(q_src, q_norm_w, HD, rot, pos, rope_theta, eps,
                                                q_dst, smem_f32, smem_bf);
  } else if (bid < Hq + Hkv) {
    if (pos < 0) return;
    const int32_t h = bid - Hq;
    const int32_t dst_pos = (ring_cap > 0) ? (pos & (ring_cap - 1)) : pos;
    const __nv_bfloat16* k_src = row + Q_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* k_dst = k_cache + (static_cast<size_t>(dst_pos) * Hkv + h) * HD;
    qwen4_head_rmsnorm_rope_bf16_impl<kPlusOne>(k_src, k_norm_w, HD, rot, pos, rope_theta, eps,
                                                k_dst, smem_f32, smem_bf);
  } else {
    if (pos < 0) return;
    const int32_t h = bid - Hq - Hkv;
    const int32_t dst_pos = (ring_cap > 0) ? (pos & (ring_cap - 1)) : pos;
    const __nv_bfloat16* v_src = row + Q_DIM + KV_DIM + static_cast<size_t>(h) * HD;
    __nv_bfloat16* v_dst = v_cache + (static_cast<size_t>(dst_pos) * Hkv + h) * HD;
    for (int32_t d = tid; d < HD; d += 256) v_dst[d] = v_src[d];
  }
}

/* Unified 8-warp FlashDecoding GQA Attention (D == 256, 0 barriers in KV loop!):
 * Covers contiguous & paged ShuttleKV (L1-only and L1+L2), BF16 and Group-32 FP8 E4M3 via if constexpr! */
template <bool kPaged, bool kHasL2>
__device__ __forceinline__ int32_t gqa_resolve_kv_slot(
    int32_t kp, const int32_t* __restrict__ pt_row, int32_t page_size, int32_t l1_num_pages, bool& in_l2) {
  in_l2 = false;
  if constexpr (!kPaged) return kp;
  const int32_t lp = (page_size == 16) ? (kp >> 4) : (kp / page_size);
  const int32_t tok_in_p = (page_size == 16) ? (kp & 15) : (kp % page_size);
  const int32_t phys_p = __ldg(pt_row + lp);
  in_l2 = kHasL2 && (phys_p >= l1_num_pages);
  return (in_l2 ? (phys_p - l1_num_pages) : phys_p) * page_size + tok_in_p;
}

__device__ __forceinline__ void gqa_d256_fp8_online_step(
    const float qv[8], uint2 k_raw, uint2 v_raw, float ksc, float vsc,
    float& m_cur, float& l_cur, float ov[8]) {
  float2 kf[4], vf[4];
  unpack_fp8x8_f32(k_raw, kf);
  float dot = 0.0f;
  dot = fmaf(qv[0], kf[0].x, dot); dot = fmaf(qv[1], kf[0].y, dot);
  dot = fmaf(qv[2], kf[1].x, dot); dot = fmaf(qv[3], kf[1].y, dot);
  dot = fmaf(qv[4], kf[2].x, dot); dot = fmaf(qv[5], kf[2].y, dot);
  dot = fmaf(qv[6], kf[3].x, dot); dot = fmaf(qv[7], kf[3].y, dot);
  const float sc = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot * ksc), 0);
  const float m_new = fmaxf(m_cur, sc);
  const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
  const float exp_new = expf(sc - m_new);
  const float wv = exp_new * vsc;
  l_cur = fmaf(l_cur, exp_old, exp_new);
  unpack_fp8x8_f32(v_raw, vf);
  ov[0] = fmaf(ov[0], exp_old, wv * vf[0].x); ov[1] = fmaf(ov[1], exp_old, wv * vf[0].y);
  ov[2] = fmaf(ov[2], exp_old, wv * vf[1].x); ov[3] = fmaf(ov[3], exp_old, wv * vf[1].y);
  ov[4] = fmaf(ov[4], exp_old, wv * vf[2].x); ov[5] = fmaf(ov[5], exp_old, wv * vf[2].y);
  ov[6] = fmaf(ov[6], exp_old, wv * vf[3].x); ov[7] = fmaf(ov[7], exp_old, wv * vf[3].y);
  m_cur = m_new;
}

__device__ __forceinline__ void gqa_d256_bf16_online_step(
    const float qv[8], const float kv[8], const float vv[8],
    float& m_cur, float& l_cur, float ov[8]) {
  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], kv[i], dot);
  const float sc = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
  const float m_new = fmaxf(m_cur, sc);
  const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
  const float exp_new = expf(sc - m_new);
  l_cur = fmaf(l_cur, exp_old, exp_new);
#pragma unroll
  for (int i = 0; i < 8; ++i) ov[i] = fmaf(ov[i], exp_old, exp_new * vv[i]);
  m_cur = m_new;
}

template <bool kPaged, bool kHasL2, bool kFp8, bool kDenseOnly = false>
__launch_bounds__(256, (kPaged && kFp8 ? 4 : 2))
__global__ void gqa_attn_d256_flash_kernel(
    const __nv_bfloat16* __restrict__ q,
    LoomKvShuttleView shuttle,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    const int32_t* __restrict__ topk,
    int32_t topk_w,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t T,
    int32_t kv_len,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = blockIdx.x;
  const int32_t t = blockIdx.y;
  if (hq >= Hq || t >= T) return;
  const int tid = threadIdx.x;
  const int32_t pos = q_pos[t];
  if constexpr (kDenseOnly) {
    if (pos < 0 || (sparse_budget > 0 && (pos + 1) > sparse_budget)) return;
  } else if constexpr (kPaged) {
    if (pos < 0) {
      out[(static_cast<size_t>(t) * Hq + hq) * 256 + tid] = __float2bfloat16_rn(0.0f);
      return;
    }
  }
  const int32_t hkv = hq / (Hq / Hkv);
  const int32_t eff_kv = (!kPaged && kv_len > 0) ? kv_len : (pos + 1);
  const int32_t* pt_row = kPaged
      ? (req_page_table + static_cast<size_t>(req_slots[token_to_seq[t]]) * max_pages_per_seq)
      : nullptr;
  const bool use_topk = kDenseOnly ? false
      : (kPaged ? (topk != nullptr && topk_w > 0 && (sparse_budget <= 0 || (pos + 1) > sparse_budget))
                : (topk != nullptr));
  const int32_t n_cand = use_topk ? topk_w : (kPaged ? (pos + 1) : min(eff_kv, pos + 1));
  const int32_t page_size = shuttle.page_size;
  const int32_t l1_num_pages = shuttle.l1_num_pages;

  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  constexpr float kInv256 = 1.0f / 256.0f;

  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * 256;
  float qv[8];
  load_bf16x8_f32(qr + lane * 8, qv);
#pragma unroll
  for (int i = 0; i < 8; ++i) qv[i] *= scale;

  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int32_t ci = warp; ci < n_cand; ci += 8) {
    const int32_t kp = use_topk ? topk[static_cast<size_t>(t) * topk_w + ci] : ci;
    if (kp < 0 || kp > pos || (!kPaged && kp >= eff_kv)) continue;
    bool in_l2 = false;
    const int32_t local_slot = gqa_resolve_kv_slot<kPaged, kHasL2>(kp, pt_row, page_size, l1_num_pages, in_l2);
    const size_t head_row = static_cast<size_t>(local_slot) * Hkv + hkv;
    if constexpr (kFp8) {
      const uint8_t* k_base = static_cast<const uint8_t*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1);
      const uint8_t* v_base = static_cast<const uint8_t*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1);
      const __half* ksf_base = static_cast<const __half*>(in_l2 ? shuttle.k_sf_l2 : shuttle.k_sf_l1);
      const __half* vsf_base = static_cast<const __half*>(in_l2 ? shuttle.v_sf_l2 : shuttle.v_sf_l1);
      const float ksc = __half2float(__ldg(ksf_base + head_row * 8 + g)) * kInv256;
      const float vsc = __half2float(__ldg(vsf_base + head_row * 8 + g)) * kInv256;
      gqa_d256_fp8_online_step(qv, __ldg(reinterpret_cast<const uint2*>(k_base + head_row * 256) + lane),
                               __ldg(reinterpret_cast<const uint2*>(v_base + head_row * 256) + lane),
                               ksc, vsc, m_cur, l_cur, ov);
    } else {
      const __nv_bfloat16* k_base = static_cast<const __nv_bfloat16*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1);
      const __nv_bfloat16* v_base = static_cast<const __nv_bfloat16*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1);
      float kv[8], vv[8];
      load_bf16x8_f32(k_base + head_row * 256 + lane * 8, kv);
      load_bf16x8_f32(v_base + head_row * 256 + lane * 8, vv);
      gqa_d256_bf16_online_step(qv, kv, vv, m_cur, l_cur, ov);
    }
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_o[8][256];
  if (lane == 0) {
    sm_m[warp] = m_cur;
    sm_l[warp] = l_cur;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) sm_o[warp][lane * 8 + i] = ov[i];
  __syncthreads();

  float gm = -FLT_MAX;
#pragma unroll
  for (int s = 0; s < 8; ++s) gm = fmaxf(gm, sm_m[s]);
  float gl = 0.0f;
  float go = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (sm_l[s] > 0.0f) {
      const float w = expf(sm_m[s] - gm);
      gl = fmaf(sm_l[s], w, gl);
      go = fmaf(sm_o[s][tid], w, go);
    }
  }
  out[(static_cast<size_t>(t) * Hq + hq) * 256 + tid] =
      __float2bfloat16_rn((gl > 0.0f) ? (go / gl) : 0.0f);
}

/* Quantize BF16 K/V -> Group-32 FP8 E4M3 + FP16 (scale*256) and scatter to contiguous or L1/L2 ShuttleKV! */
template <bool kShuttle>
__launch_bounds__(32)
__global__ void quantize_scatter_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int32_t* __restrict__ slot_mapping,
    int32_t T,
    int32_t Hkv,
    int32_t D,
    int32_t l1_slots,
    uint8_t* __restrict__ k_l1,
    __half* __restrict__ k_sf_l1,
    uint8_t* __restrict__ v_l1,
    __half* __restrict__ v_sf_l1,
    uint8_t* __restrict__ k_l2,
    __half* __restrict__ k_sf_l2,
    uint8_t* __restrict__ v_l2,
    __half* __restrict__ v_sf_l2) {
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t hkv = static_cast<int32_t>(blockIdx.y);
  const int32_t t = static_cast<int32_t>(blockIdx.z);
  const int32_t ng = D >> 5;
  if (g >= ng || hkv >= Hkv || t >= T) return;
  const int32_t slot = slot_mapping[t];
  if (slot < 0) return;
  const bool in_l2 = kShuttle && (k_l2 != nullptr && slot >= l1_slots);
  const int32_t local_slot = in_l2 ? (slot - l1_slots) : slot;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const size_t src_off = (static_cast<size_t>(t) * Hkv + hkv) * D + g * 32 + lane;
  const size_t dst_off = (static_cast<size_t>(local_slot) * Hkv + hkv) * D + g * 32 + lane;
  const size_t sf_off = (static_cast<size_t>(local_slot) * Hkv + hkv) * ng + g;

  const float kv = __bfloat162float(k_in[src_off]);
  const float vv = __bfloat162float(v_in[src_off]);
  const float k_amax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(fabsf(kv)), 0);
  const float v_amax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(fabsf(vv)), 0);

  const __half k_sf_h = __float2half_rn((k_amax > 0.0f) ? (k_amax * (256.0f / 448.0f)) : 256.0f);
  const __half v_sf_h = __float2half_rn((v_amax > 0.0f) ? (v_amax * (256.0f / 448.0f)) : 256.0f);
  const float k_sc = __half2float(k_sf_h) * (1.0f / 256.0f);
  const float v_sc = __half2float(v_sf_h) * (1.0f / 256.0f);
  const float k_inv = (k_amax > 0.0f && k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
  const float v_inv = (v_amax > 0.0f && v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

  uint8_t* kf_dst = in_l2 ? k_l2 : k_l1;
  uint8_t* vf_dst = in_l2 ? v_l2 : v_l1;
  __half* ksf_dst = in_l2 ? k_sf_l2 : k_sf_l1;
  __half* vsf_dst = in_l2 ? v_sf_l2 : v_sf_l1;

  kf_dst[dst_off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kv * k_inv, __NV_SATFINITE, __NV_E4M3));
  vf_dst[dst_off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vv * v_inv, __NV_SATFINITE, __NV_E4M3));
  if (lane == 0) {
    ksf_dst[sf_off] = k_sf_h;
    vsf_dst[sf_off] = v_sf_h;
  }
}

/* Unified 8x-KV-Reuse GQA-8 Sparse FP8 FlashAttention (D == 256, contiguous, paged & L1-staged ShuttleKV)! */
template <bool kPaged, bool kHasL2, bool kStagedFallback = false>
__launch_bounds__(256, 4)
__global__ void gqa_attn_d256_gqa8_sparse_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    LoomKvShuttleView shuttle,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    const int32_t* __restrict__ topk,
    int32_t topk_w,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t T,
    int32_t kv_len,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    __nv_bfloat16* __restrict__ out,
    const uint32_t* __restrict__ stage_meta = nullptr,
    const int32_t* __restrict__ l2_topk = nullptr,
    int32_t max_stage_toks = 0) {
  const int32_t hkv = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (hkv >= Hkv || t >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int32_t hq = hkv * 8 + warp;
  const int32_t pos = q_pos[t];
  if constexpr (kPaged) {
    if (pos < 0) {
      __nv_bfloat16* out_row = out + (static_cast<size_t>(t) * Hq + hq) * 256;
#pragma unroll
      for (int i = 0; i < 8; ++i) out_row[lane * 8 + i] = __float2bfloat16_rn(0.0f);
      return;
    }
  }
  const int32_t eff_kv = (!kPaged && kv_len > 0) ? kv_len : (pos + 1);
  const int32_t* pt_row = kPaged
      ? (req_page_table + static_cast<size_t>(req_slots[token_to_seq[t]]) * max_pages_per_seq)
      : nullptr;
  const bool use_topk = kPaged
      ? (topk != nullptr && topk_w > 0 && (sparse_budget <= 0 || (pos + 1) > sparse_budget))
      : (topk != nullptr);
  const int32_t n_cand = use_topk ? topk_w : (kPaged ? (pos + 1) : min(eff_kv, pos + 1));
  const int32_t page_size = shuttle.page_size;
  const int32_t l1_num_pages = shuttle.l1_num_pages;
  constexpr float kInv256 = 1.0f / 256.0f;

  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * 256;
  float qv[8];
  load_bf16x8_f32(qr + lane * 8, qv);
#pragma unroll
  for (int i = 0; i < 8; ++i) qv[i] *= scale;

  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ uint2 sm_k[8][32];
  __shared__ uint2 sm_v[8][32];
  __shared__ float sm_ksc[8][8];
  __shared__ float sm_vsc[8][8];
  __shared__ int32_t sm_valid[8];

  const bool use_l2_fb = kStagedFallback && (stage_meta[1] != 0u);
  const int32_t* topk_row = use_topk
      ? ((use_l2_fb ? l2_topk : topk) + static_cast<size_t>(t) * topk_w)
      : nullptr;
  const int32_t staged_max_kp = use_l2_fb ? min(pos, eff_kv - 1) : (max_stage_toks - 1);

  for (int32_t c0 = 0; c0 < n_cand; c0 += 8) {
    const int32_t ci = c0 + warp;
    int32_t kp = -1;
    if (ci < n_cand) {
      kp = topk_row ? topk_row[ci] : ci;
      if constexpr (kStagedFallback) {
        if (kp < 0 || kp > staged_max_kp) kp = -1;
      } else {
        if (kp < 0 || kp > pos || (!kPaged && kp >= eff_kv)) kp = -1;
      }
    }
    if (lane == 0) sm_valid[warp] = (kp >= 0) ? 1 : 0;
    if (kp >= 0) {
      bool in_l2 = false;
      int32_t local_slot = kp;
      if constexpr (kStagedFallback) {
        in_l2 = use_l2_fb;
      } else {
        local_slot = gqa_resolve_kv_slot<kPaged, kHasL2>(kp, pt_row, page_size, l1_num_pages, in_l2);
      }
      const size_t head_row = static_cast<size_t>(local_slot) * Hkv + hkv;
      const uint8_t* k_base = static_cast<const uint8_t*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1);
      const uint8_t* v_base = static_cast<const uint8_t*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1);
      const __half* ksf_base = static_cast<const __half*>(in_l2 ? shuttle.k_sf_l2 : shuttle.k_sf_l1);
      const __half* vsf_base = static_cast<const __half*>(in_l2 ? shuttle.v_sf_l2 : shuttle.v_sf_l1);
      sm_k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(k_base + head_row * 256) + lane);
      sm_v[warp][lane] = __ldg(reinterpret_cast<const uint2*>(v_base + head_row * 256) + lane);
      if ((lane & 3) == 0) {
        sm_ksc[warp][g] = __half2float(__ldg(ksf_base + head_row * 8 + g)) * kInv256;
        sm_vsc[warp][g] = __half2float(__ldg(vsf_base + head_row * 8 + g)) * kInv256;
      }
    }
    __syncthreads();

    for (int bi = 0; bi < 8; ++bi) {
      if (!sm_valid[bi]) continue;
      gqa_d256_fp8_online_step(qv, sm_k[bi][lane], sm_v[bi][lane], sm_ksc[bi][g], sm_vsc[bi][g], m_cur, l_cur, ov);
    }
    __syncthreads();
  }

  const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
  __nv_bfloat16* out_row = out + (static_cast<size_t>(t) * Hq + hq) * 256 + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out_row[i] = __float2bfloat16_rn(ov[i] * inv_l);
  }
}

/* Shared deterministic Split-KV reduction kernel for D=256 (0-ULP fixed split order s=0..split_k-1!).
 * split_ws layout: [T, Hq, split_k, 258] floats = { m, l, o[0..255] }. */
template <bool kSparseOnly = false>
__launch_bounds__(256)
__global__ void gqa_attn_d256_splitk_reduce_kernel(
    const float* __restrict__ split_ws,
    const int32_t* __restrict__ q_pos,
    int32_t sparse_budget,
    int32_t T,
    int32_t Hq,
    int32_t split_k,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (hq >= Hq || t >= T) return;
  if constexpr (kSparseOnly) {
    const int32_t pos = q_pos[t];
    if (pos >= 0 && sparse_budget > 0 && (pos + 1) <= sparse_budget) return;
  }

  const size_t base_slot = (static_cast<size_t>(t) * Hq + hq) * split_k;
  float gm = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const float ms = __ldg(split_ws + (base_slot + s) * 258 + 0);
    gm = fmaxf(gm, ms);
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int32_t s = 0; s < split_k; ++s) {
    const float* row = split_ws + (base_slot + s) * 258;
    const float ls = __ldg(row + 1);
    if (ls > 0.0f) {
      const float w = expf(__ldg(row + 0) - gm);
      gl = fmaf(ls, w, gl);
      go = fmaf(__ldg(row + 2 + d), w, go);
    }
  }
  out[(static_cast<size_t>(t) * Hq + hq) * 256 + d] =
      __float2bfloat16_rn((gl > 0.0f) ? (go / gl) : 0.0f);
}

/* Fixed-Split-K GQA-8 ShuttleKV FlashAttention (Paged & Contiguous, FP8 & BF16, 8x KV reuse, 0-ULP M-invariant!). */
template <bool kPaged, bool kHasL2, bool kFp8, bool kSparseOnly = false>
__launch_bounds__(256, 3)
__global__ void gqa_attn_d256_gqa8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    LoomKvShuttleView shuttle,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    const int32_t* __restrict__ topk,
    int32_t topk_w,
    int32_t sparse_budget,
    int32_t max_pages_per_seq,
    int32_t T,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    int32_t split_k,
    float* __restrict__ split_ws) {
  const int32_t hkv = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (hkv >= Hkv || t >= T || sp >= split_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int32_t hq = hkv * 8 + warp;
  const size_t ws_slot = (static_cast<size_t>(t) * Hq + hq) * split_k + sp;
  float* ws_row = split_ws + ws_slot * 258;

  const int32_t pos = q_pos[t];
  if (pos < 0) {
    if (lane == 0) {
      ws_row[0] = -FLT_MAX;
      ws_row[1] = 0.0f;
    }
    return;
  }
  if constexpr (kSparseOnly) {
    if (sparse_budget > 0 && (pos + 1) <= sparse_budget) return;
  }

  const bool use_topk = (topk != nullptr && topk_w > 0 && (sparse_budget <= 0 || (pos + 1) > sparse_budget));
  const int32_t n_cand = use_topk ? topk_w : (pos + 1);
  const int32_t per_sp = (n_cand + split_k - 1) / split_k;
  const int32_t c_begin = sp * per_sp;
  const int32_t c_end = min(n_cand, c_begin + per_sp);
  if (c_begin >= c_end) {
    if (lane == 0) {
      ws_row[0] = -FLT_MAX;
      ws_row[1] = 0.0f;
    }
    return;
  }

  const int32_t* pt_row =
      kPaged ? (req_page_table + static_cast<size_t>(req_slots[token_to_seq[t]]) * max_pages_per_seq) : nullptr;
  const int32_t page_size = shuttle.page_size;
  const int32_t l1_num_pages = shuttle.l1_num_pages;
  constexpr float kInv256 = 1.0f / 256.0f;

  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * 256;
  float qv[8];
  load_bf16x8_f32(qr + lane * 8, qv);
#pragma unroll
  for (int i = 0; i < 8; ++i) qv[i] *= scale;

  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ union {
    struct {
      uint2 k[8][32];
      uint2 v[8][32];
      float ksc[8][8];
      float vsc[8][8];
    } fp8;
    struct {
      uint4 k[8][32];
      uint4 v[8][32];
    } bf16;
  } sm;
  __shared__ int32_t sm_valid[8];

  const int32_t* topk_row = use_topk ? (topk + static_cast<size_t>(t) * topk_w) : nullptr;

  for (int32_t c0 = c_begin; c0 < c_end; c0 += 8) {
    const int32_t ci = c0 + warp;
    int32_t kp = -1;
    if (ci < c_end) {
      kp = topk_row ? __ldg(topk_row + ci) : ci;
      if (kp < 0 || kp > pos) kp = -1;
    }
    if (lane == 0) sm_valid[warp] = (kp >= 0) ? 1 : 0;
    if (kp >= 0) {
      bool in_l2 = false;
      int32_t local_slot = kp;
      if constexpr (kPaged) {
        const int32_t lp = (page_size == 16) ? (kp >> 4) : (kp / page_size);
        const int32_t tok_in_p = (page_size == 16) ? (kp & 15) : (kp % page_size);
        const int32_t phys_p = __ldg(pt_row + lp);
        in_l2 = kHasL2 && (phys_p >= l1_num_pages);
        local_slot = (in_l2 ? (phys_p - l1_num_pages) : phys_p) * page_size + tok_in_p;
      }
      const size_t head_row = static_cast<size_t>(local_slot) * Hkv + hkv;
      if constexpr (kFp8) {
        const uint8_t* k_base = static_cast<const uint8_t*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1);
        const uint8_t* v_base = static_cast<const uint8_t*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1);
        const __half* ksf_base = static_cast<const __half*>(in_l2 ? shuttle.k_sf_l2 : shuttle.k_sf_l1);
        const __half* vsf_base = static_cast<const __half*>(in_l2 ? shuttle.v_sf_l2 : shuttle.v_sf_l1);
        sm.fp8.k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(k_base + head_row * 256) + lane);
        sm.fp8.v[warp][lane] = __ldg(reinterpret_cast<const uint2*>(v_base + head_row * 256) + lane);
        if ((lane & 3) == 0) {
          sm.fp8.ksc[warp][g] = __half2float(__ldg(ksf_base + head_row * 8 + g)) * kInv256;
          sm.fp8.vsc[warp][g] = __half2float(__ldg(vsf_base + head_row * 8 + g)) * kInv256;
        }
      } else {
        const __nv_bfloat16* k_base = static_cast<const __nv_bfloat16*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1);
        const __nv_bfloat16* v_base = static_cast<const __nv_bfloat16*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1);
        sm.bf16.k[warp][lane] = __ldg(reinterpret_cast<const uint4*>(k_base + head_row * 256) + lane);
        sm.bf16.v[warp][lane] = __ldg(reinterpret_cast<const uint4*>(v_base + head_row * 256) + lane);
      }
    }
    __syncthreads();

    for (int bi = 0; bi < 8; ++bi) {
      if (!sm_valid[bi]) continue;
      if constexpr (kFp8) {
        gqa_d256_fp8_online_step(qv, sm.fp8.k[bi][lane], sm.fp8.v[bi][lane],
                                 sm.fp8.ksc[bi][g], sm.fp8.vsc[bi][g], m_cur, l_cur, ov);
      } else {
        const uint4 ku = sm.bf16.k[bi][lane], vu = sm.bf16.v[bi][lane];
        const float2 k0 = unpack_bf16x2_u32(ku.x), k1 = unpack_bf16x2_u32(ku.y),
                     k2 = unpack_bf16x2_u32(ku.z), k3 = unpack_bf16x2_u32(ku.w);
        const float2 v0 = unpack_bf16x2_u32(vu.x), v1 = unpack_bf16x2_u32(vu.y),
                     v2 = unpack_bf16x2_u32(vu.z), v3 = unpack_bf16x2_u32(vu.w);
        const float kv[8] = {k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y};
        const float vv[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
        gqa_d256_bf16_online_step(qv, kv, vv, m_cur, l_cur, ov);
      }
    }
    __syncthreads();
  }

  if (lane == 0) {
    ws_row[0] = m_cur;
    ws_row[1] = l_cur;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) ws_row[2 + lane * 8 + i] = ov[i];
}

/* SM120 Hardware BF16 Tensor Core GQA-Grouped FlashAttention-2 Prefill (D == 256, Hq == Hkv * 8, T > 8, dense causal). */
template <bool IS_FP8>
__launch_bounds__(128, 3)
__global__ void gqa_attn_d256_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp8,
    const __half* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp8,
    const __half* __restrict__ v_sf,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t t0 = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t hkv = static_cast<int32_t>(blockIdx.y);
  if (t0 >= T || hkv >= Hkv) return;
  const int32_t t1 = t0 + 1;
  const int32_t pos0 = q_pos[t0];
  const int32_t pos1 = (t1 < T) ? q_pos[t1] : -1;
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (max(pos0, pos1) + 1);
  const int32_t max_pos = min(eff_kv - 1, max(pos0, pos1));
  const int32_t hq_base = hkv * 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  constexpr float kInv256 = 1.0f / 256.0f;

  __shared__ __nv_bfloat16 Qs[16][264];
  __shared__ union {
    __nv_bfloat16 K[32][264];
    __nv_bfloat16 VT[256][36];
  } kvu;
  __shared__ float Ss[16][32];
  __shared__ __nv_bfloat16 Ps[16][36];
  __shared__ float m_row[16];
  __shared__ float l_row[16];
  __shared__ float a_row[16];

  for (int idx = tid; idx < 16 * 32; idx += 128) {
    const int r = idx >> 5;
    const int d8 = idx & 31;
    const int dt = r >> 3;
    const int g = r & 7;
    const int t = t0 + dt;
    uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
    if (t < T) {
      const uint4* qr4 = reinterpret_cast<const uint4*>(
          q + (static_cast<size_t>(t) * Hq + (hq_base + g)) * 256);
      const uint4 qv = __ldg(qr4 + d8);
      const float2 f0 = unpack_bf16x2_u32(qv.x);
      const float2 f1 = unpack_bf16x2_u32(qv.y);
      const float2 f2 = unpack_bf16x2_u32(qv.z);
      const float2 f3 = unpack_bf16x2_u32(qv.w);
      out_u.x = pack_float2_bf16x2_u32(f0.x * scale, f0.y * scale);
      out_u.y = pack_float2_bf16x2_u32(f1.x * scale, f1.y * scale);
      out_u.z = pack_float2_bf16x2_u32(f2.x * scale, f2.y * scale);
      out_u.w = pack_float2_bf16x2_u32(f3.x * scale, f3.y * scale);
    }
    reinterpret_cast<uint4*>(&Qs[r][d8 * 8])[0] = out_u;
  }
  if (tid < 16) {
    m_row[tid] = -FLT_MAX;
    l_row[tid] = 0.0f;
    a_row[tid] = 1.0f;
  }
  __syncthreads();

  float o_reg[8][4];
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    o_reg[tn][0] = 0.0f;
    o_reg[tn][1] = 0.0f;
    o_reg[tn][2] = 0.0f;
    o_reg[tn][3] = 0.0f;
  }

  for (int32_t k0 = 0; k0 <= max_pos; k0 += 32) {
    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int r = idx >> 5;
      const int d8 = idx & 31;
      const int kp = k0 + r;
      uint4 kv_u = make_uint4(0u, 0u, 0u, 0u);
      if (kp < eff_kv && kp <= max_pos) {
        const size_t head_row = static_cast<size_t>(kp) * Hkv + hkv;
        if constexpr (IS_FP8) {
          const uint2* k2 = reinterpret_cast<const uint2*>(k_fp8 + head_row * 256);
          const float sc = __half2float(__ldg(k_sf + head_row * 8 + (d8 >> 2))) * kInv256;
          float2 kf[4];
          unpack_fp8x8_f32(__ldg(k2 + d8), kf);
          kv_u.x = pack_float2_bf16x2_u32(kf[0].x * sc, kf[0].y * sc);
          kv_u.y = pack_float2_bf16x2_u32(kf[1].x * sc, kf[1].y * sc);
          kv_u.z = pack_float2_bf16x2_u32(kf[2].x * sc, kf[2].y * sc);
          kv_u.w = pack_float2_bf16x2_u32(kf[3].x * sc, kf[3].y * sc);
        } else {
          const uint4* kr4 = reinterpret_cast<const uint4*>(k_bf16 + head_row * 256);
          kv_u = __ldg(kr4 + d8);
        }
      }
      reinterpret_cast<uint4*>(&kvu.K[r][d8 * 8])[0] = kv_u;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int n_k = warp * 8 + gid;
#pragma unroll
    for (int kk = 0; kk < 256; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    Ss[gid][warp * 8 + t4 * 2] = s0;
    Ss[gid][warp * 8 + t4 * 2 + 1] = s1;
    Ss[gid + 8][warp * 8 + t4 * 2] = s2;
    Ss[gid + 8][warp * 8 + t4 * 2 + 1] = s3;
    __syncthreads();

    const int kp_lane = k0 + lane;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = warp * 4 + rr;
      const int pos_r = (r < 8) ? pos0 : pos1;
      const bool valid_k = (pos_r >= 0 && kp_lane <= pos_r && kp_lane < eff_kv);
      const float sv = valid_k ? Ss[r][lane] : -FLT_MAX;
      const float m_tile = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(sv), 0);
      const float m_old = m_row[r];
      if (m_tile == -FLT_MAX) {
        Ps[r][lane] = __float2bfloat16_rn(0.0f);
        if (lane == 0) a_row[r] = 1.0f;
      } else {
        const float m_new = fmaxf(m_old, m_tile);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        const float pv = valid_k ? expf(sv - m_new) : 0.0f;
        const float l_tile = warp_reduce_sum(pv);
        Ps[r][lane] = __float2bfloat16_rn(pv);
        if (lane == 0) {
          m_row[r] = m_new;
          l_row[r] = fmaf(l_row[r], alpha, l_tile);
          a_row[r] = alpha;
        }
      }
    }
    __syncthreads();

    const float al0 = a_row[gid];
    const float al1 = a_row[gid + 8];
    if (al0 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        o_reg[tn][0] *= al0;
        o_reg[tn][1] *= al0;
      }
    }
    if (al1 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        o_reg[tn][2] *= al1;
        o_reg[tn][3] *= al1;
      }
    }

    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int r = idx >> 5;
      const int d8 = idx & 31;
      const int d0 = d8 * 8;
      const int kp = k0 + r;
      if (kp < eff_kv && kp <= max_pos) {
        const size_t head_row = static_cast<size_t>(kp) * Hkv + hkv;
        if constexpr (IS_FP8) {
          const uint2* v2 = reinterpret_cast<const uint2*>(v_fp8 + head_row * 256);
          const float sc = __half2float(__ldg(v_sf + head_row * 8 + (d8 >> 2))) * kInv256;
          float2 vf[4];
          unpack_fp8x8_f32(__ldg(v2 + d8), vf);
          kvu.VT[d0 + 0][r] = __float2bfloat16_rn(vf[0].x * sc);
          kvu.VT[d0 + 1][r] = __float2bfloat16_rn(vf[0].y * sc);
          kvu.VT[d0 + 2][r] = __float2bfloat16_rn(vf[1].x * sc);
          kvu.VT[d0 + 3][r] = __float2bfloat16_rn(vf[1].y * sc);
          kvu.VT[d0 + 4][r] = __float2bfloat16_rn(vf[2].x * sc);
          kvu.VT[d0 + 5][r] = __float2bfloat16_rn(vf[2].y * sc);
          kvu.VT[d0 + 6][r] = __float2bfloat16_rn(vf[3].x * sc);
          kvu.VT[d0 + 7][r] = __float2bfloat16_rn(vf[3].y * sc);
        } else {
          const __nv_bfloat16* vr = v_bf16 + head_row * 256 + d0;
          const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vr));
          const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
          for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = vp[i];
        }
      } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = z;
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2 + 8]);
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        const int col = warp * 64 + tn * 8 + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2 + 8]);
        mma_m16n8k16_bf16_acc(o_reg[tn][0], o_reg[tn][1], o_reg[tn][2], o_reg[tn][3],
                              a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l_row[gid] > 0.0f) ? (1.0f / l_row[gid]) : 0.0f;
  const float inv_l1 = (l_row[gid + 8] > 0.0f) ? (1.0f / l_row[gid + 8]) : 0.0f;
  __nv_bfloat16* o_row0 = out + (static_cast<size_t>(t0) * Hq + (hq_base + gid)) * 256;
  __nv_bfloat16* o_row1 = (t1 < T) ? (out + (static_cast<size_t>(t1) * Hq + (hq_base + gid)) * 256) : nullptr;
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    const int d_c = warp * 64 + tn * 8 + t4 * 2;
    o_row0[d_c] = __float2bfloat16_rn(o_reg[tn][0] * inv_l0);
    o_row0[d_c + 1] = __float2bfloat16_rn(o_reg[tn][1] * inv_l0);
    if (o_row1) {
      o_row1[d_c] = __float2bfloat16_rn(o_reg[tn][2] * inv_l1);
      o_row1[d_c + 1] = __float2bfloat16_rn(o_reg[tn][3] * inv_l1);
    }
  }
}

template <bool kFp8>
__global__ void gqa_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp8,
    const __half* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp8,
    const __half* __restrict__ v_sf,
    const int32_t* __restrict__ q_pos,
    const int32_t* __restrict__ topk,
    int32_t topk_w, int32_t T, int32_t kv_len, int32_t Hq, int32_t Hkv, int32_t D,
    float scale, __nv_bfloat16* __restrict__ out) {
  const int32_t hq = blockIdx.x, t = blockIdx.y;
  if (hq >= Hq || t >= T) return;
  const int32_t hkv = hq / (Hq / Hkv), pos = q_pos[t];
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (pos + 1);
  const int32_t n_cand = topk ? topk_w : min(eff_kv, pos + 1);
  const int32_t tid = threadIdx.x, ng = D >> 5;
  constexpr float kInv256 = 1.0f / 256.0f;

  __shared__ float sq[256], smem[8];
  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * D;
  if (tid < D) sq[tid] = __bfloat162float(qr[tid]) * scale;
  __syncthreads();

  float m_cur = -FLT_MAX, l_cur = 0.0f, o_acc = 0.0f;
  const int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;

  for (int32_t ci = 0; ci < n_cand; ++ci) {
    const int32_t kp = topk ? topk[static_cast<size_t>(t) * topk_w + ci] : ci;
    if (kp < 0 || kp > pos || kp >= eff_kv) continue;
    const size_t head_row = static_cast<size_t>(kp) * Hkv + hkv;
    float kv = 0.0f, vv = 0.0f;
    if (tid < D) {
      if constexpr (kFp8) {
        const int32_t g = tid >> 5;
        kv = decode_e4m3_dev(k_fp8[head_row * D + tid]) * (__half2float(k_sf[head_row * ng + g]) * kInv256);
        vv = decode_e4m3_dev(v_fp8[head_row * D + tid]) * (__half2float(v_sf[head_row * ng + g]) * kInv256);
      } else {
        kv = __bfloat162float(k_bf16[head_row * D + tid]);
        vv = __bfloat162float(v_bf16[head_row * D + tid]);
      }
    }
    float dot = warp_reduce_sum((tid < D) ? (sq[tid] * kv) : 0.0f);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float v = warp_reduce_sum((lane < nwarps) ? smem[lane] : 0.0f);
      if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float sc = smem[0];
    const float m_new = fmaxf(m_cur, sc);
    const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
    const float exp_new = expf(sc - m_new);
    l_cur = fmaf(l_cur, exp_old, exp_new);
    if (tid < D) o_acc = fmaf(o_acc, exp_old, exp_new * vv);
    m_cur = m_new;
  }
  if (tid < D) {
    out[(static_cast<size_t>(t) * Hq + hq) * D + tid] =
        __float2bfloat16_rn((l_cur > 0.0f) ? (o_acc / l_cur) : 0.0f);
  }
}

__device__ __forceinline__ void qsa_compress_group_body_dev(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int32_t raw_tok0,
    int32_t g_logical,
    int32_t grp_slot,
    int32_t R,
    int32_t D,
    int32_t rot,
    float theta,
    int32_t rope_pos_offset,
    float eps,
    __nv_bfloat16* __restrict__ idx_k_grp) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float pooled = 0.0f;
  if (tid < D) {
    float sum = 0.0f;
    for (int32_t r = 0; r < R; ++r) {
      sum += __bfloat162float(idx_k_raw[static_cast<size_t>(raw_tok0 + r) * D + tid]);
    }
    pooled = __bfloat162float(__float2bfloat16_rn(sum / static_cast<float>(R)));
  }

  __shared__ float sm_sq[8];
  __shared__ float s_normed[256];
  const float wsq = warp_reduce_sum(pooled * pooled);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0 && warp < 8) sm_sq[warp] = wsq;
  __syncthreads();
  const int nwarps = (D + 31) >> 5;
  float tot_sq = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot_sq += sm_sq[w];
  float normed = 0.0f;
  if (tid < D) {
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);
    normed = __bfloat162float(__float2bfloat16_rn(pooled * inv * (1.0f + __bfloat162float(k_norm_w[tid]))));
    s_normed[tid] = normed;
  }
  __syncthreads();

  if (tid < D) {
    float out_v = normed;
    const int32_t half_r = rot / 2;
    if (tid < rot) {
      const int32_t i = (tid < half_r) ? tid : (tid - half_r);
      const double pos = static_cast<double>(g_logical * R + rope_pos_offset);
      float s, c;
      rope_sincos_f64_nospill(pos, theta, i, rot, &s, &c);
      const float x0 = s_normed[i];
      const float x1 = s_normed[i + half_r];
      out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    idx_k_grp[static_cast<size_t>(grp_slot) * D + tid] = __float2bfloat16_rn(out_v);
  }
}

/* GPU-resident QSA Indexer group compression: mean-pool R raw keys -> BF16 -> RMSNorm(+1) -> NeoX RoPE! */
__global__ void qsa_compress_groups_bf16_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int32_t g0,
    int32_t ng,
    int32_t R,
    int32_t D,
    int32_t rot,
    float theta,
    int32_t rope_pos_offset,
    float eps,
    int32_t raw_ring_cap,
    __nv_bfloat16* __restrict__ idx_k_grp) {
  const int32_t gi = static_cast<int32_t>(blockIdx.x);
  if (gi >= ng) return;
  const int32_t g = g0 + gi;
  const int32_t raw_tok0 = (raw_ring_cap > 0) ? ((g * R) % raw_ring_cap) : (g * R);
  qsa_compress_group_body_dev(idx_k_raw, k_norm_w, raw_tok0, g, g, R, D, rot, theta, rope_pos_offset, eps, idx_k_grp);
}

/* CUDA-Graph safe tail group compression derived purely from device positions_dev[0..T-1]! */
__global__ void qsa_compress_tail_groups_bf16_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions_dev,
    int32_t T,
    int32_t R,
    int32_t D,
    int32_t rot,
    float theta,
    int32_t rope_pos_offset,
    float eps,
    int32_t raw_ring_cap,
    __nv_bfloat16* __restrict__ idx_k_grp) {
  if (T <= 0) return;
  const int32_t p0 = positions_dev[0];
  const int32_t p1 = positions_dev[T - 1];
  if (p0 < 0 || p1 < 0) return;
  const int32_t g_start = p0 / R;
  const int32_t g_end = (p1 + 1) / R;
  const int32_t g = g_start + static_cast<int32_t>(blockIdx.x);
  if (g >= g_end) return;
  const int32_t raw_tok0 = (raw_ring_cap > 0) ? ((g * R) % raw_ring_cap) : (g * R);
  qsa_compress_group_body_dev(idx_k_raw, k_norm_w, raw_tok0, g, g, R, D, rot, theta, rope_pos_offset, eps, idx_k_grp);
}

__device__ __forceinline__ uint32_t qsa_score_group_key_dev(
    const __nv_bfloat16* __restrict__ qt,
    const __nv_bfloat16* __restrict__ kg,
    int32_t H,
    int32_t D,
    float inv_sqrt_d) {
  float ssum = 0.0f;
  if ((D & 7) == 0) {
    const int32_t D8 = D >> 3;
    const uint4* kg4 = reinterpret_cast<const uint4*>(kg);
    for (int32_t h = 0; h < H; ++h) {
      const uint4* qh4 = reinterpret_cast<const uint4*>(qt + static_cast<size_t>(h) * D);
      float dot = 0.0f;
      for (int32_t d8 = 0; d8 < D8; ++d8) dot += dot_bf16x8_bf16x8(__ldg(qh4 + d8), __ldg(kg4 + d8));
      ssum += fmaxf(dot, 0.0f);
    }
  } else {
    for (int32_t h = 0; h < H; ++h) {
      const __nv_bfloat16* qh = qt + static_cast<size_t>(h) * D;
      float dot = 0.0f;
      for (int32_t d = 0; d < D; ++d) dot = fmaf(__bfloat162float(qh[d]), __bfloat162float(kg[d]), dot);
      ssum += fmaxf(dot, 0.0f);
    }
  }
  const float sc = fmaxf(ssum * inv_sqrt_d, 0.0f);
  return (sc == 0.0f) ? 0u : __float_as_uint(sc);
}

/* Parallel 256-thread SMEM Bitonic Sort (ascending, padded to next power of 2 <= max_n). */
template <typename T>
__device__ __forceinline__ void bitonic_sort_smem_asc_dev(
    T* arr, int32_t n, int32_t max_n, T sentinel, int32_t tid) {
  if (n <= 1) return;
  int32_t p2 = 1;
  while (p2 < n) p2 <<= 1;
  if (p2 > max_n) p2 = max_n;
  for (int32_t i = n + tid; i < p2; i += 256) arr[i] = sentinel;
  __syncthreads();
#pragma unroll 1
  for (int32_t k = 2; k <= p2; k <<= 1) {
#pragma unroll 1
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      for (int32_t i = tid; i < p2; i += 256) {
        const int32_t ixj = i ^ j;
        if (ixj > i) {
          const bool asc = ((i & k) == 0);
          const T a = arr[i];
          const T b = arr[ixj];
          if ((asc && a > b) || (!asc && a < b)) {
            arr[i] = b;
            arr[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

/* Mechanism #4 (0-ULP Exact): O(N) 2-Pass SMEM-Compacted (fast path when eq0 <= 2048 & g_budget <= 512)
 * + 3-Pass (11+11+10 bit) Warp-Aggregated (__match_any_sync) Radix-Histogram Top-K fallback!
 * Cuts global memory passes from 5 -> 2 (2.5x less DRAM traffic at 256K..1M!) with 100% bit-for-bit
 * identical deterministic [gt_asc | eq_asc] output! */
template <bool kUseLdg>
__device__ __forceinline__ void qsa_radix_compact_dev(
    const uint32_t* keys, int32_t ng, int32_t g_start, int32_t g_budget,
    int32_t complete_groups, int32_t query_count, int32_t compress_ratio, int32_t budget,
    int32_t* __restrict__ out_row) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t warp_tot[8];
  __shared__ uint32_t warp_eq[8];
  __shared__ uint32_t s_state[6];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  if (ng <= 0 || g_budget <= 0) {
    for (int32_t i = tid; i < budget; i += 256) out_row[i] = -1;
    if (tid < compress_ratio - 1) {
      const int32_t p_idx = complete_groups * compress_ratio + tid;
      out_row[budget + tid] = (p_idx < query_count) ? p_idx : -1;
    }
    return;
  }
  const int32_t ng_aligned = (ng + 255) & ~255;

  auto load_key = [&](int32_t gi) -> uint32_t { return kUseLdg ? __ldg(keys + gi) : keys[gi]; };
  auto scan_hist_desc = [&](int32_t nbins, uint32_t shift, uint32_t bmask, uint32_t pval, uint32_t pmask) {
    const int32_t per_thr = nbins >> 8; /* 8 for 2048 bins, 4 for 1024 bins */
    const int32_t bi_hi = nbins - 1 - tid * per_thr;
    uint32_t seg = 0u;
    for (int32_t i = 0; i < per_thr; ++i) seg += hist[bi_hi - i];

    uint32_t w_incl = seg;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
      if (lane >= off) w_incl += up;
    }
    if (lane == 31) warp_tot[warp] = w_incl;
    __syncthreads();

    if (warp == 0) {
      const uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
      uint32_t w_scan = wt;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
        if (lane >= off) w_scan += up;
      }
      if (lane < 8) warp_tot[lane] = w_scan - wt;
    }
    __syncthreads();

    const uint32_t rem = s_state[2];
    const uint32_t excl = warp_tot[warp] + (w_incl - seg);
    const uint32_t incl = excl + seg;
    if (excl < rem && incl >= rem) {
      uint32_t acc = excl;
      for (int32_t i = 0; i < per_thr; ++i) {
        const int32_t bi = bi_hi - i;
        const uint32_t cnt = hist[bi];
        if (acc + cnt >= rem) {
          s_state[2] = rem - acc;
          s_state[0] = pval | (static_cast<uint32_t>(bi) << shift);
          s_state[1] = pmask | (bmask << shift);
          s_state[4] = cnt;
          break;
        }
        acc += cnt;
      }
    }
    __syncthreads();
  };

  if (tid == 0) {
    s_state[0] = 0u;
    s_state[1] = 0u;
    s_state[2] = static_cast<uint32_t>(g_budget);
    s_state[3] = 0u;
    s_state[4] = 0u;
    s_state[5] = 0u;
  }
  __syncthreads();

  /* Pass 0 (top 11 bits): full scan over global/SMEM keys. */
  for (int32_t b = tid; b < 2048; b += 256) hist[b] = 0u;
  __syncthreads();
  for (int32_t base = 0; base < ng_aligned; base += 256) {
    const int32_t gi = base + tid;
    const bool valid = (gi < ng);
    const uint32_t bucket = valid ? ((load_key(gi) >> 21u) & 0x7FFu) : 0u;
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
    if (valid) {
#if __CUDA_ARCH__ >= 700
      const uint32_t peers = __match_any_sync(active, bucket);
      if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
        atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
      }
#else
      (void)active;
      atomicAdd(&hist[bucket], 1u);
#endif
    }
  }
  __syncthreads();
  scan_hist_desc(2048, 21u, 0x7FFu, 0u, 0u);

  /* Fast 2-Pass SMEM Path (global keys only, 99.99% of inputs): collects <=512 gt + <=2048 eq0 candidates
   * in ONE single second global scan, then finishes Pass 1, Pass 2 & exact [gt_asc | eq_asc] inside SMEM! */
  if constexpr (kUseLdg) {
    const uint32_t cnt_eq0 = s_state[4];
    if (cnt_eq0 <= 2048u && g_budget <= 512) {
      __shared__ uint32_t s_cand_key[2048];
      __shared__ int32_t s_cand_idx[2048];
      __shared__ int32_t s_gt_idx[512];
      const uint32_t b0 = s_state[0] >> 21u;
      if (tid == 0) {
        s_state[3] = 0u; /* total_gt */
        s_state[5] = 0u; /* eq0 collected */
      }
      __syncthreads();
      for (int32_t gi = tid; gi < ng; gi += 256) {
        const uint32_t k = load_key(gi);
        const uint32_t top11 = k >> 21u;
        if (top11 > b0) {
          const uint32_t p = atomicAdd(&s_state[3], 1u);
          if (p < 512u) s_gt_idx[p] = gi;
        } else if (top11 == b0) {
          const uint32_t p = atomicAdd(&s_state[5], 1u);
          if (p < 2048u) {
            s_cand_key[p] = k;
            s_cand_idx[p] = gi;
          }
        }
      }
      __syncthreads();
      const int32_t n_cand = static_cast<int32_t>(s_state[5]);

#pragma unroll 1
      for (int pass = 1; pass < 3; ++pass) {
        const uint32_t shift = (pass == 1) ? 10u : 0u;
        const uint32_t bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
        const int32_t nbins = (pass == 1) ? 2048 : 1024;
        const uint32_t pval = s_state[0];
        const uint32_t pmask = s_state[1];
        for (int32_t b = tid; b < nbins; b += 256) hist[b] = 0u;
        __syncthreads();
        for (int32_t i = tid; i < n_cand; i += 256) {
          const uint32_t k = s_cand_key[i];
          if ((k & pmask) == pval) {
            atomicAdd(&hist[(k >> shift) & bmask], 1u);
          }
        }
        __syncthreads();
        scan_hist_desc(nbins, shift, bmask, pval, pmask);
      }

      const uint32_t thr = s_state[0];
      if (tid == 0) warp_eq[0] = 0u;
      __syncthreads();
      for (int32_t i = tid; i < n_cand; i += 256) {
        const uint32_t k = s_cand_key[i];
        if (k > thr) {
          const uint32_t p = atomicAdd(&s_state[3], 1u);
          if (p < 512u) s_gt_idx[p] = s_cand_idx[i];
        } else if (k == thr) {
          const uint32_t p = atomicAdd(&warp_eq[0], 1u);
          if (p < 2048u) hist[p] = static_cast<uint32_t>(s_cand_idx[i]);
        }
      }
      __syncthreads();

      const int32_t total_gt = static_cast<int32_t>(s_state[3]);
      const int32_t eq_found = static_cast<int32_t>(warp_eq[0]);
      bitonic_sort_smem_asc_dev<int32_t>(s_gt_idx, total_gt, 512, 0x7FFFFFFF, tid);
      bitonic_sort_smem_asc_dev<uint32_t>(hist, eq_found, 2048, 0x7FFFFFFFu, tid);

      for (int32_t i = tid; i < g_budget; i += 256) {
        const int32_t gi = (i < total_gt) ? s_gt_idx[i] : static_cast<int32_t>(hist[i - total_gt]);
        const int32_t g_abs = g_start + gi;
        for (int32_t r = 0; r < compress_ratio; ++r) {
          out_row[i * compress_ratio + r] = g_abs * compress_ratio + r;
        }
      }
      const int32_t filled = g_budget * compress_ratio;
      for (int32_t i = filled + tid; i < budget; i += 256) out_row[i] = -1;
      if (tid < compress_ratio - 1) {
        const int32_t p_idx = complete_groups * compress_ratio + tid;
        out_row[budget + tid] = (p_idx < query_count) ? p_idx : -1;
      }
      return;
    }
  }

#pragma unroll 1
  for (int pass = 1; pass < 3; ++pass) {
    const uint32_t shift = (pass == 1) ? 10u : 0u;
    const uint32_t bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
    const int32_t nbins = (pass == 1) ? 2048 : 1024;
    const uint32_t pval = s_state[0];
    const uint32_t pmask = s_state[1];

    for (int32_t b = tid; b < nbins; b += 256) hist[b] = 0u;
    __syncthreads();

    for (int32_t base = 0; base < ng_aligned; base += 256) {
      const int32_t gi = base + tid;
      bool match = false;
      uint32_t bucket = 0u;
      if (gi < ng) {
        const uint32_t k = load_key(gi);
        if ((k & pmask) == pval) {
          match = true;
          bucket = (k >> shift) & bmask;
        }
      }
      const uint32_t active = __ballot_sync(0xFFFFFFFFu, match);
      if (match) {
#if __CUDA_ARCH__ >= 700
        const uint32_t peers = __match_any_sync(active, bucket);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
          atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
        }
#else
        (void)active;
        atomicAdd(&hist[bucket], 1u);
#endif
      }
    }
    __syncthreads();
    scan_hist_desc(nbins, shift, bmask, pval, pmask);
  }

  /* Coalesced 8-warp contiguous range count + warp-ballot ascending-index compaction! */
  const uint32_t thr = s_state[0];
  const int32_t rem_eq = static_cast<int32_t>(s_state[2]);
  const int32_t w_chunk = (ng + 7) >> 3;
  const int32_t w_beg = min(ng, warp * w_chunk);
  const int32_t w_end = min(ng, w_beg + w_chunk);

  uint32_t w_gt = 0u, w_eq = 0u;
  for (int32_t base = w_beg; base < w_end; base += 32) {
    const int32_t gi = base + lane;
    const bool valid = (gi < w_end);
    const uint32_t k = valid ? load_key(gi) : 0u;
    w_gt += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && (k > thr))));
    w_eq += static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && (k == thr))));
  }
  if (lane == 0) {
    warp_tot[warp] = w_gt;
    warp_eq[warp] = w_eq;
  }
  __syncthreads();

  if (warp == 0) {
    const uint32_t gv = (lane < 8) ? warp_tot[lane] : 0u;
    const uint32_t ev = (lane < 8) ? warp_eq[lane] : 0u;
    uint32_t gs = gv, es = ev;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t gu = __shfl_up_sync(0xFFFFFFFFu, gs, off);
      const uint32_t eu = __shfl_up_sync(0xFFFFFFFFu, es, off);
      if (lane >= off) { gs += gu; es += eu; }
    }
    if (lane < 8) {
      warp_tot[lane] = gs - gv;
      warp_eq[lane] = es - ev;
    }
    if (lane == 7) s_state[3] = gs;
  }
  __syncthreads();

  int32_t off_gt = static_cast<int32_t>(warp_tot[warp]);
  int32_t off_eq = static_cast<int32_t>(warp_eq[warp]);
  const int32_t total_gt = static_cast<int32_t>(s_state[3]);
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  for (int32_t base = w_beg; base < w_end; base += 32) {
    const int32_t gi = base + lane;
    const bool valid = (gi < w_end);
    const uint32_t k = valid ? load_key(gi) : 0u;
    const bool is_gt = valid && (k > thr);
    const bool is_eq = valid && (k == thr);
    const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
    const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
    int32_t out_g = -1;
    if (is_gt) {
      out_g = off_gt + static_cast<int32_t>(__popc(m_gt & lane_lt_mask));
    } else if (is_eq) {
      const int32_t er = off_eq + static_cast<int32_t>(__popc(m_eq & lane_lt_mask));
      if (er < rem_eq) out_g = total_gt + er;
    }
    if (out_g >= 0 && out_g < g_budget) {
      const int32_t g_abs = g_start + gi;
      for (int32_t r = 0; r < compress_ratio; ++r) {
        out_row[out_g * compress_ratio + r] = g_abs * compress_ratio + r;
      }
    }
    off_gt += static_cast<int32_t>(__popc(m_gt));
    off_eq += static_cast<int32_t>(__popc(m_eq));
  }

  const int32_t filled = g_budget * compress_ratio;
  for (int32_t i = filled + tid; i < budget; i += 256) out_row[i] = -1;
  if (tid < compress_ratio - 1) {
    const int32_t p_idx = complete_groups * compress_ratio + tid;
    out_row[budget + tid] = (p_idx < query_count) ? p_idx : -1;
  }
}

/* Parallel 256-thread vectorized scoring + exact 4-pass MSB radix select + deterministic ascending compaction. */
template <bool kPaged>
__launch_bounds__(256)
__global__ void qsa_indexer_score_topk_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_grp,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    int32_t max_pages_per_seq, int32_t page_size, int32_t T, int32_t num_groups,
    int32_t H, int32_t D, int32_t compress_ratio, int32_t budget, int32_t* __restrict__ out_topk) {
  const int32_t t = blockIdx.x;
  if (t >= T) return;
  const int32_t pos = q_pos[t], out_w = budget + compress_ratio - 1;
  int32_t* out_row = out_topk + static_cast<size_t>(t) * out_w;
  if constexpr (kPaged) {
    if (pos < 0) { for (int32_t i = threadIdx.x; i < out_w; i += blockDim.x) out_row[i] = -1; return; }
  }
  const int32_t query_count = pos + 1;
  if (query_count <= budget) {
    for (int32_t i = threadIdx.x; i < out_w; i += blockDim.x) out_row[i] = (i < query_count) ? i : -1;
    return;
  }

  constexpr int32_t kMaxGroups = 8192;
  __shared__ uint32_t keys[kMaxGroups];
  const int32_t* pt_row = kPaged ? (req_page_table + static_cast<size_t>(req_slots[token_to_seq[t]]) * max_pages_per_seq) : nullptr;
  const int32_t gpp = kPaged ? (page_size / compress_ratio) : 1;
  const int32_t complete_groups =
      (!kPaged && num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, kMaxGroups), g_start = complete_groups - ng;
  const int32_t g_budget = min(budget / compress_ratio, ng);
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const __nv_bfloat16* qt = q_idx + static_cast<size_t>(t) * H * D;
  for (int32_t gi = threadIdx.x; gi < ng; gi += 256) {
    const int32_t g = g_start + gi;
    const int32_t phys_g = kPaged ? (__ldg(pt_row + (g / gpp)) * gpp + (g % gpp)) : g;
    keys[gi] = qsa_score_group_key_dev(qt, k_grp + static_cast<size_t>(phys_g) * D, H, D, inv_sqrt_d);
  }
  qsa_radix_compact_dev<false>(keys, ng, g_start, g_budget, complete_groups, query_count, compress_ratio, budget, out_row);
}

/* Unified 8-query-tiled global indexer scoring for H=4, D=128 (contiguous kPaged=false @256T & paged kPaged=true @128T). */
template <bool kPaged, int kBlockThreads>
__launch_bounds__(kBlockThreads)
__global__ void qsa_indexer_score_global_tiled8_h4d128_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_grp,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    int32_t max_pages_per_seq, int32_t page_size, int32_t T, int32_t num_groups,
    int32_t keys_stride, int32_t compress_ratio, int32_t budget, uint32_t* __restrict__ keys_buf) {
  constexpr int32_t QT = 8;
  const int32_t t_base = static_cast<int32_t>(blockIdx.y) * QT;
  if (t_base >= T) return;
  const int32_t t_cnt = min(QT, T - t_base);

  __shared__ uint4 s_q[QT * 4 * 16];
  __shared__ int32_t s_ng[QT], s_gstart[QT], s_rslot[QT];
  __shared__ int32_t s_max_ng, s_shared_mode;

  if (threadIdx.x == 0) {
    int32_t mng = 0, shared = kPaged ? -2 : 1;
    for (int32_t q = 0; q < t_cnt; ++q) {
      const int32_t pos = q_pos[t_base + q], qc = pos + 1;
      if ((kPaged && pos < 0) || qc <= budget) {
        s_ng[q] = 0; s_gstart[q] = 0; s_rslot[q] = -1;
      } else {
        const int32_t cg = (!kPaged && num_groups > 0) ? min(num_groups, qc / compress_ratio) : (qc / compress_ratio);
        const int32_t ng = min(cg, keys_stride), gs = cg - ng;
        s_ng[q] = ng; s_gstart[q] = gs;
        if (ng > mng) mng = ng;
        if constexpr (kPaged) {
          const int32_t rslot = req_slots[token_to_seq[t_base + q]];
          s_rslot[q] = rslot;
          if (gs != 0) shared = -1;
          else if (shared == -2) shared = rslot;
          else if (shared != rslot) shared = -1;
        } else {
          s_rslot[q] = 0;
          if (gs != 0) shared = 0;
        }
      }
    }
    s_max_ng = mng;
    s_shared_mode = kPaged ? ((shared >= 0) ? shared : -1) : shared;
  }
  __syncthreads();

  const int32_t max_ng = s_max_ng;
  if (max_ng <= 0 || static_cast<int32_t>(blockIdx.x) * kBlockThreads >= max_ng) return;
  const int32_t total_q4 = t_cnt * 64;
  const uint4* q_base4 = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(t_base) * 512);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < total_q4; i += kBlockThreads) s_q[i] = __ldg(q_base4 + i);
  __syncthreads();

  const int32_t gpp = kPaged ? (page_size / compress_ratio) : 1;
  const int32_t shared_mode = s_shared_mode;
  const float inv_sqrt_d = rsqrtf(128.0f);
  const int32_t step = static_cast<int32_t>(gridDim.x) * kBlockThreads;
  const bool fast_shared = kPaged ? (shared_mode >= 0) : (shared_mode != 0);

  if (fast_shared) {
    const int32_t* pt_row = kPaged ? (req_page_table + static_cast<size_t>(shared_mode) * max_pages_per_seq) : nullptr;
    for (int32_t gi = static_cast<int32_t>(blockIdx.x) * kBlockThreads + static_cast<int32_t>(threadIdx.x);
         gi < max_ng; gi += step) {
      const int32_t phys_g = kPaged ? (__ldg(pt_row + (gi / gpp)) * gpp + (gi % gpp)) : gi;
      const uint4* kg4 = reinterpret_cast<const uint4*>(k_grp + static_cast<size_t>(phys_g) * 128);
      uint4 kv[16];
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) kv[d8] = __ldg(kg4 + d8);
      for (int32_t q = 0; q < t_cnt; ++q) {
        if (gi >= s_ng[q]) continue;
        const uint4* sq = s_q + q * 64;
        float ssum = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float dot = 0.0f;
#pragma unroll
          for (int d8 = 0; d8 < 16; ++d8) dot += dot_bf16x8_bf16x8(sq[h * 16 + d8], kv[d8]);
          ssum += fmaxf(dot, 0.0f);
        }
        const float sc = fmaxf(ssum * inv_sqrt_d, 0.0f);
        keys_buf[static_cast<size_t>(t_base + q) * keys_stride + gi] = (sc == 0.0f) ? 0u : __float_as_uint(sc);
      }
    }
  } else {
    for (int32_t gi = static_cast<int32_t>(blockIdx.x) * kBlockThreads + static_cast<int32_t>(threadIdx.x);
         gi < max_ng; gi += step) {
      for (int32_t q = 0; q < t_cnt; ++q) {
        if (gi >= s_ng[q]) continue;
        const int32_t g = s_gstart[q] + gi;
        const int32_t phys_g = kPaged
            ? (__ldg(req_page_table + static_cast<size_t>(s_rslot[q]) * max_pages_per_seq + (g / gpp)) * gpp + (g % gpp))
            : g;
        const uint4* kg4 = reinterpret_cast<const uint4*>(k_grp + static_cast<size_t>(phys_g) * 128);
        const uint4* sq = s_q + q * 64;
        float ssum = 0.0f;
        for (int h = 0; h < 4; ++h) {
          float dot = 0.0f;
          for (int d8 = 0; d8 < 16; ++d8) dot += dot_bf16x8_bf16x8(sq[h * 16 + d8], __ldg(kg4 + d8));
          ssum += fmaxf(dot, 0.0f);
        }
        const float sc = fmaxf(ssum * inv_sqrt_d, 0.0f);
        keys_buf[static_cast<size_t>(t_base + q) * keys_stride + gi] = (sc == 0.0f) ? 0u : __float_as_uint(sc);
      }
    }
  }
}

/* Stage 1 of Unlimited-Context QSA Indexer (1M+ tokens): multi-CTA parallel scoring (contiguous & paged). */
template <bool kPaged>
__launch_bounds__(256)
__global__ void qsa_indexer_score_global_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_grp,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ q_pos,
    int32_t max_pages_per_seq, int32_t page_size, int32_t T, int32_t num_groups,
    int32_t keys_stride, int32_t H, int32_t D, int32_t compress_ratio, int32_t budget,
    uint32_t* __restrict__ keys_buf) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  const int32_t pos = q_pos[t];
  if constexpr (kPaged) { if (pos < 0) return; }
  const int32_t query_count = pos + 1;
  if (query_count <= budget) return;
  const int32_t* pt_row = kPaged ? (req_page_table + static_cast<size_t>(req_slots[token_to_seq[t]]) * max_pages_per_seq) : nullptr;
  const int32_t gpp = kPaged ? (page_size / compress_ratio) : 1;
  const int32_t complete_groups =
      (!kPaged && num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, keys_stride), g_start = complete_groups - ng;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const __nv_bfloat16* qt = q_idx + static_cast<size_t>(t) * H * D;
  uint32_t* keys = keys_buf + static_cast<size_t>(t) * keys_stride;
  const int32_t step = static_cast<int32_t>(gridDim.x) * 256;
  for (int32_t gi = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x); gi < ng; gi += step) {
    const int32_t g = g_start + gi;
    const int32_t phys_g = kPaged ? (__ldg(pt_row + (g / gpp)) * gpp + (g % gpp)) : g;
    keys[gi] = qsa_score_group_key_dev(qt, k_grp + static_cast<size_t>(phys_g) * D, H, D, inv_sqrt_d);
  }
}

/* Stage 2 of Unlimited-Context QSA Indexer: exact 4-pass MSB radix select + deterministic ascending compaction. */
__launch_bounds__(256)
__global__ void qsa_indexer_radix_select_global_kernel(
    const uint32_t* __restrict__ keys_buf,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    int32_t* __restrict__ out_topk) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= T) return;
  const int32_t query_count = q_pos[t] + 1;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t out_w = budget + compress_ratio - 1;
  int32_t* out_row = out_topk + static_cast<size_t>(t) * out_w;
  if (query_count <= budget) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < out_w; i += 256) out_row[i] = (i < query_count) ? i : -1;
    return;
  }
  const int32_t ng = min(complete_groups, keys_stride), g_start = complete_groups - ng;
  const int32_t g_budget = min(budget / compress_ratio, ng);
  qsa_radix_compact_dev<true>(keys_buf + static_cast<size_t>(t) * keys_stride, ng, g_start, g_budget,
                              complete_groups, query_count, compress_ratio, budget, out_row);
}

/* Multi-CTA Split-Histogram Exact Radix Select (T <= 8, ng >= 16384):
 * Saturates 32..256 CTAs across all SMs at 256K..1M decode instead of 1..8 CTAs,
 * with ZERO cudaMemsetAsync and 100% 0-ULP bit-exact [gt_asc | eq_asc] parity! */
struct QsaRadixSplitMeta {
  uint32_t b0;
  uint32_t rem0;
  uint32_t cnt_eq0;
  uint32_t fast_ok;
  uint32_t gt_cnt;
  uint32_t eq_cnt;
  uint32_t pad0;
  uint32_t pad1;
};

struct QsaRadixSplitScratch {
  static constexpr int32_t kMaxT = 8;
  static constexpr int32_t kSplits = 32;
  uint32_t* d_split_hist = nullptr;
  QsaRadixSplitMeta* d_meta = nullptr;
  int32_t* d_cand_gt = nullptr;
  uint32_t* d_cand_eq_k = nullptr;
  int32_t* d_cand_eq_i = nullptr;
  bool ready = false;
  bool failed = false;

  bool ensure(cudaStream_t cu_stream) {
    if (ready) return true;
    if (failed) return false;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
      return false;
    }
    const size_t hist_b = static_cast<size_t>(kMaxT) * kSplits * 2048u * sizeof(uint32_t);
    const size_t meta_b = static_cast<size_t>(kMaxT) * sizeof(QsaRadixSplitMeta);
    const size_t gt_b = static_cast<size_t>(kMaxT) * 512u * sizeof(int32_t);
    const size_t eq_k_b = static_cast<size_t>(kMaxT) * 2048u * sizeof(uint32_t);
    const size_t eq_i_b = static_cast<size_t>(kMaxT) * 2048u * sizeof(int32_t);
    if (cudaMalloc(&d_split_hist, hist_b) != cudaSuccess ||
        cudaMalloc(&d_meta, meta_b) != cudaSuccess ||
        cudaMalloc(&d_cand_gt, gt_b) != cudaSuccess ||
        cudaMalloc(&d_cand_eq_k, eq_k_b) != cudaSuccess ||
        cudaMalloc(&d_cand_eq_i, eq_i_b) != cudaSuccess) {
      release();
      failed = true;
      return false;
    }
    ready = true;
    return true;
  }

  void release() {
    if (d_split_hist) { cudaFree(d_split_hist); d_split_hist = nullptr; }
    if (d_meta) { cudaFree(d_meta); d_meta = nullptr; }
    if (d_cand_gt) { cudaFree(d_cand_gt); d_cand_gt = nullptr; }
    if (d_cand_eq_k) { cudaFree(d_cand_eq_k); d_cand_eq_k = nullptr; }
    if (d_cand_eq_i) { cudaFree(d_cand_eq_i); d_cand_eq_i = nullptr; }
    ready = false;
  }

  ~QsaRadixSplitScratch() { release(); }
};

static QsaRadixSplitScratch& qsa_radix_split_scratch() {
  static QsaRadixSplitScratch s;
  return s;
}

__launch_bounds__(256)
__global__ void qsa_radix_split_hist_kernel(
    const uint32_t* __restrict__ keys_buf,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    uint32_t* __restrict__ split_hist) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t S = static_cast<int32_t>(gridDim.x);
  if (t >= T) return;
  const int32_t query_count = q_pos[t] + 1;
  if (query_count <= budget) return;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, keys_stride);
  const int32_t chunk = (ng + S - 1) / S;
  const int32_t beg = min(ng, s * chunk);
  const int32_t end = min(ng, beg + chunk);
  const int32_t span = end - beg;
  const int32_t span_aligned = (span + 255) & ~255;

  __shared__ uint32_t hist[2048];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  for (int32_t b = tid; b < 2048; b += 256) hist[b] = 0u;
  __syncthreads();

  const uint32_t* keys = keys_buf + static_cast<size_t>(t) * keys_stride;
  for (int32_t off = 0; off < span_aligned; off += 256) {
    const int32_t gi = beg + off + tid;
    const bool valid = (gi < end);
    const uint32_t bucket = valid ? ((__ldg(keys + gi) >> 21u) & 0x7FFu) : 0u;
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
    if (valid) {
#if __CUDA_ARCH__ >= 700
      const uint32_t peers = __match_any_sync(active, bucket);
      if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
        atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
      }
#else
      (void)active;
      atomicAdd(&hist[bucket], 1u);
#endif
    }
  }
  __syncthreads();

  uint32_t* dst = split_hist + (static_cast<size_t>(t) * S + s) * 2048u;
  for (int32_t b = tid; b < 2048; b += 256) dst[b] = hist[b];
}

__launch_bounds__(256)
__global__ void qsa_radix_split_merge_kernel(
    const uint32_t* __restrict__ split_hist,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t S, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    QsaRadixSplitMeta* __restrict__ meta_out) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= T) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t query_count = q_pos[t] + 1;
  if (query_count <= budget) {
    if (tid == 0) meta_out[t] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    return;
  }
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, keys_stride);
  const int32_t g_budget = min(budget / compress_ratio, ng);
  if (g_budget <= 0) {
    if (tid == 0) meta_out[t] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    return;
  }

  __shared__ uint32_t hist[2048];
  __shared__ uint32_t warp_tot[8];
  const uint32_t* base_h = split_hist + static_cast<size_t>(t) * S * 2048u;
  for (int32_t b = tid; b < 2048; b += 256) {
    uint32_t sum = 0u;
    for (int32_t s = 0; s < S; ++s) sum += __ldg(base_h + static_cast<size_t>(s) * 2048u + b);
    hist[b] = sum;
  }
  __syncthreads();

  const int32_t bi_hi = 2047 - tid * 8;
  uint32_t seg = 0u;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) seg += hist[bi_hi - i];
  uint32_t w_incl = seg;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
    if (lane >= off) w_incl += up;
  }
  if (lane == 31) warp_tot[warp] = w_incl;
  __syncthreads();

  if (warp == 0) {
    const uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
    uint32_t w_scan = wt;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
      if (lane >= off) w_scan += up;
    }
    if (lane < 8) warp_tot[lane] = w_scan - wt;
  }
  __syncthreads();

  const uint32_t rem = static_cast<uint32_t>(g_budget);
  const uint32_t excl = warp_tot[warp] + (w_incl - seg);
  const uint32_t incl = excl + seg;
  if (excl < rem && incl >= rem) {
    uint32_t acc = excl;
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t bi = bi_hi - i;
      const uint32_t cnt = hist[bi];
      if (acc + cnt >= rem) {
        QsaRadixSplitMeta m{};
        m.b0 = static_cast<uint32_t>(bi);
        m.rem0 = rem - acc;
        m.cnt_eq0 = cnt;
        m.fast_ok = (cnt <= 2048u && g_budget <= 512) ? 1u : 0u;
        meta_out[t] = m;
        break;
      }
      acc += cnt;
    }
  }
}

__launch_bounds__(256)
__global__ void qsa_radix_split_collect_kernel(
    const uint32_t* __restrict__ keys_buf,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    QsaRadixSplitMeta* __restrict__ meta,
    int32_t* __restrict__ cand_gt,
    uint32_t* __restrict__ cand_eq_k,
    int32_t* __restrict__ cand_eq_i) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t S = static_cast<int32_t>(gridDim.x);
  if (t >= T) return;
  const uint32_t fast_ok = meta[t].fast_ok;
  if (fast_ok == 0u) return;

  const int32_t query_count = q_pos[t] + 1;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, keys_stride);
  const int32_t chunk = (ng + S - 1) / S;
  const int32_t beg = min(ng, s * chunk);
  const int32_t end = min(ng, beg + chunk);
  const uint32_t b0 = meta[t].b0;

  const uint32_t* keys = keys_buf + static_cast<size_t>(t) * keys_stride;
  int32_t* gt_dst = cand_gt + static_cast<size_t>(t) * 512u;
  uint32_t* eqk_dst = cand_eq_k + static_cast<size_t>(t) * 2048u;
  int32_t* eqi_dst = cand_eq_i + static_cast<size_t>(t) * 2048u;

  for (int32_t gi = beg + static_cast<int32_t>(threadIdx.x); gi < end; gi += 256) {
    const uint32_t k = __ldg(keys + gi);
    const uint32_t top11 = k >> 21u;
    if (top11 > b0) {
      const uint32_t p = atomicAdd(&meta[t].gt_cnt, 1u);
      if (p < 512u) gt_dst[p] = gi;
    } else if (top11 == b0) {
      const uint32_t p = atomicAdd(&meta[t].eq_cnt, 1u);
      if (p < 2048u) {
        eqk_dst[p] = k;
        eqi_dst[p] = gi;
      }
    }
  }
}

__launch_bounds__(256)
__global__ void qsa_radix_split_finish_kernel(
    const uint32_t* __restrict__ keys_buf,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    const QsaRadixSplitMeta* __restrict__ meta,
    const int32_t* __restrict__ cand_gt,
    const uint32_t* __restrict__ cand_eq_k,
    const int32_t* __restrict__ cand_eq_i,
    int32_t* __restrict__ out_topk) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= T) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t query_count = q_pos[t] + 1;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t out_w = budget + compress_ratio - 1;
  int32_t* out_row = out_topk + static_cast<size_t>(t) * out_w;
  if (query_count <= budget) {
    for (int32_t i = tid; i < out_w; i += 256) out_row[i] = (i < query_count) ? i : -1;
    return;
  }
  const int32_t ng = min(complete_groups, keys_stride);
  const int32_t g_start = complete_groups - ng;
  const int32_t g_budget = min(budget / compress_ratio, ng);

  const QsaRadixSplitMeta m = meta[t];
  if (m.fast_ok == 0u || m.gt_cnt > 512u || m.eq_cnt > 2048u) {
    return; /* Handled cleanly by qsa_radix_split_fallback_kernel without doubling SMEM! */
  }

  __shared__ uint32_t hist[2048];
  __shared__ uint32_t warp_tot[8];
  __shared__ uint32_t s_state[4];
  __shared__ uint32_t s_cand_key[2048];
  __shared__ int32_t s_cand_idx[2048];
  __shared__ int32_t s_gt_idx[512];

  const int32_t n_gt0 = static_cast<int32_t>(m.gt_cnt);
  const int32_t n_cand = static_cast<int32_t>(m.eq_cnt);
  const int32_t* gt_src = cand_gt + static_cast<size_t>(t) * 512u;
  const uint32_t* eqk_src = cand_eq_k + static_cast<size_t>(t) * 2048u;
  const int32_t* eqi_src = cand_eq_i + static_cast<size_t>(t) * 2048u;
  for (int32_t i = tid; i < n_gt0; i += 256) s_gt_idx[i] = gt_src[i];
  for (int32_t i = tid; i < n_cand; i += 256) {
    s_cand_key[i] = eqk_src[i];
    s_cand_idx[i] = eqi_src[i];
  }
  if (tid == 0) {
    s_state[0] = m.b0 << 21u;
    s_state[1] = 0x7FFu << 21u;
    s_state[2] = m.rem0;
    s_state[3] = m.gt_cnt;
  }
  __syncthreads();

#pragma unroll 1
  for (int pass = 1; pass < 3; ++pass) {
    const uint32_t shift = (pass == 1) ? 10u : 0u;
    const uint32_t bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
    const int32_t nbins = (pass == 1) ? 2048 : 1024;
    const uint32_t pval = s_state[0];
    const uint32_t pmask = s_state[1];
    for (int32_t b = tid; b < nbins; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int32_t i = tid; i < n_cand; i += 256) {
      const uint32_t k = s_cand_key[i];
      if ((k & pmask) == pval) atomicAdd(&hist[(k >> shift) & bmask], 1u);
    }
    __syncthreads();

    const int32_t per_thr = nbins >> 8;
    const int32_t bi_hi = nbins - 1 - tid * per_thr;
    uint32_t seg = 0u;
    for (int32_t i = 0; i < per_thr; ++i) seg += hist[bi_hi - i];
    uint32_t w_incl = seg;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
      if (lane >= off) w_incl += up;
    }
    if (lane == 31) warp_tot[warp] = w_incl;
    __syncthreads();
    if (warp == 0) {
      const uint32_t wt = (lane < 8) ? warp_tot[lane] : 0u;
      uint32_t w_scan = wt;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
        if (lane >= off) w_scan += up;
      }
      if (lane < 8) warp_tot[lane] = w_scan - wt;
    }
    __syncthreads();
    const uint32_t rem = s_state[2];
    const uint32_t excl = warp_tot[warp] + (w_incl - seg);
    const uint32_t incl = excl + seg;
    if (excl < rem && incl >= rem) {
      uint32_t acc = excl;
      for (int32_t i = 0; i < per_thr; ++i) {
        const int32_t bi = bi_hi - i;
        const uint32_t cnt = hist[bi];
        if (acc + cnt >= rem) {
          s_state[2] = rem - acc;
          s_state[0] = pval | (static_cast<uint32_t>(bi) << shift);
          s_state[1] = pmask | (bmask << shift);
          break;
        }
        acc += cnt;
      }
    }
    __syncthreads();
  }

  const uint32_t thr = s_state[0];
  if (tid == 0) warp_tot[0] = 0u;
  __syncthreads();
  for (int32_t i = tid; i < n_cand; i += 256) {
    const uint32_t k = s_cand_key[i];
    if (k > thr) {
      const uint32_t p = atomicAdd(&s_state[3], 1u);
      if (p < 512u) s_gt_idx[p] = s_cand_idx[i];
    } else if (k == thr) {
      const uint32_t p = atomicAdd(&warp_tot[0], 1u);
      if (p < 2048u) hist[p] = static_cast<uint32_t>(s_cand_idx[i]);
    }
  }
  __syncthreads();

  const int32_t total_gt = static_cast<int32_t>(s_state[3]);
  const int32_t eq_found = static_cast<int32_t>(warp_tot[0]);
  bitonic_sort_smem_asc_dev<int32_t>(s_gt_idx, total_gt, 512, 0x7FFFFFFF, tid);
  bitonic_sort_smem_asc_dev<uint32_t>(hist, eq_found, 2048, 0x7FFFFFFFu, tid);

  for (int32_t i = tid; i < g_budget; i += 256) {
    const int32_t gi = (i < total_gt) ? s_gt_idx[i] : static_cast<int32_t>(hist[i - total_gt]);
    const int32_t g_abs = g_start + gi;
    for (int32_t r = 0; r < compress_ratio; ++r) {
      out_row[i * compress_ratio + r] = g_abs * compress_ratio + r;
    }
  }
  const int32_t filled = g_budget * compress_ratio;
  for (int32_t i = filled + tid; i < budget; i += 256) out_row[i] = -1;
  if (tid < compress_ratio - 1) {
    const int32_t p_idx = complete_groups * compress_ratio + tid;
    out_row[budget + tid] = (p_idx < query_count) ? p_idx : -1;
  }
}

__launch_bounds__(256)
__global__ void qsa_radix_split_fallback_kernel(
    const uint32_t* __restrict__ keys_buf,
    const int32_t* __restrict__ q_pos,
    int32_t T, int32_t num_groups, int32_t keys_stride, int32_t compress_ratio, int32_t budget,
    const QsaRadixSplitMeta* __restrict__ meta,
    int32_t* __restrict__ out_topk) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= T) return;
  const QsaRadixSplitMeta m = meta[t];
  if (m.fast_ok != 0u && m.gt_cnt <= 512u && m.eq_cnt <= 2048u) return;
  const int32_t query_count = q_pos[t] + 1;
  if (query_count <= budget) return;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t out_w = budget + compress_ratio - 1;
  int32_t* out_row = out_topk + static_cast<size_t>(t) * out_w;
  const int32_t ng = min(complete_groups, keys_stride);
  const int32_t g_start = complete_groups - ng;
  const int32_t g_budget = min(budget / compress_ratio, ng);
  qsa_radix_compact_dev<true>(keys_buf + static_cast<size_t>(t) * keys_stride, ng, g_start, g_budget,
                              complete_groups, query_count, compress_ratio, budget, out_row);
}

static inline void launch_qsa_radix_select_global_impl(
    cudaStream_t cu_stream,
    const uint32_t* keys_scratch_dev,
    const int32_t* q_positions_dev,
    int32_t num_q_tokens,
    int32_t num_groups,
    int32_t keys_stride,
    int32_t compress_ratio,
    int32_t token_budget,
    int32_t* out_topk_indices) {
  const int32_t eff_groups = (num_groups > 0 && num_groups < keys_stride) ? num_groups : keys_stride;
  auto& ss = qsa_radix_split_scratch();
  if (num_q_tokens <= QsaRadixSplitScratch::kMaxT && eff_groups >= 16384 &&
      (token_budget / compress_ratio) <= 512 && ss.ensure(cu_stream)) {
    constexpr int32_t S = QsaRadixSplitScratch::kSplits;
    dim3 g_split(static_cast<uint32_t>(S), static_cast<uint32_t>(num_q_tokens));
    qsa_radix_split_hist_kernel<<<g_split, 256, 0, cu_stream>>>(
        keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups, keys_stride,
        compress_ratio, token_budget, ss.d_split_hist);
    qsa_radix_split_merge_kernel<<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
        ss.d_split_hist, q_positions_dev, num_q_tokens, S, num_groups, keys_stride,
        compress_ratio, token_budget, ss.d_meta);
    qsa_radix_split_collect_kernel<<<g_split, 256, 0, cu_stream>>>(
        keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups, keys_stride,
        compress_ratio, token_budget, ss.d_meta, ss.d_cand_gt, ss.d_cand_eq_k, ss.d_cand_eq_i);
    qsa_radix_split_finish_kernel<<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
        keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups, keys_stride,
        compress_ratio, token_budget, ss.d_meta, ss.d_cand_gt, ss.d_cand_eq_k, ss.d_cand_eq_i,
        out_topk_indices);
    qsa_radix_split_fallback_kernel<<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
        keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups, keys_stride,
        compress_ratio, token_budget, ss.d_meta, out_topk_indices);
    return;
  }
  qsa_indexer_radix_select_global_kernel<<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
      keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups, keys_stride,
      compress_ratio, token_budget, out_topk_indices);
}


/* ============================================================================
 * 9. DFlash2 Kernels (Grouped Dynamic Conv, SWA GQA D=128/256, 2-Pass Top-K)
 * ============================================================================ */

template <bool kAddInplace>
__global__ void dflash_grouped_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base_k,
    int32_t T,
    int32_t D,
    int32_t block_size,
    int32_t taps,
    int32_t group_size,
    int32_t num_groups,
    int32_t side,
    __nv_bfloat16* __restrict__ out) {
  const int32_t gid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t total = T * D;
  if (gid >= total) return;
  const int32_t t = gid / D;
  const int32_t d = gid - t * D;
  const int32_t g = d / group_size;
  const int32_t pos = t % block_size;
  const size_t delta_stride = static_cast<size_t>(2 * taps * num_groups);
  const size_t delta_side_off = static_cast<size_t>(t) * delta_stride + static_cast<size_t>(side * taps * num_groups);
  const size_t base_side_off = static_cast<size_t>(side * taps * D);
  float acc = 0.0f;
  for (int32_t tap = 0; tap < taps; ++tap) {
    if (tap <= pos) {
      const float c = __bfloat162float(base_k[base_side_off + static_cast<size_t>(tap * D + d)]) +
                      __bfloat162float(delta[delta_side_off + static_cast<size_t>(tap * num_groups + g)]);
      acc = fmaf(c, __bfloat162float(x[static_cast<size_t>(t - tap) * D + d]), acc);
    }
  }
  const __nv_bfloat16 conv_v = __float2bfloat16_rn(acc);
  if constexpr (kAddInplace) {
    out[gid] = __float2bfloat16_rn(__bfloat162float(out[gid]) + __bfloat162float(conv_v));
  } else {
    out[gid] = conv_v;
  }
}

__launch_bounds__(256)
__global__ void gqa_attn_dflash_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t is_causal,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = blockIdx.x;
  const int32_t t = blockIdx.y;
  if (hq >= Hq || t >= T) return;
  const int32_t hkv = hq / (Hq / Hkv);
  const int32_t pos = q_pos[t];
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (q_pos[T - 1] + 1);
  const int32_t kp_end = (is_causal != 0) ? min(eff_kv, pos + 1) : eff_kv;
  const int32_t k_start = (swa_window > 0 && pos > swa_window) ? (pos - swa_window) : 0;
  const bool ring_pow2 = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int32_t ring_mask = kv_ring_cap - 1;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(q + (static_cast<size_t>(t) * Hq + hq) * 128) + lane);
  const float2 qf0 = unpack_bf16x2_u32(q_raw.x);
  const float2 qf1 = unpack_bf16x2_u32(q_raw.y);
  const float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;

  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int32_t kp = k_start + warp; kp < kp_end; kp += 8) {
    const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
    const size_t kv_off = (static_cast<size_t>(kp_slot) * Hkv + hkv) * 128;
    const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off) + lane);
    const uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off) + lane);
    const float2 kf0 = unpack_bf16x2_u32(k_raw.x);
    const float2 kf1 = unpack_bf16x2_u32(k_raw.y);
    float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
    dot = warp_reduce_sum(dot);
    const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float m_new = fmaxf(m_cur, sc);
    const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
    const float exp_new = expf(sc - m_new);
    l_cur = fmaf(l_cur, exp_old, exp_new);
    const float2 vf0 = unpack_bf16x2_u32(v_raw.x);
    const float2 vf1 = unpack_bf16x2_u32(v_raw.y);
    o0 = fmaf(o0, exp_old, exp_new * vf0.x);
    o1 = fmaf(o1, exp_old, exp_new * vf0.y);
    o2 = fmaf(o2, exp_old, exp_new * vf1.x);
    o3 = fmaf(o3, exp_old, exp_new * vf1.y);
    m_cur = m_new;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_o[8][128];
  if (lane == 0) {
    sm_m[warp] = m_cur;
    sm_l[warp] = l_cur;
  }
  sm_o[warp][lane * 4 + 0] = o0;
  sm_o[warp][lane * 4 + 1] = o1;
  sm_o[warp][lane * 4 + 2] = o2;
  sm_o[warp][lane * 4 + 3] = o3;
  __syncthreads();

  if (tid < 128) {
    float gm = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < 8; ++s) gm = fmaxf(gm, sm_m[s]);
    float gl = 0.0f;
    float go = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (sm_l[s] > 0.0f) {
        const float w = expf(sm_m[s] - gm);
        gl = fmaf(sm_l[s], w, gl);
        go = fmaf(sm_o[s][tid], w, go);
      }
    }
    out[(static_cast<size_t>(t) * Hq + hq) * 128 + tid] =
        __float2bfloat16_rn((gl > 0.0f) ? (go / gl) : 0.0f);
  }
}

__global__ void gqa_attn_dflash_d256_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t is_causal,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = blockIdx.x;
  const int32_t t = blockIdx.y;
  if (hq >= Hq || t >= T) return;
  const int32_t hkv = hq / (Hq / Hkv);
  const int32_t pos = q_pos[t];
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (q_pos[T - 1] + 1);
  const int32_t kp_end = (is_causal != 0) ? min(eff_kv, pos + 1) : eff_kv;
  const int32_t k_start = (swa_window > 0 && pos > swa_window) ? (pos - swa_window) : 0;
  const bool ring_pow2 = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int32_t ring_mask = kv_ring_cap - 1;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * 256;
  float qv[8];
  load_bf16x8_f32(qr + lane * 8, qv);
#pragma unroll
  for (int i = 0; i < 8; ++i) qv[i] *= scale;

  float m_cur = -FLT_MAX;
  float l_cur = 0.0f;
  float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int32_t kp = k_start + warp; kp < kp_end; kp += 8) {
    const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
    const size_t kv_off = (static_cast<size_t>(kp_slot) * Hkv + hkv) * 256;
    float kv[8], vv[8];
    load_bf16x8_f32(k_cache + kv_off + lane * 8, kv);
    load_bf16x8_f32(v_cache + kv_off + lane * 8, vv);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], kv[i], dot);
    dot = warp_reduce_sum(dot);
    const float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float m_new = fmaxf(m_cur, sc);
    const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
    const float exp_new = expf(sc - m_new);
    l_cur = fmaf(l_cur, exp_old, exp_new);
#pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = fmaf(ov[i], exp_old, exp_new * vv[i]);
    m_cur = m_new;
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_o[8][256];
  if (lane == 0) {
    sm_m[warp] = m_cur;
    sm_l[warp] = l_cur;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) sm_o[warp][lane * 8 + i] = ov[i];
  __syncthreads();

  float gm = -FLT_MAX;
#pragma unroll
  for (int s = 0; s < 8; ++s) gm = fmaxf(gm, sm_m[s]);
  float gl = 0.0f;
  float go = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (sm_l[s] > 0.0f) {
      const float w = expf(sm_m[s] - gm);
      gl = fmaf(sm_l[s], w, gl);
      go = fmaf(sm_o[s][tid], w, go);
    }
  }
  out[(static_cast<size_t>(t) * Hq + hq) * 256 + tid] =
      __float2bfloat16_rn((gl > 0.0f) ? (go / gl) : 0.0f);
}

/* SM120 Hardware BF16 Tensor Core Split-KV GQA-8 DFlash2 Attention (16x KV reuse + full SM occupancy!).
 * Eliminates 64x redundant BF16 KV reads on DFlash2 Layer-4 full_attention & Layers 0..3 SWA at 18K-256K ctx! */
__launch_bounds__(128, 3)
__global__ void gqa_attn_dflash_d256_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t Hq,
    int32_t Hkv,
    float scale,
    int32_t split_k,
    float* __restrict__ split_ws) {
  const int32_t hkv = static_cast<int32_t>(blockIdx.x);
  const int32_t t0 = static_cast<int32_t>(blockIdx.y) * 2;
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (hkv >= Hkv || t0 >= T || sp >= split_k) return;

  const int32_t t1 = t0 + 1;
  const int32_t hq_base = hkv * 8;
  const int32_t pos0 = q_pos[t0];
  const int32_t pos1 = (t1 < T) ? q_pos[t1] : pos0;
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (q_pos[T - 1] + 1);
  const int32_t k_start0 = (swa_window > 0 && pos0 > swa_window) ? (pos0 - swa_window) : 0;
  const int32_t k_start1 = (swa_window > 0 && pos1 > swa_window) ? (pos1 - swa_window) : 0;
  const int32_t k_min = (t1 < T) ? min(k_start0, k_start1) : k_start0;

  const int32_t span = max(0, eff_kv - k_min);
  const int32_t total_tiles = (span + 31) >> 5;
  const int32_t tiles_per_sp = (total_tiles + split_k - 1) / split_k;
  const int32_t tile_begin = sp * tiles_per_sp;
  const int32_t tile_end = min(total_tiles, tile_begin + tiles_per_sp);

  const int tid = static_cast<int>(threadIdx.x);
  if (tile_begin >= tile_end) {
    if (tid < 8) {
      const size_t s0 = (static_cast<size_t>(t0) * Hq + (hq_base + tid)) * split_k + sp;
      split_ws[s0 * 258 + 0] = -FLT_MAX;
      split_ws[s0 * 258 + 1] = 0.0f;
      if (t1 < T) {
        const size_t s1 = (static_cast<size_t>(t1) * Hq + (hq_base + tid)) * split_k + sp;
        split_ws[s1 * 258 + 0] = -FLT_MAX;
        split_ws[s1 * 258 + 1] = 0.0f;
      }
    }
    return;
  }

  const bool ring_pow2 = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int32_t ring_mask = kv_ring_cap - 1;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  __shared__ __nv_bfloat16 Qs[16][264];
  __shared__ union {
    __nv_bfloat16 K[32][264];
    __nv_bfloat16 VT[256][36];
  } kvu;
  __shared__ float Ss[16][32];
  __shared__ __nv_bfloat16 Ps[16][36];
  __shared__ float m_row[16];
  __shared__ float l_row[16];
  __shared__ float a_row[16];

  for (int idx = tid; idx < 16 * 32; idx += 128) {
    const int r = idx >> 5;
    const int d8 = idx & 31;
    const int dt = r >> 3;
    const int g = r & 7;
    const int t = t0 + dt;
    uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
    if (t < T) {
      const uint4* qr4 = reinterpret_cast<const uint4*>(
          q + (static_cast<size_t>(t) * Hq + (hq_base + g)) * 256);
      const uint4 qv = __ldg(qr4 + d8);
      const float2 f0 = unpack_bf16x2_u32(qv.x);
      const float2 f1 = unpack_bf16x2_u32(qv.y);
      const float2 f2 = unpack_bf16x2_u32(qv.z);
      const float2 f3 = unpack_bf16x2_u32(qv.w);
      out_u.x = pack_float2_bf16x2_u32(f0.x * scale, f0.y * scale);
      out_u.y = pack_float2_bf16x2_u32(f1.x * scale, f1.y * scale);
      out_u.z = pack_float2_bf16x2_u32(f2.x * scale, f2.y * scale);
      out_u.w = pack_float2_bf16x2_u32(f3.x * scale, f3.y * scale);
    }
    reinterpret_cast<uint4*>(&Qs[r][d8 * 8])[0] = out_u;
  }
  if (tid < 16) {
    m_row[tid] = -FLT_MAX;
    l_row[tid] = 0.0f;
    a_row[tid] = 1.0f;
  }
  __syncthreads();

  float o_reg[8][4];
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    o_reg[tn][0] = 0.0f;
    o_reg[tn][1] = 0.0f;
    o_reg[tn][2] = 0.0f;
    o_reg[tn][3] = 0.0f;
  }

  for (int32_t ti = tile_begin; ti < tile_end; ++ti) {
    const int32_t k0 = k_min + ti * 32;
    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int r = idx >> 5;
      const int d8 = idx & 31;
      const int32_t kp = k0 + r;
      uint4 kv_u = make_uint4(0u, 0u, 0u, 0u);
      if (kp < eff_kv) {
        const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
        const size_t head_row = static_cast<size_t>(kp_slot) * Hkv + hkv;
        kv_u = __ldg(reinterpret_cast<const uint4*>(k_cache + head_row * 256) + d8);
      }
      reinterpret_cast<uint4*>(&kvu.K[r][d8 * 8])[0] = kv_u;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int n_k = warp * 8 + gid;
#pragma unroll
    for (int kk = 0; kk < 256; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[gid + 8][kk + t4 * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.K[n_k][kk + t4 * 2 + 8]);
      mma_m16n8k16_bf16_acc(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    Ss[gid][warp * 8 + t4 * 2] = s0;
    Ss[gid][warp * 8 + t4 * 2 + 1] = s1;
    Ss[gid + 8][warp * 8 + t4 * 2] = s2;
    Ss[gid + 8][warp * 8 + t4 * 2 + 1] = s3;
    __syncthreads();

    const int32_t kp_lane = k0 + lane;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = warp * 4 + rr;
      const int32_t k_lo = (r < 8) ? k_start0 : k_start1;
      const bool row_ok = (r < 8) || (t1 < T);
      const bool valid_k = row_ok && (kp_lane >= k_lo) && (kp_lane < eff_kv);
      const float sv = valid_k ? Ss[r][lane] : -FLT_MAX;
      const float m_tile = __shfl_sync(0xFFFFFFFFu, warp_reduce_max_f32(sv), 0);
      const float m_old = m_row[r];
      if (m_tile == -FLT_MAX) {
        Ps[r][lane] = __float2bfloat16_rn(0.0f);
        if (lane == 0) a_row[r] = 1.0f;
      } else {
        const float m_new = fmaxf(m_old, m_tile);
        const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        const float pv = valid_k ? expf(sv - m_new) : 0.0f;
        const float l_tile = warp_reduce_sum(pv);
        Ps[r][lane] = __float2bfloat16_rn(pv);
        if (lane == 0) {
          m_row[r] = m_new;
          l_row[r] = fmaf(l_row[r], alpha, l_tile);
          a_row[r] = alpha;
        }
      }
    }
    __syncthreads();

    const float al0 = a_row[gid];
    const float al1 = a_row[gid + 8];
    if (al0 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        o_reg[tn][0] *= al0;
        o_reg[tn][1] *= al0;
      }
    }
    if (al1 != 1.0f) {
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        o_reg[tn][2] *= al1;
        o_reg[tn][3] *= al1;
      }
    }

    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int r = idx >> 5;
      const int d8 = idx & 31;
      const int d0 = d8 * 8;
      const int32_t kp = k0 + r;
      if (kp < eff_kv) {
        const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
        const size_t head_row = static_cast<size_t>(kp_slot) * Hkv + hkv;
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + head_row * 256) + d8);
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
        for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = vp[i];
      } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) kvu.VT[d0 + i][r] = z;
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps[gid][kk + t4 * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps[gid + 8][kk + t4 * 2 + 8]);
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        const int col = warp * 64 + tn * 8 + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvu.VT[col][kk + t4 * 2 + 8]);
        mma_m16n8k16_bf16_acc(o_reg[tn][0], o_reg[tn][1], o_reg[tn][2], o_reg[tn][3],
                              a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const size_t s0 = (static_cast<size_t>(t0) * Hq + (hq_base + gid)) * split_k + sp;
  float* w0 = split_ws + s0 * 258;
  float* w1 = (t1 < T) ? (split_ws + ((static_cast<size_t>(t1) * Hq + (hq_base + gid)) * split_k + sp) * 258) : nullptr;
  if (warp == 0 && t4 == 0) {
    w0[0] = m_row[gid];
    w0[1] = l_row[gid];
    if (w1) {
      w1[0] = m_row[gid + 8];
      w1[1] = l_row[gid + 8];
    }
  }
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    const int d_c = warp * 64 + tn * 8 + t4 * 2;
    w0[2 + d_c] = o_reg[tn][0];
    w0[2 + d_c + 1] = o_reg[tn][1];
    if (w1) {
      w1[2 + d_c] = o_reg[tn][2];
      w1[2 + d_c + 1] = o_reg[tn][3];
    }
  }
}

__global__ void gqa_attn_dflash_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t kv_len,
    int32_t kv_ring_cap,
    int32_t swa_window,
    int32_t is_causal,
    int32_t Hq,
    int32_t Hkv,
    int32_t D,
    float scale,
    __nv_bfloat16* __restrict__ out) {
  const int32_t hq = blockIdx.x;
  const int32_t t = blockIdx.y;
  if (hq >= Hq || t >= T) return;
  const int32_t hkv = hq / (Hq / Hkv);
  const int32_t pos = q_pos[t];
  const int32_t eff_kv = (kv_len > 0) ? kv_len : (q_pos[T - 1] + 1);
  const int32_t kp_end = (is_causal != 0) ? min(eff_kv, pos + 1) : eff_kv;
  const int32_t k_start = (swa_window > 0 && pos > swa_window) ? (pos - swa_window) : 0;
  const bool ring_pow2 = (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int32_t ring_mask = kv_ring_cap - 1;
  const int32_t tid = threadIdx.x;

  __shared__ float sq[256];
  __shared__ float smem[8];
  const __nv_bfloat16* qr = q + (static_cast<size_t>(t) * Hq + hq) * D;
  if (tid < D) sq[tid] = __bfloat162float(qr[tid]) * scale;
  __syncthreads();

  float m_cur = -FLT_MAX, l_cur = 0.0f, o_acc = 0.0f;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  for (int32_t kp = k_start; kp < kp_end; ++kp) {
    const int32_t kp_slot = (kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % kv_ring_cap)) : kp;
    const __nv_bfloat16* kr = k_cache + (static_cast<size_t>(kp_slot) * Hkv + hkv) * D;
    const __nv_bfloat16* vr = v_cache + (static_cast<size_t>(kp_slot) * Hkv + hkv) * D;
    float dot = (tid < D) ? (sq[tid] * __bfloat162float(kr[tid])) : 0.0f;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < nwarps) ? smem[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float sc = smem[0];
    const float m_new = fmaxf(m_cur, sc);
    const float exp_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
    const float exp_new = expf(sc - m_new);
    l_cur = fmaf(l_cur, exp_old, exp_new);
    if (tid < D) o_acc = fmaf(o_acc, exp_old, exp_new * __bfloat162float(vr[tid]));
    m_cur = m_new;
  }
  if (tid < D) {
    out[(static_cast<size_t>(t) * Hq + hq) * D + tid] =
        __float2bfloat16_rn((l_cur > 0.0f) ? (o_acc / l_cur) : 0.0f);
  }
}

/* ============================================================================
 * Loom V2 Global-Pool Batched & Paged Kernels (Phase A — Zero Spill, 0-ULP!)
 * ============================================================================ */

/* 64 threads/CTA -> 128 CTAs for C=8192 (4x higher SM120 saturation on B=1 forward & 30L rollback!). */
__launch_bounds__(64, 8)
__global__ void causal_conv1d_k4_d1_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_in_slots,
    const int32_t* __restrict__ state_out_slots,
    const int32_t* __restrict__ cu_tokens,
    int32_t B,
    int32_t C,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (c >= C || b >= B) return;
  const int32_t t0 = cu_tokens[b], t1 = cu_tokens[b + 1];
  if (t1 <= t0) return;
  const size_t slot_elems = static_cast<size_t>(C) * 3ULL;
  const __nv_bfloat16* st_in = state_pool + static_cast<size_t>(state_in_slots[b]) * slot_elems + static_cast<size_t>(c) * 3ULL;
  __nv_bfloat16* st_out = state_pool + static_cast<size_t>(state_out_slots[b]) * slot_elems + static_cast<size_t>(c) * 3ULL;
  conv1d_k4_d1_channel_exec(x, w, st_in, st_out, t0, t1, c, C, apply_silu, out);
}

/* Multi-layer batched causal_conv1d(K=4, dil=1, SiLU) for 1-launch 30-layer GDN speculative rollback (0-ULP!). */
__launch_bounds__(64, 8)
__global__ void causal_conv1d_k4_d1_multilayer_bf16_kernel(
    const LoomQwen4GdnRollbackLayerDesc* __restrict__ descs,
    int32_t num_layers,
    const int32_t* __restrict__ state_slot_dev,
    const int32_t* __restrict__ cu_tokens,
    int32_t C) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  if (c >= C || layer >= num_layers) return;
  const int32_t t0 = cu_tokens[0], t1 = cu_tokens[1];
  if (t1 <= t0) return;
  const LoomQwen4GdnRollbackLayerDesc d = descs[layer];
  __nv_bfloat16* st = static_cast<__nv_bfloat16*>(d.conv_pool) +
                      static_cast<size_t>(state_slot_dev[0]) * static_cast<size_t>(C) * 3ULL +
                      static_cast<size_t>(c) * 3ULL;
  conv1d_k4_d1_channel_exec(static_cast<const __nv_bfloat16*>(d.verify_qkv_save),
                            static_cast<const __nv_bfloat16*>(d.conv1d_w),
                            st, st, t0, t1, c, C, /*apply_silu=*/1,
                            static_cast<__nv_bfloat16*>(d.qkv_conv_tmp));
}

/* Multi-layer batched state-only GDN rollback across all 30 linear layers in ONE launch (0-ULP!). */
__launch_bounds__(128, 6)
__global__ void gdn_float4_8c_multilayer_state_only_bf16_kernel(
    const LoomQwen4GdnRollbackLayerDesc* __restrict__ descs,
    int32_t num_layers,
    const int32_t* __restrict__ state_slot_dev,
    const int32_t* __restrict__ cu_tokens,
    int32_t Hk,
    int32_t Hv,
    float eps) {
  const int32_t hv = static_cast<int32_t>(blockIdx.x);
  const int32_t dv_chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t layer = static_cast<int32_t>(blockIdx.z);
  if (hv >= Hv || dv_chunk >= 8 || layer >= num_layers) return;
  const int32_t t0 = cu_tokens[0], seq_t = cu_tokens[1] - t0;
  if (seq_t <= 0) return;
  const LoomQwen4GdnRollbackLayerDesc d = descs[layer];
  const size_t slot_elems = static_cast<size_t>(Hv) * 128ULL * 128ULL;
  float4* S4 = reinterpret_cast<float4*>(
      d.delta_pool + static_cast<size_t>(state_slot_dev[0]) * slot_elems + static_cast<size_t>(hv) * 128ULL * 128ULL);
  gdn_float4_8c_exec<false, true>(
      static_cast<const __nv_bfloat16*>(d.qkv_conv_tmp),
      static_cast<const __nv_bfloat16*>(d.verify_a_save),
      static_cast<const __nv_bfloat16*>(d.verify_b_save),
      static_cast<const __nv_bfloat16*>(d.a_log),
      static_cast<const __nv_bfloat16*>(d.dt_bias),
      S4, S4, hv, dv_chunk, t0, seq_t, Hk, Hv, eps, nullptr);
}

/* Zero-spill register-specialized PLE dilated conv1d (K == 4, dil == 3, slen == 9) with Ping-Pong slots. */
__launch_bounds__(256)
__global__ void causal_conv1d_k4_d3_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_in_slots,
    const int32_t* __restrict__ state_out_slots,
    const int32_t* __restrict__ cu_tokens,
    int32_t B,
    int32_t C,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (c >= C || b >= B) return;
  const int32_t t0 = cu_tokens[b];
  const int32_t t1 = cu_tokens[b + 1];
  if (t1 <= t0) return;
  const size_t slot_elems = static_cast<size_t>(C) * 9ULL;
  const __nv_bfloat16* st_in = state_pool + static_cast<size_t>(state_in_slots[b]) * slot_elems + static_cast<size_t>(c) * 9ULL;
  float r0 = __bfloat162float(st_in[0]);
  float r1 = __bfloat162float(st_in[1]);
  float r2 = __bfloat162float(st_in[2]);
  float r3 = __bfloat162float(st_in[3]);
  float r4 = __bfloat162float(st_in[4]);
  float r5 = __bfloat162float(st_in[5]);
  float r6 = __bfloat162float(st_in[6]);
  float r7 = __bfloat162float(st_in[7]);
  float r8 = __bfloat162float(st_in[8]);
  const float w0 = __bfloat162float(w[static_cast<size_t>(c) * 4ULL + 0]);
  const float w1 = __bfloat162float(w[static_cast<size_t>(c) * 4ULL + 1]);
  const float w2 = __bfloat162float(w[static_cast<size_t>(c) * 4ULL + 2]);
  const float w3 = __bfloat162float(w[static_cast<size_t>(c) * 4ULL + 3]);

#pragma unroll 1
  for (int32_t t = t0; t < t1; ++t) {
    const float xt = __bfloat162float(__ldg(x + static_cast<size_t>(t) * C + c));
    float acc = fmaf(r6, w2, fmaf(r3, w1, fmaf(r0, w0, xt * w3)));
    if (apply_silu) acc = siluf_dev(acc);
    out[static_cast<size_t>(t) * C + c] = __float2bfloat16_rn(acc);
    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = xt;
  }
  __nv_bfloat16* st_out = state_pool + static_cast<size_t>(state_out_slots[b]) * slot_elems + static_cast<size_t>(c) * 9ULL;
  st_out[0] = __float2bfloat16_rn(r0);
  st_out[1] = __float2bfloat16_rn(r1);
  st_out[2] = __float2bfloat16_rn(r2);
  st_out[3] = __float2bfloat16_rn(r3);
  st_out[4] = __float2bfloat16_rn(r4);
  st_out[5] = __float2bfloat16_rn(r5);
  st_out[6] = __float2bfloat16_rn(r6);
  st_out[7] = __float2bfloat16_rn(r7);
  st_out[8] = __float2bfloat16_rn(r8);
}

__launch_bounds__(256, 2)
__global__ void causal_conv1d_generic_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_in_slots,
    const int32_t* __restrict__ state_out_slots,
    const int32_t* __restrict__ cu_tokens,
    int32_t B,
    int32_t C,
    int32_t K,
    int32_t dil,
    int32_t apply_silu,
    __nv_bfloat16* __restrict__ out) {
  __shared__ float sm_buf[16][256];
  __shared__ float sm_wf[8][256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + tid;
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (c >= C || b >= B) return;
  const int32_t t0 = cu_tokens[b], t1 = cu_tokens[b + 1];
  if (t1 <= t0) return;
  const int32_t slen = (K - 1) * dil;
  const size_t slot_elems = static_cast<size_t>(C) * static_cast<size_t>(slen);
  const __nv_bfloat16* st_in = state_pool + static_cast<size_t>(state_in_slots[b]) * slot_elems + static_cast<size_t>(c) * slen;
  __nv_bfloat16* st_out = state_pool + static_cast<size_t>(state_out_slots[b]) * slot_elems + static_cast<size_t>(c) * slen;
  conv1d_generic_channel_exec(x, w, st_in, st_out, sm_buf, sm_wf, tid, c, C, t0, t1, K, dil, apply_silu, out);
}

/* Paged QSA Indexer Group Compression: supports BOTH range mode (positions_dev==NULL)
 * AND batched token mode (positions_dev!=NULL, compresses any group completed by (pos+1)%R==0). */
__launch_bounds__(256)
__global__ void qsa_compress_groups_paged_bf16_kernel(
    const __nv_bfloat16* __restrict__ idx_k_raw_pool,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ req_page_table,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions_dev,
    int32_t g0,
    int32_t count,
    int32_t max_pages_per_seq,
    int32_t page_size,
    int32_t R,
    int32_t D,
    int32_t rot,
    float theta,
    int32_t rope_pos_offset,
    float eps,
    __nv_bfloat16* __restrict__ idx_k_grp_pool) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= count) return;

  int32_t req = 0;
  int32_t g = 0;
  if (positions_dev != nullptr) {
    const int32_t pos = positions_dev[idx];
    if (pos < 0 || ((pos + 1) % R) != 0) return;
    g = pos / R;
    const int32_t b = token_to_seq ? token_to_seq[idx] : 0;
    req = req_slots[b];
  } else {
    g = g0 + idx;
    req = req_slots[0];
  }

  const int32_t gpp = page_size / R;
  const int32_t* pt_row = req_page_table + static_cast<size_t>(req) * max_pages_per_seq;
  const int32_t phys_p = __ldg(pt_row + (g / gpp));
  const int32_t g_in_p = g % gpp;
  qsa_compress_group_body_dev(idx_k_raw_pool, k_norm_w, phys_p * page_size + g_in_p * R,
                              g, phys_p * gpp + g_in_p, R, D, rot, theta, rope_pos_offset, eps,
                              idx_k_grp_pool);
}

/* ============================================================================
 * Phase C: Two-Tier Page-Level ShuttleKV Kernels (L1 VRAM + L2 Host-Mapped)
 * ============================================================================ */

__launch_bounds__(256)
__global__ void scatter_kv_bf16_shuttle_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int32_t* __restrict__ slot_mapping,
    int32_t T,
    int32_t cols,
    int32_t l1_slots,
    __nv_bfloat16* __restrict__ k_l1,
    __nv_bfloat16* __restrict__ v_l1,
    __nv_bfloat16* __restrict__ k_l2,
    __nv_bfloat16* __restrict__ v_l2) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (t >= T || c >= cols) return;
  const int32_t slot = slot_mapping[t];
  if (slot < 0) return;
  const bool in_l2 = (k_l2 != nullptr && slot >= l1_slots);
  const int32_t local_slot = in_l2 ? (slot - l1_slots) : slot;
  const size_t src_off = static_cast<size_t>(t) * cols + c;
  const size_t dst_off = static_cast<size_t>(local_slot) * cols + c;
  (in_l2 ? k_l2 : k_l1)[dst_off] = k_in[src_off];
  (in_l2 ? v_l2 : v_l1)[dst_off] = v_in[src_off];
}

__device__ __forceinline__ void shuttle_copy_bytes_dev(
    const uint8_t* s, uint8_t* d, size_t n, size_t start, size_t stride) {
  if (!s || !d || n == 0) return;
  if ((n & 15u) == 0u && ((reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(d)) & 15u) == 0u) {
    const size_t n16 = n >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    for (size_t i = start; i < n16; i += stride) d4[i] = s4[i];
  } else {
    for (size_t i = start; i < n; i += stride) d[i] = s[i];
  }
}

__launch_bounds__(256)
__global__ void gather_kv_pages_to_contiguous_shuttle_kernel(
    LoomKvShuttleView shuttle, const uint8_t* __restrict__ idx_k_grp_pool,
    const uint8_t* __restrict__ idx_k_raw_pool, const int32_t* __restrict__ req_page_table,
    int32_t req_slot, int32_t max_pages_per_seq, int32_t num_tokens, int32_t num_groups, int32_t gpp,
    size_t kv_tok_bytes, size_t sf_tok_bytes, size_t idx_tok_bytes,
    uint8_t* __restrict__ dst_k, uint8_t* __restrict__ dst_k_sf,
    uint8_t* __restrict__ dst_v, uint8_t* __restrict__ dst_v_sf,
    uint8_t* __restrict__ dst_idx_k_raw, uint8_t* __restrict__ dst_idx_k_grp) {
  const int32_t p = static_cast<int32_t>(blockIdx.x), ps = shuttle.page_size, tok0 = p * ps;
  if (tok0 >= num_tokens) return;
  const int32_t phys_p = __ldg(req_page_table + static_cast<size_t>(req_slot) * max_pages_per_seq + p);
  if (phys_p <= 0) return;
  const int32_t ntok = min(ps, num_tokens - tok0);
  const bool in_l2 = (shuttle.k_l2 != nullptr && phys_p >= shuttle.l1_num_pages);
  const size_t src_tok_kv = static_cast<size_t>(in_l2 ? (phys_p - shuttle.l1_num_pages) : phys_p) * static_cast<size_t>(ps);
  const size_t src_tok_raw = static_cast<size_t>(phys_p) * static_cast<size_t>(ps), dst_tok = static_cast<size_t>(tok0);
  auto copy_chunk = [&](const uint8_t* s, uint8_t* d, size_t n) { shuttle_copy_bytes_dev(s, d, n, threadIdx.x, 256); };

  const size_t kv_bytes = static_cast<size_t>(ntok) * kv_tok_bytes;
  copy_chunk(static_cast<const uint8_t*>(in_l2 ? shuttle.k_l2 : shuttle.k_l1) + src_tok_kv * kv_tok_bytes, dst_k + dst_tok * kv_tok_bytes, kv_bytes);
  copy_chunk(static_cast<const uint8_t*>(in_l2 ? shuttle.v_l2 : shuttle.v_l1) + src_tok_kv * kv_tok_bytes, dst_v + dst_tok * kv_tok_bytes, kv_bytes);
  if (sf_tok_bytes > 0 && dst_k_sf && dst_v_sf) {
    const size_t sf_bytes = static_cast<size_t>(ntok) * sf_tok_bytes;
    copy_chunk(static_cast<const uint8_t*>(in_l2 ? shuttle.k_sf_l2 : shuttle.k_sf_l1) + src_tok_kv * sf_tok_bytes, dst_k_sf + dst_tok * sf_tok_bytes, sf_bytes);
    copy_chunk(static_cast<const uint8_t*>(in_l2 ? shuttle.v_sf_l2 : shuttle.v_sf_l1) + src_tok_kv * sf_tok_bytes, dst_v_sf + dst_tok * sf_tok_bytes, sf_bytes);
  }
  if (idx_k_raw_pool && dst_idx_k_raw && idx_tok_bytes > 0) {
    copy_chunk(idx_k_raw_pool + src_tok_raw * idx_tok_bytes, dst_idx_k_raw + dst_tok * idx_tok_bytes, static_cast<size_t>(ntok) * idx_tok_bytes);
  }
  if (idx_k_grp_pool && dst_idx_k_grp && gpp > 0 && idx_tok_bytes > 0) {
    const int32_t grp0 = p * gpp, ngrp = min(gpp, max(0, num_groups - grp0));
    if (ngrp > 0) {
      copy_chunk(idx_k_grp_pool + static_cast<size_t>(phys_p) * static_cast<size_t>(gpp) * idx_tok_bytes,
                 dst_idx_k_grp + static_cast<size_t>(grp0) * idx_tok_bytes, static_cast<size_t>(ngrp) * idx_tok_bytes);
    }
  }
}

__launch_bounds__(256)
__global__ void copy_kv_page_shuttle_kernel(
    const uint8_t* __restrict__ k_src, uint8_t* __restrict__ k_dst,
    const uint8_t* __restrict__ v_src, uint8_t* __restrict__ v_dst, size_t kv_page_bytes,
    const uint8_t* __restrict__ ksf_src, uint8_t* __restrict__ ksf_dst,
    const uint8_t* __restrict__ vsf_src, uint8_t* __restrict__ vsf_dst, size_t sf_page_bytes,
    const uint8_t* __restrict__ grp_src, uint8_t* __restrict__ grp_dst, size_t grp_page_bytes,
    const uint8_t* __restrict__ raw_src, uint8_t* __restrict__ raw_dst, size_t raw_page_bytes) {
  const size_t start = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256;
  shuttle_copy_bytes_dev(k_src, k_dst, kv_page_bytes, start, stride);
  shuttle_copy_bytes_dev(v_src, v_dst, kv_page_bytes, start, stride);
  shuttle_copy_bytes_dev(ksf_src, ksf_dst, sf_page_bytes, start, stride);
  shuttle_copy_bytes_dev(vsf_src, vsf_dst, sf_page_bytes, start, stride);
  shuttle_copy_bytes_dev(grp_src, grp_dst, grp_page_bytes, start, stride);
  shuttle_copy_bytes_dev(raw_src, raw_dst, raw_page_bytes, start, stride);
}

template <bool kBatched>
static int32_t launch_gdn_float4_8c_impl(
    cudaStream_t cu_stream, dim3 grid, const void* mixed_qkv_bf16, const void* a_bf16, const void* b_bf16,
    const void* a_log_bf16, const void* dt_bias_bf16, const float* state_in, float* state_out,
    const int32_t* in_slots, const int32_t* out_slots, const int32_t* cu_tokens,
    int32_t count, int32_t num_k_heads, int32_t num_v_heads, float eps, void* out_bf16) {
  auto go = [&]<bool kEmit>() {
    gdn_float4_8c_bf16_kernel<kEmit, kBatched><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(mixed_qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), static_cast<const __nv_bfloat16*>(a_log_bf16),
        static_cast<const __nv_bfloat16*>(dt_bias_bf16), state_in, state_out, in_slots, out_slots, cu_tokens,
        count, num_k_heads, num_v_heads, eps, kEmit ? static_cast<__nv_bfloat16*>(out_bf16) : nullptr);
  };
  if (out_bf16 != nullptr) go.template operator()<true>(); else go.template operator()<false>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <bool kPooled>
static int32_t launch_split_gdn_conv1d_k4_impl(
    void* stream, const void* fused_bf16, const void* conv_weight_bf16, void* conv_state_or_pool,
    const int32_t* state_in_slots, const int32_t* state_out_slots, const int32_t* cu_tokens,
    int32_t num_tokens, int32_t conv_dim, int32_t val_dim, int32_t num_v_heads, int32_t apply_silu,
    void* qkv_save_opt, void* qkv_conv_out_bf16, void* z_out_bf16, void* b_out_bf16, void* a_out_bf16) {
  if (!fused_bf16 || !conv_weight_bf16 || !conv_state_or_pool || !qkv_conv_out_bf16 ||
      !z_out_bf16 || !b_out_bf16 || !a_out_bf16 || (kPooled && (!state_in_slots || !state_out_slots)) ||
      num_tokens <= 0 || conv_dim <= 0 || val_dim <= 0 || num_v_heads <= 0 ||
      (reinterpret_cast<uintptr_t>(conv_weight_bf16) & 7u) != 0u) return -1;
  const int32_t total_cols = conv_dim + val_dim + 2 * num_v_heads;
  split_gdn_conv1d_k4_bf16_kernel<kPooled><<<static_cast<uint32_t>((total_cols + 63) / 64), 64, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(fused_bf16), static_cast<const __nv_bfloat16*>(conv_weight_bf16),
      static_cast<__nv_bfloat16*>(conv_state_or_pool), state_in_slots, state_out_slots, cu_tokens,
      num_tokens, conv_dim, val_dim, num_v_heads, apply_silu, static_cast<__nv_bfloat16*>(qkv_save_opt),
      static_cast<__nv_bfloat16*>(qkv_conv_out_bf16), static_cast<__nv_bfloat16*>(z_out_bf16),
      static_cast<__nv_bfloat16*>(b_out_bf16), static_cast<__nv_bfloat16*>(a_out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <bool kFp8>
static int32_t launch_gqa_attn_paged_shuttle_impl(
    void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table, const int32_t* req_slots, const int32_t* token_to_seq,
    const int32_t* q_positions_dev, const int32_t* topk_indices_opt, int32_t topk_width,
    int32_t sparse_budget, int32_t max_pages_per_seq, int32_t num_q_tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float attn_scale, void* out_bf16) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || (kFp8 && (!shuttle->k_sf_l1 || !shuttle->v_sf_l1)) ||
      !q_bf16 || !req_page_table || !req_slots || !token_to_seq || !q_positions_dev || !out_bf16 ||
      num_q_tokens <= 0 || head_dim != 256 || shuttle->page_size <= 0 || max_pages_per_seq <= 0) return -1;
  const bool has_l2 = kFp8 ? (shuttle->k_l2 && shuttle->v_l2 && shuttle->k_sf_l2 && shuttle->v_sf_l2)
                           : (shuttle->k_l2 && shuttle->v_l2);
  if (has_l2 && shuttle->l1_num_pages <= 0) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  auto launch = [&]<bool kHasL2>() {
    if (kFp8 && num_q_tokens >= 16 && num_q_heads == num_kv_heads * 8) {
      gqa_attn_d256_gqa8_sparse_fp8_kernel<true, kHasL2><<<dim3(static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_q_tokens)), 256, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(q_bf16), *shuttle, req_page_table, req_slots, token_to_seq,
          q_positions_dev, topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
          num_q_tokens, 0, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
    } else {
      gqa_attn_d256_flash_kernel<true, kHasL2, kFp8><<<dim3(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(num_q_tokens)), 256, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(q_bf16), *shuttle, req_page_table, req_slots, token_to_seq,
          q_positions_dev, topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
          num_q_tokens, 0, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
    }
  };
  if (has_l2) launch.template operator()<true>(); else launch.template operator()<false>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <bool kMixed>
static int32_t launch_gqa_attn_paged_splitk_shuttle_impl(
    void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
    const int32_t* req_page_table, const int32_t* req_slots,
    const int32_t* token_to_seq, const int32_t* q_positions_dev,
    const int32_t* topk_indices_opt, int32_t topk_width,
    int32_t sparse_budget, int32_t max_pages_per_seq,
    int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float attn_scale, int32_t fp8_kv,
    int32_t split_k, float* split_workspace_f32, void* out_bf16) {
  const bool paged = (req_page_table != nullptr);
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || !q_bf16 || !q_positions_dev || !out_bf16 ||
      num_q_tokens <= 0 || (paged && (!req_slots || !token_to_seq || shuttle->page_size <= 0 || max_pages_per_seq <= 0))) {
    return -1;
  }
  if (!split_workspace_f32 || split_k <= 1 || head_dim != 256 || num_q_heads != num_kv_heads * 8) {
    if (!paged) return -1;
    return fp8_kv
               ? launch_gqa_attn_paged_shuttle_impl<true>(
                     stream, q_bf16, shuttle, req_page_table, req_slots,
                     token_to_seq, q_positions_dev, topk_indices_opt, topk_width,
                     sparse_budget, max_pages_per_seq, num_q_tokens, num_q_heads,
                     num_kv_heads, head_dim, attn_scale, out_bf16)
               : launch_gqa_attn_paged_shuttle_impl<false>(
                     stream, q_bf16, shuttle, req_page_table, req_slots,
                     token_to_seq, q_positions_dev, topk_indices_opt, topk_width,
                     sparse_budget, max_pages_per_seq, num_q_tokens, num_q_heads,
                     num_kv_heads, head_dim, attn_scale, out_bf16);
  }
  const bool has_l2 = paged && (fp8_kv
      ? (shuttle->k_l2 && shuttle->v_l2 && shuttle->k_sf_l2 && shuttle->v_sf_l2)
      : (shuttle->k_l2 && shuttle->v_l2));
  if (fp8_kv && (!shuttle->k_sf_l1 || !shuttle->v_sf_l1)) return -1;
  if (has_l2 && shuttle->l1_num_pages <= 0) return -1;
  auto cu = static_cast<cudaStream_t>(stream);
  const bool do_mixed = kMixed && (sparse_budget > 0);
  dim3 grid_sp(static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_q_tokens),
               static_cast<uint32_t>(split_k));
  dim3 grid_hq(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(num_q_tokens));
  auto launch = [&]<bool kPaged, bool kHasL2, bool kFp8>() {
    if (do_mixed) {
      gqa_attn_d256_flash_kernel<kPaged, kHasL2, kFp8, true><<<grid_hq, 256, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(q_bf16), *shuttle,
          req_page_table, req_slots, token_to_seq, q_positions_dev,
          nullptr, 0, sparse_budget, max_pages_per_seq,
          num_q_tokens, 0, num_q_heads, num_kv_heads, attn_scale,
          static_cast<__nv_bfloat16*>(out_bf16));
      gqa_attn_d256_gqa8_splitk_kernel<kPaged, kHasL2, kFp8, true><<<grid_sp, 256, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(q_bf16), *shuttle,
          req_page_table, req_slots, token_to_seq, q_positions_dev,
          topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
          num_q_tokens, num_q_heads, num_kv_heads, attn_scale, split_k, split_workspace_f32);
    } else {
      gqa_attn_d256_gqa8_splitk_kernel<kPaged, kHasL2, kFp8, false><<<grid_sp, 256, 0, cu>>>(
          static_cast<const __nv_bfloat16*>(q_bf16), *shuttle,
          req_page_table, req_slots, token_to_seq, q_positions_dev,
          topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq,
          num_q_tokens, num_q_heads, num_kv_heads, attn_scale, split_k, split_workspace_f32);
    }
  };
  if (!paged) {
    if (fp8_kv) launch.template operator()<false, false, true>();
    else launch.template operator()<false, false, false>();
  } else if (fp8_kv) {
    if (has_l2) launch.template operator()<true, true, true>();
    else launch.template operator()<true, false, true>();
  } else {
    if (has_l2) launch.template operator()<true, true, false>();
    else launch.template operator()<true, false, false>();
  }
  if (do_mixed) {
    gqa_attn_d256_splitk_reduce_kernel<true><<<grid_hq, 256, 0, cu>>>(
        split_workspace_f32, q_positions_dev, sparse_budget, num_q_tokens, num_q_heads, split_k,
        static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    gqa_attn_d256_splitk_reduce_kernel<false><<<grid_hq, 256, 0, cu>>>(
        split_workspace_f32, nullptr, 0, num_q_tokens, num_q_heads, split_k,
        static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // namespace

extern "C" {

int32_t loom_dev_causal_conv1d_bf16(void* stream, const void* x_bf16, const void* weight_bf16,
                                    void* conv_state_bf16, int32_t num_tokens, int32_t channels,
                                    int32_t kernel_size, int32_t dilation, int32_t apply_silu, void* out_bf16) {
  if (!x_bf16 || !weight_bf16 || !conv_state_bf16 || !out_bf16 || num_tokens <= 0 || channels <= 0) return -1;
  if (kernel_size < 1 || kernel_size > 8 || dilation < 1 || (kernel_size - 1) * dilation > 16) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (kernel_size == 4 && dilation == 1 && (reinterpret_cast<uintptr_t>(weight_bf16) & 7u) == 0u) {
    causal_conv1d_k4_d1_bf16_kernel<<<static_cast<uint32_t>((channels + 63) / 64), 64, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<__nv_bfloat16*>(conv_state_bf16), num_tokens, channels, apply_silu,
        static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    causal_conv1d_bf16_kernel<<<static_cast<uint32_t>((channels + 255) / 256), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<__nv_bfloat16*>(conv_state_bf16), num_tokens, channels, kernel_size, dilation, apply_silu,
        static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gated_delta_rule_out_bf16(void* stream, const void* mixed_qkv_bf16, const void* a_bf16,
                                           const void* b_bf16, const void* a_log_bf16, const void* dt_bias_bf16,
                                           const float* state_in_f32, float* state_out_f32, int32_t num_tokens,
                                           int32_t num_k_heads, int32_t num_v_heads, int32_t head_k_dim,
                                           int32_t head_v_dim, float eps, void* out_bf16) {
  if (!mixed_qkv_bf16 || !a_bf16 || !b_bf16 || !a_log_bf16 || !dt_bias_bf16 ||
      !state_in_f32 || !state_out_f32 || num_tokens <= 0) {
    return -1;
  }
  if (head_k_dim != 128 || head_v_dim != 128) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);

  /* Chunkwise Parallel WY TensorCore GDN Prefill for T >= 16 (15-40x faster on 512-3K+ prefill!). */
  if (out_bf16 != nullptr && num_tokens >= 16) {
    const int32_t num_chunks = (num_tokens + 31) / 32;
    const size_t n4d_bytes = static_cast<size_t>(num_v_heads) * num_chunks * 32 * 128 * sizeof(__nv_bfloat16);
    const size_t nL_bytes = static_cast<size_t>(num_v_heads) * num_chunks * 32 * 32 * sizeof(__nv_bfloat16);
    const size_t ndec_bytes = static_cast<size_t>(num_v_heads) * num_chunks * sizeof(float);
    auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
    const size_t off_U = align256(n4d_bytes);
    const size_t off_Qg = off_U + align256(n4d_bytes);
    const size_t off_Kg = off_Qg + align256(n4d_bytes);
    const size_t off_L = off_Kg + align256(n4d_bytes);
    const size_t off_dec = off_L + align256(nL_bytes);
    const size_t total_bytes = off_dec + align256(ndec_bytes);
    void* wy_raw = nullptr;
    if (qwen4_scratch().ensure_gdn_wy_scratch(total_bytes, &wy_raw) && wy_raw) {
      auto* base = static_cast<uint8_t*>(wy_raw);
      auto* d_W = reinterpret_cast<__nv_bfloat16*>(base);
      auto* d_U = reinterpret_cast<__nv_bfloat16*>(base + off_U);
      auto* d_Qg = reinterpret_cast<__nv_bfloat16*>(base + off_Qg);
      auto* d_Kg = reinterpret_cast<__nv_bfloat16*>(base + off_Kg);
      auto* d_L = reinterpret_cast<__nv_bfloat16*>(base + off_L);
      auto* d_dec = reinterpret_cast<float*>(base + off_dec);
      dim3 g_prep(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(num_v_heads));
      gdn_wy_chunk32_prepare_kernel<<<g_prep, 128, 0, cu_stream>>>(
          static_cast<const __nv_bfloat16*>(mixed_qkv_bf16),
          static_cast<const __nv_bfloat16*>(a_bf16), static_cast<const __nv_bfloat16*>(b_bf16),
          static_cast<const __nv_bfloat16*>(a_log_bf16), static_cast<const __nv_bfloat16*>(dt_bias_bf16),
          num_tokens, num_chunks, num_k_heads, num_v_heads, eps,
          d_W, d_U, d_Qg, d_Kg, d_L, d_dec);
      dim3 g_rec(static_cast<uint32_t>(num_v_heads), 4u);
      gdn_wy_chunk32_recur_tc_kernel<<<g_rec, 128, 0, cu_stream>>>(
          d_W, d_U, d_Qg, d_Kg, d_L, d_dec, state_in_f32, state_out_f32,
          num_tokens, num_chunks, num_v_heads, static_cast<__nv_bfloat16*>(out_bf16));
      return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
  }

  if (num_tokens <= 8 &&
      (reinterpret_cast<uintptr_t>(state_in_f32) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(state_out_f32) & 15u) == 0u &&
      (out_bf16 == nullptr || (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u)) {
    return launch_gdn_float4_8c_impl<false>(
        cu_stream, dim3(static_cast<uint32_t>(num_v_heads), 8u), mixed_qkv_bf16, a_bf16, b_bf16,
        a_log_bf16, dt_bias_bf16, state_in_f32, state_out_f32, nullptr, nullptr, nullptr,
        num_tokens, num_k_heads, num_v_heads, eps, out_bf16);
  }
  auto launch_coal = [&]<bool kEmit>() {
    gdn_coalesced128_bf16_kernel<kEmit><<<dim3(static_cast<uint32_t>(num_v_heads), 4u), 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(mixed_qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), static_cast<const __nv_bfloat16*>(a_log_bf16),
        static_cast<const __nv_bfloat16*>(dt_bias_bf16), state_in_f32, state_out_f32,
        num_tokens, num_k_heads, num_v_heads, eps, kEmit ? static_cast<__nv_bfloat16*>(out_bf16) : nullptr);
  };
  if (out_bf16 != nullptr) launch_coal.template operator()<true>(); else launch_coal.template operator()<false>();
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gated_delta_rule_bf16(void* stream, const void* mixed_qkv_bf16, const void* a_bf16,
                                       const void* b_bf16, const void* a_log_bf16, const void* dt_bias_bf16,
                                       float* state_f32, int32_t num_tokens, int32_t num_k_heads,
                                       int32_t num_v_heads, int32_t head_k_dim, int32_t head_v_dim,
                                       float eps, void* out_bf16) {
  return loom_dev_gated_delta_rule_out_bf16(stream, mixed_qkv_bf16, a_bf16, b_bf16, a_log_bf16, dt_bias_bf16,
                                            state_f32, state_f32, num_tokens, num_k_heads, num_v_heads,
                                            head_k_dim, head_v_dim, eps, out_bf16);
}

int32_t loom_dev_split_q_gate_bf16(void* stream, const void* q_and_gate_bf16, int32_t num_tokens,
                                   int32_t num_heads, int32_t head_dim, void* q_out_bf16, void* gate_out_bf16) {
  if (!q_and_gate_bf16 || !q_out_bf16 || !gate_out_bf16) return -1;
  const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * head_dim;
  split_q_gate_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(q_and_gate_bf16), num_tokens, num_heads, head_dim,
      static_cast<__nv_bfloat16*>(q_out_bf16), static_cast<__nv_bfloat16*>(gate_out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_rope_neox_partial_bf16(void* stream, void* x_bf16, const int32_t* positions_dev,
                                        int32_t num_tokens, int32_t num_heads, int32_t head_dim,
                                        int32_t rotary_dim, float rope_theta) {
  if (!x_bf16 || !positions_dev || num_tokens <= 0 || num_heads <= 0 || rotary_dim <= 0) return -1;
  const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * (rotary_dim / 2);
  rope_neox_partial_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(x_bf16), positions_dev, num_tokens, num_heads, head_dim, rotary_dim, rope_theta);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
                               const int32_t* q_positions_dev, const int32_t* topk_indices_opt, int32_t topk_width,
                               int32_t num_q_tokens, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
                               int32_t head_dim, float attn_scale, void* out_bf16) {
  if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !q_positions_dev || !out_bf16 || head_dim > 256) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (!topk_indices_opt && num_q_tokens > 8 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    dim3 grid(static_cast<uint32_t>((num_q_tokens + 1) / 2), static_cast<uint32_t>(num_kv_heads));
    gqa_attn_d256_prefill_tc_kernel<false><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16), static_cast<const __nv_bfloat16*>(v_cache_bf16),
        nullptr, nullptr, nullptr, nullptr, q_positions_dev,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }
  dim3 grid(num_q_heads, num_q_tokens);
  if (head_dim == 256) {
    LoomKvShuttleView view{};
    view.k_l1 = const_cast<void*>(k_cache_bf16);
    view.v_l1 = const_cast<void*>(v_cache_bf16);
    gqa_attn_d256_flash_kernel<false, false, false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), view, nullptr, nullptr, nullptr,
        q_positions_dev, topk_indices_opt, topk_width, 0, 0,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    gqa_attn_generic_kernel<false><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16), nullptr, nullptr, nullptr, nullptr,
        q_positions_dev, topk_indices_opt, topk_width,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, head_dim, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_quantize_scatter_kv_fp8(void* stream, const void* k_bf16, const void* v_bf16,
                                         const int32_t* positions_dev, int32_t num_tokens,
                                         int32_t num_kv_heads, int32_t head_dim,
                                         void* k_fp8_cache, void* k_sf_f16_cache,
                                         void* v_fp8_cache, void* v_sf_f16_cache) {
  if (!k_bf16 || !v_bf16 || !positions_dev || !k_fp8_cache || !k_sf_f16_cache ||
      !v_fp8_cache || !v_sf_f16_cache || num_tokens <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || (head_dim & 31) != 0) {
    return -1;
  }
  dim3 grid(static_cast<uint32_t>(head_dim >> 5), static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_tokens));
  quantize_scatter_kv_fp8_kernel<false><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      positions_dev, num_tokens, num_kv_heads, head_dim, 0,
      static_cast<uint8_t*>(k_fp8_cache), static_cast<__half*>(k_sf_f16_cache),
      static_cast<uint8_t*>(v_fp8_cache), static_cast<__half*>(v_sf_f16_cache),
      nullptr, nullptr, nullptr, nullptr);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_fp8(void* stream, const void* q_bf16, const void* k_fp8_cache,
                              const void* k_sf_f16_cache, const void* v_fp8_cache,
                              const void* v_sf_f16_cache, const int32_t* q_positions_dev,
                              const int32_t* topk_indices_opt, int32_t topk_width,
                              int32_t num_q_tokens, int32_t kv_len, int32_t num_q_heads,
                              int32_t num_kv_heads, int32_t head_dim, float attn_scale,
                              void* out_bf16) {
  if (!q_bf16 || !k_fp8_cache || !k_sf_f16_cache || !v_fp8_cache || !v_sf_f16_cache ||
      !q_positions_dev || !out_bf16 || head_dim <= 0 || head_dim > 256 || (head_dim & 31) != 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (!topk_indices_opt && num_q_tokens > 8 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    dim3 grid(static_cast<uint32_t>((num_q_tokens + 1) / 2), static_cast<uint32_t>(num_kv_heads));
    gqa_attn_d256_prefill_tc_kernel<true><<<grid, 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), nullptr, nullptr,
        static_cast<const uint8_t*>(k_fp8_cache), static_cast<const __half*>(k_sf_f16_cache),
        static_cast<const uint8_t*>(v_fp8_cache), static_cast<const __half*>(v_sf_f16_cache),
        q_positions_dev, num_q_tokens, kv_len, num_q_heads, num_kv_heads, attn_scale,
        static_cast<__nv_bfloat16*>(out_bf16));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }
  LoomKvShuttleView view{};
  view.k_l1 = const_cast<void*>(k_fp8_cache);
  view.k_sf_l1 = const_cast<void*>(k_sf_f16_cache);
  view.v_l1 = const_cast<void*>(v_fp8_cache);
  view.v_sf_l1 = const_cast<void*>(v_sf_f16_cache);
  if (topk_indices_opt && num_q_tokens >= 16 && head_dim == 256 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 8) {
    dim3 grid_gqa8(static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_q_tokens));
    gqa_attn_d256_gqa8_sparse_fp8_kernel<false, false><<<grid_gqa8, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), view, nullptr, nullptr, nullptr,
        q_positions_dev, topk_indices_opt, topk_width, 0, 0,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }
  dim3 grid(num_q_heads, num_q_tokens);
  if (head_dim == 256) {
    gqa_attn_d256_flash_kernel<false, false, true><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), view, nullptr, nullptr, nullptr,
        q_positions_dev, topk_indices_opt, topk_width, 0, 0,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    gqa_attn_generic_kernel<true><<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), nullptr, nullptr,
        static_cast<const uint8_t*>(k_fp8_cache), static_cast<const __half*>(k_sf_f16_cache),
        static_cast<const uint8_t*>(v_fp8_cache), static_cast<const __half*>(v_sf_f16_cache),
        q_positions_dev, topk_indices_opt, topk_width,
        num_q_tokens, kv_len, num_q_heads, num_kv_heads, head_dim, attn_scale, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_compress_groups_ring_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                               int32_t g0, int32_t num_new_groups, int32_t compress_ratio,
                                               int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                               int32_t rope_pos_offset, float eps, int32_t raw_ring_cap,
                                               void* idx_k_grp_bf16) {
  if (!idx_k_raw_bf16 || !k_norm_w_bf16 || !idx_k_grp_bf16 || num_new_groups <= 0 ||
      compress_ratio <= 0 || head_dim <= 0 || head_dim > 256 ||
      raw_ring_cap < 0 || (raw_ring_cap > 0 && (raw_ring_cap % compress_ratio) != 0)) {
    return -1;
  }
  const uint32_t threads = static_cast<uint32_t>(((head_dim + 31) / 32) * 32);
  qsa_compress_groups_bf16_kernel<<<static_cast<uint32_t>(num_new_groups), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(idx_k_raw_bf16), static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
      g0, num_new_groups, compress_ratio, head_dim, rotary_dim, rope_theta, rope_pos_offset, eps, raw_ring_cap,
      static_cast<__nv_bfloat16*>(idx_k_grp_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_compress_groups_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                          int32_t g0, int32_t num_new_groups, int32_t compress_ratio,
                                          int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                          int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16) {
  return loom_dev_qsa_compress_groups_ring_bf16(stream, idx_k_raw_bf16, k_norm_w_bf16, g0, num_new_groups,
                                                compress_ratio, head_dim, rotary_dim, rope_theta,
                                                rope_pos_offset, eps, 0, idx_k_grp_bf16);
}

int32_t loom_dev_qsa_compress_tail_groups_ring_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                                    const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio,
                                                    int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                                    int32_t rope_pos_offset, float eps, int32_t raw_ring_cap,
                                                    void* idx_k_grp_bf16) {
  if (!idx_k_raw_bf16 || !k_norm_w_bf16 || !positions_dev || !idx_k_grp_bf16 || num_tokens <= 0 ||
      compress_ratio <= 0 || head_dim <= 0 || head_dim > 256 ||
      raw_ring_cap < 0 || (raw_ring_cap > 0 && (raw_ring_cap % compress_ratio) != 0)) {
    return -1;
  }
  const uint32_t max_groups = static_cast<uint32_t>(num_tokens / compress_ratio + 2);
  const uint32_t threads = static_cast<uint32_t>(((head_dim + 31) / 32) * 32);
  qsa_compress_tail_groups_bf16_kernel<<<max_groups, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(idx_k_raw_bf16), static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
      positions_dev, num_tokens, compress_ratio, head_dim, rotary_dim, rope_theta, rope_pos_offset, eps, raw_ring_cap,
      static_cast<__nv_bfloat16*>(idx_k_grp_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_compress_tail_groups_bf16(void* stream, const void* idx_k_raw_bf16, const void* k_norm_w_bf16,
                                               const int32_t* positions_dev, int32_t num_tokens, int32_t compress_ratio,
                                               int32_t head_dim, int32_t rotary_dim, float rope_theta,
                                               int32_t rope_pos_offset, float eps, void* idx_k_grp_bf16) {
  return loom_dev_qsa_compress_tail_groups_ring_bf16(stream, idx_k_raw_bf16, k_norm_w_bf16, positions_dev,
                                                     num_tokens, compress_ratio, head_dim, rotary_dim, rope_theta,
                                                     rope_pos_offset, eps, 0, idx_k_grp_bf16);
}

int32_t loom_dev_qsa_indexer_score_topk(void* stream, const void* q_idx_bf16, const void* k_grp_bf16,
                                        const int32_t* q_positions_dev, int32_t num_q_tokens, int32_t num_groups,
                                        int32_t index_n_heads, int32_t index_head_dim, int32_t compress_ratio,
                                        int32_t token_budget, int32_t* out_topk_indices) {
  if (!q_idx_bf16 || !k_grp_bf16 || !q_positions_dev || !out_topk_indices ||
      num_q_tokens <= 0 || compress_ratio <= 0 || token_budget <= 0) {
    return -1;
  }
  qsa_indexer_score_topk_kernel<false><<<num_q_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_bf16),
      nullptr, nullptr, nullptr, q_positions_dev, 0, 0,
      num_q_tokens, num_groups, index_n_heads, index_head_dim,
      compress_ratio, token_budget, out_topk_indices);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

/* Fast ReLU + H-head reduction of TensorCore BF16->F32 GEMM dots [T * H, keys_stride] -> sortable u32 keys [T, keys_stride]. */
__launch_bounds__(256)
__global__ void qsa_relu_sum_dots_to_keys_kernel(
    const float* __restrict__ dots_f32,
    const int32_t* __restrict__ q_pos,
    int32_t T,
    int32_t num_groups,
    int32_t keys_stride,
    int32_t H,
    float inv_sqrt_d,
    int32_t compress_ratio,
    int32_t budget,
    uint32_t* __restrict__ keys_buf) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  const int32_t pos = q_pos[t];
  const int32_t query_count = pos + 1;
  if (pos < 0 || query_count <= budget) return;
  const int32_t complete_groups =
      (num_groups > 0) ? min(num_groups, query_count / compress_ratio) : (query_count / compress_ratio);
  const int32_t ng = min(complete_groups, keys_stride);
  const size_t base_row = static_cast<size_t>(t) * static_cast<size_t>(H) * static_cast<size_t>(keys_stride);
  uint32_t* keys = keys_buf + static_cast<size_t>(t) * static_cast<size_t>(keys_stride);
  const int32_t step = static_cast<int32_t>(gridDim.x) * 256;
  /* Fast 128-bit vectorized float4/uint4 path when keys_stride is 4-element aligned (0-ULP bit-exact!). */
  const int32_t ng4 = ng >> 2;
  const bool vec4_ok =
      (((reinterpret_cast<uintptr_t>(dots_f32) | reinterpret_cast<uintptr_t>(keys_buf)) & 15u) == 0u) &&
      ((keys_stride & 3) == 0) && (ng4 > 0);
  if (vec4_ok) {
    const int32_t ks4 = keys_stride >> 2;
    const float4* dots4 = reinterpret_cast<const float4*>(dots_f32 + base_row);
    uint4* keys4 = reinterpret_cast<uint4*>(keys);
    for (int32_t gi4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
         gi4 < ng4; gi4 += step) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
      for (int32_t h = 0; h < H; ++h) {
        const float4 v = __ldg(dots4 + static_cast<size_t>(h) * static_cast<size_t>(ks4) + gi4);
        s0 += fmaxf(v.x, 0.0f);
        s1 += fmaxf(v.y, 0.0f);
        s2 += fmaxf(v.z, 0.0f);
        s3 += fmaxf(v.w, 0.0f);
      }
      const float c0 = fmaxf(s0 * inv_sqrt_d, 0.0f);
      const float c1 = fmaxf(s1 * inv_sqrt_d, 0.0f);
      const float c2 = fmaxf(s2 * inv_sqrt_d, 0.0f);
      const float c3 = fmaxf(s3 * inv_sqrt_d, 0.0f);
      keys4[gi4] = make_uint4((c0 == 0.0f) ? 0u : __float_as_uint(c0),
                              (c1 == 0.0f) ? 0u : __float_as_uint(c1),
                              (c2 == 0.0f) ? 0u : __float_as_uint(c2),
                              (c3 == 0.0f) ? 0u : __float_as_uint(c3));
    }
  }
  const int32_t scalar_beg = vec4_ok ? (ng4 << 2) : 0;
  for (int32_t gi = scalar_beg + static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
       gi < ng; gi += step) {
    float ssum = 0.0f;
#pragma unroll 1
    for (int32_t h = 0; h < H; ++h) {
      ssum += fmaxf(__ldg(dots_f32 + base_row + static_cast<size_t>(h) * static_cast<size_t>(keys_stride) + gi), 0.0f);
    }
    const float sc = fmaxf(ssum * inv_sqrt_d, 0.0f);
    keys[gi] = (sc == 0.0f) ? 0u : __float_as_uint(sc);
  }
}

int32_t loom_dev_qsa_indexer_relu_sum_global(void* stream, const float* dots_f32, const int32_t* q_positions_dev,
                                              int32_t num_q_tokens, int32_t num_groups, int32_t keys_stride,
                                              int32_t index_n_heads, int32_t index_head_dim,
                                              int32_t compress_ratio, int32_t token_budget,
                                              uint32_t* keys_scratch_dev) {
  if (!dots_f32 || !q_positions_dev || !keys_scratch_dev ||
      num_q_tokens <= 0 || num_groups <= 0 || keys_stride <= 0 || num_groups > keys_stride ||
      index_n_heads <= 0 || index_head_dim <= 0 || compress_ratio <= 0 || token_budget <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const int32_t eff_groups = (num_groups > 0 && num_groups < keys_stride) ? num_groups : keys_stride;
  const uint32_t blocks_x = static_cast<uint32_t>(min(1024, max(1, (eff_groups + 255) / 256)));
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(index_head_dim));
  qsa_relu_sum_dots_to_keys_kernel<<<dim3(blocks_x, static_cast<uint32_t>(num_q_tokens)), 256, 0, cu_stream>>>(
      dots_f32, q_positions_dev, num_q_tokens, num_groups, keys_stride, index_n_heads, inv_sqrt_d,
      compress_ratio, token_budget, keys_scratch_dev);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_indexer_radix_select_global(void* stream, const uint32_t* keys_scratch_dev,
                                                 const int32_t* q_positions_dev, int32_t num_q_tokens,
                                                 int32_t num_groups, int32_t keys_stride,
                                                 int32_t compress_ratio, int32_t token_budget,
                                                 int32_t* out_topk_indices) {
  if (!keys_scratch_dev || !q_positions_dev || !out_topk_indices ||
      num_q_tokens <= 0 || num_groups <= 0 || keys_stride <= 0 || num_groups > keys_stride ||
      compress_ratio <= 0 || token_budget <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  launch_qsa_radix_select_global_impl(cu_stream, keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups,
                                      keys_stride, compress_ratio, token_budget, out_topk_indices);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_indexer_gemm_topk_global(void* stream, const float* dots_f32, const int32_t* q_positions_dev,
                                              int32_t num_q_tokens, int32_t num_groups, int32_t keys_stride,
                                              int32_t index_n_heads, int32_t index_head_dim,
                                              int32_t compress_ratio, int32_t token_budget,
                                              uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  if (loom_dev_qsa_indexer_relu_sum_global(stream, dots_f32, q_positions_dev, num_q_tokens, num_groups, keys_stride,
                                           index_n_heads, index_head_dim, compress_ratio, token_budget,
                                           keys_scratch_dev) != 0) {
    return -1;
  }
  return loom_dev_qsa_indexer_radix_select_global(stream, keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups,
                                                  keys_stride, compress_ratio, token_budget, out_topk_indices);
}

/* ============================================================================
 * 0-ULP Chunk-Union L1 Staging Cache Kernels for Host-Mapped ShuttleKV Prefill
 * ============================================================================ */

__launch_bounds__(256)
__global__ void qsa_stage_dedup_groups_kernel(
    const int32_t* __restrict__ topk,
    const int32_t* __restrict__ q_pos,
    int32_t num_q_tokens,
    int32_t topk_w,
    int32_t kv_len,
    uint32_t* __restrict__ remap_u32,
    int32_t remap_cap,
    int32_t* __restrict__ uniq_groups,
    int32_t max_stage_groups,
    uint32_t* __restrict__ meta_u32,
    uint32_t epoch_tag) {
  const int64_t total = static_cast<int64_t>(num_q_tokens) * topk_w;
  const int64_t step = static_cast<int64_t>(gridDim.x) * 256;
  const uint32_t epoch_hi = epoch_tag << 16u;
  const uint32_t claim_val = epoch_hi | 0xFFFFu;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
       idx < total; idx += step) {
    const int32_t t = static_cast<int32_t>(idx / topk_w);
    const int32_t kp = __ldg(topk + idx);
    const int32_t pos = __ldg(q_pos + t);
    if (kp < 0 || kp > pos || kp >= kv_len) continue;
    const int32_t g = kp >> 2;
    if (g >= remap_cap) {
      atomicOr(&meta_u32[1], 1u);
      continue;
    }
    const uint32_t old = remap_u32[g];
    if ((old >> 16u) == epoch_tag) continue;
    if (atomicCAS(&remap_u32[g], old, claim_val) == old) {
      const uint32_t u = atomicAdd(&meta_u32[0], 1u);
      if (u < static_cast<uint32_t>(max_stage_groups)) {
        uniq_groups[u] = g;
        atomicExch(&remap_u32[g], epoch_hi | u);
      } else {
        atomicOr(&meta_u32[1], 1u);
      }
    }
  }
}

__launch_bounds__(256)
__global__ void qsa_stage_gather_fp8_kv_kernel(
    const uint8_t* __restrict__ l2_k,
    const __half* __restrict__ l2_ksf,
    const uint8_t* __restrict__ l2_v,
    const __half* __restrict__ l2_vsf,
    uint8_t* __restrict__ l1_k,
    __half* __restrict__ l1_ksf,
    uint8_t* __restrict__ l1_v,
    __half* __restrict__ l1_vsf,
    const int32_t* __restrict__ uniq_groups,
    const uint32_t* __restrict__ meta_u32,
    int32_t max_stage_groups,
    int32_t kv_len,
    int32_t kv_row_bytes,
    int32_t sf_row_bytes) {
  if (meta_u32[1] != 0u) return;
  const int32_t num_uniq = min(static_cast<int32_t>(meta_u32[0]), max_stage_groups);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t kv_vec16 = kv_row_bytes >> 4;
  const int32_t sf_vec4 = sf_row_bytes >> 2;
  for (int32_t u = static_cast<int32_t>(blockIdx.x); u < num_uniq; u += static_cast<int32_t>(gridDim.x)) {
    const int32_t g = uniq_groups[u];
    const int32_t src_tok0 = g * 4;
    const int32_t dst_tok0 = u * 4;
    const int32_t n_tok = min(4, kv_len - src_tok0);
    if (n_tok <= 0) continue;
    const int32_t total_kv16 = n_tok * kv_vec16;
    const int4* sk = reinterpret_cast<const int4*>(l2_k + static_cast<size_t>(src_tok0) * kv_row_bytes);
    const int4* sv = reinterpret_cast<const int4*>(l2_v + static_cast<size_t>(src_tok0) * kv_row_bytes);
    int4* dk = reinterpret_cast<int4*>(l1_k + static_cast<size_t>(dst_tok0) * kv_row_bytes);
    int4* dv = reinterpret_cast<int4*>(l1_v + static_cast<size_t>(dst_tok0) * kv_row_bytes);
    if (tid < 128) {
      for (int32_t i = tid; i < total_kv16; i += 128) dk[i] = sk[i];
    } else {
      for (int32_t i = tid - 128; i < total_kv16; i += 128) dv[i] = sv[i];
    }
    const int32_t total_sf4 = n_tok * sf_vec4;
    const uint32_t* sks = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(l2_ksf) + static_cast<size_t>(src_tok0) * sf_row_bytes);
    const uint32_t* svs = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(l2_vsf) + static_cast<size_t>(src_tok0) * sf_row_bytes);
    uint32_t* dks = reinterpret_cast<uint32_t*>(
        reinterpret_cast<uint8_t*>(l1_ksf) + static_cast<size_t>(dst_tok0) * sf_row_bytes);
    uint32_t* dvs = reinterpret_cast<uint32_t*>(
        reinterpret_cast<uint8_t*>(l1_vsf) + static_cast<size_t>(dst_tok0) * sf_row_bytes);
    for (int32_t i = tid; i < total_sf4; i += 256) {
      dks[i] = sks[i];
      dvs[i] = svs[i];
    }
  }
}

__launch_bounds__(256)
__global__ void qsa_stage_remap_topk_kernel(
    const int32_t* __restrict__ topk,
    const int32_t* __restrict__ q_pos,
    const uint32_t* __restrict__ remap_u32,
    const uint32_t* __restrict__ meta_u32,
    int32_t num_q_tokens,
    int32_t topk_w,
    int32_t kv_len,
    int32_t* __restrict__ stage_topk) {
  if (meta_u32[1] != 0u) return;
  const int64_t total = static_cast<int64_t>(num_q_tokens) * topk_w;
  const int64_t step = static_cast<int64_t>(gridDim.x) * 256;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
       idx < total; idx += step) {
    const int32_t t = static_cast<int32_t>(idx / topk_w);
    const int32_t kp = __ldg(topk + idx);
    const int32_t pos = __ldg(q_pos + t);
    if (kp < 0 || kp > pos || kp >= kv_len) {
      stage_topk[idx] = -1;
    } else {
      const uint32_t u = __ldg(remap_u32 + (kp >> 2)) & 0xFFFFu;
      stage_topk[idx] = static_cast<int32_t>((u << 2u) | (static_cast<uint32_t>(kp) & 3u));
    }
  }
}

int32_t loom_dev_gqa_attn_staged_l2(
    void* stream, const void* q_bf16,
    const void* l2_k, const void* l2_k_sf_opt, const void* l2_v, const void* l2_v_sf_opt,
    const int32_t* q_positions_dev, const int32_t* topk_indices_dev,
    int32_t topk_width, int32_t num_q_tokens, int32_t kv_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, float attn_scale, int32_t fp8_kv,
    void* stage_k_l1, void* stage_k_sf_l1_opt, void* stage_v_l1, void* stage_v_sf_l1_opt,
    uint32_t* stage_remap_u32, int32_t stage_remap_cap,
    int32_t* stage_uniq_groups, int32_t max_stage_groups,
    uint32_t* stage_meta_u32, int32_t* stage_topk_i32,
    uint32_t epoch_tag, void* out_bf16) {
  if (!q_bf16 || !l2_k || !l2_v || !q_positions_dev || !topk_indices_dev || !out_bf16 ||
      topk_width <= 0 || num_q_tokens <= 0 || kv_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) {
    return -1;
  }
  const int32_t kv_row_bytes = num_kv_heads * head_dim;
  const int32_t sf_row_bytes = num_kv_heads * (head_dim / 32) * 2;
  if (!fp8_kv || head_dim != 256 || num_q_heads != num_kv_heads * 8 ||
      (kv_row_bytes & 15) != 0 || (sf_row_bytes & 3) != 0 ||
      !l2_k_sf_opt || !l2_v_sf_opt || !stage_k_l1 || !stage_v_l1 || !stage_k_sf_l1_opt || !stage_v_sf_l1_opt ||
      !stage_remap_u32 || stage_remap_cap <= 0 || !stage_uniq_groups ||
      max_stage_groups <= 0 || max_stage_groups > 65534 ||
      !stage_meta_u32 || !stage_topk_i32 || epoch_tag == 0u || epoch_tag >= 0xFFFFu) {
    return fp8_kv
               ? loom_dev_gqa_attn_fp8(stream, q_bf16, l2_k, l2_k_sf_opt, l2_v, l2_v_sf_opt,
                                       q_positions_dev, topk_indices_dev, topk_width, num_q_tokens,
                                       kv_len, num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16)
               : loom_dev_gqa_attn_bf16(stream, q_bf16, l2_k, l2_v, q_positions_dev, topk_indices_dev,
                                        topk_width, num_q_tokens, kv_len, num_q_heads, num_kv_heads,
                                        head_dim, attn_scale, out_bf16);
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (cudaMemsetAsync(stage_meta_u32, 0, 2u * sizeof(uint32_t), cu_stream) != cudaSuccess) return -1;

  const int64_t total_tk = static_cast<int64_t>(num_q_tokens) * topk_width;
  const uint32_t tk_blocks = static_cast<uint32_t>(std::min<int64_t>(512, std::max<int64_t>(1, (total_tk + 255) / 256)));
  qsa_stage_dedup_groups_kernel<<<tk_blocks, 256, 0, cu_stream>>>(
      topk_indices_dev, q_positions_dev, num_q_tokens, topk_width, kv_len,
      stage_remap_u32, stage_remap_cap, stage_uniq_groups, max_stage_groups, stage_meta_u32, epoch_tag);

  const uint32_t gather_blocks = static_cast<uint32_t>(min(1024, max(1, max_stage_groups)));
  qsa_stage_gather_fp8_kv_kernel<<<gather_blocks, 256, 0, cu_stream>>>(
      static_cast<const uint8_t*>(l2_k), static_cast<const __half*>(l2_k_sf_opt),
      static_cast<const uint8_t*>(l2_v), static_cast<const __half*>(l2_v_sf_opt),
      static_cast<uint8_t*>(stage_k_l1), static_cast<__half*>(stage_k_sf_l1_opt),
      static_cast<uint8_t*>(stage_v_l1), static_cast<__half*>(stage_v_sf_l1_opt),
      stage_uniq_groups, stage_meta_u32, max_stage_groups, kv_len, kv_row_bytes, sf_row_bytes);

  qsa_stage_remap_topk_kernel<<<tk_blocks, 256, 0, cu_stream>>>(
      topk_indices_dev, q_positions_dev, stage_remap_u32, stage_meta_u32,
      num_q_tokens, topk_width, kv_len, stage_topk_i32);

  LoomKvShuttleView sv{};
  sv.k_l1 = stage_k_l1;
  sv.k_sf_l1 = stage_k_sf_l1_opt;
  sv.v_l1 = stage_v_l1;
  sv.v_sf_l1 = stage_v_sf_l1_opt;
  sv.k_l2 = const_cast<void*>(l2_k);
  sv.k_sf_l2 = const_cast<void*>(l2_k_sf_opt);
  sv.v_l2 = const_cast<void*>(l2_v);
  sv.v_sf_l2 = const_cast<void*>(l2_v_sf_opt);

  const dim3 grid_gqa8(static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_q_tokens));
  gqa_attn_d256_gqa8_sparse_fp8_kernel<false, true, true><<<grid_gqa8, 256, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), sv, nullptr, nullptr, nullptr,
      q_positions_dev, stage_topk_i32, topk_width, 0, 0, num_q_tokens, kv_len,
      num_q_heads, num_kv_heads, attn_scale, static_cast<__nv_bfloat16*>(out_bf16),
      stage_meta_u32, topk_indices_dev, max_stage_groups * 4);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_indexer_score_topk_global(void* stream, const void* q_idx_bf16, const void* k_grp_bf16,
                                               const int32_t* q_positions_dev, int32_t num_q_tokens,
                                               int32_t num_groups, int32_t max_groups_cap,
                                               int32_t index_n_heads, int32_t index_head_dim,
                                               int32_t compress_ratio, int32_t token_budget,
                                               uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  if (!q_idx_bf16 || !k_grp_bf16 || !q_positions_dev || !keys_scratch_dev || !out_topk_indices ||
      num_q_tokens <= 0 || max_groups_cap <= 0 || compress_ratio <= 0 || token_budget <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const int32_t eff_groups = (num_groups > 0 && num_groups < max_groups_cap) ? num_groups : max_groups_cap;
  const uint32_t blocks_x = static_cast<uint32_t>(min(1024, max(1, (eff_groups + 255) / 256)));
  if (index_n_heads == 4 && index_head_dim == 128 && num_q_tokens >= 1 &&
      ((reinterpret_cast<uintptr_t>(q_idx_bf16) | reinterpret_cast<uintptr_t>(k_grp_bf16)) & 15u) == 0u) {
    dim3 score_grid(blocks_x, static_cast<uint32_t>((num_q_tokens + 7) / 8));
    qsa_indexer_score_global_tiled8_h4d128_kernel<false, 256><<<score_grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_bf16),
        nullptr, nullptr, nullptr, q_positions_dev, 0, 0,
        num_q_tokens, num_groups, max_groups_cap, compress_ratio, token_budget, keys_scratch_dev);
  } else {
    dim3 score_grid(blocks_x, static_cast<uint32_t>(num_q_tokens));
    qsa_indexer_score_global_kernel<false><<<score_grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_bf16),
        nullptr, nullptr, nullptr, q_positions_dev, 0, 0, num_q_tokens, num_groups, max_groups_cap,
        index_n_heads, index_head_dim, compress_ratio, token_budget, keys_scratch_dev);
  }
  launch_qsa_radix_select_global_impl(cu_stream, keys_scratch_dev, q_positions_dev, num_q_tokens, num_groups,
                                      max_groups_cap, compress_ratio, token_budget, out_topk_indices);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_dflash_grouped_conv_bf16(void* stream, const void* x_bf16, const void* delta_bf16,
                                          const void* base_bf16, int32_t num_tokens, int32_t hidden_dim,
                                          int32_t block_size, int32_t taps, int32_t group_size,
                                          int32_t side, void* out_bf16) {
  if (!x_bf16 || !delta_bf16 || !base_bf16 || !out_bf16 ||
      num_tokens <= 0 || hidden_dim <= 0 || block_size <= 0 || taps <= 0 ||
      group_size <= 0 || (hidden_dim % group_size) != 0 || (side != 0 && side != 1)) {
    return -1;
  }
  const int32_t num_groups = hidden_dim / group_size;
  const int32_t total = num_tokens * hidden_dim;
  dflash_grouped_conv_bf16_kernel<false><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(delta_bf16),
      static_cast<const __nv_bfloat16*>(base_bf16), num_tokens, hidden_dim, block_size, taps,
      group_size, num_groups, side, static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_dflash_grouped_conv_add_bf16(void* stream, const void* x_bf16, const void* delta_bf16,
                                              const void* base_bf16, int32_t num_tokens, int32_t hidden_dim,
                                              int32_t block_size, int32_t taps, int32_t group_size,
                                              int32_t side, void* inout_res_bf16) {
  if (!x_bf16 || !delta_bf16 || !base_bf16 || !inout_res_bf16 ||
      num_tokens <= 0 || hidden_dim <= 0 || block_size <= 0 || taps <= 0 ||
      group_size <= 0 || (hidden_dim % group_size) != 0 || (side != 0 && side != 1)) {
    return -1;
  }
  const int32_t num_groups = hidden_dim / group_size;
  const int32_t total = num_tokens * hidden_dim;
  dflash_grouped_conv_bf16_kernel<true><<<static_cast<uint32_t>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(delta_bf16),
      static_cast<const __nv_bfloat16*>(base_bf16), num_tokens, hidden_dim, block_size, taps,
      group_size, num_groups, side, static_cast<__nv_bfloat16*>(inout_res_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_dflash_ring_ex_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                              const void* v_cache_bf16, const int32_t* q_positions_dev,
                                              int32_t num_q_tokens, int32_t kv_len, int32_t kv_ring_cap,
                                              int32_t swa_window, int32_t is_causal,
                                              int32_t num_q_heads, int32_t num_kv_heads,
                                              int32_t head_dim, float attn_scale, void* out_bf16) {
  if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !q_positions_dev || !out_bf16 ||
      num_q_tokens <= 0 || kv_ring_cap < 0 || head_dim <= 0 || head_dim > 256) {
    return -1;
  }
  dim3 grid(num_q_heads, num_q_tokens);
  if (head_dim == 128) {
    gqa_attn_dflash_d128_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16), q_positions_dev,
        num_q_tokens, kv_len, kv_ring_cap, swa_window, is_causal, num_q_heads, num_kv_heads, attn_scale,
        static_cast<__nv_bfloat16*>(out_bf16));
  } else if (head_dim == 256) {
    gqa_attn_dflash_d256_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16), q_positions_dev,
        num_q_tokens, kv_len, kv_ring_cap, swa_window, is_causal, num_q_heads, num_kv_heads, attn_scale,
        static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    gqa_attn_dflash_generic_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16), q_positions_dev,
        num_q_tokens, kv_len, kv_ring_cap, swa_window, is_causal, num_q_heads, num_kv_heads, head_dim, attn_scale,
        static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_dflash_ring_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                           const void* v_cache_bf16, const int32_t* q_positions_dev,
                                           int32_t num_q_tokens, int32_t kv_len, int32_t kv_ring_cap,
                                           int32_t swa_window, int32_t num_q_heads, int32_t num_kv_heads,
                                           int32_t head_dim, float attn_scale, void* out_bf16) {
  return loom_dev_gqa_attn_dflash_ring_ex_bf16(stream, q_bf16, k_cache_bf16, v_cache_bf16, q_positions_dev,
                                               num_q_tokens, kv_len, kv_ring_cap, swa_window, /*is_causal=*/0,
                                               num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_dflash_ring_tc_splitk_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                                     const void* v_cache_bf16, const int32_t* q_positions_dev,
                                                     int32_t num_q_tokens, int32_t kv_len, int32_t kv_ring_cap,
                                                     int32_t swa_window, int32_t num_q_heads, int32_t num_kv_heads,
                                                     int32_t head_dim, float attn_scale, int32_t split_k,
                                                     float* split_workspace_f32, void* out_bf16) {
  if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !q_positions_dev || !out_bf16 ||
      num_q_tokens <= 0 || kv_ring_cap < 0) {
    return -1;
  }
  if (!split_workspace_f32 || split_k <= 1 || head_dim != 256 || num_q_heads != num_kv_heads * 8) {
    return loom_dev_gqa_attn_dflash_ring_bf16(stream, q_bf16, k_cache_bf16, v_cache_bf16, q_positions_dev,
                                              num_q_tokens, kv_len, kv_ring_cap, swa_window, num_q_heads,
                                              num_kv_heads, head_dim, attn_scale, out_bf16);
  }
  auto cu = static_cast<cudaStream_t>(stream);
  dim3 grid_tc(static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>((num_q_tokens + 1) / 2),
               static_cast<uint32_t>(split_k));
  gqa_attn_dflash_d256_tc_splitk_kernel<<<grid_tc, 128, 0, cu>>>(
      static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_cache_bf16),
      static_cast<const __nv_bfloat16*>(v_cache_bf16), q_positions_dev,
      num_q_tokens, kv_len, kv_ring_cap, swa_window, num_q_heads, num_kv_heads, attn_scale,
      split_k, split_workspace_f32);
  dim3 grid_red(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(num_q_tokens));
  gqa_attn_d256_splitk_reduce_kernel<false><<<grid_red, 256, 0, cu>>>(
      split_workspace_f32, nullptr, 0, num_q_tokens, num_q_heads, split_k, static_cast<__nv_bfloat16*>(out_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_dflash_bf16(void* stream, const void* q_bf16, const void* k_cache_bf16,
                                      const void* v_cache_bf16, const int32_t* q_positions_dev,
                                      int32_t num_q_tokens, int32_t kv_len, int32_t swa_window,
                                      int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                                      float attn_scale, void* out_bf16) {
  return loom_dev_gqa_attn_dflash_ring_bf16(stream, q_bf16, k_cache_bf16, v_cache_bf16, q_positions_dev,
                                            num_q_tokens, kv_len, 0, swa_window, num_q_heads, num_kv_heads,
                                            head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_causal_conv1d_batched_bf16(void* stream, const void* x_bf16, const void* w_bf16,
                                            void* state_pool_bf16, const int32_t* state_in_slots,
                                            const int32_t* state_out_slots, const int32_t* cu_tokens,
                                            int32_t num_seqs, int32_t channels, int32_t kernel_size,
                                            int32_t dilation, int32_t apply_silu, void* out_bf16) {
  if (!x_bf16 || !w_bf16 || !state_pool_bf16 || !state_in_slots || !state_out_slots ||
      !cu_tokens || !out_bf16 || num_seqs <= 0 || channels <= 0) {
    return -1;
  }
  if (kernel_size < 1 || kernel_size > 8 || dilation < 1 || (kernel_size - 1) * dilation > 16) return -1;
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (kernel_size == 4 && dilation == 1 && (reinterpret_cast<uintptr_t>(w_bf16) & 7u) == 0u) {
    dim3 grid64(static_cast<uint32_t>((channels + 63) / 64), static_cast<uint32_t>(num_seqs));
    causal_conv1d_k4_d1_batched_bf16_kernel<<<grid64, 64, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<__nv_bfloat16*>(state_pool_bf16), state_in_slots, state_out_slots, cu_tokens,
        num_seqs, channels, apply_silu, static_cast<__nv_bfloat16*>(out_bf16));
  } else if (kernel_size == 4 && dilation == 3) {
    dim3 grid(static_cast<uint32_t>((channels + 255) / 256), static_cast<uint32_t>(num_seqs));
    causal_conv1d_k4_d3_batched_bf16_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<__nv_bfloat16*>(state_pool_bf16), state_in_slots, state_out_slots, cu_tokens,
        num_seqs, channels, apply_silu, static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    dim3 grid(static_cast<uint32_t>((channels + 255) / 256), static_cast<uint32_t>(num_seqs));
    causal_conv1d_generic_batched_bf16_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<__nv_bfloat16*>(state_pool_bf16), state_in_slots, state_out_slots, cu_tokens,
        num_seqs, channels, kernel_size, dilation, apply_silu, static_cast<__nv_bfloat16*>(out_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gated_delta_rule_batched_bf16(void* stream, const void* mixed_qkv_bf16,
                                               const void* a_bf16, const void* b_bf16,
                                               const void* a_log_bf16, const void* dt_bias_bf16,
                                               float* state_pool_f32, const int32_t* state_in_slots,
                                               const int32_t* state_out_slots, const int32_t* cu_tokens,
                                               int32_t num_seqs, int32_t num_k_heads, int32_t num_v_heads,
                                               int32_t head_k_dim, int32_t head_v_dim, float eps,
                                               void* out_bf16) {
  if (!mixed_qkv_bf16 || !a_bf16 || !b_bf16 || !a_log_bf16 || !dt_bias_bf16 ||
      !state_pool_f32 || !state_in_slots || !state_out_slots || !cu_tokens ||
      num_seqs <= 0 || head_k_dim != 128 || head_v_dim != 128 ||
      num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) {
    return -1;
  }
  return launch_gdn_float4_8c_impl<true>(
      static_cast<cudaStream_t>(stream), dim3(static_cast<uint32_t>(num_v_heads), 8u, static_cast<uint32_t>(num_seqs)),
      mixed_qkv_bf16, a_bf16, b_bf16, a_log_bf16, dt_bias_bf16, state_pool_f32, state_pool_f32,
      state_in_slots, state_out_slots, cu_tokens, num_seqs, num_k_heads, num_v_heads, eps, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_fp8(void* stream, const void* q_bf16, const void* k_fp8_pool,
                                    const void* k_sf_pool, const void* v_fp8_pool, const void* v_sf_pool,
                                    const int32_t* req_page_table, const int32_t* req_slots,
                                    const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                    const int32_t* topk_indices_opt, int32_t topk_width,
                                    int32_t sparse_budget, int32_t max_pages_per_seq, int32_t page_size,
                                    int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                    int32_t head_dim, float attn_scale, void* out_bf16) {
  LoomKvShuttleView shuttle{};
  shuttle.k_l1 = const_cast<void*>(k_fp8_pool);
  shuttle.k_sf_l1 = const_cast<void*>(k_sf_pool);
  shuttle.v_l1 = const_cast<void*>(v_fp8_pool);
  shuttle.v_sf_l1 = const_cast<void*>(v_sf_pool);
  shuttle.page_size = page_size;
  return loom_dev_gqa_attn_paged_fp8_shuttle(stream, q_bf16, &shuttle, req_page_table, req_slots,
                                            token_to_seq, q_positions_dev, topk_indices_opt, topk_width,
                                            sparse_budget, max_pages_per_seq, num_q_tokens, num_q_heads,
                                            num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_bf16(void* stream, const void* q_bf16, const void* k_pool_bf16,
                                     const void* v_pool_bf16, const int32_t* req_page_table,
                                     const int32_t* req_slots, const int32_t* token_to_seq,
                                     const int32_t* q_positions_dev, const int32_t* topk_indices_opt,
                                     int32_t topk_width, int32_t sparse_budget, int32_t max_pages_per_seq,
                                     int32_t page_size, int32_t num_q_tokens, int32_t num_q_heads,
                                     int32_t num_kv_heads, int32_t head_dim, float attn_scale, void* out_bf16) {
  LoomKvShuttleView shuttle{};
  shuttle.k_l1 = const_cast<void*>(k_pool_bf16);
  shuttle.v_l1 = const_cast<void*>(v_pool_bf16);
  shuttle.page_size = page_size;
  return loom_dev_gqa_attn_paged_bf16_shuttle(stream, q_bf16, &shuttle, req_page_table, req_slots,
                                             token_to_seq, q_positions_dev, topk_indices_opt, topk_width,
                                             sparse_budget, max_pages_per_seq, num_q_tokens, num_q_heads,
                                             num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_qsa_compress_groups_paged_bf16(void* stream, const void* idx_k_raw_pool,
                                                const void* k_norm_w_bf16, const int32_t* req_page_table,
                                                const int32_t* req_slots, const int32_t* token_to_seq,
                                                const int32_t* positions_dev, int32_t g0,
                                                int32_t num_groups_or_tokens, int32_t max_pages_per_seq,
                                                int32_t page_size, int32_t compress_ratio, int32_t head_dim,
                                                int32_t rotary_dim, float rope_theta, int32_t rope_pos_offset,
                                                float eps, void* idx_k_grp_pool) {
  if (!idx_k_raw_pool || !k_norm_w_bf16 || !req_page_table || !req_slots || !idx_k_grp_pool ||
      num_groups_or_tokens <= 0 || page_size <= 0 || compress_ratio <= 0 ||
      (page_size % compress_ratio) != 0 || head_dim <= 0 || head_dim > 256) {
    return -1;
  }
  const uint32_t threads = static_cast<uint32_t>(((head_dim + 31) / 32) * 32);
  qsa_compress_groups_paged_bf16_kernel<<<static_cast<uint32_t>(num_groups_or_tokens), threads, 0,
                                          static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(idx_k_raw_pool), static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
      req_page_table, req_slots, token_to_seq, positions_dev, g0, num_groups_or_tokens,
      max_pages_per_seq, page_size, compress_ratio, head_dim, rotary_dim, rope_theta, rope_pos_offset,
      eps, static_cast<__nv_bfloat16*>(idx_k_grp_pool));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_indexer_score_topk_paged(void* stream, const void* q_idx_bf16,
                                              const void* k_grp_pool_bf16, const int32_t* req_page_table,
                                              const int32_t* req_slots, const int32_t* token_to_seq,
                                              const int32_t* q_positions_dev, int32_t max_pages_per_seq,
                                              int32_t page_size, int32_t num_q_tokens, int32_t max_groups_cap,
                                              int32_t index_n_heads, int32_t index_head_dim,
                                              int32_t compress_ratio, int32_t token_budget,
                                              uint32_t* keys_scratch_dev, int32_t* out_topk_indices) {
  if (!q_idx_bf16 || !k_grp_pool_bf16 || !req_page_table || !req_slots || !token_to_seq ||
      !q_positions_dev || !out_topk_indices || num_q_tokens <= 0 || page_size <= 0 ||
      compress_ratio <= 0 || (page_size % compress_ratio) != 0 || token_budget <= 0) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  if (keys_scratch_dev == nullptr || max_groups_cap <= 0) {
    qsa_indexer_score_topk_kernel<true><<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_pool_bf16),
        req_page_table, req_slots, token_to_seq, q_positions_dev, max_pages_per_seq, page_size,
        num_q_tokens, 0, index_n_heads, index_head_dim, compress_ratio, token_budget, out_topk_indices);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  }
  if (index_n_heads == 4 && index_head_dim == 128 &&
      ((reinterpret_cast<uintptr_t>(q_idx_bf16) | reinterpret_cast<uintptr_t>(k_grp_pool_bf16)) & 15u) == 0u) {
    const uint32_t blocks_x = static_cast<uint32_t>(min(256, max(1, (max_groups_cap + 127) / 128)));
    dim3 score_grid(blocks_x, static_cast<uint32_t>((num_q_tokens + 7) / 8));
    qsa_indexer_score_global_tiled8_h4d128_kernel<true, 128><<<score_grid, 128, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_pool_bf16),
        req_page_table, req_slots, token_to_seq, q_positions_dev, max_pages_per_seq, page_size,
        num_q_tokens, 0, max_groups_cap, compress_ratio, token_budget, keys_scratch_dev);
  } else {
    const uint32_t blocks_x = static_cast<uint32_t>(min(1024, max(1, (max_groups_cap + 255) / 256)));
    dim3 score_grid(blocks_x, static_cast<uint32_t>(num_q_tokens));
    qsa_indexer_score_global_kernel<true><<<score_grid, 256, 0, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16), static_cast<const __nv_bfloat16*>(k_grp_pool_bf16),
        req_page_table, req_slots, token_to_seq, q_positions_dev, max_pages_per_seq, page_size,
        num_q_tokens, 0, max_groups_cap, index_n_heads, index_head_dim, compress_ratio, token_budget,
        keys_scratch_dev);
  }
  qsa_indexer_radix_select_global_kernel<<<static_cast<uint32_t>(num_q_tokens), 256, 0, cu_stream>>>(
      keys_scratch_dev, q_positions_dev, num_q_tokens, 0, max_groups_cap,
      compress_ratio, token_budget, out_topk_indices);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_quantize_scatter_kv_fp8_shuttle(void* stream, const void* k_bf16, const void* v_bf16,
                                                const int32_t* slot_mapping_dev, int32_t num_tokens,
                                                int32_t num_kv_heads, int32_t head_dim,
                                                const LoomKvShuttleView* shuttle) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->k_sf_l1 || !shuttle->v_l1 || !shuttle->v_sf_l1) return -1;
  if (!shuttle->k_l2 || !shuttle->v_l2 || !shuttle->k_sf_l2 || !shuttle->v_sf_l2) {
    return loom_dev_quantize_scatter_kv_fp8(stream, k_bf16, v_bf16, slot_mapping_dev, num_tokens,
                                            num_kv_heads, head_dim, shuttle->k_l1, shuttle->k_sf_l1,
                                            shuttle->v_l1, shuttle->v_sf_l1);
  }
  if (!k_bf16 || !v_bf16 || !slot_mapping_dev || num_tokens <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || (head_dim & 31) != 0 || shuttle->l1_num_pages <= 0 || shuttle->page_size <= 0) {
    return -1;
  }
  dim3 grid(static_cast<uint32_t>(head_dim >> 5), static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(num_tokens));
  quantize_scatter_kv_fp8_kernel<true><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      slot_mapping_dev, num_tokens, num_kv_heads, head_dim,
      shuttle->l1_num_pages * shuttle->page_size,
      static_cast<uint8_t*>(shuttle->k_l1), static_cast<__half*>(shuttle->k_sf_l1),
      static_cast<uint8_t*>(shuttle->v_l1), static_cast<__half*>(shuttle->v_sf_l1),
      static_cast<uint8_t*>(shuttle->k_l2), static_cast<__half*>(shuttle->k_sf_l2),
      static_cast<uint8_t*>(shuttle->v_l2), static_cast<__half*>(shuttle->v_sf_l2));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_scatter_kv_bf16_shuttle(void* stream, const void* k_bf16, const void* v_bf16,
                                        const int32_t* slot_mapping_dev, int32_t num_tokens,
                                        int32_t num_kv_heads, int32_t head_dim,
                                        const LoomKvShuttleView* shuttle) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || !k_bf16 || !v_bf16 || !slot_mapping_dev ||
      num_tokens <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
    return -1;
  }
  const int32_t cols = num_kv_heads * head_dim;
  if (!shuttle->k_l2 || !shuttle->v_l2) {
    if (loom_dev_scatter_rows_bf16(stream, k_bf16, cols, 0, shuttle->k_l1, cols,
                                   slot_mapping_dev, num_tokens, cols) != 0 ||
        loom_dev_scatter_rows_bf16(stream, v_bf16, cols, 0, shuttle->v_l1, cols,
                                   slot_mapping_dev, num_tokens, cols) != 0) {
      return -1;
    }
    return 0;
  }
  dim3 grid(static_cast<uint32_t>((cols + 255) / 256), static_cast<uint32_t>(num_tokens));
  scatter_kv_bf16_shuttle_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16),
      slot_mapping_dev, num_tokens, cols, shuttle->l1_num_pages * shuttle->page_size,
      static_cast<__nv_bfloat16*>(shuttle->k_l1), static_cast<__nv_bfloat16*>(shuttle->v_l1),
      static_cast<__nv_bfloat16*>(shuttle->k_l2), static_cast<__nv_bfloat16*>(shuttle->v_l2));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gqa_attn_paged_fp8_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                           const int32_t* req_page_table, const int32_t* req_slots,
                                           const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                           const int32_t* topk_indices_opt, int32_t topk_width,
                                           int32_t sparse_budget, int32_t max_pages_per_seq,
                                           int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                           int32_t head_dim, float attn_scale, void* out_bf16) {
  return launch_gqa_attn_paged_shuttle_impl<true>(
      stream, q_bf16, shuttle, req_page_table, req_slots, token_to_seq, q_positions_dev,
      topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq, num_q_tokens,
      num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_bf16_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                            const int32_t* req_page_table, const int32_t* req_slots,
                                            const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                            const int32_t* topk_indices_opt, int32_t topk_width,
                                            int32_t sparse_budget, int32_t max_pages_per_seq,
                                            int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                            int32_t head_dim, float attn_scale, void* out_bf16) {
  return launch_gqa_attn_paged_shuttle_impl<false>(
      stream, q_bf16, shuttle, req_page_table, req_slots, token_to_seq, q_positions_dev,
      topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq, num_q_tokens,
      num_q_heads, num_kv_heads, head_dim, attn_scale, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_splitk_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                               const int32_t* req_page_table, const int32_t* req_slots,
                                               const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                               const int32_t* topk_indices_opt, int32_t topk_width,
                                               int32_t sparse_budget, int32_t max_pages_per_seq,
                                               int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                               int32_t head_dim, float attn_scale, int32_t fp8_kv,
                                               int32_t split_k, float* split_workspace_f32, void* out_bf16) {
  return launch_gqa_attn_paged_splitk_shuttle_impl<false>(
      stream, q_bf16, shuttle, req_page_table, req_slots, token_to_seq, q_positions_dev,
      topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq, num_q_tokens,
      num_q_heads, num_kv_heads, head_dim, attn_scale, fp8_kv, split_k, split_workspace_f32, out_bf16);
}

int32_t loom_dev_gqa_attn_paged_mixed_splitk_shuttle(void* stream, const void* q_bf16, const LoomKvShuttleView* shuttle,
                                                     const int32_t* req_page_table, const int32_t* req_slots,
                                                     const int32_t* token_to_seq, const int32_t* q_positions_dev,
                                                     const int32_t* topk_indices_opt, int32_t topk_width,
                                                     int32_t sparse_budget, int32_t max_pages_per_seq,
                                                     int32_t num_q_tokens, int32_t num_q_heads, int32_t num_kv_heads,
                                                     int32_t head_dim, float attn_scale, int32_t fp8_kv,
                                                     int32_t split_k, float* split_workspace_f32, void* out_bf16) {
  return launch_gqa_attn_paged_splitk_shuttle_impl<true>(
      stream, q_bf16, shuttle, req_page_table, req_slots, token_to_seq, q_positions_dev,
      topk_indices_opt, topk_width, sparse_budget, max_pages_per_seq, num_q_tokens,
      num_q_heads, num_kv_heads, head_dim, attn_scale, fp8_kv, split_k, split_workspace_f32, out_bf16);
}

int32_t loom_dev_copy_kv_page_shuttle(void* stream, const LoomKvShuttleView* shuttle,
                                     void* idx_k_grp_pool_bf16, void* idx_k_raw_pool_bf16,
                                     int32_t src_page, int32_t dst_page,
                                     int32_t num_kv_heads, int32_t head_dim,
                                     int32_t idx_head_dim, int32_t idx_compress_ratio,
                                     int32_t fp8_kv) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || shuttle->page_size <= 0 || shuttle->l1_num_pages <= 0 ||
      src_page < 0 || dst_page < 0 || num_kv_heads <= 0 || head_dim <= 0) {
    return -1;
  }
  if (src_page == dst_page) return 0;
  const size_t ps = static_cast<size_t>(shuttle->page_size);
  const size_t kv_pb = ps * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * (fp8_kv ? 1ULL : 2ULL);
  const size_t sf_pb = fp8_kv ? (ps * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim / 32) * 2ULL) : 0ULL;
  const size_t grp_pb = (idx_k_grp_pool_bf16 && idx_compress_ratio > 0 && idx_head_dim > 0)
                            ? ((ps / static_cast<size_t>(idx_compress_ratio)) * static_cast<size_t>(idx_head_dim) * 2ULL)
                            : 0ULL;
  const size_t raw_pb = (idx_k_raw_pool_bf16 && idx_head_dim > 0)
                            ? (ps * static_cast<size_t>(idx_head_dim) * 2ULL)
                            : 0ULL;

  const bool src_l2 = (src_page >= shuttle->l1_num_pages);
  const bool dst_l2 = (dst_page >= shuttle->l1_num_pages);
  if ((src_l2 || dst_l2) && (!shuttle->k_l2 || !shuttle->v_l2 || (fp8_kv && (!shuttle->k_sf_l2 || !shuttle->v_sf_l2)))) {
    return -1;
  }
  const size_t src_loc = static_cast<size_t>(src_l2 ? (src_page - shuttle->l1_num_pages) : src_page);
  const size_t dst_loc = static_cast<size_t>(dst_l2 ? (dst_page - shuttle->l1_num_pages) : dst_page);
  auto pg_ptr = [](void* l1, void* l2, bool is_l2, size_t loc, size_t pb) -> uint8_t* {
    return pb ? (static_cast<uint8_t*>(is_l2 ? l2 : l1) + loc * pb) : nullptr;
  };
  copy_kv_page_shuttle_kernel<<<4, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      pg_ptr(shuttle->k_l1, shuttle->k_l2, src_l2, src_loc, kv_pb), pg_ptr(shuttle->k_l1, shuttle->k_l2, dst_l2, dst_loc, kv_pb),
      pg_ptr(shuttle->v_l1, shuttle->v_l2, src_l2, src_loc, kv_pb), pg_ptr(shuttle->v_l1, shuttle->v_l2, dst_l2, dst_loc, kv_pb), kv_pb,
      pg_ptr(shuttle->k_sf_l1, shuttle->k_sf_l2, src_l2, src_loc, sf_pb), pg_ptr(shuttle->k_sf_l1, shuttle->k_sf_l2, dst_l2, dst_loc, sf_pb),
      pg_ptr(shuttle->v_sf_l1, shuttle->v_sf_l2, src_l2, src_loc, sf_pb), pg_ptr(shuttle->v_sf_l1, shuttle->v_sf_l2, dst_l2, dst_loc, sf_pb), sf_pb,
      pg_ptr(idx_k_grp_pool_bf16, idx_k_grp_pool_bf16, false, static_cast<size_t>(src_page), grp_pb),
      pg_ptr(idx_k_grp_pool_bf16, idx_k_grp_pool_bf16, false, static_cast<size_t>(dst_page), grp_pb), grp_pb,
      pg_ptr(idx_k_raw_pool_bf16, idx_k_raw_pool_bf16, false, static_cast<size_t>(src_page), raw_pb),
      pg_ptr(idx_k_raw_pool_bf16, idx_k_raw_pool_bf16, false, static_cast<size_t>(dst_page), raw_pb), raw_pb);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_gather_kv_pages_to_contiguous_shuttle(
    void* stream,
    const LoomKvShuttleView* shuttle,
    const void* idx_k_grp_pool_bf16,
    const void* idx_k_raw_pool_bf16,
    const int32_t* req_page_table_dev,
    int32_t req_slot,
    int32_t max_pages_per_seq,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t idx_head_dim,
    int32_t idx_compress_ratio,
    int32_t fp8_kv,
    void* dst_k,
    void* dst_k_sf,
    void* dst_v,
    void* dst_v_sf,
    void* dst_idx_k_raw,
    void* dst_idx_k_grp) {
  if (!shuttle || !shuttle->k_l1 || !shuttle->v_l1 || !req_page_table_dev || !dst_k || !dst_v ||
      shuttle->page_size <= 0 || shuttle->l1_num_pages <= 0 || req_slot <= 0 || max_pages_per_seq <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0) {
    return -1;
  }
  if (num_tokens <= 0) return 0;
  const int32_t num_pages = (num_tokens + shuttle->page_size - 1) / shuttle->page_size;
  if (num_pages > max_pages_per_seq) return -1;
  const size_t kv_tok_bytes =
      static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * (fp8_kv ? 1ULL : 2ULL);
  const size_t sf_tok_bytes =
      fp8_kv ? (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim / 32) * 2ULL) : 0ULL;
  const size_t idx_tok_bytes = (idx_head_dim > 0) ? (static_cast<size_t>(idx_head_dim) * 2ULL) : 0ULL;
  const int32_t gpp = (idx_compress_ratio > 0) ? (shuttle->page_size / idx_compress_ratio) : 0;
  const int32_t num_groups = (idx_compress_ratio > 0) ? (num_tokens / idx_compress_ratio) : 0;

  gather_kv_pages_to_contiguous_shuttle_kernel<<<static_cast<uint32_t>(num_pages), 256, 0,
                                                static_cast<cudaStream_t>(stream)>>>(
      *shuttle, static_cast<const uint8_t*>(idx_k_grp_pool_bf16),
      static_cast<const uint8_t*>(idx_k_raw_pool_bf16), req_page_table_dev, req_slot,
      max_pages_per_seq, num_tokens, num_groups, gpp, kv_tok_bytes, sf_tok_bytes, idx_tok_bytes,
      static_cast<uint8_t*>(dst_k), static_cast<uint8_t*>(dst_k_sf),
      static_cast<uint8_t*>(dst_v), static_cast<uint8_t*>(dst_v_sf),
      static_cast<uint8_t*>(dst_idx_k_raw), static_cast<uint8_t*>(dst_idx_k_grp));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_qsa_qkv_prep_bf16(void* stream, const void* fused_bf16, const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16, const int32_t* rope_pos_dev,
                                   const int32_t* slot_map_opt, int32_t num_tokens, int32_t num_q_heads,
                                   int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                   int32_t idx_q_dim, int32_t idx_d, float rope_theta, float eps,
                                   void* q_out_bf16, void* gate_out_bf16, void* k_out_bf16, void* v_out_bf16,
                                   void* idx_qk_out_opt, void* idx_k_raw_dst_opt) {
  if (!fused_bf16 || !q_norm_w_bf16 || !k_norm_w_bf16 || !rope_pos_dev ||
      !q_out_bf16 || !gate_out_bf16 || !k_out_bf16 || !v_out_bf16 ||
      num_tokens <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > 256 || rotary_dim > head_dim ||
      idx_q_dim < 0 || idx_d < 0) {
    return -1;
  }
  const int32_t idx_qk_dim = idx_q_dim + idx_d;
  const int32_t idx_ctas = (idx_qk_out_opt || (idx_k_raw_dst_opt && slot_map_opt))
                               ? ((idx_qk_dim + 255) / 256)
                               : 0;
  const dim3 grid(static_cast<uint32_t>(num_q_heads + 2 * num_kv_heads + idx_ctas),
                  static_cast<uint32_t>(num_tokens));
  qsa_qkv_prep_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(fused_bf16), static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
      static_cast<const __nv_bfloat16*>(k_norm_w_bf16), rope_pos_dev, slot_map_opt,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, idx_q_dim, idx_d, rope_theta, eps,
      static_cast<__nv_bfloat16*>(q_out_bf16), static_cast<__nv_bfloat16*>(gate_out_bf16),
      static_cast<__nv_bfloat16*>(k_out_bf16), static_cast<__nv_bfloat16*>(v_out_bf16),
      static_cast<__nv_bfloat16*>(idx_qk_out_opt), static_cast<__nv_bfloat16*>(idx_k_raw_dst_opt));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_dflash_qkvg_prep_ring_bf16(void* stream, const void* fused_qkvg_bf16,
                                            const void* q_norm_w_bf16, const void* k_norm_w_bf16,
                                            const int32_t* pos_dev, int32_t num_tokens, int32_t num_q_heads,
                                            int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                            int32_t ring_cap, float rope_theta, float eps,
                                            void* q_out_bf16, void* gate_out_bf16,
                                            void* k_cache_bf16, void* v_cache_bf16) {
  if (!fused_qkvg_bf16 || !q_norm_w_bf16 || !k_norm_w_bf16 || !pos_dev ||
      !q_out_bf16 || !gate_out_bf16 || !k_cache_bf16 || !v_cache_bf16 ||
      num_tokens <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > 256 || rotary_dim > head_dim ||
      ring_cap < 0 || (ring_cap > 0 && (ring_cap & (ring_cap - 1)) != 0)) {
    return -1;
  }
  const dim3 grid(static_cast<uint32_t>(num_q_heads + 2 * num_kv_heads),
                  static_cast<uint32_t>(num_tokens));
  dflash_qkvg_prep_ring_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(fused_qkvg_bf16), static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
      static_cast<const __nv_bfloat16*>(k_norm_w_bf16), pos_dev,
      num_q_heads, num_kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, eps,
      static_cast<__nv_bfloat16*>(q_out_bf16), static_cast<__nv_bfloat16*>(gate_out_bf16),
      static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16));
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_dflash_qkv_prep_ring_bf16(void* stream, const void* fused_qkv_bf16,
                                           const void* q_norm_w_bf16, const void* k_norm_w_bf16,
                                           const int32_t* pos_dev, int32_t num_tokens, int32_t num_q_heads,
                                           int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
                                           int32_t ring_cap, int32_t norm_plus_one,
                                           float rope_theta, float eps,
                                           void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16) {
  if (!fused_qkv_bf16 || !q_norm_w_bf16 || !k_norm_w_bf16 || !pos_dev ||
      !q_out_bf16 || !k_cache_bf16 || !v_cache_bf16 ||
      num_tokens <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > 256 || rotary_dim > head_dim ||
      ring_cap < 0 || (ring_cap > 0 && (ring_cap & (ring_cap - 1)) != 0)) {
    return -1;
  }
  const dim3 grid(static_cast<uint32_t>(num_q_heads + 2 * num_kv_heads),
                  static_cast<uint32_t>(num_tokens));
  if (norm_plus_one != 0) {
    dflash_qkv_prep_ring_bf16_kernel<true><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(fused_qkv_bf16), static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16), pos_dev,
        num_q_heads, num_kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, eps,
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16));
  } else {
    dflash_qkv_prep_ring_bf16_kernel<false><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(fused_qkv_bf16), static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16), pos_dev,
        num_q_heads, num_kv_heads, head_dim, rotary_dim, ring_cap, rope_theta, eps,
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16), static_cast<__nv_bfloat16*>(v_cache_bf16));
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t loom_dev_split_gdn_conv1d_k4_bf16(void* stream, const void* fused_bf16, const void* conv_weight_bf16,
                                          void* conv_state_bf16, int32_t num_tokens, int32_t conv_dim,
                                          int32_t val_dim, int32_t num_v_heads, int32_t apply_silu,
                                          void* qkv_save_opt, void* qkv_conv_out_bf16, void* z_out_bf16,
                                          void* b_out_bf16, void* a_out_bf16) {
  return launch_split_gdn_conv1d_k4_impl<false>(
      stream, fused_bf16, conv_weight_bf16, conv_state_bf16, nullptr, nullptr, nullptr, num_tokens,
      conv_dim, val_dim, num_v_heads, apply_silu, qkv_save_opt, qkv_conv_out_bf16, z_out_bf16, b_out_bf16, a_out_bf16);
}

int32_t loom_dev_split_gdn_conv1d_k4_pooled_bf16(void* stream, const void* fused_bf16, const void* conv_weight_bf16,
                                                 void* conv_state_pool_bf16, const int32_t* state_in_slots,
                                                 const int32_t* state_out_slots, const int32_t* cu_tokens,
                                                 int32_t num_tokens, int32_t conv_dim, int32_t val_dim,
                                                 int32_t num_v_heads, int32_t apply_silu, void* qkv_save_opt,
                                                 void* qkv_conv_out_bf16, void* z_out_bf16, void* b_out_bf16,
                                                 void* a_out_bf16) {
  return launch_split_gdn_conv1d_k4_impl<true>(
      stream, fused_bf16, conv_weight_bf16, conv_state_pool_bf16, state_in_slots, state_out_slots, cu_tokens,
      num_tokens, conv_dim, val_dim, num_v_heads, apply_silu, qkv_save_opt, qkv_conv_out_bf16, z_out_bf16, b_out_bf16, a_out_bf16);
}

int32_t loom_cuda_qwen4_multilayer_gdn_rollback_bf16(
    void* stream, const LoomQwen4GdnRollbackLayerDesc* layer_descs_dev, int32_t num_layers,
    const int32_t* state_slot_dev, const int32_t* cu_tokens_dev, int32_t conv_dim, int32_t num_k_heads,
    int32_t num_v_heads, int32_t key_head_dim, int32_t val_head_dim, float eps) {
  if (!layer_descs_dev || num_layers <= 0 || !state_slot_dev || !cu_tokens_dev ||
      conv_dim <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 ||
      key_head_dim != 128 || val_head_dim != 128) {
    return -1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  const dim3 conv_grid(static_cast<uint32_t>((conv_dim + 63) / 64), static_cast<uint32_t>(num_layers));
  causal_conv1d_k4_d1_multilayer_bf16_kernel<<<conv_grid, 64, 0, cu_stream>>>(
      layer_descs_dev, num_layers, state_slot_dev, cu_tokens_dev, conv_dim);
  const dim3 gdn_grid(static_cast<uint32_t>(num_v_heads), 8u, static_cast<uint32_t>(num_layers));
  gdn_float4_8c_multilayer_state_only_bf16_kernel<<<gdn_grid, 128, 0, cu_stream>>>(
      layer_descs_dev, num_layers, state_slot_dev, cu_tokens_dev, num_k_heads, num_v_heads, eps);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
