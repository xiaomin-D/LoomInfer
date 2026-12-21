/* ============================================================================
 * 06_muse_ops.metal — Muse Glimmer 1.5 Kernel Primitives (Apple Silicon Metal 4 + MSL 3.1)
 * ============================================================================ */

struct MuseEmbedParams {
    int num_tokens;
    int vocab_size;
    int hidden_dim;
    int apply_rmsnorm;
    int has_raw_out;
    float scale2;
    float eps;
};

struct MuseQkvgPrepParams {
    int num_tokens;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int ring_cap;
    float rope_theta;
    float qk_scale_factor;
    float eps;
};

struct MuseRmsNormAddParams {
    int rows;
    int dim;
    int use_vec4;
    float eps;
};

struct MuseRmsNormAddPrenormParams {
    int rows;
    int dim;
    int use_vec4;
    float post_eps;
    float pre_eps;
};

struct MuseLogitSoftcapParams {
    long total_elems;
    float output_multiplier;
    float softcap;
};

struct MuseAttnParams {
    int T;
    int kv_len;
    int kv_ring_cap;
    int swa_window;
    int is_causal;
    int Hq;
    int Hkv;
    int split_k;
    float scale;
};

struct MuseNvfp4SkParams {
    int M;
    int N;
    int K;
    int split_k;
    float scale2;
};

/* ============================================================================
 * 1. NVFP4 Embedding Lookup + Optional Weightless RMSNorm
 * ============================================================================ */

kernel void muse_nvfp4_embed_lookup_bf16_k(
    device const uchar* embed_nvfp4 [[buffer(0)]],
    device const uchar* embed_sf    [[buffer(1)]],
    device const int* token_ids     [[buffer(2)]],
    device bfloat* out_bf16         [[buffer(3)]],
    device bfloat* out_raw_bf16     [[buffer(4)]],
    constant MuseEmbedParams& p     [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int t = int(tgid);
    if (t >= p.num_tokens) return;
    int tok = token_ids[t];
    bool valid_tok = (tok >= 0 && tok < p.vocab_size);
    int k16 = p.hidden_dim >> 4;
    float s2_x22 = p.scale2 * 4194304.0f;

    device const uint2* w_row = valid_tok
        ? (device const uint2*)(embed_nvfp4 + ulong(tok) * ulong(p.hidden_dim >> 1))
        : nullptr;
    device const uchar* sf_row = valid_tok
        ? (embed_sf + ulong(tok) * ulong(k16))
        : nullptr;

    device bfloat* dst = out_bf16 + ulong(t) * ulong(p.hidden_dim);
    device bfloat* dst_raw = (p.has_raw_out != 0)
        ? (out_raw_bf16 + ulong(t) * ulong(p.hidden_dim))
        : nullptr;

    float sq_sum = 0.0f;
    for (int blk = int(tid); blk < k16; blk += 256) {
        half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), w3 = half4(0.0h);
        float sc = 0.0f;
        if (valid_tok) {
            decode_e2m1_16_h4(w_row[blk], w0, w1, w2, w3);
            sc = decode_fp8_scaled(sf_row[blk]) * s2_x22;
        }
        bfloat4 b0 = bfloat4(float4(w0) * sc);
        bfloat4 b1 = bfloat4(float4(w1) * sc);
        bfloat4 b2 = bfloat4(float4(w2) * sc);
        bfloat4 b3 = bfloat4(float4(w3) * sc);
        int base = blk << 4;
        device bfloat4* dst4 = (device bfloat4*)(dst + base);
        dst4[0] = b0; dst4[1] = b1; dst4[2] = b2; dst4[3] = b3;
        if (dst_raw) {
            device bfloat4* raw4 = (device bfloat4*)(dst_raw + base);
            raw4[0] = b0; raw4[1] = b1; raw4[2] = b2; raw4[3] = b3;
        }
        if (p.apply_rmsnorm != 0) {
            float4 f0 = float4(b0), f1 = float4(b1), f2 = float4(b2), f3 = float4(b3);
            sq_sum += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
        }
    }

    if (p.apply_rmsnorm == 0) return;

    threadgroup float smem[8];
    float total_sq = tg_reduce_sum_m(sq_sum, smem, 256u, simd_lane, simd_id);
    float inv_rms = rsqrt(total_sq / float(p.hidden_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_device);

    for (int blk = int(tid); blk < k16; blk += 256) {
        device bfloat4* dst4 = (device bfloat4*)(dst + (blk << 4));
        dst4[0] = bfloat4(float4(dst4[0]) * inv_rms);
        dst4[1] = bfloat4(float4(dst4[1]) * inv_rms);
        dst4[2] = bfloat4(float4(dst4[2]) * inv_rms);
        dst4[3] = bfloat4(float4(dst4[3]) * inv_rms);
    }
}

/* ============================================================================
 * 2. Fused [Q, K, V, Gate] Split + Weightless QK RMSNorm + qk_scale + RoPE/NoPE + KV Scatter
 * ============================================================================ */

kernel void muse_qkvg_prep_d128_bf16_k(
    device const bfloat* fused_qkvg [[buffer(0)]],
    device const int* pos_dev       [[buffer(1)]],
    device bfloat* q_out            [[buffer(2)]],
    device bfloat* gate_out         [[buffer(3)]],
    device bfloat* k_cache          [[buffer(4)]],
    device bfloat* v_cache          [[buffer(5)]],
    constant MuseQkvgPrepParams& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int total_units = 2 * p.num_q_heads + 2 * p.num_kv_heads;
    int unit = int(tgid.x) * 4 + int(simd_id);
    int t = int(tgid.y);
    if (unit >= total_units || t >= p.num_tokens) return;

    int lane = int(simd_lane);
    int q_dim = p.num_q_heads * 128;
    int kv_dim = p.num_kv_heads * 128;
    ulong fused_stride = ulong(2 * q_dim + 2 * kv_dim);
    device const bfloat* row = fused_qkvg + ulong(t) * fused_stride;

    int pos = pos_dev[t];
    int kv_slot = pos;
    if (p.ring_cap > 0) {
        kv_slot = ((p.ring_cap & (p.ring_cap - 1)) == 0) ? (pos & (p.ring_cap - 1)) : (pos % p.ring_cap);
    }

    if (unit < p.num_q_heads + p.num_kv_heads) {
        bool is_q = (unit < p.num_q_heads);
        int h = is_q ? unit : (unit - p.num_q_heads);
        device const bfloat* src_h = is_q
            ? (row + ulong(h) * 128ul)
            : (row + ulong(q_dim) + ulong(h) * 128ul);
        device bfloat* dst_h = is_q
            ? (q_out + (ulong(t) * ulong(p.num_q_heads) + ulong(h)) * 128ul)
            : (k_cache + (ulong(kv_slot) * ulong(p.num_kv_heads) + ulong(h)) * 128ul);

        int d0 = lane;
        int d1 = lane + 32;
        float a0 = float(src_h[d0]);
        float a1 = float(src_h[d1]);
        float b0 = float(src_h[d0 + 64]);
        float b1 = float(src_h[d1 + 64]);

        float sq = fma(a0, a0, fma(a1, a1, fma(b0, b0, b1 * b1)));
        float total_sq = simd_sum(sq);
        float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + p.eps);
        float q_mult = is_q ? p.qk_scale_factor : 1.0f;

        float n_a0 = float(bfloat(float(bfloat(a0 * inv_rms)) * q_mult));
        float n_a1 = float(bfloat(float(bfloat(a1 * inv_rms)) * q_mult));
        float n_b0 = float(bfloat(float(bfloat(b0 * inv_rms)) * q_mult));
        float n_b1 = float(bfloat(float(bfloat(b1 * inv_rms)) * q_mult));

        if (p.rope_theta > 0.0f) {
            float fpos = float(pos);
            float inv_f0 = pow(p.rope_theta, -2.0f * float(d0) * (1.0f / 128.0f));
            float inv_f1 = pow(p.rope_theta, -2.0f * float(d1) * (1.0f / 128.0f));
            float ang0 = fpos * inv_f0;
            float ang1 = fpos * inv_f1;
            float c0 = cos(ang0), s0 = sin(ang0);
            float c1 = cos(ang1), s1 = sin(ang1);
            float r_a0 = n_a0 * c0 - n_b0 * s0;
            float r_b0 = n_b0 * c0 + n_a0 * s0;
            float r_a1 = n_a1 * c1 - n_b1 * s1;
            float r_b1 = n_b1 * c1 + n_a1 * s1;
            n_a0 = r_a0; n_b0 = r_b0;
            n_a1 = r_a1; n_b1 = r_b1;
        }

        dst_h[d0] = bfloat(n_a0);
        dst_h[d1] = bfloat(n_a1);
        dst_h[d0 + 64] = bfloat(n_b0);
        dst_h[d1 + 64] = bfloat(n_b1);
    } else if (unit < p.num_q_heads + 2 * p.num_kv_heads) {
        int h = unit - (p.num_q_heads + p.num_kv_heads);
        device const bfloat4* src_v = (device const bfloat4*)(row + ulong(q_dim + kv_dim) + ulong(h) * 128ul);
        device bfloat4* dst_v = (device bfloat4*)(v_cache + (ulong(kv_slot) * ulong(p.num_kv_heads) + ulong(h)) * 128ul);
        dst_v[lane] = src_v[lane];
    } else {
        int h = unit - (p.num_q_heads + 2 * p.num_kv_heads);
        device const bfloat4* src_g = (device const bfloat4*)(row + ulong(q_dim + 2 * kv_dim) + ulong(h) * 128ul);
        device bfloat4* dst_g = (device bfloat4*)(gate_out + (ulong(t) * ulong(p.num_q_heads) + ulong(h)) * 128ul);
        dst_g[lane] = src_g[lane];
    }
}

/* ============================================================================
 * 3. Vectorized Centered RMSNorm + Residual Add & Fused Next Pre-Norm
 * ============================================================================ */

kernel void muse_rmsnorm_plus1_add_bf16_k(
    device const bfloat* x          [[buffer(0)]],
    device const bfloat* w          [[buffer(1)]],
    device bfloat* inout_res        [[buffer(2)]],
    constant MuseRmsNormAddParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.rows) return;
    device const bfloat* xr = x + ulong(row) * ulong(p.dim);
    device bfloat* rr = inout_res + ulong(row) * ulong(p.dim);

    float sq = 0.0f;
    if (p.use_vec4 != 0) {
        int d4_n = p.dim >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        for (int i = int(tid); i < d4_n; i += 256) {
            float4 v = float4(xr4[i]);
            sq += dot(v, v);
        }
        threadgroup float smem[8];
        float total_sq = tg_reduce_sum_m(sq, smem, 256u, simd_lane, simd_id);
        float inv_rms = rsqrt(total_sq / float(p.dim) + p.eps);
        device const bfloat4* wr4 = (device const bfloat4*)w;
        device bfloat4* rr4 = (device bfloat4*)rr;
        for (int i = int(tid); i < d4_n; i += 256) {
            float4 v = float4(xr4[i]);
            float4 wf = float4(1.0f) + float4(wr4[i]);
            float4 nb = float4(bfloat4(v * inv_rms * wf));
            rr4[i] = bfloat4(float4(rr4[i]) + nb);
        }
    } else {
        for (int d = int(tid); d < p.dim; d += 256) {
            float v = float(xr[d]);
            sq = fma(v, v, sq);
        }
        threadgroup float smem[8];
        float total_sq = tg_reduce_sum_m(sq, smem, 256u, simd_lane, simd_id);
        float inv_rms = rsqrt(total_sq / float(p.dim) + p.eps);
        for (int d = int(tid); d < p.dim; d += 256) {
            float v = float(xr[d]);
            float wf = 1.0f + float(w[d]);
            float normed_bf16 = float(bfloat(v * inv_rms * wf));
            rr[d] = bfloat(float(rr[d]) + normed_bf16);
        }
    }
}

kernel void muse_rmsnorm_plus1_add_prenorm_bf16_k(
    device const bfloat* x          [[buffer(0)]],
    device const bfloat* post_w     [[buffer(1)]],
    device bfloat* inout_res        [[buffer(2)]],
    device const bfloat* pre_w      [[buffer(3)]],
    device bfloat* out_prenorm      [[buffer(4)]],
    constant MuseRmsNormAddPrenormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid);
    if (row >= p.rows) return;
    device const bfloat* xr = x + ulong(row) * ulong(p.dim);
    device bfloat* rr = inout_res + ulong(row) * ulong(p.dim);
    device bfloat* oo = out_prenorm + ulong(row) * ulong(p.dim);
    threadgroup float smem[8];

    if (p.use_vec4 != 0) {
        int d4_n = p.dim >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        device const bfloat4* pw4 = (device const bfloat4*)post_w;
        device const bfloat4* nw4 = (device const bfloat4*)pre_w;
        device bfloat4* rr4 = (device bfloat4*)rr;
        device bfloat4* oo4 = (device bfloat4*)oo;

        float sq_post = 0.0f;
        for (int i = int(tid); i < d4_n; i += 256) {
            float4 v = float4(xr4[i]);
            sq_post += dot(v, v);
        }
        float inv_rms_post = rsqrt(tg_reduce_sum_m(sq_post, smem, 256u, simd_lane, simd_id) / float(p.dim) + p.post_eps);

        float sq_pre = 0.0f;
        for (int i = int(tid); i < d4_n; i += 256) {
            float4 v = float4(xr4[i]);
            float4 wf = float4(1.0f) + float4(pw4[i]);
            float4 nb = float4(bfloat4(v * inv_rms_post * wf));
            bfloat4 h_new = bfloat4(float4(rr4[i]) + nb);
            rr4[i] = h_new;
            float4 hf = float4(h_new);
            sq_pre += dot(hf, hf);
        }
        float inv_rms_pre = rsqrt(tg_reduce_sum_m(sq_pre, smem, 256u, simd_lane, simd_id) / float(p.dim) + p.pre_eps);
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = int(tid); i < d4_n; i += 256) {
            float4 hf = float4(rr4[i]);
            float4 wf = float4(1.0f) + float4(nw4[i]);
            oo4[i] = bfloat4(hf * inv_rms_pre * wf);
        }
    } else {
        float sq_post = 0.0f;
        for (int d = int(tid); d < p.dim; d += 256) {
            float v = float(xr[d]);
            sq_post = fma(v, v, sq_post);
        }
        float inv_rms_post = rsqrt(tg_reduce_sum_m(sq_post, smem, 256u, simd_lane, simd_id) / float(p.dim) + p.post_eps);

        float sq_pre = 0.0f;
        for (int d = int(tid); d < p.dim; d += 256) {
            float nb = float(bfloat(float(xr[d]) * inv_rms_post * (1.0f + float(post_w[d]))));
            bfloat h_new = bfloat(float(rr[d]) + nb);
            rr[d] = h_new;
            float hf = float(h_new);
            sq_pre = fma(hf, hf, sq_pre);
        }
        float inv_rms_pre = rsqrt(tg_reduce_sum_m(sq_pre, smem, 256u, simd_lane, simd_id) / float(p.dim) + p.pre_eps);
        threadgroup_barrier(mem_flags::mem_device);

        for (int d = int(tid); d < p.dim; d += 256) {
            oo[d] = bfloat(float(rr[d]) * inv_rms_pre * (1.0f + float(pre_w[d])));
        }
    }
}

/* ============================================================================
 * 4. In-Place FP32 Logit Multiplier + Tanh Softcapping
 * ============================================================================ */

kernel void muse_logit_scale_softcap_f32_k(
    device float* inout_logits          [[buffer(0)]],
    constant MuseLogitSoftcapParams& p  [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    long idx = long(gid);
    if (idx >= p.total_elems) return;
    float v = inout_logits[idx] * p.output_multiplier;
    if (p.softcap > 0.0f && !isnan(v)) {
        v = p.softcap * tanh(clamp(v / p.softcap, -20.0f, 20.0f));
    }
    inout_logits[idx] = v;
}

/* ============================================================================
 * 5. Split-K Reduction Kernels (Shared by Metal 4 MPP Attention & Linear)
 * ============================================================================ */

kernel void muse_gqa_d128_splitk_reduce_k(
    device const float* ws         [[buffer(0)]],
    device bfloat* out             [[buffer(1)]],
    constant MuseAttnParams& p     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T || tid >= 128u) return;
    ulong base = (ulong(t) * ulong(p.Hq) + ulong(hq)) * ulong(p.split_k);
    float gm = -FLT_MAX;
    for (int sp = 0; sp < p.split_k; ++sp) {
        gm = max(gm, ws[(base + ulong(sp)) * 130ul + 0ul]);
    }
    float gl = 0.0f, go = 0.0f;
    for (int sp = 0; sp < p.split_k; ++sp) {
        ulong off = (base + ulong(sp)) * 130ul;
        float sl = ws[off + 1ul];
        if (sl > 0.0f) {
            float w = exp(ws[off + 0ul] - gm);
            gl = fma(sl, w, gl);
            go = fma(ws[off + 2ul + ulong(tid)], w, go);
        }
    }
    out[(ulong(t) * ulong(p.Hq) + ulong(hq)) * 128ul + ulong(tid)] =
        bfloat((gl > 0.0f) ? (go / gl) : 0.0f);
}

kernel void muse_sk_reduce_bf16_k(
    device const float* partials   [[buffer(0)]],
    device bfloat* out             [[buffer(1)]],
    constant MuseNvfp4SkParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot = ulong(p.M) * ulong(p.N);
    if (ulong(gid) >= tot) return;
    float s = 0.0f;
    for (int sp = 0; sp < p.split_k; ++sp) {
        s += partials[ulong(sp) * tot + ulong(gid)];
    }
    out[gid] = bfloat(s * p.scale2 * 256.0f);
}

kernel void muse_sk_reduce_f32_k(
    device const float* partials   [[buffer(0)]],
    device float* out              [[buffer(1)]],
    constant MuseNvfp4SkParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ulong tot = ulong(p.M) * ulong(p.N);
    if (ulong(gid) >= tot) return;
    float s = 0.0f;
    for (int sp = 0; sp < p.split_k; ++sp) {
        s += partials[ulong(sp) * tot + ulong(gid)];
    }
    out[gid] = s * p.scale2 * 256.0f;
}

/* ============================================================================
 * 6. Metal 4 MPP Kernels (Zero-Copy Direct-KV GQA-16/4 Attention + Bit-Trick Split-K NVFP4)
 * ============================================================================ */

#if __METAL_VERSION__ >= 400

static inline half muse_decode_e2m1_h_m14(uint n) {
    return as_type<half>(ushort(((n & 8u) << 12) | ((n & 7u) << 9)));
}

static inline half4 muse_decode_e2m1_4_bit(uint w16) {
    return half4(
        muse_decode_e2m1_h_m14(w16 & 15u),
        muse_decode_e2m1_h_m14((w16 >> 4) & 15u),
        muse_decode_e2m1_h_m14((w16 >> 8) & 15u),
        muse_decode_e2m1_h_m14((w16 >> 12) & 15u)
    );
}

static inline half muse_decode_fp8_h_x64_fast(uchar u) {
    uint s = (u >> 7) & 1u, e = (u >> 3) & 15u, m = u & 7u;
    ushort norm = ushort((s << 15) | ((e + 14u) << 10) | (m << 7));
    half sub = half(s ? -int(m) : int(m)) * half(0.125h);
    return (e != 0u) ? as_type<half>(norm) : sub;
}

/* Unified TM=16, TN=16, TK=128, 2-SG (64 threads), padded Bs[16*136] (~4.3 KB) with branchless E2M1 bit-trick
 * and deterministic Split-K: guarantees 0-ULP M=1..16 invariance across all Muse dense projections. */
template <bool F32_OUT>
static inline void muse_nvfp4_mpp_16x16x128_sk_impl(
    device bfloat* A,
    device const uchar* Bw,
    device const uchar* Bsf,
    device float* ws_f32,
    device bfloat* out_bf16,
    device float* out_f32,
    threadgroup half* Bs,
    constant MuseNvfp4SkParams& p,
    uint2 tgid,
    uint tid)
{
    int n0 = int(tgid.x) * 16;
    int sp = int(tgid.y);
    if (n0 >= p.N || sp >= p.split_k) return;

    int total_tiles = p.K >> 7;
    int t_per_sp = (total_tiles + p.split_k - 1) / p.split_k;
    int tb = sp * t_per_sp;
    int te = min(total_tiles, tb + t_per_sp);
    if (tb >= te) {
        if (p.split_k > 1 && tid < 16u) {
            int gn = n0 + int(tid);
            if (gn < p.N) {
                ulong tot = ulong(p.M) * ulong(p.N);
                for (int gm = 0; gm < p.M; ++gm) {
                    ws_f32[ulong(sp) * tot + ulong(gm) * ulong(p.N) + ulong(gn)] = 0.0f;
                }
            }
        }
        return;
    }

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto tBsFull = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(136, 16));
    auto tBs = tBsFull.slice(0, 0);
    constexpr auto desc = matmul2d_descriptor(16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA0 = tA.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tBs), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    int r = int(tid) >> 2;
    int g = int(tid) & 3;
    int gn = n0 + r;
    threadgroup half4* dst = (threadgroup half4*)(Bs + r * 136) + g * 8;
    device const uint4* brow = (gn < p.N) ? (device const uint4*)(Bw + ulong(gn) * ulong(p.K >> 1)) : nullptr;
    device const ushort* srow = (gn < p.N) ? (device const ushort*)(Bsf + ulong(gn) * ulong(p.K >> 4)) : nullptr;

    for (int ti = tb; ti < te; ++ti) {
        if (brow != nullptr) {
            int grp = (ti << 2) + g;
            ushort sb = srow[grp];
            half sc0 = muse_decode_fp8_h_x64_fast(uchar(sb & 255u));
            half sc1 = muse_decode_fp8_h_x64_fast(uchar(sb >> 8));
            uint4 q = brow[grp];
            dst[0] = muse_decode_e2m1_4_bit(q.x) * sc0;
            dst[1] = muse_decode_e2m1_4_bit(q.x >> 16) * sc0;
            dst[2] = muse_decode_e2m1_4_bit(q.y) * sc0;
            dst[3] = muse_decode_e2m1_4_bit(q.y >> 16) * sc0;
            dst[4] = muse_decode_e2m1_4_bit(q.z) * sc1;
            dst[5] = muse_decode_e2m1_4_bit(q.z >> 16) * sc1;
            dst[6] = muse_decode_e2m1_4_bit(q.w) * sc1;
            dst[7] = muse_decode_e2m1_4_bit(q.w >> 16) * sc1;
        } else {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(ti << 7, 0);
        op.run(sA, tBs, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.split_k > 1) {
        ulong tot = ulong(p.M) * ulong(p.N);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int gm = idx[1], gn_o = n0 + idx[0];
                if (gm < p.M && gn_o < p.N) {
                    ws_f32[ulong(sp) * tot + ulong(gm) * ulong(p.N) + ulong(gn_o)] = cT[i];
                }
            }
        }
    } else {
        float s2_x256 = p.scale2 * 256.0f;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int gm = idx[1], gn_o = n0 + idx[0];
                if (gm < p.M && gn_o < p.N) {
                    float v = cT[i] * s2_x256;
                    ulong oidx = ulong(gm) * ulong(p.N) + ulong(gn_o);
                    if (F32_OUT) out_f32[oidx] = v;
                    else out_bf16[oidx] = bfloat(v);
                }
            }
        }
    }
}

kernel void muse_nvfp4_mpp_16x16x128_sk_bf16_k(
    device bfloat* A [[buffer(0)]],
    device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]],
    device float* ws_f32 [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    constant MuseNvfp4SkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[16 * 136];
    muse_nvfp4_mpp_16x16x128_sk_impl<false>(A, Bw, Bsf, ws_f32, out_bf16, nullptr, Bs, p, tgid, tid);
}

kernel void muse_nvfp4_mpp_16x16x128_sk_f32_k(
    device bfloat* A [[buffer(0)]],
    device const uchar* Bw [[buffer(1)]],
    device const uchar* Bsf [[buffer(2)]],
    device float* ws_f32 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MuseNvfp4SkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half Bs[16 * 136];
    muse_nvfp4_mpp_16x16x128_sk_impl<true>(A, Bw, Bsf, ws_f32, nullptr, out_f32, Bs, p, tgid, tid);
}

/* Zero-copy direct-device KV Metal 4 MPP HD=128 GQA-16 / GQA-4 Split-K FlashAttention!
 * Requires kv_ring_cap == 0 or (kv_ring_cap & 31) == 0 so 32-aligned blocks never wrap mid-tile.
 * Only ~7 KB TGEM (Qs[16*128] + Ps[16*32] + Ss[16*32]) and 100% 0-ULP T=1 == T=16 parity! */
template <int kGqa>
static inline void muse_gqa_d128_direct_mpp_impl(
    device const bfloat* q,
    device bfloat* k_cache,
    device bfloat* v_cache,
    device const int* q_pos,
    device float* split_ws,
    device bfloat* out_bf16,
    constant MuseAttnParams& p,
    threadgroup bfloat* Qs,
    threadgroup bfloat* Ps,
    threadgroup float* Ss,
    threadgroup float* m_row,
    threadgroup float* l_row,
    threadgroup float* a_row,
    uint3 tgid,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    int hkv = int(tgid.x);
    int tb_idx = int(tgid.y);
    int sp = int(tgid.z);
    if (hkv >= p.Hkv || sp >= p.split_k) return;

    constexpr int kTokPerTg = 16 / kGqa;
    int t0 = tb_idx * kTokPerTg;
    if (t0 >= p.T) return;
    int hq_base = hkv * kGqa;
    int eff_kv = (p.kv_len > 0) ? p.kv_len : (q_pos[p.T - 1] + 1);

    int k_start_arr[kTokPerTg];
    int kp_end_arr[kTokPerTg];
    int k_min = eff_kv;
    int k_max = 0;
    #pragma clang loop unroll(full)
    for (int dt = 0; dt < kTokPerTg; ++dt) {
        int t = t0 + dt;
        if (t < p.T) {
            int pos = q_pos[t];
            int ks = (p.swa_window > 0 && pos > p.swa_window) ? (pos - p.swa_window) : 0;
            int ke = (p.is_causal != 0) ? min(eff_kv, pos + 1) : eff_kv;
            k_start_arr[dt] = ks;
            kp_end_arr[dt] = ke;
            if (ke > ks) {
                k_min = min(k_min, ks);
                k_max = max(k_max, ke);
            }
        } else {
            k_start_arr[dt] = 0;
            kp_end_arr[dt] = 0;
        }
    }

    int blk_lo = (k_max > k_min) ? (k_min >> 5) : 0;
    int blk_hi = (k_max > k_min) ? ((k_max + 31) >> 5) : 0;
    int sk_mask = p.split_k - 1;
    int blk_first = (blk_lo < blk_hi) ? (blk_lo + ((sp - (blk_lo & sk_mask)) & sk_mask)) : blk_hi;

    if (blk_first >= blk_hi) {
        if (p.split_k > 1) {
            if (tid < 16u) {
                int r = int(tid);
                int dt = (kGqa == 16) ? 0 : (r >> 2);
                int g = (kGqa == 16) ? r : (r & 3);
                int t = t0 + dt;
                if (t < p.T) {
                    ulong s_idx = (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * ulong(p.split_k) + ulong(sp);
                    split_ws[s_idx * 130ul + 0ul] = -FLT_MAX;
                    split_ws[s_idx * 130ul + 1ul] = 0.0f;
                }
            }
        } else {
            for (int idx4 = int(tid); idx4 < 16 * 32; idx4 += 128) {
                int r = idx4 >> 5, d4 = idx4 & 31;
                int dt = (kGqa == 16) ? 0 : (r >> 2);
                int g = (kGqa == 16) ? r : (r & 3);
                int t = t0 + dt;
                if (t < p.T) {
                    ((device bfloat4*)(out_bf16 + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 128ul))[d4] =
                        bfloat4(bfloat(0.0f));
                }
            }
        }
        return;
    }

    for (int idx4 = int(tid); idx4 < 16 * 32; idx4 += 128) {
        int r = idx4 >> 5, d4 = idx4 & 31;
        int dt = (kGqa == 16) ? 0 : (r >> 2);
        int g = (kGqa == 16) ? r : (r & 3);
        int t = t0 + dt;
        bfloat4 qv = bfloat4(bfloat(0.0f));
        if (t < p.T) {
            device const bfloat4* qr4 = (device const bfloat4*)(q + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 128ul);
            qv = bfloat4(float4(qr4[d4]) * p.scale);
        }
        ((threadgroup bfloat4*)(Qs + r * 128))[d4] = qv;
    }
    if (tid < 16u) {
        m_row[tid] = -FLT_MAX;
        l_row[tid] = 0.0f;
        a_row[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int kv_stride = p.Hkv * 128;
    auto tQs = tensor<threadgroup bfloat, extents<int, 128, 16>, tensor_inline>(Qs, extents<int, 128, 16>());
    auto tPs = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(Ps, extents<int, 32, 16>());
    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tK_dummy = tensor<device bfloat, dextents<int, 2>, tensor_inline>(k_cache, dextents<int, 2>(kv_stride, 32)).slice(0, 0);
    auto oT = op_pv.template get_destination_cooperative_tensor<decltype(tPs), decltype(tK_dummy), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) oT[i] = 0.0f;

    bool ring_pow2 = (p.kv_ring_cap > 0 && (p.kv_ring_cap & (p.kv_ring_cap - 1)) == 0);
    int ring_mask = p.kv_ring_cap - 1;

    for (int blk = blk_first; blk < blk_hi; blk += p.split_k) {
        int k0 = blk << 5;
        int k_slot = (p.kv_ring_cap > 0) ? (ring_pow2 ? (k0 & ring_mask) : (k0 % p.kv_ring_cap)) : k0;
        int valid_rows = min(32, k_max - k0);
        if (p.kv_ring_cap > 0) valid_rows = min(valid_rows, p.kv_ring_cap - k_slot);

        device bfloat* k_base = k_cache + ulong(k_slot) * ulong(kv_stride);
        device bfloat* v_base = v_cache + ulong(k_slot) * ulong(kv_stride);
        auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(k_base, dextents<int, 2>(kv_stride, valid_rows)).slice(hkv * 128, 0);
        auto tV = tensor<device bfloat, dextents<int, 2>, tensor_inline>(v_base, dextents<int, 2>(kv_stride, valid_rows)).slice(hkv * 128, 0);

        auto sT = op_qk.template get_destination_cooperative_tensor<decltype(tQs), decltype(tK), float>();
        op_qk.run(tQs, tK, sT);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) {
            auto idx = sT.get_multidimensional_index(i);
            Ss[idx[1] * 32 + idx[0]] = sT[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int lane = int(simd_lane);
        int kp_lane = k0 + lane;
        int dt_sg = (kGqa == 16) ? 0 : int(simd_id);
        bool valid_k = (t0 + dt_sg < p.T) && (lane < valid_rows) &&
                       (kp_lane >= k_start_arr[dt_sg]) && (kp_lane < kp_end_arr[dt_sg]);
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 4; ++rr) {
            int r = int(simd_id) * 4 + rr;
            float sv = valid_k ? Ss[r * 32 + lane] : -FLT_MAX;
            float m_tile = simd_max(sv);
            float m_old = m_row[r];
            if (m_tile == -FLT_MAX) {
                Ps[r * 32 + lane] = bfloat(0.0f);
                if (simd_lane == 0u) a_row[r] = 1.0f;
            } else {
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -FLT_MAX) ? 0.0f : exp(m_old - m_new);
                float pv = valid_k ? exp(sv - m_new) : 0.0f;
                float l_tile = simd_sum(pv);
                Ps[r * 32 + lane] = bfloat(pv);
                if (simd_lane == 0u) {
                    m_row[r] = m_new;
                    l_row[r] = fma(l_row[r], alpha, l_tile);
                    a_row[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            float al = a_row[idx[1]];
            if (al != 1.0f) oT[i] *= al;
        }
        op_pv.run(tPs, tV, oT);
    }

    if (p.split_k > 1) {
        if (tid < 16u) {
            int r = int(tid);
            int dt = (kGqa == 16) ? 0 : (r >> 2);
            int g = (kGqa == 16) ? r : (r & 3);
            int t = t0 + dt;
            if (t < p.T) {
                ulong s_idx = (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * ulong(p.split_k) + ulong(sp);
                split_ws[s_idx * 130ul + 0ul] = m_row[r];
                split_ws[s_idx * 130ul + 1ul] = l_row[r];
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            int r = idx[1], d = idx[0];
            int dt = (kGqa == 16) ? 0 : (r >> 2);
            int g = (kGqa == 16) ? r : (r & 3);
            int t = t0 + dt;
            if (t < p.T) {
                ulong s_idx = (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * ulong(p.split_k) + ulong(sp);
                split_ws[s_idx * 130ul + 2ul + ulong(d)] = oT[i];
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) {
            auto idx = oT.get_multidimensional_index(i);
            int r = idx[1], d = idx[0];
            int dt = (kGqa == 16) ? 0 : (r >> 2);
            int g = (kGqa == 16) ? r : (r & 3);
            int t = t0 + dt;
            if (t < p.T) {
                float gl = l_row[r];
                out_bf16[(ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 128ul + ulong(d)] =
                    bfloat((gl > 0.0f) ? (oT[i] / gl) : 0.0f);
            }
        }
    }
}

kernel void muse_gqa_d128_gqa16_direct_mpp_k(
    device const bfloat* q         [[buffer(0)]],
    device bfloat* k_cache         [[buffer(1)]],
    device bfloat* v_cache         [[buffer(2)]],
    device const int* q_pos        [[buffer(3)]],
    device float* split_ws         [[buffer(4)]],
    device bfloat* out_bf16        [[buffer(5)]],
    constant MuseAttnParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 128], Ps[16 * 32];
    threadgroup float Ss[16 * 32], m_row[16], l_row[16], a_row[16];
    muse_gqa_d128_direct_mpp_impl<16>(q, k_cache, v_cache, q_pos, split_ws, out_bf16, p,
                                      Qs, Ps, Ss, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}

kernel void muse_gqa_d128_gqa4_direct_mpp_k(
    device const bfloat* q         [[buffer(0)]],
    device bfloat* k_cache         [[buffer(1)]],
    device bfloat* v_cache         [[buffer(2)]],
    device const int* q_pos        [[buffer(3)]],
    device float* split_ws         [[buffer(4)]],
    device bfloat* out_bf16        [[buffer(5)]],
    constant MuseAttnParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 128], Ps[16 * 32];
    threadgroup float Ss[16 * 32], m_row[16], l_row[16], a_row[16];
    muse_gqa_d128_direct_mpp_impl<4>(q, k_cache, v_cache, q_pos, split_ws, out_bf16, p,
                                     Qs, Ps, Ss, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}

#endif /* __METAL_VERSION__ >= 400 */
