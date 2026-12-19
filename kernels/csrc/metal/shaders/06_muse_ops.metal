/* ============================================================================
 * 06_muse_ops.metal — Muse Glimmer 1.5 Kernel Primitives (Apple Silicon Metal 4)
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
    float eps;
};

struct MuseLogitSoftcapParams {
    long total_elems;
    float output_multiplier;
    float softcap;
};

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
    /* Fence preceding device-memory writes to dst before in-place normalization reads. */
    threadgroup_barrier(mem_flags::mem_device);

    for (int blk = int(tid); blk < k16; blk += 256) {
        device bfloat4* dst4 = (device bfloat4*)(dst + (blk << 4));
        dst4[0] = bfloat4(float4(dst4[0]) * inv_rms);
        dst4[1] = bfloat4(float4(dst4[1]) * inv_rms);
        dst4[2] = bfloat4(float4(dst4[2]) * inv_rms);
        dst4[3] = bfloat4(float4(dst4[3]) * inv_rms);
    }
}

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

kernel void muse_logit_scale_softcap_f32_k(
    device float* inout_logits          [[buffer(0)]],
    constant MuseLogitSoftcapParams& p  [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    long idx = long(gid);
    if (idx >= p.total_elems) return;
    float v = inout_logits[idx] * p.output_multiplier;
    if (p.softcap > 0.0f) {
        v = p.softcap * tanh(clamp(v / p.softcap, -20.0f, 20.0f));
    }
    inout_logits[idx] = v;
}
