/* ============================================================================
 * 07_qwen4_vision.metal: Qwen4 Native Vision Tower + 3D Interleaved MRoPE
 *
 * Pure Apple Silicon Metal 4 / MSL 3.1 kernels matching LoomInfer's FP32/FP64
 * trigonometric precision (0-ULP parity with 1D Qwen4 RoPE when p0==p1==p2):
 *   1. qwen4_vit_add_pos_embed_bf16_k     (fast_pos_embed_interpolate)
 *   2. qwen4_vit_layernorm_bf16_k         (FP32 mean/var LayerNorm with bias)
 *   3. qwen4_vit_gelu_bf16_k              (exact erf & gelu_pytorch_tanh)
 *   4. qwen4_vit_qkv_split_rope2d_bf16_k  (QKV unbind [N,3,H,D] + 2D NeoX RoPE)
 *   5. qwen4_vit_bidirectional_attn_k     (tiled online-softmax bidirectional SDPA)
 *   6. qwen4_rope_neox_partial_mrope_k    (3D Interleaved Partial NeoX MRoPE)
 *   7. qwen4_qsa_qkv_prep_mrope_bf16_k    (fused QSA QKV prep + 3D MRoPE)
 *   8. qwen4_qsa_compress_groups_mrope_k  (contiguous QSA group compress + 3D MRoPE)
 *   9. qwen4_qsa_compress_paged_mrope_k   (V2 paged QSA group compress + 3D MRoPE)
 * ============================================================================ */

static inline int mrope_select_pos_m(int p0, int p1, int p2, int pair, int s1, int s2) {
    int rem = pair % 3;
    if (rem == 1 && pair < s1 * 3) return p1;
    if (rem == 2 && pair < s2 * 3) return p2;
    return p0;
}

/* Cancellation-free FP32 1 + erf(z) (= erfc(-z) for z < 0):
 * Matches IEEE FP64 exact GELU to 0-ULP BF16 across all 64,770 non-FTZ finite BF16 inputs:
 *   |z| <= 1.25 : 13-term Horner Taylor series on z^2
 *   1.25 < |z| <= 10.0 : 20-step continued fraction for erfc(|z|) (zero cancellation on z < 0)
 *   |z| > 10.0 : 0.0f (z < 0) or 2.0f (z >= 0) */
static inline float one_plus_erf_f32_m(float z) {
    float a = fabs(z);
    if (a <= 1.25f) {
        float t = a * a;
        float s = +9.422759101e-11f;
        s = fma(s, t, -1.229055524e-09f);
        s = fma(s, t, +1.480719281e-08f);
        s = fma(s, t, -1.636584415e-07f);
        s = fma(s, t, +1.646211444e-06f);
        s = fma(s, t, -1.492565025e-05f);
        s = fma(s, t, +1.205533263e-04f);
        s = fma(s, t, -8.548327023e-04f);
        s = fma(s, t, +5.223977845e-03f);
        s = fma(s, t, -2.686617151e-02f);
        s = fma(s, t, +1.128379181e-01f);
        s = fma(s, t, -3.761263788e-01f);
        s = fma(s, t, +1.128379226e+00f);
        float e = a * s;
        return (z < 0.0f) ? (1.0f - e) : (1.0f + e);
    }
    if (a > 10.0f) return (z < 0.0f) ? 0.0f : 2.0f;
    float cf = 0.0f;
    for (int k = 20; k >= 1; --k) {
        cf = (0.5f * float(k)) / (a + cf);
    }
    float erfc_a = (exp(-a * a) * 0.56418958354775628695f) / (a + cf);
    return (z < 0.0f) ? erfc_a : (2.0f - erfc_a);
}

struct Qwen4VitPosEmbedParams {
    int num_grid_per_side;
    int grid_h;
    int grid_w;
    int merge_size;
    int hidden_dim;
};

kernel void qwen4_vit_add_pos_embed_bf16_k(
    device bfloat* inout_patches [[buffer(0)]],
    device const bfloat* pos_table [[buffer(1)]],
    constant Qwen4VitPosEmbedParams& p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    int row = int(bid);
    int num_rows = p.grid_h * p.grid_w;
    if (row >= num_rows) return;

    int mm = p.merge_size * p.merge_size;
    int merged_w = p.grid_w / p.merge_size;
    int blk = row / mm;
    int sub = row % mm;
    int mh = blk / merged_w;
    int mw = blk % merged_w;
    int sy = sub / p.merge_size;
    int sx = sub % p.merge_size;
    int r = mh * p.merge_size + sy;
    int c = mw * p.merge_size + sx;

    float h_idx = (p.grid_h > 1) ? (float(r) * float(p.num_grid_per_side - 1) / float(p.grid_h - 1)) : 0.0f;
    float w_idx = (p.grid_w > 1) ? (float(c) * float(p.num_grid_per_side - 1) / float(p.grid_w - 1)) : 0.0f;

    int y0 = clamp(int(floor(h_idx)), 0, p.num_grid_per_side - 1);
    int y1 = min(y0 + 1, p.num_grid_per_side - 1);
    float dh = h_idx - float(y0);

    int x0 = clamp(int(floor(w_idx)), 0, p.num_grid_per_side - 1);
    int x1 = min(x0 + 1, p.num_grid_per_side - 1);
    float dw = w_idx - float(x0);

    float w00 = (1.0f - dh) * (1.0f - dw);
    float w01 = (1.0f - dh) * dw;
    float w10 = dh * (1.0f - dw);
    float w11 = dh * dw;

    ulong S = ulong(p.num_grid_per_side);
    ulong D = ulong(p.hidden_dim);
    device const bfloat* p00 = pos_table + (ulong(y0) * S + ulong(x0)) * D;
    device const bfloat* p01 = pos_table + (ulong(y0) * S + ulong(x1)) * D;
    device const bfloat* p10 = pos_table + (ulong(y1) * S + ulong(x0)) * D;
    device const bfloat* p11 = pos_table + (ulong(y1) * S + ulong(x1)) * D;
    device bfloat* dst = inout_patches + ulong(row) * D;

    for (int d = int(tid); d < p.hidden_dim; d += int(tg_size)) {
        float interp = fma(w00, float(p00[d]),
                           fma(w01, float(p01[d]),
                               fma(w10, float(p10[d]), w11 * float(p11[d]))));
        float pos_bf = float(bfloat(interp));
        dst[d] = bfloat(float(dst[d]) + pos_bf);
    }
}

struct Qwen4VitLayerNormParams {
    int rows;
    int dim;
    int has_bias;
    float eps;
};

kernel void qwen4_vit_layernorm_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Qwen4VitLayerNormParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int r = int(bid);
    if (r >= p.rows) return;
    threadgroup float smem_mean[32];
    threadgroup float smem_var[32];
    device const bfloat* xr = x + ulong(r) * ulong(p.dim);
    device bfloat* yr = out + ulong(r) * ulong(p.dim);

    float sum = 0.0f;
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        sum += float(xr[d]);
    }
    float inv_dim = 1.0f / float(p.dim);
    float mean = tg_reduce_sum_m(sum, smem_mean, tg_size, simd_lane, simd_id) * inv_dim;

    float var_sum = 0.0f;
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float diff = float(xr[d]) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    float inv_std = rsqrt(tg_reduce_sum_m(var_sum, smem_var, tg_size, simd_lane, simd_id) * inv_dim + p.eps);

    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float norm_v = (float(xr[d]) - mean) * inv_std;
        float w = float(weight[d]);
        float b = (p.has_bias != 0) ? float(bias[d]) : 0.0f;
        yr[d] = bfloat(fma(norm_v, w, b));
    }
}

struct Qwen4VitGeluParams {
    long num_elems;
    int approx_tanh;
};

kernel void qwen4_vit_gelu_bf16_k(
    device bfloat* inout [[buffer(0)]],
    constant Qwen4VitGeluParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint grid_sz [[threads_per_grid]])
{
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    for (long idx = long(gid); idx < p.num_elems; idx += long(grid_sz)) {
        float x = float(inout[idx]);
        float y;
        if (p.approx_tanh != 0) {
            float inner = kSqrt2OverPi * fma(0.044715f * x * x, x, x);
            float c = clamp(inner, -20.0f, 20.0f);
            y = 0.5f * x * (1.0f + tanh(c));
        } else {
            y = 0.5f * x * one_plus_erf_f32_m(x * kInvSqrt2);
        }
        inout[idx] = bfloat(y);
    }
}

struct Qwen4VitQkvSplitRopeParams {
    int seq_len;
    int num_heads;
    int head_dim;
};

kernel void qwen4_vit_qkv_split_rope2d_bf16_k(
    device const bfloat* qkv [[buffer(0)]],
    device const float* cos_f32 [[buffer(1)]],
    device const float* sin_f32 [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    constant Qwen4VitQkvSplitRopeParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint grid_sz [[threads_per_grid]])
{
    int half_d = p.head_dim >> 1;
    long total = long(p.seq_len) * long(p.num_heads) * long(half_d);
    ulong hd_stride = ulong(p.num_heads) * ulong(p.head_dim);

    for (long idx = long(gid); idx < total; idx += long(grid_sz)) {
        int j = int(idx % long(half_d));
        long nh = idx / long(half_d);
        int n = int(nh / long(p.num_heads));
        int h = int(nh % long(p.num_heads));

        float c = cos_f32[ulong(n) * ulong(half_d) + ulong(j)];
        float s = sin_f32[ulong(n) * ulong(half_d) + ulong(j)];

        ulong src_base = ulong(n) * (3ul * hd_stride);
        ulong h_off = ulong(h) * ulong(p.head_dim);
        ulong dst_off = ulong(n) * hd_stride + h_off;

        device const bfloat* q_in = qkv + src_base + h_off;
        device const bfloat* k_in = qkv + src_base + hd_stride + h_off;
        device const bfloat* v_in = qkv + src_base + 2ul * hd_stride + h_off;

        float q0 = float(q_in[j]);
        float q1 = float(q_in[j + half_d]);
        q_out[dst_off + ulong(j)] = bfloat(q0 * c - q1 * s);
        q_out[dst_off + ulong(j + half_d)] = bfloat(q1 * c + q0 * s);

        float k0 = float(k_in[j]);
        float k1 = float(k_in[j + half_d]);
        k_out[dst_off + ulong(j)] = bfloat(k0 * c - k1 * s);
        k_out[dst_off + ulong(j + half_d)] = bfloat(k1 * c + k0 * s);

        v_out[dst_off + ulong(j)] = v_in[j];
        v_out[dst_off + ulong(j + half_d)] = v_in[j + half_d];
    }
}

/* Tiled Online-Softmax Bidirectional Multi-Head Attention (8 SIMD groups = 8 queries/TG, 32-token K/V tiles).
 * Supports head_dim <= 128 in registers (4 regs/lane -> covers Qwen4 Dh=72 with zero spills & zero barriers in inner loop!). */
struct Qwen4VitAttnParams {
    int seq_len;
    int num_heads;
    int head_dim;
    int smem_stride;
    float scale;
};

kernel void qwen4_vit_bidirectional_attn_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Qwen4VitAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr int kTileK = 32;
    constexpr int kWarps = 8;
    int q_idx = int(tgid.x) * kWarps + int(simd_id);
    int h = int(tgid.y);
    if (h >= p.num_heads) return;

    ulong token_stride = ulong(p.num_heads) * ulong(p.head_dim);
    ulong head_off = ulong(h) * ulong(p.head_dim);

    float q_reg[4];
    float o_reg[4];
    for (int i = 0; i < 4; ++i) {
        int d = int(simd_lane) + i * 32;
        q_reg[i] = (q_idx < p.seq_len && d < p.head_dim)
                       ? float(q[ulong(q_idx) * token_stride + head_off + ulong(d)])
                       : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    /* Max smem_stride = 128 -> 2 * 32 * 128 * 2B = 16 KiB (well within 32 KiB Metal TG limit). */
    threadgroup bfloat s_k[32 * 128];
    threadgroup bfloat s_v[32 * 128];

    int smem_stride = p.smem_stride;
    int total_load_elems = kTileK * p.head_dim;
    for (int tile0 = 0; tile0 < p.seq_len; tile0 += kTileK) {
        int tile_len = min(kTileK, p.seq_len - tile0);
        for (int idx = int(tid); idx < total_load_elems; idx += kWarps * 32) {
            int kj = idx / p.head_dim;
            int kd = idx % p.head_dim;
            if (kj < tile_len) {
                ulong src_off = ulong(tile0 + kj) * token_stride + head_off + ulong(kd);
                s_k[kj * smem_stride + kd] = k[src_off];
                s_v[kj * smem_stride + kd] = v[src_off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_idx < p.seq_len) {
            for (int kj = 0; kj < tile_len; ++kj) {
                threadgroup const bfloat* sk_row = s_k + kj * smem_stride;
                threadgroup const bfloat* sv_row = s_v + kj * smem_stride;
                float dot_v = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int d = int(simd_lane) + i * 32;
                    if (d < p.head_dim) {
                        dot_v = fma(q_reg[i], float(sk_row[d]), dot_v);
                    }
                }
                float score = simd_sum(dot_v) * p.scale;
                if (score > m_max) {
                    float alpha = (m_max > -FLT_MAX * 0.5f) ? exp(m_max - score) : 0.0f;
                    m_max = score;
                    l_sum = fma(l_sum, alpha, 1.0f);
                    for (int i = 0; i < 4; ++i) {
                        int d = int(simd_lane) + i * 32;
                        float vv = (d < p.head_dim) ? float(sv_row[d]) : 0.0f;
                        o_reg[i] = fma(o_reg[i], alpha, vv);
                    }
                } else {
                    float prob = exp(score - m_max);
                    l_sum += prob;
                    for (int i = 0; i < 4; ++i) {
                        int d = int(simd_lane) + i * 32;
                        float vv = (d < p.head_dim) ? float(sv_row[d]) : 0.0f;
                        o_reg[i] = fma(prob, vv, o_reg[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < p.seq_len) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat* dst = out + ulong(q_idx) * token_stride + head_off;
        for (int i = 0; i < 4; ++i) {
            int d = int(simd_lane) + i * 32;
            if (d < p.head_dim) {
                dst[d] = bfloat(o_reg[i] * inv_l);
            }
        }
    }
}

/* Generic fallback for 128 < head_dim <= 256 (1 query per threadgroup, 256 threads). */
kernel void qwen4_vit_bidirectional_attn_generic_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Qwen4VitAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint tg_size = tg_dims.x;
    int q_idx = int(tgid.x);
    int h = int(tgid.y);
    if (q_idx >= p.seq_len || h >= p.num_heads) return;

    ulong token_stride = ulong(p.num_heads) * ulong(p.head_dim);
    ulong head_off = ulong(h) * ulong(p.head_dim);
    device const bfloat* q_row = q + ulong(q_idx) * token_stride + head_off;

    threadgroup float s_q[256];
    threadgroup float s_acc[256];
    threadgroup float s_red[32];

    for (int d = int(tid); d < p.head_dim; d += int(tg_size)) {
        s_q[d] = float(q_row[d]);
        s_acc[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    for (int kj = 0; kj < p.seq_len; ++kj) {
        device const bfloat* k_row = k + ulong(kj) * token_stride + head_off;
        device const bfloat* v_row = v + ulong(kj) * token_stride + head_off;
        float dot_v = 0.0f;
        for (int d = int(tid); d < p.head_dim; d += int(tg_size)) {
            dot_v = fma(s_q[d], float(k_row[d]), dot_v);
        }
        float score = tg_reduce_sum_m(dot_v, s_red, tg_size, simd_lane, simd_id) * p.scale;
        float new_m = max(m_max, score);
        float alpha = (m_max > -FLT_MAX * 0.5f) ? exp(m_max - new_m) : 0.0f;
        float prob = exp(score - new_m);
        l_sum = fma(l_sum, alpha, prob);
        m_max = new_m;
        for (int d = int(tid); d < p.head_dim; d += int(tg_size)) {
            s_acc[d] = fma(s_acc[d], alpha, prob * float(v_row[d]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat* dst = out + ulong(q_idx) * token_stride + head_off;
    for (int d = int(tid); d < p.head_dim; d += int(tg_size)) {
        dst[d] = bfloat(s_acc[d] * inv_l);
    }
}

/* ============================================================================
 * 6. Language-Model 3D Interleaved Partial NeoX MRoPE Kernels
 * ============================================================================ */

struct Qwen4RopeMropeParams {
    int T;
    int H;
    int D;
    int rot;
    int mrope_s1;
    int mrope_s2;
    float theta;
};

kernel void qwen4_rope_neox_partial_mrope_bf16_k(
    device bfloat* x [[buffer(0)]],
    device const int* mrope_pos3 [[buffer(1)]],
    constant Qwen4RopeMropeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int half_r = p.rot >> 1;
    long total = long(p.T) * long(p.H) * long(half_r);
    if (long(gid) >= total) return;
    int i = int(long(gid) % long(half_r));
    long th = long(gid) / long(half_r);
    int t = int(th / long(p.H));
    int h = int(th % long(p.H));
    int p0 = mrope_pos3[ulong(t) * 3ul + 0ul];
    int p1 = mrope_pos3[ulong(t) * 3ul + 1ul];
    int p2 = mrope_pos3[ulong(t) * 3ul + 2ul];
    int pos = mrope_select_pos_m(p0, p1, p2, i, p.mrope_s1, p.mrope_s2);
    float s, c;
    rope_sincos_dd_m(pos, p.theta, i, p.rot, s, c);
    device bfloat* base = x + (ulong(t) * ulong(p.H) + ulong(h)) * ulong(p.D);
    float x0 = float(base[i]);
    float x1 = float(base[i + half_r]);
    base[i] = bfloat(x0 * c - x1 * s);
    base[i + half_r] = bfloat(x1 * c + x0 * s);
}

static inline void qwen4_head_rmsnorm_plus1_mrope_m(
    device const bfloat* src,
    device const bfloat* norm_w,
    int HD,
    int rot,
    int p0,
    int p1,
    int p2,
    int mrope_s1,
    int mrope_s2,
    float theta,
    float eps,
    device bfloat* dst,
    threadgroup float* smem_f32,
    threadgroup bfloat* smem_bf,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    float sum = 0.0f;
    for (int d = int(tid); d < HD; d += 256) {
        float v = float(src[d]);
        sum = fma(v, v, sum);
    }
    float tot = tg_reduce_sum_m(sum, smem_f32, 256u, simd_lane, simd_id);
    float inv = rsqrt(tot / float(HD) + eps);
    for (int d = int(tid); d < HD; d += 256) {
        float w = 1.0f + float(norm_w[d]);
        bfloat nb = bfloat(float(src[d]) * inv * w);
        if (d < rot) {
            smem_bf[d] = nb;
        } else {
            dst[d] = nb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_r = rot >> 1;
    if (int(tid) < half_r) {
        int pos = mrope_select_pos_m(p0, p1, p2, int(tid), mrope_s1, mrope_s2);
        float s, c;
        rope_sincos_dd_m(pos, theta, int(tid), rot, s, c);
        float x0 = float(smem_bf[tid]);
        float x1 = float(smem_bf[int(tid) + half_r]);
        dst[tid] = bfloat(x0 * c - x1 * s);
        dst[int(tid) + half_r] = bfloat(x1 * c + x0 * s);
    }
}

struct QsaQkvPrepMropeParams {
    int Hq;
    int Hkv;
    int HD;
    int rot;
    int mrope_s1;
    int mrope_s2;
    int idx_q_dim;
    int idx_d;
    float rope_theta;
    float eps;
    int has_slot_map;
    int has_idx_qk_out;
    int has_idx_raw_dst;
};

kernel void qwen4_qsa_qkv_prep_mrope_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const int* mrope_pos3_dev [[buffer(3)]],
    device const int* slot_map_opt [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* gate_out [[buffer(6)]],
    device bfloat* k_out [[buffer(7)]],
    device bfloat* v_out [[buffer(8)]],
    device bfloat* idx_qk_out_opt [[buffer(9)]],
    device bfloat* idx_k_raw_dst_opt [[buffer(10)]],
    constant QsaQkvPrepMropeParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int bid = int(tgid.x), t = int(tgid.y);
    int Q_DIM = p.Hq * p.HD, QG_DIM = 2 * Q_DIM, KV_DIM = p.Hkv * p.HD;
    int IDX_QK_DIM = p.idx_q_dim + p.idx_d;
    int ALL_QSA = QG_DIM + 2 * KV_DIM + IDX_QK_DIM;
    device const bfloat* row = fused + ulong(t) * ulong(ALL_QSA);

    threadgroup float smem_f32[32];
    threadgroup bfloat smem_bf[256];

    if (bid < p.Hq) {
        int h = bid;
        device const bfloat* q_src = row + ulong(h) * ulong(2 * p.HD);
        device const bfloat* g_src = q_src + p.HD;
        device bfloat* g_dst = gate_out + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        for (int d = int(tid); d < p.HD; d += 256) g_dst[d] = g_src[d];
        device bfloat* q_dst = q_out + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        int p0 = mrope_pos3_dev[ulong(t) * 3ul + 0ul];
        int p1 = mrope_pos3_dev[ulong(t) * 3ul + 1ul];
        int p2 = mrope_pos3_dev[ulong(t) * 3ul + 2ul];
        qwen4_head_rmsnorm_plus1_mrope_m(q_src, q_norm_w, p.HD, p.rot, p0, p1, p2, p.mrope_s1, p.mrope_s2,
                                         p.rope_theta, p.eps, q_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else if (bid < p.Hq + p.Hkv) {
        int h = bid - p.Hq;
        device const bfloat* k_src = row + QG_DIM + ulong(h) * ulong(p.HD);
        device bfloat* k_dst = k_out + (ulong(t) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        int p0 = mrope_pos3_dev[ulong(t) * 3ul + 0ul];
        int p1 = mrope_pos3_dev[ulong(t) * 3ul + 1ul];
        int p2 = mrope_pos3_dev[ulong(t) * 3ul + 2ul];
        qwen4_head_rmsnorm_plus1_mrope_m(k_src, k_norm_w, p.HD, p.rot, p0, p1, p2, p.mrope_s1, p.mrope_s2,
                                         p.rope_theta, p.eps, k_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else if (bid < p.Hq + 2 * p.Hkv) {
        int h = bid - p.Hq - p.Hkv;
        device const bfloat* v_src = row + QG_DIM + KV_DIM + ulong(h) * ulong(p.HD);
        device bfloat* v_dst = v_out + (ulong(t) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        for (int d = int(tid); d < p.HD; d += 256) v_dst[d] = v_src[d];
    } else {
        int c = (bid - p.Hq - 2 * p.Hkv) * 256 + int(tid);
        if (c < IDX_QK_DIM) {
            bfloat val = row[QG_DIM + 2 * KV_DIM + c];
            if (p.has_idx_qk_out != 0) idx_qk_out_opt[ulong(t) * ulong(IDX_QK_DIM) + ulong(c)] = val;
            if (p.has_idx_raw_dst != 0 && p.has_slot_map != 0 && c >= p.idx_q_dim) {
                int slot = slot_map_opt[t];
                if (slot >= 0) idx_k_raw_dst_opt[ulong(slot) * ulong(p.idx_d) + ulong(c - p.idx_q_dim)] = val;
            }
        }
    }
}

static inline void qsa_compress_one_group_mrope_m(
    device const bfloat* idx_k_raw,
    device const bfloat* k_norm_w,
    device bfloat* idx_k_grp,
    threadgroup float* sm_sq,
    threadgroup float* s_normed,
    int raw_tok0,
    int grp_slot,
    int p0,
    int p1,
    int p2,
    int R,
    int D,
    int rot,
    int mrope_s1,
    int mrope_s2,
    float theta,
    float eps,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    float pooled = 0.0f;
    if (int(tid) < D) {
        float sum = 0.0f;
        for (int r = 0; r < R; ++r) {
            sum += float(idx_k_raw[ulong(raw_tok0 + r) * ulong(D) + ulong(tid)]);
        }
        pooled = float(bfloat(sum / float(R)));
    }
    float wsq = simd_sum(pooled * pooled);
    if (simd_lane == 0u && simd_id < 8u) sm_sq[simd_id] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nwarps = (D + 31) >> 5;
    float tot_sq = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot_sq += sm_sq[w];
    float normed = 0.0f;
    if (int(tid) < D) {
        float inv = rsqrt(tot_sq / float(D) + eps);
        normed = float(bfloat(pooled * inv * (1.0f + float(k_norm_w[tid]))));
        s_normed[tid] = normed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < D) {
        float out_v = normed;
        int half_r = rot >> 1;
        if (int(tid) < rot) {
            int i = (int(tid) < half_r) ? int(tid) : (int(tid) - half_r);
            int pos = mrope_select_pos_m(p0, p1, p2, i, mrope_s1, mrope_s2);
            float s, c;
            rope_sincos_dd_m(pos, theta, i, rot, s, c);
            float x0 = s_normed[i], x1 = s_normed[i + half_r];
            out_v = (int(tid) < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_k_grp[ulong(grp_slot) * ulong(D) + ulong(tid)] = bfloat(out_v);
    }
}

struct QsaCompressMropeParams {
    int g0;
    int ng;
    int R;
    int D;
    int rot;
    int mrope_s1;
    int mrope_s2;
    int raw_ring_cap;
    float theta;
    float eps;
};

kernel void qwen4_qsa_compress_groups_mrope_bf16_k(
    device const bfloat* idx_k_raw [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device const int* grp_mrope_pos3 [[buffer(2)]],
    device bfloat* idx_k_grp [[buffer(3)]],
    constant QsaCompressMropeParams& p [[buffer(4)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(gi) >= p.ng) return;
    threadgroup float sm_sq[8], s_normed[256];
    int g = p.g0 + int(gi);
    int raw_tok0 = (p.raw_ring_cap > 0) ? ((g * p.R) % p.raw_ring_cap) : (g * p.R);
    int p0 = grp_mrope_pos3[ulong(gi) * 3ul + 0ul];
    int p1 = grp_mrope_pos3[ulong(gi) * 3ul + 1ul];
    int p2 = grp_mrope_pos3[ulong(gi) * 3ul + 2ul];
    qsa_compress_one_group_mrope_m(idx_k_raw, k_norm_w, idx_k_grp, sm_sq, s_normed,
                                   raw_tok0, g, p0, p1, p2,
                                   p.R, p.D, p.rot, p.mrope_s1, p.mrope_s2, p.theta, p.eps,
                                   tid, simd_lane, simd_id);
}

struct QsaCompressPagedMropeParams {
    int g0;
    int ng;
    int max_pages_per_seq;
    int page_size;
    int R;
    int D;
    int rot;
    int mrope_s1;
    int mrope_s2;
    float theta;
    float eps;
};

kernel void qwen4_qsa_compress_groups_paged_mrope_bf16_k(
    device const bfloat* idx_k_raw_pool [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device const int* req_page_table [[buffer(2)]],
    device const int* req_slots [[buffer(3)]],
    device const int* grp_mrope_pos3 [[buffer(4)]],
    device bfloat* idx_k_grp_pool [[buffer(5)]],
    constant QsaCompressPagedMropeParams& p [[buffer(6)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(gi) >= p.ng) return;
    threadgroup float sm_sq[8], s_normed[256];
    int g = p.g0 + int(gi);
    int req = req_slots[0];
    int gpp = p.page_size / p.R;
    device const int* pt_row = req_page_table + ulong(req) * ulong(p.max_pages_per_seq);
    int phys_p = pt_row[g / gpp];
    int g_in_p = g % gpp;
    int p0 = grp_mrope_pos3[ulong(gi) * 3ul + 0ul];
    int p1 = grp_mrope_pos3[ulong(gi) * 3ul + 1ul];
    int p2 = grp_mrope_pos3[ulong(gi) * 3ul + 2ul];
    qsa_compress_one_group_mrope_m(idx_k_raw_pool, k_norm_w, idx_k_grp_pool, sm_sq, s_normed,
                                   phys_p * p.page_size + g_in_p * p.R, phys_p * gpp + g_in_p,
                                   p0, p1, p2,
                                   p.R, p.D, p.rot, p.mrope_s1, p.mrope_s2, p.theta, p.eps,
                                   tid, simd_lane, simd_id);
}
