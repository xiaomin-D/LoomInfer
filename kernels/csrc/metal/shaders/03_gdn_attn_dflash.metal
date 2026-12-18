/* ============================================================================
 * 2. Causal Depthwise Conv1D + Gated DeltaNet Recurrent Rule
 * ============================================================================ */

struct Conv1dParams {
    int T;
    int C;
    int K;
    int dil;
    int apply_silu;
};

static inline void causal_conv1d_impl(
    device const bfloat* x,
    device const bfloat* w,
    device const bfloat* st_in,
    device bfloat* st_out,
    device bfloat* out,
    int c, int t0, int t1, int C, int K, int dil, int apply_silu)
{
    int slen = (K - 1) * dil;
    float buf[16];
    for (int i = 0; i < slen; ++i) buf[i] = float(st_in[i]);
    float wf[8];
    for (int k = 0; k < K; ++k) wf[k] = float(w[ulong(c) * ulong(K) + ulong(k)]);

    for (int t = t0; t < t1; ++t) {
        float xt = float(x[ulong(t) * ulong(C) + ulong(c)]);
        float acc = xt * wf[K - 1];
        for (int k = 0; k < K - 1; ++k) {
            int lag = (K - 1 - k) * dil;
            acc += buf[slen - lag] * wf[k];
        }
        if (apply_silu) acc = silu_f(acc);
        out[ulong(t) * ulong(C) + ulong(c)] = bfloat(acc);
        for (int i = 0; i < slen - 1; ++i) buf[i] = buf[i + 1];
        if (slen > 0) buf[slen - 1] = xt;
    }
    for (int i = 0; i < slen; ++i) st_out[i] = bfloat(buf[i]);
}

struct SplitGdnConv1dK4Params {
    int T;
    int CD;
    int VD;
    int Hv;
    int apply_silu;
    int has_save;
};

/* Fused split_gdn_in + pooled causal_conv1d(K=4, dil=1, SiLU) in 1 dispatch (-30 launches/step on DFlash2 K=7!).
 * Exact 0-ULP accumulation order matching causal_conv1d_impl! */
kernel void split_gdn_conv1d_k4_pooled_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device const bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_state_pool [[buffer(2)]],
    device const int* state_in_slots [[buffer(3)]],
    device const int* state_out_slots [[buffer(4)]],
    device const int* cu_tokens [[buffer(5)]],
    device bfloat* qkv_save_opt [[buffer(6)]],
    device bfloat* qkv_conv_out [[buffer(7)]],
    device bfloat* z_out [[buffer(8)]],
    device bfloat* b_out [[buffer(9)]],
    device bfloat* a_out [[buffer(10)]],
    constant SplitGdnConv1dK4Params& p [[buffer(11)]],
    uint col [[thread_position_in_grid]])
{
    int total_cols = p.CD + p.VD + 2 * p.Hv;
    int c = int(col);
    if (c >= total_cols) return;
    int t0 = cu_tokens[0];
    int t1 = cu_tokens[1];
    if (t1 <= t0) return;

    if (c < p.CD) {
        ulong slot_elems = ulong(p.CD) * 3ul;
        device const bfloat* st_in = conv_state_pool + ulong(state_in_slots[0]) * slot_elems + ulong(c) * 3ul;
        device bfloat* st_out = conv_state_pool + ulong(state_out_slots[0]) * slot_elems + ulong(c) * 3ul;
        float b0 = float(st_in[0]);
        float b1 = float(st_in[1]);
        float b2 = float(st_in[2]);
        device const bfloat* wc = conv_w + ulong(c) * 4ul;
        float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);
        for (int t = t0; t < t1; ++t) {
            bfloat x_raw = fused[ulong(t) * ulong(total_cols) + ulong(c)];
            if (p.has_save != 0) {
                qkv_save_opt[ulong(t) * ulong(p.CD) + ulong(c)] = x_raw;
            }
            float xt = float(x_raw);
            float acc = xt * w3;
            acc += b0 * w0;
            acc += b1 * w1;
            acc += b2 * w2;
            if (p.apply_silu != 0) acc = silu_f(acc);
            qkv_conv_out[ulong(t) * ulong(p.CD) + ulong(c)] = bfloat(acc);
            b0 = b1;
            b1 = b2;
            b2 = xt;
        }
        st_out[0] = bfloat(b0);
        st_out[1] = bfloat(b1);
        st_out[2] = bfloat(b2);
    } else if (c < p.CD + p.VD) {
        int zc = c - p.CD;
        for (int t = t0; t < t1; ++t) {
            z_out[ulong(t) * ulong(p.VD) + ulong(zc)] = fused[ulong(t) * ulong(total_cols) + ulong(c)];
        }
    } else if (c < p.CD + p.VD + p.Hv) {
        int h = c - (p.CD + p.VD);
        for (int t = t0; t < t1; ++t) {
            b_out[ulong(t) * ulong(p.Hv) + ulong(h)] = fused[ulong(t) * ulong(total_cols) + ulong(c)];
        }
    } else {
        int h = c - (p.CD + p.VD + p.Hv);
        for (int t = t0; t < t1; ++t) {
            a_out[ulong(t) * ulong(p.Hv) + ulong(h)] = fused[ulong(t) * ulong(total_cols) + ulong(c)];
        }
    }
}

kernel void causal_conv1d_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* state [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Conv1dParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]])
{
    if (int(c) >= p.C) return;
    device bfloat* st = state + ulong(c) * ulong((p.K - 1) * p.dil);
    causal_conv1d_impl(x, w, st, st, out, int(c), 0, p.T, p.C, p.K, p.dil, p.apply_silu);
}

struct DeltaNetParams {
    int T;
    int Hk;
    int Hv;
    int Dk;
    int Dv;
    float eps;
};

/* 0-Barrier 1-SIMD-Group 16-Way Split-Dv Register-Resident Gated DeltaNet (512 TGs, 32 floats/lane!).
 * Exact port of SM120 reg_warp kernel: zero threadgroup_barriers, 2-step simd_shuffle_xor reduce, 0-ULP T=1..8! */
template <bool CHECK_EMIT>
static inline void gated_delta_rule_reg_warp_impl(
    device const bfloat* mixed_qkv,
    device const bfloat* a_in,
    device const bfloat* b_in,
    device const bfloat* a_log,
    device const bfloat* dt_bias,
    device const float* S_in,
    device float* S_out,
    device bfloat* out,
    threadgroup float* sq,
    threadgroup float* sk,
    int hv, int dv, int Hk, int Hv, int t0, int t1, int emit_out, float eps,
    uint lane)
{
    int hk = hv / (Hv / Hk);
    int conv_dim = 2 * Hk * 128 + Hv * 128;
    int rg = int(lane >> 3);
    int j_base = rg * 32;

    float sr[32];
    for (int r = 0; r < 32; ++r) sr[r] = S_in[(j_base + r) * 128];

    float a_exp = exp(float(a_log[hv]));
    float dt_b = float(dt_bias[hv]);
    float q_scale = rsqrt(128.0f);
    bool do_emit = (!CHECK_EMIT) || (emit_out != 0);

    for (int t = t0; t < t1; ++t) {
        device const bfloat* row = mixed_qkv + ulong(t) * ulong(conv_dim);
        device const bfloat* qr = row + hk * 128;
        device const bfloat* kr = row + Hk * 128 + hk * 128;

        float q0 = do_emit ? float(qr[lane]) : 0.0f;
        float q1 = do_emit ? float(qr[lane + 32u]) : 0.0f;
        float q2 = do_emit ? float(qr[lane + 64u]) : 0.0f;
        float q3 = do_emit ? float(qr[lane + 96u]) : 0.0f;
        float k0 = float(kr[lane]);
        float k1 = float(kr[lane + 32u]);
        float k2 = float(kr[lane + 64u]);
        float k3 = float(kr[lane + 96u]);

        float q2_sum = do_emit ? simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3)))) : 0.0f;
        float k2_sum = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
        float inv_q = do_emit ? (rsqrt(q2_sum + eps) * q_scale) : 0.0f;
        float inv_k = rsqrt(k2_sum + eps);

        if (do_emit) {
            sq[lane] = q0 * inv_q;
            sq[lane + 32u] = q1 * inv_q;
            sq[lane + 64u] = q2 * inv_q;
            sq[lane + 96u] = q3 * inv_q;
        }
        sk[lane] = k0 * inv_k;
        sk[lane + 32u] = k1 * inv_k;
        sk[lane + 64u] = k2 * inv_k;
        sk[lane + 96u] = k3 * inv_k;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float g = -a_exp * softplus_f(float(a_in[t * Hv + hv]) + dt_b);
        float decay = exp(g);
        float beta = sigmoid_f(float(b_in[t * Hv + hv]));

        float kv_part = 0.0f;
        for (int r = 0; r < 32; ++r) {
            sr[r] *= decay;
            kv_part = fma(sr[r], sk[j_base + r], kv_part);
        }
        float kv_mem = kv_part + simd_shuffle_xor(kv_part, ushort(8));
        kv_mem += simd_shuffle_xor(kv_mem, ushort(16));

        float vv = float(row[2 * Hk * 128 + hv * 128 + dv]);
        float delta = (vv - kv_mem) * beta;

        if (do_emit) {
            float o_part = 0.0f;
            for (int r = 0; r < 32; ++r) {
                sr[r] = fma(sk[j_base + r], delta, sr[r]);
                o_part = fma(sr[r], sq[j_base + r], o_part);
            }
            float o_mem = o_part + simd_shuffle_xor(o_part, ushort(8));
            o_mem += simd_shuffle_xor(o_mem, ushort(16));
            if (rg == 0) {
                out[(ulong(t) * ulong(Hv) + ulong(hv)) * 128ul + ulong(dv)] = bfloat(o_mem);
            }
        } else {
            for (int r = 0; r < 32; ++r) sr[r] = fma(sk[j_base + r], delta, sr[r]);
        }
    }
    for (int r = 0; r < 32; ++r) S_out[(j_base + r) * 128] = sr[r];
}

kernel void gated_delta_rule_reg_warp_bf16_k(
    device const bfloat* mixed_qkv [[buffer(0)]],
    device const bfloat* a_in [[buffer(1)]],
    device const bfloat* b_in [[buffer(2)]],
    device const bfloat* a_log [[buffer(3)]],
    device const bfloat* dt_bias [[buffer(4)]],
    device const float* state_in_f32 [[buffer(5)]],
    device float* state_out_f32 [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant DeltaNetParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int hv = int(tgid.x), dv_chunk = int(tgid.y);
    if (hv >= p.Hv || dv_chunk >= 16) return;
    threadgroup float sq[128], sk[128];
    int dv = dv_chunk * 8 + int(lane & 7u);
    ulong s_off = ulong(hv) * 16384ul + ulong(dv);
    gated_delta_rule_reg_warp_impl<false>(
        mixed_qkv, a_in, b_in, a_log, dt_bias,
        state_in_f32 + s_off, state_out_f32 + s_off, out, sq, sk,
        hv, dv, p.Hk, p.Hv, 0, p.T, 1, p.eps, lane);
}

/* ============================================================================
 * 3. QSA Attention: Split Q/Gate, NeoX Partial RoPE, GQA Causal/Sparse Attn & Indexer
 * ============================================================================ */

struct SplitQGateParams {
    int T;
    int H;
    int D;
};

kernel void split_q_gate_bf16_k(
    device const bfloat* src [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* g_out [[buffer(2)]],
    constant SplitQGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.T) * long(p.H) * long(p.D);
    if (long(gid) >= total) return;
    int d = int(long(gid) % long(p.D));
    long th = long(gid) / long(p.D);
    q_out[gid] = src[ulong(th) * ulong(2 * p.D) + ulong(d)];
    g_out[gid] = src[ulong(th) * ulong(2 * p.D) + ulong(p.D + d)];
}

struct RopePartialParams {
    int T;
    int H;
    int D;
    int rot;
    float theta;
};

/* Double-float (hi+lo FP32, ~46-bit mantissa) RoPE sin/cos for 1M+ context accuracy matching CUDA FP64. */
static inline float2 dd_two_sum_m(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

static inline float2 dd_two_prod_m(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

static inline float2 dd_add_m(float2 a, float2 b) {
    float2 s = dd_two_sum_m(a.x, b.x);
    return dd_two_sum_m(s.x, s.y + a.y + b.y);
}

static inline float2 dd_mul_m(float2 a, float2 b) {
    float2 p = dd_two_prod_m(a.x, b.x);
    return dd_two_sum_m(p.x, p.y + a.x * b.y + a.y * b.x);
}

static inline float2 dd_exp_m(float2 x) {
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.6931471824645996f;
    constexpr float kLn2Lo = -1.9046542121259336e-09f;
    float kf = rint(x.x * kInvLn2);
    float2 p = dd_two_prod_m(-kf, kLn2Hi);
    float2 r = dd_add_m(x, dd_two_sum_m(p.x, p.y - kf * kLn2Lo));
    float r0 = r.x;
    float tail = fma(fma(fma(1.0f / 362880.0f, r0, 1.0f / 40320.0f), r0, 1.0f / 5040.0f), r0, 1.0f / 720.0f);
    float2 acc = float2(tail, 0.0f);
    acc = dd_add_m(dd_mul_m(acc, r), float2(0.008333333767950535f, -4.34617203337595e-10f));
    acc = dd_add_m(dd_mul_m(acc, r), float2(0.0416666679084301f, -1.2417634698280722e-09f));
    acc = dd_add_m(dd_mul_m(acc, r), float2(0.1666666716337204f, -4.967053879312289e-09f));
    acc = dd_add_m(dd_mul_m(acc, r), float2(0.5f, 0.0f));
    acc = dd_add_m(dd_mul_m(acc, r), float2(1.0f, 0.0f));
    acc = dd_add_m(dd_mul_m(acc, r), float2(1.0f, 0.0f));
    int ki = int(kf);
    return float2(ldexp(acc.x, ki), ldexp(acc.y, ki));
}

static inline void rope_sincos_dd_m(int pos_i, float theta, int i, int rot, thread float& s, thread float& c) {
    float2 inv_f = float2(1.0f, 0.0f);
    if (i != 0) {
        float y0 = log(theta);
        float2 ey = dd_exp_m(float2(y0, 0.0f));
        float2 diff = dd_add_m(float2(theta, 0.0f), float2(-ey.x, -ey.y));
        float2 ln_t = dd_two_sum_m(y0, (diff.x + diff.y) / ey.x);
        float num = float(-2 * i);
        float r_hi = num / float(rot);
        float r_lo = fma(-r_hi, float(rot), num) / float(rot);
        inv_f = dd_exp_m(dd_mul_m(ln_t, float2(r_hi, r_lo)));
    }
    float2 ang = dd_mul_m(float2(float(pos_i), 0.0f), inv_f);
    constexpr float kInvTwoPi = 0.15915494309189535f;
    constexpr float kTwoPiHi = 6.2831854820251465f;
    constexpr float kTwoPiLo = -1.7484555314695172e-07f;
    constexpr float kTwoPi3  = -7.105427357601002e-15f;
    float kf = rint(ang.x * kInvTwoPi);
    float2 p = dd_two_prod_m(-kf, kTwoPiHi);
    float2 red = dd_add_m(ang, dd_two_sum_m(p.x, p.y - kf * kTwoPiLo));
    red = dd_add_m(red, float2(-kf * kTwoPi3, 0.0f));
    float a = red.x + red.y;
    s = sin(a);
    c = cos(a);
}

kernel void rope_neox_partial_bf16_k(
    device bfloat* x [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    constant RopePartialParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int half_r = p.rot / 2;
    long total = long(p.T) * long(p.H) * long(half_r);
    if (long(gid) >= total) return;
    int i = int(long(gid) % long(half_r));
    long th = long(gid) / long(half_r);
    int t = int(th / long(p.H));
    int h = int(th % long(p.H));
    float s, c;
    rope_sincos_dd_m(positions[t], p.theta, i, p.rot, s, c);
    device bfloat* base = x + (ulong(t) * ulong(p.H) + ulong(h)) * ulong(p.D);
    float x0 = float(base[i]);
    float x1 = float(base[i + half_r]);
    base[i] = bfloat(x0 * c - x1 * s);
    base[i + half_r] = bfloat(x1 * c + x0 * s);
}

struct GqaAttnParams {
    int T;
    int kv_len;
    int Hq;
    int Hkv;
    int D;
    int has_topk;
    int topk_w;
    float scale;
};

static inline int map_paged_slot_m(device const int* pt_row, int kp, int page_size) {
    if (page_size == 16) return (pt_row[kp >> 4] << 4) | (kp & 15);
    return pt_row[kp / page_size] * page_size + (kp % page_size);
}

/* Shared 8-SG deterministic online-softmax merge for D=256 (or D=128) FlashDecoding heads. */
template <int D_OUT>
static inline void gqa_merge_sg_m(
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    float m_cur, float l_cur, float4 o0, float4 o1,
    int d_off0, int d_off1,
    uint tid, uint simd_lane, uint simd_id, uint n_sg,
    device bfloat* out_row)
{
    if (simd_lane == 0u) { sm_m[simd_id] = m_cur; sm_l[simd_id] = l_cur; }
    threadgroup float* so = sm_o + simd_id * uint(D_OUT);
    so[d_off0 + 0] = o0.x; so[d_off0 + 1] = o0.y; so[d_off0 + 2] = o0.z; so[d_off0 + 3] = o0.w;
    if (D_OUT == 256) {
        so[d_off1 + 0] = o1.x; so[d_off1 + 1] = o1.y; so[d_off1 + 2] = o1.z; so[d_off1 + 3] = o1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < D_OUT) {
        float gm = -FLT_MAX;
        for (uint s = 0u; s < n_sg; ++s) gm = max(gm, sm_m[s]);
        float gl = 0.0f, go = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) {
            if (sm_l[s] > 0.0f) {
                float w = exp(sm_m[s] - gm);
                gl = fma(sm_l[s], w, gl);
                go = fma(sm_o[s * uint(D_OUT) + tid], w, go);
            }
        }
        out_row[tid] = bfloat((gl > 0.0f) ? (go / gl) : 0.0f);
    }
}

/* Unified Zero-barrier FlashDecoding GQA Attention (BF16 / Group-32 FP8, Linear / Paged).
 * Preserves exact per-lane mapping & 8-SG deterministic merge -> 100% 0-ULP SPEC-EXACT! */
template <bool IS_FP8, bool IS_PAGED>
static inline void gqa_attn_decode_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* pt_row,
    int page_size,
    device const int* topk,
    device bfloat* out,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    int hq, int t, int pos, int Hq, int Hkv, int D,
    int kv_len, bool use_topk, int topk_w, float scale,
    uint tid, uint n_sg, uint simd_lane, uint simd_id)
{
    int hkv = hq / (Hq / Hkv);
    int n_cand = use_topk ? topk_w : (IS_PAGED ? (pos + 1) : min(kv_len, pos + 1));
    device const bfloat* qr = q + (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);
    device bfloat* out_row = out + (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);

    if (IS_PAGED || D == 256) {
        device const bfloat4* qr4 = (device const bfloat4*)qr;
        int l = int(simd_lane);
        int g = l >> 2;
        int i0 = IS_FP8 ? (l * 2) : l;
        int i1 = IS_FP8 ? (l * 2 + 1) : (l + 32);
        float4 q0 = float4(qr4[i0]) * scale;
        float4 q1 = float4(qr4[i1]) * scale;

        float m_cur = -FLT_MAX, l_cur = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);

        for (int ci = int(simd_id); ci < n_cand; ci += int(n_sg)) {
            int kp = use_topk ? topk[ulong(t) * ulong(topk_w) + ulong(ci)] : ci;
            if (kp < 0 || kp > pos || (!IS_PAGED && kp >= kv_len)) continue;
            int slot = IS_PAGED ? map_paged_slot_m(pt_row, kp, page_size) : kp;
            ulong head_row = ulong(slot) * ulong(Hkv) + ulong(hkv);
            ulong kv_off = head_row * 256ul;

            float sc, vsc = 1.0f;
            float4 v0, v1;
            if (IS_FP8) {
                ulong sf_off = head_row * 8ul + ulong(g);
                uint2 k8 = ((device const uint2*)(k_fp8 + kv_off))[l];
                float ksc = float(k_sf[sf_off]);
                half4 k0 = decode_fp8x4_h_raw(k8.x), k1 = decode_fp8x4_h_raw(k8.y);
                sc = simd_sum((dot(q0, float4(k0)) + dot(q1, float4(k1))) * ksc);
                uint2 v8 = ((device const uint2*)(v_fp8 + kv_off))[l];
                vsc = float(v_sf[sf_off]);
                v0 = float4(decode_fp8x4_h_raw(v8.x));
                v1 = float4(decode_fp8x4_h_raw(v8.y));
            } else {
                device const bfloat4* kr4 = (device const bfloat4*)(k_bf16 + kv_off);
                device const bfloat4* vr4 = (device const bfloat4*)(v_bf16 + kv_off);
                sc = simd_sum(dot(q0, float4(kr4[i0])) + dot(q1, float4(kr4[i1])));
                v0 = float4(vr4[i0]); v1 = float4(vr4[i1]);
            }
            float m_new = max(m_cur, sc);
            float exp_old = (m_cur == -FLT_MAX) ? 0.0f : exp(m_cur - m_new);
            float exp_new = exp(sc - m_new);
            float wv = IS_FP8 ? (exp_new * vsc) : exp_new;
            l_cur = fma(l_cur, exp_old, exp_new);
            o0 = fma(v0, wv, o0 * exp_old);
            o1 = fma(v1, wv, o1 * exp_old);
            m_cur = m_new;
        }

        gqa_merge_sg_m<256>(sm_m, sm_l, sm_o, m_cur, l_cur, o0, o1,
                            i0 * 4, i1 * 4, tid, simd_lane, simd_id, n_sg, out_row);
        return;
    }

    /* Generic fallback for D != 256 (linear only; reuses caller TG buffers) */
    threadgroup float* sq = sm_o;
    threadgroup float* smem = sm_m;
    if (int(tid) < D) sq[tid] = float(qr[tid]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int ng = D >> 5;
    float m_cur = -FLT_MAX, l_cur = 0.0f, o_acc = 0.0f;
    for (int ci = 0; ci < n_cand; ++ci) {
        int kp = use_topk ? topk[ulong(t) * ulong(topk_w) + ulong(ci)] : ci;
        if (kp < 0 || kp > pos || kp >= kv_len) continue;
        ulong head_row = ulong(kp) * ulong(Hkv) + ulong(hkv);
        float kv = 0.0f, vv = 0.0f;
        if (int(tid) < D) {
            if (IS_FP8) {
                int g = int(tid) >> 5;
                kv = decode_fp8_scaled(k_fp8[head_row * ulong(D) + ulong(tid)]) * float(k_sf[head_row * ulong(ng) + ulong(g)]);
                vv = decode_fp8_scaled(v_fp8[head_row * ulong(D) + ulong(tid)]) * float(v_sf[head_row * ulong(ng) + ulong(g)]);
            } else {
                kv = float(k_bf16[head_row * ulong(D) + ulong(tid)]);
                vv = float(v_bf16[head_row * ulong(D) + ulong(tid)]);
            }
        }
        float dotv = simd_sum((int(tid) < D) ? (sq[tid] * kv) : 0.0f);
        float sc = tg_reduce_sum_m(dotv, smem, n_sg * 32u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_cur, sc);
        float exp_old = (m_cur == -FLT_MAX) ? 0.0f : exp(m_cur - m_new);
        float exp_new = exp(sc - m_new);
        l_cur = fma(l_cur, exp_old, exp_new);
        if (int(tid) < D) o_acc = fma(o_acc, exp_old, exp_new * vv);
        m_cur = m_new;
    }
    if (int(tid) < D) out_row[tid] = bfloat((l_cur > 0.0f) ? (o_acc / l_cur) : 0.0f);
}

/* Unified 2-Head GQA-Grouped FlashDecoding (BF16 / Group-32 FP8, D == 256, (Hq/Hkv) % 2 == 0). */
template <bool IS_FP8>
static inline void gqa_attn_gqa2_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* q_pos,
    device const int* topk,
    device bfloat* out,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    constant GqaAttnParams& p,
    uint2 tgid, uint tid, uint2 tg_size2, uint simd_lane, uint simd_id)
{
    int hq0 = int(tgid.x) * 2, t = int(tgid.y);
    if (hq0 >= p.Hq || t >= p.T) return;
    int hkv = hq0 / (p.Hq / p.Hkv);
    int pos = q_pos[t];
    int n_cand = p.has_topk ? p.topk_w : min(p.kv_len, pos + 1);
    uint n_sg = (tg_size2.x + 31u) / 32u;

    device const bfloat4* q0r = (device const bfloat4*)(q + (ulong(t) * ulong(p.Hq) + ulong(hq0)) * 256ul);
    device const bfloat4* q1r = (device const bfloat4*)(q + (ulong(t) * ulong(p.Hq) + ulong(hq0 + 1)) * 256ul);
    int l = int(simd_lane), g = l >> 2;
    int i0 = IS_FP8 ? (l * 2) : l;
    int i1 = IS_FP8 ? (l * 2 + 1) : (l + 32);
    float4 qa0 = float4(q0r[i0]) * p.scale, qa1 = float4(q0r[i1]) * p.scale;
    float4 qb0 = float4(q1r[i0]) * p.scale, qb1 = float4(q1r[i1]) * p.scale;

    float ma = -FLT_MAX, la = 0.0f; float4 oa0 = float4(0.0f), oa1 = float4(0.0f);
    float mb = -FLT_MAX, lb = 0.0f; float4 ob0 = float4(0.0f), ob1 = float4(0.0f);

    for (int ci = int(simd_id); ci < n_cand; ci += int(n_sg)) {
        int kp = p.has_topk ? topk[ulong(t) * ulong(p.topk_w) + ulong(ci)] : ci;
        if (kp < 0 || kp > pos || kp >= p.kv_len) continue;
        ulong head_row = ulong(kp) * ulong(p.Hkv) + ulong(hkv);
        ulong kv_off = head_row * 256ul;

        float4 k0, k1, v0, v1;
        float ksc = 1.0f, vsc = 1.0f;
        if (IS_FP8) {
            ulong sf_off = head_row * 8ul + ulong(g);
            uint2 k8 = ((device const uint2*)(k_fp8 + kv_off))[l];
            ksc = float(k_sf[sf_off]);
            k0 = float4(decode_fp8x4_h_raw(k8.x)); k1 = float4(decode_fp8x4_h_raw(k8.y));
            uint2 v8 = ((device const uint2*)(v_fp8 + kv_off))[l];
            vsc = float(v_sf[sf_off]);
            v0 = float4(decode_fp8x4_h_raw(v8.x)); v1 = float4(decode_fp8x4_h_raw(v8.y));
        } else {
            device const bfloat4* kr4 = (device const bfloat4*)(k_bf16 + kv_off);
            device const bfloat4* vr4 = (device const bfloat4*)(v_bf16 + kv_off);
            k0 = float4(kr4[i0]); k1 = float4(kr4[i1]);
            v0 = float4(vr4[i0]); v1 = float4(vr4[i1]);
        }

        float sca = simd_sum((dot(qa0, k0) + dot(qa1, k1)) * ksc);
        float scb = simd_sum((dot(qb0, k0) + dot(qb1, k1)) * ksc);

        float ma_n = max(ma, sca);
        float ea_o = (ma == -FLT_MAX) ? 0.0f : exp(ma - ma_n), ea_n = exp(sca - ma_n);
        float wva = IS_FP8 ? (ea_n * vsc) : ea_n;
        la = fma(la, ea_o, ea_n); oa0 = fma(v0, wva, oa0 * ea_o); oa1 = fma(v1, wva, oa1 * ea_o); ma = ma_n;

        float mb_n = max(mb, scb);
        float eb_o = (mb == -FLT_MAX) ? 0.0f : exp(mb - mb_n), eb_n = exp(scb - mb_n);
        float wvb = IS_FP8 ? (eb_n * vsc) : eb_n;
        lb = fma(lb, eb_o, eb_n); ob0 = fma(v0, wvb, ob0 * eb_o); ob1 = fma(v1, wvb, ob1 * eb_o); mb = mb_n;
    }

    gqa_merge_sg_m<256>(sm_m, sm_l, sm_o, ma, la, oa0, oa1, i0 * 4, i1 * 4,
                        tid, simd_lane, simd_id, n_sg,
                        out + (ulong(t) * ulong(p.Hq) + ulong(hq0)) * 256ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gqa_merge_sg_m<256>(sm_m, sm_l, sm_o, mb, lb, ob0, ob1, i0 * 4, i1 * 4,
                        tid, simd_lane, simd_id, n_sg,
                        out + (ulong(t) * ulong(p.Hq) + ulong(hq0 + 1)) * 256ul);
}

kernel void gqa_attn_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant GqaAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T) return;
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    gqa_attn_decode_impl<false, false>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, nullptr, 1,
        topk, out, sm_m, sm_l, sm_o, hq, t, q_pos[t], p.Hq, p.Hkv, p.D, p.kv_len,
        p.has_topk != 0, p.topk_w, p.scale, tid, (tg_size2.x + 31u) / 32u, simd_lane, simd_id);
}

kernel void gqa_attn_bf16_gqa2_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant GqaAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    gqa_attn_gqa2_impl<false>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, q_pos, topk, out,
        sm_m, sm_l, sm_o, p, tgid, tid, tg_size2, simd_lane, simd_id);
}

struct QuantScatterKvFp8Params {
    int T;
    int Hkv;
    int D;
};

/* Quantize BF16 K[T, Hkv, D] & V[T, Hkv, D] -> Group-32 FP8 E4M3 + FP16 (real_scale * 256.0)
 * and scatter into cache[positions[t], Hkv, D] in 1 zero-barrier dispatch! */
kernel void quantize_scatter_kv_fp8_k(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    device uchar* k_fp8 [[buffer(3)]],
    device half* k_sf [[buffer(4)]],
    device uchar* v_fp8 [[buffer(5)]],
    device half* v_sf [[buffer(6)]],
    constant QuantScatterKvFp8Params& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int g = int(tgid.x), hkv = int(tgid.y), t = int(tgid.z);
    int ng = p.D >> 5;
    if (g >= ng || hkv >= p.Hkv || t >= p.T) return;
    int pos = positions[t];
    if (pos < 0) return;

    ulong src_off = (ulong(t) * ulong(p.Hkv) + ulong(hkv)) * ulong(p.D) + ulong(g * 32 + int(lane));
    ulong dst_off = (ulong(pos) * ulong(p.Hkv) + ulong(hkv)) * ulong(p.D) + ulong(g * 32 + int(lane));
    ulong sf_off  = (ulong(pos) * ulong(p.Hkv) + ulong(hkv)) * ulong(ng) + ulong(g);

    float kv = float(k_in[src_off]), vv = float(v_in[src_off]);
    float k_amax = simd_max(fabs(kv)), v_amax = simd_max(fabs(vv));
    half k_sf_h = half((k_amax > 0.0f) ? (k_amax * (256.0f / 448.0f)) : 256.0f);
    half v_sf_h = half((v_amax > 0.0f) ? (v_amax * (256.0f / 448.0f)) : 256.0f);
    float k_sc = float(k_sf_h) * (1.0f / 256.0f), v_sc = float(v_sf_h) * (1.0f / 256.0f);
    float k_inv = (k_amax > 0.0f && k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    float v_inv = (v_amax > 0.0f && v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    k_fp8[dst_off] = encode_fp8_e4m3_rn(kv * k_inv);
    v_fp8[dst_off] = encode_fp8_e4m3_rn(vv * v_inv);
    if (lane == 0u) { k_sf[sf_off] = k_sf_h; v_sf[sf_off] = v_sf_h; }
}

kernel void gqa_attn_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device const int* topk [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant GqaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T) return;
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    gqa_attn_decode_impl<true, false>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, nullptr, 1,
        topk, out, sm_m, sm_l, sm_o, hq, t, q_pos[t], p.Hq, p.Hkv, p.D, p.kv_len,
        p.has_topk != 0, p.topk_w, p.scale, tid, (tg_size2.x + 31u) / 32u, simd_lane, simd_id);
}

kernel void gqa_attn_fp8_gqa2_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device const int* topk [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant GqaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    gqa_attn_gqa2_impl<true>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, q_pos, topk, out,
        sm_m, sm_l, sm_o, p, tgid, tid, tg_size2, simd_lane, simd_id);
}

/* ============================================================================
 * 3b. Metal 4 GQA-8 Split-K Long-Context Decode Attention (D == 256, Hq == Hkv * 8)
 *
 * Cuts KV DRAM traffic 4x vs gqa2 (loads each K/V row ONCE into threadgroup memory
 * for all 8 Q heads) and scales threadgroup occupancy from 8 to 32..256 TGs on Apple Silicon.
 * Deterministic ascending split-K merge guarantees 100% 0-ULP T=1 == T=8 parity.
 * ============================================================================ */
struct GqaSplitKParams {
    int T;
    int kv_len;
    int Hq;
    int Hkv;
    int D;
    int has_topk;
    int topk_w;
    int split_k;
    float scale;
};

template <bool IS_FP8, bool IS_PAGED>
static inline void gqa_attn_d256_gqa8_splitk_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* pt_row,
    int page_size,
    int sparse_budget,
    device const int* q_pos,
    device const int* topk,
    device float* partial_ws,
    threadgroup float (*sk)[256],
    threadgroup float (*sv)[256],
    threadgroup int* s_valid,
    int T, int kv_len, int Hq, int Hkv, int has_topk, int topk_w, int split_k, float scale,
    uint3 tgid, uint simd_lane, uint simd_id)
{
    int hkv = int(tgid.x), sp = int(tgid.y), t = int(tgid.z);
    if (hkv >= Hkv || sp >= split_k || t >= T) return;
    int pos = q_pos[t];
    bool use_topk = IS_PAGED
                        ? (has_topk != 0 && topk_w > 0 && (sparse_budget <= 0 || (pos + 1) > sparse_budget))
                        : (has_topk != 0);
    int n_cand = (pos < 0) ? 0 : (use_topk ? topk_w : (IS_PAGED ? (pos + 1) : max(0, min(kv_len, pos + 1))));
    int stride = split_k * 4;

    /* Each of the 8 SIMDgroups owns 1 Q head (hq = hkv * 8 + simd_id), 8 dims/lane (256 total). */
    int hq = hkv * 8 + int(simd_id);
    int l = int(simd_lane);
    int i0 = l * 2, i1 = l * 2 + 1;
    device const bfloat4* qr = (device const bfloat4*)(q + (ulong(t) * ulong(Hq) + ulong(hq)) * 256ul);
    float4 q0 = float4(qr[i0]) * scale;
    float4 q1 = float4(qr[i1]) * scale;

    float m_cur = -FLT_MAX, l_cur = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    int b_sg = int(simd_id >> 1);       /* 0..3: token within 4-token wave */
    bool is_v_sg = ((simd_id & 1u) != 0u);
    int g_sf = l >> 2;                  /* 0..7: group-32 scale index */
    int d_base = l * 8;

    /* Fixed-stride 4-token wave partition (ci0 = sp*4 + k*split_k*4):
     * 100% invariant to n_cand / kv_len / trailing topk=-1 -> strict 0-ULP T=1 == T=8 and paged == linear! */
    for (int ci0 = sp * 4; ci0 < n_cand; ci0 += stride) {
        int ci = ci0 + b_sg;
        int kp = -1;
        if (ci < n_cand) {
            int raw_kp = use_topk ? topk[ulong(t) * ulong(topk_w) + ulong(ci)] : ci;
            if (IS_PAGED) {
                if (raw_kp >= 0 && raw_kp <= pos) kp = raw_kp;
            } else {
                if (raw_kp >= 0 && raw_kp <= pos && raw_kp < kv_len) kp = raw_kp;
            }
        }
        if (!is_v_sg && simd_lane == 0u) s_valid[b_sg] = (kp >= 0) ? 1 : 0;
        if (kp >= 0) {
            int phys_slot = IS_PAGED ? (pt_row[kp / page_size] * page_size + (kp % page_size)) : kp;
            ulong head_row = ulong(phys_slot) * ulong(Hkv) + ulong(hkv);
            ulong kv_off = head_row * 256ul;
            float4 f0, f1;
            if (IS_FP8) {
                ulong sf_off = head_row * 8ul + ulong(g_sf);
                if (!is_v_sg) {
                    uint2 k8 = ((device const uint2*)(k_fp8 + kv_off))[l];
                    float ksc = float(k_sf[sf_off]);
                    f0 = float4(decode_fp8x4_h_raw(k8.x)) * ksc;
                    f1 = float4(decode_fp8x4_h_raw(k8.y)) * ksc;
                } else {
                    uint2 v8 = ((device const uint2*)(v_fp8 + kv_off))[l];
                    float vsc = float(v_sf[sf_off]);
                    f0 = float4(decode_fp8x4_h_raw(v8.x)) * vsc;
                    f1 = float4(decode_fp8x4_h_raw(v8.y)) * vsc;
                }
            } else {
                device const bfloat4* src4 = (device const bfloat4*)((is_v_sg ? v_bf16 : k_bf16) + kv_off);
                f0 = float4(src4[i0]);
                f1 = float4(src4[i1]);
            }
            threadgroup float4* dst4 = (threadgroup float4*)((is_v_sg ? sv[b_sg] : sk[b_sg]) + d_base);
            dst4[0] = f0;
            dst4[1] = f1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (s_valid[b] != 0) {
                threadgroup const float4* kp4 = (threadgroup const float4*)(sk[b] + d_base);
                threadgroup const float4* vp4 = (threadgroup const float4*)(sv[b] + d_base);
                float sc = simd_sum(dot(q0, kp4[0]) + dot(q1, kp4[1]));
                float m_new = max(m_cur, sc);
                float exp_old = (m_cur == -FLT_MAX) ? 0.0f : exp(m_cur - m_new);
                float exp_new = exp(sc - m_new);
                l_cur = fma(l_cur, exp_old, exp_new);
                o0 = fma(vp4[0], exp_new, o0 * exp_old);
                o1 = fma(vp4[1], exp_new, o1 * exp_old);
                m_cur = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Write [T, Hq, split_k, 260] = {m, l, pad, pad, o[0..255]} (strict 16B-aligned float4 stores!). */
    ulong ws_base = ((ulong(t) * ulong(Hq) + ulong(hq)) * ulong(split_k) + ulong(sp)) * 260ul;
    if (simd_lane == 0u) {
        partial_ws[ws_base + 0ul] = m_cur;
        partial_ws[ws_base + 1ul] = l_cur;
    }
    device float4* out_ws4 = (device float4*)(partial_ws + ws_base + 4ul + ulong(d_base));
    out_ws4[0] = o0;
    out_ws4[1] = o1;
}

kernel void gqa_attn_d256_gqa8_splitk_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device const int* topk [[buffer(6)]],
    device float* partial_ws [[buffer(7)]],
    constant GqaSplitKParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sk[4][256];
    threadgroup float sv[4][256];
    threadgroup int s_valid[4];
    gqa_attn_d256_gqa8_splitk_impl<true, false>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, nullptr, 1, 0, q_pos, topk, partial_ws,
        sk, sv, s_valid, p.T, p.kv_len, p.Hq, p.Hkv, p.has_topk, p.topk_w, p.split_k, p.scale,
        tgid, simd_lane, simd_id);
}

kernel void gqa_attn_d256_gqa8_splitk_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_bf16 [[buffer(1)]],
    device const bfloat* v_bf16 [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device float* partial_ws [[buffer(5)]],
    constant GqaSplitKParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sk[4][256];
    threadgroup float sv[4][256];
    threadgroup int s_valid[4];
    gqa_attn_d256_gqa8_splitk_impl<false, false>(
        q, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0, q_pos, topk, partial_ws,
        sk, sv, s_valid, p.T, p.kv_len, p.Hq, p.Hkv, p.has_topk, p.topk_w, p.split_k, p.scale,
        tgid, simd_lane, simd_id);
}

kernel void gqa_attn_d256_splitk_reduce_k(
    device const float* partial_ws [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant GqaSplitKParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T || tid >= 256u) return;
    ulong head_base = (ulong(t) * ulong(p.Hq) + ulong(hq)) * ulong(p.split_k) * 260ul;
    float m_tot = -FLT_MAX;
    for (int s = 0; s < p.split_k; ++s) {
        float ms = partial_ws[head_base + ulong(s) * 260ul];
        if (ms > m_tot) m_tot = ms;
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_tot > -FLT_MAX) {
        for (int s = 0; s < p.split_k; ++s) {
            ulong sb = head_base + ulong(s) * 260ul;
            float ms = partial_ws[sb];
            float ls = partial_ws[sb + 1ul];
            if (ls > 0.0f) {
                float w = exp(ms - m_tot);
                l_tot = fma(ls, w, l_tot);
                o_tot = fma(partial_ws[sb + 4ul + ulong(tid)], w, o_tot);
            }
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[(ulong(t) * ulong(p.Hq) + ulong(hq)) * 256ul + ulong(tid)] = bfloat(o_tot * inv_l);
}

/* Shared GQA-8 D=256 prefill helpers (used by both simdgroup-tiled and Metal 4 MPP paths). */
static inline void gqa_prefill_load_q_m(
    device const bfloat* q, threadgroup bfloat* Qs, threadgroup float* Os,
    threadgroup float* m_row, threadgroup float* l_row, threadgroup float* a_row,
    int t0, int hq_base, int T, int Hq, float scale, uint tid, int stride)
{
    for (int idx4 = int(tid); idx4 < 1024; idx4 += stride) {
        int r = idx4 >> 6, d4 = idx4 & 63, t = t0 + (r >> 3), g = r & 7;
        bfloat4 qv = bfloat4(bfloat(0.0f));
        if (t < T) {
            device const bfloat4* qr4 = (device const bfloat4*)(q + (ulong(t) * ulong(Hq) + ulong(hq_base + g)) * 256ul);
            qv = bfloat4(float4(qr4[d4]) * scale);
        }
        ((threadgroup bfloat4*)Qs)[idx4] = qv;
        ((threadgroup float4*)Os)[idx4] = float4(0.0f);
    }
    if (tid < 16u) { m_row[tid] = -FLT_MAX; l_row[tid] = 0.0f; a_row[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void gqa_prefill_online_softmax_m(
    threadgroup const float* Ss, threadgroup bfloat* Ps, threadgroup float* Os,
    threadgroup float* m_row, threadgroup float* l_row, threadgroup float* a_row,
    int k0, int pos0, int pos1, int kv_len, int rows_per_sg, int stride,
    uint tid, uint simd_lane, uint simd_id)
{
    int kp_lane = k0 + int(simd_lane);
    for (int rr = 0; rr < rows_per_sg; ++rr) {
        int r = int(simd_id) * rows_per_sg + rr;
        int pos_r = (r < 8) ? pos0 : pos1;
        bool valid_k = (pos_r >= 0 && kp_lane <= pos_r && kp_lane < kv_len);
        float sv = valid_k ? Ss[r * 32 + int(simd_lane)] : -FLT_MAX;
        float m_tile = simd_max(sv);
        float m_old = m_row[r];
        if (m_tile == -FLT_MAX) {
            Ps[r * 32 + int(simd_lane)] = bfloat(0.0f);
            if (simd_lane == 0u) a_row[r] = 1.0f;
        } else {
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : exp(m_old - m_new);
            float pv = valid_k ? exp(sv - m_new) : 0.0f;
            float l_tile = simd_sum(pv);
            Ps[r * 32 + int(simd_lane)] = bfloat(pv);
            if (simd_lane == 0u) {
                m_row[r] = m_new;
                l_row[r] = fma(l_row[r], alpha, l_tile);
                a_row[r] = alpha;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx4 = int(tid); idx4 < 1024; idx4 += stride) {
        float al = a_row[idx4 >> 6];
        if (al != 1.0f) ((threadgroup float4*)Os)[idx4] *= al;
    }
}

static inline void gqa_prefill_store_out_m(
    threadgroup const float* Os, threadgroup const float* l_row, device bfloat* out,
    int t0, int hq_base, int T, int Hq, uint tid, int stride)
{
    for (int idx4 = int(tid); idx4 < 1024; idx4 += stride) {
        int r = idx4 >> 6, d4 = idx4 & 63, t = t0 + (r >> 3), g = r & 7;
        if (t < T) {
            float l = l_row[r];
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            ((device bfloat4*)(out + (ulong(t) * ulong(Hq) + ulong(hq_base + g)) * 256ul))[d4] =
                bfloat4(((threadgroup const float4*)Os)[idx4] * inv_l);
        }
    }
}

/* GQA-Grouped Hardware simdgroup_bfloat8x8 FlashAttention Prefill (D == 256, Hq/Hkv == 8, T > 8, dense causal). */
template <bool IS_FP8>
inline void gqa_attn_d256_prefill_tiled_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* q_pos,
    device bfloat* out,
    constant GqaAttnParams& p,
    threadgroup bfloat* Qs,    /* [16 * 256] = 8 KiB */
    threadgroup float* Os,     /* [16 * 256] = 16 KiB */
    threadgroup bfloat* KVs,   /* [2048]     = 4 KiB */
    threadgroup bfloat* Ps,    /* [16 * 32]  = 1 KiB */
    threadgroup float* m_row,
    threadgroup float* l_row,
    threadgroup float* a_row,
    uint2 tgid,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    int t0 = int(tgid.x) * 2, hkv = int(tgid.y);
    if (t0 >= p.T || hkv >= p.Hkv) return;
    int pos0 = q_pos[t0], pos1 = (t0 + 1 < p.T) ? q_pos[t0 + 1] : -1;
    int max_pos = min(p.kv_len - 1, max(pos0, pos1)), hq_base = hkv * 8;
    gqa_prefill_load_q_m(q, Qs, Os, m_row, l_row, a_row, t0, hq_base, p.T, p.Hq, p.scale, tid, 128);

    int sg_m = int(simd_id >> 1) * 8, sg_n = int(simd_id & 1u) * 16;

    for (int k0 = 0; k0 <= max_pos; k0 += 32) {
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = s0;

        for (int d0 = 0; d0 < 256; d0 += 64) {
            int r = int(tid >> 2), g16 = int(tid & 3u), kp = k0 + r, c0 = g16 * 16;
            if (kp < p.kv_len && kp <= max_pos) {
                ulong head_row = ulong(kp) * ulong(p.Hkv) + ulong(hkv);
                if (IS_FP8) {
                    uint4 qv = ((device const uint4*)(k_fp8 + head_row * 256ul + ulong(d0)))[g16];
                    float sc = float(k_sf[head_row * 8ul + ulong((d0 + c0) >> 5)]);
                    store_16_transposed_m(
                        KVs, 32, c0, r,
                        float4(decode_fp8x4_h_raw(qv.x)) * sc, float4(decode_fp8x4_h_raw(qv.y)) * sc,
                        float4(decode_fp8x4_h_raw(qv.z)) * sc, float4(decode_fp8x4_h_raw(qv.w)) * sc);
                } else {
                    device const bfloat4* kr4 = (device const bfloat4*)(k_bf16 + head_row * 256ul + ulong(d0 + c0));
                    store_16_transposed_m(KVs, 32, c0, r, float4(kr4[0]), float4(kr4[1]), float4(kr4[2]), float4(kr4[3]));
                }
            } else {
                for (int i = 0; i < 16; ++i) KVs[(c0 + i) * 32 + r] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_bfloat8x8 a, b0, b1;
                simdgroup_load(a, Qs + sg_m * 256 + d0 + kk, 256);
                simdgroup_load(b0, KVs + kk * 32 + sg_n, 32);
                simdgroup_load(b1, KVs + kk * 32 + sg_n + 8, 32);
                simdgroup_multiply_accumulate(s0, a, b0, s0);
                simdgroup_multiply_accumulate(s1, a, b1, s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* Ss = (threadgroup float*)KVs;
        simdgroup_store(s0, Ss + sg_m * 32 + sg_n, 32);
        simdgroup_store(s1, Ss + sg_m * 32 + sg_n + 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gqa_prefill_online_softmax_m(Ss, Ps, Os, m_row, l_row, a_row, k0, pos0, pos1, p.kv_len, 4, 128, tid, simd_lane, simd_id);

        threadgroup float* PV_tmp = ((threadgroup float*)KVs) + 512;
        for (int d0 = 0; d0 < 256; d0 += 32) {
            int r = int(tid >> 2), q8 = int(tid & 3u), kp = k0 + r, c0 = q8 * 8;
            if (kp < p.kv_len && kp <= max_pos) {
                ulong head_row = ulong(kp) * ulong(p.Hkv) + ulong(hkv);
                if (IS_FP8) {
                    uint2 qv = ((device const uint2*)(v_fp8 + head_row * 256ul + ulong(d0)))[q8];
                    float sc = float(v_sf[head_row * 8ul + ulong(d0 >> 5)]);
                    ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 0] = bfloat4(float4(decode_fp8x4_h_raw(qv.x)) * sc);
                    ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 1] = bfloat4(float4(decode_fp8x4_h_raw(qv.y)) * sc);
                } else {
                    device const bfloat4* vr4 = (device const bfloat4*)(v_bf16 + head_row * 256ul + ulong(d0 + c0));
                    ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 0] = vr4[0];
                    ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 1] = vr4[1];
                }
            } else {
                ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 0] = bfloat4(bfloat(0.0f));
                ((threadgroup bfloat4*)KVs)[r * 8 + q8 * 2 + 1] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 c0_m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c1_m = c0_m;
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_bfloat8x8 pa, vb0, vb1;
                simdgroup_load(pa, Ps + sg_m * 32 + kk, 32);
                simdgroup_load(vb0, KVs + kk * 32 + sg_n, 32);
                simdgroup_load(vb1, KVs + kk * 32 + sg_n + 8, 32);
                simdgroup_multiply_accumulate(c0_m, pa, vb0, c0_m);
                simdgroup_multiply_accumulate(c1_m, pa, vb1, c1_m);
            }
            simdgroup_store(c0_m, PV_tmp + sg_m * 32 + sg_n, 32);
            simdgroup_store(c1_m, PV_tmp + sg_m * 32 + sg_n + 8, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int r_o = int(tid >> 3), c4 = int(tid & 7u);
            ((threadgroup float4*)Os)[r_o * 64 + (d0 >> 2) + c4] += ((threadgroup float4*)PV_tmp)[r_o * 8 + c4];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    gqa_prefill_store_out_m(Os, l_row, out, t0, hq_base, p.T, p.Hq, tid, 128);
}

kernel void gqa_attn_d256_prefill_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 256];
    threadgroup float Os[16 * 256];
    threadgroup bfloat KVs[2048];
    threadgroup bfloat Ps[16 * 32];
    threadgroup float m_row[16], l_row[16], a_row[16];
    gqa_attn_d256_prefill_tiled_impl<false>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, q_pos, out, p,
        Qs, Os, KVs, Ps, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}

kernel void gqa_attn_d256_prefill_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant GqaAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 256];
    threadgroup float Os[16 * 256];
    threadgroup bfloat KVs[2048];
    threadgroup bfloat Ps[16 * 32];
    threadgroup float m_row[16], l_row[16], a_row[16];
    gqa_attn_d256_prefill_tiled_impl<true>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, q_pos, out, p,
        Qs, Os, KVs, Ps, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}

#if LOOM_HAS_MPP_MATMUL2D
template <bool IS_FP8>
static inline void gqa_prefill_load_kv32_m(
    bool kp_ok, ulong head_row, int dc,
    device const bfloat* kv_bf16, device const uchar* kv_fp8, device const half* kv_sf,
    threadgroup bfloat4* dst)
{
    if (kp_ok) {
        if (IS_FP8) {
            device const uint4* r = (device const uint4*)(kv_fp8 + head_row * 256ul + ulong(dc));
            decode_fp8_32_to_bf4(r[0], r[1], float(kv_sf[head_row * 8ul + ulong(dc >> 5)]), dst);
        } else {
            device const bfloat4* r = (device const bfloat4*)(kv_bf16 + head_row * 256ul + ulong(dc));
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) dst[j] = r[j];
        }
    } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) dst[j] = bfloat4(bfloat(0.0f));
    }
}

/* Metal 4 Neural Accelerator GQA-8 FlashAttention Prefill (D == 256, BF16 & Group-32 FP8 KV). */
template <bool IS_FP8>
inline void gqa_attn_d256_prefill_mpp_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* q_pos,
    device bfloat* out,
    constant GqaAttnParams& p,
    threadgroup bfloat* Qs,
    threadgroup bfloat* KVs,
    threadgroup bfloat* Ps,
    threadgroup float* Os,
    threadgroup float* m_row,
    threadgroup float* l_row,
    threadgroup float* a_row,
    uint2 tgid,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    int t0 = int(tgid.x) * 2, hkv = int(tgid.y);
    if (t0 >= p.T || hkv >= p.Hkv) return;
    int hq_base = hkv * 8, pos0 = q_pos[t0], pos1 = (t0 + 1 < p.T) ? q_pos[t0 + 1] : -1;
    int max_pos = min(p.kv_len - 1, max(pos0, pos1));
    if (max_pos < 0) {
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 64) {
            int r = idx4 >> 6, d4 = idx4 & 63, t = t0 + (r >> 3), g = r & 7;
            if (t < p.T) ((device bfloat4*)(out + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 256ul))[d4] = bfloat4(bfloat(0.0f));
        }
        return;
    }
    gqa_prefill_load_q_m(q, Qs, Os, m_row, l_row, a_row, t0, hq_base, p.T, p.Hq, p.scale, tid, 64);

    auto tQs = tensor<threadgroup bfloat, extents<int, 256, 16>, tensor_inline>(Qs, extents<int, 256, 16>());
    auto tKs = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(KVs, extents<int, 64, 32>());
    auto tPs = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(Ps, extents<int, 32, 16>());
    auto tVs = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(KVs, extents<int, 64, 32>());
    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<2>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<2>> op_pv;

    int r_kv = int(tid >> 1), h_kv = int(tid & 1u);
    threadgroup bfloat4* kv_dst = (threadgroup bfloat4*)(KVs + r_kv * 64 + h_kv * 32);

    for (int k0 = 0; k0 <= max_pos; k0 += 32) {
        int kp = k0 + r_kv;
        bool kp_ok = (kp < p.kv_len && kp <= max_pos);
        ulong head_row = kp_ok ? (ulong(kp) * ulong(p.Hkv) + ulong(hkv)) : 0ul;

        auto sQ0 = tQs.slice(0, 0);
        auto sT = op_qk.template get_destination_cooperative_tensor<decltype(sQ0), decltype(tKs), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) sT[i] = 0.0f;

        for (int d0 = 0; d0 < 256; d0 += 64) {
            gqa_prefill_load_kv32_m<IS_FP8>(kp_ok, head_row, d0 + h_kv * 32, k_bf16, k_fp8, k_sf, kv_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ = tQs.slice(d0, 0);
            op_qk.run(sQ, tKs, sT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* Ss = (threadgroup float*)KVs;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) { auto idx = sT.get_multidimensional_index(i); Ss[idx[1] * 32 + idx[0]] = sT[i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gqa_prefill_online_softmax_m(Ss, Ps, Os, m_row, l_row, a_row, k0, pos0, pos1, p.kv_len, 8, 64, tid, simd_lane, simd_id);

        for (int d0 = 0; d0 < 256; d0 += 64) {
            gqa_prefill_load_kv32_m<IS_FP8>(kp_ok, head_row, d0 + h_kv * 32, v_bf16, v_fp8, v_sf, kv_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto oT = op_pv.template get_destination_cooperative_tensor<decltype(tPs), decltype(tVs), float>();
            op_pv.run(tPs, tVs, oT);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) { auto idx = oT.get_multidimensional_index(i); Os[idx[1] * 256 + d0 + idx[0]] += oT[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    gqa_prefill_store_out_m(Os, l_row, out, t0, hq_base, p.T, p.Hq, tid, 64);
}

kernel void gqa_attn_d256_prefill_mpp_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant GqaAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 256];
    threadgroup bfloat KVs[32 * 64];
    threadgroup bfloat Ps[16 * 32];
    threadgroup float Os[16 * 256];
    threadgroup float m_row[16], l_row[16], a_row[16];
    gqa_attn_d256_prefill_mpp_impl<false>(q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, q_pos, out, p,
                                          Qs, KVs, Ps, Os, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}

kernel void gqa_attn_d256_prefill_mpp_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant GqaAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[16 * 256];
    threadgroup bfloat KVs[32 * 64];
    threadgroup bfloat Ps[16 * 32];
    threadgroup float Os[16 * 256];
    threadgroup float m_row[16], l_row[16], a_row[16];
    gqa_attn_d256_prefill_mpp_impl<true>(q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, q_pos, out, p,
                                         Qs, KVs, Ps, Os, m_row, l_row, a_row, tgid, tid, simd_lane, simd_id);
}
/* Metal 4 Neural Accelerator Sparse GQA-8 FlashAttention Prefill (D == 256, Hq/Hkv == 8, has_topk == true).
 * Each TG handles 1 query token (8 Q heads sharing the exact same topk[t, 0..topk_w-1] KV rows):
 * loads & dequantizes each selected FP8/BF16 KV row ONCE across all 8 Q heads (4x less KV BW + MPP tensor core!). */
template <bool IS_FP8>
inline void gqa_attn_d256_sparse_prefill_mpp_impl(
    device const bfloat* q,
    device const bfloat* k_bf16,
    device const bfloat* v_bf16,
    device const uchar* k_fp8,
    device const half* k_sf,
    device const uchar* v_fp8,
    device const half* v_sf,
    device const int* q_pos,
    device const int* topk,
    device bfloat* out,
    constant GqaAttnParams& p,
    threadgroup bfloat* Qs,
    threadgroup bfloat* KVs,
    threadgroup bfloat* Ps,
    threadgroup float* Os,
    threadgroup float* m_row,
    threadgroup float* l_row,
    threadgroup float* a_row,
    threadgroup int* s_kp,
    uint2 tgid,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    int t = int(tgid.x), hkv = int(tgid.y);
    if (t >= p.T || hkv >= p.Hkv) return;
    int hq_base = hkv * 8;
    int pos = q_pos[t];
    if (pos < 0 || p.topk_w <= 0) {
        for (int idx4 = int(tid); idx4 < 512; idx4 += 64) {
            int g = idx4 >> 6, d4 = idx4 & 63;
            ((device bfloat4*)(out + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 256ul))[d4] = bfloat4(bfloat(0.0f));
        }
        return;
    }

    for (int idx4 = int(tid); idx4 < 512; idx4 += 64) {
        int g = idx4 >> 6, d4 = idx4 & 63;
        device const bfloat4* qr4 = (device const bfloat4*)(q + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 256ul);
        ((threadgroup bfloat4*)Qs)[idx4] = bfloat4(float4(qr4[d4]) * p.scale);
        ((threadgroup float4*)Os)[idx4] = float4(0.0f);
    }
    if (tid < 8u) { m_row[tid] = -FLT_MAX; l_row[tid] = 0.0f; a_row[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQs = tensor<threadgroup bfloat, extents<int, 256, 8>, tensor_inline>(Qs, extents<int, 256, 8>());
    auto tKs = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(KVs, extents<int, 64, 32>());
    auto tPs = tensor<threadgroup bfloat, extents<int, 32, 8>, tensor_inline>(Ps, extents<int, 32, 8>());
    auto tVs = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(KVs, extents<int, 64, 32>());
    constexpr auto desc_qk = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(8, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<2>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<2>> op_pv;

    device const int* topk_row = topk + ulong(t) * ulong(p.topk_w);
    int r_kv = int(tid >> 1), h_kv = int(tid & 1u);
    threadgroup bfloat4* kv_dst = (threadgroup bfloat4*)(KVs + r_kv * 64 + h_kv * 32);

    for (int c0 = 0; c0 < p.topk_w; c0 += 32) {
        if (tid < 32u) {
            int ci = c0 + int(tid);
            int kp_v = (ci < p.topk_w) ? topk_row[ci] : -1;
            if (kp_v < 0 || kp_v > pos || kp_v >= p.kv_len) kp_v = -1;
            s_kp[tid] = kp_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int kp = s_kp[r_kv];
        bool kp_ok = (kp >= 0);
        bool any_valid = simd_any(s_kp[simd_lane] >= 0);
        if (!any_valid) continue;

        ulong head_row = kp_ok ? (ulong(kp) * ulong(p.Hkv) + ulong(hkv)) : 0ul;
        auto sQ0 = tQs.slice(0, 0);
        auto sT = op_qk.template get_destination_cooperative_tensor<decltype(sQ0), decltype(tKs), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) sT[i] = 0.0f;

        for (int d0 = 0; d0 < 256; d0 += 64) {
            gqa_prefill_load_kv32_m<IS_FP8>(kp_ok, head_row, d0 + h_kv * 32, k_bf16, k_fp8, k_sf, kv_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ = tQs.slice(d0, 0);
            op_qk.run(sQ, tKs, sT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* Ss = (threadgroup float*)KVs;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) { auto idx = sT.get_multidimensional_index(i); Ss[idx[1] * 32 + idx[0]] = sT[i]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_k = (s_kp[simd_lane] >= 0);
        for (int rr = 0; rr < 4; ++rr) {
            int r = int(simd_id) * 4 + rr;
            float sv = valid_k ? Ss[r * 32 + int(simd_lane)] : -FLT_MAX;
            float m_tile = simd_max(sv);
            float m_old = m_row[r];
            if (m_tile == -FLT_MAX) {
                Ps[r * 32 + int(simd_lane)] = bfloat(0.0f);
                if (simd_lane == 0u) a_row[r] = 1.0f;
            } else {
                float m_new = max(m_old, m_tile);
                float alpha = (m_old == -FLT_MAX) ? 0.0f : exp(m_old - m_new);
                float pv = valid_k ? exp(sv - m_new) : 0.0f;
                float l_tile = simd_sum(pv);
                Ps[r * 32 + int(simd_lane)] = bfloat(pv);
                if (simd_lane == 0u) {
                    m_row[r] = m_new;
                    l_row[r] = fma(l_row[r], alpha, l_tile);
                    a_row[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 512; idx4 += 64) {
            float al = a_row[idx4 >> 6];
            if (al != 1.0f) ((threadgroup float4*)Os)[idx4] *= al;
        }

        for (int d0 = 0; d0 < 256; d0 += 64) {
            gqa_prefill_load_kv32_m<IS_FP8>(kp_ok, head_row, d0 + h_kv * 32, v_bf16, v_fp8, v_sf, kv_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto oT = op_pv.template get_destination_cooperative_tensor<decltype(tPs), decltype(tVs), float>();
            op_pv.run(tPs, tVs, oT);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) { auto idx = oT.get_multidimensional_index(i); Os[idx[1] * 256 + d0 + idx[0]] += oT[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int idx4 = int(tid); idx4 < 512; idx4 += 64) {
        int g = idx4 >> 6, d4 = idx4 & 63;
        float l = l_row[g];
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        ((device bfloat4*)(out + (ulong(t) * ulong(p.Hq) + ulong(hq_base + g)) * 256ul))[d4] =
            bfloat4(((threadgroup const float4*)Os)[idx4] * inv_l);
    }
}

kernel void gqa_attn_d256_sparse_prefill_mpp_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant GqaAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[8 * 256];
    threadgroup bfloat KVs[32 * 64];
    threadgroup bfloat Ps[8 * 32];
    threadgroup float Os[8 * 256];
    threadgroup float m_row[8], l_row[8], a_row[8];
    threadgroup int s_kp[32];
    gqa_attn_d256_sparse_prefill_mpp_impl<false>(q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
                                                 q_pos, topk, out, p, Qs, KVs, Ps, Os, m_row, l_row, a_row, s_kp,
                                                 tgid, tid, simd_lane, simd_id);
}

kernel void gqa_attn_d256_sparse_prefill_mpp_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device const int* topk [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant GqaAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Qs[8 * 256];
    threadgroup bfloat KVs[32 * 64];
    threadgroup bfloat Ps[8 * 32];
    threadgroup float Os[8 * 256];
    threadgroup float m_row[8], l_row[8], a_row[8];
    threadgroup int s_kp[32];
    gqa_attn_d256_sparse_prefill_mpp_impl<true>(q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf,
                                                q_pos, topk, out, p, Qs, KVs, Ps, Os, m_row, l_row, a_row, s_kp,
                                                tgid, tid, simd_lane, simd_id);
}
#endif

struct QsaCompressParams {
    int g0;
    int ng;
    int R;
    int D;
    int rot;
    float theta;
    int rope_pos_offset;
    float eps;
    int raw_ring_cap;
};

/* Shared QSA group compressor: mean-pool R raw keys -> BF16 -> RMSNorm(+1) -> NeoX RoPE! */
static inline void qsa_compress_one_group_m(
    device const bfloat* idx_k_raw,
    device const bfloat* k_norm_w,
    device bfloat* idx_k_grp,
    threadgroup float* sm_sq,
    threadgroup float* s_normed,
    int g_logical, int raw_tok0, int grp_slot,
    int R, int D, int rot, float theta, int rope_pos_offset, float eps,
    uint tid, uint simd_lane, uint simd_id)
{
    float pooled = 0.0f;
    if (int(tid) < D) {
        float sum = 0.0f;
        for (int r = 0; r < R; ++r) sum += float(idx_k_raw[ulong(raw_tok0 + r) * ulong(D) + ulong(tid)]);
        pooled = float(bfloat(sum / float(R)));
    }
    float sq = simd_sum(pooled * pooled);
    if (simd_lane == 0u && simd_id < 8u) sm_sq[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (uint(D) + 31u) / 32u;
    float tot_sq = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot_sq += sm_sq[s];
    float normed = 0.0f;
    if (int(tid) < D) {
        float inv = rsqrt(tot_sq / float(D) + eps);
        normed = float(bfloat(pooled * inv * (1.0f + float(k_norm_w[tid]))));
        s_normed[tid] = normed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < D) {
        float out_v = normed;
        int half_r = rot / 2;
        if (int(tid) < rot) {
            int i = (int(tid) < half_r) ? int(tid) : (int(tid) - half_r);
            float s, c;
            rope_sincos_dd_m(g_logical * R + rope_pos_offset, theta, i, rot, s, c);
            float x0 = s_normed[i], x1 = s_normed[i + half_r];
            out_v = (int(tid) < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_k_grp[ulong(grp_slot) * ulong(D) + ulong(tid)] = bfloat(out_v);
    }
}

kernel void qsa_compress_groups_bf16_k(
    device const bfloat* idx_k_raw [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device bfloat* idx_k_grp [[buffer(2)]],
    constant QsaCompressParams& p [[buffer(3)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(gi) >= p.ng) return;
    threadgroup float sm_sq[8], s_normed[256];
    int g = p.g0 + int(gi);
    int raw_tok0 = (p.raw_ring_cap > 0) ? ((g * p.R) % p.raw_ring_cap) : (g * p.R);
    qsa_compress_one_group_m(idx_k_raw, k_norm_w, idx_k_grp, sm_sq, s_normed, g, raw_tok0, g,
                             p.R, p.D, p.rot, p.theta, p.rope_pos_offset, p.eps, tid, simd_lane, simd_id);
}

kernel void qsa_compress_tail_groups_bf16_k(
    device const bfloat* idx_k_raw [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device const int* positions_dev [[buffer(2)]],
    device bfloat* idx_k_grp [[buffer(3)]],
    constant QsaCompressParams& p [[buffer(4)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (p.ng <= 0) return;
    int p0 = positions_dev[0], p1 = positions_dev[p.ng - 1];
    if (p0 < 0 || p1 < 0) return;
    int g = (p0 / p.R) + int(gi);
    if (g >= (p1 + 1) / p.R) return;
    threadgroup float sm_sq[8], s_normed[256];
    int raw_tok0 = (p.raw_ring_cap > 0) ? ((g * p.R) % p.raw_ring_cap) : (g * p.R);
    qsa_compress_one_group_m(idx_k_raw, k_norm_w, idx_k_grp, sm_sq, s_normed, g, raw_tok0, g,
                             p.R, p.D, p.rot, p.theta, p.rope_pos_offset, p.eps, tid, simd_lane, simd_id);
}

/* ============================================================================
 * 7. QSA Block-Compressed Indexer Scoring & Parallel 4-Pass Radix Top-K
 * ============================================================================ */

struct QsaIndexerParams {
    int T;
    int num_groups;
    int H;
    int D;
    int compress_ratio;
    int budget;
};

static inline uint qsa_score_group_key_m(
    device const bfloat* qt, device const bfloat* kg, int H, int D, float inv_sqrt_d)
{
    float ssum = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        device const bfloat4* kg4 = (device const bfloat4*)kg;
        for (int h = 0; h < H; ++h) {
            device const bfloat4* qh4 = (device const bfloat4*)(qt + ulong(h) * ulong(D));
            float dotv = 0.0f;
            for (int d4 = 0; d4 < D4; ++d4) dotv += dot(float4(qh4[d4]), float4(kg4[d4]));
            ssum += max(dotv, 0.0f);
        }
    } else {
        for (int h = 0; h < H; ++h) {
            device const bfloat* qh = qt + ulong(h) * ulong(D);
            float dotv = 0.0f;
            for (int d = 0; d < D; ++d) dotv += float(qh[d]) * float(kg[d]);
            ssum += max(dotv, 0.0f);
        }
    }
    float sc = max(ssum * inv_sqrt_d, 0.0f);
    return (sc == 0.0f) ? 0u : as_type<uint>(sc);
}

/* Exact 4-pass MSB radix select + deterministic ascending compaction (shared by SMEM & Global paths). */
template <typename KeysPtr>
static inline void qsa_radix_compact_m(
    KeysPtr keys,
    device int* out_row,
    threadgroup atomic_uint* hist,
    threadgroup int* chunk_gt,
    threadgroup int* chunk_eq,
    threadgroup uint* s_state,
    int ng, int g_start, int g_budget, int complete_groups, int query_count,
    int R, int budget, uint tid)
{
    if (tid == 0u) { s_state[0] = 0u; s_state[1] = 0u; s_state[2] = uint(g_budget); s_state[3] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 4; ++pass) {
        uint shift = uint(24 - pass * 8);
        uint pval = s_state[0], pmask = s_state[1];
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int gi = int(tid); gi < ng; gi += 256) {
            uint k = keys[gi];
            if ((k & pmask) == pval) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = s_state[2], acc = 0u;
            for (int b = 255; b >= 0; --b) {
                uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + cnt >= rem) {
                    s_state[2] = rem - acc;
                    s_state[0] = pval | (uint(b) << shift);
                    s_state[1] = pmask | (0xFFu << shift);
                    break;
                }
                acc += cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thr = s_state[0];
    int rem_eq = int(s_state[2]);
    int chunk = (ng + 255) / 256;
    int c0 = int(tid) * chunk, c1 = min(ng, c0 + chunk);
    int gt_cnt = 0, eq_cnt = 0;
    for (int gi = c0; gi < c1; ++gi) {
        uint k = keys[gi];
        if (k > thr) ++gt_cnt; else if (k == thr) ++eq_cnt;
    }
    chunk_gt[tid] = gt_cnt; chunk_eq[tid] = eq_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int sgt = 0, seq = 0;
        for (int i = 0; i < 256; ++i) {
            int g = chunk_gt[i], e = chunk_eq[i];
            chunk_gt[i] = sgt; chunk_eq[i] = seq; sgt += g; seq += e;
        }
        s_state[3] = uint(sgt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int off_gt = chunk_gt[tid], off_eq = chunk_eq[tid], total_gt = int(s_state[3]);
    for (int gi = c0; gi < c1; ++gi) {
        uint k = keys[gi];
        int out_g = -1;
        if (k > thr) out_g = off_gt++;
        else if (k == thr) { int er = off_eq++; if (er < rem_eq) out_g = total_gt + er; }
        if (out_g >= 0 && out_g < g_budget) {
            int g_abs = g_start + gi;
            for (int r = 0; r < R; ++r) out_row[out_g * R + r] = g_abs * R + r;
        }
    }
    int filled = g_budget * R;
    for (int i = filled + int(tid); i < budget; i += 256) out_row[i] = -1;
    if (int(tid) < R - 1) {
        int p_idx = complete_groups * R + int(tid);
        out_row[budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
    }
}

kernel void qsa_indexer_score_topk_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp [[buffer(1)]],
    device const int* q_pos [[buffer(2)]],
    device int* out_topk [[buffer(3)]],
    constant QsaIndexerParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (int(t) >= p.T) return;
    int pos = q_pos[t], query_count = pos + 1;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    int out_w = p.budget + p.compress_ratio - 1;
    device int* out_row = out_topk + ulong(t) * ulong(out_w);
    if (query_count <= p.budget) {
        for (int i = int(tid); i < out_w; i += int(tg_size)) out_row[i] = (i < query_count) ? i : -1;
        return;
    }

    constexpr int kMaxGroups = 6144;
    threadgroup uint keys[kMaxGroups];
    threadgroup atomic_uint hist[256];
    threadgroup int chunk_gt[256], chunk_eq[256];
    threadgroup uint s_state[4];
    int ng = min(complete_groups, kMaxGroups);
    int g_start = complete_groups - ng;
    int g_budget = min(p.budget / p.compress_ratio, ng);
    float inv_sqrt_d = rsqrt(float(p.D));
    device const bfloat* qt = q_idx + ulong(t) * ulong(p.H) * ulong(p.D);
    for (int gi = int(tid); gi < ng; gi += 256) {
        keys[gi] = qsa_score_group_key_m(qt, k_grp + ulong(g_start + gi) * ulong(p.D), p.H, p.D, inv_sqrt_d);
    }
    qsa_radix_compact_m(keys, out_row, hist, chunk_gt, chunk_eq, s_state,
                        ng, g_start, g_budget, complete_groups, query_count, p.compress_ratio, p.budget, tid);
}

struct QsaIndexerGlobalParams {
    int T;
    int num_groups;
    int keys_stride;
    int H;
    int D;
    int compress_ratio;
    int budget;
};

/* Exact 3-pass (11+11+10 bit, 2048-bin) SIMD-parallel radix-histogram top-k + coalesced 8-SG compaction (1M+ ctx). */
static inline void bitonic_sort_tg_int_m(threadgroup int* arr, int count, uint tid)
{
    if (count <= 1) return;
    int n2 = 1;
    while (n2 < count) n2 <<= 1;
    for (int i = count + int(tid); i < n2; i += 256) arr[i] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = int(tid); i < n2; i += 256) {
                int ixj = i ^ j;
                if (ixj > i) {
                    int a = arr[i];
                    int b = arr[ixj];
                    bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline void qsa_radix_hist_scan_m(
    threadgroup atomic_uint* hist,
    threadgroup uint* sg_tot,
    threadgroup uint* s_state,
    int nbins, uint shift, uint bmask, uint pval, uint pmask,
    uint tid, uint simd_lane, uint simd_id)
{
    int per_thr = nbins >> 8;
    int bi_hi = nbins - 1 - int(tid) * per_thr;
    uint seg = 0u;
    for (int i = 0; i < per_thr; ++i) {
        seg += atomic_load_explicit(&hist[bi_hi - i], memory_order_relaxed);
    }
    uint w_incl = simd_prefix_inclusive_sum(seg);
    if (simd_lane == 31u) sg_tot[simd_id] = w_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint wt = (simd_lane < 8u) ? sg_tot[simd_lane] : 0u;
        uint ws = simd_prefix_exclusive_sum(wt);
        if (simd_lane < 8u) sg_tot[simd_lane] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rem = s_state[2];
    uint excl = sg_tot[simd_id] + (w_incl - seg);
    uint incl = excl + seg;
    if (excl < rem && incl >= rem) {
        uint acc = excl;
        for (int i = 0; i < per_thr; ++i) {
            int bi = bi_hi - i;
            uint cnt = atomic_load_explicit(&hist[bi], memory_order_relaxed);
            if (acc + cnt >= rem) {
                s_state[2] = rem - acc;
                s_state[0] = pval | (uint(bi) << shift);
                s_state[1] = pmask | (bmask << shift);
                s_state[4] = uint(bi);
                s_state[5] = cnt;
                break;
            }
            acc += cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void qsa_radix_compact_3pass_m(
    device const uint* keys,
    device int* out_row,
    threadgroup atomic_uint* hist,
    threadgroup int* s_gt,
    threadgroup int* s_eq_gi,
    threadgroup uint* s_eq_k,
    threadgroup uint* sg_tot,
    threadgroup uint* sg_eq,
    threadgroup uint* s_state,
    threadgroup atomic_uint* s_cnt,
    int ng, int g_start, int g_budget, int complete_groups, int query_count,
    int R, int budget, uint tid, uint simd_lane, uint simd_id)
{
    if (ng <= 0 || g_budget <= 0) {
        for (int i = int(tid); i < budget; i += 256) out_row[i] = -1;
        if (int(tid) < R - 1) {
            int p_idx = complete_groups * R + int(tid);
            out_row[budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
        }
        return;
    }
    if (tid == 0u) {
        s_state[0] = 0u; s_state[1] = 0u; s_state[2] = uint(g_budget);
        s_state[3] = 0u; s_state[4] = 0u; s_state[5] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Pass 0 (11-bit MSB) over global keys. */
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int gi = int(tid); gi < ng; gi += 256) {
        atomic_fetch_add_explicit(&hist[(keys[gi] >> 21u) & 0x7FFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_radix_hist_scan_m(hist, sg_tot, s_state, 2048, 21u, 0x7FFu, 0u, 0u, tid, simd_lane, simd_id);

    /* 2-Pass TG-SRAM Fast Path (2.5x less global DRAM traffic, 100% bit-exact [gt_asc | eq_asc] order!):
     * Whenever the threshold 11-bit bucket holds <= 2048 keys, collect >bi0 and ==bi0 in ONE global scan
     * and complete Pass 1, Pass 2, and exact tie-breaking entirely inside threadgroup SRAM! */
    uint bi0 = s_state[4];
    uint eq0 = s_state[5];
    if (g_budget <= 512 && eq0 <= 2048u) {
        if (tid < 2u) atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int gi = int(tid); gi < ng; gi += 256) {
            uint k = keys[gi];
            uint b = k >> 21u;
            if (b > bi0) {
                uint p = atomic_fetch_add_explicit(&s_cnt[0], 1u, memory_order_relaxed);
                if (p < 512u) s_gt[p] = gi;
            } else if (b == bi0) {
                uint p = atomic_fetch_add_explicit(&s_cnt[1], 1u, memory_order_relaxed);
                if (p < 2048u) { s_eq_gi[p] = gi; s_eq_k[p] = k; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_eq = int(atomic_load_explicit(&s_cnt[1], memory_order_relaxed));
        for (int pass = 1; pass < 3; ++pass) {
            uint shift = (pass == 1) ? 10u : 0u;
            uint bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
            int nbins = (pass == 1) ? 2048 : 1024;
            uint pval = s_state[0], pmask = s_state[1];
            for (int b = int(tid); b < nbins; b += 256) {
                atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(tid); j < n_eq; j += 256) {
                uint k = s_eq_k[j];
                if ((k & pmask) == pval) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & bmask], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_radix_hist_scan_m(hist, sg_tot, s_state, nbins, shift, bmask, pval, pmask, tid, simd_lane, simd_id);
        }

        uint thr = s_state[0];
        if (tid == 0u) atomic_store_explicit(&s_cnt[1], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = int(tid); j < n_eq; j += 256) {
            uint k = s_eq_k[j];
            int gi = s_eq_gi[j];
            if (k > thr) {
                uint p = atomic_fetch_add_explicit(&s_cnt[0], 1u, memory_order_relaxed);
                if (p < 512u) s_gt[p] = gi;
            } else if (k == thr) {
                uint p = atomic_fetch_add_explicit(&s_cnt[1], 1u, memory_order_relaxed);
                if (p < 2048u) atomic_store_explicit(&hist[p], uint(gi), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int total_gt = int(atomic_load_explicit(&s_cnt[0], memory_order_relaxed));
        int total_tie = int(atomic_load_explicit(&s_cnt[1], memory_order_relaxed));
        for (int i = int(tid); i < total_tie; i += 256) {
            s_eq_gi[i] = int(atomic_load_explicit(&hist[i], memory_order_relaxed));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bitonic_sort_tg_int_m(s_gt, total_gt, tid);
        bitonic_sort_tg_int_m(s_eq_gi, total_tie, tid);

        for (int g = int(tid); g < g_budget; g += 256) {
            int gi = (g < total_gt) ? s_gt[g] : s_eq_gi[g - total_gt];
            int g_abs = g_start + gi;
            for (int r = 0; r < R; ++r) out_row[g * R + r] = g_abs * R + r;
        }
        int filled = g_budget * R;
        for (int i = filled + int(tid); i < budget; i += 256) out_row[i] = -1;
        if (int(tid) < R - 1) {
            int p_idx = complete_groups * R + int(tid);
            out_row[budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
        }
        return;
    }

    /* Fallback global Pass 1 & Pass 2 for degenerate huge-tie buckets (>2048 ties in top bucket). */
    for (int pass = 1; pass < 3; ++pass) {
        uint shift = (pass == 1) ? 10u : 0u;
        uint bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
        int nbins = (pass == 1) ? 2048 : 1024;
        uint pval = s_state[0], pmask = s_state[1];
        for (int b = int(tid); b < nbins; b += 256) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int gi = int(tid); gi < ng; gi += 256) {
            uint k = keys[gi];
            if ((k & pmask) == pval) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & bmask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_radix_hist_scan_m(hist, sg_tot, s_state, nbins, shift, bmask, pval, pmask, tid, simd_lane, simd_id);
    }

    uint thr = s_state[0];
    int rem_eq = int(s_state[2]);
    int w_chunk = (ng + 7) >> 3;
    int w_beg = min(ng, int(simd_id) * w_chunk);
    int w_end = min(ng, w_beg + w_chunk);

    uint w_gt = 0u, w_eq = 0u;
    for (int base = w_beg; base < w_end; base += 32) {
        int gi = base + int(simd_lane);
        bool valid = (gi < w_end);
        uint k = valid ? keys[gi] : 0u;
        w_gt += simd_sum(uint(valid && (k > thr)));
        w_eq += simd_sum(uint(valid && (k == thr)));
    }
    if (simd_lane == 0u) {
        sg_tot[simd_id] = w_gt;
        sg_eq[simd_id] = w_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint gv = (simd_lane < 8u) ? sg_tot[simd_lane] : 0u;
        uint ev = (simd_lane < 8u) ? sg_eq[simd_lane] : 0u;
        uint gs = simd_prefix_exclusive_sum(gv);
        uint es = simd_prefix_exclusive_sum(ev);
        if (simd_lane < 8u) {
            sg_tot[simd_lane] = gs;
            sg_eq[simd_lane] = es;
        }
        if (simd_lane == 7u) s_state[3] = gs + gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int off_gt = int(sg_tot[simd_id]);
    int off_eq = int(sg_eq[simd_id]);
    int total_gt = int(s_state[3]);

    for (int base = w_beg; base < w_end; base += 32) {
        int gi = base + int(simd_lane);
        bool valid = (gi < w_end);
        uint k = valid ? keys[gi] : 0u;
        uint gt_u = uint(valid && (k > thr));
        uint eq_u = uint(valid && (k == thr));
        uint gt_rank = simd_prefix_exclusive_sum(gt_u);
        uint eq_rank = simd_prefix_exclusive_sum(eq_u);
        uint gt_cnt = simd_sum(gt_u);
        uint eq_cnt = simd_sum(eq_u);
        int out_g = -1;
        if (gt_u != 0u) {
            out_g = off_gt + int(gt_rank);
        } else if (eq_u != 0u) {
            int er = off_eq + int(eq_rank);
            if (er < rem_eq) out_g = total_gt + er;
        }
        if (out_g >= 0 && out_g < g_budget) {
            int g_abs = g_start + gi;
            for (int r = 0; r < R; ++r) out_row[out_g * R + r] = g_abs * R + r;
        }
        off_gt += int(gt_cnt);
        off_eq += int(eq_cnt);
    }

    int filled = g_budget * R;
    for (int i = filled + int(tid); i < budget; i += 256) out_row[i] = -1;
    if (int(tid) < R - 1) {
        int p_idx = complete_groups * R + int(tid);
        out_row[budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
    }
}

/* Stage 1 (Fast GEMM-Dots ReLU+H-Sum): reduces Metal 4 MPP BF16->F32 GEMM dots [T*H, keys_stride] into keys_buf [T, keys_stride]. */
kernel void qsa_relu_sum_dots_to_keys_k(
    device const float* dots_f32 [[buffer(0)]],
    device const int* q_pos [[buffer(1)]],
    device uint* keys_buf [[buffer(2)]],
    constant QsaIndexerGlobalParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    int pos = q_pos[t];
    int query_count = pos + 1;
    if (pos < 0 || query_count <= p.budget) return;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    int ng = min(complete_groups, p.keys_stride);
    float inv_sqrt_d = rsqrt(float(p.D));
    ulong base_row = ulong(t) * ulong(p.H) * ulong(p.keys_stride);
    device uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    int step = int(num_tgs.x) * 256;
    /* dots_f32 has exact shape [T * H, keys_stride]: index gi in [0, ng) directly (never OOB!). */
    for (int gi = int(tgid.x) * 256 + int(tid); gi < ng; gi += step) {
        ulong g_off = ulong(gi);
        float ssum = 0.0f;
        for (int h = 0; h < p.H; ++h) {
            ssum += max(dots_f32[base_row + ulong(h) * ulong(p.keys_stride) + g_off], 0.0f);
        }
        float sc = max(ssum * inv_sqrt_d, 0.0f);
        keys[gi] = (sc == 0.0f) ? 0u : as_type<uint>(sc);
    }
}

static inline float qsa_reduce8_m(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

/* Stage 1 (Coalesced 8-Lane Sub-Warp H=4, D=128) of 1M+ QSA Indexer (T >= 1):
 * Each 8-lane sub-warp reads 1 group k_grp[gi] = 32 contiguous bfloat4s (4 bfloat4s/lane = 256 B = 2 cachelines,
 * 100% coalesced, 4 groups per simdgroup -> 4x reduction throughput & only 16 float regs!).
 * Identical 3-step xor(4,2,1) reduction for T=1 and T=2..8 guarantees 0-ULP bit-exact parity! */
kernel void qsa_indexer_score_global_sg_h4d128_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp [[buffer(1)]],
    device const int* q_pos [[buffer(2)]],
    device uint* keys_buf [[buffer(3)]],
    constant QsaIndexerGlobalParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int QT = 8;
    int t_base = int(tgid.y) * QT;
    if (t_base >= p.T) return;
    int t_cnt = min(QT, p.T - t_base);

    threadgroup bfloat4 s_q[QT * 4 * 32];
    threadgroup int s_ng[QT], s_gstart[QT];
    threadgroup int s_max_ng, s_shared_ok;

    if (tid == 0u) {
        int mng = 0, shared = 1;
        for (int q = 0; q < t_cnt; ++q) {
            int pos = q_pos[t_base + q];
            int qc = pos + 1;
            if (pos < 0 || qc <= p.budget) {
                s_ng[q] = 0; s_gstart[q] = 0;
            } else {
                int cg = (p.num_groups > 0) ? min(p.num_groups, qc / p.compress_ratio) : (qc / p.compress_ratio);
                int ng = min(cg, p.keys_stride), gs = cg - ng;
                s_ng[q] = ng; s_gstart[q] = gs;
                if (ng > mng) mng = ng;
                if (gs != 0) shared = 0;
            }
        }
        s_max_ng = mng; s_shared_ok = shared;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_ng = s_max_ng;
    if (max_ng <= 0 || int(tgid.x) * 32 >= max_ng) return;

    int lane8 = int(tid & 7u);
    int sub_id = int(tid >> 3); /* 0..31 groups per TG (256 / 8) */
    float inv_sqrt_d = rsqrt(128.0f);
    int step = int(num_tgs.x) * 32;
    int gi0 = int(tgid.x) * 32 + sub_id;

    int total_q4 = t_cnt * 128;
    device const bfloat4* qb4 = (device const bfloat4*)(q_idx + ulong(t_base) * 512ul);
    for (int i = int(tid); i < total_q4; i += 256) s_q[i] = qb4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_shared_ok != 0) {
        for (int gi = gi0; gi < max_ng; gi += step) {
            device const bfloat4* kg4 = (device const bfloat4*)(k_grp + ulong(gi) * 128ul);
            float4 k0 = float4(kg4[lane8 + 0]);
            float4 k1 = float4(kg4[lane8 + 8]);
            float4 k2 = float4(kg4[lane8 + 16]);
            float4 k3 = float4(kg4[lane8 + 24]);
            for (int q = 0; q < t_cnt; ++q) {
                if (gi >= s_ng[q]) continue;
                threadgroup const bfloat4* sq = s_q + q * 128;
                float ssum = 0.0f;
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    threadgroup const bfloat4* sqh = sq + h * 32;
                    float4 acc = fma(float4(sqh[lane8 + 24]), k3,
                                 fma(float4(sqh[lane8 + 16]), k2,
                                 fma(float4(sqh[lane8 + 8]), k1, float4(sqh[lane8 + 0]) * k0)));
                    float part = (acc.x + acc.y) + (acc.z + acc.w);
                    ssum += max(qsa_reduce8_m(part), 0.0f);
                }
                if (lane8 == 0) {
                    float sc = max(ssum * inv_sqrt_d, 0.0f);
                    keys_buf[ulong(t_base + q) * ulong(p.keys_stride) + ulong(gi)] = (sc == 0.0f) ? 0u : as_type<uint>(sc);
                }
            }
        }
    } else {
        for (int gi = gi0; gi < max_ng; gi += step) {
            for (int q = 0; q < t_cnt; ++q) {
                if (gi >= s_ng[q]) continue;
                device const bfloat4* kg4 = (device const bfloat4*)(k_grp + ulong(s_gstart[q] + gi) * 128ul);
                float4 k0 = float4(kg4[lane8 + 0]);
                float4 k1 = float4(kg4[lane8 + 8]);
                float4 k2 = float4(kg4[lane8 + 16]);
                float4 k3 = float4(kg4[lane8 + 24]);
                threadgroup const bfloat4* sq = s_q + q * 128;
                float ssum = 0.0f;
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    threadgroup const bfloat4* sqh = sq + h * 32;
                    float4 acc = fma(float4(sqh[lane8 + 24]), k3,
                                 fma(float4(sqh[lane8 + 16]), k2,
                                 fma(float4(sqh[lane8 + 8]), k1, float4(sqh[lane8 + 0]) * k0)));
                    float part = (acc.x + acc.y) + (acc.z + acc.w);
                    ssum += max(qsa_reduce8_m(part), 0.0f);
                }
                if (lane8 == 0) {
                    float sc = max(ssum * inv_sqrt_d, 0.0f);
                    keys_buf[ulong(t_base + q) * ulong(p.keys_stride) + ulong(gi)] = (sc == 0.0f) ? 0u : as_type<uint>(sc);
                }
            }
        }
    }
}

/* Stage 1 of Unlimited-Context QSA Indexer (1M+ tokens): multi-TG parallel scoring into global keys_buf. */
kernel void qsa_indexer_score_global_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp [[buffer(1)]],
    device const int* q_pos [[buffer(2)]],
    device uint* keys_buf [[buffer(3)]],
    constant QsaIndexerGlobalParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    int query_count = q_pos[t] + 1;
    if (query_count <= p.budget) return;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    int ng = min(complete_groups, p.keys_stride), g_start = complete_groups - ng;
    float inv_sqrt_d = rsqrt(float(p.D));
    device const bfloat* qt = q_idx + ulong(t) * ulong(p.H) * ulong(p.D);
    device uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    int step = int(num_tgs.x) * 256;
    for (int gi = int(tgid.x) * 256 + int(tid); gi < ng; gi += step) {
        keys[gi] = qsa_score_group_key_m(qt, k_grp + ulong(g_start + gi) * ulong(p.D), p.H, p.D, inv_sqrt_d);
    }
}

/* Stage 2 of Unlimited-Context QSA Indexer: exact 3-pass (11+11+10 bit) SIMD-parallel radix select + compaction. */
kernel void qsa_indexer_radix_select_global_k(
    device const uint* keys_buf [[buffer(0)]],
    device const int* q_pos [[buffer(1)]],
    device int* out_topk [[buffer(2)]],
    constant QsaIndexerGlobalParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    int pos = q_pos[t];
    int out_w = p.budget + p.compress_ratio - 1;
    device int* out_row = out_topk + ulong(t) * ulong(out_w);
    if (pos < 0) {
        for (int i = int(tid); i < out_w; i += 256) out_row[i] = -1;
        return;
    }
    int query_count = pos + 1;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    if (query_count <= p.budget) {
        for (int i = int(tid); i < out_w; i += 256) out_row[i] = (i < query_count) ? i : -1;
        return;
    }
    threadgroup atomic_uint hist[2048];
    threadgroup int s_gt[512];
    threadgroup int s_eq_gi[2048];
    threadgroup uint s_eq_k[2048];
    threadgroup uint sg_tot[8], sg_eq[8], s_state[6];
    threadgroup atomic_uint s_cnt[2];
    int ng = min(complete_groups, p.keys_stride), g_start = complete_groups - ng;
    int g_budget = min(p.budget / p.compress_ratio, ng);
    qsa_radix_compact_3pass_m(keys_buf + ulong(t) * ulong(p.keys_stride), out_row,
                              hist, s_gt, s_eq_gi, s_eq_k, sg_tot, sg_eq, s_state, s_cnt,
                              ng, g_start, g_budget, complete_groups, query_count,
                              p.compress_ratio, p.budget, tid, simd_lane, simd_id);
}

/* Multi-TG Split-Histogram Radix Select for long-context small-T decode (T <= 16, ng >= 8192):
 * Fans Pass 0 histogram & Pass 1 filter-collect across up to 64 TGs/query (saturating all GPU cores!),
 * then completes Pass 1/2 + deterministic ascending Bitonic sort inside TG SRAM (0-ULP bit-identical!). */
kernel void qsa_radix_split_zero_k(
    device const int* q_pos [[buffer(0)]],
    device int* out_topk [[buffer(1)]],
    device atomic_uint* g_hist [[buffer(2)]],
    device uint* g_state [[buffer(3)]],
    device atomic_uint* g_cnt [[buffer(4)]],
    constant QsaIndexerGlobalParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    device atomic_uint* hrow = g_hist + ulong(t) * 2048ul;
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&hrow[b], 0u, memory_order_relaxed);
    }
    if (tid < 2u) {
        atomic_store_explicit(&g_cnt[ulong(t) * 2ul + ulong(tid)], 0u, memory_order_relaxed);
    }
    int pos = q_pos[t];
    int out_w = p.budget + p.compress_ratio - 1;
    device int* out_row = out_topk + ulong(t) * ulong(out_w);
    device uint* st = g_state + ulong(t) * 8ul;
    if (pos < 0) {
        for (int i = int(tid); i < out_w; i += 256) out_row[i] = -1;
        if (tid == 0u) st[6] = 2u;
        return;
    }
    int query_count = pos + 1;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    if (query_count <= p.budget) {
        for (int i = int(tid); i < out_w; i += 256) out_row[i] = (i < query_count) ? i : -1;
        if (tid == 0u) st[6] = 2u;
        return;
    }
    int ng = min(complete_groups, p.keys_stride);
    int g_budget = min(p.budget / p.compress_ratio, ng);
    if (ng <= 0 || g_budget <= 0) {
        for (int i = int(tid); i < p.budget; i += 256) out_row[i] = -1;
        if (int(tid) < p.compress_ratio - 1) {
            int p_idx = complete_groups * p.compress_ratio + int(tid);
            out_row[p.budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
        }
        if (tid == 0u) st[6] = 2u;
        return;
    }
    if (tid == 0u) {
        st[0] = 0u; st[1] = 0u; st[2] = uint(g_budget); st[3] = 0u;
        st[4] = 0u; st[5] = 0u; st[6] = (g_budget > 512) ? 1u : 0u; st[7] = uint(ng);
    }
}

kernel void qsa_radix_split_hist0_k(
    device const uint* keys_buf [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    device const uint* g_state [[buffer(2)]],
    constant QsaIndexerGlobalParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    device const uint* st = g_state + ulong(t) * 8ul;
    if (st[6] != 0u) return;
    int ng = int(st[7]);
    int chunk = (ng + int(num_tgs.x) - 1) / int(num_tgs.x);
    int c0 = int(tgid.x) * chunk;
    int c1 = min(ng, c0 + chunk);
    if (c0 >= c1) return;

    threadgroup atomic_uint lhist[2048];
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    for (int gi = c0 + int(tid); gi < c1; gi += 256) {
        atomic_fetch_add_explicit(&lhist[(keys[gi] >> 21u) & 0x7FFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* hrow = g_hist + ulong(t) * 2048ul;
    for (int b = int(tid); b < 2048; b += 256) {
        uint c = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        if (c != 0u) atomic_fetch_add_explicit(&hrow[b], c, memory_order_relaxed);
    }
}

kernel void qsa_radix_split_scan0_k(
    device atomic_uint* g_hist [[buffer(0)]],
    device uint* g_state [[buffer(1)]],
    constant QsaIndexerGlobalParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    device uint* st = g_state + ulong(t) * 8ul;
    if (st[6] != 0u) return;

    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_tot[8], s_state[6];
    device atomic_uint* hrow = g_hist + ulong(t) * 2048ul;
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&hist[b], atomic_load_explicit(&hrow[b], memory_order_relaxed), memory_order_relaxed);
    }
    if (tid < 6u) s_state[tid] = st[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_radix_hist_scan_m(hist, sg_tot, s_state, 2048, 21u, 0x7FFu, 0u, 0u, tid, simd_lane, simd_id);
    if (tid == 0u) {
        st[0] = s_state[0];
        st[1] = s_state[1];
        st[2] = s_state[2];
        st[3] = 1u; /* pass_done = 1 */
        st[4] = s_state[4];
        st[5] = s_state[5];
        if (s_state[5] > 2048u) st[6] = 3u; /* run multi-TG Pass 1 (22-bit prefix!) */
    }
    if (s_state[5] > 2048u) {
        for (int b = int(tid); b < 2048; b += 256) {
            atomic_store_explicit(&hrow[b], 0u, memory_order_relaxed);
        }
    }
}

kernel void qsa_radix_split_hist1_k(
    device const uint* keys_buf [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    device const uint* g_state [[buffer(2)]],
    constant QsaIndexerGlobalParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    device const uint* st = g_state + ulong(t) * 8ul;
    if (st[6] != 3u) return;
    int ng = int(st[7]);
    uint bi0 = st[4];
    int chunk = (ng + int(num_tgs.x) - 1) / int(num_tgs.x);
    int c0 = int(tgid.x) * chunk;
    int c1 = min(ng, c0 + chunk);
    if (c0 >= c1) return;

    threadgroup atomic_uint lhist[2048];
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    for (int gi = c0 + int(tid); gi < c1; gi += 256) {
        uint k = keys[gi];
        if ((k >> 21u) == bi0) {
            atomic_fetch_add_explicit(&lhist[(k >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* hrow = g_hist + ulong(t) * 2048ul;
    for (int b = int(tid); b < 2048; b += 256) {
        uint c = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        if (c != 0u) atomic_fetch_add_explicit(&hrow[b], c, memory_order_relaxed);
    }
}

kernel void qsa_radix_split_scan1_k(
    device const atomic_uint* g_hist [[buffer(0)]],
    device uint* g_state [[buffer(1)]],
    constant QsaIndexerGlobalParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    device uint* st = g_state + ulong(t) * 8ul;
    if (st[6] != 3u) return;

    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_tot[8], s_state[6];
    device const atomic_uint* hrow = g_hist + ulong(t) * 2048ul;
    for (int b = int(tid); b < 2048; b += 256) {
        atomic_store_explicit(&hist[b], atomic_load_explicit(&hrow[b], memory_order_relaxed), memory_order_relaxed);
    }
    if (tid < 6u) s_state[tid] = st[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_radix_hist_scan_m(hist, sg_tot, s_state, 2048, 10u, 0x7FFu, s_state[0], s_state[1], tid, simd_lane, simd_id);
    if (tid == 0u) {
        st[0] = s_state[0];
        st[1] = s_state[1];
        st[2] = s_state[2];
        st[3] = 2u; /* pass_done = 2 */
        st[4] = s_state[0] >> 10u; /* 22-bit threshold prefix */
        st[5] = s_state[5];
        st[6] = (s_state[5] <= 2048u) ? 0u : 1u;
    }
}

kernel void qsa_radix_split_collect_k(
    device const uint* keys_buf [[buffer(0)]],
    device const uint* g_state [[buffer(1)]],
    device atomic_uint* g_cnt [[buffer(2)]],
    device int* g_gt_gi [[buffer(3)]],
    device int* g_eq_gi [[buffer(4)]],
    device uint* g_eq_k [[buffer(5)]],
    constant QsaIndexerGlobalParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    device const uint* st = g_state + ulong(t) * 8ul;
    if (st[6] != 0u) return;
    int ng = int(st[7]);
    uint shift = (st[3] == 1u) ? 21u : 10u;
    uint thr_hi = st[4];
    int chunk = (ng + int(num_tgs.x) - 1) / int(num_tgs.x);
    int c0 = int(tgid.x) * chunk;
    int c1 = min(ng, c0 + chunk);
    if (c0 >= c1) return;

    device const uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    device atomic_uint* cnt = g_cnt + ulong(t) * 2ul;
    device int* gt_row = g_gt_gi + ulong(t) * 512ul;
    device int* eq_row = g_eq_gi + ulong(t) * 2048ul;
    device uint* eqk_row = g_eq_k + ulong(t) * 2048ul;
    for (int gi = c0 + int(tid); gi < c1; gi += 256) {
        uint k = keys[gi];
        uint hi = k >> shift;
        if (hi > thr_hi) {
            uint pos = atomic_fetch_add_explicit(&cnt[0], 1u, memory_order_relaxed);
            if (pos < 512u) gt_row[pos] = gi;
        } else if (hi == thr_hi) {
            uint pos = atomic_fetch_add_explicit(&cnt[1], 1u, memory_order_relaxed);
            if (pos < 2048u) { eq_row[pos] = gi; eqk_row[pos] = k; }
        }
    }
}

kernel void qsa_radix_split_finish_k(
    device const uint* keys_buf [[buffer(0)]],
    device const int* q_pos [[buffer(1)]],
    device int* out_topk [[buffer(2)]],
    device const uint* g_state [[buffer(3)]],
    device const atomic_uint* g_cnt [[buffer(4)]],
    device const int* g_gt_gi [[buffer(5)]],
    device const int* g_eq_gi [[buffer(6)]],
    device const uint* g_eq_k [[buffer(7)]],
    constant QsaIndexerGlobalParams& p [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    device const uint* st = g_state + ulong(t) * 8ul;
    uint flag = st[6];
    if (flag == 2u) return;

    int pos = q_pos[t];
    int query_count = pos + 1;
    int complete_groups = (p.num_groups > 0) ? min(p.num_groups, query_count / p.compress_ratio) : (query_count / p.compress_ratio);
    int out_w = p.budget + p.compress_ratio - 1;
    device int* out_row = out_topk + ulong(t) * ulong(out_w);
    int ng = min(complete_groups, p.keys_stride);
    int g_start = complete_groups - ng;
    int g_budget = min(p.budget / p.compress_ratio, ng);

    threadgroup atomic_uint hist[2048];
    threadgroup int s_gt[512];
    threadgroup int s_eq_gi[2048];
    threadgroup uint s_eq_k[2048];
    threadgroup uint sg_tot[8], sg_eq[8], s_state[6];
    threadgroup atomic_uint s_cnt[2];

    if (flag == 1u) {
        qsa_radix_compact_3pass_m(keys_buf + ulong(t) * ulong(p.keys_stride), out_row,
                                  hist, s_gt, s_eq_gi, s_eq_k, sg_tot, sg_eq, s_state, s_cnt,
                                  ng, g_start, g_budget, complete_groups, query_count,
                                  p.compress_ratio, p.budget, tid, simd_lane, simd_id);
        return;
    }

    device const atomic_uint* cnt = g_cnt + ulong(t) * 2ul;
    int n_gt = min(512, int(atomic_load_explicit(&cnt[0], memory_order_relaxed)));
    int n_eq = min(2048, int(atomic_load_explicit(&cnt[1], memory_order_relaxed)));
    int first_pass = int(st[3]); /* 1 or 2 */
    if (tid < 6u) s_state[tid] = st[tid];
    if (tid == 0u) atomic_store_explicit(&s_cnt[0], uint(n_gt), memory_order_relaxed);
    if (tid == 1u) atomic_store_explicit(&s_cnt[1], 0u, memory_order_relaxed);
    device const int* gt_row = g_gt_gi + ulong(t) * 512ul;
    device const int* eq_row = g_eq_gi + ulong(t) * 2048ul;
    device const uint* eqk_row = g_eq_k + ulong(t) * 2048ul;
    for (int i = int(tid); i < n_gt; i += 256) s_gt[i] = gt_row[i];
    for (int i = int(tid); i < n_eq; i += 256) { s_eq_gi[i] = eq_row[i]; s_eq_k[i] = eqk_row[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = first_pass; pass < 3; ++pass) {
        uint shift = (pass == 1) ? 10u : 0u;
        uint bmask = (pass == 1) ? 0x7FFu : 0x3FFu;
        int nbins = (pass == 1) ? 2048 : 1024;
        uint pval = s_state[0], pmask = s_state[1];
        for (int b = int(tid); b < nbins; b += 256) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(tid); j < n_eq; j += 256) {
            uint k = s_eq_k[j];
            if ((k & pmask) == pval) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & bmask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_radix_hist_scan_m(hist, sg_tot, s_state, nbins, shift, bmask, pval, pmask, tid, simd_lane, simd_id);
    }

    uint thr = s_state[0];
    for (int j = int(tid); j < n_eq; j += 256) {
        uint k = s_eq_k[j];
        int gi = s_eq_gi[j];
        if (k > thr) {
            uint p_idx = atomic_fetch_add_explicit(&s_cnt[0], 1u, memory_order_relaxed);
            if (p_idx < 512u) s_gt[p_idx] = gi;
        } else if (k == thr) {
            uint p_idx = atomic_fetch_add_explicit(&s_cnt[1], 1u, memory_order_relaxed);
            if (p_idx < 2048u) atomic_store_explicit(&hist[p_idx], uint(gi), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total_gt = min(512, int(atomic_load_explicit(&s_cnt[0], memory_order_relaxed)));
    int total_tie = min(2048, int(atomic_load_explicit(&s_cnt[1], memory_order_relaxed)));
    for (int i = int(tid); i < total_tie; i += 256) {
        s_eq_gi[i] = int(atomic_load_explicit(&hist[i], memory_order_relaxed));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bitonic_sort_tg_int_m(s_gt, total_gt, tid);
    bitonic_sort_tg_int_m(s_eq_gi, total_tie, tid);

    int R = p.compress_ratio;
    for (int g = int(tid); g < g_budget; g += 256) {
        int gi = (g < total_gt) ? s_gt[g] : s_eq_gi[g - total_gt];
        int g_abs = g_start + gi;
        for (int r = 0; r < R; ++r) out_row[g * R + r] = g_abs * R + r;
    }
    int filled = g_budget * R;
    for (int i = filled + int(tid); i < p.budget; i += 256) out_row[i] = -1;
    if (int(tid) < R - 1) {
        int p_idx = complete_groups * R + int(tid);
        out_row[p.budget + int(tid)] = (p_idx < query_count) ? p_idx : -1;
    }
}

struct ScatterRowsRingParams {
    int src_stride;
    int src_col_offset;
    int dst_stride;
    int T;
    int cols;
    int ring_cap;
};

kernel void scatter_rows_ring_bf16_k(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    constant ScatterRowsRingParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong total = ulong(p.T) * ulong(p.cols);
    if (ulong(gid) >= total) return;
    int t = int(ulong(gid) / ulong(p.cols));
    int c = int(ulong(gid) - ulong(t) * ulong(p.cols));
    int pos = positions[t];
    if (pos < 0) return;
    int slot = (p.ring_cap > 0)
        ? (((p.ring_cap & (p.ring_cap - 1)) == 0) ? (pos & (p.ring_cap - 1)) : (pos % p.ring_cap))
        : pos;
    dst[ulong(slot) * ulong(p.dst_stride) + ulong(c)] =
        src[ulong(t) * ulong(p.src_stride) + ulong(p.src_col_offset + c)];
}

/* ============================================================================
 * 8. DFlash2 Kernels (Grouped Dynamic Conv, SWA GQA,
 *    Clamp, Broadcast iHC, Exact 2-Pass Register-Resident Top-K)
 * ============================================================================ */

struct DFlashConvParams {
    int T;
    int D;
    int block_size;
    int taps;
    int group_size;
    int num_groups;
    int side;
};

kernel void dflash_grouped_conv_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* delta [[buffer(1)]],
    device const bfloat* base_k [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DFlashConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = p.T * p.D;
    if (int(gid) >= total) return;
    int t = int(gid) / p.D;
    int d = int(gid) - t * p.D;
    int g = d / p.group_size;
    int pos = t % p.block_size;
    ulong delta_stride = ulong(2 * p.taps * p.num_groups);
    ulong delta_side_off = ulong(t) * delta_stride + ulong(p.side * p.taps * p.num_groups);
    ulong base_side_off = ulong(p.side * p.taps * p.D);
    float acc = 0.0f;
    for (int tap = 0; tap < p.taps; ++tap) {
        if (tap <= pos) {
            float c = float(base_k[base_side_off + ulong(tap * p.D + d)]) +
                      float(delta[delta_side_off + ulong(tap * p.num_groups + g)]);
            acc += c * float(x[ulong(t - tap) * ulong(p.D) + ulong(d)]);
        }
    }
    out[gid] = bfloat(acc);
}

kernel void dflash_grouped_conv_add_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* delta [[buffer(1)]],
    device const bfloat* base_k [[buffer(2)]],
    device bfloat* inout_res [[buffer(3)]],
    constant DFlashConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = p.T * p.D;
    if (int(gid) >= total) return;
    int t = int(gid) / p.D;
    int d = int(gid) - t * p.D;
    int g = d / p.group_size;
    int pos = t % p.block_size;
    ulong delta_stride = ulong(2 * p.taps * p.num_groups);
    ulong delta_side_off = ulong(t) * delta_stride + ulong(p.side * p.taps * p.num_groups);
    ulong base_side_off = ulong(p.side * p.taps * p.D);
    float acc = 0.0f;
    for (int tap = 0; tap < p.taps; ++tap) {
        if (tap <= pos) {
            float c = float(base_k[base_side_off + ulong(tap * p.D + d)]) +
                      float(delta[delta_side_off + ulong(tap * p.num_groups + g)]);
            acc += c * float(x[ulong(t - tap) * ulong(p.D) + ulong(d)]);
        }
    }
    bfloat conv_v = bfloat(acc);
    inout_res[gid] = bfloat(float(inout_res[gid]) + float(conv_v));
}

struct DFlashGqaParams {
    int T;
    int kv_len;
    int kv_ring_cap;
    int swa_window;
    int is_causal;
    int Hq;
    int Hkv;
    int D;
    float scale;
};

kernel void gqa_attn_dflash_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const int* q_pos [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant DFlashGqaParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hq = int(tgid.x);
    int t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T) return;
    int hkv = hq / (p.Hq / p.Hkv);
    int pos = q_pos[t];
    int eff_kv = (p.kv_len > 0) ? p.kv_len : (q_pos[p.T - 1] + 1);
    int kp_end = (p.is_causal != 0) ? min(eff_kv, pos + 1) : eff_kv;
    int k_start = (p.swa_window > 0 && pos > p.swa_window) ? (pos - p.swa_window) : 0;
    bool ring_pow2 = (p.kv_ring_cap > 0 && (p.kv_ring_cap & (p.kv_ring_cap - 1)) == 0);
    int ring_mask = p.kv_ring_cap - 1;
    uint n_sg = (tg_size2.x + 31u) / 32u;

    device const bfloat* qr = q + (ulong(t) * ulong(p.Hq) + ulong(hq)) * ulong(p.D);
    device bfloat* out_row = out + (ulong(t) * ulong(p.Hq) + ulong(hq)) * ulong(p.D);
    if (p.D == 256 || p.D == 128) {
        device const bfloat4* qr4 = (device const bfloat4*)qr;
        int d4_0 = int(simd_lane), d4_1 = int(simd_lane) + 32;
        float4 q0 = float4(qr4[d4_0]) * p.scale;
        float4 q1 = (p.D == 256) ? (float4(qr4[d4_1]) * p.scale) : float4(0.0f);
        float m_cur = -FLT_MAX, l_cur = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);

        for (int kp = k_start + int(simd_id); kp < kp_end; kp += int(n_sg)) {
            int kp_slot = (p.kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % p.kv_ring_cap)) : kp;
            ulong kv_off = (ulong(kp_slot) * ulong(p.Hkv) + ulong(hkv)) * ulong(p.D);
            device const bfloat4* kr4 = (device const bfloat4*)(k_cache + kv_off);
            device const bfloat4* vr4 = (device const bfloat4*)(v_cache + kv_off);
            float d = dot(q0, float4(kr4[d4_0])) + ((p.D == 256) ? dot(q1, float4(kr4[d4_1])) : 0.0f);
            float sc = simd_sum(d);
            float m_new = max(m_cur, sc);
            float exp_old = (m_cur == -FLT_MAX) ? 0.0f : exp(m_cur - m_new);
            float exp_new = exp(sc - m_new);
            l_cur = fma(l_cur, exp_old, exp_new);
            o0 = fma(float4(vr4[d4_0]), exp_new, o0 * exp_old);
            if (p.D == 256) o1 = fma(float4(vr4[d4_1]), exp_new, o1 * exp_old);
            m_cur = m_new;
        }
        threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
        if (p.D == 256) {
            gqa_merge_sg_m<256>(sm_m, sm_l, sm_o, m_cur, l_cur, o0, o1, d4_0 * 4, d4_1 * 4,
                                tid, simd_lane, simd_id, n_sg, out_row);
        } else {
            gqa_merge_sg_m<128>(sm_m, sm_l, sm_o, m_cur, l_cur, o0, o1, d4_0 * 4, 0,
                                tid, simd_lane, simd_id, n_sg, out_row);
        }
        return;
    }
    /* Generic fallback for D != 256 && D != 128 */
    threadgroup float sq[256];
    threadgroup float smem[8];
    if (int(tid) < p.D) sq[tid] = float(qr[tid]) * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_cur = -FLT_MAX, l_cur = 0.0f, o_acc = 0.0f;
    for (int kp = k_start; kp < kp_end; ++kp) {
        int kp_slot = (p.kv_ring_cap > 0) ? (ring_pow2 ? (kp & ring_mask) : (kp % p.kv_ring_cap)) : kp;
        device const bfloat* kr = k_cache + (ulong(kp_slot) * ulong(p.Hkv) + ulong(hkv)) * ulong(p.D);
        device const bfloat* vr = v_cache + (ulong(kp_slot) * ulong(p.Hkv) + ulong(hkv)) * ulong(p.D);
        float dotv = (int(tid) < p.D) ? (sq[tid] * float(kr[tid])) : 0.0f;
        float sc = tg_reduce_sum_m(dotv, smem, n_sg * 32u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_cur, sc);
        float exp_old = (m_cur == -FLT_MAX) ? 0.0f : exp(m_cur - m_new);
        float exp_new = exp(sc - m_new);
        l_cur = l_cur * exp_old + exp_new;
        if (int(tid) < p.D) o_acc = o_acc * exp_old + exp_new * float(vr[tid]);
        m_cur = m_new;
    }
    if (int(tid) < p.D) {
        out[(ulong(t) * ulong(p.Hq) + ulong(hq)) * ulong(p.D) + ulong(tid)] =
            bfloat((l_cur > 0.0f) ? (o_acc / l_cur) : 0.0f);
    }
}

struct ClampParams {
    long n;
    float min_v;
    float max_v;
};

kernel void clamp_bf16_k(
    device bfloat* x [[buffer(0)]],
    constant ClampParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= p.n) return;
    x[gid] = bfloat(clamp(float(x[gid]), p.min_v, p.max_v));
}

struct BroadcastIhcParams {
    int T;
    int D;
    int hc_mult;
};

kernel void broadcast_rows_ihc_k(
    device const bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant BroadcastIhcParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int total = p.T * p.hc_mult * p.D;
    if (int(gid) >= total) return;
    int d = int(gid) % p.D;
    int t = int(gid) / (p.hc_mult * p.D);
    out[gid] = x[ulong(t) * ulong(p.D) + ulong(d)];
}

struct TopkStage1Params {
    int rows;
    int cols;
    int top_k;
    int num_chunks;
};

inline uint f32_to_ordered_u32_m(float v) {
    if (isnan(v)) return 0u;
    uint u = as_type<uint>(v);
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

inline bool topk_u32_better(uint au, int ai, uint bu, int bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return (au > bu) || (au == bu && ai < bi);
}

/* Zero-spill lazy-rescan register-only Top-K selection:
 * Maps f32 -> order-preserving u32 ONCE on load (0 isnan branches in inner loop!), caches each thread's local max,
 * and ONLY rescans registers in the 1 winning thread per k (255/256 threads do 0 rescans!). */
template <int MAX_LOC>
static inline void topk_select_from_regs_m(
    thread const uint (&reg_u)[MAX_LOC], thread const float (&reg_v)[MAX_LOC],
    thread const int (&reg_i)[MAX_LOC], uint active_mask, int top_k,
    threadgroup uint (*sg_u)[8], threadgroup float (*sg_v)[8], threadgroup int (*sg_i)[8],
    device int* dst_ids, device float* dst_vals, ulong out_base,
    uint tid, uint simd_lane, uint simd_id)
{
    uint cur_u = 0u; float cur_v = -FLT_MAX; int cur_i = -1, cur_j = -1;
    #pragma clang loop unroll(full)
    for (int j = 0; j < MAX_LOC; ++j) {
        if (((active_mask >> uint(j)) & 1u) != 0u && topk_u32_better(reg_u[j], reg_i[j], cur_u, cur_i)) {
            cur_u = reg_u[j]; cur_v = reg_v[j]; cur_i = reg_i[j]; cur_j = j;
        }
    }
    for (int k = 0; k < top_k; ++k) {
        int b = k & 1;
        uint bu = cur_u; float bv = cur_v; int bi = cur_i;
        for (ushort off = 16; off > 0; off >>= 1) {
            uint ou = simd_shuffle_down(bu, off);
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (topk_u32_better(ou, oi, bu, bi)) { bu = ou; bv = ov; bi = oi; }
        }
        if (simd_lane == 0u) { sg_u[b][simd_id] = bu; sg_v[b][simd_id] = bv; sg_i[b][simd_id] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gu = sg_u[b][0]; float gv = sg_v[b][0]; int gi = sg_i[b][0];
        #pragma clang loop unroll(full)
        for (int s = 1; s < 8; ++s) {
            if (topk_u32_better(sg_u[b][s], sg_i[b][s], gu, gi)) { gu = sg_u[b][s]; gv = sg_v[b][s]; gi = sg_i[b][s]; }
        }
        if (tid == 0u) { dst_ids[out_base + ulong(k)] = gi; dst_vals[out_base + ulong(k)] = gv; }
        if (cur_i == gi && cur_j >= 0) {
            active_mask &= ~(1u << uint(cur_j));
            cur_u = 0u; cur_v = -FLT_MAX; cur_i = -1; cur_j = -1;
            #pragma clang loop unroll(full)
            for (int j = 0; j < MAX_LOC; ++j) {
                if (((active_mask >> uint(j)) & 1u) != 0u && topk_u32_better(reg_u[j], reg_i[j], cur_u, cur_i)) {
                    cur_u = reg_u[j]; cur_v = reg_v[j]; cur_i = reg_i[j]; cur_j = j;
                }
            }
        }
    }
}

template <int MAX_LOC>
static inline void topk_stage1_impl(
    device const float* scores, device int* chunk_ids, device float* chunk_vals,
    constant TopkStage1Params& p, threadgroup uint (*sg_u)[8], threadgroup float (*sg_v)[8], threadgroup int (*sg_i)[8],
    uint2 tgid, uint tid, uint simd_lane, uint simd_id)
{
    int chunk = int(tgid.x), row = int(tgid.y);
    if (chunk >= p.num_chunks || row >= p.rows) return;
    int chunk_len = (p.cols + p.num_chunks - 1) / p.num_chunks;
    int c0 = chunk * chunk_len, c1 = min(p.cols, c0 + chunk_len);
    device const float* rptr = scores + ulong(row) * ulong(p.cols);
    uint reg_u[MAX_LOC]; float reg_v[MAX_LOC]; int reg_i[MAX_LOC]; uint active_mask = 0u;
    #pragma clang loop unroll(full)
    for (int j = 0; j < MAX_LOC; ++j) {
        int c = c0 + int(tid) + j * 256;
        if (c < c1) {
            float v = rptr[c];
            reg_u[j] = f32_to_ordered_u32_m(v); reg_v[j] = v; reg_i[j] = c; active_mask |= (1u << uint(j));
        } else {
            reg_u[j] = 0u; reg_v[j] = -FLT_MAX; reg_i[j] = -1;
        }
    }
    topk_select_from_regs_m<MAX_LOC>(reg_u, reg_v, reg_i, active_mask, p.top_k, sg_u, sg_v, sg_i, chunk_ids, chunk_vals,
                                     (ulong(row) * ulong(p.num_chunks) + ulong(chunk)) * ulong(p.top_k),
                                     tid, simd_lane, simd_id);
}

template <int MAX_LOC>
static inline void topk_stage2_impl(
    device const int* chunk_ids, device const float* chunk_vals,
    device int* out_ids, device float* out_vals,
    constant TopkStage1Params& p, threadgroup uint (*sg_u)[8], threadgroup float (*sg_v)[8], threadgroup int (*sg_i)[8],
    uint tgid, uint tid, uint simd_lane, uint simd_id)
{
    int row = int(tgid);
    if (row >= p.rows) return;
    int total_cands = p.num_chunks * p.top_k;
    ulong in_base = ulong(row) * ulong(total_cands);
    uint reg_u[MAX_LOC]; float reg_v[MAX_LOC]; int reg_i[MAX_LOC]; uint active_mask = 0u;
    #pragma clang loop unroll(full)
    for (int j = 0; j < MAX_LOC; ++j) {
        int c = int(tid) + j * 256;
        if (c < total_cands) {
            int ci = chunk_ids[in_base + ulong(c)];
            if (ci >= 0) {
                float v = chunk_vals[in_base + ulong(c)];
                reg_u[j] = f32_to_ordered_u32_m(v); reg_v[j] = v; reg_i[j] = ci; active_mask |= (1u << uint(j));
            } else {
                reg_u[j] = 0u; reg_v[j] = -FLT_MAX; reg_i[j] = -1;
            }
        } else {
            reg_u[j] = 0u; reg_v[j] = -FLT_MAX; reg_i[j] = -1;
        }
    }
    topk_select_from_regs_m<MAX_LOC>(reg_u, reg_v, reg_i, active_mask, p.top_k, sg_u, sg_v, sg_i, out_ids, out_vals,
                                     ulong(row) * ulong(p.top_k), tid, simd_lane, simd_id);
}

kernel void topk_f32_stage1_k(
    device const float* scores [[buffer(0)]], device int* chunk_ids [[buffer(1)]],
    device float* chunk_vals [[buffer(2)]], constant TopkStage1Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sg_u[2][8]; threadgroup float sg_v[2][8]; threadgroup int sg_i[2][8];
    topk_stage1_impl<16>(scores, chunk_ids, chunk_vals, p, sg_u, sg_v, sg_i, tgid, tid, simd_lane, simd_id);
}

kernel void topk_f32_stage1_loc8_k(
    device const float* scores [[buffer(0)]], device int* chunk_ids [[buffer(1)]],
    device float* chunk_vals [[buffer(2)]], constant TopkStage1Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sg_u[2][8]; threadgroup float sg_v[2][8]; threadgroup int sg_i[2][8];
    topk_stage1_impl<8>(scores, chunk_ids, chunk_vals, p, sg_u, sg_v, sg_i, tgid, tid, simd_lane, simd_id);
}

kernel void topk_f32_stage2_k(
    device const int* chunk_ids [[buffer(0)]], device const float* chunk_vals [[buffer(1)]],
    device int* out_ids [[buffer(2)]], device float* out_vals [[buffer(3)]],
    constant TopkStage1Params& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sg_u[2][8]; threadgroup float sg_v[2][8]; threadgroup int sg_i[2][8];
    topk_stage2_impl<16>(chunk_ids, chunk_vals, out_ids, out_vals, p, sg_u, sg_v, sg_i, tgid, tid, simd_lane, simd_id);
}

kernel void topk_f32_stage2_loc8_k(
    device const int* chunk_ids [[buffer(0)]], device const float* chunk_vals [[buffer(1)]],
    device int* out_ids [[buffer(2)]], device float* out_vals [[buffer(3)]],
    constant TopkStage1Params& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sg_u[2][8]; threadgroup float sg_v[2][8]; threadgroup int sg_i[2][8];
    topk_stage2_impl<8>(chunk_ids, chunk_vals, out_ids, out_vals, p, sg_u, sg_v, sg_i, tgid, tid, simd_lane, simd_id);
}

/* ============================================================================
 * Loom V2 Global-Pool Batched & Paged Kernels (Phase A — Apple Silicon Metal)
 * ============================================================================ */

struct Conv1dBatchedParams {
    int B;
    int C;
    int K;
    int dil;
    int apply_silu;
};

kernel void causal_conv1d_batched_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* state_pool [[buffer(2)]],
    device const int* state_in_slots [[buffer(3)]],
    device const int* state_out_slots [[buffer(4)]],
    device const int* cu_tokens [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Conv1dBatchedParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), b = int(gid.y);
    if (c >= p.C || b >= p.B) return;
    int t0 = cu_tokens[b], t1 = cu_tokens[b + 1];
    if (t1 <= t0) return;
    int slen = (p.K - 1) * p.dil;
    ulong slot_elems = ulong(p.C) * ulong(slen);
    causal_conv1d_impl(
        x, w,
        state_pool + ulong(state_in_slots[b]) * slot_elems + ulong(c) * ulong(slen),
        state_pool + ulong(state_out_slots[b]) * slot_elems + ulong(c) * ulong(slen),
        out, c, t0, t1, p.C, p.K, p.dil, p.apply_silu);
}

struct DeltaNetBatchedParams {
    int B;
    int Hk;
    int Hv;
    int emit_out;
    float eps;
};

kernel void gated_delta_rule_batched_bf16_k(
    device const bfloat* mixed_qkv [[buffer(0)]],
    device const bfloat* a_in [[buffer(1)]],
    device const bfloat* b_in [[buffer(2)]],
    device const bfloat* a_log [[buffer(3)]],
    device const bfloat* dt_bias [[buffer(4)]],
    device float* state_pool_f32 [[buffer(5)]],
    device const int* state_in_slots [[buffer(6)]],
    device const int* state_out_slots [[buffer(7)]],
    device const int* cu_tokens [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant DeltaNetBatchedParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int hv = int(tgid.x), dv_chunk = int(tgid.y), b = int(tgid.z);
    if (hv >= p.Hv || dv_chunk >= 16 || b >= p.B) return;
    int t0 = cu_tokens[b], t1 = cu_tokens[b + 1];
    if (t1 <= t0) return;
    threadgroup float sq[128], sk[128];
    int dv = dv_chunk * 8 + int(lane & 7u);
    ulong slot_elems = ulong(p.Hv) * 16384ul;
    ulong h_off = ulong(hv) * 16384ul + ulong(dv);
    gated_delta_rule_reg_warp_impl<true>(
        mixed_qkv, a_in, b_in, a_log, dt_bias,
        state_pool_f32 + ulong(state_in_slots[b]) * slot_elems + h_off,
        state_pool_f32 + ulong(state_out_slots[b]) * slot_elems + h_off,
        out, sq, sk, hv, dv, p.Hk, p.Hv, t0, t1, p.emit_out, p.eps, lane);
}

struct PagedGqaParams {
    int T;
    int Hq;
    int Hkv;
    int D;
    int has_topk;
    int topk_w;
    int sparse_budget;
    int max_pages;
    int page_size;
    float scale;
};

struct PagedGqaSplitKParams {
    int T;
    int Hq;
    int Hkv;
    int D;
    int has_topk;
    int topk_w;
    int sparse_budget;
    int max_pages;
    int page_size;
    int split_k;
    float scale;
};

kernel void gqa_attn_paged_d256_gqa8_splitk_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* req_page_table [[buffer(5)]],
    device const int* req_slots [[buffer(6)]],
    device const int* token_to_seq [[buffer(7)]],
    device const int* q_pos [[buffer(8)]],
    device const int* topk [[buffer(9)]],
    device float* partial_ws [[buffer(10)]],
    constant PagedGqaSplitKParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hkv = int(tgid.x), sp = int(tgid.y), t = int(tgid.z);
    if (hkv >= p.Hkv || sp >= p.split_k || t >= p.T) return;
    threadgroup float sk[4][256];
    threadgroup float sv[4][256];
    threadgroup int s_valid[4];
    device const int* pt_row = (q_pos[t] >= 0)
                                   ? (req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages))
                                   : nullptr;
    gqa_attn_d256_gqa8_splitk_impl<true, true>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, pt_row, p.page_size, p.sparse_budget,
        q_pos, topk, partial_ws, sk, sv, s_valid,
        p.T, 0, p.Hq, p.Hkv, p.has_topk, p.topk_w, p.split_k, p.scale, tgid, simd_lane, simd_id);
}

kernel void gqa_attn_paged_d256_gqa8_splitk_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const int* req_page_table [[buffer(3)]],
    device const int* req_slots [[buffer(4)]],
    device const int* token_to_seq [[buffer(5)]],
    device const int* q_pos [[buffer(6)]],
    device const int* topk [[buffer(7)]],
    device float* partial_ws [[buffer(8)]],
    constant PagedGqaSplitKParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hkv = int(tgid.x), sp = int(tgid.y), t = int(tgid.z);
    if (hkv >= p.Hkv || sp >= p.split_k || t >= p.T) return;
    threadgroup float sk[4][256];
    threadgroup float sv[4][256];
    threadgroup int s_valid[4];
    device const int* pt_row = (q_pos[t] >= 0)
                                   ? (req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages))
                                   : nullptr;
    gqa_attn_d256_gqa8_splitk_impl<false, true>(
        q, k_pool, v_pool, nullptr, nullptr, nullptr, nullptr, pt_row, p.page_size, p.sparse_budget,
        q_pos, topk, partial_ws, sk, sv, s_valid,
        p.T, 0, p.Hq, p.Hkv, p.has_topk, p.topk_w, p.split_k, p.scale, tgid, simd_lane, simd_id);
}

kernel void gqa_attn_paged_fp8_k(
    device const bfloat* q [[buffer(0)]],
    device const uchar* k_fp8 [[buffer(1)]],
    device const half* k_sf [[buffer(2)]],
    device const uchar* v_fp8 [[buffer(3)]],
    device const half* v_sf [[buffer(4)]],
    device const int* req_page_table [[buffer(5)]],
    device const int* req_slots [[buffer(6)]],
    device const int* token_to_seq [[buffer(7)]],
    device const int* q_pos [[buffer(8)]],
    device const int* topk [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    constant PagedGqaParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T) return;
    int pos = q_pos[t];
    if (pos < 0) {
        if (int(tid) < 256) out[(ulong(t) * ulong(p.Hq) + ulong(hq)) * 256ul + ulong(tid)] = bfloat(0.0f);
        return;
    }
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    device const int* pt_row = req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages);
    bool use_topk = (p.has_topk != 0 && p.topk_w > 0 && (p.sparse_budget <= 0 || (pos + 1) > p.sparse_budget));
    gqa_attn_decode_impl<true, true>(
        q, nullptr, nullptr, k_fp8, k_sf, v_fp8, v_sf, pt_row, p.page_size,
        topk, out, sm_m, sm_l, sm_o, hq, t, pos, p.Hq, p.Hkv, 256, 0,
        use_topk, p.topk_w, p.scale, tid, (tg_size2.x + 31u) / 32u, simd_lane, simd_id);
}

kernel void gqa_attn_paged_bf16_k(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_pool [[buffer(1)]],
    device const bfloat* v_pool [[buffer(2)]],
    device const int* req_page_table [[buffer(3)]],
    device const int* req_slots [[buffer(4)]],
    device const int* token_to_seq [[buffer(5)]],
    device const int* q_pos [[buffer(6)]],
    device const int* topk [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant PagedGqaParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int hq = int(tgid.x), t = int(tgid.y);
    if (hq >= p.Hq || t >= p.T) return;
    int pos = q_pos[t];
    if (pos < 0) {
        if (int(tid) < 256) out[(ulong(t) * ulong(p.Hq) + ulong(hq)) * 256ul + ulong(tid)] = bfloat(0.0f);
        return;
    }
    threadgroup float sm_m[8], sm_l[8], sm_o[8 * 256];
    device const int* pt_row = req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages);
    bool use_topk = (p.has_topk != 0 && p.topk_w > 0 && (p.sparse_budget <= 0 || (pos + 1) > p.sparse_budget));
    gqa_attn_decode_impl<false, true>(
        q, k_pool, v_pool, nullptr, nullptr, nullptr, nullptr, pt_row, p.page_size,
        topk, out, sm_m, sm_l, sm_o, hq, t, pos, p.Hq, p.Hkv, 256, 0,
        use_topk, p.topk_w, p.scale, tid, (tg_size2.x + 31u) / 32u, simd_lane, simd_id);
}

struct QsaCompressPagedParams {
    int g0;
    int count;
    int has_pos;
    int has_t2s;
    int max_pages;
    int page_size;
    int R;
    int D;
    int rot;
    float theta;
    int rope_pos_offset;
    float eps;
};

kernel void qsa_compress_groups_paged_bf16_k(
    device const bfloat* idx_k_raw_pool [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device const int* req_page_table [[buffer(2)]],
    device const int* req_slots [[buffer(3)]],
    device const int* token_to_seq [[buffer(4)]],
    device const int* positions_dev [[buffer(5)]],
    device bfloat* idx_k_grp_pool [[buffer(6)]],
    constant QsaCompressPagedParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int idx = int(tgid);
    if (idx >= p.count) return;
    int req = 0, g = 0;
    if (p.has_pos != 0) {
        int pos = positions_dev[idx];
        if (pos < 0 || ((pos + 1) % p.R) != 0) return;
        g = pos / p.R;
        req = req_slots[(p.has_t2s != 0) ? token_to_seq[idx] : 0];
    } else {
        g = p.g0 + idx;
        req = req_slots[0];
    }
    int gpp = p.page_size / p.R;
    int phys_p = req_page_table[ulong(req) * ulong(p.max_pages) + ulong(g / gpp)];
    int g_in_p = g % gpp;
    threadgroup float sm_sq[8], s_normed[256];
    qsa_compress_one_group_m(
        idx_k_raw_pool, k_norm_w, idx_k_grp_pool, sm_sq, s_normed,
        g, phys_p * p.page_size + g_in_p * p.R, phys_p * gpp + g_in_p,
        p.R, p.D, p.rot, p.theta, p.rope_pos_offset, p.eps, tid, simd_lane, simd_id);
}

struct QsaIndexerPagedParams {
    int T;
    int max_pages;
    int page_size;
    int keys_stride;
    int H;
    int D;
    int compress_ratio;
    int budget;
};

kernel void qsa_indexer_score_topk_paged_smem_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp_pool [[buffer(1)]],
    device const int* req_page_table [[buffer(2)]],
    device const int* req_slots [[buffer(3)]],
    device const int* token_to_seq [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device int* out_topk [[buffer(6)]],
    constant QsaIndexerPagedParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    int pos = q_pos[t], out_w = p.budget + p.compress_ratio - 1;
    device int* out_row = out_topk + ulong(t) * ulong(out_w);
    if (pos < 0) { for (int i = int(tid); i < out_w; i += 256) out_row[i] = -1; return; }
    int query_count = pos + 1;
    if (query_count <= p.budget) {
        for (int i = int(tid); i < out_w; i += 256) out_row[i] = (i < query_count) ? i : -1;
        return;
    }

    constexpr int kMaxGroups = 6144;
    threadgroup uint keys[6144];
    threadgroup atomic_uint hist[256];
    threadgroup int chunk_gt[256], chunk_eq[256];
    threadgroup uint s_state[4];
    device const int* pt_row = req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages);
    int gpp = p.page_size / p.compress_ratio;
    int complete_groups = query_count / p.compress_ratio;
    int ng = min(complete_groups, kMaxGroups), g_start = complete_groups - ng;
    int g_budget = min(p.budget / p.compress_ratio, ng);
    float inv_sqrt_d = rsqrt(float(p.D));
    device const bfloat* qt = q_idx + ulong(t) * ulong(p.H) * ulong(p.D);
    for (int gi = int(tid); gi < ng; gi += 256) {
        int g = g_start + gi;
        int phys_g = pt_row[g / gpp] * gpp + (g % gpp);
        keys[gi] = qsa_score_group_key_m(qt, k_grp_pool + ulong(phys_g) * ulong(p.D), p.H, p.D, inv_sqrt_d);
    }
    qsa_radix_compact_m(keys, out_row, hist, chunk_gt, chunk_eq, s_state,
                        ng, g_start, g_budget, complete_groups, query_count, p.compress_ratio, p.budget, tid);
}

/* Stage 1 (Coalesced 8-Lane Sub-Warp Paged H=4, D=128) of 1M+ QSA Indexer (T >= 1):
 * Identical 3-step xor(4,2,1) reduction for T=1 and T=2..8 -> 0-ULP bit-exact parity! */
kernel void qsa_indexer_score_global_paged_sg_h4d128_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp_pool [[buffer(1)]],
    device const int* req_page_table [[buffer(2)]],
    device const int* req_slots [[buffer(3)]],
    device const int* token_to_seq [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device uint* keys_buf [[buffer(6)]],
    constant QsaIndexerPagedParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int QT = 8;
    int t_base = int(tgid.y) * QT;
    if (t_base >= p.T) return;
    int t_cnt = min(QT, p.T - t_base);

    threadgroup bfloat4 s_q[QT * 4 * 32];
    threadgroup int s_ng[QT], s_gstart[QT], s_rslot[QT];
    threadgroup int s_max_ng, s_shared_rslot;

    if (tid == 0u) {
        int mng = 0, shared = -2;
        for (int q = 0; q < t_cnt; ++q) {
            int pos = q_pos[t_base + q], qc = pos + 1;
            if (pos < 0 || qc <= p.budget) {
                s_ng[q] = 0; s_gstart[q] = 0; s_rslot[q] = -1;
            } else {
                int cg = qc / p.compress_ratio;
                int ng = min(cg, p.keys_stride), gs = cg - ng;
                int rs = req_slots[token_to_seq[t_base + q]];
                s_ng[q] = ng; s_gstart[q] = gs; s_rslot[q] = rs;
                if (ng > mng) mng = ng;
                if (gs != 0) shared = -1;
                else if (shared == -2) shared = rs;
                else if (shared != rs) shared = -1;
            }
        }
        s_max_ng = mng;
        s_shared_rslot = (shared >= 0) ? shared : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_ng = s_max_ng;
    if (max_ng <= 0 || int(tgid.x) * 32 >= max_ng) return;

    int lane8 = int(tid & 7u);
    int sub_id = int(tid >> 3);
    int gpp = p.page_size / p.compress_ratio;
    float inv_sqrt_d = rsqrt(128.0f);
    int step = int(num_tgs.x) * 32;
    int gi0 = int(tgid.x) * 32 + sub_id;

    int total_q4 = t_cnt * 128;
    device const bfloat4* qb4 = (device const bfloat4*)(q_idx + ulong(t_base) * 512ul);
    for (int i = int(tid); i < total_q4; i += 256) s_q[i] = qb4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_shared_rslot >= 0) {
        device const int* pt_row = req_page_table + ulong(s_shared_rslot) * ulong(p.max_pages);
        for (int gi = gi0; gi < max_ng; gi += step) {
            int phys_g = pt_row[gi / gpp] * gpp + (gi % gpp);
            device const bfloat4* kg4 = (device const bfloat4*)(k_grp_pool + ulong(phys_g) * 128ul);
            float4 k0 = float4(kg4[lane8 + 0]);
            float4 k1 = float4(kg4[lane8 + 8]);
            float4 k2 = float4(kg4[lane8 + 16]);
            float4 k3 = float4(kg4[lane8 + 24]);
            for (int q = 0; q < t_cnt; ++q) {
                if (gi >= s_ng[q]) continue;
                threadgroup const bfloat4* sq = s_q + q * 128;
                float ssum = 0.0f;
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    threadgroup const bfloat4* sqh = sq + h * 32;
                    float4 acc = fma(float4(sqh[lane8 + 24]), k3,
                                 fma(float4(sqh[lane8 + 16]), k2,
                                 fma(float4(sqh[lane8 + 8]), k1, float4(sqh[lane8 + 0]) * k0)));
                    float part = (acc.x + acc.y) + (acc.z + acc.w);
                    ssum += max(qsa_reduce8_m(part), 0.0f);
                }
                if (lane8 == 0) {
                    float sc = max(ssum * inv_sqrt_d, 0.0f);
                    keys_buf[ulong(t_base + q) * ulong(p.keys_stride) + ulong(gi)] = (sc == 0.0f) ? 0u : as_type<uint>(sc);
                }
            }
        }
    } else {
        for (int gi = gi0; gi < max_ng; gi += step) {
            for (int q = 0; q < t_cnt; ++q) {
                if (gi >= s_ng[q]) continue;
                int g = s_gstart[q] + gi;
                int phys_g = req_page_table[ulong(s_rslot[q]) * ulong(p.max_pages) + ulong(g / gpp)] * gpp + (g % gpp);
                device const bfloat4* kg4 = (device const bfloat4*)(k_grp_pool + ulong(phys_g) * 128ul);
                float4 k0 = float4(kg4[lane8 + 0]);
                float4 k1 = float4(kg4[lane8 + 8]);
                float4 k2 = float4(kg4[lane8 + 16]);
                float4 k3 = float4(kg4[lane8 + 24]);
                threadgroup const bfloat4* sq = s_q + q * 128;
                float ssum = 0.0f;
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    threadgroup const bfloat4* sqh = sq + h * 32;
                    float4 acc = fma(float4(sqh[lane8 + 24]), k3,
                                 fma(float4(sqh[lane8 + 16]), k2,
                                 fma(float4(sqh[lane8 + 8]), k1, float4(sqh[lane8 + 0]) * k0)));
                    float part = (acc.x + acc.y) + (acc.z + acc.w);
                    ssum += max(qsa_reduce8_m(part), 0.0f);
                }
                if (lane8 == 0) {
                    float sc = max(ssum * inv_sqrt_d, 0.0f);
                    keys_buf[ulong(t_base + q) * ulong(p.keys_stride) + ulong(gi)] = (sc == 0.0f) ? 0u : as_type<uint>(sc);
                }
            }
        }
    }
}

kernel void qsa_indexer_score_global_paged_k(
    device const bfloat* q_idx [[buffer(0)]],
    device const bfloat* k_grp_pool [[buffer(1)]],
    device const int* req_page_table [[buffer(2)]],
    device const int* req_slots [[buffer(3)]],
    device const int* token_to_seq [[buffer(4)]],
    device const int* q_pos [[buffer(5)]],
    device uint* keys_buf [[buffer(6)]],
    constant QsaIndexerPagedParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(tgid.y);
    if (t >= p.T) return;
    int pos = q_pos[t];
    if (pos < 0) return;
    int query_count = pos + 1;
    if (query_count <= p.budget) return;
    device const int* pt_row = req_page_table + ulong(req_slots[token_to_seq[t]]) * ulong(p.max_pages);
    int gpp = p.page_size / p.compress_ratio;
    int complete_groups = query_count / p.compress_ratio;
    int ng = min(complete_groups, p.keys_stride), g_start = complete_groups - ng;
    float inv_sqrt_d = rsqrt(float(p.D));
    device const bfloat* qt = q_idx + ulong(t) * ulong(p.H) * ulong(p.D);
    device uint* keys = keys_buf + ulong(t) * ulong(p.keys_stride);
    int step = int(num_tgs.x) * 256;
    for (int gi = int(tgid.x) * 256 + int(tid); gi < ng; gi += step) {
        int g = g_start + gi;
        int phys_g = pt_row[g / gpp] * gpp + (g % gpp);
        keys[gi] = qsa_score_group_key_m(qt, k_grp_pool + ulong(phys_g) * ulong(p.D), p.H, p.D, inv_sqrt_d);
    }
}

/* ============================================================================
 * 3e. Fused Head RMSNorm(+1) + NeoX RoPE Prep (QSA -50 launches/step & DFlash2 -40 launches/step!)
 * ============================================================================ */

static inline void qwen4_head_rmsnorm_rope_m(
    device const bfloat* src,
    device const bfloat* norm_w,
    int HD, int rot, int pos_i, float theta, float eps, bool plus_one,
    device bfloat* dst,
    threadgroup float* smem_f32,
    threadgroup bfloat* smem_bf,
    uint tid, uint simd_lane, uint simd_id)
{
    float sum = 0.0f;
    for (int d = int(tid); d < HD; d += 256) {
        float v = float(src[d]);
        sum = fma(v, v, sum);
    }
    float inv = rsqrt(tg_reduce_sum_m(sum, smem_f32, 256u, simd_lane, simd_id) / float(HD) + eps);
    for (int d = int(tid); d < HD; d += 256) {
        float w = plus_one ? (1.0f + float(norm_w[d])) : float(norm_w[d]);
        bfloat nb = bfloat(float(src[d]) * inv * w);
        if (d < rot) smem_bf[d] = nb;
        else dst[d] = nb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_r = rot >> 1;
    if (int(tid) < half_r) {
        float s, c;
        rope_sincos_dd_m(pos_i, theta, int(tid), rot, s, c);
        float x0 = float(smem_bf[tid]);
        float x1 = float(smem_bf[int(tid) + half_r]);
        dst[tid] = bfloat(x0 * c - x1 * s);
        dst[int(tid) + half_r] = bfloat(x1 * c + x0 * s);
    }
}

static inline void qwen4_head_rmsnorm_plus1_rope_m(
    device const bfloat* src,
    device const bfloat* norm_w,
    int HD, int rot, int pos_i, float theta, float eps,
    device bfloat* dst,
    threadgroup float* smem_f32,
    threadgroup bfloat* smem_bf,
    uint tid, uint simd_lane, uint simd_id)
{
    qwen4_head_rmsnorm_rope_m(src, norm_w, HD, rot, pos_i, theta, eps, true,
                              dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
}

struct QsaQkvPrepParams {
    int Hq;
    int Hkv;
    int HD;
    int rot;
    int idx_q_dim;
    int idx_d;
    float rope_theta;
    float eps;
    int has_slot_map;
    int has_idx_qk_out;
    int has_idx_raw_dst;
};

kernel void qsa_qkv_prep_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const int* rope_pos_dev [[buffer(3)]],
    device const int* slot_map_opt [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* gate_out [[buffer(6)]],
    device bfloat* k_out [[buffer(7)]],
    device bfloat* v_out [[buffer(8)]],
    device bfloat* idx_qk_out_opt [[buffer(9)]],
    device bfloat* idx_k_raw_dst_opt [[buffer(10)]],
    constant QsaQkvPrepParams& p [[buffer(11)]],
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
        qwen4_head_rmsnorm_plus1_rope_m(q_src, q_norm_w, p.HD, p.rot, rope_pos_dev[t], p.rope_theta, p.eps,
                                        q_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else if (bid < p.Hq + p.Hkv) {
        int h = bid - p.Hq;
        device const bfloat* k_src = row + QG_DIM + ulong(h) * ulong(p.HD);
        device bfloat* k_dst = k_out + (ulong(t) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        qwen4_head_rmsnorm_plus1_rope_m(k_src, k_norm_w, p.HD, p.rot, rope_pos_dev[t], p.rope_theta, p.eps,
                                        k_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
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

struct DflashQkvgPrepParams {
    int Hq;
    int Hkv;
    int HD;
    int rot;
    int ring_cap;
    float rope_theta;
    float eps;
};

kernel void dflash_qkvg_prep_ring_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const int* pos_dev [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* gate_out [[buffer(5)]],
    device bfloat* k_cache [[buffer(6)]],
    device bfloat* v_cache [[buffer(7)]],
    constant DflashQkvgPrepParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int bid = int(tgid.x), t = int(tgid.y);
    int Q_DIM = p.Hq * p.HD, KV_DIM = p.Hkv * p.HD, QKVG_DIM = 2 * Q_DIM + 2 * KV_DIM;
    device const bfloat* row = fused + ulong(t) * ulong(QKVG_DIM);
    int pos = pos_dev[t];

    threadgroup float smem_f32[32];
    threadgroup bfloat smem_bf[256];

    if (bid < p.Hq) {
        int h = bid;
        device const bfloat* q_src = row + ulong(h) * ulong(p.HD);
        device const bfloat* g_src = row + Q_DIM + 2 * KV_DIM + ulong(h) * ulong(p.HD);
        device bfloat* g_dst = gate_out + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        for (int d = int(tid); d < p.HD; d += 256) g_dst[d] = g_src[d];
        device bfloat* q_dst = q_out + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        qwen4_head_rmsnorm_plus1_rope_m(q_src, q_norm_w, p.HD, p.rot, pos, p.rope_theta, p.eps,
                                        q_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else if (bid < p.Hq + p.Hkv) {
        if (pos < 0) return;
        int h = bid - p.Hq;
        int dst_pos = (p.ring_cap > 0) ? (pos & (p.ring_cap - 1)) : pos;
        device const bfloat* k_src = row + Q_DIM + ulong(h) * ulong(p.HD);
        device bfloat* k_dst = k_cache + (ulong(dst_pos) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        qwen4_head_rmsnorm_plus1_rope_m(k_src, k_norm_w, p.HD, p.rot, pos, p.rope_theta, p.eps,
                                        k_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else {
        if (pos < 0) return;
        int h = bid - p.Hq - p.Hkv;
        int dst_pos = (p.ring_cap > 0) ? (pos & (p.ring_cap - 1)) : pos;
        device const bfloat* v_src = row + Q_DIM + KV_DIM + ulong(h) * ulong(p.HD);
        device bfloat* v_dst = v_cache + (ulong(dst_pos) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        for (int d = int(tid); d < p.HD; d += 256) v_dst[d] = v_src[d];
    }
}

struct DflashQkvPrepParams {
    int Hq;
    int Hkv;
    int HD;
    int rot;
    int ring_cap;
    int plus_one;
    float rope_theta;
    float eps;
};

kernel void dflash_qkv_prep_ring_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device const int* pos_dev [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* k_cache [[buffer(5)]],
    device bfloat* v_cache [[buffer(6)]],
    constant DflashQkvPrepParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int bid = int(tgid.x), t = int(tgid.y);
    int Q_DIM = p.Hq * p.HD, KV_DIM = p.Hkv * p.HD, QKV_DIM = Q_DIM + 2 * KV_DIM;
    device const bfloat* row = fused + ulong(t) * ulong(QKV_DIM);
    int pos = pos_dev[t];
    bool plus1 = (p.plus_one != 0);

    threadgroup float smem_f32[32];
    threadgroup bfloat smem_bf[256];

    if (bid < p.Hq) {
        int h = bid;
        device const bfloat* q_src = row + ulong(h) * ulong(p.HD);
        device bfloat* q_dst = q_out + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        qwen4_head_rmsnorm_rope_m(q_src, q_norm_w, p.HD, p.rot, pos, p.rope_theta, p.eps, plus1,
                                  q_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else if (bid < p.Hq + p.Hkv) {
        if (pos < 0) return;
        int h = bid - p.Hq;
        int dst_pos = (p.ring_cap > 0) ? (pos & (p.ring_cap - 1)) : pos;
        device const bfloat* k_src = row + Q_DIM + ulong(h) * ulong(p.HD);
        device bfloat* k_dst = k_cache + (ulong(dst_pos) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        qwen4_head_rmsnorm_rope_m(k_src, k_norm_w, p.HD, p.rot, pos, p.rope_theta, p.eps, plus1,
                                  k_dst, smem_f32, smem_bf, tid, simd_lane, simd_id);
    } else {
        if (pos < 0) return;
        int h = bid - p.Hq - p.Hkv;
        int dst_pos = (p.ring_cap > 0) ? (pos & (p.ring_cap - 1)) : pos;
        device const bfloat* v_src = row + Q_DIM + KV_DIM + ulong(h) * ulong(p.HD);
        device bfloat* v_dst = v_cache + (ulong(dst_pos) * ulong(p.Hkv) + ulong(h)) * ulong(p.HD);
        for (int d = int(tid); d < p.HD; d += 256) v_dst[d] = v_src[d];
    }
}
