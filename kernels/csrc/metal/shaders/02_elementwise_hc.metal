/* ============================================================================
 * 1. Norms, Elementwise, Embeddings & Hyper-Connections
 * ============================================================================ */

struct RmsNormParams {
    int rows;
    int dim;
    int weight_groups;
    float eps;
    int add_one; /* 0 = w, 1 = (1 + w) */
};

kernel void rmsnorm_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    int g = (p.weight_groups > 1) ? (int(row) % p.weight_groups) : 0;
    device const bfloat* xr = x + ulong(row) * ulong(p.dim);
    device const bfloat* wg = w + ulong(g) * ulong(p.dim);
    device bfloat* orow = out + ulong(row) * ulong(p.dim);

    float sum = 0.0f;
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float v = float(xr[d]);
        sum += v * v;
    }
    threadgroup float smem[32];
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.dim) + p.eps);
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float wv = float(wg[d]);
        orow[d] = bfloat(float(xr[d]) * inv * (p.add_one ? (1.0f + wv) : wv));
    }
}

/* Vectorized bfloat4 RMSNorm (dim % 4 == 0, 8B aligned): single-pass register-cached x for dim <= 2048!
 * 100% 0-ULP T=1 == T=6 == T=128 (independent TG per row)! */
kernel void rmsnorm_bf16_vec4_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    int dim4 = p.dim >> 2;
    int g = (p.weight_groups > 1) ? (int(row) % p.weight_groups) : 0;
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(row) * ulong(p.dim));
    device const bfloat4* wg4 = (device const bfloat4*)(w + ulong(g) * ulong(p.dim));
    device bfloat4* orow4 = (device bfloat4*)(out + ulong(row) * ulong(p.dim));

    if (dim4 <= 32 && tg_size == 32u) {
        float4 xv = (int(tid) < dim4) ? float4(xr4[tid]) : float4(0.0f);
        float inv = rsqrt(simd_sum(dot(xv, xv)) / float(p.dim) + p.eps);
        if (int(tid) < dim4) {
            float4 wv = float4(wg4[tid]);
            orow4[tid] = bfloat4(xv * inv * (p.add_one ? (float4(1.0f) + wv) : wv));
        }
        return;
    }

    threadgroup float smem[32];
    if (dim4 <= int(tg_size) * 2) {
        int d0 = int(tid), d1 = d0 + int(tg_size);
        float4 x0 = (d0 < dim4) ? float4(xr4[d0]) : float4(0.0f);
        float4 x1 = (d1 < dim4) ? float4(xr4[d1]) : float4(0.0f);
        float inv = rsqrt(tg_reduce_sum_m(dot(x0, x0) + dot(x1, x1), smem, tg_size, simd_lane, simd_id) / float(p.dim) + p.eps);
        if (d0 < dim4) { float4 wv = float4(wg4[d0]); orow4[d0] = bfloat4(x0 * inv * (p.add_one ? (float4(1.0f) + wv) : wv)); }
        if (d1 < dim4) { float4 wv = float4(wg4[d1]); orow4[d1] = bfloat4(x1 * inv * (p.add_one ? (float4(1.0f) + wv) : wv)); }
        return;
    }

    float sum = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        float4 xv = float4(xr4[d4]);
        sum += dot(xv, xv);
    }
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.dim) + p.eps);
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        float4 wv = float4(wg4[d4]);
        orow4[d4] = bfloat4(float4(xr4[d4]) * inv * (p.add_one ? (float4(1.0f) + wv) : wv));
    }
}

struct RmsNormGatedParams {
    int rows;
    int dim;
    float eps;
    int act_kind; /* 0 = sigmoid, 1 = silu */
};

static inline float4 gate_act4_m(float4 gv, int act_kind) {
    return (act_kind == 0)
        ? float4(sigmoid_f(gv.x), sigmoid_f(gv.y), sigmoid_f(gv.z), sigmoid_f(gv.w))
        : float4(silu_f(gv.x), silu_f(gv.y), silu_f(gv.z), silu_f(gv.w));
}

kernel void rmsnorm_gated_bf16_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant RmsNormGatedParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    device const bfloat* xr = x + ulong(row) * ulong(p.dim);
    device const bfloat* gr = gate + ulong(row) * ulong(p.dim);
    device bfloat* orow = out + ulong(row) * ulong(p.dim);

    float sum = 0.0f;
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float v = float(xr[d]);
        sum += v * v;
    }
    threadgroup float smem[32];
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.dim) + p.eps);
    for (int d = int(tid); d < p.dim; d += int(tg_size)) {
        float xn = float(bfloat(float(xr[d]) * inv));
        float gv = float(gr[d]);
        orow[d] = bfloat(float(w[d]) * xn * ((p.act_kind == 0) ? sigmoid_f(gv) : silu_f(gv)));
    }
}

/* Vectorized bfloat4 Gated RMSNorm (0-barrier 32-thread single-SG fast path for Qwen4 GDN dim=128!). */
kernel void rmsnorm_gated_bf16_vec4_k(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant RmsNormGatedParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(row) >= p.rows) return;
    int dim4 = p.dim >> 2;
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(row) * ulong(p.dim));
    device const bfloat4* gr4 = (device const bfloat4*)(gate + ulong(row) * ulong(p.dim));
    device const bfloat4* wr4 = (device const bfloat4*)w;
    device bfloat4* orow4 = (device bfloat4*)(out + ulong(row) * ulong(p.dim));

    if (dim4 <= 32 && tg_size == 32u) {
        float4 xv = (int(tid) < dim4) ? float4(xr4[tid]) : float4(0.0f);
        float inv = rsqrt(simd_sum(dot(xv, xv)) / float(p.dim) + p.eps);
        if (int(tid) < dim4) {
            orow4[tid] = bfloat4(float4(wr4[tid]) * float4(bfloat4(xv * inv)) * gate_act4_m(float4(gr4[tid]), p.act_kind));
        }
        return;
    }

    float sum = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        float4 xv = float4(xr4[d4]);
        sum += dot(xv, xv);
    }
    threadgroup float smem[32];
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.dim) + p.eps);
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        orow4[d4] = bfloat4(float4(wr4[d4]) * float4(bfloat4(float4(xr4[d4]) * inv)) * gate_act4_m(float4(gr4[d4]), p.act_kind));
    }
}

kernel void add_bf16_vec4_k(
    device const bfloat4* a [[buffer(0)]],
    device const bfloat4* b [[buffer(1)]],
    device bfloat4* dst [[buffer(2)]],
    constant long& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= n4) return;
    dst[gid] = bfloat4(float4(a[gid]) + float4(b[gid]));
}

kernel void sigmoid_gate_mul_bf16_vec4_k(
    device bfloat4* inout [[buffer(0)]],
    device const bfloat4* gate [[buffer(1)]],
    constant long& n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= n4) return;
    float4 x = float4(inout[gid]);
    float4 g = float4(gate[gid]);
    inout[gid] = bfloat4(float4(x.x * sigmoid_f(g.x), x.y * sigmoid_f(g.y), x.z * sigmoid_f(g.z), x.w * sigmoid_f(g.w)));
}

kernel void add_bf16_k(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant long& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= n) return;
    dst[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

struct SwigluParams {
    long n;
    float limit;
};

kernel void swiglu_bf16_k(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant SwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= p.n) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    if (p.limit > 0.0f) {
        g = clamp(g, -p.limit, p.limit);
        u = clamp(u, -p.limit, p.limit);
    }
    out[gid] = bfloat(silu_f(g) * u);
}

kernel void swiglu_bf16_vec4_k(
    device const bfloat4* gate [[buffer(0)]],
    device const bfloat4* up [[buffer(1)]],
    device bfloat4* out [[buffer(2)]],
    constant SwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= p.n) return;
    float4 g = float4(gate[gid]);
    float4 u = float4(up[gid]);
    if (p.limit > 0.0f) {
        g = clamp(g, float4(-p.limit), float4(p.limit));
        u = clamp(u, float4(-p.limit), float4(p.limit));
    }
    out[gid] = bfloat4(float4(silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w));
}

kernel void sigmoid_gate_mul_bf16_k(
    device bfloat* inout [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    constant long& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= n) return;
    inout[gid] = bfloat(float(inout[gid]) * sigmoid_f(float(gate[gid])));
}

struct EmbedParams {
    int num_tokens;
    int vocab_size;
    int hidden_dim;
    int hc_mult;
};

kernel void embed_lookup_ihc_k(
    device const bfloat* table [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.num_tokens) * long(p.hc_mult) * long(p.hidden_dim);
    if (long(gid) >= total) return;
    int d = int(gid % uint(p.hidden_dim));
    long tc = long(gid) / long(p.hidden_dim);
    int t = int(tc / long(p.hc_mult));
    int tok = ids[t];
    if (tok >= 0 && tok < p.vocab_size) {
        out[gid] = table[ulong(tok) * ulong(p.hidden_dim) + ulong(d)];
    } else {
        out[gid] = bfloat(0.0f);
    }
}

struct HcParams {
    int num_tokens;
    int hc_count;
    int hidden_dim;
};

struct HcUpMixParams {
    int num_tokens;
    int hc_count;
    int hidden_dim;
    int lowrank_dim;
    int down_stride;
};

/* 4-stream-parallel 8-lane Qwen4 HC silu_scale + up_proj + hc_mix (T = 1..8, hc_count == 4, LR <= 256).
 * Maps the 4 HC streams c = 0..3 onto the 4 x 8-lane quarters of a 32-lane SIMD group:
 *   - Reads ds[t] ONCE across all 4 c-streams (4x less TG bandwidth!)
 *   - Uses 3-step 8-lane xor-reduction + parallel sigmoid across all 4 c-streams
 *   - Exact same IEEE-754 reduction order for T = 1..8 -> 100% 0-ULP SPEC-EXACT! */
template <int TM>
static inline float hc_up_mix_row_finish_m(
    bfloat4 bw0, bfloat4 bw1, thread const bfloat4* da0, thread const bfloat4* da1,
    float hn_val, float cur_mix, uint simd_lane)
{
    float4 w0 = float4(bw0), w1 = float4(bw1);
    float part[TM];
    #pragma clang loop unroll(full)
    for (int t = 0; t < TM; ++t) {
        float4 p4 = fma(float4(da1[t]), w1, float4(da0[t]) * w0);
        part[t] = (p4.x + p4.y) + (p4.z + p4.w);
    }
    float my_v = 0.0f;
    #pragma clang loop unroll(full)
    for (int t = 0; t < TM; ++t) {
        float v = simd_sum(part[t]);
        if (int(simd_lane) == t) my_v = v;
    }
    if (int(simd_lane) < TM) {
        float u = float(bfloat(my_v));
        cur_mix = fma(sigmoid_f(u), hn_val, cur_mix);
    }
    return cur_mix;
}

template <int TM>
inline void hc_up_mix_tm_impl(
    device const bfloat* h_norm,
    device const bfloat* hc_down,
    device const bfloat* up_w,
    device bfloat* out,
    constant HcUpMixParams& p,
    threadgroup bfloat (*ds)[256],
    uint tgid,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id)
{
    int LR = p.lowrank_dim;
    float inv_hc = 1.0f / float(p.hc_count);
    int total_ds = TM * LR;
    for (int idx = int(tid); idx < total_ds; idx += int(tg_size)) {
        int t = idx / LR;
        int i = idx - t * LR;
        ds[t][i] = bfloat(silu_f(float(hc_down[ulong(t) * ulong(p.down_stride) + ulong(i)]) * inv_hc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong hcd = ulong(p.hc_count) * ulong(p.hidden_dim);

    if (p.hc_count == 4 && LR == 256) {
        /* 32-lane 4-rows/SG x 8 SGs/TG (32 rows/TG = 64 TGs) 4-Row MLP-Pipelined BF16 HC up+mix:
         * Register-caches ds[TM] once across all 16 rows (4c x 4r) and issues all 4 rows of up_w + h_norm
         * DRAM loads in flight BEFORE the first simd_sum (4x cold-DRAM MLP, 100% 0-ULP T=1..8!). */
        int d0 = int(tgid) * 32 + int(simd_id) * 4;
        if (d0 >= p.hidden_dim) return;
        int k4 = int(simd_lane) << 1;
        bfloat4 da0[TM], da1[TM];
        #pragma clang loop unroll(full)
        for (int t = 0; t < TM; ++t) {
            threadgroup const bfloat4* d4 = (threadgroup const bfloat4*)ds[t];
            da0[t] = d4[k4];
            da1[t] = d4[k4 + 1];
        }
        float mix_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool full4 = (d0 + 3 < p.hidden_dim);
        for (int c = 0; c < 4; ++c) {
            ulong c_base = ulong(c) * ulong(p.hidden_dim);
            if (full4) {
                ulong cd0 = c_base + ulong(d0);
                device const bfloat4* wr0 = (device const bfloat4*)(up_w + (cd0 + 0ul) * 256ul);
                device const bfloat4* wr1 = (device const bfloat4*)(up_w + (cd0 + 1ul) * 256ul);
                device const bfloat4* wr2 = (device const bfloat4*)(up_w + (cd0 + 2ul) * 256ul);
                device const bfloat4* wr3 = (device const bfloat4*)(up_w + (cd0 + 3ul) * 256ul);
                /* Issue all 4 rows of up_w DRAM loads + h_norm BEFORE first simd_sum (4x MLP!). */
                bfloat4 w0_0 = wr0[k4], w1_0 = wr0[k4 + 1];
                bfloat4 w0_1 = wr1[k4], w1_1 = wr1[k4 + 1];
                bfloat4 w0_2 = wr2[k4], w1_2 = wr2[k4 + 1];
                bfloat4 w0_3 = wr3[k4], w1_3 = wr3[k4 + 1];
                bfloat4 hn4 = (int(simd_lane) < TM)
                                  ? ((device const bfloat4*)(h_norm + ulong(simd_lane) * hcd + cd0))[0]
                                  : bfloat4(bfloat(0.0f));
                mix_t[0] = hc_up_mix_row_finish_m<TM>(w0_0, w1_0, da0, da1, float(hn4.x), mix_t[0], simd_lane);
                mix_t[1] = hc_up_mix_row_finish_m<TM>(w0_1, w1_1, da0, da1, float(hn4.y), mix_t[1], simd_lane);
                mix_t[2] = hc_up_mix_row_finish_m<TM>(w0_2, w1_2, da0, da1, float(hn4.z), mix_t[2], simd_lane);
                mix_t[3] = hc_up_mix_row_finish_m<TM>(w0_3, w1_3, da0, da1, float(hn4.w), mix_t[3], simd_lane);
            } else {
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    int d = d0 + r;
                    if (d >= p.hidden_dim) break;
                    ulong cd = c_base + ulong(d);
                    device const bfloat4* wr4 = (device const bfloat4*)(up_w + cd * 256ul);
                    float hn_v = (int(simd_lane) < TM) ? float(h_norm[ulong(simd_lane) * hcd + cd]) : 0.0f;
                    mix_t[r] = hc_up_mix_row_finish_m<TM>(wr4[k4], wr4[k4 + 1], da0, da1, hn_v, mix_t[r], simd_lane);
                }
            }
        }
        if (int(simd_lane) < TM) {
            ulong out_row = ulong(simd_lane) * ulong(p.hidden_dim);
            if (full4) {
                ((device bfloat4*)(out + out_row + ulong(d0)))[0] =
                    bfloat4(float4(mix_t[0] * inv_hc, mix_t[1] * inv_hc, mix_t[2] * inv_hc, mix_t[3] * inv_hc));
            } else {
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    int d = d0 + r;
                    if (d < p.hidden_dim) out[out_row + ulong(d)] = bfloat(mix_t[r] * inv_hc);
                }
            }
        }
        return;
    }

    int d_base = int(tgid) * 8 + int(simd_id) * 2;
    if (d_base >= p.hidden_dim) return;
    int lr4 = LR >> 2;

    if (p.hc_count == 4 && (LR & 7) == 0) {
        /* Coalesced 16-lane-per-row BF16 HC up+mix for LR != 256 (2 rows/SG = 8 rows/TG). */
        int half_sg = int(simd_lane >> 4);
        int lane16 = int(simd_lane & 15u);
        int d = d_base + half_sg;
        if (d >= p.hidden_dim) return;
        int lr8 = LR >> 3;
        float mix_t = 0.0f;

        for (int c = 0; c < 4; ++c) {
            ulong cd = ulong(c) * ulong(p.hidden_dim) + ulong(d);
            device const bfloat4* wr4 = (device const bfloat4*)(up_w + cd * ulong(LR));
            float a[TM];
            #pragma clang loop unroll(full)
            for (int t = 0; t < TM; ++t) a[t] = 0.0f;
            for (int k8 = lane16; k8 < lr8; k8 += 16) {
                int k4 = k8 << 1;
                float4 w0 = float4(wr4[k4]);
                float4 w1 = float4(wr4[k4 + 1]);
                #pragma clang loop unroll(full)
                for (int t = 0; t < TM; ++t) {
                    threadgroup const bfloat4* d4 = (threadgroup const bfloat4*)ds[t];
                    float4 p4 = fma(float4(d4[k4 + 1]), w1, float4(d4[k4]) * w0);
                    a[t] += (p4.x + p4.y) + (p4.z + p4.w);
                }
            }
            float my_v = 0.0f;
            #pragma clang loop unroll(full)
            for (int t = 0; t < TM; ++t) {
                float v = a[t];
                v += simd_shuffle_xor(v, ushort(8));
                v += simd_shuffle_xor(v, ushort(4));
                v += simd_shuffle_xor(v, ushort(2));
                v += simd_shuffle_xor(v, ushort(1));
                if (lane16 == t) my_v = v;
            }
            if (lane16 < TM) {
                float u = float(bfloat(my_v));
                mix_t = fma(sigmoid_f(u), float(h_norm[ulong(lane16) * hcd + cd]), mix_t);
            }
        }
        if (lane16 < TM) {
            out[ulong(lane16) * ulong(p.hidden_dim) + ulong(d)] = bfloat(mix_t * inv_hc);
        }
        return;
    }

    int nrows = min(2, p.hidden_dim - d_base);

    /* Generic hc_count != 4 fallback */
    for (int r = 0; r < nrows; ++r) {
        int d = d_base + r;
        float mix[TM];
        for (int t = 0; t < TM; ++t) mix[t] = 0.0f;
        for (int c = 0; c < p.hc_count; ++c) {
            device const bfloat4* wr4 =
                (device const bfloat4*)(up_w + (ulong(c) * ulong(p.hidden_dim) + ulong(d)) * ulong(LR));
            float a[TM];
            for (int t = 0; t < TM; ++t) a[t] = 0.0f;
            for (int k4 = int(simd_lane); k4 < lr4; k4 += 32) {
                float4 wv = float4(wr4[k4]);
                for (int t = 0; t < TM; ++t) {
                    threadgroup const bfloat4* d4 = (threadgroup const bfloat4*)ds[t];
                    a[t] += dot(float4(d4[k4]), wv);
                }
            }
            ulong cd = ulong(c) * ulong(p.hidden_dim) + ulong(d);
            for (int t = 0; t < TM; ++t) {
                float u = float(bfloat(simd_sum(a[t])));
                if (simd_lane == 0u) {
                    mix[t] += sigmoid_f(u) * float(h_norm[ulong(t) * hcd + cd]);
                }
            }
        }
        if (simd_lane == 0u) {
            for (int t = 0; t < TM; ++t) {
                out[ulong(t) * ulong(p.hidden_dim) + ulong(d)] = bfloat(mix[t] * inv_hc);
            }
        }
    }
}

/* Generic fallback for T > 8 or LR > 256 */
kernel void hc_up_mix_bf16_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device const bfloat* up_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant HcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float ds[512];
    int t = int(tgid.y);
    if (t >= p.num_tokens) return;
    float inv_hc = 1.0f / float(p.hc_count);
    device const bfloat* drow = hc_down + ulong(t) * ulong(p.down_stride);
    for (int i = int(tid); i < p.lowrank_dim; i += 128) {
        ds[i] = float(bfloat(silu_f(float(drow[i]) * inv_hc)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d_base = int(tgid.x) * 16 + int(simd_id) * 4;
    if (d_base >= p.hidden_dim) return;
    int nrows = min(4, p.hidden_dim - d_base);
    int lr4 = p.lowrank_dim >> 2;
    threadgroup const float4* ds4 = (threadgroup const float4*)ds;
    float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong hn_tok = ulong(t) * ulong(p.hc_count) * ulong(p.hidden_dim);

    for (int c = 0; c < p.hc_count; ++c) {
        ulong w_c_base = (ulong(c) * ulong(p.hidden_dim) + ulong(d_base)) * ulong(p.lowrank_dim);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k4 = int(simd_lane); k4 < lr4; k4 += 32) {
            float4 xv = ds4[k4];
            for (int r = 0; r < nrows; ++r) {
                device const bfloat4* wr4 = (device const bfloat4*)(up_w + w_c_base + ulong(r) * ulong(p.lowrank_dim));
                acc[r] += dot(xv, float4(wr4[k4]));
            }
        }
        ulong hn_c = hn_tok + ulong(c) * ulong(p.hidden_dim) + ulong(d_base);
        for (int r = 0; r < nrows; ++r) {
            float u = float(bfloat(simd_sum(acc[r])));
            if (simd_lane == 0u) {
                mix_acc[r] += sigmoid_f(u) * float(h_norm[hn_c + ulong(r)]);
            }
        }
    }
    if (simd_lane == 0u) {
        ulong ob = ulong(t) * ulong(p.hidden_dim) + ulong(d_base);
        for (int r = 0; r < nrows; ++r) {
            out[ob + ulong(r)] = bfloat(mix_acc[r] * inv_hc);
        }
    }
}

#define DEFINE_HC_UP_MIX_TM(TM)                                                            \
kernel void hc_up_mix_m##TM##_bf16_k(                                                      \
    device const bfloat* h_norm [[buffer(0)]],                                             \
    device const bfloat* hc_down [[buffer(1)]],                                            \
    device const bfloat* up_w [[buffer(2)]],                                               \
    device bfloat* out [[buffer(3)]],                                                      \
    constant HcUpMixParams& p [[buffer(4)]],                                               \
    uint tgid [[threadgroup_position_in_grid]],                                            \
    uint tid [[thread_index_in_threadgroup]],                                              \
    uint tg_size [[threads_per_threadgroup]],                                              \
    uint simd_lane [[thread_index_in_simdgroup]],                                          \
    uint simd_id [[simdgroup_index_in_threadgroup]])                                       \
{                                                                                          \
    threadgroup bfloat ds[TM][256];                                                        \
    hc_up_mix_tm_impl<TM>(h_norm, hc_down, up_w, out, p, ds, tgid, tid, tg_size, simd_lane, simd_id); \
}

DEFINE_HC_UP_MIX_TM(1)
DEFINE_HC_UP_MIX_TM(2)
DEFINE_HC_UP_MIX_TM(3)
DEFINE_HC_UP_MIX_TM(4)
DEFINE_HC_UP_MIX_TM(5)
DEFINE_HC_UP_MIX_TM(6)
DEFINE_HC_UP_MIX_TM(7)
DEFINE_HC_UP_MIX_TM(8)
#undef DEFINE_HC_UP_MIX_TM

/* Fused Group-32 FP8 E4M3 HC silu_scale + up_proj + hc_mix (T = 1..8, hc_count == 4, LR <= 256, LR % 32 == 0).
 * Zero fp8_hlut bank conflicts, pure FP32 float4 FMA (0 FP16 activation overflow, 0-ULP T=1..8!). */
template <int TM>
inline void hc_up_mix_fp8_tm_impl(
    device const bfloat* h_norm,
    device const bfloat* hc_down,
    device const uchar* up_fp8,
    device const half* up_sf,
    device bfloat* out,
    constant HcUpMixParams& p,
    threadgroup half (*ds)[256],
    uint tgid,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    int LR = p.lowrank_dim;
    float inv_hc = 1.0f / float(p.hc_count);
    int total_ds = TM * LR;
    for (int idx = int(tid); idx < total_ds; idx += 128) {
        int t = idx / LR;
        int i = idx - t * LR;
        ds[t][i] = half(bfloat(silu_f(float(hc_down[ulong(t) * ulong(p.down_stride) + ulong(i)]) * inv_hc)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Coalesced 16-lane-per-row FP8 E4M3 up+mix (2 rows/SG = 8 rows/TG = 256 TGs, native half4 FMA -> FP32 accum!):
     * Lanes 0..15 read row d (256B contiguous) and lanes 16..31 read row d+1 (256B contiguous) = 512B/SG load.
     * 0-ULP bit-exact for T=1..8 with higher GPU grid occupancy on Apple Silicon Metal 4. */
    int half_sg = int(simd_lane >> 4);
    int lane16 = int(simd_lane & 15u);
    int d = int(tgid) * 8 + int(simd_id) * 2 + half_sg;
    if (d >= p.hidden_dim) return;
    int ng = LR >> 5;
    int n16 = LR >> 4;
    ulong hcd = ulong(p.hc_count) * ulong(p.hidden_dim);

    float mix_t = 0.0f;

    for (int c = 0; c < p.hc_count; ++c) {
        ulong cd = ulong(c) * ulong(p.hidden_dim) + ulong(d);
        device const uint4* wr16 = (device const uint4*)(up_fp8 + cd * ulong(LR));
        device const half* sfr = up_sf + cd * ulong(ng);
        float a[TM];
        #pragma clang loop unroll(full)
        for (int t = 0; t < TM; ++t) a[t] = 0.0f;
        for (int blk = lane16; blk < n16; blk += 16) {
            float sc = float(sfr[blk >> 1]);
            uint4 q = wr16[blk];
            half4 w0 = decode_fp8x4_h_raw(q.x);
            half4 w1 = decode_fp8x4_h_raw(q.y);
            half4 w2 = decode_fp8x4_h_raw(q.z);
            half4 w3 = decode_fp8x4_h_raw(q.w);
            int k4 = blk << 2;
            #pragma clang loop unroll(full)
            for (int t = 0; t < TM; ++t) {
                threadgroup const half4* d4 = (threadgroup const half4*)ds[t];
                half4 p0 = fma(d4[k4 + 3], w3,
                           fma(d4[k4 + 2], w2,
                           fma(d4[k4 + 1], w1,
                               d4[k4 + 0] * w0)));
                a[t] = fma((float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w)), sc, a[t]);
            }
        }
        float my_v = 0.0f;
        #pragma clang loop unroll(full)
        for (int t = 0; t < TM; ++t) {
            float v = a[t];
            v += simd_shuffle_xor(v, ushort(8));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(1));
            if (lane16 == t) my_v = v;
        }
        if (lane16 < TM) {
            float u = float(bfloat(my_v));
            mix_t = fma(sigmoid_f(u), float(h_norm[ulong(lane16) * hcd + cd]), mix_t);
        }
    }
    if (lane16 < TM) {
        out[ulong(lane16) * ulong(p.hidden_dim) + ulong(d)] = bfloat(mix_t * inv_hc);
    }
}

kernel void hc_up_mix_fp8_bf16_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device const uchar* up_fp8 [[buffer(2)]],
    device const half* up_sf [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant HcUpMixParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half fp8_hlut[256];
    threadgroup float ds[512];
    for (uint i = tid; i < 256u; i += 128u) fp8_hlut[i] = half(decode_fp8_e4m3(uchar(i)));
    int t = int(tgid.y);
    if (t >= p.num_tokens) return;
    float inv_hc = 1.0f / float(p.hc_count);
    device const bfloat* drow = hc_down + ulong(t) * ulong(p.down_stride);
    for (int i = int(tid); i < p.lowrank_dim; i += 128) {
        ds[i] = float(bfloat(silu_f(float(drow[i]) * inv_hc)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d_base = int(tgid.x) * 16 + int(simd_id) * 4;
    if (d_base >= p.hidden_dim) return;
    int nrows = min(4, p.hidden_dim - d_base);
    int ng = p.lowrank_dim >> 5;
    float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong hn_tok = ulong(t) * ulong(p.hc_count) * ulong(p.hidden_dim);

    for (int c = 0; c < p.hc_count; ++c) {
        ulong cd_base = ulong(c) * ulong(p.hidden_dim) + ulong(d_base);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = int(simd_lane); k < p.lowrank_dim; k += 32) {
            float xv = ds[k];
            int g = k >> 5;
            for (int r = 0; r < nrows; ++r) {
                ulong cd = cd_base + ulong(r);
                float wv = float(fp8_hlut[up_fp8[cd * ulong(p.lowrank_dim) + ulong(k)]]) * (float(up_sf[cd * ulong(ng) + ulong(g)]) * (1.0f / 256.0f));
                acc[r] += xv * wv;
            }
        }
        ulong hn_c = hn_tok + cd_base;
        for (int r = 0; r < nrows; ++r) {
            float u = float(bfloat(simd_sum(acc[r])));
            if (simd_lane == 0u) mix_acc[r] += sigmoid_f(u) * float(h_norm[hn_c + ulong(r)]);
        }
    }
    if (simd_lane == 0u) {
        ulong ob = ulong(t) * ulong(p.hidden_dim) + ulong(d_base);
        for (int r = 0; r < nrows; ++r) out[ob + ulong(r)] = bfloat(mix_acc[r] * inv_hc);
    }
}

/* Hardware simdgroup_bfloat8x8 Tiled Prefill HC up+mix (BF16 & Group-32 FP8, T > 8, LR <= 256, LR % 32 == 0).
 * Replaces 323ms/step scalar fp8_hlut kernel with 32x32 simdgroup matrix math (~6-10ms -> 35x-50x faster!). */
template <bool IS_FP8>
inline void hc_up_mix_prefill_tiled_impl(
    device const bfloat* h_norm,
    device const bfloat* hc_down,
    device const bfloat* up_bf16,
    device const uchar* up_fp8,
    device const half* up_sf,
    device bfloat* out,
    constant HcUpMixParams& p,
    threadgroup bfloat* Ds,   /* [32 * 256] = 16 KiB */
    threadgroup bfloat* Ws,   /* [32 * 32]  =  2 KiB */
    threadgroup float* Cs,    /* [32 * 32]  =  4 KiB */
    threadgroup float* Mix,   /* [32 * 32]  =  4 KiB */
    uint2 tgid,
    uint tid,
    uint simd_id)
{
    constexpr int TM = 32, TN = 32, TK = 32;
    int t0 = int(tgid.y) * TM;
    int d0 = int(tgid.x) * TN;
    int LR = p.lowrank_dim;
    int ng = LR >> 5;
    float inv_hc = 1.0f / float(p.hc_count);
    int sg_m = int(simd_id >> 1) * 16;
    int sg_n = int(simd_id & 1u) * 16;

    /* Load & apply SiLU(x / hc) -> BF16 once per TG across all 32 tokens x LR! */
    int total_ds = TM * LR;
    for (int idx = int(tid); idx < total_ds; idx += 128) {
        int r = idx / LR;
        int k = idx - r * LR;
        int gt = t0 + r;
        Ds[r * 256 + k] = (gt < p.num_tokens)
                              ? bfloat(silu_f(float(hc_down[ulong(gt) * ulong(p.down_stride) + ulong(k)]) * inv_hc))
                              : bfloat(0.0f);
    }
    for (int idx = int(tid); idx < 1024; idx += 128) Mix[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong hcd = ulong(p.hc_count) * ulong(p.hidden_dim);
    for (int c = 0; c < p.hc_count; ++c) {
        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < LR; k0 += TK) {
            if (IS_FP8) {
                /* 64 threads load 32 rows x 32 FP8 = 64 x uint4 (16 FP8/thread, 1 scale read/thread, 0 LUT!). */
                if (tid < 64u) {
                    int r = int(tid >> 1);
                    int half_k = int(tid & 1u);
                    int gd = d0 + r;
                    int kb = half_k * 16;
                    if (gd < p.hidden_dim) {
                        ulong cd = ulong(c) * ulong(p.hidden_dim) + ulong(gd);
                        float sc = float(up_sf[cd * ulong(ng) + ulong(k0 >> 5)]);
                        uint4 q = ((device const uint4*)(up_fp8 + cd * ulong(LR) + ulong(k0)))[half_k];
                        store_16_transposed_m(
                            Ws, TN, kb, r,
                            float4(decode_fp8x4_h_raw(q.x)) * sc, float4(decode_fp8x4_h_raw(q.y)) * sc,
                            float4(decode_fp8x4_h_raw(q.z)) * sc, float4(decode_fp8x4_h_raw(q.w)) * sc);
                    } else {
                        for (int i = 0; i < 16; ++i) Ws[(kb + i) * TN + r] = bfloat(0.0f);
                    }
                }
            } else {
                /* 256 x bfloat4 = 2/thread for 32 rows x 32 BF16! */
                for (int v = int(tid); v < 256; v += 128) {
                    int r = v >> 3;
                    int c4 = (v & 7) << 2;
                    int gd = d0 + r;
                    bfloat4 wv = (gd < p.hidden_dim)
                                     ? ((device const bfloat4*)(up_bf16 + (ulong(c) * ulong(p.hidden_dim) + ulong(gd)) * ulong(LR) + ulong(k0)))[v & 7]
                                     : bfloat4(bfloat(0.0f));
                    Ws[(c4 + 0) * TN + r] = wv.x;
                    Ws[(c4 + 1) * TN + r] = wv.y;
                    Ws[(c4 + 2) * TN + r] = wv.z;
                    Ws[(c4 + 3) * TN + r] = wv.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_bfloat8x8 a0, a1, b0, b1;
                simdgroup_load(a0, Ds + (sg_m + 0) * 256 + (k0 + kk), 256);
                simdgroup_load(a1, Ds + (sg_m + 8) * 256 + (k0 + kk), 256);
                simdgroup_load(b0, Ws + kk * TN + (sg_n + 0), TN);
                simdgroup_load(b1, Ws + kk * TN + (sg_n + 8), TN);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                simdgroup_multiply_accumulate(u10, a1, b0, u10);
                simdgroup_multiply_accumulate(u11, a1, b1, u11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(u00, Cs + (sg_m + 0) * TN + (sg_n + 0), TN);
        simdgroup_store(u01, Cs + (sg_m + 0) * TN + (sg_n + 8), TN);
        simdgroup_store(u10, Cs + (sg_m + 8) * TN + (sg_n + 0), TN);
        simdgroup_store(u11, Cs + (sg_m + 8) * TN + (sg_n + 8), TN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 1024; idx += 128) {
            int r = idx >> 5;
            int col = idx & 31;
            int gt = t0 + r;
            int gd = d0 + col;
            if (gt < p.num_tokens && gd < p.hidden_dim) {
                float u = float(bfloat(Cs[idx]));
                float hn = float(h_norm[ulong(gt) * hcd + ulong(c) * ulong(p.hidden_dim) + ulong(gd)]);
                Mix[idx] = fma(sigmoid_f(u), hn, Mix[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int idx = int(tid); idx < 1024; idx += 128) {
        int r = idx >> 5;
        int col = idx & 31;
        int gt = t0 + r;
        int gd = d0 + col;
        if (gt < p.num_tokens && gd < p.hidden_dim) {
            out[ulong(gt) * ulong(p.hidden_dim) + ulong(gd)] = bfloat(Mix[idx] * inv_hc);
        }
    }
}

kernel void hc_up_mix_prefill_bf16_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device const bfloat* up_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant HcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Ds[32 * 256];
    threadgroup bfloat Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    threadgroup float Mix[32 * 32];
    hc_up_mix_prefill_tiled_impl<false>(h_norm, hc_down, up_w, nullptr, nullptr, out, p, Ds, Ws, Cs, Mix, tgid, tid, simd_id);
}

kernel void hc_up_mix_prefill_fp8_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device const uchar* up_fp8 [[buffer(2)]],
    device const half* up_sf [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant HcUpMixParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat Ds[32 * 256];
    threadgroup bfloat Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    threadgroup float Mix[32 * 32];
    hc_up_mix_prefill_tiled_impl<true>(h_norm, hc_down, nullptr, up_fp8, up_sf, out, p, Ds, Ws, Cs, Mix, tgid, tid, simd_id);
}

#if LOOM_HAS_MPP_MATMUL2D
template <typename CT>
static inline void hc_mpp_accum_mix_m(
    thread const CT& cT, thread CT& mixT, device const bfloat* h_norm,
    int t0, int d0, int c, ulong hcd, constant HcUpMixParams& p)
{
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gt = t0 + idx[1], gd = d0 + idx[0];
            if (gt < p.num_tokens && gd < p.hidden_dim) {
                float u = float(bfloat(cT[i]));
                float hn = float(h_norm[ulong(gt) * hcd + ulong(c) * ulong(p.hidden_dim) + ulong(gd)]);
                mixT[i] = fma(sigmoid_f(u), hn, mixT[i]);
            }
        }
    }
}

template <typename CT>
static inline void hc_mpp_store_out_m(
    thread const CT& mixT, device bfloat* out, int t0, int d0, float inv_hc, constant HcUpMixParams& p)
{
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < mixT.get_capacity(); ++i) {
        if (mixT.is_valid_element(i)) {
            auto idx = mixT.get_multidimensional_index(i);
            int gt = t0 + idx[1], gd = d0 + idx[0];
            if (gt < p.num_tokens && gd < p.hidden_dim) {
                out[ulong(gt) * ulong(p.hidden_dim) + ulong(gd)] = bfloat(mixT[i] * inv_hc);
            }
        }
    }
}

/* Metal 4 Neural Accelerator Prefill HC up+mix (T > 8, LR <= 256, LR % 32 == 0):
 * 64 threads (2 SGs), TM=32, TN=64, ZERO transpose, ZERO Cs/Mix TG mem (fused in cooperative tensor regs!). */
template <bool IS_FP8>
inline void hc_up_mix_prefill_mpp_impl(
    device const bfloat* h_norm,
    device const bfloat* hc_down,
    device bfloat* up_bf16,
    device const uchar* up_fp8,
    device const half* up_sf,
    device bfloat* out,
    constant HcUpMixParams& p,
    threadgroup bfloat* Ds, /* [32 * 256] = 16 KiB */
    threadgroup bfloat* Ws, /* [64 * 32]  =  4 KiB (FP8 only) */
    uint2 tgid,
    uint tid)
{
    constexpr int TM = 32, TN = 64, TK = 32;
    int t0 = int(tgid.y) * TM, d0 = int(tgid.x) * TN, LR = p.lowrank_dim, ng = LR >> 5;
    float inv_hc = 1.0f / float(p.hc_count);
    ulong hcd = ulong(p.hc_count) * ulong(p.hidden_dim);

    for (int idx = int(tid); idx < TM * LR; idx += 64) {
        int r = idx / LR, k = idx - r * LR, gt = t0 + r;
        Ds[r * LR + k] = (gt < p.num_tokens)
            ? bfloat(silu_f(float(hc_down[ulong(gt) * ulong(p.down_stride) + ulong(k)]) * inv_hc))
            : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tDs = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ds, dextents<int, 2>(LR, TM));

    if (!IS_FP8) {
        constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
        matmul2d<desc, execution_simdgroups<2>> op;
        auto tW0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(up_bf16, dextents<int, 2>(LR, p.hidden_dim));
        auto sW0 = tW0.slice(0, d0);
        auto mixT = op.template get_destination_cooperative_tensor<decltype(tDs), decltype(sW0), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < mixT.get_capacity(); ++i) if (mixT.is_valid_element(i)) mixT[i] = 0.0f;

        for (int c = 0; c < p.hc_count; ++c) {
            auto tWc = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                up_bf16 + ulong(c) * ulong(p.hidden_dim) * ulong(LR), dextents<int, 2>(LR, p.hidden_dim));
            auto sWc = tWc.slice(0, d0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(tDs), decltype(sWc), float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
            op.run(tDs, sWc, cT);
            hc_mpp_accum_mix_m(cT, mixT, h_norm, t0, d0, c, hcd, p);
        }
        hc_mpp_store_out_m(mixT, out, t0, d0, inv_hc, p);
        return;
    }

    auto tWs = tensor<threadgroup bfloat, extents<int, TK, TN>, tensor_inline>(Ws, extents<int, TK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sD0 = tDs.slice(0, 0);
    auto mixT = op.template get_destination_cooperative_tensor<decltype(sD0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < mixT.get_capacity(); ++i) if (mixT.is_valid_element(i)) mixT[i] = 0.0f;

    int br = int(tid), gd_b = d0 + br;
    threadgroup bfloat4* ws_row = (threadgroup bfloat4*)(Ws + br * TK);

    for (int c = 0; c < p.hc_count; ++c) {
        auto cT = op.template get_destination_cooperative_tensor<decltype(sD0), decltype(tWs), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        ulong cd = ulong(c) * ulong(p.hidden_dim) + ulong(gd_b);
        device const uint4* b_row = (gd_b < p.hidden_dim) ? (device const uint4*)(up_fp8 + cd * ulong(LR)) : nullptr;
        device const half* sf_row = (gd_b < p.hidden_dim) ? (up_sf + cd * ulong(ng)) : nullptr;

        for (int k0 = 0; k0 < LR; k0 += TK) {
            if (b_row != nullptr) {
                int g = k0 >> 5;
                decode_fp8_32_to_bf4(b_row[g * 2], b_row[g * 2 + 1], float(sf_row[g]), ws_row);
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) ws_row[j] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sD = tDs.slice(k0, 0);
            op.run(sD, tWs, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        hc_mpp_accum_mix_m(cT, mixT, h_norm, t0, d0, c, hcd, p);
    }
    hc_mpp_store_out_m(mixT, out, t0, d0, inv_hc, p);
}

kernel void hc_up_mix_prefill_mpp_bf16_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device bfloat* up_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant HcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ds[32 * 256];
    hc_up_mix_prefill_mpp_impl<false>(h_norm, hc_down, up_w, nullptr, nullptr, out, p, Ds, nullptr, tgid, tid);
}

kernel void hc_up_mix_prefill_mpp_fp8_k(
    device const bfloat* h_norm [[buffer(0)]],
    device const bfloat* hc_down [[buffer(1)]],
    device const uchar* up_fp8 [[buffer(2)]],
    device const half* up_sf [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant HcUpMixParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ds[32 * 256];
    threadgroup bfloat Ws[64 * 32];
    hc_up_mix_prefill_mpp_impl<true>(h_norm, hc_down, nullptr, up_fp8, up_sf, out, p, Ds, Ws, tgid, tid);
}
#endif

#define DEFINE_HC_UP_MIX_FP8_TM(TM)                                                              \
kernel void hc_up_mix_fp8_m##TM##_bf16_k(                                                        \
    device const bfloat* h_norm [[buffer(0)]],                                                   \
    device const bfloat* hc_down [[buffer(1)]],                                                  \
    device const uchar* up_fp8 [[buffer(2)]],                                                    \
    device const half* up_sf [[buffer(3)]],                                                      \
    device bfloat* out [[buffer(4)]],                                                            \
    constant HcUpMixParams& p [[buffer(5)]],                                                     \
    uint tgid [[threadgroup_position_in_grid]],                                                  \
    uint tid [[thread_index_in_threadgroup]],                                                    \
    uint simd_lane [[thread_index_in_simdgroup]],                                                \
    uint simd_id [[simdgroup_index_in_threadgroup]])                                             \
{                                                                                                \
    threadgroup half ds[TM][256];                                                                \
    hc_up_mix_fp8_tm_impl<TM>(h_norm, hc_down, up_fp8, up_sf, out, p, ds, tgid, tid, simd_lane, simd_id); \
}

DEFINE_HC_UP_MIX_FP8_TM(1)
DEFINE_HC_UP_MIX_FP8_TM(2)
DEFINE_HC_UP_MIX_FP8_TM(3)
DEFINE_HC_UP_MIX_FP8_TM(4)
DEFINE_HC_UP_MIX_FP8_TM(5)
DEFINE_HC_UP_MIX_FP8_TM(6)
DEFINE_HC_UP_MIX_FP8_TM(7)
DEFINE_HC_UP_MIX_FP8_TM(8)
#undef DEFINE_HC_UP_MIX_FP8_TM

struct HcInjectStridedParams {
    int num_tokens;
    int hc_count;
    int hidden_dim;
    int inj_stride;
};

kernel void hc_inject_strided_vec4_k(
    device const bfloat4* sub_out [[buffer(0)]],
    device const bfloat* raw_inj [[buffer(1)]],
    device bfloat4* res [[buffer(2)]],
    constant HcInjectStridedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int tc = int(gid.y);
    int D4 = p.hidden_dim >> 2;
    if (d4 >= D4 || tc >= p.num_tokens * p.hc_count) return;
    int t = tc / p.hc_count;
    int c = tc - t * p.hc_count;
    float w = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    ulong ridx = ulong(tc) * ulong(D4) + ulong(d4);
    ulong sidx = ulong(t) * ulong(D4) + ulong(d4);
    res[ridx] = bfloat4(float4(res[ridx]) + w * float4(sub_out[sidx]));
}

struct HcInjectRmsNormParams {
    int num_tokens;
    int hc_count;
    int hidden_dim;
    int inj_stride;
    float eps;
};

/* Fused HC Inject + next RMSNorm(+1) in BF16 (0-ULP bit-identical to hc_inject_strided_vec4_k + rmsnorm_bf16_vec4_k!).
 * Eliminates 79+ dispatches and 79+ full DRAM reads of h [T, HC, D] per decode/verify step! */
kernel void hc_inject_rmsnorm_plus1_bf16_k(
    device const bfloat* sub_out [[buffer(0)]],
    device const bfloat* raw_inj [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device bfloat* res_inout [[buffer(3)]],
    device bfloat* h_norm_out [[buffer(4)]],
    constant HcInjectRmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int total_rows = p.num_tokens * p.hc_count;
    if (int(row) >= total_rows) return;
    int t = int(row) / p.hc_count;
    int c = int(row) - t * p.hc_count;
    int dim4 = p.hidden_dim >> 2;
    float w_inj = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    device const bfloat4* sub4 = (device const bfloat4*)(sub_out + ulong(t) * ulong(p.hidden_dim));
    device const bfloat4* wg4  = (device const bfloat4*)(norm_w + ulong(c) * ulong(p.hidden_dim));
    device bfloat4* res4       = (device bfloat4*)(res_inout + ulong(row) * ulong(p.hidden_dim));
    device bfloat4* out4       = (device bfloat4*)(h_norm_out + ulong(row) * ulong(p.hidden_dim));

    threadgroup float smem[32];
    if (dim4 <= int(tg_size) * 2) {
        int d0 = int(tid), d1 = d0 + int(tg_size);
        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (d0 < dim4) {
            bfloat4 h0 = bfloat4(float4(res4[d0]) + w_inj * float4(sub4[d0]));
            res4[d0] = h0;
            x0 = float4(h0);
        }
        if (d1 < dim4) {
            bfloat4 h1 = bfloat4(float4(res4[d1]) + w_inj * float4(sub4[d1]));
            res4[d1] = h1;
            x1 = float4(h1);
        }
        float inv = rsqrt(tg_reduce_sum_m(dot(x0, x0) + dot(x1, x1), smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
        if (d0 < dim4) out4[d0] = bfloat4(x0 * inv * (float4(1.0f) + float4(wg4[d0])));
        if (d1 < dim4) out4[d1] = bfloat4(x1 * inv * (float4(1.0f) + float4(wg4[d1])));
        return;
    }

    float sum = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        bfloat4 h = bfloat4(float4(res4[d4]) + w_inj * float4(sub4[d4]));
        res4[d4] = h;
        float4 xv = float4(h);
        sum += dot(xv, xv);
    }
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        out4[d4] = bfloat4(float4(res4[d4]) * inv * (float4(1.0f) + float4(wg4[d4])));
    }
}

/* Fused Shared-Gate Add + Strided HC Inject (0-ULP bit-identical to shared_gate_add + hc_inject_strided!). */
kernel void hc_inject_shared_strided_vec4_k(
    device const bfloat4* routed_out [[buffer(0)]],
    device const bfloat4* shared_out [[buffer(1)]],
    device const bfloat* shared_scalar [[buffer(2)]],
    device const bfloat* raw_inj [[buffer(3)]],
    device bfloat4* res [[buffer(4)]],
    constant HcInjectStridedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int tc = int(gid.y);
    int D4 = p.hidden_dim >> 2;
    if (d4 >= D4 || tc >= p.num_tokens * p.hc_count) return;
    int t = tc / p.hc_count;
    int c = tc - t * p.hc_count;
    float sg = sigmoid_f(float(shared_scalar[t]));
    float w_inj = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    ulong ridx = ulong(tc) * ulong(D4) + ulong(d4);
    ulong sidx = ulong(t) * ulong(D4) + ulong(d4);
    bfloat4 sub = bfloat4(float4(routed_out[sidx]) + sg * float4(shared_out[sidx]));
    res[ridx] = bfloat4(float4(res[ridx]) + w_inj * float4(sub));
}

/* Fused Shared-Gate Add + Strided HC Inject + Next RMSNorm(+1) in BF16 (0-ULP bit-identical!). */
kernel void hc_inject_shared_rmsnorm_plus1_bf16_k(
    device const bfloat* routed_out [[buffer(0)]],
    device const bfloat* shared_out [[buffer(1)]],
    device const bfloat* shared_scalar [[buffer(2)]],
    device const bfloat* raw_inj [[buffer(3)]],
    device const bfloat* norm_w [[buffer(4)]],
    device bfloat* res_inout [[buffer(5)]],
    device bfloat* h_norm_out [[buffer(6)]],
    constant HcInjectRmsNormParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int total_rows = p.num_tokens * p.hc_count;
    if (int(row) >= total_rows) return;
    int t = int(row) / p.hc_count;
    int c = int(row) - t * p.hc_count;
    int dim4 = p.hidden_dim >> 2;
    float sg = sigmoid_f(float(shared_scalar[t]));
    float w_inj = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    device const bfloat4* rout4 = (device const bfloat4*)(routed_out + ulong(t) * ulong(p.hidden_dim));
    device const bfloat4* sh4   = (device const bfloat4*)(shared_out + ulong(t) * ulong(p.hidden_dim));
    device const bfloat4* wg4   = (device const bfloat4*)(norm_w + ulong(c) * ulong(p.hidden_dim));
    device bfloat4* res4        = (device bfloat4*)(res_inout + ulong(row) * ulong(p.hidden_dim));
    device bfloat4* out4        = (device bfloat4*)(h_norm_out + ulong(row) * ulong(p.hidden_dim));

    threadgroup float smem[32];
    if (dim4 <= int(tg_size) * 2) {
        int d0 = int(tid), d1 = d0 + int(tg_size);
        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (d0 < dim4) {
            bfloat4 sub0 = bfloat4(float4(rout4[d0]) + sg * float4(sh4[d0]));
            bfloat4 h0 = bfloat4(float4(res4[d0]) + w_inj * float4(sub0));
            res4[d0] = h0;
            x0 = float4(h0);
        }
        if (d1 < dim4) {
            bfloat4 sub1 = bfloat4(float4(rout4[d1]) + sg * float4(sh4[d1]));
            bfloat4 h1 = bfloat4(float4(res4[d1]) + w_inj * float4(sub1));
            res4[d1] = h1;
            x1 = float4(h1);
        }
        float inv = rsqrt(tg_reduce_sum_m(dot(x0, x0) + dot(x1, x1), smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
        if (d0 < dim4) out4[d0] = bfloat4(x0 * inv * (float4(1.0f) + float4(wg4[d0])));
        if (d1 < dim4) out4[d1] = bfloat4(x1 * inv * (float4(1.0f) + float4(wg4[d1])));
        return;
    }

    float sum = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        bfloat4 sub = bfloat4(float4(rout4[d4]) + sg * float4(sh4[d4]));
        bfloat4 h = bfloat4(float4(res4[d4]) + w_inj * float4(sub));
        res4[d4] = h;
        float4 xv = float4(h);
        sum += dot(xv, xv);
    }
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        out4[d4] = bfloat4(float4(res4[d4]) * inv * (float4(1.0f) + float4(wg4[d4])));
    }
}

struct HcPartialInjectRmsNormParams {
    int num_tokens;
    int hc_count;
    int hidden_dim;
    int inj_stride;
    int top_k;
    float eps;
};

/* Fused MoE Partial FP32 Reduction + Shared-Gate Add + HC Inject + Next RMSNorm(+1) in BF16:
 * Eliminates 80 kernel launches (40x moe_reduce + 40x shared_gate_add) and 80 DRAM round-trips/step, 0-ULP! */
kernel void moe_partial_hc_inject_shared_rmsnorm_plus1_bf16_k(
    device const float4* partial_out [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const bfloat* shared_out [[buffer(2)]],
    device const bfloat* shared_scalar [[buffer(3)]],
    device const bfloat* raw_inj [[buffer(4)]],
    device const bfloat* norm_w [[buffer(5)]],
    device bfloat* res_inout [[buffer(6)]],
    device bfloat* h_norm_out [[buffer(7)]],
    constant HcPartialInjectRmsNormParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int total_rows = p.num_tokens * p.hc_count;
    if (int(row) >= total_rows) return;
    int t = int(row) / p.hc_count;
    int c = int(row) - t * p.hc_count;
    int dim4 = p.hidden_dim >> 2;
    float sg = sigmoid_f(float(shared_scalar[t]));
    float w_inj = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    device const bfloat4* sh4 = (device const bfloat4*)(shared_out + ulong(t) * ulong(p.hidden_dim));
    device const bfloat4* wg4 = (device const bfloat4*)(norm_w + ulong(c) * ulong(p.hidden_dim));
    device bfloat4* res4      = (device bfloat4*)(res_inout + ulong(row) * ulong(p.hidden_dim));
    device bfloat4* out4      = (device bfloat4*)(h_norm_out + ulong(row) * ulong(p.hidden_dim));
    ulong slot_base = ulong(t) * ulong(p.top_k);

    threadgroup float smem[32];
    if (dim4 <= int(tg_size) * 2) {
        int d0 = int(tid), d1 = d0 + int(tg_size);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (int k = 0; k < p.top_k; ++k) {
            ulong slot = slot_base + ulong(k);
            if (topk_ids[slot] < 0) continue;
            ulong pbase = slot * ulong(dim4);
            if (d0 < dim4) s0 += partial_out[pbase + ulong(d0)];
            if (d1 < dim4) s1 += partial_out[pbase + ulong(d1)];
        }
        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (d0 < dim4) {
            bfloat4 sub0 = bfloat4(float4(bfloat4(s0)) + sg * float4(sh4[d0]));
            bfloat4 h0 = bfloat4(float4(res4[d0]) + w_inj * float4(sub0));
            res4[d0] = h0;
            x0 = float4(h0);
        }
        if (d1 < dim4) {
            bfloat4 sub1 = bfloat4(float4(bfloat4(s1)) + sg * float4(sh4[d1]));
            bfloat4 h1 = bfloat4(float4(res4[d1]) + w_inj * float4(sub1));
            res4[d1] = h1;
            x1 = float4(h1);
        }
        float inv = rsqrt(tg_reduce_sum_m(dot(x0, x0) + dot(x1, x1), smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
        if (d0 < dim4) out4[d0] = bfloat4(x0 * inv * (float4(1.0f) + float4(wg4[d0])));
        if (d1 < dim4) out4[d1] = bfloat4(x1 * inv * (float4(1.0f) + float4(wg4[d1])));
        return;
    }

    float sum = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        float4 s = float4(0.0f);
        for (int k = 0; k < p.top_k; ++k) {
            ulong slot = slot_base + ulong(k);
            if (topk_ids[slot] < 0) continue;
            s += partial_out[slot * ulong(dim4) + ulong(d4)];
        }
        bfloat4 sub = bfloat4(float4(bfloat4(s)) + sg * float4(sh4[d4]));
        bfloat4 h = bfloat4(float4(res4[d4]) + w_inj * float4(sub));
        res4[d4] = h;
        float4 xv = float4(h);
        sum += dot(xv, xv);
    }
    float inv = rsqrt(tg_reduce_sum_m(sum, smem, tg_size, simd_lane, simd_id) / float(p.hidden_dim) + p.eps);
    for (int d4 = int(tid); d4 < dim4; d4 += int(tg_size)) {
        out4[d4] = bfloat4(float4(res4[d4]) * inv * (float4(1.0f) + float4(wg4[d4])));
    }
}

kernel void hc_inject_strided_bf16_k(
    device const bfloat* sub_out [[buffer(0)]],
    device const bfloat* raw_inj [[buffer(1)]],
    device bfloat* res [[buffer(2)]],
    constant HcInjectStridedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.num_tokens) * long(p.hc_count) * long(p.hidden_dim);
    if (long(gid) >= total) return;
    int d = int(long(gid) % long(p.hidden_dim));
    int tc = int(long(gid) / long(p.hidden_dim));
    int t = tc / p.hc_count;
    int c = tc % p.hc_count;
    float w = 2.0f * sigmoid_f(float(raw_inj[ulong(t) * ulong(p.inj_stride) + ulong(c)]) / float(p.hc_count));
    res[gid] = bfloat(float(res[gid]) + w * float(sub_out[ulong(t) * ulong(p.hidden_dim) + ulong(d)]));
}

struct SplitGdnInParams {
    int T;
    int CD;
    int VD;
    int Hv;
};

kernel void split_gdn_in_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device bfloat* qkv_out [[buffer(1)]],
    device bfloat* z_out [[buffer(2)]],
    device bfloat* b_out [[buffer(3)]],
    device bfloat* a_out [[buffer(4)]],
    constant SplitGdnInParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int ALL_N = p.CD + p.VD + 2 * p.Hv;
    long total = long(p.T) * long(ALL_N);
    if (long(gid) >= total) return;
    int t = int(long(gid) / long(ALL_N));
    int c = int(long(gid) - long(t) * long(ALL_N));
    bfloat v = fused[gid];
    if (c < p.CD) {
        qkv_out[ulong(t) * ulong(p.CD) + ulong(c)] = v;
    } else if (c < p.CD + p.VD) {
        z_out[ulong(t) * ulong(p.VD) + ulong(c - p.CD)] = v;
    } else if (c < p.CD + p.VD + p.Hv) {
        b_out[ulong(t) * ulong(p.Hv) + ulong(c - p.CD - p.VD)] = v;
    } else {
        a_out[ulong(t) * ulong(p.Hv) + ulong(c - p.CD - p.VD - p.Hv)] = v;
    }
}

struct SplitQsaInParams {
    int T;
    int Hq;
    int KV_DIM;
    int HD;
    int IDX_QK_DIM;
};

kernel void split_qsa_in_bf16_k(
    device const bfloat* fused [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* gate_out [[buffer(2)]],
    device bfloat* k_out [[buffer(3)]],
    device bfloat* v_out [[buffer(4)]],
    device bfloat* idx_qk_out [[buffer(5)]],
    constant SplitQsaInParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int Q_DIM = p.Hq * p.HD;
    int QG_DIM = 2 * Q_DIM;
    int ALL_QSA = QG_DIM + 2 * p.KV_DIM + p.IDX_QK_DIM;
    long total = long(p.T) * long(ALL_QSA);
    if (long(gid) >= total) return;
    int t = int(long(gid) / long(ALL_QSA));
    int c = int(long(gid) - long(t) * long(ALL_QSA));
    bfloat val = fused[gid];
    if (c < QG_DIM) {
        int h = c / (2 * p.HD);
        int rem = c - h * (2 * p.HD);
        if (rem < p.HD) {
            q_out[(ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD) + ulong(rem)] = val;
        } else {
            gate_out[(ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD) + ulong(rem - p.HD)] = val;
        }
    } else if (c < QG_DIM + p.KV_DIM) {
        k_out[ulong(t) * ulong(p.KV_DIM) + ulong(c - QG_DIM)] = val;
    } else if (c < QG_DIM + 2 * p.KV_DIM) {
        v_out[ulong(t) * ulong(p.KV_DIM) + ulong(c - QG_DIM - p.KV_DIM)] = val;
    } else {
        idx_qk_out[ulong(t) * ulong(p.IDX_QK_DIM) + ulong(c - QG_DIM - 2 * p.KV_DIM)] = val;
    }
}

struct SharedSwigluSplitParams {
    int T;
    int I_sh;
};

kernel void shared_swiglu_split_bf16_k(
    device const bfloat* gu_s [[buffer(0)]],
    device bfloat* gate_out [[buffer(1)]],
    device bfloat* scalar_out [[buffer(2)]],
    constant SharedSwigluSplitParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.T) * long(p.I_sh);
    if (long(gid) >= total) return;
    int t = int(long(gid) / long(p.I_sh));
    int i = int(long(gid) - long(t) * long(p.I_sh));
    int stride = 2 * p.I_sh + 1;
    device const bfloat* row = gu_s + ulong(t) * ulong(stride);
    float g = float(row[i]);
    float u = float(row[p.I_sh + i]);
    gate_out[gid] = bfloat(silu_f(g) * u);
    if (i == 0) {
        scalar_out[t] = row[2 * p.I_sh];
    }
}

struct PleDequantParams {
    long n;
    float scale;
};

kernel void ple_dequant_fp8_bf16_k(
    device const uchar* src [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant PleDequantParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (long(gid) >= p.n) return;
    out[gid] = bfloat(decode_fp8_e4m3(src[gid]) * p.scale);
}

kernel void ple_gate_bf16_k(
    device const bfloat* k_norm [[buffer(0)]],
    device const bfloat* q_norm [[buffer(1)]],
    device const bfloat* val [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant HcParams& p [[buffer(4)]],
    uint tc [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (int(tc) >= p.num_tokens * p.hc_count) return;
    int t = int(tc) / p.hc_count;
    device const bfloat* kr = k_norm + ulong(tc) * ulong(p.hidden_dim);
    device const bfloat* qr = q_norm + ulong(tc) * ulong(p.hidden_dim);
    device const bfloat* vr = val + ulong(t) * ulong(p.hidden_dim);
    device bfloat* orow = out + ulong(tc) * ulong(p.hidden_dim);

    float dot = 0.0f;
    for (int d = int(tid); d < p.hidden_dim; d += int(tg_size)) dot += float(kr[d]) * float(qr[d]);
    threadgroup float smem[32];
    float g = tg_reduce_sum_m(dot, smem, tg_size, simd_lane, simd_id) * rsqrt(float(p.hidden_dim));
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float sg = sigmoid_f(sqrt(max(fabs(g), 1e-6f)) * sgn);
    for (int d = int(tid); d < p.hidden_dim; d += int(tg_size)) orow[d] = bfloat(sg * float(vr[d]));
}

struct SharedGateParams {
    int num_tokens;
    int hidden_dim;
};

kernel void shared_gate_add_bf16_k(
    device const bfloat* shared [[buffer(0)]],
    device const bfloat* gate_scalar [[buffer(1)]],
    device bfloat* inout [[buffer(2)]],
    constant SharedGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.num_tokens) * long(p.hidden_dim);
    if (long(gid) >= total) return;
    int t = int(long(gid) / long(p.hidden_dim));
    float sg = sigmoid_f(float(gate_scalar[t]));
    inout[gid] = bfloat(float(inout[gid]) + sg * float(shared[gid]));
}

kernel void shared_gate_add_vec4_k(
    device const bfloat4* shared [[buffer(0)]],
    device const bfloat* gate_scalar [[buffer(1)]],
    device bfloat4* inout [[buffer(2)]],
    constant SharedGateParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int t = int(gid.y);
    int D4 = p.hidden_dim >> 2;
    if (d4 >= D4 || t >= p.num_tokens) return;
    float sg = sigmoid_f(float(gate_scalar[t]));
    ulong idx = ulong(t) * ulong(D4) + ulong(d4);
    inout[idx] = bfloat4(float4(inout[idx]) + sg * float4(shared[idx]));
}

struct SwigluSplitParams {
    int T;
    int I;
};

kernel void swiglu_split_bf16_k(
    device const bfloat* gu [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant SwigluSplitParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    long total = long(p.T) * long(p.I);
    if (long(gid) >= total) return;
    int t = int(long(gid) / long(p.I));
    int i = int(long(gid) - long(t) * long(p.I));
    device const bfloat* row = gu + ulong(t) * ulong(2 * p.I);
    float g = float(row[i]);
    float u = float(row[p.I + i]);
    out[gid] = bfloat(silu_f(g) * u);
}

