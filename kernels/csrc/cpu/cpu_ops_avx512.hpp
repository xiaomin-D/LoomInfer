#ifndef LOOM_KERNELS_CPU_OPS_AVX512_HPP
#define LOOM_KERNELS_CPU_OPS_AVX512_HPP

#include "loom_cpu_ops.h"

#include <cstddef>
#include <cstdint>

namespace loom_cpu_avx512 {

void convert_fp8_to_bf16(const uint8_t* src,
                         uint16_t* dst,
                         size_t cnt,
                         const uint16_t* fp8_to_bf16_lut);

void quantize_bf16_to_mxfp8_and_bf16(const uint16_t* src_bf16,
                                     int32_t k_dim,
                                     uint16_t* out_q_bf16,
                                     uint8_t* out_ue8m0,
                                     uint8_t* out_fp8_opt,
                                     const uint16_t* fp8_to_bf16_lut);

void dsv41_swiglu_row_bf16(const float* gr,
                           const float* ur,
                           int32_t rows,
                           float limit,
                           float rw,
                           uint16_t* mr);

void compute_nvfp4_rows(const uint8_t* w_nvfp4,
                        const uint8_t* s_e4m3,
                        float tensor_scale,
                        const uint16_t* x_bf16,
                        float* y_fp32,
                        int32_t m_tokens,
                        int32_t n_dim,
                        int32_t k_dim,
                        int32_t row_begin,
                        int32_t row_end,
                        const float* ue4m3_lut);

void quantize_dequantize_bf16_w4a4(const uint16_t* x_bf16,
                                   int32_t m_tokens,
                                   int32_t k_dim,
                                   float input_scale,
                                   uint16_t* out_bf16,
                                   const float* ue4m3_lut);

void apply_down_epilogue_tile(float* dst,
                              int32_t m_tokens,
                              int32_t hidden_dim,
                              int32_t row_begin,
                              int32_t row_end,
                              bool round_bf16,
                              const float* routing_weights);

void reduce_routed_moe_f64_stripe(const LoomCpuRoutedReduceDesc& desc,
                                  int32_t d_begin,
                                  int32_t d_end);

void compute_mxfp4_rows(const uint8_t* w_fp4,
                        const uint8_t* w_ue8m0,
                        const uint16_t* x_q_bf16,
                        const uint8_t* x_ue8m0,
                        float* y_fp32,
                        int32_t m_tokens,
                        int32_t n_dim,
                        int32_t k_dim,
                        int32_t row_begin,
                        int32_t row_end,
                        const double* ue8m0_f64_lut);

void compute_mxfp4_gate_up_rows(const uint8_t* w1_fp4,
                                const uint8_t* w1_ue8m0,
                                const uint8_t* w3_fp4,
                                const uint8_t* w3_ue8m0,
                                const uint16_t* x_q_bf16,
                                const uint8_t* x_ue8m0,
                                float* g_fp32,
                                float* u_fp32,
                                int32_t m_tokens,
                                int32_t n_dim,
                                int32_t k_dim,
                                int32_t row_begin,
                                int32_t row_end,
                                const double* ue8m0_f64_lut);

void accum_weighted_f32(float* dr,
                        const float* sr,
                        float w,
                        int32_t d_begin,
                        int32_t col_end);

void convert_f32_to_bf16_rn(const float* dr, uint16_t* dst, int32_t rows);

// Private W4A8 scratch layout: 32 even then 32 odd BF16 values per 64 K.
void pack_int4_w4a8_activations(const uint16_t* x_bf16,
                                int32_t m_tokens,
                                int32_t k_dim,
                                uint16_t* out_q_bf16,
                                float* out_scales_f32,
                                const uint16_t* fp8_to_bf16_lut);

void compute_int4_g128_rows(const uint32_t* w_packed,
                            const uint16_t* s_bf16,
                            const uint16_t* x_bf16,
                            const float* x_scales_opt,
                            float* y_fp32,
                            int32_t m_tokens,
                            int32_t n_dim,
                            int32_t k_dim,
                            int32_t row_begin,
                            int32_t row_end);

}  // namespace loom_cpu_avx512

#endif /* LOOM_KERNELS_CPU_OPS_AVX512_HPP */
