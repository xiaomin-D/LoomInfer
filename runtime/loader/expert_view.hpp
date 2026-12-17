#ifndef LOOM_LOADER_EXPERT_VIEW_HPP
#define LOOM_LOADER_EXPERT_VIEW_HPP

#include "loader/safetensors_loader.hpp"

#include <cstdint>
#include <limits>

namespace loom::loader {

/* ============================================================================
 * Value-Type Weight & Routed-Expert View Descriptors (Non-Owning, Zero-Alloc)
 *
 * Eliminates ad-hoc pointer+scale+byte-size bundles across loader, expert cache,
 * and model dispatch paths while preserving model-specific storage ownership
 * (DevBuf slabs, UMA zero-copy mmaps, and 2MB-HugePage host slabs).
 * ============================================================================ */

enum class QuantDtype : uint8_t {
  kUnknown = 0,
  kBf16 = 1,
  kFp16 = 2,
  kFp32 = 3,
  kFp8E4M3 = 4,
  kNvfp4E2M1 = 5,
  kMxfp4E2M1 = 6,
  kMxfp8E4M3 = 7,
};

constexpr QuantDtype quant_dtype_from_expert_format(blocks::ExpertQuantFormat fmt) noexcept {
  switch (fmt) {
    case blocks::ExpertQuantFormat::kNvfp4: return QuantDtype::kNvfp4E2M1;
    case blocks::ExpertQuantFormat::kMxfp4: return QuantDtype::kMxfp4E2M1;
    case blocks::ExpertQuantFormat::kFp8Block:
    case blocks::ExpertQuantFormat::kFp8G32: return QuantDtype::kFp8E4M3;
  }
  return QuantDtype::kUnknown;
}

/* Non-owning value-type descriptor for a single dense or block-quantized 2D matrix. */
struct QuantizedWeightSlice {
  const void* data = nullptr;
  const void* scales = nullptr;
  float scale2 = 1.0f;       /* Per-tensor alpha / weight_scale_2 (ModelOpt NVFP4) */
  float input_scale = 1.0f;  /* Activation quantization scale (ModelOpt NVFP4 W4A4) */
  uint64_t data_bytes = 0;
  uint64_t scale_bytes = 0;
  int32_t out_features = 0;
  int32_t in_features = 0;
  QuantDtype quant_dtype = QuantDtype::kUnknown;

  constexpr bool valid() const noexcept {
    return data != nullptr && data_bytes > 0ULL && quant_dtype != QuantDtype::kUnknown;
  }

  constexpr bool has_scales() const noexcept { return scales != nullptr && scale_bytes > 0ULL; }
  constexpr uint64_t total_bytes() const noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (scale_bytes > kMax - data_bytes) ? kMax : (data_bytes + scale_bytes);
  }

  static QuantizedWeightSlice from_packed_proj(const uint8_t* slab_base,
                                               const blocks::PackedProjView& proj) noexcept {
    QuantizedWeightSlice s{};
    if (!slab_base || !proj.present || proj.weight_bytes == 0ULL) return s;
    s.data = slab_base + proj.weight_offset;
    s.scales = (proj.scale_bytes > 0ULL) ? (slab_base + proj.scale_offset) : nullptr;
    s.scale2 = proj.weight_scale_2;
    s.input_scale = proj.input_scale;
    s.data_bytes = proj.weight_bytes;
    s.scale_bytes = proj.scale_bytes;
    s.out_features = proj.out_features;
    s.in_features = proj.in_features;
    s.quant_dtype = quant_dtype_from_expert_format(proj.quant_format);
    return s;
  }
};

/* Non-owning value-type view of a complete SwiGLU routed expert (gate/w1 + up/w3 + down/w2). */
struct ExpertWeightView {
  QuantizedWeightSlice gate{};
  QuantizedWeightSlice up{};
  QuantizedWeightSlice down{};
  int32_t slot_id = -1;
  uint32_t layer_id = 0;
  uint32_t expert_id = 0;
  QuantDtype quant_dtype = QuantDtype::kUnknown;

  constexpr bool valid() const noexcept { return gate.valid() && up.valid() && down.valid(); }
  constexpr uint64_t total_bytes() const noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t g = gate.total_bytes();
    const uint64_t u = up.total_bytes();
    const uint64_t gu = (u > kMax - g) ? kMax : (g + u);
    const uint64_t d = down.total_bytes();
    return (d > kMax - gu) ? kMax : (gu + d);
  }

  static ExpertWeightView from_packed_slot(const uint8_t* slab_base,
                                           const blocks::PackedExpertSlot& slot,
                                           int32_t slot_id = -1) noexcept {
    ExpertWeightView v{};
    const QuantDtype slot_dtype = quant_dtype_from_expert_format(slot.quant_format);
    if (!slab_base || slot_dtype == QuantDtype::kUnknown) return v;
    v.gate = QuantizedWeightSlice::from_packed_proj(slab_base, slot.gate_proj);
    v.up = QuantizedWeightSlice::from_packed_proj(slab_base, slot.up_proj);
    v.down = QuantizedWeightSlice::from_packed_proj(slab_base, slot.down_proj);
    v.slot_id = slot_id;
    v.layer_id = slot.layer_id;
    v.expert_id = slot.expert_id;
    v.quant_dtype = slot_dtype;
    return v;
  }
};

}  // namespace loom::loader

#endif /* LOOM_LOADER_EXPERT_VIEW_HPP */
