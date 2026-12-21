#include "models/registry.hpp"

#include <algorithm>

namespace loom {

ModelRegistry& ModelRegistry::instance() {
  static ModelRegistry reg;
  return reg;
}

ModelRegistry::ModelRegistry() {
  std::lock_guard<std::mutex> lk(mu_);
  register_builtins_locked();
}

void ModelRegistry::register_builtins_locked() {
  auto dsv41 = []() { return create_dsv41_flash_model(); };
  factories_["DeepseekV41ForCausalLM"] = dsv41;
  factories_["DeepseekV41ForConditionalGeneration"] = dsv41;
  factories_["deepseek_v41"] = dsv41;

  auto qwen4 = []() { return create_qwen4_moe_model(); };
  factories_["Qwen4MoeForConditionalGeneration"] = qwen4;
  factories_["Qwen4MoeForCausalLM"] = qwen4;
  factories_["qwen4_moe"] = qwen4;

  auto hy4 = []() { return create_hy4_flash_model(); };
  factories_["HYV4FlashForConditionalGeneration"] = hy4;
  factories_["HYV4FlashForCausalLM"] = hy4;
  factories_["hy_v4_flash"] = hy4;

  auto muse = []() { return create_muse_glimmer_model(); };
  factories_["MuseGlimmerForConditionalGeneration"] = muse;
  factories_["MuseGlimmerForCausalLM"] = muse;
  factories_["muse_glimmer"] = muse;
  factories_["muse_glimmer_text"] = muse;

  /* Synthetic test-only aliases strictly for --dummy-weights mode (never real HF architectures). */
  auto mock = []() { return create_mock_model(); };
  factories_["mock"] = mock;
  factories_["dummy"] = mock;
}

void ModelRegistry::register_arch(const std::string& hf_arch, FactoryFn factory) {
  if (hf_arch.empty() || !factory) return;
  std::lock_guard<std::mutex> lk(mu_);
  factories_[hf_arch] = std::move(factory);
}

void ModelRegistry::register_aliases(const std::vector<std::string>& aliases, FactoryFn factory) {
  if (!factory) return;
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& a : aliases) {
    if (!a.empty()) factories_[a] = factory;
  }
}

bool ModelRegistry::is_synthetic_arch(const std::string& hf_arch) {
  return hf_arch == "mock" || hf_arch == "dummy";
}

bool ModelRegistry::has_arch(const std::string& hf_arch) const {
  std::lock_guard<std::mutex> lk(mu_);
  return factories_.find(hf_arch) != factories_.end();
}

std::unique_ptr<ILoomModel> ModelRegistry::create(const std::string& hf_arch) const {
  FactoryFn fn;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = factories_.find(hf_arch);
    if (it == factories_.end()) return nullptr;
    fn = it->second;
  }
  return fn ? fn() : nullptr;
}

std::vector<std::string> ModelRegistry::registered_arches() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::string> out;
  out.reserve(factories_.size());
  for (const auto& kv : factories_) out.push_back(kv.first);
  std::sort(out.begin(), out.end());
  return out;
}

std::unique_ptr<ILoomModel> create_model_by_arch(const std::string& hf_arch) {
  return ModelRegistry::instance().create(hf_arch);
}

}  // namespace loom
