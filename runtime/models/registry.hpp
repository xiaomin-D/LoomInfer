#ifndef LOOM_MODELS_REGISTRY_HPP
#define LOOM_MODELS_REGISTRY_HPP

#include "models/model.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

/*
 * Extensible zero-inheritance ModelRegistry mapping Hugging Face "architectures"
 * (or "model_type") strings to ILoomModel factory callables.
 *
 * Adding a new model architecture requires only:
 *   1. Implement ILoomModel in runtime/models/<new_arch>/
 *   2. Register its HF architecture name(s) via ModelRegistry::instance().register_arch(...)
 * No edits to runtime/c_api.cpp or existing model files are needed.
 */
class ModelRegistry {
 public:
  using FactoryFn = std::function<std::unique_ptr<ILoomModel>()>;

  static ModelRegistry& instance();

  void register_arch(const std::string& hf_arch, FactoryFn factory);
  void register_aliases(const std::vector<std::string>& aliases, FactoryFn factory);
  static bool is_synthetic_arch(const std::string& hf_arch);
  bool has_arch(const std::string& hf_arch) const;
  std::unique_ptr<ILoomModel> create(const std::string& hf_arch) const;
  std::vector<std::string> registered_arches() const;

 private:
  ModelRegistry();
  void register_builtins_locked();

  mutable std::mutex mu_;
  std::unordered_map<std::string, FactoryFn> factories_;
};

}  // namespace loom

#endif /* LOOM_MODELS_REGISTRY_HPP */
