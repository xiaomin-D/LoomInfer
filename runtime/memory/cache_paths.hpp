#ifndef LOOM_CORE_MEMORY_CACHE_PATHS_HPP
#define LOOM_CORE_MEMORY_CACHE_PATHS_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace loom::memory {

/* Resolve LoomInfer persistent user cache root (never inside <model_dir>):
 *   1. LOOM_CACHE_DIR (if non-empty)
 *   2. XDG_CACHE_HOME/loominfer (if non-empty)
 *   3. HOME/.cache/loominfer (POSIX) or LOCALAPPDATA/loominfer (Windows)
 * Returns empty string if no writable home/cache root is configured. */
std::string loom_cache_root();

/* Compute deterministic 16-hex-char SHA-256 content hash for a model directory
 * based on config.json + tokenizer.json size/head/tail (falls back to canonical path). */
std::string compute_model_cache_hash(const std::string& model_dir);

/* Resolve per-model cache file paths under ~/.cache/loominfer/{engram,hotset}/<model_hash>.bin. */
std::string engram_cache_path(const std::string& model_dir);
std::string hotset_cache_path(const std::string& model_dir);

/* Create parent directories for a cache file path if needed (returns false cleanly if unwritable). */
bool ensure_cache_parent_dir(const std::string& path);

/* Create parent directories if needed and atomically write bytes (tmp + fsync + rename_replace).
 * Returns false cleanly without throwing if the cache directory is read-only or unwritable. */
bool atomic_write_cache_file(const std::string& path, const void* data, size_t nbytes);

}  // namespace loom::memory

#endif /* LOOM_CORE_MEMORY_CACHE_PATHS_HPP */
