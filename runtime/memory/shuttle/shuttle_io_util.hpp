#ifndef LOOM_MEMORY_SHUTTLE_IO_UTIL_HPP
#define LOOM_MEMORY_SHUTTLE_IO_UTIL_HPP

#include "execution/workspace.hpp"
#include "memory/pal.hpp"
#include "runtime/env_util.hpp"

#include <cstddef>
#include <cstdint>

namespace loom::memory {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return execution::align_up(v, a);
}

inline bool pwrite_exact_fd(pal::FileHandle fd, const void* buf, size_t nbytes, uint64_t offset) {
  return pal::pwrite_exact(fd, buf, nbytes, offset);
}

inline bool pread_exact_fd(pal::FileHandle fd, void* buf, size_t nbytes, uint64_t offset) {
  return pal::pread_exact(fd, buf, nbytes, offset);
}

using runtime::env_double_nonneg;
using runtime::env_double_pos;

}  // namespace loom::memory

#endif /* LOOM_MEMORY_SHUTTLE_IO_UTIL_HPP */
