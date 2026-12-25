#ifndef LOOM_PAL_HPP
#define LOOM_PAL_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace loom::pal {

/*
 * Unified minimal Platform Abstraction Layer (PAL).
 * Implemented by a single thin POSIX backend:
 *   - runtime/memory/pal_posix.cpp  (Linux / WSL2 / macOS)
 *
 * Strict OS boundary: zero POSIX headers anywhere else in runtime/.
 */

using FileHandle = intptr_t;
inline constexpr FileHandle kInvalidFileHandle = -1;

inline bool is_valid_file(FileHandle h) { return h != kInvalidFileHandle; }

/* 1. Read-only zero-copy file mapping & direct/buffered positional file I/O. */
struct MmapRegion {
  void* ptr = nullptr;
  size_t size = 0;
  FileHandle fd = kInvalidFileHandle;
};

bool mmap_readonly(const std::string& path, bool random_access, MmapRegion& out);
void munmap_readonly(MmapRegion& region);
/* Release virtual mapping & OS page cache while keeping `region.fd` open for L3 NVMe reads. */
void munmap_keep_fd(MmapRegion& region);
void advise_random(const MmapRegion& region);
void advise_dontneed_file(const MmapRegion& region);
void advise_willneed(const void* ptr, size_t bytes);
void advise_fd_random(FileHandle fd);
void advise_fd_willneed(FileHandle fd, uint64_t offset, size_t bytes);

FileHandle open_readonly(const std::string& path);
FileHandle open_readonly_random(const std::string& path);
FileHandle open_readwrite(const std::string& path, bool truncate);
FileHandle open_readwrite_exclusive(const std::string& path);
/* Open a file for 4K-aligned unbuffered NVMe reads (returns kInvalidFileHandle if unsupported). */
FileHandle open_readonly_direct(const std::string& path);
/* Return true if both open handles refer to the exact same underlying inode/device. */
bool same_file(FileHandle a, FileHandle b);
void close_file(FileHandle fd);
inline void close_fd(FileHandle fd) { close_file(fd); }
void sync_file(FileHandle fd);
inline void sync_fd(FileHandle fd) { sync_file(fd); }
bool truncate_file(FileHandle fd, uint64_t size);
bool rename_replace(const std::string& src, const std::string& dst);
void set_dir_mode_private(const std::string& path);
int64_t file_size_bytes(FileHandle fd);

bool pread_exact(FileHandle fd, void* dst, size_t nbytes, uint64_t offset);
bool pwrite_exact(FileHandle fd, const void* src, size_t nbytes, uint64_t offset);
/*
 * Direct 4K-aligned positional read into a 4K-aligned buffer.
 * Returns total bytes read (may be short at EOF), or -1 on I/O error.
 */
int64_t pread_direct_aligned(FileHandle direct_fd,
                             void* dst_4k,
                             size_t aligned_nbytes,
                             uint64_t aligned_offset);
/*
 * Read `nbytes` starting at arbitrary `file_offset` into `dst`, using 4K-aligned unbuffered I/O
 * on `direct_fd` when available (bypassing OS page cache), or buffered pread on `fallback_fd`.
 * `bounce_4k` must be 4096-byte aligned with capacity `bounce_cap >= 4096`.
 */
bool pread_direct_unaligned(FileHandle direct_fd,
                            FileHandle fallback_fd,
                            void* dst,
                            size_t nbytes,
                            uint64_t file_offset,
                            uint8_t* bounce_4k,
                            size_t bounce_cap);

void* alloc_aligned_4k(size_t bytes);
void free_aligned_4k(void* ptr);

/* 2. 2MB HugePage-backed anonymous memory allocation (NVFP4 expert L2 slab). */
void* alloc_hugepages_2mb(size_t bytes);
void free_hugepages_2mb(void* ptr, size_t bytes);

/* 3. Physical core affinity pinning & low-power futex backoff. */
struct ThreadAffinityMask {
  std::vector<uint32_t> os_cores;
  bool valid = false;
};
bool get_current_thread_affinity(ThreadAffinityMask& out);
bool set_current_thread_affinity(const ThreadAffinityMask& mask);
bool pin_current_thread_to_core(uint32_t os_core_id);
std::vector<uint32_t> detect_physical_core_ids();
void futex_wait_u64_timeout(std::atomic<uint64_t>* addr, uint64_t expected, uint32_t timeout_us);
void futex_wake_all(std::atomic<uint64_t>* addr);
bool has_native_futex();
void futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected);
void futex_wake_n(std::atomic<uint32_t>* addr, uint32_t count);

/* 4. Monotonic nanosecond clock, process/temp helpers & host RAM telemetry probes. */
uint64_t monotonic_ns();
uint64_t current_pid();
std::string temp_dir();
size_t probe_anon_hugepages_bytes();
uint64_t probe_total_host_ram_bytes();

}  // namespace loom::pal

#endif /* LOOM_PAL_HPP */
