#include "memory/pal.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
  #include <linux/futex.h>
  #include <pthread.h>
  #include <sched.h>
  #include <sys/syscall.h>
#elif defined(__APPLE__)
  #include <sys/sysctl.h>
  #include <thread>
#else
  #include <thread>
#endif

namespace loom::pal {

namespace {

inline int to_posix_fd(FileHandle h) {
  return is_valid_file(h) ? static_cast<int>(h) : -1;
}

}  // namespace

bool mmap_readonly(const std::string& path, bool random_access, MmapRegion& out) {
  out = {};
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return false;
  }
  void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    return false;
  }
  ::madvise(p, static_cast<size_t>(st.st_size), random_access ? MADV_RANDOM : MADV_SEQUENTIAL);
  out.ptr = p;
  out.size = static_cast<size_t>(st.st_size);
  out.fd = static_cast<FileHandle>(fd);
  return true;
}

void munmap_readonly(MmapRegion& region) {
  if (region.ptr && region.size > 0) {
    ::munmap(region.ptr, region.size);
  }
  if (is_valid_file(region.fd)) {
    ::close(to_posix_fd(region.fd));
  }
  region = {};
}

void munmap_keep_fd(MmapRegion& region) {
  if (region.ptr && region.size > 0) {
    ::munmap(region.ptr, region.size);
  }
  region.ptr = nullptr;
  /* Call POSIX_FADV_DONTNEED AFTER munmap: Linux skips mapped pages in invalidate_mapping_pages(). */
  advise_dontneed_file(region);
}

void advise_willneed(const void* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const long ps = ::sysconf(_SC_PAGESIZE);
  const uintptr_t page = (ps > 0) ? static_cast<uintptr_t>(ps) : 4096u;
  const uintptr_t aligned = addr & ~(page - 1u);
  const size_t len = bytes + static_cast<size_t>(addr - aligned);
  (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
  /* madvise(MADV_WILLNEED) is advisory and leaves pages unmapped under WSL2;
   * explicitly fault one byte per OS page (4 KB on Linux, 16 KB on Apple Silicon). */
  const auto* p = static_cast<const volatile uint8_t*>(ptr);
  uint64_t sink = 0;
  for (size_t off = 0; off < bytes; off += static_cast<size_t>(page)) {
    sink += p[off];
  }
  sink += p[bytes - 1u];
  (void)sink;
}

void advise_fd_random(FileHandle fd) {
#if defined(__linux__)
  const int pfd = to_posix_fd(fd);
  if (pfd >= 0) {
    (void)::posix_fadvise(pfd, 0, 0, POSIX_FADV_RANDOM);
  }
#else
  (void)fd;
#endif
}

void advise_fd_willneed(FileHandle fd, uint64_t offset, size_t bytes) {
#if defined(__linux__)
  const int pfd = to_posix_fd(fd);
  if (pfd >= 0 && bytes > 0) {
    (void)::posix_fadvise(pfd, static_cast<off_t>(offset), static_cast<off_t>(bytes), POSIX_FADV_WILLNEED);
  }
#else
  (void)fd;
  (void)offset;
  (void)bytes;
#endif
}

FileHandle open_readonly(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  return (fd >= 0) ? static_cast<FileHandle>(fd) : kInvalidFileHandle;
}

FileHandle open_readonly_random(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
#if defined(__APPLE__) && defined(F_RDAHEAD)
    ::fcntl(fd, F_RDAHEAD, 0);
#elif defined(__linux__) && defined(POSIX_FADV_RANDOM)
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    return static_cast<FileHandle>(fd);
  }
  return kInvalidFileHandle;
}

FileHandle open_readwrite(const std::string& path, bool truncate) {
  int flags = O_CREAT | O_RDWR;
  if (truncate) flags |= O_TRUNC;
  const int fd = ::open(path.c_str(), flags, 0600);
  if (fd >= 0) {
    (void)::fchmod(fd, 0600);
    return static_cast<FileHandle>(fd);
  }
  return kInvalidFileHandle;
}

FileHandle open_readwrite_exclusive(const std::string& path) {
  int flags = O_CREAT | O_EXCL | O_RDWR;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
  const int fd = ::open(path.c_str(), flags, 0600);
  if (fd >= 0) {
    (void)::fchmod(fd, 0600);
    return static_cast<FileHandle>(fd);
  }
  return kInvalidFileHandle;
}

FileHandle open_readonly_direct(const std::string& path) {
#if defined(__linux__) && defined(O_DIRECT)
  int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_NOFOLLOW);
  if (fd >= 0) return static_cast<FileHandle>(fd);
#elif defined(__APPLE__) && defined(F_NOCACHE)
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd >= 0) {
    ::fcntl(fd, F_NOCACHE, 1);
  #ifdef F_RDAHEAD
    ::fcntl(fd, F_RDAHEAD, 0);
  #endif
    return static_cast<FileHandle>(fd);
  }
#endif
  (void)path;
  return kInvalidFileHandle;
}

bool same_file(FileHandle a, FileHandle b) {
  const int fa = to_posix_fd(a);
  const int fb = to_posix_fd(b);
  if (fa < 0 || fb < 0) return false;
  struct stat sa{}, sb{};
  if (::fstat(fa, &sa) != 0 || ::fstat(fb, &sb) != 0) return false;
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

void close_file(FileHandle fd) {
  const int pfd = to_posix_fd(fd);
  if (pfd >= 0) ::close(pfd);
}

void sync_file(FileHandle fd) {
  const int pfd = to_posix_fd(fd);
  if (pfd < 0) return;
#if defined(__APPLE__)
  ::fsync(pfd);
#else
  ::fdatasync(pfd);
#endif
}

bool truncate_file(FileHandle fd, uint64_t size) {
  const int pfd = to_posix_fd(fd);
  if (pfd < 0) return false;
  return ::ftruncate(pfd, static_cast<off_t>(size)) == 0;
}

bool rename_replace(const std::string& src, const std::string& dst) {
  if (src.empty() || dst.empty()) return false;
  return ::rename(src.c_str(), dst.c_str()) == 0;
}

void set_dir_mode_private(const std::string& path) {
  if (path.empty()) return;
  (void)::chmod(path.c_str(), 0700);
}

int64_t file_size_bytes(FileHandle fd) {
  const int pfd = to_posix_fd(fd);
  if (pfd < 0) return -1;
  struct stat st{};
  if (::fstat(pfd, &st) != 0) return -1;
  return static_cast<int64_t>(st.st_size);
}

void* alloc_aligned_4k(size_t bytes) {
  if (bytes == 0) return nullptr;
  const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
  void* p = nullptr;
  if (::posix_memalign(&p, 4096, aligned) != 0) return nullptr;
  return p;
}

void free_aligned_4k(void* ptr) {
  if (ptr) ::free(ptr);
}

bool pread_exact(FileHandle fd, void* dst, size_t nbytes, uint64_t offset) {
  if (nbytes == 0) return true;
  const int pfd = to_posix_fd(fd);
  if (pfd < 0 || !dst) return false;
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(pfd, out + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool pwrite_exact(FileHandle fd, const void* src, size_t nbytes, uint64_t offset) {
  if (nbytes == 0) return true;
  const int pfd = to_posix_fd(fd);
  if (pfd < 0 || !src) return false;
  const auto* in = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::pwrite(pfd, in + done, nbytes - done, static_cast<off_t>(offset + done));
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    done += static_cast<size_t>(w);
  }
  return true;
}

int64_t pread_direct_aligned(FileHandle direct_fd,
                             void* dst_4k,
                             size_t aligned_nbytes,
                             uint64_t aligned_offset) {
  if (aligned_nbytes == 0) return 0;
  const int pfd = to_posix_fd(direct_fd);
  if (pfd < 0 || !dst_4k) return -1;
  auto* out = static_cast<uint8_t*>(dst_4k);
  size_t done = 0;
  while (done < aligned_nbytes) {
    ssize_t r = ::pread(pfd, out + done, aligned_nbytes - done, static_cast<off_t>(aligned_offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (r == 0) break; /* EOF on 4K-aligned boundary */
    done += static_cast<size_t>(r);
    /* Under O_DIRECT, a short read not aligned to 4096 bytes occurs at non-4K-aligned EOF;
     * issuing another pread at an unaligned offset/ptr would fail with EINVAL. */
    if ((static_cast<size_t>(r) & 4095ULL) != 0ULL) break;
  }
  return static_cast<int64_t>(done);
}

bool pread_direct_unaligned(FileHandle direct_fd,
                            FileHandle fallback_fd,
                            void* dst,
                            size_t nbytes,
                            uint64_t file_offset,
                            uint8_t* bounce_4k,
                            size_t bounce_cap) {
  if (nbytes == 0) return true;
  if (!dst) return false;

  /* Fast 4K-aligned O_DIRECT path (6.0 GB/s on NVMe, zero OS page-cache pollution). */
  if (is_valid_file(direct_fd)) {
    auto* out = static_cast<uint8_t*>(dst);

    /* Zero-copy fast path when dst, offset, and length are all 4K aligned (no bounce buffer needed!). */
    const bool all_aligned = ((reinterpret_cast<uintptr_t>(dst) & 4095ULL) == 0ULL) &&
                             ((file_offset & 4095ULL) == 0ULL) &&
                             ((nbytes & 4095ULL) == 0ULL);
    if (all_aligned) {
      const int64_t got = pread_direct_aligned(direct_fd, out, nbytes, file_offset);
      if (got >= 0 && static_cast<size_t>(got) == nbytes) return true;
      /* Fall through to buffered fallback if underlying filesystem rejected O_DIRECT. */
      return pread_exact(fallback_fd, dst, nbytes, file_offset);
    }

    if (bounce_4k && ((reinterpret_cast<uintptr_t>(bounce_4k) & 4095ULL) == 0ULL) && bounce_cap >= 4096ULL) {
      const size_t chunk_cap = bounce_cap & ~4095ULL;
      size_t copied = 0;
      uint64_t cur_off = file_offset;
      bool ok = true;
      while (copied < nbytes) {
        const uint64_t al_off = cur_off & ~4095ULL;
        const size_t head_skip = static_cast<size_t>(cur_off - al_off);
        const size_t rem = nbytes - copied;
        const size_t max_useful = chunk_cap - head_skip;
        const size_t take = std::min(rem, max_useful);
        const size_t need_io = (head_skip + take + 4095ULL) & ~4095ULL;

        const int64_t io_done = pread_direct_aligned(direct_fd, bounce_4k, need_io, al_off);
        if (io_done < 0 || static_cast<size_t>(io_done) < head_skip + take) {
          ok = false;
          break;
        }
        std::memcpy(out + copied, bounce_4k + head_skip, take);
        copied += take;
        cur_off += take;
      }
      if (ok) return true;
    }
  }

  return pread_exact(fallback_fd, dst, nbytes, file_offset);
}

void advise_random(const MmapRegion& region) {
  if (region.ptr && region.size > 0) {
    ::madvise(region.ptr, region.size, MADV_RANDOM);
  }
}

void advise_dontneed_file(const MmapRegion& region) {
  /* Unmap PTEs before POSIX_FADV_DONTNEED so Linux actually drops pages from the file page cache. */
  if (region.ptr && region.size > 0) {
    ::madvise(region.ptr, region.size, MADV_DONTNEED);
  }
#if defined(__linux__)
  const int pfd = to_posix_fd(region.fd);
  if (pfd >= 0 && region.size > 0) {
    ::posix_fadvise(pfd, 0, static_cast<off_t>(region.size), POSIX_FADV_DONTNEED);
  }
#endif
}

void* alloc_hugepages_2mb(size_t bytes) {
  if (bytes == 0) return nullptr;
  constexpr size_t kAlign = 2ULL * 1024 * 1024;
  if (bytes > std::numeric_limits<size_t>::max() - kAlign) return nullptr;
  const size_t aligned = (bytes + kAlign - 1) & ~(kAlign - 1);

  void* p = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return nullptr;

  /* Guarantee 2MB virtual-address alignment so Linux THP backs every page even under VMA fragmentation. */
  if ((reinterpret_cast<uintptr_t>(p) & (kAlign - 1)) != 0) {
    ::munmap(p, aligned);
    if (aligned > std::numeric_limits<size_t>::max() - kAlign) return nullptr;
    const size_t over_size = aligned + kAlign;
    void* raw = ::mmap(nullptr, over_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_addr = (raw_addr + kAlign - 1) & ~(kAlign - 1);
    const size_t lead = static_cast<size_t>(aligned_addr - raw_addr);
    const size_t trail = over_size - lead - aligned;
    if (lead > 0) {
      ::munmap(raw, lead);
    }
    if (trail > 0) {
      ::munmap(reinterpret_cast<void*>(aligned_addr + aligned), trail);
    }
    p = reinterpret_cast<void*>(aligned_addr);
  }

#if defined(__linux__) && defined(MADV_HUGEPAGE)
  ::madvise(p, aligned, MADV_HUGEPAGE);
#endif
  /* Touch every 2MB page to trigger physical THP allocation before cudaHostRegister. */
  auto* b = static_cast<uint8_t*>(p);
  for (size_t off = 0; off < aligned; off += kAlign) {
    b[off] = 0;
  }
  return p;
}

void free_hugepages_2mb(void* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return;
  constexpr size_t kAlign = 2ULL * 1024 * 1024;
  size_t aligned = (bytes + kAlign - 1) & ~(kAlign - 1);
  ::munmap(ptr, aligned);
}

bool get_current_thread_affinity(std::vector<uint32_t>& out_os_cores) {
  out_os_cores.clear();
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (::pthread_getaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set) != 0) {
    return false;
  }
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (CPU_ISSET(c, &set)) {
      out_os_cores.push_back(static_cast<uint32_t>(c));
    }
  }
  return !out_os_cores.empty();
#else
  return false;
#endif
}

bool set_current_thread_affinity(const std::vector<uint32_t>& os_cores) {
#if defined(__linux__)
  if (os_cores.empty()) {
    return false;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  for (uint32_t c : os_cores) {
    if (c >= static_cast<uint32_t>(CPU_SETSIZE)) {
      return false;
    }
    CPU_SET(c, &set);
  }
  return ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set) == 0;
#else
  (void)os_cores;
  return false;
#endif
}

bool pin_current_thread_to_core(uint32_t os_core_id) {
#if defined(__linux__)
  if (os_core_id >= static_cast<uint32_t>(CPU_SETSIZE)) {
    return false;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(os_core_id, &set);
  return ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &set) == 0;
#else
  (void)os_core_id;
  return false;
#endif
}

std::vector<uint32_t> detect_physical_core_ids() {
  std::vector<uint32_t> phys;
#if defined(__linux__)
  long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  if (ncpu <= 0) ncpu = 1;
  std::set<uint32_t> seen_primary;
  for (long c = 0; c < ncpu; ++c) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", c);
    FILE* f = std::fopen(path, "r");
    if (!f) {
      if (seen_primary.insert(static_cast<uint32_t>(c)).second) {
        phys.push_back(static_cast<uint32_t>(c));
      }
      continue;
    }
    unsigned first_cpu = static_cast<unsigned>(c);
    if (std::fscanf(f, "%u", &first_cpu) == 1) {
      if (seen_primary.insert(first_cpu).second) {
        phys.push_back(first_cpu);
      }
    }
    std::fclose(f);
  }
#elif defined(__APPLE__)
  uint32_t nphys = 0;
  size_t len = sizeof(nphys);
  if (::sysctlbyname("hw.physicalcpu", &nphys, &len, nullptr, 0) == 0 && nphys > 0) {
    for (uint32_t i = 0; i < nphys; ++i) phys.push_back(i);
  }
#endif
  if (phys.empty()) {
    for (uint32_t i = 0; i < 16; ++i) phys.push_back(i);
  }
  return phys;
}

void futex_wait_u64_timeout(std::atomic<uint64_t>* addr, uint64_t expected, uint32_t timeout_us) {
#if defined(__linux__)
  auto* lo32 = reinterpret_cast<uint32_t*>(addr);
  struct timespec ts{};
  ts.tv_sec = timeout_us / 1000000U;
  ts.tv_nsec = (timeout_us % 1000000U) * 1000U;
  ::syscall(SYS_futex, lo32, FUTEX_WAIT_PRIVATE, static_cast<uint32_t>(expected), &ts, nullptr, 0);
#else
  (void)addr;
  (void)expected;
  std::this_thread::sleep_for(std::chrono::microseconds(std::min<uint32_t>(timeout_us, 500)));
#endif
}

void futex_wake_all(std::atomic<uint64_t>* addr) {
#if defined(__linux__)
  auto* lo32 = reinterpret_cast<uint32_t*>(addr);
  ::syscall(SYS_futex, lo32, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#else
  (void)addr;
#endif
}

bool has_native_futex() {
#if defined(__linux__)
  return true;
#else
  return false;
#endif
}

void futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected) {
#if defined(__linux__)
  static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) &&
                    alignof(std::atomic<uint32_t>) == alignof(uint32_t),
                "futex_wait_u32 requires standard-layout 32-bit atomic");
  auto* word = reinterpret_cast<uint32_t*>(addr);
  ::syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
#else
  (void)addr;
  (void)expected;
#endif
}

void futex_wake_n(std::atomic<uint32_t>* addr, uint32_t count) {
#if defined(__linux__)
  static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) &&
                    alignof(std::atomic<uint32_t>) == alignof(uint32_t),
                "futex_wake_n requires standard-layout 32-bit atomic");
  if (count == 0u) return;
  auto* word = reinterpret_cast<uint32_t*>(addr);
  const int32_t n = static_cast<int32_t>(std::min<uint32_t>(count, static_cast<uint32_t>(INT32_MAX)));
  ::syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0);
#else
  (void)addr;
  (void)count;
#endif
}

uint64_t monotonic_ns() {
  using Clock = std::chrono::steady_clock;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

uint64_t current_pid() {
  return static_cast<uint64_t>(::getpid());
}

std::string temp_dir() {
  if (const char* env = std::getenv("TMPDIR"); env && env[0] != '\0') {
    std::string d(env);
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    return d;
  }
  return "/tmp";
}

size_t probe_anon_hugepages_bytes() {
#if defined(__linux__)
  FILE* f = std::fopen("/proc/self/smaps_rollup", "r");
  if (!f) return 0;
  char line[256];
  size_t kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, "AnonHugePages:", 14) == 0) {
      std::sscanf(line + 14, "%zu", &kb);
      break;
    }
  }
  std::fclose(f);
  return kb * 1024ULL;
#else
  return 0;
#endif
}

uint64_t probe_total_host_ram_bytes() {
#if defined(__linux__)
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (f) {
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
      if (std::strncmp(line, "MemTotal:", 9) == 0) {
        if (std::sscanf(line + 9, "%llu", reinterpret_cast<unsigned long long*>(&kb)) == 1) {
          std::fclose(f);
          return kb * 1024ULL;
        }
      }
    }
    std::fclose(f);
  }
#elif defined(__APPLE__)
  uint64_t mem_bytes = 0;
  size_t len = sizeof(mem_bytes);
  if (::sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && mem_bytes > 0) {
    return mem_bytes;
  }
#endif
  long pages = ::sysconf(_SC_PHYS_PAGES);
  long page_sz = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_sz > 0) {
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
  }
  return 64ULL * 1024 * 1024 * 1024;
}

}  // namespace loom::pal
