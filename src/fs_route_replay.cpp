/*
 * Route Replay Meter implementation for the Android Stock Proof Wedge.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Architectural invariants:
 *   - NEVER includes <linux/io_uring.h> and NEVER calls io_uring_setup.
 *   - Uses strictly bounded 64-bit pread / preadv via persistent pthread pool.
 *   - Optional POSIX_FADV_DONTNEED only on consumed full page-aligned extents.
 *   - Strict drain-before-reuse verification (drain_violations == 0).
 *   - Zero external runtime dependencies (built-in FIPS 180-4 SHA-256).
 */
#include "fs_route_replay.h"
#include "fs_internal.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

static_assert(sizeof(off_t) >= 8, "fs_route_replay requires 64-bit off_t");

namespace {

/* =========================================================================
 * Built-in FIPS 180-4 SHA-256
 * ========================================================================= */

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32u - n));
}

void sha256_transform(fs_sha256_ctx_t* ctx, const uint8_t block[64]) {
  uint32_t w[64];
  for (uint32_t i = 0; i < 16u; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24u) |
           (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
           (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
           (static_cast<uint32_t>(block[i * 4u + 3u]));
  }
  for (uint32_t i = 16u; i < 64u; ++i) {
    const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
    const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
    w[i]              = w[i - 16u] + s0 + w[i - 7u] + s1;
  }

  uint32_t a = ctx->state[0];
  uint32_t b = ctx->state[1];
  uint32_t c = ctx->state[2];
  uint32_t d = ctx->state[3];
  uint32_t e = ctx->state[4];
  uint32_t f = ctx->state[5];
  uint32_t g = ctx->state[6];
  uint32_t h = ctx->state[7];

  for (uint32_t i = 0; i < 64u; ++i) {
    const uint32_t s1    = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
    const uint32_t ch    = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
    const uint32_t s0    = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
    const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  ctx->state[0] += a;
  ctx->state[1] += b;
  ctx->state[2] += c;
  ctx->state[3] += d;
  ctx->state[4] += e;
  ctx->state[5] += f;
  ctx->state[6] += g;
  ctx->state[7] += h;
}

/* =========================================================================
 * Bounded 64-bit pread / preadv & Page-Aligned POSIX_FADV_DONTNEED
 * ========================================================================= */

fs_status_t pread_exact_64(int fd, void* dst, size_t count, uint64_t offset) {
  auto*  p    = static_cast<uint8_t*>(dst);
  size_t done = 0u;
  while (done < count) {
    const uint64_t cur_off = offset + done;
    ssize_t        rc      = pread(fd, p + done, count - done, static_cast<off_t>(cur_off));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) {
      return FS_ERR_IO;
    }
    done += static_cast<size_t>(rc);
  }
  return FS_OK;
}

fs_status_t preadv_exact_64(int fd, void* dst, size_t count, uint64_t offset) {
  if (count == 0u) return FS_OK;

  /* Partition the contiguous buffer into up to 4 scatter segments to exercise preadv(). */
  struct iovec iov[4];
  int          iovcnt = 1;
  auto*        base   = static_cast<uint8_t*>(dst);

  if (count >= 16384u) {
    const size_t q = (count / 4u) & ~static_cast<size_t>(4095u);
    if (q > 0u && q * 3u < count) {
      iov[0].iov_base = base;
      iov[0].iov_len  = q;
      iov[1].iov_base = base + q;
      iov[1].iov_len  = q;
      iov[2].iov_base = base + 2u * q;
      iov[2].iov_len  = q;
      iov[3].iov_base = base + 3u * q;
      iov[3].iov_len  = count - 3u * q;
      iovcnt          = 4;
    } else {
      iov[0].iov_base = base;
      iov[0].iov_len  = count;
      iovcnt          = 1;
    }
  } else if (count >= 4096u) {
    const size_t half = count / 2u;
    iov[0].iov_base   = base;
    iov[0].iov_len    = half;
    iov[1].iov_base   = base + half;
    iov[1].iov_len    = count - half;
    iovcnt            = 2;
  } else {
    iov[0].iov_base = base;
    iov[0].iov_len  = count;
    iovcnt          = 1;
  }

  int      idx     = 0;
  uint64_t cur_off = offset;
  while (idx < iovcnt) {
    ssize_t rc = preadv(fd, &iov[idx], iovcnt - idx, static_cast<off_t>(cur_off));
    if (rc < 0) {
      if (errno == EINTR) continue;
      return FS_ERR_IO;
    }
    if (rc == 0) {
      return FS_ERR_IO;
    }
    size_t adv = static_cast<size_t>(rc);
    cur_off += static_cast<uint64_t>(adv);
    while (idx < iovcnt && adv > 0u) {
      if (adv >= iov[idx].iov_len) {
        adv -= iov[idx].iov_len;
        ++idx;
      } else {
        iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + adv;
        iov[idx].iov_len -= adv;
        adv = 0u;
      }
    }
  }
  return FS_OK;
}

bool apply_fadvise_dontneed(int fd, uint64_t offset, uint64_t len) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  long           ps        = sysconf(_SC_PAGESIZE);
  const uint64_t page_size = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
  const uint64_t mask      = page_size - 1ULL;
  if (offset > std::numeric_limits<uint64_t>::max() - mask) {
    return false;
  }
  const uint64_t start = (offset + mask) & ~mask;
  const uint64_t end   = (offset + len) & ~mask;
  if (end <= start) {
    return false;
  }
  const int rc = posix_fadvise(fd, static_cast<off_t>(start),
                               static_cast<off_t>(end - start), POSIX_FADV_DONTNEED);
  return rc == 0;
#else
  (void)fd;
  (void)offset;
  (void)len;
  return false;
#endif
}

/* =========================================================================
 * Deterministic Helpers (PRNG, Checksum, Percentiles, Run ID, Timestamp)
 * ========================================================================= */

uint64_t xorshift64(uint64_t* state) {
  uint64_t x = *state;
  if (x == 0u) x = 0x9E3779B97F4A7C15ULL;
  x ^= x << 13u;
  x ^= x >> 7u;
  x ^= x << 17u;
  *state = x;
  return x;
}

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

/* Touches every 4 KiB page + head/tail of expert blob for deterministic verification. */
uint64_t checksum_expert_blob(const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t    h = 14695981039346656037ULL;
  if (len == 0u) return h;

  const size_t head = std::min<size_t>(len, 64u);
  for (size_t i = 0; i < head; ++i) {
    h = fnv1a_mix_u64(h, p[i]);
  }
  for (size_t off = 4096u; off < len; off += 4096u) {
    h = fnv1a_mix_u64(h, p[off]);
    if (off + 7u < len) {
      h = fnv1a_mix_u64(h, p[off + 7u]);
    }
  }
  const size_t tail_start = (len > 64u) ? (len - 64u) : 0u;
  for (size_t i = tail_start; i < len; ++i) {
    h = fnv1a_mix_u64(h, p[i]);
  }
  return h;
}

struct PercentileSummary {
  uint64_t samples = 0u;
  double   p50     = 0.0;
  double   p95     = 0.0;
  double   p99     = 0.0;
  double   max_v   = 0.0;
  double   mean    = 0.0;
};

PercentileSummary compute_percentiles(std::vector<uint64_t> vals) {
  PercentileSummary out;
  if (vals.empty()) {
    return out;
  }
  std::sort(vals.begin(), vals.end());
  const size_t n = vals.size();
  out.samples    = static_cast<uint64_t>(n);

  auto pick = [&](double pct) -> double {
    const double rank = std::ceil((pct / 100.0) * static_cast<double>(n));
    size_t       idx  = (rank <= 1.0) ? 0u : static_cast<size_t>(rank - 1.0);
    if (idx >= n) idx = n - 1u;
    return static_cast<double>(vals[idx]);
  };

  double sum = 0.0;
  for (uint64_t v : vals) {
    sum += static_cast<double>(v);
  }

  out.p50   = pick(50.0);
  out.p95   = pick(95.0);
  out.p99   = pick(99.0);
  out.max_v = static_cast<double>(vals.back());
  out.mean  = sum / static_cast<double>(n);
  return out;
}

std::atomic<uint64_t> g_run_seq{1u};

void format_timestamp_utc(char out_buf[FS_TIMESTAMP_MAX]) {
  std::time_t now = std::time(nullptr);
  struct tm   utc;
  std::memset(&utc, 0, sizeof(utc));
  gmtime_r(&now, &utc);
  if (std::strftime(out_buf, FS_TIMESTAMP_MAX, "%Y-%m-%dT%H:%M:%SZ", &utc) == 0) {
    const char* fallback = "1970-01-01T00:00:00Z";
    std::memcpy(out_buf, fallback, std::strlen(fallback) + 1);
  }
}

void generate_run_id(const char* prefix,
                     const char* fspack_hex,
                     const char* trace_hex,
                     char        out_id[FS_RUN_ID_MAX]) {
  const uint64_t seq = g_run_seq.fetch_add(1u, std::memory_order_relaxed);
  const uint64_t us  = fs_now_us();
  const unsigned pid = static_cast<unsigned>(getpid());

  fs_sha256_ctx_t ctx;
  fs_sha256_init(&ctx);
  fs_sha256_update(&ctx, &us, sizeof(us));
  fs_sha256_update(&ctx, &pid, sizeof(pid));
  fs_sha256_update(&ctx, &seq, sizeof(seq));
  if (fspack_hex) fs_sha256_update(&ctx, fspack_hex, std::strlen(fspack_hex));
  if (trace_hex) fs_sha256_update(&ctx, trace_hex, std::strlen(trace_hex));
  uint8_t digest[FS_SHA256_DIGEST_SIZE];
  char    hex[FS_SHA256_HEX_SIZE];
  fs_sha256_final(&ctx, digest);
  fs_sha256_hex(digest, hex);

  std::snprintf(out_id, FS_RUN_ID_MAX, "%s-%llu-%u-%llu-%.8s",
                prefix ? prefix : "rr",
                static_cast<unsigned long long>(std::time(nullptr)),
                pid,
                static_cast<unsigned long long>(seq),
                hex);
}

/* =========================================================================
 * Bounded Persistent Pthread Reader Pool (Zero io_uring, Strict Drain)
 * ========================================================================= */

struct ReplayReadJob {
  int               fd         = -1;
  void*             dst        = nullptr;
  uint64_t          offset     = 0u;
  uint64_t          byte_size  = 0u;
  fs_replay_io_op_t io_op      = FS_REPLAY_IO_PREAD;
  fs_status_t       status     = FS_OK;
  uint64_t          stall_us   = 0u;
};

class BoundedReaderPool {
 public:
  explicit BoundedReaderPool(uint32_t num_threads)
      : num_threads_(num_threads == 0u ? 1u : (num_threads > 16u ? 16u : num_threads)) {
    if (num_threads_ > 1u) {
      workers_.reserve(num_threads_);
      for (uint32_t i = 0; i < num_threads_; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
      }
    }
  }

  ~BoundedReaderPool() { shutdown(); }

  BoundedReaderPool(const BoundedReaderPool&)            = delete;
  BoundedReaderPool& operator=(const BoundedReaderPool&) = delete;

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
  }

  /* Dispatches a batch of jobs and strictly drains ALL in-flight reads before returning. */
  fs_status_t run_batch_and_drain(ReplayReadJob* jobs, size_t count) {
    if (count == 0u) return FS_OK;
    if (!jobs) return FS_ERR_INVALID_ARG;

    if (num_threads_ <= 1u || count == 1u) {
      fs_status_t first_err = FS_OK;
      for (size_t i = 0; i < count; ++i) {
        execute_job(&jobs[i]);
        if (jobs[i].status != FS_OK && first_err == FS_OK) {
          first_err = jobs[i].status;
        }
      }
      return first_err;
    }

    {
      std::unique_lock<std::mutex> lk(mu_);
      for (size_t i = 0; i < count; ++i) {
        queue_.push_back(&jobs[i]);
      }
      pending_ += count;
    }
    cv_work_.notify_all();

    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [this]() { return pending_ == 0u; });
    }

    fs_status_t first_err = FS_OK;
    for (size_t i = 0; i < count; ++i) {
      if (jobs[i].status != FS_OK && first_err == FS_OK) {
        first_err = jobs[i].status;
      }
    }
    return first_err;
  }

  uint32_t thread_count() const { return num_threads_; }

 private:
  static void execute_job(ReplayReadJob* j) {
    const uint64_t t0 = fs_now_us();
    if (j->io_op == FS_REPLAY_IO_PREADV) {
      j->status = preadv_exact_64(j->fd, j->dst, static_cast<size_t>(j->byte_size), j->offset);
    } else {
      j->status = pread_exact_64(j->fd, j->dst, static_cast<size_t>(j->byte_size), j->offset);
    }
    const uint64_t t1 = fs_now_us();
    j->stall_us       = (t1 >= t0) ? (t1 - t0) : 0u;
  }

  void worker_loop() {
    for (;;) {
      ReplayReadJob* job = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) {
          return;
        }
        job = queue_.front();
        queue_.pop_front();
      }
      execute_job(job);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (pending_ > 0u) --pending_;
        if (pending_ == 0u) {
          cv_done_.notify_all();
        }
      }
    }
  }

  uint32_t                   num_threads_ = 1u;
  std::mutex                 mu_;
  std::condition_variable    cv_work_;
  std::condition_variable    cv_done_;
  std::deque<ReplayReadJob*> queue_;
  size_t                     pending_     = 0u;
  bool                       stop_        = false;
  std::vector<std::thread>   workers_;
};

struct ReplaySlot {
  void*    ptr              = nullptr;
  int32_t  expert_id        = -1;
  uint64_t last_use_clock   = 0u;
  uint64_t generation       = 1u;
  uint32_t active_consumers = 0u;
  int      io_in_flight     = 0;
};

/* =========================================================================
 * Trace Parsing Helpers
 * ========================================================================= */

bool parse_u32_token(const char* s, size_t len, uint32_t* out) {
  if (len == 0u) return false;
  uint64_t v = 0u;
  for (size_t i = 0; i < len; ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
    v = v * 10u + static_cast<uint64_t>(s[i] - '0');
    if (v > std::numeric_limits<uint32_t>::max()) return false;
  }
  *out = static_cast<uint32_t>(v);
  return true;
}

std::string trim_line(const std::string& s) {
  size_t b = 0u;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
  return s.substr(b, e - b);
}

bool parse_jsonl_experts(const std::string& line, std::vector<uint32_t>* out_ids) {
  out_ids->clear();
  size_t lb = std::string::npos;
  if (line[0] == '[') {
    lb = 0u;
  } else {
    size_t key = line.find("\"experts\"");
    if (key == std::string::npos) key = line.find("\"expert_ids\"");
    if (key == std::string::npos) return false;
    lb = line.find('[', key);
  }
  if (lb == std::string::npos) return false;
  size_t rb = line.find(']', lb);
  if (rb == std::string::npos || rb <= lb + 1u) return false;

  size_t i = lb + 1u;
  while (i < rb) {
    while (i < rb && (std::isspace(static_cast<unsigned char>(line[i])) || line[i] == ',')) ++i;
    if (i >= rb) break;
    size_t start = i;
    while (i < rb && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
    uint32_t val = 0u;
    if (!parse_u32_token(line.data() + start, i - start, &val)) return false;
    out_ids->push_back(val);
    while (i < rb && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i < rb && line[i] != ',') return false;
  }
  return !out_ids->empty();
}

bool parse_csv_line(const std::string& line, bool drop_first_col, std::vector<uint32_t>* out_ids) {
  out_ids->clear();
  std::vector<uint32_t> cols;
  size_t                i = 0u;
  while (i < line.size()) {
    size_t comma = line.find(',', i);
    if (comma == std::string::npos) comma = line.size();
    std::string tok = trim_line(line.substr(i, comma - i));
    uint32_t    val = 0u;
    if (!parse_u32_token(tok.data(), tok.size(), &val)) return false;
    cols.push_back(val);
    i = (comma < line.size()) ? (comma + 1u) : line.size();
  }
  const size_t start = drop_first_col ? 1u : 0u;
  if (cols.size() <= start) return false;
  out_ids->assign(cols.begin() + static_cast<std::ptrdiff_t>(start), cols.end());
  return !out_ids->empty();
}

bool parse_space_line(const std::string& line, std::vector<uint32_t>* out_ids) {
  out_ids->clear();
  std::vector<uint32_t> cols;
  size_t                i = 0u;
  while (i < line.size()) {
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size()) break;
    size_t start = i;
    while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    uint32_t val = 0u;
    if (!parse_u32_token(line.data() + start, i - start, &val)) return false;
    cols.push_back(val);
  }
  /* Format: "<token_idx> <e0> <e1> ..." */
  if (cols.size() < 2u) return false;
  out_ids->assign(cols.begin() + 1, cols.end());
  return !out_ids->empty();
}

bool iequals(const char* a, const char* b) {
  if (!a || !b) return false;
  while (*a && *b) {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

} /* namespace */

/* =========================================================================
 * Stateful Replay Session Structure
 * ========================================================================= */

struct fs_replay_session {
  int                      fd                  = -1;
  uint64_t                 base_offset         = 0u;
  uint64_t                 byte_length         = 0u;
  fs_fspack_header_t       hdr;
  fs_route_replay_config_t cfg;
  char                     fspack_sha256[FS_SHA256_HEX_SIZE];

  BoundedReaderPool*       pool                = nullptr;
  std::vector<ReplaySlot>  slots;
  std::vector<uint64_t>    expert_freq;
  uint64_t                 use_clock           = 0u;

  uint64_t                 start_us            = 0u;
  uint64_t                 tokens_replayed     = 0u;
  uint64_t                 total_requests      = 0u;
  uint64_t                 cache_hits          = 0u;
  uint64_t                 cache_misses        = 0u;
  uint64_t                 useful_miss_bytes   = 0u;
  uint64_t                 io_ops              = 0u;
  uint64_t                 drain_violations    = 0u;
  uint64_t                 payload_checksum    = 14695981039346656037ULL;
  int                      fadvise_applied     = 0;

  std::vector<uint64_t>    miss_stalls_us;
  std::vector<uint64_t>    token_stalls_us;
};

namespace {

int find_slot_for_expert(const fs_replay_session_t* s, uint32_t expert_id) {
  for (size_t i = 0; i < s->slots.size(); ++i) {
    if (!s->slots[i].io_in_flight && s->slots[i].expert_id == static_cast<int32_t>(expert_id)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

int select_lfu_victim(const fs_replay_session_t* s) {
  int      best_slot = -1;
  uint64_t best_freq = UINT64_MAX;
  uint64_t best_lru  = UINT64_MAX;
  for (size_t i = 0; i < s->slots.size(); ++i) {
    const ReplaySlot& sl = s->slots[i];
    if (sl.io_in_flight || sl.active_consumers > 0u) {
      continue;
    }
    if (sl.expert_id < 0) {
      return static_cast<int>(i);
    }
    const uint64_t freq = s->expert_freq[static_cast<size_t>(sl.expert_id)];
    if (best_slot < 0 || freq < best_freq ||
        (freq == best_freq && sl.last_use_clock < best_lru)) {
      best_slot = static_cast<int>(i);
      best_freq = freq;
      best_lru  = sl.last_use_clock;
    }
  }
  return best_slot;
}

uint64_t expert_abs_offset(const fs_replay_session_t* s, uint32_t expert_id) {
  return s->base_offset + s->hdr.data_offset +
         static_cast<uint64_t>(expert_id) * s->hdr.expert_stride;
}

} /* namespace */

extern "C" {

/* =========================================================================
 * SHA-256 Public C11 API
 * ========================================================================= */

void fs_sha256_init(fs_sha256_ctx_t* ctx) {
  if (!ctx) return;
  ctx->state[0] = 0x6a09e667u;
  ctx->state[1] = 0xbb67ae85u;
  ctx->state[2] = 0x3c6ef372u;
  ctx->state[3] = 0xa54ff53au;
  ctx->state[4] = 0x510e527fu;
  ctx->state[5] = 0x9b05688cu;
  ctx->state[6] = 0x1f83d9abu;
  ctx->state[7] = 0x5be0cd19u;
  ctx->bitcount = 0u;
  ctx->buf_len  = 0u;
  std::memset(ctx->buffer, 0, sizeof(ctx->buffer));
}

void fs_sha256_update(fs_sha256_ctx_t* ctx, const void* data, size_t len) {
  if (!ctx || (!data && len > 0u)) return;
  const auto* p = static_cast<const uint8_t*>(data);
  ctx->bitcount += static_cast<uint64_t>(len) * 8ULL;

  size_t off = 0u;
  if (ctx->buf_len > 0u) {
    const size_t take = std::min<size_t>(64u - ctx->buf_len, len);
    std::memcpy(ctx->buffer + ctx->buf_len, p, take);
    ctx->buf_len += static_cast<uint32_t>(take);
    off += take;
    if (ctx->buf_len == 64u) {
      sha256_transform(ctx, ctx->buffer);
      ctx->buf_len = 0u;
    }
  }
  while (off + 64u <= len) {
    sha256_transform(ctx, p + off);
    off += 64u;
  }
  if (off < len) {
    const size_t rem = len - off;
    std::memcpy(ctx->buffer, p + off, rem);
    ctx->buf_len = static_cast<uint32_t>(rem);
  }
}

void fs_sha256_final(fs_sha256_ctx_t* ctx, uint8_t out_digest[FS_SHA256_DIGEST_SIZE]) {
  if (!ctx || !out_digest) return;

  uint8_t pad[64];
  std::memset(pad, 0, sizeof(pad));
  pad[0] = 0x80u;

  const uint32_t rem     = ctx->buf_len;
  const size_t   pad_len = (rem < 56u) ? (56u - rem) : (120u - rem);
  const uint64_t bits    = ctx->bitcount;

  /* Preserve original bitcount by writing padding directly. */
  if (rem < 56u) {
    std::memcpy(ctx->buffer + rem, pad, pad_len);
  } else {
    const size_t first = 64u - rem;
    std::memcpy(ctx->buffer + rem, pad, first);
    sha256_transform(ctx, ctx->buffer);
    std::memset(ctx->buffer, 0, 56u);
  }

  for (int i = 0; i < 8; ++i) {
    ctx->buffer[56 + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
  }
  sha256_transform(ctx, ctx->buffer);

  for (uint32_t i = 0; i < 8u; ++i) {
    out_digest[i * 4u + 0u] = static_cast<uint8_t>((ctx->state[i] >> 24u) & 0xFFu);
    out_digest[i * 4u + 1u] = static_cast<uint8_t>((ctx->state[i] >> 16u) & 0xFFu);
    out_digest[i * 4u + 2u] = static_cast<uint8_t>((ctx->state[i] >> 8u) & 0xFFu);
    out_digest[i * 4u + 3u] = static_cast<uint8_t>(ctx->state[i] & 0xFFu);
  }
}

void fs_sha256_hex(const uint8_t digest[FS_SHA256_DIGEST_SIZE],
                   char          out_hex[FS_SHA256_HEX_SIZE]) {
  static const char kHex[] = "0123456789abcdef";
  if (!digest || !out_hex) return;
  for (uint32_t i = 0; i < FS_SHA256_DIGEST_SIZE; ++i) {
    out_hex[i * 2u + 0u] = kHex[(digest[i] >> 4u) & 0xFu];
    out_hex[i * 2u + 1u] = kHex[digest[i] & 0xFu];
  }
  out_hex[64] = '\0';
}

fs_status_t fs_sha256_fd_region(int      fd,
                                uint64_t offset,
                                uint64_t length,
                                char     out_hex[FS_SHA256_HEX_SIZE]) {
  if (fd < 0 || !out_hex) {
    return FS_ERR_INVALID_ARG;
  }
  fs_sha256_ctx_t      ctx;
  fs_sha256_init(&ctx);
  std::vector<uint8_t> buf(65536u);
  uint64_t             done = 0u;
  while (done < length) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf.size(), length - done));
    const fs_status_t rc = pread_exact_64(fd, buf.data(), chunk, offset + done);
    if (rc != FS_OK) {
      return rc;
    }
    fs_sha256_update(&ctx, buf.data(), chunk);
    done += chunk;
  }
  uint8_t digest[FS_SHA256_DIGEST_SIZE];
  fs_sha256_final(&ctx, digest);
  fs_sha256_hex(digest, out_hex);
  return FS_OK;
}

fs_status_t fs_sha256_file(const char* path, char out_hex[FS_SHA256_HEX_SIZE]) {
  if (!path || !out_hex) return FS_ERR_INVALID_ARG;
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return FS_ERR_IO;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0) {
    close(fd);
    return FS_ERR_IO;
  }
  const fs_status_t rc = fs_sha256_fd_region(fd, 0u, static_cast<uint64_t>(st.st_size), out_hex);
  close(fd);
  return rc;
}

/* =========================================================================
 * Enum Name & Parse Helpers
 * ========================================================================= */

const char* fs_exec_lane_name(fs_exec_lane_t lane) {
  switch (lane) {
    case FS_LANE_ADB_SHELL: return "adb_shell";
    case FS_LANE_TERMUX_APP: return "termux_app";
    case FS_LANE_HOST_CLI:
    default: return "host_cli";
  }
}

const char* fs_storage_class_name(fs_storage_class_t storage_class) {
  switch (storage_class) {
    case FS_STORAGE_APP_PRIVATE: return "app_private";
    case FS_STORAGE_SAF_FD: return "saf_fd";
    case FS_STORAGE_HOST_PATH:
    default: return "host_path";
  }
}

const char* fs_cache_state_name(fs_cache_state_t cache_state) {
  switch (cache_state) {
    case FS_CACHE_WARM_REPEAT: return "warm_repeat";
    case FS_CACHE_FADVISE_DONTNEED: return "fadvise_dontneed";
    case FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY:
    default: return "first_pass_unknown_residency";
  }
}

const char* fs_replay_io_op_name(fs_replay_io_op_t io_op) {
  switch (io_op) {
    case FS_REPLAY_IO_PREADV: return "preadv";
    case FS_REPLAY_IO_PREAD:
    default: return "pread";
  }
}

int fs_exec_lane_parse(const char* str, fs_exec_lane_t* out_lane) {
  if (!str || !out_lane) return 0;
  if (iequals(str, "host_cli")) {
    *out_lane = FS_LANE_HOST_CLI;
    return 1;
  }
  if (iequals(str, "adb_shell")) {
    *out_lane = FS_LANE_ADB_SHELL;
    return 1;
  }
  if (iequals(str, "termux_app")) {
    *out_lane = FS_LANE_TERMUX_APP;
    return 1;
  }
  return 0;
}

int fs_storage_class_parse(const char* str, fs_storage_class_t* out_storage_class) {
  if (!str || !out_storage_class) return 0;
  if (iequals(str, "host_path")) {
    *out_storage_class = FS_STORAGE_HOST_PATH;
    return 1;
  }
  if (iequals(str, "app_private")) {
    *out_storage_class = FS_STORAGE_APP_PRIVATE;
    return 1;
  }
  if (iequals(str, "saf_fd")) {
    *out_storage_class = FS_STORAGE_SAF_FD;
    return 1;
  }
  return 0;
}

int fs_cache_state_parse(const char* str, fs_cache_state_t* out_cache_state) {
  if (!str || !out_cache_state) return 0;
  if (iequals(str, "first_pass_unknown_residency")) {
    *out_cache_state = FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY;
    return 1;
  }
  if (iequals(str, "warm_repeat")) {
    *out_cache_state = FS_CACHE_WARM_REPEAT;
    return 1;
  }
  if (iequals(str, "fadvise_dontneed")) {
    *out_cache_state = FS_CACHE_FADVISE_DONTNEED;
    return 1;
  }
  return 0;
}

int fs_replay_io_op_parse(const char* str, fs_replay_io_op_t* out_io_op) {
  if (!str || !out_io_op) return 0;
  if (iequals(str, "pread")) {
    *out_io_op = FS_REPLAY_IO_PREAD;
    return 1;
  }
  if (iequals(str, "preadv")) {
    *out_io_op = FS_REPLAY_IO_PREADV;
    return 1;
  }
  return 0;
}

/* =========================================================================
 * Route Trace Loader, Generator & Saver
 * ========================================================================= */

fs_status_t fs_route_trace_load_file(const char* path, fs_route_trace_t* out_trace) {
  if (!path || !out_trace) return FS_ERR_INVALID_ARG;
  std::memset(out_trace, 0, sizeof(*out_trace));

  char file_hash[FS_SHA256_HEX_SIZE];
  const fs_status_t hrc = fs_sha256_file(path, file_hash);
  if (hrc != FS_OK) {
    return hrc;
  }

  FILE* fp = std::fopen(path, "rb");
  if (!fp) return FS_ERR_IO;

  std::vector<uint32_t> flat;
  uint32_t              top_k            = 0u;
  uint32_t              max_eid          = 0u;
  uint32_t              num_tokens       = 0u;
  bool                  csv_has_tok_col  = false;
  bool                  seen_any_line    = false;

  char        buf[4096];
  std::string accum;
  while (std::fgets(buf, sizeof(buf), fp) != nullptr) {
    accum += buf;
    if (!accum.empty() && accum.back() != '\n' && !std::feof(fp)) {
      continue;
    }
    const std::string line = trim_line(accum);
    accum.clear();
    if (line.empty() || line[0] == '#') {
      continue;
    }

    std::vector<uint32_t> ids;
    bool                  ok = false;
    if (line[0] == '{' || line[0] == '[') {
      ok = parse_jsonl_experts(line, &ids);
    } else if (line.find(',') != std::string::npos) {
      if (!seen_any_line && !std::isdigit(static_cast<unsigned char>(line[0]))) {
        /* CSV header row */
        std::string lower = line;
        for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lower.rfind("token", 0) == 0) {
          csv_has_tok_col = true;
        }
        seen_any_line = true;
        continue;
      }
      ok = parse_csv_line(line, csv_has_tok_col, &ids);
    } else {
      ok = parse_space_line(line, &ids);
    }
    seen_any_line = true;

    if (!ok || ids.empty() || ids.size() > FS_MOE_MAX_TOP_K) {
      std::fclose(fp);
      return FS_ERR_INVALID_ARG;
    }
    if (top_k == 0u) {
      top_k = static_cast<uint32_t>(ids.size());
    } else if (ids.size() != top_k) {
      std::fclose(fp);
      return FS_ERR_INVALID_ARG;
    }
    for (uint32_t eid : ids) {
      if (eid > max_eid) max_eid = eid;
      flat.push_back(eid);
    }
    ++num_tokens;
  }
  std::fclose(fp);

  if (num_tokens == 0u || top_k == 0u) {
    return FS_ERR_INVALID_ARG;
  }

  auto* arr = static_cast<uint32_t*>(std::malloc(flat.size() * sizeof(uint32_t)));
  if (!arr) return FS_ERR_NO_MEMORY;
  std::memcpy(arr, flat.data(), flat.size() * sizeof(uint32_t));

  out_trace->num_tokens    = num_tokens;
  out_trace->top_k         = top_k;
  out_trace->max_expert_id = max_eid;
  out_trace->expert_ids    = arr;
  std::memcpy(out_trace->sha256_hex, file_hash, FS_SHA256_HEX_SIZE);
  return FS_OK;
}

fs_status_t fs_route_trace_generate_synthetic(uint32_t          num_tokens,
                                              uint32_t          num_experts,
                                              uint32_t          top_k,
                                              uint64_t          seed,
                                              double            zipf_alpha,
                                              fs_route_trace_t* out_trace) {
  if (!out_trace || num_tokens == 0u || num_experts == 0u ||
      num_experts > FS_MOE_MAX_EXPERTS || top_k == 0u ||
      top_k > FS_MOE_MAX_TOP_K || top_k > num_experts) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_trace, 0, sizeof(*out_trace));

  const double        alpha = (zipf_alpha > 0.0) ? zipf_alpha : 1.15;
  std::vector<double> cdf(num_experts, 0.0);
  double              sum = 0.0;
  for (uint32_t i = 0; i < num_experts; ++i) {
    sum += 1.0 / std::pow(static_cast<double>(i + 1u), alpha);
    cdf[i] = sum;
  }
  for (double& v : cdf) v /= sum;

  const size_t total = static_cast<size_t>(num_tokens) * top_k;
  auto*        arr   = static_cast<uint32_t*>(std::malloc(total * sizeof(uint32_t)));
  if (!arr) return FS_ERR_NO_MEMORY;

  uint64_t        rng     = seed ? seed : 0x20261128A3B80ULL;
  uint32_t        max_eid = 0u;
  fs_sha256_ctx_t hctx;
  fs_sha256_init(&hctx);

  for (uint32_t t = 0; t < num_tokens; ++t) {
    uint32_t picked = 0u;
    while (picked < top_k) {
      const double u   = static_cast<double>(xorshift64(&rng) & 0xFFFFFFu) / 16777216.0;
      uint32_t     eid = static_cast<uint32_t>(
          std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
      if (eid >= num_experts) eid = num_experts - 1u;
      bool dup = false;
      for (uint32_t j = 0; j < picked; ++j) {
        if (arr[static_cast<size_t>(t) * top_k + j] == eid) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        arr[static_cast<size_t>(t) * top_k + picked++] = eid;
        if (eid > max_eid) max_eid = eid;
      }
    }
    /* Hash canonical "<token_idx> <e0> <e1> ...\n" text representation. */
    char line[512];
    int  pos = std::snprintf(line, sizeof(line), "%u", t);
    for (uint32_t j = 0; j < top_k && pos > 0 && static_cast<size_t>(pos) < sizeof(line) - 2u; ++j) {
      pos += std::snprintf(line + pos, sizeof(line) - static_cast<size_t>(pos), " %u",
                           arr[static_cast<size_t>(t) * top_k + j]);
    }
    if (pos > 0 && static_cast<size_t>(pos) < sizeof(line) - 1u) {
      line[pos++] = '\n';
      fs_sha256_update(&hctx, line, static_cast<size_t>(pos));
    }
  }

  uint8_t digest[FS_SHA256_DIGEST_SIZE];
  fs_sha256_final(&hctx, digest);
  fs_sha256_hex(digest, out_trace->sha256_hex);

  out_trace->num_tokens    = num_tokens;
  out_trace->top_k         = top_k;
  out_trace->max_expert_id = max_eid;
  out_trace->expert_ids    = arr;
  return FS_OK;
}

fs_status_t fs_route_trace_save_file(const char* path, const fs_route_trace_t* trace) {
  if (!path || !trace || !trace->expert_ids || trace->num_tokens == 0u || trace->top_k == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  FILE* fp = std::fopen(path, "wb");
  if (!fp) return FS_ERR_IO;
  for (uint32_t t = 0; t < trace->num_tokens; ++t) {
    if (std::fprintf(fp, "%u", t) < 0) {
      std::fclose(fp);
      return FS_ERR_IO;
    }
    for (uint32_t j = 0; j < trace->top_k; ++j) {
      if (std::fprintf(fp, " %u", trace->expert_ids[static_cast<size_t>(t) * trace->top_k + j]) < 0) {
        std::fclose(fp);
        return FS_ERR_IO;
      }
    }
    if (std::fputc('\n', fp) == EOF) {
      std::fclose(fp);
      return FS_ERR_IO;
    }
  }
  if (std::fclose(fp) != 0) {
    return FS_ERR_IO;
  }
  return FS_OK;
}

void fs_route_trace_free(fs_route_trace_t* trace) {
  if (!trace) return;
  if (trace->expert_ids) {
    std::free(trace->expert_ids);
    trace->expert_ids = nullptr;
  }
  trace->num_tokens    = 0u;
  trace->top_k         = 0u;
  trace->max_expert_id = 0u;
}

/* =========================================================================
 * Replay Session & One-Shot Replay Meter
 * ========================================================================= */

fs_route_replay_config_t fs_route_replay_config_default(void) {
  fs_route_replay_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size    = sizeof(cfg);
  cfg.slot_count     = FS_MOE_DEFAULT_SLOTS;
  cfg.io_threads     = 4u;
  cfg.io_op          = FS_REPLAY_IO_PREAD;
  cfg.lane           = FS_LANE_HOST_CLI;
  cfg.storage_class  = FS_STORAGE_HOST_PATH;
  cfg.cache_state    = FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY;
  cfg.verify_payload = 1;
  return cfg;
}

fs_status_t fs_replay_session_create(const fs_fspack_file_t*       pack,
                                     const fs_route_replay_config_t* cfg,
                                     fs_replay_session_t**           out_session) {
  if (!pack || !out_session) return FS_ERR_INVALID_ARG;
  *out_session = nullptr;

  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  const int                 pfd = fs_fspack_fd(pack);
  if (!hdr || pfd < 0) return FS_ERR_INVALID_ARG;

  fs_route_replay_config_t eff = cfg ? *cfg : fs_route_replay_config_default();
  if (eff.slot_count == 0u) eff.slot_count = FS_MOE_DEFAULT_SLOTS;
  if (eff.io_threads == 0u) eff.io_threads = 4u;
  if (eff.io_threads > 16u) eff.io_threads = 16u;

  const int dup_fd = fcntl(pfd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) return FS_ERR_IO;

  const uint64_t base_off = fs_fspack_base_offset(pack);
  const uint64_t byte_len = fs_fspack_byte_length(pack);

  char fspack_hash[FS_SHA256_HEX_SIZE];
  const fs_status_t hrc = fs_sha256_fd_region(dup_fd, base_off, hdr->total_file_bytes, fspack_hash);
  if (hrc != FS_OK) {
    close(dup_fd);
    return hrc;
  }

  auto* s        = new fs_replay_session();
  s->fd          = dup_fd;
  s->base_offset = base_off;
  s->byte_length = byte_len;
  s->hdr         = *hdr;
  s->cfg         = eff;
  std::memcpy(s->fspack_sha256, fspack_hash, FS_SHA256_HEX_SIZE);

  long         ps       = sysconf(_SC_PAGESIZE);
  const size_t page_sz  = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  const size_t align_sz = std::max<size_t>(16384u, page_sz);
  const size_t alloc_sz = fs_align_up(static_cast<size_t>(hdr->expert_stride), page_sz);

  s->slots.resize(eff.slot_count);
  s->expert_freq.assign(hdr->num_experts, 0u);
  for (uint32_t i = 0; i < eff.slot_count; ++i) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align_sz, alloc_sz) != 0 || !ptr) {
      fs_replay_session_destroy(s);
      return FS_ERR_NO_MEMORY;
    }
    std::memset(ptr, 0, alloc_sz);
    s->slots[i].ptr        = ptr;
    s->slots[i].expert_id  = -1;
    s->slots[i].generation = 1u;
  }

  s->pool     = new BoundedReaderPool(eff.io_threads);
  s->start_us = fs_now_us();

  *out_session = s;
  return FS_OK;
}

void fs_replay_session_destroy(fs_replay_session_t* s) {
  if (!s) return;
  if (s->pool) {
    s->pool->shutdown();
    delete s->pool;
    s->pool = nullptr;
  }
  for (auto& sl : s->slots) {
    if (sl.ptr) {
      std::free(sl.ptr);
      sl.ptr = nullptr;
    }
  }
  if (s->fd >= 0) {
    close(s->fd);
    s->fd = -1;
  }
  delete s;
}

fs_status_t fs_replay_session_step_token(fs_replay_session_t*    s,
                                         const uint32_t*         expert_ids,
                                         uint32_t                top_k,
                                         fs_route_replay_step_t* out_step) {
  if (!s || !expert_ids || top_k == 0u || top_k > FS_MOE_MAX_TOP_K) {
    return FS_ERR_INVALID_ARG;
  }

  /* Validate and deduplicate within this token while preserving request order. */
  uint32_t uniq_ids[FS_MOE_MAX_TOP_K];
  uint32_t uniq_count = 0u;
  for (uint32_t j = 0; j < top_k; ++j) {
    const uint32_t eid = expert_ids[j];
    if (eid >= s->hdr.num_experts) {
      return FS_ERR_INVALID_ARG;
    }
    bool dup = false;
    for (uint32_t u = 0; u < uniq_count; ++u) {
      if (uniq_ids[u] == eid) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      uniq_ids[uniq_count++] = eid;
    }
  }

  uint32_t              token_hits     = 0u;
  uint32_t              token_misses   = 0u;
  uint64_t              token_miss_b   = 0u;
  uint64_t              token_stall_us = 0u;
  uint64_t              token_cksum    = 14695981039346656037ULL;
  uint64_t              per_eid_cksum[FS_MOE_MAX_TOP_K];
  std::memset(per_eid_cksum, 0, sizeof(per_eid_cksum));

  std::vector<int>      hit_slots;
  std::vector<uint32_t> hit_u_idx;
  std::vector<uint32_t> miss_u_idx;
  hit_slots.reserve(uniq_count);
  hit_u_idx.reserve(uniq_count);
  miss_u_idx.reserve(uniq_count);

  /* Phase 1: Classify resident hits and pin consumer leases so misses cannot evict them. */
  for (uint32_t u = 0; u < uniq_count; ++u) {
    const uint32_t eid = uniq_ids[u];
    const int      sl  = find_slot_for_expert(s, eid);
    if (sl >= 0) {
      ReplaySlot& entry = s->slots[static_cast<size_t>(sl)];
      entry.active_consumers++;
      s->use_clock++;
      entry.last_use_clock = s->use_clock;
      s->expert_freq[eid]++;
      hit_slots.push_back(sl);
      hit_u_idx.push_back(u);
      token_hits++;
    } else {
      miss_u_idx.push_back(u);
      token_misses++;
    }
  }

  /* Consume hits & release hit consumer leases (strict drain before any slot reuse). */
  for (size_t i = 0; i < hit_slots.size(); ++i) {
    ReplaySlot& entry = s->slots[static_cast<size_t>(hit_slots[i])];
    if (s->cfg.verify_payload) {
      per_eid_cksum[hit_u_idx[i]] =
          checksum_expert_blob(entry.ptr, static_cast<size_t>(s->hdr.expert_stride));
    }
  }
  /* If slot_count < uniq_count, release hit leases before loading misses so slots are reusable. */
  const bool early_release_hits = (s->slots.size() < uniq_count);
  if (early_release_hits) {
    for (int sl : hit_slots) {
      if (s->slots[static_cast<size_t>(sl)].active_consumers > 0u) {
        s->slots[static_cast<size_t>(sl)].active_consumers--;
      }
    }
    hit_slots.clear();
  }

  /* Phase 2: Stream misses in bounded batches via persistent pthread reader pool. */
  size_t mpos = 0u;
  while (mpos < miss_u_idx.size()) {
    /* Count currently unpinned, non-in-flight slots available for this miss batch. */
    size_t free_slots = 0u;
    for (const auto& sl : s->slots) {
      if (!sl.io_in_flight && sl.active_consumers == 0u) ++free_slots;
    }
    if (free_slots == 0u) {
      /* Drain any remaining hit consumers first (should never happen unless slot_count == hit_count). */
      for (int sl : hit_slots) {
        if (s->slots[static_cast<size_t>(sl)].active_consumers > 0u) {
          s->slots[static_cast<size_t>(sl)].active_consumers--;
        }
      }
      hit_slots.clear();
      for (const auto& sl : s->slots) {
        if (!sl.io_in_flight && sl.active_consumers == 0u) ++free_slots;
      }
    }
    if (free_slots == 0u) {
      s->drain_violations++;
      return FS_ERR_BUSY;
    }

    const size_t batch_n = std::min<size_t>(miss_u_idx.size() - mpos, free_slots);
    std::vector<int>           victim_slots(batch_n, -1);
    std::vector<ReplayReadJob> jobs(batch_n);

    for (size_t b = 0; b < batch_n; ++b) {
      const uint32_t u   = miss_u_idx[mpos + b];
      const uint32_t eid = uniq_ids[u];
      const int      v   = select_lfu_victim(s);
      if (v < 0) {
        s->drain_violations++;
        return FS_ERR_BUSY;
      }
      ReplaySlot& sl = s->slots[static_cast<size_t>(v)];
      /* STRICT DRAIN-BEFORE-REUSE CHECK */
      if (sl.io_in_flight != 0 || sl.active_consumers != 0u) {
        s->drain_violations++;
      }
      sl.io_in_flight = 1;
      sl.expert_id    = -1;
      sl.generation++;

      victim_slots[b]     = v;
      jobs[b].fd          = s->fd;
      jobs[b].dst         = sl.ptr;
      jobs[b].offset      = expert_abs_offset(s, eid);
      jobs[b].byte_size   = s->hdr.expert_stride;
      jobs[b].io_op       = s->cfg.io_op;
      jobs[b].status      = FS_OK;
      jobs[b].stall_us    = 0u;
    }

    const uint64_t batch_t0 = fs_now_us();
    const fs_status_t io_rc = s->pool->run_batch_and_drain(jobs.data(), jobs.size());
    const uint64_t batch_t1 = fs_now_us();
    token_stall_us += (batch_t1 >= batch_t0) ? (batch_t1 - batch_t0) : 0u;

    /* All in-flight reads are strictly drained before touching any slot! */
    for (size_t b = 0; b < batch_n; ++b) {
      const uint32_t u   = miss_u_idx[mpos + b];
      const uint32_t eid = uniq_ids[u];
      ReplaySlot&    sl  = s->slots[static_cast<size_t>(victim_slots[b])];
      sl.io_in_flight    = 0;
      s->io_ops++;
      if (jobs[b].status == FS_OK) {
        s->use_clock++;
        sl.expert_id        = static_cast<int32_t>(eid);
        sl.last_use_clock   = s->use_clock;
        sl.active_consumers = 1u;
        s->expert_freq[eid]++;
        s->miss_stalls_us.push_back(jobs[b].stall_us);
        token_miss_b += s->hdr.expert_stride;

        if (s->cfg.verify_payload) {
          per_eid_cksum[u] =
              checksum_expert_blob(sl.ptr, static_cast<size_t>(s->hdr.expert_stride));
        }

        /* Drain consumer before releasing or fadvise. */
        sl.active_consumers--;
        if (s->cfg.cache_state == FS_CACHE_FADVISE_DONTNEED) {
          if (apply_fadvise_dontneed(s->fd, jobs[b].offset, jobs[b].byte_size)) {
            s->fadvise_applied = 1;
          }
        }
      } else {
        sl.expert_id = -1;
      }
    }

    if (io_rc != FS_OK) {
      for (int sl : hit_slots) {
        if (s->slots[static_cast<size_t>(sl)].active_consumers > 0u) {
          s->slots[static_cast<size_t>(sl)].active_consumers--;
        }
      }
      return io_rc;
    }

    mpos += batch_n;
  }

  /* Drain all remaining hit consumer leases before leaving token step. */
  for (int sl : hit_slots) {
    if (s->slots[static_cast<size_t>(sl)].active_consumers > 0u) {
      s->slots[static_cast<size_t>(sl)].active_consumers--;
    }
  }
  for (const auto& sl : s->slots) {
    if (sl.io_in_flight != 0 || sl.active_consumers != 0u) {
      s->drain_violations++;
    }
  }

  /* Deterministic token checksum folded in canonical expert_ids order. */
  for (uint32_t u = 0; u < uniq_count; ++u) {
    token_cksum = fnv1a_mix_u64(token_cksum, uniq_ids[u]);
    token_cksum = fnv1a_mix_u64(token_cksum, per_eid_cksum[u]);
  }
  s->payload_checksum = fnv1a_mix_u64(s->payload_checksum, token_cksum);

  s->tokens_replayed++;
  s->total_requests += uniq_count;
  s->cache_hits += token_hits;
  s->cache_misses += token_misses;
  s->useful_miss_bytes += token_miss_b;
  s->token_stalls_us.push_back(token_stall_us);

  if (out_step) {
    out_step->hits           = token_hits;
    out_step->misses         = token_misses;
    out_step->miss_bytes     = token_miss_b;
    out_step->token_stall_us = token_stall_us;
    out_step->token_checksum = token_cksum;
  }
  return FS_OK;
}

fs_status_t fs_replay_session_export_state(const fs_replay_session_t* s,
                                           uint64_t*                  out_expert_freq,
                                           uint32_t                   num_experts,
                                           int32_t*                   out_slot_expert_ids,
                                           uint64_t*                  out_slot_last_use,
                                           uint32_t                   slot_count,
                                           uint64_t*                  out_use_clock,
                                           uint64_t*                  out_payload_checksum,
                                           uint64_t*                  out_cache_hits,
                                           uint64_t*                  out_cache_misses,
                                           uint64_t*                  out_useful_miss_bytes,
                                           uint64_t*                  out_io_ops) {
  if (!s || !out_expert_freq || !out_slot_expert_ids || !out_slot_last_use) {
    return FS_ERR_INVALID_ARG;
  }
  if (num_experts != s->hdr.num_experts || slot_count != s->slots.size()) {
    return FS_ERR_INVALID_ARG;
  }
  std::memcpy(out_expert_freq, s->expert_freq.data(),
              static_cast<size_t>(num_experts) * sizeof(uint64_t));
  for (uint32_t i = 0; i < slot_count; ++i) {
    out_slot_expert_ids[i] = s->slots[i].expert_id;
    out_slot_last_use[i]   = s->slots[i].last_use_clock;
  }
  if (out_use_clock) *out_use_clock = s->use_clock;
  if (out_payload_checksum) *out_payload_checksum = s->payload_checksum;
  if (out_cache_hits) *out_cache_hits = s->cache_hits;
  if (out_cache_misses) *out_cache_misses = s->cache_misses;
  if (out_useful_miss_bytes) *out_useful_miss_bytes = s->useful_miss_bytes;
  if (out_io_ops) *out_io_ops = s->io_ops;
  return FS_OK;
}

fs_status_t fs_replay_session_restore_state(fs_replay_session_t* s,
                                            const uint64_t*      expert_freq,
                                            uint32_t             num_experts,
                                            const int32_t*       slot_expert_ids,
                                            const uint64_t*      slot_last_use,
                                            uint32_t             slot_count,
                                            uint64_t             use_clock,
                                            uint64_t             payload_checksum,
                                            uint64_t             cache_hits,
                                            uint64_t             cache_misses,
                                            uint64_t             useful_miss_bytes,
                                            uint64_t             io_ops,
                                            uint64_t             tokens_replayed) {
  if (!s || !expert_freq || !slot_expert_ids || !slot_last_use) {
    return FS_ERR_INVALID_ARG;
  }
  if (num_experts != s->hdr.num_experts || slot_count != s->slots.size()) {
    return FS_ERR_INVALID_ARG;
  }

  std::memcpy(s->expert_freq.data(), expert_freq,
              static_cast<size_t>(num_experts) * sizeof(uint64_t));
  s->use_clock         = use_clock;
  s->payload_checksum  = payload_checksum;
  s->cache_hits        = cache_hits;
  s->cache_misses      = cache_misses;
  s->useful_miss_bytes = useful_miss_bytes;
  s->io_ops            = io_ops;
  s->tokens_replayed   = tokens_replayed;
  s->total_requests    = cache_hits + cache_misses;

  /* Rehydrate resident expert slot buffers cleanly via bounded pread/preadv pool. */
  std::vector<ReplayReadJob> jobs;
  std::vector<uint32_t>      slot_idxs;
  for (uint32_t i = 0; i < slot_count; ++i) {
    const int32_t eid = slot_expert_ids[i];
    if (eid >= static_cast<int32_t>(s->hdr.num_experts)) {
      return FS_ERR_INVALID_ARG;
    }
    s->slots[i].expert_id        = eid;
    s->slots[i].last_use_clock   = slot_last_use[i];
    s->slots[i].active_consumers = 0u;
    s->slots[i].io_in_flight     = 0;
    if (eid >= 0) {
      ReplayReadJob j;
      j.fd        = s->fd;
      j.dst       = s->slots[i].ptr;
      j.offset    = expert_abs_offset(s, static_cast<uint32_t>(eid));
      j.byte_size = s->hdr.expert_stride;
      j.io_op     = s->cfg.io_op;
      j.status    = FS_OK;
      jobs.push_back(j);
      slot_idxs.push_back(i);
    }
  }

  if (!jobs.empty()) {
    const fs_status_t rc = s->pool->run_batch_and_drain(jobs.data(), jobs.size());
    if (rc != FS_OK) {
      return rc;
    }
  }
  return FS_OK;
}

fs_status_t fs_replay_session_finalize(const fs_replay_session_t* s,
                                       const char*                trace_sha256,
                                       uint32_t                   top_k,
                                       fs_route_replay_result_t*  out_result) {
  if (!s || !out_result) return FS_ERR_INVALID_ARG;
  std::memset(out_result, 0, sizeof(*out_result));

  const uint64_t end_us     = fs_now_us();
  const uint64_t elapsed_us = (end_us >= s->start_us) ? (end_us - s->start_us) : 0u;
  const double   elapsed_ms = static_cast<double>(elapsed_us) / 1000.0;

  format_timestamp_utc(out_result->timestamp_utc);
  std::memcpy(out_result->fspack_sha256, s->fspack_sha256, FS_SHA256_HEX_SIZE);
  if (trace_sha256) {
    std::strncpy(out_result->trace_sha256, trace_sha256, FS_SHA256_HEX_SIZE - 1);
    out_result->trace_sha256[FS_SHA256_HEX_SIZE - 1] = '\0';
  }
  generate_run_id("rr", out_result->fspack_sha256, out_result->trace_sha256, out_result->run_id);

  out_result->lane               = s->cfg.lane;
  out_result->storage_class      = s->cfg.storage_class;
  out_result->cache_state        = s->cfg.cache_state;
  out_result->io_op              = s->cfg.io_op;
  out_result->fadvise_requested  = (s->cfg.cache_state == FS_CACHE_FADVISE_DONTNEED) ? 1 : 0;
  out_result->fadvise_applied    = s->fadvise_applied;
  out_result->io_uring_probed    = 0; /* STRICT INVARIANT: never probed */
  out_result->num_experts        = s->hdr.num_experts;
  out_result->top_k              = top_k;
  out_result->slot_count         = static_cast<uint32_t>(s->slots.size());
  out_result->io_threads         = s->pool ? s->pool->thread_count() : s->cfg.io_threads;
  out_result->expert_stride_bytes = s->hdr.expert_stride;
  out_result->fspack_base_offset = s->base_offset;
  out_result->fspack_byte_length = s->byte_length;

  out_result->tokens_replayed       = s->tokens_replayed;
  out_result->total_expert_requests = s->total_requests;
  out_result->cache_hits            = s->cache_hits;
  out_result->cache_misses          = s->cache_misses;
  out_result->hit_rate_pct          = (s->total_requests > 0u)
                                          ? (100.0 * static_cast<double>(s->cache_hits) /
                                             static_cast<double>(s->total_requests))
                                          : 0.0;
  out_result->useful_miss_bytes = s->useful_miss_bytes;
  out_result->useful_miss_bytes_per_token =
      (s->tokens_replayed > 0u)
          ? (static_cast<double>(s->useful_miss_bytes) / static_cast<double>(s->tokens_replayed))
          : 0.0;
  out_result->io_ops           = s->io_ops;
  out_result->drain_violations = s->drain_violations;
  out_result->payload_checksum = s->payload_checksum;
  out_result->elapsed_ms       = elapsed_ms;
  out_result->throughput_gb_s  = (elapsed_us > 0u)
                                     ? (static_cast<double>(s->useful_miss_bytes) /
                                        (static_cast<double>(elapsed_us) * 1e3))
                                     : 0.0;

  const PercentileSummary ms = compute_percentiles(s->miss_stalls_us);
  out_result->miss_stall_samples = ms.samples;
  out_result->miss_stall_p50_us  = ms.p50;
  out_result->miss_stall_p95_us  = ms.p95;
  out_result->miss_stall_p99_us  = ms.p99;
  out_result->miss_stall_max_us  = ms.max_v;
  out_result->miss_stall_mean_us = ms.mean;

  const PercentileSummary ts = compute_percentiles(s->token_stalls_us);
  out_result->token_stall_samples = ts.samples;
  out_result->token_stall_p50_us  = ts.p50;
  out_result->token_stall_p95_us  = ts.p95;
  out_result->token_stall_p99_us  = ts.p99;
  out_result->token_stall_max_us  = ts.max_v;
  out_result->token_stall_mean_us = ts.mean;
  return FS_OK;
}

fs_status_t fs_route_replay_run(const fs_fspack_file_t*         pack,
                                const fs_route_trace_t*         trace,
                                const fs_route_replay_config_t* cfg,
                                fs_route_replay_result_t*       out_result) {
  if (!pack || !trace || !trace->expert_ids || trace->num_tokens == 0u ||
      trace->top_k == 0u || !out_result) {
    return FS_ERR_INVALID_ARG;
  }
  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  if (!hdr || trace->max_expert_id >= hdr->num_experts) {
    return FS_ERR_INVALID_ARG;
  }

  fs_replay_session_t* session = nullptr;
  fs_status_t          rc      = fs_replay_session_create(pack, cfg, &session);
  if (rc != FS_OK) {
    return rc;
  }

  for (uint32_t t = 0; t < trace->num_tokens; ++t) {
    rc = fs_replay_session_step_token(session,
                                      trace->expert_ids + static_cast<size_t>(t) * trace->top_k,
                                      trace->top_k, nullptr);
    if (rc != FS_OK) {
      fs_replay_session_destroy(session);
      return rc;
    }
  }

  rc = fs_replay_session_finalize(session, trace->sha256_hex, trace->top_k, out_result);
  fs_replay_session_destroy(session);
  return rc;
}

fs_status_t fs_route_replay_format_json(const fs_route_replay_result_t* res,
                                        char*                           out_buf,
                                        size_t                          buf_size,
                                        size_t*                         out_written) {
  if (!res || !out_buf || buf_size == 0u) return FS_ERR_INVALID_ARG;

  const double j_hit_rate_pct         = std::isfinite(res->hit_rate_pct) ? res->hit_rate_pct : 0.0;
  const double j_useful_per_token     = std::isfinite(res->useful_miss_bytes_per_token)
                                            ? res->useful_miss_bytes_per_token
                                            : 0.0;
  const double j_elapsed_ms           = std::isfinite(res->elapsed_ms) ? res->elapsed_ms : 0.0;
  const double j_throughput_gb_s      = std::isfinite(res->throughput_gb_s) ? res->throughput_gb_s : 0.0;
  const double j_miss_p50             = std::isfinite(res->miss_stall_p50_us) ? res->miss_stall_p50_us : 0.0;
  const double j_miss_p95             = std::isfinite(res->miss_stall_p95_us) ? res->miss_stall_p95_us : 0.0;
  const double j_miss_p99             = std::isfinite(res->miss_stall_p99_us) ? res->miss_stall_p99_us : 0.0;
  const double j_miss_max             = std::isfinite(res->miss_stall_max_us) ? res->miss_stall_max_us : 0.0;
  const double j_miss_mean            = std::isfinite(res->miss_stall_mean_us) ? res->miss_stall_mean_us : 0.0;
  const double j_token_p50            = std::isfinite(res->token_stall_p50_us) ? res->token_stall_p50_us : 0.0;
  const double j_token_p95            = std::isfinite(res->token_stall_p95_us) ? res->token_stall_p95_us : 0.0;
  const double j_token_p99            = std::isfinite(res->token_stall_p99_us) ? res->token_stall_p99_us : 0.0;
  const double j_token_max            = std::isfinite(res->token_stall_max_us) ? res->token_stall_max_us : 0.0;
  const double j_token_mean           = std::isfinite(res->token_stall_mean_us) ? res->token_stall_mean_us : 0.0;

  const int n = std::snprintf(
      out_buf, buf_size,
      "{\n"
      "  \"schema_id\": \"freesched.route_replay_result.v1\",\n"
      "  \"schema_version\": \"1.0.0\",\n"
      "  \"run_id\": \"%s\",\n"
      "  \"timestamp_utc\": \"%s\",\n"
      "  \"lane\": \"%s\",\n"
      "  \"storage_class\": \"%s\",\n"
      "  \"cache_state\": \"%s\",\n"
      "  \"io_op\": \"%s\",\n"
      "  \"fadvise_requested\": %s,\n"
      "  \"fadvise_applied\": %s,\n"
      "  \"io_uring_probed\": %s,\n"
      "  \"fspack_sha256\": \"%s\",\n"
      "  \"trace_sha256\": \"%s\",\n"
      "  \"fspack_base_offset\": %llu,\n"
      "  \"fspack_byte_length\": %llu,\n"
      "  \"expert_stride_bytes\": %llu,\n"
      "  \"num_experts\": %u,\n"
      "  \"top_k\": %u,\n"
      "  \"slot_count\": %u,\n"
      "  \"io_threads\": %u,\n"
      "  \"tokens_replayed\": %llu,\n"
      "  \"total_expert_requests\": %llu,\n"
      "  \"cache_hits\": %llu,\n"
      "  \"cache_misses\": %llu,\n"
      "  \"hit_rate_pct\": %.4f,\n"
      "  \"useful_miss_bytes\": %llu,\n"
      "  \"useful_miss_bytes_per_token\": %.4f,\n"
      "  \"io_ops\": %llu,\n"
      "  \"drain_violations\": %llu,\n"
      "  \"payload_checksum_hex\": \"%016llx\",\n"
      "  \"elapsed_ms\": %.4f,\n"
      "  \"throughput_gb_s\": %.6f,\n"
      "  \"miss_stall_us\": {\n"
      "    \"samples\": %llu,\n"
      "    \"p50\": %.3f,\n"
      "    \"p95\": %.3f,\n"
      "    \"p99\": %.3f,\n"
      "    \"max\": %.3f,\n"
      "    \"mean\": %.3f\n"
      "  },\n"
      "  \"token_stall_us\": {\n"
      "    \"samples\": %llu,\n"
      "    \"p50\": %.3f,\n"
      "    \"p95\": %.3f,\n"
      "    \"p99\": %.3f,\n"
      "    \"max\": %.3f,\n"
      "    \"mean\": %.3f\n"
      "  }\n"
      "}\n",
      res->run_id,
      res->timestamp_utc,
      fs_exec_lane_name(res->lane),
      fs_storage_class_name(res->storage_class),
      fs_cache_state_name(res->cache_state),
      fs_replay_io_op_name(res->io_op),
      res->fadvise_requested ? "true" : "false",
      res->fadvise_applied ? "true" : "false",
      res->io_uring_probed ? "true" : "false",
      res->fspack_sha256,
      res->trace_sha256,
      static_cast<unsigned long long>(res->fspack_base_offset),
      static_cast<unsigned long long>(res->fspack_byte_length),
      static_cast<unsigned long long>(res->expert_stride_bytes),
      res->num_experts,
      res->top_k,
      res->slot_count,
      res->io_threads,
      static_cast<unsigned long long>(res->tokens_replayed),
      static_cast<unsigned long long>(res->total_expert_requests),
      static_cast<unsigned long long>(res->cache_hits),
      static_cast<unsigned long long>(res->cache_misses),
      j_hit_rate_pct,
      static_cast<unsigned long long>(res->useful_miss_bytes),
      j_useful_per_token,
      static_cast<unsigned long long>(res->io_ops),
      static_cast<unsigned long long>(res->drain_violations),
      static_cast<unsigned long long>(res->payload_checksum),
      j_elapsed_ms,
      j_throughput_gb_s,
      static_cast<unsigned long long>(res->miss_stall_samples),
      j_miss_p50,
      j_miss_p95,
      j_miss_p99,
      j_miss_max,
      j_miss_mean,
      static_cast<unsigned long long>(res->token_stall_samples),
      j_token_p50,
      j_token_p95,
      j_token_p99,
      j_token_max,
      j_token_mean);

  if (n < 0 || static_cast<size_t>(n) >= buf_size) {
    return FS_ERR_OVERFLOW;
  }
  if (out_written) {
    *out_written = static_cast<size_t>(n);
  }
  return FS_OK;
}

fs_status_t fs_route_replay_generate_fixture(const char* out_dir,
                                             uint32_t    num_experts,
                                             uint32_t    expert_kib,
                                             uint32_t    num_tokens,
                                             uint32_t    top_k,
                                             uint32_t    slot_count,
                                             uint64_t    seed) {
  if (!out_dir || num_experts == 0u || num_experts > FS_MOE_MAX_EXPERTS ||
      expert_kib == 0u || num_tokens == 0u || top_k == 0u ||
      top_k > FS_MOE_MAX_TOP_K || top_k > num_experts || slot_count == 0u) {
    return FS_ERR_INVALID_ARG;
  }

  if (mkdir(out_dir, 0755) != 0 && errno != EEXIST) {
    return FS_ERR_IO;
  }

  const std::string dir(out_dir);
  const std::string fspack_path = dir + "/layer0.fspack";
  const std::string trace_path  = dir + "/route_trace.txt";
  const std::string truth_path  = dir + "/expected_ground_truth.json";

  struct FixtureCtx {
    uint64_t seed;
  } fctx{seed ? seed : 0x20261128F5A0ULL};

  auto fill_cb = [](uint32_t eid, uint32_t sub_idx, void* dst, size_t len, void* ud) -> fs_status_t {
    const auto* c  = static_cast<const FixtureCtx*>(ud);
    auto*       p  = static_cast<uint8_t*>(dst);
    uint64_t    st = c->seed ^ (static_cast<uint64_t>(eid) * 0x9E3779B97F4A7C15ULL) ^
                     (static_cast<uint64_t>(sub_idx) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0; i < len; ++i) {
      if ((i & 7u) == 0u) st = xorshift64(&st);
      p[i] = static_cast<uint8_t>((st >> ((i & 7u) * 8u)) & 0xFFu);
    }
    return FS_OK;
  };

  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::snprintf(sub.name, sizeof(sub.name), "fixture_expert_blob");
  sub.role      = FS_SUBTENSOR_GATE_UP;
  sub.ggml_type = 0u;
  sub.byte_size = static_cast<uint64_t>(expert_kib) * 1024ULL;

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = 0u;
  spec.num_experts     = num_experts;
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 1u;
  spec.subtensors      = &sub;

  fs_fspack_header_t hdr;
  fs_status_t        rc = fs_fspack_pack_layer(fspack_path.c_str(), &spec, fill_cb, &fctx, &hdr);
  if (rc != FS_OK) return rc;

  fs_route_trace_t trace;
  rc = fs_route_trace_generate_synthetic(num_tokens, num_experts, top_k, fctx.seed, 1.15, &trace);
  if (rc != FS_OK) return rc;

  rc = fs_route_trace_save_file(trace_path.c_str(), &trace);
  fs_route_trace_free(&trace);
  if (rc != FS_OK) return rc;

  /* Reload saved trace and .fspack to compute exact ground truth. */
  rc = fs_route_trace_load_file(trace_path.c_str(), &trace);
  if (rc != FS_OK) return rc;

  fs_fspack_file_t* pack = nullptr;
  rc                     = fs_fspack_open(fspack_path.c_str(), &pack);
  if (rc != FS_OK) {
    fs_route_trace_free(&trace);
    return rc;
  }

  fs_route_replay_config_t rcfg = fs_route_replay_config_default();
  rcfg.slot_count               = slot_count;
  rcfg.io_threads               = 1u;
  rcfg.io_op                    = FS_REPLAY_IO_PREAD;
  rcfg.verify_payload           = 1;

  fs_route_replay_result_t res;
  rc = fs_route_replay_run(pack, &trace, &rcfg, &res);
  fs_fspack_close(pack);
  fs_route_trace_free(&trace);
  if (rc != FS_OK) return rc;

  FILE* fp = std::fopen(truth_path.c_str(), "wb");
  if (!fp) return FS_ERR_IO;
  const double truth_useful_per_token = std::isfinite(res.useful_miss_bytes_per_token)
                                            ? res.useful_miss_bytes_per_token
                                            : 0.0;
  std::fprintf(fp,
               "{\n"
               "  \"schema_id\": \"freesched.route_replay_ground_truth.v1\",\n"
               "  \"fspack_file\": \"layer0.fspack\",\n"
               "  \"trace_file\": \"route_trace.txt\",\n"
               "  \"fspack_sha256\": \"%s\",\n"
               "  \"trace_sha256\": \"%s\",\n"
               "  \"seed\": %llu,\n"
               "  \"num_experts\": %u,\n"
               "  \"expert_stride_bytes\": %llu,\n"
               "  \"top_k\": %u,\n"
               "  \"slot_count\": %u,\n"
               "  \"tokens_replayed\": %llu,\n"
               "  \"cache_hits\": %llu,\n"
               "  \"cache_misses\": %llu,\n"
               "  \"useful_miss_bytes\": %llu,\n"
               "  \"useful_miss_bytes_per_token\": %.4f,\n"
               "  \"payload_checksum_hex\": \"%016llx\"\n"
               "}\n",
               res.fspack_sha256,
               res.trace_sha256,
               static_cast<unsigned long long>(fctx.seed),
               res.num_experts,
               static_cast<unsigned long long>(res.expert_stride_bytes),
               res.top_k,
               res.slot_count,
               static_cast<unsigned long long>(res.tokens_replayed),
               static_cast<unsigned long long>(res.cache_hits),
               static_cast<unsigned long long>(res.cache_misses),
               static_cast<unsigned long long>(res.useful_miss_bytes),
               truth_useful_per_token,
               static_cast<unsigned long long>(res.payload_checksum));
  if (std::fclose(fp) != 0) return FS_ERR_IO;
  return FS_OK;
}

} /* extern "C" */
