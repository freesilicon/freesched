/*
 * fsbench - Stock Android & Host Proof Wedge One-Liner CLI & Result Card.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Zero external runtime dependencies; C++17 -fno-exceptions -fno-rtti;
 * cross-compilable for Android arm64-v8a NDK API 29+ with 16 KiB ELF alignment.
 *
 * Strict architectural & anti-footgun invariants:
 *   - NEVER probes io_uring_setup or invokes io_uring syscalls.
 *   - NEVER reads hardware serial or SoC ID properties (only public build props).
 *   - NEVER mixes adb_shell (UID 2000) and termux_app (Zygote seccomp) lanes.
 *   - Atomic checkpoint persistence via temp file + fsync + atomic rename + dir fsync.
 *   - Controlled restart verification tags controlled_restart_not_lmkd=true and
 *     termux_not_embedding_apk_proof=true; never claims kill immunity.
 */
#include "fs_moe_stream.h"
#include "fs_route_replay.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

namespace {

uint64_t steady_now_us() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

void format_utc_now(char out[FS_TIMESTAMP_MAX]) {
  std::time_t now = std::time(nullptr);
  struct tm   utc;
  std::memset(&utc, 0, sizeof(utc));
  gmtime_r(&now, &utc);
  if (std::strftime(out, FS_TIMESTAMP_MAX, "%Y-%m-%dT%H:%M:%SZ", &utc) == 0) {
    const char* fallback = "1970-01-01T00:00:00Z";
    std::memcpy(out, fallback, std::strlen(fallback) + 1);
  }
}

std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8u);
  for (unsigned char c : in) {
    switch (c) {
      case '\"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

uint32_t crc32_bytes(const void* data, size_t len) {
  const auto* p   = static_cast<const uint8_t*>(data);
  uint32_t    crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= p[i];
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
      crc                 = (crc >> 1u) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

uint64_t xorshift64(uint64_t* state) {
  uint64_t x = *state;
  if (x == 0u) x = 0x9E3779B97F4A7C15ULL;
  x ^= x << 13u;
  x ^= x >> 7u;
  x ^= x << 17u;
  *state = x;
  return x;
}

bool parse_u64(const char* s, uint64_t* out) {
  if (!s || !*s) return false;
  char* end            = nullptr;
  errno                = 0;
  unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || !end || *end != '\0') return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

bool parse_i32(const char* s, int* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno     = 0;
  long v    = std::strtol(s, &end, 10);
  if (errno != 0 || !end || *end != '\0') return false;
  *out = static_cast<int>(v);
  return true;
}

/* =========================================================================
 * Lane Detection & Safe Public Device Properties
 * ========================================================================= */

fs_exec_lane_t detect_lane() {
  const char* termux_ver = std::getenv("TERMUX_VERSION");
  const char* prefix     = std::getenv("PREFIX");
  if ((termux_ver && termux_ver[0] != '\0') ||
      (prefix && std::strstr(prefix, "com.termux") != nullptr)) {
    return FS_LANE_TERMUX_APP;
  }
#ifdef __ANDROID__
  if (getuid() == 2000u) {
    return FS_LANE_ADB_SHELL;
  }
  return FS_LANE_TERMUX_APP;
#else
  return FS_LANE_HOST_CLI;
#endif
}

struct DeviceIdentity {
  std::string android_build_fingerprint = "host";
  std::string product_model             = "host";
  std::string android_release           = "host";
  std::string arch                      = "unknown";
};

DeviceIdentity probe_device_identity() {
  DeviceIdentity id;
  struct utsname uts;
  if (uname(&uts) == 0) {
    id.arch = uts.machine;
  }
#ifdef __ANDROID__
  /* Strictly safe read-only public build properties; NEVER read hardware serials. */
  auto read_prop = [](const char* key) -> std::string {
    char val[PROP_VALUE_MAX];
    std::memset(val, 0, sizeof(val));
    int len = __system_property_get(key, val);
    if (len > 0) {
      return std::string(val, static_cast<size_t>(len));
    }
    return "unknown";
  };
  id.android_build_fingerprint = read_prop("ro.build.fingerprint");
  id.product_model             = read_prop("ro.product.model");
  id.android_release           = read_prop("ro.build.version.release");
#endif
  return id;
}

std::string default_work_dir(fs_exec_lane_t lane) {
  const char* tmp = std::getenv("TMPDIR");
  if (tmp && tmp[0] != '\0') {
    return std::string(tmp);
  }
  if (lane == FS_LANE_TERMUX_APP) {
    const char* prefix = std::getenv("PREFIX");
    if (prefix && prefix[0] != '\0') {
      return std::string(prefix) + "/tmp";
    }
  }
#ifdef __ANDROID__
  if (lane == FS_LANE_ADB_SHELL) {
    return "/data/local/tmp";
  }
#endif
  return "/tmp";
}

/* =========================================================================
 * Peak PSS / RSS Memory Sampler
 * ========================================================================= */

struct MemSample {
  bool        has_pss_kib = false;
  uint64_t    pss_kib     = 0u;
  uint64_t    rss_kib     = 0u;
  const char* source      = "getrusage_maxrss";
};

#if defined(__linux__)
bool parse_proc_kib_field(const char* path, const char* key, uint64_t* out_kib) {
  FILE* fp = std::fopen(path, "r");
  if (!fp) return false;
  char         line[256];
  const size_t klen  = std::strlen(key);
  bool         found = false;
  while (std::fgets(line, sizeof(line), fp) != nullptr) {
    if (std::strncmp(line, key, klen) == 0) {
      const char* p = line + klen;
      while (*p == ' ' || *p == '\t') ++p;
      unsigned long long val = 0u;
      if (std::sscanf(p, "%llu", &val) == 1) {
        *out_kib = static_cast<uint64_t>(val);
        found    = true;
        break;
      }
    }
  }
  std::fclose(fp);
  return found;
}
#endif

MemSample sample_self_memory() {
  MemSample m;
#if defined(__linux__)
  uint64_t pss = 0u;
  uint64_t rss = 0u;
  if (parse_proc_kib_field("/proc/self/smaps_rollup", "Pss:", &pss)) {
    m.has_pss_kib = true;
    m.pss_kib     = pss;
    if (parse_proc_kib_field("/proc/self/smaps_rollup", "Rss:", &rss)) {
      m.rss_kib = rss;
    } else {
      m.rss_kib = pss;
    }
    m.source = "proc_smaps_rollup";
    return m;
  }
  if (parse_proc_kib_field("/proc/self/status", "VmRSS:", &rss)) {
    m.has_pss_kib = false;
    m.rss_kib     = rss;
    m.source      = "proc_status_vmrss";
    return m;
  }
#endif
  struct rusage ru;
  std::memset(&ru, 0, sizeof(ru));
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
    m.rss_kib = static_cast<uint64_t>(ru.ru_maxrss) / 1024ULL;
#else
    m.rss_kib = static_cast<uint64_t>(ru.ru_maxrss);
#endif
  }
  m.has_pss_kib = false;
  m.source      = "getrusage_maxrss";
  return m;
}

/* =========================================================================
 * Atomic Checkpoint Persistence (temp + fsync + atomic rename + dir fsync)
 * ========================================================================= */

struct CheckpointHeader {
  char            magic[8];
  uint32_t        version;
  uint32_t        num_experts;
  uint32_t        top_k;
  uint32_t        slot_count;
  uint64_t        committed_tokens;
  uint64_t        use_clock;
  uint64_t        payload_checksum;
  uint64_t        cache_hits;
  uint64_t        cache_misses;
  uint64_t        useful_miss_bytes;
  uint64_t        io_ops;
  char            fspack_sha256[FS_SHA256_HEX_SIZE];
  char            trace_sha256[FS_SHA256_HEX_SIZE];
  char            token_prefix_sha256[FS_SHA256_HEX_SIZE];
  char            state_hash_sha256[FS_SHA256_HEX_SIZE];
  fs_sha256_ctx_t prefix_ctx;
};

struct CheckpointData {
  CheckpointHeader      hdr;
  std::vector<uint64_t> expert_freq;
  std::vector<int32_t>  slot_expert_ids;
  std::vector<uint64_t> slot_last_use;
};

void compute_prefix_hex(const fs_sha256_ctx_t& ctx, char out_hex[FS_SHA256_HEX_SIZE]) {
  fs_sha256_ctx_t copy = ctx;
  uint8_t         digest[FS_SHA256_DIGEST_SIZE];
  fs_sha256_final(&copy, digest);
  fs_sha256_hex(digest, out_hex);
}

void compute_state_hash(const CheckpointData& ckpt, char out_hex[FS_SHA256_HEX_SIZE]) {
  fs_sha256_ctx_t ctx;
  fs_sha256_init(&ctx);
  fs_sha256_update(&ctx, &ckpt.hdr.committed_tokens, sizeof(ckpt.hdr.committed_tokens));
  fs_sha256_update(&ctx, &ckpt.hdr.use_clock, sizeof(ckpt.hdr.use_clock));
  fs_sha256_update(&ctx, &ckpt.hdr.payload_checksum, sizeof(ckpt.hdr.payload_checksum));
  fs_sha256_update(&ctx, ckpt.hdr.token_prefix_sha256, 64u);
  if (!ckpt.expert_freq.empty()) {
    fs_sha256_update(&ctx, ckpt.expert_freq.data(), ckpt.expert_freq.size() * sizeof(uint64_t));
  }
  if (!ckpt.slot_expert_ids.empty()) {
    fs_sha256_update(&ctx, ckpt.slot_expert_ids.data(),
                     ckpt.slot_expert_ids.size() * sizeof(int32_t));
  }
  if (!ckpt.slot_last_use.empty()) {
    fs_sha256_update(&ctx, ckpt.slot_last_use.data(),
                     ckpt.slot_last_use.size() * sizeof(uint64_t));
  }
  uint8_t digest[FS_SHA256_DIGEST_SIZE];
  fs_sha256_final(&ctx, digest);
  fs_sha256_hex(digest, out_hex);
}

bool write_all_fd(int fd, const void* buf, size_t len) {
  const auto* p    = static_cast<const uint8_t*>(buf);
  size_t      done = 0u;
  while (done < len) {
    ssize_t rc = write(fd, p + done, len - done);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc == 0) return false;
    done += static_cast<size_t>(rc);
  }
  return true;
}

bool read_all_fd(int fd, void* buf, size_t len) {
  auto*  p    = static_cast<uint8_t*>(buf);
  size_t done = 0u;
  while (done < len) {
    ssize_t rc = read(fd, p + done, len - done);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc == 0) return false;
    done += static_cast<size_t>(rc);
  }
  return true;
}

pid_t wait_child_retry(pid_t pid, int* status) {
  for (;;) {
    const pid_t rc = waitpid(pid, status, 0);
    if (rc < 0 && errno == EINTR) continue;
    return rc;
  }
}

std::string parent_dir_of(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return ".";
  if (slash == 0u) return "/";
  return path.substr(0u, slash);
}

bool save_checkpoint_atomic(const std::string& path, CheckpointData* ckpt) {
  static uint64_t tmp_seq = 0u;
  std::memcpy(ckpt->hdr.magic, "FSCHKPT1", 8u);
  ckpt->hdr.version = 1u;
  compute_prefix_hex(ckpt->hdr.prefix_ctx, ckpt->hdr.token_prefix_sha256);
  compute_state_hash(*ckpt, ckpt->hdr.state_hash_sha256);

  const size_t body_bytes =
      sizeof(CheckpointHeader) + ckpt->expert_freq.size() * sizeof(uint64_t) +
      ckpt->slot_expert_ids.size() * sizeof(int32_t) +
      ckpt->slot_last_use.size() * sizeof(uint64_t);
  std::vector<uint8_t> raw(body_bytes + sizeof(uint32_t), 0u);
  size_t               off = 0u;
  std::memcpy(raw.data() + off, &ckpt->hdr, sizeof(CheckpointHeader));
  off += sizeof(CheckpointHeader);
  if (!ckpt->expert_freq.empty()) {
    const size_t b = ckpt->expert_freq.size() * sizeof(uint64_t);
    std::memcpy(raw.data() + off, ckpt->expert_freq.data(), b);
    off += b;
  }
  if (!ckpt->slot_expert_ids.empty()) {
    const size_t b = ckpt->slot_expert_ids.size() * sizeof(int32_t);
    std::memcpy(raw.data() + off, ckpt->slot_expert_ids.data(), b);
    off += b;
  }
  if (!ckpt->slot_last_use.empty()) {
    const size_t b = ckpt->slot_last_use.size() * sizeof(uint64_t);
    std::memcpy(raw.data() + off, ckpt->slot_last_use.data(), b);
    off += b;
  }
  const uint32_t crc = crc32_bytes(raw.data(), body_bytes);
  std::memcpy(raw.data() + off, &crc, sizeof(crc));

  const std::string tmp_path = path + ".tmp." + std::to_string(getpid()) + "." +
                               std::to_string(++tmp_seq);
  const int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return false;

  bool ok = write_all_fd(fd, raw.data(), raw.size());
  if (ok && fsync(fd) != 0) ok = false;
  if (close(fd) != 0) ok = false;
  if (!ok) {
    unlink(tmp_path.c_str());
    return false;
  }

  if (rename(tmp_path.c_str(), path.c_str()) != 0) {
    unlink(tmp_path.c_str());
    return false;
  }

  const std::string pdir  = parent_dir_of(path);
  const int         dirfd = open(pdir.c_str(), O_RDONLY | O_CLOEXEC);
  if (dirfd >= 0) {
    (void)fsync(dirfd);
    close(dirfd);
  }
  return true;
}

bool load_checkpoint(const std::string& path, CheckpointData* out_ckpt) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(CheckpointHeader) + sizeof(uint32_t))) {
    close(fd);
    return false;
  }
  std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
  const bool           ok = read_all_fd(fd, raw.data(), raw.size());
  close(fd);
  if (!ok) return false;

  const size_t   body_bytes = raw.size() - sizeof(uint32_t);
  uint32_t       stored_crc = 0u;
  std::memcpy(&stored_crc, raw.data() + body_bytes, sizeof(uint32_t));
  if (crc32_bytes(raw.data(), body_bytes) != stored_crc) {
    return false;
  }

  CheckpointHeader hdr;
  std::memcpy(&hdr, raw.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, "FSCHKPT1", 8u) != 0 || hdr.version != 1u) {
    return false;
  }
  if (hdr.num_experts == 0u || hdr.num_experts > FS_MOE_MAX_EXPERTS ||
      hdr.slot_count == 0u || hdr.top_k == 0u || hdr.top_k > FS_MOE_MAX_TOP_K) {
    return false;
  }

  const size_t expected_body =
      sizeof(CheckpointHeader) + static_cast<size_t>(hdr.num_experts) * sizeof(uint64_t) +
      static_cast<size_t>(hdr.slot_count) * sizeof(int32_t) +
      static_cast<size_t>(hdr.slot_count) * sizeof(uint64_t);
  if (expected_body != body_bytes) {
    return false;
  }

  out_ckpt->hdr = hdr;
  out_ckpt->expert_freq.resize(hdr.num_experts);
  out_ckpt->slot_expert_ids.resize(hdr.slot_count);
  out_ckpt->slot_last_use.resize(hdr.slot_count);

  size_t off = sizeof(CheckpointHeader);
  std::memcpy(out_ckpt->expert_freq.data(), raw.data() + off,
              static_cast<size_t>(hdr.num_experts) * sizeof(uint64_t));
  off += static_cast<size_t>(hdr.num_experts) * sizeof(uint64_t);
  std::memcpy(out_ckpt->slot_expert_ids.data(), raw.data() + off,
              static_cast<size_t>(hdr.slot_count) * sizeof(int32_t));
  off += static_cast<size_t>(hdr.slot_count) * sizeof(int32_t);
  std::memcpy(out_ckpt->slot_last_use.data(), raw.data() + off,
              static_cast<size_t>(hdr.slot_count) * sizeof(uint64_t));

  char check_prefix[FS_SHA256_HEX_SIZE];
  compute_prefix_hex(out_ckpt->hdr.prefix_ctx, check_prefix);
  if (std::strcmp(check_prefix, out_ckpt->hdr.token_prefix_sha256) != 0) {
    return false;
  }
  char check_state[FS_SHA256_HEX_SIZE];
  compute_state_hash(*out_ckpt, check_state);
  if (std::strcmp(check_state, out_ckpt->hdr.state_hash_sha256) != 0) {
    return false;
  }
  return true;
}

/* =========================================================================
 * Synthetic .fspack Packing Helper
 * ========================================================================= */

fs_status_t pack_synthetic_fspack(const std::string& path,
                                  uint32_t           num_experts,
                                  uint32_t           expert_kib,
                                  uint64_t           seed) {
  struct FillCtx {
    uint64_t seed;
  } fctx{seed ? seed : 0x20261128F5BEULL};

  auto fill_cb = [](uint32_t eid, uint32_t sub_idx, void* dst, size_t len, void* ud) -> fs_status_t {
    const auto* c  = static_cast<const FillCtx*>(ud);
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
  std::snprintf(sub.name, sizeof(sub.name), "synthetic_expert_blob");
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
  return fs_fspack_pack_layer(path.c_str(), &spec, fill_cb, &fctx, &hdr);
}

/* =========================================================================
 * Core Benchmark Run & Controlled Restart Verification
 * ========================================================================= */

struct BenchRunOutcome {
  fs_route_replay_result_t replay;
  double                   elapsed_sec        = 0.0;
  uint64_t                 tokens_committed   = 0u;
  double                   overall_tok_s      = 0.0;
  bool                     has_min1           = false;
  double                   min_1_tok_s        = 0.0;
  bool                     has_min5           = false;
  double                   min_5_tok_s        = 0.0;
  bool                     has_min10          = false;
  double                   min_10_tok_s       = 0.0;
  std::string              terminal_status    = "completed";
  bool                     has_peak_pss       = false;
  uint64_t                 peak_pss_kib       = 0u;
  uint64_t                 peak_rss_kib       = 0u;
  std::string              mem_source         = "getrusage_maxrss";
  char                     token_prefix_sha256[FS_SHA256_HEX_SIZE];
  char                     ckpt_state_sha256[FS_SHA256_HEX_SIZE];
  bool                     ckpt_enabled       = false;
  bool                     ckpt_resumed       = false;
  uint64_t                 ckpt_committed     = 0u;
};

struct RestartVerification {
  bool        performed                 = false;
  uint64_t    checkpoint_tokens         = 0u;
  uint64_t    total_tokens              = 0u;
  std::string worker_kill_signal;
  bool        prefix_sha256_match       = false;
  bool        continuation_sha256_match = false;
  bool        passed                    = false;
};

void update_prefix_hash(fs_sha256_ctx_t* ctx,
                        uint64_t         token_idx,
                        const uint32_t*  expert_ids,
                        uint32_t         top_k,
                        uint64_t         token_checksum) {
  fs_sha256_update(ctx, &token_idx, sizeof(token_idx));
  fs_sha256_update(ctx, expert_ids, static_cast<size_t>(top_k) * sizeof(uint32_t));
  fs_sha256_update(ctx, &token_checksum, sizeof(token_checksum));
}

bool capture_checkpoint_from_session(const fs_replay_session_t* session,
                                     const fs_fspack_header_t&  hdr,
                                     uint32_t                   slot_count,
                                     uint32_t                   top_k,
                                     uint64_t                   committed_tokens,
                                     const char*                fspack_sha256,
                                     const char*                trace_sha256,
                                     const fs_sha256_ctx_t&     prefix_ctx,
                                     CheckpointData*            out_ckpt) {
  std::memset(&out_ckpt->hdr, 0, sizeof(out_ckpt->hdr));
  out_ckpt->hdr.num_experts      = hdr.num_experts;
  out_ckpt->hdr.top_k            = top_k;
  out_ckpt->hdr.slot_count       = slot_count;
  out_ckpt->hdr.committed_tokens = committed_tokens;
  out_ckpt->hdr.prefix_ctx       = prefix_ctx;
  std::strncpy(out_ckpt->hdr.fspack_sha256, fspack_sha256 ? fspack_sha256 : "",
               FS_SHA256_HEX_SIZE - 1);
  out_ckpt->hdr.fspack_sha256[FS_SHA256_HEX_SIZE - 1] = '\0';
  std::strncpy(out_ckpt->hdr.trace_sha256, trace_sha256 ? trace_sha256 : "",
               FS_SHA256_HEX_SIZE - 1);
  out_ckpt->hdr.trace_sha256[FS_SHA256_HEX_SIZE - 1] = '\0';

  out_ckpt->expert_freq.assign(hdr.num_experts, 0u);
  out_ckpt->slot_expert_ids.assign(slot_count, -1);
  out_ckpt->slot_last_use.assign(slot_count, 0u);

  const fs_status_t rc = fs_replay_session_export_state(
      session,
      out_ckpt->expert_freq.data(), hdr.num_experts,
      out_ckpt->slot_expert_ids.data(), out_ckpt->slot_last_use.data(), slot_count,
      &out_ckpt->hdr.use_clock,
      &out_ckpt->hdr.payload_checksum,
      &out_ckpt->hdr.cache_hits,
      &out_ckpt->hdr.cache_misses,
      &out_ckpt->hdr.useful_miss_bytes,
      &out_ckpt->hdr.io_ops);
  return rc == FS_OK;
}

bool execute_benchmark_loop(const fs_fspack_file_t*         pack,
                            const fs_route_trace_t*         trace,
                            const fs_route_replay_config_t& rcfg,
                            uint64_t                        target_tokens,
                            double                          duration_sec,
                            const std::string&              ckpt_path,
                            bool                            resume_from_ckpt,
                            uint64_t                        checkpoint_every,
                            uint64_t                        capture_mid_at,
                            char*                           out_mid_prefix_hex,
                            BenchRunOutcome*                out_outcome) {
  std::memset(&out_outcome->replay, 0, sizeof(out_outcome->replay));
  out_outcome->token_prefix_sha256[0] = '\0';
  out_outcome->ckpt_state_sha256[0]   = '\0';

  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  if (!hdr) return false;

  fs_replay_session_t* session = nullptr;
  if (fs_replay_session_create(pack, &rcfg, &session) != FS_OK) {
    return false;
  }

  /* Obtain exact fspack hash from a quick finalize snapshot or fd hash. */
  char fspack_sha[FS_SHA256_HEX_SIZE];
  if (fs_sha256_fd_region(fs_fspack_fd(pack), fs_fspack_base_offset(pack),
                          hdr->total_file_bytes, fspack_sha) != FS_OK) {
    fs_replay_session_destroy(session);
    return false;
  }

  fs_sha256_ctx_t prefix_ctx;
  fs_sha256_init(&prefix_ctx);
  uint64_t start_tok = 0u;

  out_outcome->ckpt_enabled = !ckpt_path.empty();
  out_outcome->ckpt_resumed = false;

  if (resume_from_ckpt && !ckpt_path.empty()) {
    CheckpointData ckpt;
    if (!load_checkpoint(ckpt_path, &ckpt)) {
      fs_replay_session_destroy(session);
      return false;
    }
    if (std::strcmp(ckpt.hdr.fspack_sha256, fspack_sha) != 0 ||
        std::strcmp(ckpt.hdr.trace_sha256, trace->sha256_hex) != 0 ||
        ckpt.hdr.num_experts != hdr->num_experts ||
        ckpt.hdr.slot_count != rcfg.slot_count ||
        ckpt.hdr.top_k != trace->top_k) {
      fs_replay_session_destroy(session);
      return false;
    }
    if (fs_replay_session_restore_state(
            session,
            ckpt.expert_freq.data(), ckpt.hdr.num_experts,
            ckpt.slot_expert_ids.data(), ckpt.slot_last_use.data(), ckpt.hdr.slot_count,
            ckpt.hdr.use_clock, ckpt.hdr.payload_checksum,
            ckpt.hdr.cache_hits, ckpt.hdr.cache_misses,
            ckpt.hdr.useful_miss_bytes, ckpt.hdr.io_ops,
            ckpt.hdr.committed_tokens) != FS_OK) {
      fs_replay_session_destroy(session);
      return false;
    }
    prefix_ctx                = ckpt.hdr.prefix_ctx;
    start_tok                 = ckpt.hdr.committed_tokens;
    out_outcome->ckpt_resumed = true;
    out_outcome->ckpt_committed = start_tok;
    std::memcpy(out_outcome->ckpt_state_sha256, ckpt.hdr.state_hash_sha256, FS_SHA256_HEX_SIZE);
  }

  auto update_mem = [&]() {
    const MemSample ms = sample_self_memory();
    out_outcome->mem_source = ms.source;
    if (ms.has_pss_kib) {
      out_outcome->has_peak_pss = true;
      if (ms.pss_kib > out_outcome->peak_pss_kib) out_outcome->peak_pss_kib = ms.pss_kib;
    }
    if (ms.rss_kib > out_outcome->peak_rss_kib) out_outcome->peak_rss_kib = ms.rss_kib;
  };
  update_mem();

  const uint64_t t_start_us     = steady_now_us();
  uint64_t       tok            = start_tok;
  uint64_t       tokens_at_240  = 0u;
  double         time_at_240    = 0.0;
  bool           snap_240       = false;
  uint64_t       tokens_at_540  = 0u;
  double         time_at_540    = 0.0;
  bool           snap_540       = false;
  bool           reached_dur    = false;

  for (;;) {
    if (duration_sec <= 0.0 && tok >= target_tokens) {
      break;
    }
    if (duration_sec > 0.0 && target_tokens > 0u && tok >= target_tokens) {
      break;
    }

    const uint32_t  trace_idx = static_cast<uint32_t>(tok % trace->num_tokens);
    const uint32_t* eids      = trace->expert_ids + static_cast<size_t>(trace_idx) * trace->top_k;
    fs_route_replay_step_t step;
    if (fs_replay_session_step_token(session, eids, trace->top_k, &step) != FS_OK) {
      fs_replay_session_destroy(session);
      return false;
    }

    update_prefix_hash(&prefix_ctx, tok, eids, trace->top_k, step.token_checksum);
    ++tok;

    if (capture_mid_at > 0u && tok == capture_mid_at && out_mid_prefix_hex) {
      compute_prefix_hex(prefix_ctx, out_mid_prefix_hex);
    }

    if ((tok & 15u) == 0u) {
      update_mem();
    }

    if (!ckpt_path.empty() && checkpoint_every > 0u && (tok % checkpoint_every) == 0u) {
      CheckpointData ckpt;
      if (!capture_checkpoint_from_session(session, *hdr, rcfg.slot_count, trace->top_k, tok,
                                           fspack_sha, trace->sha256_hex, prefix_ctx, &ckpt) ||
          !save_checkpoint_atomic(ckpt_path, &ckpt)) {
        fs_replay_session_destroy(session);
        return false;
      }
      out_outcome->ckpt_committed = tok;
      std::memcpy(out_outcome->ckpt_state_sha256, ckpt.hdr.state_hash_sha256, FS_SHA256_HEX_SIZE);
    }

    const double elapsed_s = static_cast<double>(steady_now_us() - t_start_us) / 1e6;
    const uint64_t run_toks = tok - start_tok;
    if (!out_outcome->has_min1 && elapsed_s >= 60.0) {
      out_outcome->has_min1    = true;
      out_outcome->min_1_tok_s = static_cast<double>(run_toks) / elapsed_s;
    }
    if (!snap_240 && elapsed_s >= 240.0) {
      snap_240      = true;
      tokens_at_240 = run_toks;
      time_at_240   = elapsed_s;
    }
    if (!out_outcome->has_min5 && elapsed_s >= 300.0) {
      out_outcome->has_min5 = true;
      const double dt       = (snap_240 && elapsed_s > time_at_240) ? (elapsed_s - time_at_240) : elapsed_s;
      const uint64_t dtok   = snap_240 ? (run_toks - tokens_at_240) : run_toks;
      out_outcome->min_5_tok_s = (dt > 0.0) ? (static_cast<double>(dtok) / dt) : 0.0;
    }
    if (!snap_540 && elapsed_s >= 540.0) {
      snap_540      = true;
      tokens_at_540 = run_toks;
      time_at_540   = elapsed_s;
    }
    if (!out_outcome->has_min10 && elapsed_s >= 600.0) {
      out_outcome->has_min10 = true;
      const double dt        = (snap_540 && elapsed_s > time_at_540) ? (elapsed_s - time_at_540) : elapsed_s;
      const uint64_t dtok    = snap_540 ? (run_toks - tokens_at_540) : run_toks;
      out_outcome->min_10_tok_s = (dt > 0.0) ? (static_cast<double>(dtok) / dt) : 0.0;
    }

    if (duration_sec > 0.0 && elapsed_s >= duration_sec) {
      reached_dur = true;
      break;
    }
  }

  update_mem();
  const double total_elapsed_s = static_cast<double>(steady_now_us() - t_start_us) / 1e6;

  if (!ckpt_path.empty()) {
    CheckpointData ckpt;
    if (!capture_checkpoint_from_session(session, *hdr, rcfg.slot_count, trace->top_k, tok,
                                         fspack_sha, trace->sha256_hex, prefix_ctx, &ckpt) ||
        !save_checkpoint_atomic(ckpt_path, &ckpt)) {
      fs_replay_session_destroy(session);
      return false;
    }
    out_outcome->ckpt_committed = tok;
    std::memcpy(out_outcome->ckpt_state_sha256, ckpt.hdr.state_hash_sha256, FS_SHA256_HEX_SIZE);
  }

  if (fs_replay_session_finalize(session, trace->sha256_hex, trace->top_k, &out_outcome->replay) !=
      FS_OK) {
    fs_replay_session_destroy(session);
    return false;
  }
  fs_replay_session_destroy(session);

  compute_prefix_hex(prefix_ctx, out_outcome->token_prefix_sha256);
  out_outcome->elapsed_sec      = total_elapsed_s;
  out_outcome->tokens_committed = tok;
  const uint64_t newly_run      = tok - start_tok;
  out_outcome->overall_tok_s    = (total_elapsed_s > 0.0)
                                      ? (static_cast<double>(newly_run) / total_elapsed_s)
                                      : 0.0;
  if (out_outcome->ckpt_resumed) {
    out_outcome->terminal_status = "resumed_completed";
  } else if (reached_dur) {
    out_outcome->terminal_status = "duration_reached";
  } else {
    out_outcome->terminal_status = "completed";
  }
  return true;
}

struct Worker2Report {
  int      ok;
  uint64_t resumed_from_tokens;
  uint64_t final_tokens;
  uint64_t payload_checksum;
  uint64_t drain_violations;
  char     resumed_prefix_sha256[FS_SHA256_HEX_SIZE];
  char     final_prefix_sha256[FS_SHA256_HEX_SIZE];
};

bool run_controlled_restart_verification(const std::string&              fspack_path,
                                         int                             open_fd,
                                         uint64_t                        fd_offset,
                                         uint64_t                        fd_length,
                                         const fs_route_trace_t*         trace,
                                         const fs_route_replay_config_t& rcfg,
                                         const std::string&              ckpt_path,
                                         uint64_t                        total_tokens,
                                         const char*                     ref_mid_prefix_hex,
                                         const char*                     ref_final_prefix_hex,
                                         uint64_t                        ref_final_checksum,
                                         RestartVerification*            out_rv) {
  out_rv->performed         = true;
  out_rv->total_tokens      = total_tokens;
  out_rv->checkpoint_tokens = total_tokens / 2u;
  if (out_rv->checkpoint_tokens == 0u) out_rv->checkpoint_tokens = 1u;
  out_rv->worker_kill_signal        = "SIGKILL";
  out_rv->prefix_sha256_match       = false;
  out_rv->continuation_sha256_match = false;
  out_rv->passed                    = false;

  const uint64_t mid_tokens = out_rv->checkpoint_tokens;

  auto open_pack_for_child = [&]() -> fs_fspack_file_t* {
    fs_fspack_file_t* p = nullptr;
    if (open_fd >= 0) {
      if (fs_fspack_open_fd(open_fd, fd_offset, fd_length, 0, &p) != FS_OK) return nullptr;
    } else {
      if (fs_fspack_open(fspack_path.c_str(), &p) != FS_OK) return nullptr;
    }
    return p;
  };

  /* Worker 1: run to mid_tokens, write atomic checkpoint, signal ready, wait to be SIGKILLed. */
  int ready_pipe[2] = {-1, -1};
  if (pipe(ready_pipe) != 0) return false;

  std::fflush(nullptr);
  pid_t pid1 = fork();
  if (pid1 < 0) {
    close(ready_pipe[0]);
    close(ready_pipe[1]);
    return false;
  }
  if (pid1 == 0) {
    close(ready_pipe[0]);
    fs_fspack_file_t* p = open_pack_for_child();
    if (!p) _exit(10);
    BenchRunOutcome w1;
    const bool      ok = execute_benchmark_loop(p, trace, rcfg, mid_tokens, 0.0, ckpt_path,
                                                false, 0u, 0u, nullptr, &w1);
    fs_fspack_close(p);
    const char sig = ok ? 'R' : 'E';
    ssize_t wrc = write(ready_pipe[1], &sig, 1u);
    if (wrc != 1) _exit(11);
    close(ready_pipe[1]);
    if (!ok) _exit(11);
    /* Remain alive until parent sends controlled SIGKILL (safety timeout 10s). */
    for (int s = 0; s < 100; ++s) {
      usleep(100000);
    }
    _exit(12);
  }

  close(ready_pipe[1]);
  char    sig_byte = '\0';
  ssize_t rrc      = -1;
  do {
    rrc = read(ready_pipe[0], &sig_byte, 1u);
  } while (rrc < 0 && errno == EINTR);
  close(ready_pipe[0]);

  if (rrc != 1 || sig_byte != 'R') {
    (void)kill(pid1, SIGKILL);
    int st = 0;
    (void)wait_child_retry(pid1, &st);
    return false;
  }

  /* Controlled worker death via SIGKILL (NOT Android lmkd!). */
  (void)kill(pid1, SIGKILL);
  int st1 = 0;
  if (wait_child_retry(pid1, &st1) < 0 || !WIFSIGNALED(st1) || WTERMSIG(st1) != SIGKILL) {
    return false;
  }

  /* Verify on-disk atomic checkpoint before spawning Worker 2. */
  CheckpointData mid_ckpt;
  if (!load_checkpoint(ckpt_path, &mid_ckpt)) {
    return false;
  }
  const bool prefix_ok =
      (mid_ckpt.hdr.committed_tokens == mid_tokens) &&
      (std::strcmp(mid_ckpt.hdr.token_prefix_sha256, ref_mid_prefix_hex) == 0);
  out_rv->prefix_sha256_match = prefix_ok;

  /* Worker 2: fresh process opens .fspack, resumes from atomic checkpoint, finishes to total_tokens. */
  int res_pipe[2] = {-1, -1};
  if (pipe(res_pipe) != 0) return false;

  std::fflush(nullptr);
  pid_t pid2 = fork();
  if (pid2 < 0) {
    close(res_pipe[0]);
    close(res_pipe[1]);
    return false;
  }
  if (pid2 == 0) {
    close(res_pipe[0]);
    Worker2Report rep;
    std::memset(&rep, 0, sizeof(rep));

    CheckpointData pre;
    if (load_checkpoint(ckpt_path, &pre)) {
      rep.resumed_from_tokens = pre.hdr.committed_tokens;
      std::memcpy(rep.resumed_prefix_sha256, pre.hdr.token_prefix_sha256, FS_SHA256_HEX_SIZE);
    }
    fs_fspack_file_t* p = open_pack_for_child();
    if (p) {
      BenchRunOutcome w2;
      if (execute_benchmark_loop(p, trace, rcfg, total_tokens, 0.0, ckpt_path,
                                 true, 0u, 0u, nullptr, &w2)) {
        rep.ok               = 1;
        rep.final_tokens     = w2.tokens_committed;
        rep.payload_checksum = w2.replay.payload_checksum;
        rep.drain_violations = w2.replay.drain_violations;
        std::memcpy(rep.final_prefix_sha256, w2.token_prefix_sha256, FS_SHA256_HEX_SIZE);
      }
      fs_fspack_close(p);
    }
    (void)write_all_fd(res_pipe[1], &rep, sizeof(rep));
    close(res_pipe[1]);
    _exit(rep.ok ? 0 : 1);
  }

  close(res_pipe[1]);
  Worker2Report rep;
  std::memset(&rep, 0, sizeof(rep));
  const bool got_rep = read_all_fd(res_pipe[0], &rep, sizeof(rep));
  close(res_pipe[0]);

  int st2 = 0;
  if (wait_child_retry(pid2, &st2) < 0 || !WIFEXITED(st2) || WEXITSTATUS(st2) != 0 ||
      !got_rep || !rep.ok) {
    return false;
  }

  const bool cont_ok =
      (rep.resumed_from_tokens == mid_tokens) &&
      (rep.final_tokens == total_tokens) &&
      (rep.drain_violations == 0u) &&
      (std::strcmp(rep.resumed_prefix_sha256, ref_mid_prefix_hex) == 0) &&
      (std::strcmp(rep.final_prefix_sha256, ref_final_prefix_hex) == 0) &&
      (rep.payload_checksum == ref_final_checksum);
  out_rv->continuation_sha256_match = cont_ok;
  out_rv->passed                    = prefix_ok && cont_ok;
  return out_rv->passed;
}

/* =========================================================================
 * Result Card Formatters (JSON + Screenshot-Ready Markdown)
 * ========================================================================= */

double finite_or_zero(double v) { return std::isfinite(v) ? v : 0.0; }

std::string format_opt_double(bool has, double v) {
  if (!has) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.4f", finite_or_zero(v));
  return std::string(buf);
}

std::string format_opt_u64(bool has, uint64_t v) {
  if (!has) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
  return std::string(buf);
}

std::string format_result_json(const std::string&         run_id,
                               const std::string&         ts_utc,
                               fs_exec_lane_t             lane,
                               fs_exec_lane_t             lane_detected,
                               uint32_t                   uid,
                               const DeviceIdentity&      dev,
                               const std::string&         mode,
                               const std::string&         backend,
                               const std::string&         quant_label,
                               const BenchRunOutcome&     out,
                               const RestartVerification& rv) {
  char buf[16384];
  const std::string min1_s  = format_opt_double(out.has_min1, out.min_1_tok_s);
  const std::string min5_s  = format_opt_double(out.has_min5, out.min_5_tok_s);
  const std::string min10_s = format_opt_double(out.has_min10, out.min_10_tok_s);
  const std::string pss_s   = format_opt_u64(out.has_peak_pss, out.peak_pss_kib);
  const std::string ckpt_hash_json =
      (out.ckpt_state_sha256[0] != '\0')
          ? (std::string("\"") + out.ckpt_state_sha256 + "\"")
          : "null";
  const std::string kill_sig_json =
      rv.performed ? (std::string("\"") + json_escape(rv.worker_kill_signal) + "\"") : "null";

  const fs_route_replay_result_t& r = out.replay;
  const double                   j_elapsed_sec             = finite_or_zero(out.elapsed_sec);
  const double                   j_overall_tok_s           = finite_or_zero(out.overall_tok_s);
  const double                   j_hit_rate_pct            = finite_or_zero(r.hit_rate_pct);
  const double                   j_miss_bytes_per_token    = finite_or_zero(r.useful_miss_bytes_per_token);
  const double                   j_miss_p50                = finite_or_zero(r.miss_stall_p50_us);
  const double                   j_miss_p95                = finite_or_zero(r.miss_stall_p95_us);
  const double                   j_miss_p99                = finite_or_zero(r.miss_stall_p99_us);
  const double                   j_miss_max                = finite_or_zero(r.miss_stall_max_us);
  const double                   j_miss_mean               = finite_or_zero(r.miss_stall_mean_us);
  const double                   j_token_p50               = finite_or_zero(r.token_stall_p50_us);
  const double                   j_token_p95               = finite_or_zero(r.token_stall_p95_us);
  const double                   j_token_p99               = finite_or_zero(r.token_stall_p99_us);
  const double                   j_token_max               = finite_or_zero(r.token_stall_max_us);
  const double                   j_token_mean              = finite_or_zero(r.token_stall_mean_us);
  std::snprintf(
      buf, sizeof(buf),
      "{\n"
      "  \"schema_id\": \"freesched.fsbench_result_card.v1\",\n"
      "  \"schema_version\": \"1.0.0\",\n"
      "  \"run_id\": \"%s\",\n"
      "  \"timestamp_utc\": \"%s\",\n"
      "  \"lane\": \"%s\",\n"
      "  \"lane_auto_detected\": \"%s\",\n"
      "  \"uid\": %u,\n"
      "  \"device\": {\n"
      "    \"android_build_fingerprint\": \"%s\",\n"
      "    \"product_model\": \"%s\",\n"
      "    \"android_release\": \"%s\",\n"
      "    \"arch\": \"%s\"\n"
      "  },\n"
      "  \"workload\": {\n"
      "    \"mode\": \"%s\",\n"
      "    \"backend\": \"%s\",\n"
      "    \"quant_label\": \"%s\",\n"
      "    \"io_op\": \"%s\",\n"
      "    \"storage_class\": \"%s\",\n"
      "    \"cache_state\": \"%s\",\n"
      "    \"fadvise_requested\": %s,\n"
      "    \"fadvise_applied\": %s,\n"
      "    \"io_uring_probed\": false,\n"
      "    \"fspack_sha256\": \"%s\",\n"
      "    \"trace_sha256\": \"%s\",\n"
      "    \"num_experts\": %u,\n"
      "    \"expert_stride_bytes\": %llu,\n"
      "    \"top_k\": %u,\n"
      "    \"slot_count\": %u,\n"
      "    \"io_threads\": %u\n"
      "  },\n"
      "  \"metrics\": {\n"
      "    \"elapsed_sec\": %.6f,\n"
      "    \"tokens_committed\": %llu,\n"
      "    \"overall_tok_s\": %.4f,\n"
      "    \"min_1_tok_s\": %s,\n"
      "    \"min_5_tok_s\": %s,\n"
      "    \"min_10_tok_s\": %s,\n"
      "    \"terminal_status\": \"%s\",\n"
      "    \"peak_pss_kib\": %s,\n"
      "    \"peak_rss_kib\": %llu,\n"
      "    \"memory_metric_source\": \"%s\",\n"
      "    \"cache_hits\": %llu,\n"
      "    \"cache_misses\": %llu,\n"
      "    \"hit_rate_pct\": %.4f,\n"
      "    \"useful_miss_bytes\": %llu,\n"
      "    \"useful_miss_bytes_per_token\": %.4f,\n"
      "    \"drain_violations\": %llu,\n"
      "    \"miss_stall_us\": {\n"
      "      \"samples\": %llu,\n"
      "      \"p50\": %.3f,\n"
      "      \"p95\": %.3f,\n"
      "      \"p99\": %.3f,\n"
      "      \"max\": %.3f,\n"
      "      \"mean\": %.3f\n"
      "    },\n"
      "    \"token_stall_us\": {\n"
      "      \"samples\": %llu,\n"
      "      \"p50\": %.3f,\n"
      "      \"p95\": %.3f,\n"
      "      \"p99\": %.3f,\n"
      "      \"max\": %.3f,\n"
      "      \"mean\": %.3f\n"
      "    },\n"
      "    \"token_prefix_sha256\": \"%s\",\n"
      "    \"payload_checksum_hex\": \"%016llx\"\n"
      "  },\n"
      "  \"checkpoint\": {\n"
      "    \"enabled\": %s,\n"
      "    \"resumed\": %s,\n"
      "    \"committed_tokens\": %llu,\n"
      "    \"state_hash_sha256\": %s\n"
      "  },\n"
      "  \"restart_verification\": {\n"
      "    \"performed\": %s,\n"
      "    \"checkpoint_tokens\": %llu,\n"
      "    \"total_tokens\": %llu,\n"
      "    \"worker_kill_signal\": %s,\n"
      "    \"prefix_sha256_match\": %s,\n"
      "    \"continuation_sha256_match\": %s,\n"
      "    \"passed\": %s\n"
      "  },\n"
      "  \"disclaimers\": {\n"
      "    \"controlled_restart_not_lmkd\": true,\n"
      "    \"termux_not_embedding_apk_proof\": true,\n"
      "    \"no_kill_immunity_claimed\": true,\n"
      "    \"notes\": [\n"
      "      \"Controlled SIGKILL restart verifies atomic checkpoint/resume parity only and is NOT an Android lmkd/OOM proof.\",\n"
      "      \"Termux lane executes under Zygote app seccomp but is NOT a full embedding-APK proof.\",\n"
      "      \"No kill immunity or unverified speedup ratios are claimed; cache state and lane are reported as measured.\"\n"
      "    ]\n"
      "  }\n"
      "}\n",
      json_escape(run_id).c_str(),
      json_escape(ts_utc).c_str(),
      fs_exec_lane_name(lane),
      fs_exec_lane_name(lane_detected),
      uid,
      json_escape(dev.android_build_fingerprint).c_str(),
      json_escape(dev.product_model).c_str(),
      json_escape(dev.android_release).c_str(),
      json_escape(dev.arch).c_str(),
      json_escape(mode).c_str(),
      json_escape(backend).c_str(),
      json_escape(quant_label).c_str(),
      fs_replay_io_op_name(r.io_op),
      fs_storage_class_name(r.storage_class),
      fs_cache_state_name(r.cache_state),
      r.fadvise_requested ? "true" : "false",
      r.fadvise_applied ? "true" : "false",
      r.fspack_sha256,
      r.trace_sha256,
      r.num_experts,
      static_cast<unsigned long long>(r.expert_stride_bytes),
      r.top_k,
      r.slot_count,
      r.io_threads,
      j_elapsed_sec,
      static_cast<unsigned long long>(out.tokens_committed),
      j_overall_tok_s,
      min1_s.c_str(),
      min5_s.c_str(),
      min10_s.c_str(),
      json_escape(out.terminal_status).c_str(),
      pss_s.c_str(),
      static_cast<unsigned long long>(out.peak_rss_kib),
      json_escape(out.mem_source).c_str(),
      static_cast<unsigned long long>(r.cache_hits),
      static_cast<unsigned long long>(r.cache_misses),
      j_hit_rate_pct,
      static_cast<unsigned long long>(r.useful_miss_bytes),
      j_miss_bytes_per_token,
      static_cast<unsigned long long>(r.drain_violations),
      static_cast<unsigned long long>(r.miss_stall_samples),
      j_miss_p50,
      j_miss_p95,
      j_miss_p99,
      j_miss_max,
      j_miss_mean,
      static_cast<unsigned long long>(r.token_stall_samples),
      j_token_p50,
      j_token_p95,
      j_token_p99,
      j_token_max,
      j_token_mean,
      out.token_prefix_sha256,
      static_cast<unsigned long long>(r.payload_checksum),
      out.ckpt_enabled ? "true" : "false",
      out.ckpt_resumed ? "true" : "false",
      static_cast<unsigned long long>(out.ckpt_committed),
      ckpt_hash_json.c_str(),
      rv.performed ? "true" : "false",
      static_cast<unsigned long long>(rv.checkpoint_tokens),
      static_cast<unsigned long long>(rv.total_tokens),
      kill_sig_json.c_str(),
      rv.prefix_sha256_match ? "true" : "false",
      rv.continuation_sha256_match ? "true" : "false",
      rv.passed ? "true" : "false");
  return std::string(buf);
}

std::string format_result_markdown(const std::string&         run_id,
                                   const std::string&         ts_utc,
                                   fs_exec_lane_t             lane,
                                   uint32_t                   uid,
                                   const DeviceIdentity&      dev,
                                   const std::string&         mode,
                                   const std::string&         backend,
                                   const std::string&         quant_label,
                                   const BenchRunOutcome&     out,
                                   const RestartVerification& rv) {
  const fs_route_replay_result_t& r = out.replay;
  char                            buf[8192];

  auto fmt_min = [](bool has, double v) -> std::string {
    if (!has) return "n/a";
    char b[32];
    std::snprintf(b, sizeof(b), "%.2f tok/s", v);
    return std::string(b);
  };
  std::string mem_str;
  {
    char b[96];
    if (out.has_peak_pss) {
      std::snprintf(b, sizeof(b), "%.1f MiB PSS / %.1f MiB RSS (%s)",
                    static_cast<double>(out.peak_pss_kib) / 1024.0,
                    static_cast<double>(out.peak_rss_kib) / 1024.0,
                    out.mem_source.c_str());
    } else {
      std::snprintf(b, sizeof(b), "n/a PSS / %.1f MiB RSS (%s)",
                    static_cast<double>(out.peak_rss_kib) / 1024.0,
                    out.mem_source.c_str());
    }
    mem_str = b;
  }

  std::snprintf(
      buf, sizeof(buf),
      "# fsbench Result Card\n\n"
      "| Field | Value |\n"
      "|---|---|\n"
      "| Run ID | `%s` |\n"
      "| Timestamp (UTC) | `%s` |\n"
      "| Lane / UID | `%s` (UID `%u`) |\n"
      "| Device / Arch | `%s` / `%s` (Android `%s`) |\n"
      "| Build Fingerprint | `%s` |\n"
      "| Workload / Backend | `%s` / `%s` (`%s`, `%s`, `io_uring_probed=false`) |\n"
      "| Storage / Cache State | `%s` / `%s` (`fadvise_applied=%s`) |\n"
      "| Expert Layout | `%u` experts x `%.1f KiB` stride, `top_k=%u`, `slots=%u`, `io_threads=%u` |\n\n"
      "## Throughput, Memory & Route Replay Metrics\n\n"
      "| Metric | Measured |\n"
      "|---|---|\n"
      "| Terminal Status | `%s` (`%.2f s`, `%llu` tokens) |\n"
      "| Overall Throughput | `%.2f tok/s` |\n"
      "| Minute 1 / 5 / 10 | `%s` / `%s` / `%s` |\n"
      "| Peak Memory | `%s` |\n"
      "| LFU Cache Hit Rate | `%.2f%%` (`%llu` hits / `%llu` misses) |\n"
      "| Useful Miss Bytes / Token | `%.1f KiB/tok` (`%.2f MiB` total) |\n"
      "| Per-Miss Stall (p50 / p95 / p99 / max) | `%.1f` / `%.1f` / `%.1f` / `%.1f us` |\n"
      "| Per-Token Stall (p50 / p95 / p99 / max) | `%.1f` / `%.1f` / `%.1f` / `%.1f us` |\n"
      "| Drain Violations | `%llu` |\n\n"
      "## Determinism & Controlled Restart Verification\n\n"
      "| Check | Status |\n"
      "|---|---|\n"
      "| `.fspack` SHA-256 | `%.16s...` |\n"
      "| Route Trace SHA-256 | `%.16s...` |\n"
      "| Token Prefix SHA-256 | `%.16s...` |\n"
      "| Atomic Checkpoint | `enabled=%s`, `resumed=%s`, `committed_tokens=%llu` |\n"
      "| Controlled Restart (`--verify-restart`) | `performed=%s`, `passed=%s` (`%llu/%llu` tok, signal=`%s`) |\n\n"
      "## Honest Scope & Disclaimers\n\n"
      "- `controlled_restart_not_lmkd: true` — Controlled `SIGKILL` restart verifies atomic checkpoint/resume parity only; it is **not** an Android `lmkd`/OOM-killer proof.\n"
      "- `termux_not_embedding_apk_proof: true` — Termux runs under Zygote app seccomp but is **not** a full embedding-APK proof.\n"
      "- `no_kill_immunity_claimed: true` — No kill immunity or unverified speedup ratios are claimed.\n",
      run_id.c_str(),
      ts_utc.c_str(),
      fs_exec_lane_name(lane), uid,
      dev.product_model.c_str(), dev.arch.c_str(), dev.android_release.c_str(),
      dev.android_build_fingerprint.c_str(),
      mode.c_str(), backend.c_str(), quant_label.c_str(), fs_replay_io_op_name(r.io_op),
      fs_storage_class_name(r.storage_class), fs_cache_state_name(r.cache_state),
      r.fadvise_applied ? "true" : "false",
      r.num_experts, static_cast<double>(r.expert_stride_bytes) / 1024.0,
      r.top_k, r.slot_count, r.io_threads,
      out.terminal_status.c_str(), out.elapsed_sec,
      static_cast<unsigned long long>(out.tokens_committed),
      out.overall_tok_s,
      fmt_min(out.has_min1, out.min_1_tok_s).c_str(),
      fmt_min(out.has_min5, out.min_5_tok_s).c_str(),
      fmt_min(out.has_min10, out.min_10_tok_s).c_str(),
      mem_str.c_str(),
      r.hit_rate_pct,
      static_cast<unsigned long long>(r.cache_hits),
      static_cast<unsigned long long>(r.cache_misses),
      r.useful_miss_bytes_per_token / 1024.0,
      static_cast<double>(r.useful_miss_bytes) / 1048576.0,
      r.miss_stall_p50_us, r.miss_stall_p95_us, r.miss_stall_p99_us, r.miss_stall_max_us,
      r.token_stall_p50_us, r.token_stall_p95_us, r.token_stall_p99_us, r.token_stall_max_us,
      static_cast<unsigned long long>(r.drain_violations),
      r.fspack_sha256,
      r.trace_sha256,
      out.token_prefix_sha256,
      out.ckpt_enabled ? "true" : "false",
      out.ckpt_resumed ? "true" : "false",
      static_cast<unsigned long long>(out.ckpt_committed),
      rv.performed ? "true" : "false",
      rv.passed ? "true" : "false",
      static_cast<unsigned long long>(rv.checkpoint_tokens),
      static_cast<unsigned long long>(rv.total_tokens),
      rv.performed ? rv.worker_kill_signal.c_str() : "none");
  return std::string(buf);
}

bool write_string_file(const std::string& path, const std::string& content) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) return false;
  const size_t nw = std::fwrite(content.data(), 1u, content.size(), fp);
  return (nw == content.size()) && (std::fclose(fp) == 0);
}

void print_usage(const char* prog) {
  std::fprintf(
      stderr,
      "Usage: %s [options]\n"
      "Workload (choose --synthetic OR --fspack/--fd + --trace):\n"
      "  --synthetic                  Self-contained synthetic .fspack + Zipf route trace\n"
      "  --experts <N>                Synthetic expert count (default 128)\n"
      "  --expert-kib <N>             Synthetic expert size in KiB (default 256)\n"
      "  --top-k <N>                  Routed experts per token (default 8)\n"
      "  --tokens <N>                 Token count (default 128 if --duration-sec 0)\n"
      "  --duration-sec <N>           Wall-clock run duration in seconds (0 = token count)\n"
      "  --fspack <path>              Existing .fspack shard path\n"
      "  --fd <num>                   Existing seekable .fspack fd\n"
      "  --offset <u64>               Byte offset inside --fd (default 0)\n"
      "  --length <u64>               Byte length inside --fd\n"
      "  --trace <path>               Route trace file\n"
      "Streaming & Tagging:\n"
      "  --slots <N>                  LFU cache slots (default 24)\n"
      "  --io-threads <N>             Bounded pread/preadv pool threads (default 4)\n"
      "  --io-op pread|preadv         64-bit I/O syscall (default pread)\n"
      "  --lane auto|adb_shell|termux_app|host_cli\n"
      "  --storage-class auto|app_private|saf_fd|host_path\n"
      "  --cache-state first_pass_unknown_residency|warm_repeat|fadvise_dontneed\n"
      "  --quant <label>              Quant label for result card (default fspack_raw)\n"
      "  --backend <label>            Backend label (default freesched_<io_op>_pool)\n"
      "  --work-dir <dir>             Working directory for synthetic temp files\n"
      "  --seed <u64>                 Deterministic PRNG seed\n"
      "Checkpointing & Controlled Restart:\n"
      "  --checkpoint <path>          Atomic checkpoint file path\n"
      "  --checkpoint-every <N>       Save atomic checkpoint every N tokens\n"
      "  --resume                     Resume from existing --checkpoint file\n"
      "  --verify-restart             Fork worker, SIGKILL after checkpoint, verify resume parity\n"
      "Output:\n"
      "  --out-json <path>            Write JSON result card\n"
      "  --out-md <path>              Write screenshot-ready Markdown result card\n"
      "  --json                       Print JSON card to stdout\n",
      prog);
}

} /* namespace */

int main(int argc, char** argv) {
  bool        synthetic          = false;
  uint32_t    n_experts          = 128u;
  uint32_t    expert_kib         = 256u;
  uint32_t    top_k              = 8u;
  uint64_t    target_tokens      = 0u;
  double      duration_sec       = 0.0;
  uint64_t    seed               = 0x20261128F5BEULL;

  std::string fspack_path;
  std::string trace_path;
  int         fd_num             = -1;
  bool        has_fd             = false;
  uint64_t    fd_offset          = 0u;
  uint64_t    fd_length          = 0u;
  bool        has_fd_length      = false;

  std::string lane_arg           = "auto";
  std::string storage_arg        = "auto";
  std::string quant_label        = "fspack_raw";
  std::string backend_label;
  std::string work_dir;

  std::string ckpt_path;
  uint64_t    ckpt_every         = 0u;
  bool        resume_flag        = false;
  bool        verify_restart     = false;

  std::string out_json_path;
  std::string out_md_path;
  bool        print_json_stdout  = false;

  fs_route_replay_config_t rcfg = fs_route_replay_config_default();

  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(arg, "--synthetic") == 0) {
      synthetic = true;
    } else if (std::strcmp(arg, "--experts") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > FS_MOE_MAX_EXPERTS) {
        std::fprintf(stderr, "ERROR: invalid --experts\n");
        return 2;
      }
      n_experts = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--expert-kib") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u) {
        std::fprintf(stderr, "ERROR: invalid --expert-kib\n");
        return 2;
      }
      expert_kib = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--top-k") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > FS_MOE_MAX_TOP_K) {
        std::fprintf(stderr, "ERROR: invalid --top-k\n");
        return 2;
      }
      top_k = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--tokens") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &target_tokens) || target_tokens == 0u) {
        std::fprintf(stderr, "ERROR: invalid --tokens\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--duration-sec") == 0 && i + 1 < argc) {
      char* end    = nullptr;
      errno        = 0;
      duration_sec = std::strtod(argv[++i], &end);
      if (errno != 0 || !end || *end != '\0' || duration_sec < 0.0) {
        std::fprintf(stderr, "ERROR: invalid --duration-sec\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--seed") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &seed)) {
        std::fprintf(stderr, "ERROR: invalid --seed\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--fspack") == 0 && i + 1 < argc) {
      fspack_path = argv[++i];
    } else if (std::strcmp(arg, "--fd") == 0 && i + 1 < argc) {
      if (!parse_i32(argv[++i], &fd_num) || fd_num < 0) {
        std::fprintf(stderr, "ERROR: invalid --fd\n");
        return 2;
      }
      has_fd = true;
    } else if (std::strcmp(arg, "--offset") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &fd_offset)) {
        std::fprintf(stderr, "ERROR: invalid --offset\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--length") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &fd_length) || fd_length == 0u) {
        std::fprintf(stderr, "ERROR: invalid --length\n");
        return 2;
      }
      has_fd_length = true;
    } else if (std::strcmp(arg, "--trace") == 0 && i + 1 < argc) {
      trace_path = argv[++i];
    } else if (std::strcmp(arg, "--slots") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u) {
        std::fprintf(stderr, "ERROR: invalid --slots\n");
        return 2;
      }
      rcfg.slot_count = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--io-threads") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > 16u) {
        std::fprintf(stderr, "ERROR: invalid --io-threads (1..16)\n");
        return 2;
      }
      rcfg.io_threads = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--io-op") == 0 && i + 1 < argc) {
      if (!fs_replay_io_op_parse(argv[++i], &rcfg.io_op)) {
        std::fprintf(stderr, "ERROR: invalid --io-op (pread|preadv)\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--lane") == 0 && i + 1 < argc) {
      lane_arg = argv[++i];
    } else if (std::strcmp(arg, "--storage-class") == 0 && i + 1 < argc) {
      storage_arg = argv[++i];
    } else if (std::strcmp(arg, "--cache-state") == 0 && i + 1 < argc) {
      if (!fs_cache_state_parse(argv[++i], &rcfg.cache_state)) {
        std::fprintf(stderr, "ERROR: invalid --cache-state\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--quant") == 0 && i + 1 < argc) {
      quant_label = argv[++i];
    } else if (std::strcmp(arg, "--backend") == 0 && i + 1 < argc) {
      backend_label = argv[++i];
    } else if (std::strcmp(arg, "--work-dir") == 0 && i + 1 < argc) {
      work_dir = argv[++i];
    } else if (std::strcmp(arg, "--checkpoint") == 0 && i + 1 < argc) {
      ckpt_path = argv[++i];
    } else if (std::strcmp(arg, "--checkpoint-every") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &ckpt_every)) {
        std::fprintf(stderr, "ERROR: invalid --checkpoint-every\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--resume") == 0) {
      resume_flag = true;
    } else if (std::strcmp(arg, "--verify-restart") == 0) {
      verify_restart = true;
    } else if (std::strcmp(arg, "--out-json") == 0 && i + 1 < argc) {
      out_json_path = argv[++i];
    } else if (std::strcmp(arg, "--out-md") == 0 && i + 1 < argc) {
      out_md_path = argv[++i];
    } else if (std::strcmp(arg, "--json") == 0) {
      print_json_stdout = true;
    } else {
      std::fprintf(stderr, "ERROR: unknown or incomplete option: %s\n", arg);
      print_usage(argv[0]);
      return 2;
    }
  }

  /* Lane detection & strict anti-mixing enforcement. */
  const fs_exec_lane_t detected_lane = detect_lane();
  fs_exec_lane_t       active_lane   = detected_lane;
  if (lane_arg != "auto") {
    if (!fs_exec_lane_parse(lane_arg.c_str(), &active_lane)) {
      std::fprintf(stderr, "ERROR: invalid --lane '%s'\n", lane_arg.c_str());
      return 2;
    }
    if ((detected_lane == FS_LANE_TERMUX_APP && active_lane == FS_LANE_ADB_SHELL) ||
        (detected_lane == FS_LANE_ADB_SHELL && active_lane == FS_LANE_TERMUX_APP)) {
      std::fprintf(stderr,
                   "ERROR: lane mismatch: detected=%s requested=%s "
                   "(adb_shell UID 2000 and termux_app Zygote seccomp lanes must never be mixed)\n",
                   fs_exec_lane_name(detected_lane), fs_exec_lane_name(active_lane));
      return 2;
    }
  }
  rcfg.lane = active_lane;

  if (storage_arg == "auto") {
    if (has_fd) {
      rcfg.storage_class = FS_STORAGE_SAF_FD;
    } else if (active_lane == FS_LANE_HOST_CLI) {
      rcfg.storage_class = FS_STORAGE_HOST_PATH;
    } else {
      rcfg.storage_class = FS_STORAGE_APP_PRIVATE;
    }
  } else if (!fs_storage_class_parse(storage_arg.c_str(), &rcfg.storage_class)) {
    std::fprintf(stderr, "ERROR: invalid --storage-class '%s'\n", storage_arg.c_str());
    return 2;
  }

  if (backend_label.empty()) {
    backend_label = std::string("freesched_") + fs_replay_io_op_name(rcfg.io_op) + "_pool";
  }

  if (work_dir.empty()) {
    work_dir = default_work_dir(active_lane);
  }

  if (resume_flag && ckpt_path.empty()) {
    std::fprintf(stderr, "ERROR: --resume requires --checkpoint <path>\n");
    return 2;
  }

  if (!synthetic && fspack_path.empty() && !has_fd) {
    /* Default to synthetic mode when no artifact is specified for true one-liner ergonomics. */
    synthetic = true;
  }
  if (!synthetic && has_fd && !has_fd_length) {
    std::fprintf(stderr, "ERROR: --fd requires --length <u64>\n");
    return 2;
  }
  if (!synthetic && trace_path.empty()) {
    std::fprintf(stderr, "ERROR: artifact mode requires --trace <path>\n");
    return 2;
  }

  std::string temp_fspack_path;
  std::string temp_ckpt_path;
  auto cleanup_temps = [&]() {
    if (!temp_fspack_path.empty()) unlink(temp_fspack_path.c_str());
    if (!temp_ckpt_path.empty()) unlink(temp_ckpt_path.c_str());
  };

  fs_fspack_file_t* pack = nullptr;
  fs_route_trace_t  trace;
  std::memset(&trace, 0, sizeof(trace));

  if (synthetic) {
    if (top_k > n_experts) {
      std::fprintf(stderr, "ERROR: --top-k (%u) exceeds --experts (%u)\n", top_k, n_experts);
      return 2;
    }
    if (mkdir(work_dir.c_str(), 0755) != 0 && errno != EEXIST) {
      std::fprintf(stderr, "ERROR: cannot create work-dir %s\n", work_dir.c_str());
      return 1;
    }
    temp_fspack_path = work_dir + "/fsbench_syn_" + std::to_string(getpid()) + ".fspack";
    if (pack_synthetic_fspack(temp_fspack_path, n_experts, expert_kib, seed) != FS_OK) {
      std::fprintf(stderr, "ERROR: failed to pack synthetic .fspack\n");
      cleanup_temps();
      return 1;
    }
    fspack_path = temp_fspack_path;
    if (fs_fspack_open(fspack_path.c_str(), &pack) != FS_OK) {
      std::fprintf(stderr, "ERROR: failed to open synthetic .fspack\n");
      cleanup_temps();
      return 1;
    }
    const uint32_t trace_len =
        (target_tokens > 0u && target_tokens <= 4096u) ? static_cast<uint32_t>(target_tokens) : 256u;
    if (fs_route_trace_generate_synthetic(trace_len, n_experts, top_k, seed, 1.15, &trace) !=
        FS_OK) {
      std::fprintf(stderr, "ERROR: failed to generate synthetic route trace\n");
      fs_fspack_close(pack);
      cleanup_temps();
      return 1;
    }
    if (target_tokens == 0u && duration_sec <= 0.0) {
      target_tokens = 128u;
    }
  } else {
    const fs_status_t orc = has_fd
                                ? fs_fspack_open_fd(fd_num, fd_offset, fd_length, 0, &pack)
                                : fs_fspack_open(fspack_path.c_str(), &pack);
    if (orc != FS_OK) {
      std::fprintf(stderr, "ERROR: failed to open .fspack (%s)\n", fs_status_string(orc));
      return 1;
    }
    if (fs_route_trace_load_file(trace_path.c_str(), &trace) != FS_OK) {
      std::fprintf(stderr, "ERROR: failed to load trace %s\n", trace_path.c_str());
      fs_fspack_close(pack);
      return 1;
    }
    if (target_tokens == 0u && duration_sec <= 0.0) {
      target_tokens = trace.num_tokens;
    }
  }

  /* Execute primary benchmark pass (single-threaded after completion so fork() is 100% safe!). */
  BenchRunOutcome outcome;
  char            mid_prefix_hex[FS_SHA256_HEX_SIZE];
  std::memset(mid_prefix_hex, 0, sizeof(mid_prefix_hex));
  const uint64_t verify_total_toks =
      (target_tokens >= 4u) ? target_tokens : (trace.num_tokens >= 4u ? trace.num_tokens : 16u);
  const uint64_t mid_capture =
      (verify_restart && !resume_flag && duration_sec <= 0.0) ? (verify_total_toks / 2u) : 0u;

  const bool run_ok = execute_benchmark_loop(
      pack, &trace, rcfg, target_tokens, duration_sec,
      ckpt_path, resume_flag, ckpt_every, mid_capture, mid_prefix_hex, &outcome);
  if (!run_ok) {
    std::fprintf(stderr, "ERROR: benchmark execution failed\n");
    fs_route_trace_free(&trace);
    fs_fspack_close(pack);
    cleanup_temps();
    return 1;
  }

  /* Optional controlled SIGKILL worker restart parity check. */
  RestartVerification rv;
  if (verify_restart) {
    /* If primary run used duration_sec or resume, compute deterministic reference hashes first. */
    char     ref_mid[FS_SHA256_HEX_SIZE];
    char     ref_fin[FS_SHA256_HEX_SIZE];
    uint64_t ref_cksum = outcome.replay.payload_checksum;
    uint64_t rv_total  = outcome.tokens_committed;

    if (mid_capture > 0u && mid_prefix_hex[0] != '\0') {
      std::memcpy(ref_mid, mid_prefix_hex, FS_SHA256_HEX_SIZE);
      std::memcpy(ref_fin, outcome.token_prefix_sha256, FS_SHA256_HEX_SIZE);
    } else {
      rv_total = std::min<uint64_t>(verify_total_toks, 64u);
      if (rv_total < 4u) rv_total = 4u;
      BenchRunOutcome ref_out;
      if (!execute_benchmark_loop(pack, &trace, rcfg, rv_total, 0.0, "", false, 0u,
                                  rv_total / 2u, ref_mid, &ref_out)) {
        std::fprintf(stderr, "ERROR: reference pass for --verify-restart failed\n");
        fs_route_trace_free(&trace);
        fs_fspack_close(pack);
        cleanup_temps();
        return 1;
      }
      std::memcpy(ref_fin, ref_out.token_prefix_sha256, FS_SHA256_HEX_SIZE);
      ref_cksum = ref_out.replay.payload_checksum;
    }

    std::string rv_ckpt = ckpt_path;
    if (rv_ckpt.empty()) {
      temp_ckpt_path = work_dir + "/fsbench_rv_" + std::to_string(getpid()) + ".ckpt";
      rv_ckpt        = temp_ckpt_path;
    }

    const bool rv_ok = run_controlled_restart_verification(
        fspack_path, has_fd ? fd_num : -1, fd_offset, fd_length, &trace, rcfg, rv_ckpt,
        rv_total, ref_mid, ref_fin, ref_cksum, &rv);
    if (!rv_ok) {
      std::fprintf(stderr, "ERROR: controlled restart verification FAILED\n");
      fs_route_trace_free(&trace);
      fs_fspack_close(pack);
      cleanup_temps();
      return 1;
    }
  }

  fs_route_trace_free(&trace);
  fs_fspack_close(pack);
  cleanup_temps();

  const DeviceIdentity dev = probe_device_identity();
  char                 ts_utc[FS_TIMESTAMP_MAX];
  format_utc_now(ts_utc);
  const std::string run_id =
      std::string("fsb-") + std::string(outcome.replay.run_id).substr(0u, 52u);
  const std::string mode_str = synthetic ? "synthetic" : "artifact";

  const std::string json_out = format_result_json(
      run_id, ts_utc, active_lane, detected_lane, static_cast<uint32_t>(getuid()),
      dev, mode_str, backend_label, quant_label, outcome, rv);
  const std::string md_out = format_result_markdown(
      run_id, ts_utc, active_lane, static_cast<uint32_t>(getuid()),
      dev, mode_str, backend_label, quant_label, outcome, rv);

  if (!out_json_path.empty() && !write_string_file(out_json_path, json_out)) {
    std::fprintf(stderr, "ERROR: failed to write %s\n", out_json_path.c_str());
    return 1;
  }
  if (!out_md_path.empty() && !write_string_file(out_md_path, md_out)) {
    std::fprintf(stderr, "ERROR: failed to write %s\n", out_md_path.c_str());
    return 1;
  }

  if (print_json_stdout) {
    std::fwrite(json_out.data(), 1u, json_out.size(), stdout);
  } else if (out_json_path.empty() && out_md_path.empty()) {
    std::fwrite(md_out.data(), 1u, md_out.size(), stdout);
  }

  return (outcome.replay.drain_violations == 0u) ? 0 : 1;
}
