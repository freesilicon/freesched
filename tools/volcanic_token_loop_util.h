/*
 * volcanic_token_loop_util - Clean-room helpers for the multi-layer GPU<->EdgeTPU
 * token decode loop benchmark (tools/volcanic_tpu_token_loop_bench.cpp).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Header-only so host unit tests can exercise every helper deterministically:
 *   - Deterministic xorshift64 PRNG + nearest-rank percentiles + parity.
 *   - /proc/self/status voluntary/nonvoluntary context-switch sampling with a
 *     getrusage(RUSAGE_SELF) all-threads companion (and fallback off Linux).
 *   - On-device power monitor (ODPM) IIO energy_value parsing, rail
 *     classification (GPU / TPU / all-rails VSYS proxy) and before/after deltas.
 *   - Inter-IP fence (IIF) abstraction over the google,iif /dev/iif UAPI with
 *     three runtime backends:
 *       * FS_IIF_BACKEND_SW_EMULATED: deterministic in-process fence table
 *         (multi-signaler counting, error propagation, never blocks).
 *       * FS_IIF_BACKEND_KERNEL: /dev/iif character device driven through
 *         FS_IIF_CREATE_FENCE (on the node) and FS_IIF_FENCE_SUBMIT_SIGNALER /
 *         FS_IIF_FENCE_SIGNAL (on the returned IIF fence fd), with per-request
 *         runtime overrides. The IIF fence fd (anon_inode:iif_file) is
 *         pollable but is NOT a sync_file: SYNC_IOC_FILE_INFO fails with
 *         ENOTTY and Vulkan SYNC_FD import rejects it. FS_IIF_FENCE_BRIDGE_DMA
 *         returns a new, owned sync_file fd whose dma_fence tracks the IIF
 *         fence; that bridged fd is what GPU queues import.
 *       * FS_IIF_BACKEND_NONE: graceful runtime detection failure
 *         (missing node, EACCES, ENOTTY/EINVAL ABI mismatch) -> arm degrades.
 *   - sync_file handoff verification. Real kernel sync_file fds always run
 *     SYNC_IOC_FILE_INFO and require status == 1, so an errored producer fence
 *     (POLLIN with status < 0) is never consumed. Software-mock stand-in fds
 *     (pipe/eventfd) are a separate mode: poll() readiness only, and the ioctl
 *     is not issued (Android shell SELinux returns EACCES for it on a pipe).
 *   - NNAPI TENSOR_QUANT8_ASYMM calibration / quantize / 1x1 CONV_2D reference
 *     helpers shared by the EdgeTPU NNAPI stage, the GPU bridge shaders and
 *     the host mock.
 *
 * IIF UAPI note: request numbers and argument layouts follow the google,iif
 * kernel UAPI (ioctl type 'i'); their _IO/_IOR/_IOWR encodings are checked
 * with static_asserts on Linux. iif_probe() reports the errno of every step so
 * on-device runs confirm the live kernel accepts them before r_iif chains a
 * dma_iif_fence into the GPU queue.
 */
#ifndef FREESCHED_VOLCANIC_TOKEN_LOOP_UTIL_H_
#define FREESCHED_VOLCANIC_TOKEN_LOOP_UTIL_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/ioctl.h>
#endif

namespace fs_tokloop {

/* =========================================================================
 * Deterministic PRNG & statistics
 * ========================================================================= */

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  /* Uniform in [0, 1) with 53-bit resolution. */
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  /* Uniform in [-1, 1). */
  float symmetric() { return static_cast<float>(uniform() * 2.0 - 1.0); }
};

/* Nearest-rank percentile (p in [0, 100]); returns 0 for empty input. */
inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  if (p <= 0.0) return v.front();
  if (p >= 100.0) return v.back();
  size_t rank = static_cast<size_t>(std::ceil((p / 100.0) * static_cast<double>(v.size())));
  if (rank == 0u) rank = 1u;
  if (rank > v.size()) rank = v.size();
  return v[rank - 1u];
}

inline double mean(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0.0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

struct Parity {
  double cos;
  double max_abs_err;
  double rmse;
};

/*
 * JSON has no inf/nan literals. Parity failures deliberately produce non-finite
 * diagnostics (max_abs_err = inf on NaN), so every floating JSON field goes
 * through this: finite values use `fmt`, anything else becomes null.
 */
inline std::string json_finite_or_null(double v, const char* fmt = "%.9g") {
  if (!std::isfinite(v)) return "null";
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), fmt, v);
  if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) return "null";
  return std::string(buf);
}

/*
 * Temporary directory usable on host Linux/macOS and on a stock Android shell
 * (no /tmp there): $TMPDIR, then /data/local/tmp when writable, then /tmp.
 */
inline std::string fs_temp_dir() {
  const char* t = std::getenv("TMPDIR");
  if (t != nullptr && *t != '\0' && access(t, W_OK | X_OK) == 0) return std::string(t);
  if (access("/data/local/tmp", W_OK | X_OK) == 0) return "/data/local/tmp";
  return "/tmp";
}

inline Parity parity_f32_vs_f64(const float* got, const double* ref, size_t n) {
  Parity p{1.0, 0.0, 0.0};
  double dot = 0.0, gg = 0.0, rr = 0.0, se = 0.0, mx = 0.0;
  bool nan_seen = false;
  for (size_t i = 0u; i < n; ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = ref[i];
    const double e = std::fabs(g - r);
    if (std::isnan(e)) nan_seen = true;
    if (e > mx) mx = e;
    se += e * e;
    dot += g * r;
    gg += g * g;
    rr += r * r;
  }
  const double denom = std::sqrt(gg * rr);
  p.cos = (denom > 1e-300) ? dot / denom : ((gg == 0.0 && rr == 0.0) ? 1.0 : 0.0);
  if (nan_seen || std::isnan(p.cos)) {
    p.cos = 0.0;
    mx = INFINITY;
  }
  p.max_abs_err = mx;
  p.rmse = (n > 0u) ? std::sqrt(se / static_cast<double>(n)) : 0.0;
  return p;
}

/* =========================================================================
 * CPU context-switch sampling
 * ========================================================================= */

struct CtxSwitchSample {
  int64_t voluntary;        /* /proc/self/status voluntary_ctxt_switches (or rusage fallback) */
  int64_t nonvoluntary;     /* /proc/self/status nonvoluntary_ctxt_switches (or rusage fallback) */
  int64_t ru_voluntary;     /* getrusage(RUSAGE_SELF).ru_nvcsw (all threads) */
  int64_t ru_nonvoluntary;  /* getrusage(RUSAGE_SELF).ru_nivcsw (all threads) */
  int     from_proc_status; /* 1 if voluntary/nonvoluntary came from /proc/self/status */
};

/* Parses the two ctxt-switch counters out of /proc/<pid>/status text. */
inline bool parse_proc_status_ctxt(const char* text, int64_t* out_vol, int64_t* out_nonvol) {
  if (!text || !out_vol || !out_nonvol) return false;
  static const char kVol[] = "voluntary_ctxt_switches:";
  static const char kNon[] = "nonvoluntary_ctxt_switches:";
  bool have_vol = false, have_non = false;
  const char* line = text;
  while (*line != '\0') {
    if (std::strncmp(line, kVol, sizeof(kVol) - 1u) == 0) {
      *out_vol = static_cast<int64_t>(std::strtoll(line + sizeof(kVol) - 1u, nullptr, 10));
      have_vol = true;
    } else if (std::strncmp(line, kNon, sizeof(kNon) - 1u) == 0) {
      *out_nonvol = static_cast<int64_t>(std::strtoll(line + sizeof(kNon) - 1u, nullptr, 10));
      have_non = true;
    }
    const char* nl = std::strchr(line, '\n');
    if (!nl) break;
    line = nl + 1;
  }
  return have_vol && have_non;
}

inline bool read_small_file(const char* path, std::string* out, size_t cap = 65536u) {
  out->clear();
  FILE* f = std::fopen(path, "r");
  if (!f) return false;
  char buf[4096];
  size_t n = 0u;
  while ((n = std::fread(buf, 1u, sizeof(buf), f)) > 0u) {
    out->append(buf, n);
    if (out->size() >= cap) break;
  }
  std::fclose(f);
  return true;
}

inline CtxSwitchSample sample_ctx_switches(const char* proc_status_path = "/proc/self/status") {
  CtxSwitchSample s{};
  struct rusage ru;
  std::memset(&ru, 0, sizeof(ru));
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    s.ru_voluntary = static_cast<int64_t>(ru.ru_nvcsw);
    s.ru_nonvoluntary = static_cast<int64_t>(ru.ru_nivcsw);
  }
  std::string text;
  int64_t vol = 0, nonvol = 0;
  if (proc_status_path && read_small_file(proc_status_path, &text) &&
      parse_proc_status_ctxt(text.c_str(), &vol, &nonvol)) {
    s.voluntary = vol;
    s.nonvoluntary = nonvol;
    s.from_proc_status = 1;
  } else {
    s.voluntary = s.ru_voluntary;
    s.nonvoluntary = s.ru_nonvoluntary;
    s.from_proc_status = 0;
  }
  return s;
}

/* =========================================================================
 * ODPM (IIO on-device power monitor) energy sampling
 * ========================================================================= */

struct OdpmRail {
  std::string name;   /* rail name between [] */
  int64_t     energy = 0; /* raw accumulated energy counter (default unit: microjoules) */
};

/* One IIO device's energy_value sample. timestamp_ms is the leading `t=<ms>` line. */
struct OdpmReading {
  std::string device; /* e.g. "iio:device0" */
  uint64_t    timestamp_ms = 0;
  bool        has_timestamp = false;
  std::vector<OdpmRail> rails;
};

using OdpmSnapshot = std::vector<OdpmReading>;

enum OdpmClass { ODPM_CLASS_OTHER = 0, ODPM_CLASS_GPU = 1, ODPM_CLASS_TPU = 2 };

inline OdpmClass odpm_classify(const std::string& rail_name) {
  std::string up(rail_name);
  for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (up.find("G3D") != std::string::npos || up.find("GPU") != std::string::npos) return ODPM_CLASS_GPU;
  if (up.find("TPU") != std::string::npos) return ODPM_CLASS_TPU;
  return ODPM_CLASS_OTHER;
}

/* First line of energy_value: `t=<uint64>` device snapshot time in milliseconds. */
inline bool parse_odpm_snapshot_timestamp(const std::string& line, uint64_t* ts) {
  if (!ts || line.size() < 3u || line[0] != 't' || line[1] != '=') return false;
  const char* num = line.c_str() + 2;
  char* endp = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(num, &endp, 10);
  if (endp == num || *endp != '\0' || errno == ERANGE) return false;
  *ts = static_cast<uint64_t>(v);
  return true;
}

/*
 * Parses energy_value text into one device reading.
 * The first line may be `t=<ms>` and is retained as OdpmReading::timestamp_ms.
 * Accepted channel line shape:
 *   CH<n>(T=<timestamp>)[<RAIL_NAME>], <energy>
 */
inline int parse_odpm_energy_text(const char* text, const char* device, OdpmReading* out) {
  if (!text || !out) return 0;
  out->device = device ? device : "";
  out->timestamp_ms = 0;
  out->has_timestamp = false;
  out->rails.clear();
  int added = 0;
  bool first = true;
  const char* line = text;
  while (*line != '\0') {
    const char* nl = std::strchr(line, '\n');
    const size_t len = nl ? static_cast<size_t>(nl - line) : std::strlen(line);
    std::string l(line, len);
    if (!l.empty() && l.back() == '\r') l.pop_back();
    if (first) {
      first = false;
      uint64_t ts = 0;
      if (parse_odpm_snapshot_timestamp(l, &ts)) {
        out->timestamp_ms = ts;
        out->has_timestamp = true;
      }
    }
    if (l.size() > 2u && l[0] == 'C' && l[1] == 'H') {
      const size_t lb = l.find('[');
      const size_t rb = (lb == std::string::npos) ? std::string::npos : l.find(']', lb + 1u);
      if (lb != std::string::npos && rb != std::string::npos) {
        const size_t comma = l.find(',', rb);
        if (comma != std::string::npos) {
          char* endp = nullptr;
          const char* num = l.c_str() + comma + 1u;
          const long long v = std::strtoll(num, &endp, 10);
          if (endp != num) {
            OdpmRail r;
            r.name = l.substr(lb + 1u, rb - lb - 1u);
            r.energy = static_cast<int64_t>(v);
            out->rails.push_back(r);
            ++added;
          }
        }
      }
    }
    if (!nl) break;
    line = nl + 1;
  }
  return added;
}

/* Reads <iio_root>/iio:device<N>/energy_value for every IIO device. */
inline int odpm_read_all(const char* iio_root, OdpmSnapshot* out) {
  out->clear();
  if (!iio_root) return 0;
  DIR* d = opendir(iio_root);
  if (!d) return 0;
  std::vector<std::string> devs;
  while (struct dirent* e = readdir(d)) {
    if (std::strncmp(e->d_name, "iio:device", 10) == 0) devs.emplace_back(e->d_name);
  }
  closedir(d);
  std::sort(devs.begin(), devs.end());
  int total = 0;
  std::string text;
  for (const std::string& dev : devs) {
    const std::string p = std::string(iio_root) + "/" + dev + "/energy_value";
    OdpmReading reading;
    if (read_small_file(p.c_str(), &text)) {
      total += parse_odpm_energy_text(text.c_str(), dev.c_str(), &reading);
      out->push_back(reading);
    }
  }
  return total;
}

struct OdpmDelta {
  bool   available;
  int    rails;
  double gpu_j;
  double tpu_j;
  double total_j; /* sum over every measured rail (VSYS-side proxy) */
  int    gpu_rails;
  int    tpu_rails;
};

inline OdpmDelta odpm_delta(const OdpmSnapshot& before, const OdpmSnapshot& after, double unit_to_joule) {
  OdpmDelta dl{};
  bool any_stale = false, gpu_stale = false, tpu_stale = false;
  for (const OdpmReading& a : after) {
    const OdpmReading* bdev = nullptr;
    for (const OdpmReading& b : before) {
      if (a.device == b.device) {
        bdev = &b;
        break;
      }
    }
    if (!bdev) continue;
    /* A repeated or missing `t=` means the driver handed back a cached sample. */
    const bool stale = !a.has_timestamp || !bdev->has_timestamp || a.timestamp_ms <= bdev->timestamp_ms;
    for (const OdpmRail& ar : a.rails) {
      const OdpmRail* br = nullptr;
      for (const OdpmRail& b : bdev->rails) {
        if (ar.name == b.name) {
          br = &b;
          break;
        }
      }
      if (!br) continue;
      dl.rails += 1;
      const OdpmClass cls = odpm_classify(ar.name);
      if (stale) {
        any_stale = true;
        if (cls == ODPM_CLASS_GPU) {
          gpu_stale = true;
          dl.gpu_rails += 1;
        } else if (cls == ODPM_CLASS_TPU) {
          tpu_stale = true;
          dl.tpu_rails += 1;
        }
        continue;
      }
      const double j = static_cast<double>(ar.energy - br->energy) * unit_to_joule;
      dl.total_j += j;
      switch (cls) {
        case ODPM_CLASS_GPU:
          dl.gpu_j += j;
          dl.gpu_rails += 1;
          break;
        case ODPM_CLASS_TPU:
          dl.tpu_j += j;
          dl.tpu_rails += 1;
          break;
        default:
          break;
      }
    }
  }
  if (gpu_stale) dl.gpu_j = std::numeric_limits<double>::quiet_NaN();
  if (tpu_stale) dl.tpu_j = std::numeric_limits<double>::quiet_NaN();
  if (any_stale) dl.total_j = std::numeric_limits<double>::quiet_NaN();
  dl.available = dl.rails > 0;
  return dl;
}

/* =========================================================================
 * sync_file handoff verification (poll readiness + SYNC_IOC_FILE_INFO.status)
 * ========================================================================= */

/*
 * Linux reports POLLIN on a sync_file once its fence signals, including when
 * the fence signaled WITH an error (dma_fence_set_error before signaling). A
 * readable sync_file is therefore not a successful handoff by itself: the
 * consumer must also read SYNC_IOC_FILE_INFO and require status == 1
 * (signaled without error). status == 0 means still active, status < 0 is the
 * propagated fence error (-EIO, -ECANCELED, ...).
 *
 * struct sync_file_info (include/uapi/linux/sync_file.h) is 56 bytes on every
 * ABI, so SYNC_IOC_FILE_INFO = _IOWR('>', 4, struct sync_file_info) = 0xc0383e04.
 */
struct fs_sync_file_info {
  char     name[32];
  int32_t  status;
  uint32_t flags;
  uint32_t num_fences;
  uint32_t pad;
  uint64_t sync_fence_info;
};
static_assert(sizeof(struct fs_sync_file_info) == 56u, "sync_file_info layout");
#define FS_SYNC_IOC_FILE_INFO                                                                                    \
  ((3UL << 30) | (static_cast<unsigned long>(sizeof(struct fs_sync_file_info)) << 16) |                         \
   (static_cast<unsigned long>('>') << 8) | 4UL)
#if defined(__linux__)
static_assert(FS_SYNC_IOC_FILE_INFO == static_cast<unsigned long>(_IOWR('>', 4, struct fs_sync_file_info)),
              "SYNC_IOC_FILE_INFO encoding");
#endif
static_assert(FS_SYNC_IOC_FILE_INFO == 0xc0383e04UL, "SYNC_IOC_FILE_INFO == 0xc0383e04");

/*
 * What kind of fd a handoff waits on. The mode is explicit: never infer a
 * stand-in from errno (SYNC_IOC_FILE_INFO on a pipe is ENOTTY/EINVAL on desktop
 * Linux and EACCES under Android shell SELinux).
 *  - SYNC_FD_KERNEL_SYNC_FILE: Vulkan SYNC_FD exports, DMA_BUF_IOCTL_EXPORT_SYNC_FILE,
 *    NNAPI completion fences, FS_IIF_FENCE_BRIDGE_DMA bridges. The wait ALWAYS
 *    runs SYNC_IOC_FILE_INFO and requires status == 1.
 *  - SYNC_FD_MOCK_NON_SYNC_FILE: stand-in fds the software mock created (pipe or
 *    eventfd). poll() readiness only; SYNC_IOC_FILE_INFO is not issued.
 */
enum SyncFdMode { SYNC_FD_KERNEL_SYNC_FILE = 0, SYNC_FD_MOCK_NON_SYNC_FILE = 1 };

/* SYNC_IOC_FILE_INFO on fd: returns 0 and *status, or the errno (ENOTTY/EINVAL for a non-sync_file). */
inline int sync_file_query_status(int fd, int32_t* status) {
  *status = 0;
#if defined(__linux__)
  if (fd < 0) return EBADF;
  struct fs_sync_file_info info;
  std::memset(&info, 0, sizeof(info)); /* num_fences = 0: count only; flags/pad must be 0 */
  int rc = 0;
  do {
    errno = 0;
    rc = ioctl(fd, FS_SYNC_IOC_FILE_INFO, &info);
  } while (rc != 0 && errno == EINTR);
  if (rc != 0) return errno ? errno : EIO;
  *status = info.status;
  return 0;
#else
  (void)fd;
  return ENOTTY;
#endif
}

/*
 * Pure verdict of one handoff wait (unit-testable): poll() result + revents,
 * then (kernel sync_files only) the SYNC_IOC_FILE_INFO result and status.
 * Mock stand-ins ignore info_err/status: the caller did not issue the ioctl.
 * Returns true only for a cleanly signaled producer fence; *why names the reason.
 */
inline bool sync_handoff_verdict(int poll_rc, int revents, int info_err, int32_t status, SyncFdMode mode,
                                 const char** why) {
  const char* w = "ok";
  bool ok = false;
  const int bad = POLLERR | POLLNVAL;
  const int in = POLLIN;
  if (poll_rc == 0) {
    w = "timeout";
  } else if (poll_rc < 0) {
    w = "poll_failed";
  } else if ((revents & bad) != 0) {
    w = "poll_err_or_nval";
  } else if ((revents & in) == 0) {
    w = "not_readable";
  } else if (mode == SYNC_FD_MOCK_NON_SYNC_FILE) {
    (void)info_err;
    (void)status;
    ok = true;
    w = "ok_mock_poll_only";
  } else if (info_err == 0) {
    if (status == 1) {
      ok = true;
    } else if (status < 0) {
      w = "fence_error_status";
    } else {
      w = "fence_unsignaled_status";
    }
  } else if (info_err == ENOTTY || info_err == EINVAL) {
    w = "not_a_sync_file";
  } else {
    w = "sync_file_info_failed";
  }
  if (why) *why = w;
  return ok;
}

/*
 * Waits for a producer fence fd and verifies it before the consumer touches the
 * buffer. Kernel sync_files: poll(POLLIN) without POLLERR/POLLNVAL, then
 * SYNC_IOC_FILE_INFO.status == 1 (the ioctl always runs once poll returns).
 * Mock stand-ins: poll() readiness only; SYNC_IOC_FILE_INFO is not called.
 * fd < 0 means "already signaled" (Vulkan SYNC_FD export of a completed payload).
 * *out_status (optional) receives the sync_file status, or 0 if not queried.
 */
inline bool sync_fd_wait_handoff(int fd, int timeout_ms, SyncFdMode mode, const char** why = nullptr,
                                 int32_t* out_status = nullptr) {
  if (out_status) *out_status = 0;
  if (fd < 0) {
    if (why) *why = "ok_no_fence";
    return true;
  }
#if defined(__linux__)
  struct pollfd pfd;
  std::memset(&pfd, 0, sizeof(pfd));
  pfd.fd = fd;
  pfd.events = POLLIN;
  int rc = 0;
  do {
    rc = poll(&pfd, 1, timeout_ms);
  } while (rc < 0 && errno == EINTR);
  if (mode == SYNC_FD_MOCK_NON_SYNC_FILE) {
    return sync_handoff_verdict(rc, pfd.revents, 0, 0, mode, why);
  }
  int32_t status = 0;
  const int info_err = (rc > 0) ? sync_file_query_status(fd, &status) : 0;
  if (out_status) *out_status = status;
  return sync_handoff_verdict(rc, pfd.revents, info_err, status, mode, why);
#else
  (void)timeout_ms;
  (void)mode;
  if (why) *why = "unsupported_os";
  return false;
#endif
}

/* =========================================================================
 * Inter-IP fence (IIF): google,iif /dev/iif UAPI + runtime backends
 * ========================================================================= */

/*
 * Signaler IP identifiers (iif_ip_type order: DSP, TPU, GPU, AP). The AP (CPU)
 * id is the one this userspace benchmark signals from; the others label the
 * producing IP in the software emulator and remain runtime-overridable.
 */
#define FS_IIF_IP_DSP 0
#define FS_IIF_IP_TPU 1
#define FS_IIF_IP_GPU 2
#define FS_IIF_IP_AP  3

/* FS_IIF_CREATE_FENCE argument (issued on the /dev/iif node). */
struct fs_iif_create_fence_ioctl {
  uint8_t  signaler_ip;     /* in: FS_IIF_IP_* of the signaling IP */
  uint8_t  pad;             /* in: must be 0 */
  uint16_t total_signalers; /* in: number of signals required to retire */
  int32_t  fence_fd;        /* out: IIF fence fd (pollable, not a sync_file) */
};

/* FS_IIF_FENCE_SIGNAL argument (issued on the returned fence fd). */
struct fs_iif_fence_signal_ioctl {
  int32_t  error;               /* in: 0 = success, negative errno propagates to waiters */
  uint16_t remaining_signalers; /* out: signals still outstanding after this one */
  uint16_t pad;
};

static_assert(sizeof(struct fs_iif_create_fence_ioctl) == 8u, "IIF create ioctl arg must be 8 bytes");
static_assert(sizeof(struct fs_iif_fence_signal_ioctl) == 8u, "IIF signal ioctl arg must be 8 bytes");

/* google,iif UAPI request numbers (ioctl type 'i'). */
#define FS_IIF_CREATE_FENCE          0xc0086900UL /* _IOWR('i', 0x00, 8) on /dev/iif */
#define FS_IIF_FENCE_SUBMIT_SIGNALER 0x00006981UL /* _IO('i', 0x81) on fence_fd */
#define FS_IIF_FENCE_SIGNAL          0xc0086982UL /* _IOWR('i', 0x82, 8) on fence_fd */
#define FS_IIF_FENCE_BRIDGE_DMA      0x80046985UL /* _IOR('i', 0x85, 4) on fence_fd / bridge fd */
#define FS_IIF_FENCE_SIGNALER_DONE   0x00006986UL /* _IO('i', 0x86) on fence_fd */

#if defined(__linux__)
static_assert(FS_IIF_CREATE_FENCE == static_cast<unsigned long>(_IOWR('i', 0x00, struct fs_iif_create_fence_ioctl)),
              "FS_IIF_CREATE_FENCE encoding");
static_assert(FS_IIF_FENCE_SUBMIT_SIGNALER == static_cast<unsigned long>(_IO('i', 0x81)),
              "FS_IIF_FENCE_SUBMIT_SIGNALER encoding");
static_assert(FS_IIF_FENCE_SIGNAL == static_cast<unsigned long>(_IOWR('i', 0x82, struct fs_iif_fence_signal_ioctl)),
              "FS_IIF_FENCE_SIGNAL encoding");
static_assert(FS_IIF_FENCE_BRIDGE_DMA == static_cast<unsigned long>(_IOR('i', 0x85, uint32_t)),
              "FS_IIF_FENCE_BRIDGE_DMA encoding");
static_assert(FS_IIF_FENCE_SIGNALER_DONE == static_cast<unsigned long>(_IO('i', 0x86)),
              "FS_IIF_FENCE_SIGNALER_DONE encoding");
#endif

struct IifAbi {
  unsigned long create_req;
  unsigned long submit_signaler_req;
  unsigned long signal_req;
  unsigned long bridge_dma_req;
  unsigned long signaler_done_req;
};

inline IifAbi iif_default_abi() {
  IifAbi a{};
  a.create_req = FS_IIF_CREATE_FENCE;
  a.submit_signaler_req = FS_IIF_FENCE_SUBMIT_SIGNALER;
  a.signal_req = FS_IIF_FENCE_SIGNAL;
  a.bridge_dma_req = FS_IIF_FENCE_BRIDGE_DMA;
  a.signaler_done_req = FS_IIF_FENCE_SIGNALER_DONE;
  return a;
}

enum IifBackendKind {
  FS_IIF_BACKEND_NONE        = 0,
  FS_IIF_BACKEND_SW_EMULATED = 1,
  FS_IIF_BACKEND_KERNEL      = 2
};

inline const char* iif_backend_name(IifBackendKind k) {
  switch (k) {
    case FS_IIF_BACKEND_SW_EMULATED: return "sw_emulated";
    case FS_IIF_BACKEND_KERNEL: return "kernel";
    default: return "none";
  }
}

/*
 * --require-iif gate. Met only when the r_iif arm ran AND actually created IIF
 * fences (r_iif_fences = the arm's measured TokenCounters::iif_fences). On live
 * silicon those fences must come from the kernel /dev/iif backend: a live
 * --iif-sw-fallback run whose zero-copy chain used plain sync fences (0 kernel
 * IIF fences) must not pass. Mock runs exercise the software emulator by design.
 */
inline bool iif_requirement_met(bool live, bool r_iif_ran, IifBackendKind backend, uint64_t r_iif_fences) {
  if (!r_iif_ran || r_iif_fences == 0u) return false;
  return live ? backend == FS_IIF_BACKEND_KERNEL : backend != FS_IIF_BACKEND_NONE;
}

/*
 * Raw IIF fences (create -> submit -> signal -> poll) are enough for the CPU-proxy
 * r_iif handoffs, so any initialized backend keeps that arm available.
 */
inline bool iif_cpu_proxy_available(IifBackendKind backend) { return backend != FS_IIF_BACKEND_NONE; }

/*
 * The NNAPI r_iif chain imports its AP-signaled IIF gate into a Vulkan queue.
 * The raw IIF fd is not a sync_file, so the gate needs FS_IIF_FENCE_BRIDGE_DMA
 * to return a sync_file that signals with the IIF fence (IifProbe::bridge_dma_ok).
 * Older Google IIF drivers expose create/submit/signal/poll without the bridge:
 * there the NNAPI arm runs the ungated sync-fence chain, records 0 IIF fences
 * and therefore still fails --require-iif.
 */
inline bool iif_nnapi_gate_enabled(IifBackendKind backend, bool bridge_dma_ok) {
  return backend == FS_IIF_BACKEND_KERNEL && bridge_dma_ok;
}

/* Return codes of IifFences operations (0 == OK). */
enum IifRc {
  IIF_OK          = 0,
  IIF_ERR_ARG     = -1,
  IIF_ERR_STATE   = -2, /* over-signal, or backend not initialized */
  IIF_ERR_TIMEOUT = -3, /* waited on an unsignaled fence */
  IIF_ERR_FENCE   = -4, /* fence retired with a propagated error */
  IIF_ERR_SYS     = -5  /* kernel call failed (see last_errno) */
};

/*
 * Fence lifetime rule (kernel backend): an IIF fence fd that was imported into
 * a GPU queue (e.g. as a Vulkan SYNC_FD wait semaphore, which the PowerVR
 * kernel driver resolves to a firmware IIF handle) must be signaled and the
 * GPU queue drained before destroy() closes it. Callers own that ordering;
 * destroy() never signals implicitly.
 */
class IifFences {
 public:
  IifFences() = default;
  ~IifFences() { shutdown(); }
  IifFences(const IifFences&) = delete;
  IifFences& operator=(const IifFences&) = delete;

  void init_sw() {
    shutdown();
    kind_ = FS_IIF_BACKEND_SW_EMULATED;
  }

#if defined(__linux__)
  /* Takes ownership of an already-opened /dev/iif fd. */
  void init_kernel(int dev_fd, const IifAbi& abi) {
    shutdown();
    kind_ = FS_IIF_BACKEND_KERNEL;
    dev_fd_ = dev_fd;
    abi_ = abi;
  }
#endif

  IifBackendKind kind() const { return kind_; }
  const IifAbi& abi() const { return abi_; }
  int last_errno() const { return last_errno_; }
  uint64_t created() const { return created_; }
  uint64_t submitted() const { return submitted_; }
  uint64_t signaled() const { return signaled_; }
  uint64_t waited() const { return waited_; }
  uint32_t last_remaining() const { return last_remaining_; }
  /* Fences created and not yet destroy()ed (kernel fds still open / live sw entries). */
  uint64_t outstanding() const { return created_ - destroyed_; }
  size_t live_count() const {
    size_t n = 0u;
    for (const SwFence& f : sw_) n += f.live ? 1u : 0u;
    return n;
  }

  /* FS_IIF_CREATE_FENCE: returns a pollable IIF fence fd (kernel) or table index (sw). */
  int create(uint32_t signaler_ip, uint32_t total_signalers, int* out_handle) {
    if (!out_handle || total_signalers == 0u || total_signalers > 0xFFFFu || signaler_ip > 0xFFu) {
      return IIF_ERR_ARG;
    }
    *out_handle = -1;
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      size_t idx = sw_.size();
      for (size_t i = 0u; i < sw_.size(); ++i) {
        if (!sw_[i].live) {
          idx = i;
          break;
        }
      }
      if (idx == sw_.size()) sw_.push_back(SwFence{});
      SwFence& f = sw_[idx];
      f.live = true;
      f.signaler_ip = signaler_ip;
      f.total = total_signalers;
      f.submitted = 0u;
      f.done = 0u;
      f.error = 0;
      *out_handle = static_cast<int>(idx);
      ++created_;
      return IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      fs_iif_create_fence_ioctl req;
      std::memset(&req, 0, sizeof(req));
      req.signaler_ip = static_cast<uint8_t>(signaler_ip);
      req.total_signalers = static_cast<uint16_t>(total_signalers);
      req.fence_fd = -1;
      errno = 0;
      if (ioctl(dev_fd_, abi_.create_req, &req) != 0 || req.fence_fd < 0) {
        last_errno_ = errno ? errno : EBADF;
        return IIF_ERR_SYS;
      }
      *out_handle = req.fence_fd;
      ++created_;
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /* FS_IIF_FENCE_SUBMIT_SIGNALER: the signaler commits to signaling this fence. */
  int submit_signaler(int handle) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      SwFence* f = sw_get(handle);
      if (!f) return IIF_ERR_ARG;
      if (f->submitted >= f->total) return IIF_ERR_STATE;
      f->submitted += 1u;
      ++submitted_;
      return IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      errno = 0;
      if (ioctl(handle, abi_.submit_signaler_req) != 0) {
        last_errno_ = errno ? errno : EIO;
        return IIF_ERR_SYS;
      }
      ++submitted_;
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /* FS_IIF_FENCE_SIGNAL: one signaler completes (error != 0 propagates to waiters). */
  int signal(int handle, int32_t error = 0) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      SwFence* f = sw_get(handle);
      if (!f) return IIF_ERR_ARG;
      if (f->done >= f->total) return IIF_ERR_STATE;
      f->done += 1u;
      if (error != 0 && f->error == 0) f->error = error;
      last_remaining_ = f->total - f->done;
      ++signaled_;
      return IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      fs_iif_fence_signal_ioctl req;
      std::memset(&req, 0, sizeof(req));
      req.error = error;
      errno = 0;
      if (ioctl(handle, abi_.signal_req, &req) != 0) {
        last_errno_ = errno ? errno : EIO;
        return IIF_ERR_SYS;
      }
      last_remaining_ = req.remaining_signalers;
      ++signaled_;
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /*
   * Waits for all signalers. Kernel IIF fence fds are pollable, so this is
   * a plain poll(POLLIN) (used by the probe and CPU-proxy arms only; the r_iif
   * GPU<->TPU chain never calls it). The software backend never blocks.
   */
  int wait(int handle, uint32_t timeout_ms) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      (void)timeout_ms;
      SwFence* f = sw_get(handle);
      if (!f) return IIF_ERR_ARG;
      if (f->done < f->total) return IIF_ERR_TIMEOUT;
      ++waited_;
      return (f->error != 0) ? IIF_ERR_FENCE : IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      struct pollfd pfd;
      std::memset(&pfd, 0, sizeof(pfd));
      pfd.fd = handle;
      pfd.events = POLLIN;
      int prc = 0;
      do {
        prc = poll(&pfd, 1, static_cast<int>(timeout_ms));
      } while (prc < 0 && errno == EINTR);
      if (prc == 0) return IIF_ERR_TIMEOUT;
      if (prc < 0 || (pfd.revents & POLLNVAL) != 0) {
        last_errno_ = (prc < 0 && errno) ? errno : EBADF;
        return IIF_ERR_SYS;
      }
      ++waited_;
      return ((pfd.revents & POLLERR) != 0) ? IIF_ERR_FENCE : IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /*
   * FS_IIF_FENCE_BRIDGE_DMA (_IOR 4 bytes) on a fence fd. On the kernel backend
   * the returned value is a new, caller-owned sync_file fd bridging the IIF
   * fence to a dma_fence (see bridge_sync_file()).
   */
  int bridge_dma(int handle, uint32_t* out_val) {
    if (!out_val) return IIF_ERR_ARG;
    *out_val = 0u;
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) return sw_get(handle) ? IIF_OK : IIF_ERR_ARG;
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      uint32_t v = 0u;
      errno = 0;
      if (ioctl(handle, abi_.bridge_dma_req, &v) != 0) {
        last_errno_ = errno ? errno : EIO;
        return IIF_ERR_SYS;
      }
      *out_val = v;
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /*
   * Bridges a kernel IIF fence to an owned sync_file fd (Vulkan SYNC_FD /
   * NNAPI importable). The result is validated with SYNC_IOC_FILE_INFO; a
   * non-sync_file result is closed and reported as ENOTTY. Software fences
   * have no fd representation (IIF_ERR_STATE).
   */
  int bridge_sync_file(int handle, int* out_fd) {
    if (!out_fd) return IIF_ERR_ARG;
    *out_fd = -1;
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      uint32_t v = 0u;
      const int rc = bridge_dma(handle, &v);
      if (rc != IIF_OK) return rc;
      const int fd = static_cast<int>(v);
      if (fd < 0 || !fd_is_sync_file(fd)) {
        if (fd >= 0) close(fd);
        last_errno_ = ENOTTY;
        return IIF_ERR_SYS;
      }
      *out_fd = fd;
      return IIF_OK;
    }
#endif
    (void)handle;
    return IIF_ERR_STATE;
  }

  /* True if fd answers SYNC_IOC_FILE_INFO (i.e. it is a sync_file). */
  static bool fd_is_sync_file(int fd) {
    int32_t status = 0;
    return fd >= 0 && sync_file_query_status(fd, &status) == 0;
  }

  /* FS_IIF_FENCE_SIGNALER_DONE (_IO) on a fence fd. */
  int signaler_done(int handle) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) return sw_get(handle) ? IIF_OK : IIF_ERR_ARG;
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      errno = 0;
      if (ioctl(handle, abi_.signaler_done_req) != 0) {
        last_errno_ = errno ? errno : EIO;
        return IIF_ERR_SYS;
      }
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /* Closes the fence handle. See the fence lifetime rule above. */
  void destroy(int handle) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      SwFence* f = sw_get(handle);
      if (f) {
        f->live = false;
        ++destroyed_;
      }
      return;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL && handle >= 0) {
      close(handle);
      ++destroyed_;
    }
#endif
  }

  void shutdown() {
#if defined(__linux__)
    if (dev_fd_ >= 0) close(dev_fd_);
#endif
    dev_fd_ = -1;
    sw_.clear();
    kind_ = FS_IIF_BACKEND_NONE;
    destroyed_ = created_; /* backend torn down: nothing of it is outstanding */
  }

 private:
  struct SwFence {
    bool     live = false;
    uint32_t signaler_ip = 0u;
    uint32_t total = 0u;
    uint32_t submitted = 0u;
    uint32_t done = 0u;
    int32_t  error = 0;
  };
  SwFence* sw_get(int handle) {
    if (handle < 0 || static_cast<size_t>(handle) >= sw_.size() ||
        !sw_[static_cast<size_t>(handle)].live) {
      return nullptr;
    }
    return &sw_[static_cast<size_t>(handle)];
  }

  IifBackendKind       kind_ = FS_IIF_BACKEND_NONE;
  int                  dev_fd_ = -1;
  IifAbi               abi_ = iif_default_abi();
  std::vector<SwFence> sw_;
  int                  last_errno_ = 0;
  uint32_t             last_remaining_ = 0u;
  uint64_t             created_ = 0u;
  uint64_t             destroyed_ = 0u;
  uint64_t             submitted_ = 0u;
  uint64_t             signaled_ = 0u;
  uint64_t             waited_ = 0u;
};

struct IifProbe {
  bool        probed;       /* false: the node was never opened (e.g. --mock uses the software backend) */
  bool        node_present; /* open reached the node (any errno other than ENOENT/ENOTDIR) */
  bool        opened;       /* open(O_RDWR) succeeded */
  bool        create_ok;
  bool        submit_ok;
  bool        signal_ok;
  bool        wait_ok;
  bool        usable;       /* full create -> submit -> signal -> poll round trip succeeded */
  int         open_errno;
  int         create_errno;
  int         submit_errno;
  int         signal_errno;
  int         wait_errno;
  uint32_t    remaining_after_signal;
  bool        fence_is_sync_file;   /* the raw IIF fence fd answers SYNC_IOC_FILE_INFO */
  bool        bridge_ok;            /* FS_IIF_FENCE_BRIDGE_DMA returned a sync_file fd */
  bool        bridge_signaled;      /* bridged sync_file became readable after the IIF signal */
  bool        bridge_dma_ok;        /* bridge_ok && bridge_signaled: a GPU queue can wait on the IIF fence */
  int         bridge_errno;
  const char* reason;       /* short machine-readable reason */
};

inline const char* iif_errno_reason(int e) {
  switch (e) {
    case 0: return "ok";
    case ENOENT: return "ENOENT";
    case ENOTDIR: return "ENOTDIR";
    case EACCES: return "EACCES";
    case EPERM: return "EPERM";
    case ENOTTY: return "ENOTTY_abi_mismatch";
    case EINVAL: return "EINVAL_abi_mismatch";
    case EFAULT: return "EFAULT_abi_mismatch";
    case ENODEV: return "ENODEV";
    case EBUSY: return "EBUSY";
    case ETIMEDOUT: return "ETIMEDOUT";
    default: return "errno";
  }
}

/*
 * Probes the IIF node with a full FS_IIF_CREATE_FENCE(signaler_ip, 1) ->
 * FS_IIF_FENCE_SUBMIT_SIGNALER -> FS_IIF_FENCE_SIGNAL -> poll(POLLIN) -> close
 * round trip. The probe fence is never imported anywhere, so closing it after
 * the signal is always safe. If `keep` is non-null and the probe succeeds, a
 * fresh device fd is handed to `keep` (kernel backend).
 */
/* open(2) calls this process made on an IIF device node (iif_probe() is the only opener). */
inline uint64_t& iif_dev_open_calls() {
  static uint64_t n = 0u;
  return n;
}

/* A probe that never touched the node: `reason` says why (e.g. "not_probed_mock"). */
inline IifProbe iif_probe_not_run(const char* reason) {
  IifProbe p{};
  p.probed = false;
  p.reason = reason;
  return p;
}

inline IifProbe iif_probe(const char* dev_path, const IifAbi& abi, uint32_t signaler_ip, IifFences* keep) {
  IifProbe p{};
  p.probed = true;
  p.reason = "unsupported_os";
#if defined(__linux__)
  if (dev_path != nullptr) ++iif_dev_open_calls();
  const int fd = (dev_path != nullptr) ? open(dev_path, O_RDWR | O_CLOEXEC) : -1;
  if (fd < 0) {
    p.open_errno = (dev_path != nullptr) ? errno : ENOENT;
    p.node_present = (p.open_errno != ENOENT && p.open_errno != ENOTDIR);
    p.reason = iif_errno_reason(p.open_errno);
    return p;
  }
  p.node_present = true;
  p.opened = true;
  IifFences f;
  f.init_kernel(fd, abi);
  int h = -1;
  if (f.create(signaler_ip, 1u, &h) != IIF_OK) {
    p.create_errno = f.last_errno();
    p.reason = iif_errno_reason(p.create_errno);
    return p; /* f closes fd */
  }
  p.create_ok = true;
  if (f.submit_signaler(h) != IIF_OK) {
    p.submit_errno = f.last_errno();
    p.reason = iif_errno_reason(p.submit_errno);
    f.destroy(h); /* never imported: safe to close unsignaled */
    return p;
  }
  p.submit_ok = true;
  p.fence_is_sync_file = IifFences::fd_is_sync_file(h);
  int bfd = -1;
  if (f.bridge_sync_file(h, &bfd) == IIF_OK) {
    p.bridge_ok = true;
  } else {
    p.bridge_errno = f.last_errno();
  }
  if (f.signal(h, 0) != IIF_OK) {
    p.signal_errno = f.last_errno();
    p.reason = iif_errno_reason(p.signal_errno);
    if (bfd >= 0) close(bfd);
    f.destroy(h);
    return p;
  }
  if (bfd >= 0) {
    struct pollfd bp{};
    bp.fd = bfd;
    bp.events = POLLIN;
    p.bridge_signaled = poll(&bp, 1, 1000) == 1 && (bp.revents & POLLIN) != 0;
    close(bfd);
  }
  /*
   * Recorded separately from `usable`: raw IIF (create/submit/signal/poll) is
   * enough for CPU-proxy handoffs; only the Vulkan-imported gate needs the bridge.
   */
  p.bridge_dma_ok = p.bridge_ok && p.bridge_signaled;
  p.signal_ok = true;
  p.remaining_after_signal = f.last_remaining();
  const int wrc = f.wait(h, 1000u);
  f.destroy(h);
  if (wrc != IIF_OK) {
    p.wait_errno = (wrc == IIF_ERR_TIMEOUT) ? ETIMEDOUT : (wrc == IIF_ERR_FENCE ? EIO : f.last_errno());
    p.reason = iif_errno_reason(p.wait_errno);
    return p;
  }
  p.wait_ok = true;
  p.usable = true;
  p.reason = "ok";
  if (keep) {
    ++iif_dev_open_calls();
    const int fd2 = open(dev_path, O_RDWR | O_CLOEXEC);
    if (fd2 >= 0) {
      keep->init_kernel(fd2, abi);
    } else {
      p.usable = false;
      p.reason = iif_errno_reason(errno);
    }
  }
#else
  (void)dev_path;
  (void)abi;
  (void)signaler_ip;
  (void)keep;
#endif
  return p;
}

/* =========================================================================
 * NNAPI TENSOR_QUANT8_ASYMM helpers (EdgeTPU 1x1 CONV_2D FFN stage)
 * ========================================================================= */

/* Asymmetric uint8 quantization parameters (real = (q - zero_point) * scale). */
struct Quant8 {
  float   scale = 1.0f;
  int32_t zero_point = 128;
};

/* Symmetric-range calibration: |x| <= absmax maps onto [1, 255] around zp 128. */
inline Quant8 quant8_from_absmax(double absmax, double margin = 1.05) {
  Quant8 q;
  const double a = (absmax > 1e-12 ? absmax : 1e-12) * margin;
  q.scale = static_cast<float>(a / 127.0);
  q.zero_point = 128;
  return q;
}

/* Matches the GPU bridge shader: clamp(roundEven(v * inv_scale) + zp, 0, 255). */
inline uint8_t quant8_quantize(float v, float inv_scale, int32_t zp) {
  const float q = std::nearbyint(v * inv_scale) + static_cast<float>(zp);
  const float c = q < 0.0f ? 0.0f : (q > 255.0f ? 255.0f : q);
  return static_cast<uint8_t>(c);
}

inline float quant8_dequantize(uint8_t q, float scale, int32_t zp) {
  return (static_cast<float>(q) - static_cast<float>(zp)) * scale;
}

/*
 * Reference for the NNAPI QUANT8_ASYMM 1x1 CONV_2D used on the EdgeTPU:
 * input [1,1,1,d] (in), filter [d,1,1,d] = int8 weight + 128 with scale 1 and
 * zero point 128 (so the real filter value is exactly the int8 weight), zero
 * int32 bias, output [1,1,1,d] (out). Accumulates in int32 like the hardware.
 */
inline void quant8_conv1x1_ref(const uint8_t* qin, const Quant8& in, const int8_t* w, uint32_t d,
                               const Quant8& out, uint8_t* qout) {
  const double mult = static_cast<double>(in.scale) / static_cast<double>(out.scale);
  for (uint32_t n = 0u; n < d; ++n) {
    int64_t acc = 0;
    const int8_t* row = w + static_cast<size_t>(n) * d;
    for (uint32_t k = 0u; k < d; ++k) {
      acc += static_cast<int64_t>(row[k]) * (static_cast<int64_t>(qin[k]) - in.zero_point);
    }
    const double r = std::nearbyint(static_cast<double>(acc) * mult) + static_cast<double>(out.zero_point);
    qout[n] = static_cast<uint8_t>(r < 0.0 ? 0.0 : (r > 255.0 ? 255.0 : r));
  }
}

/*
 * JSON string value: quoted, with '"' and '\\' backslash-escaped and every
 * control character (< 0x20) emitted as \u00XX. Every string the token-loop
 * bench prints into JSON (including caller-supplied paths) goes through this.
 */
inline std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 2u);
  o.push_back('"');
  for (char ch : s) {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (ch == '"' || ch == '\\') {
      o.push_back('\\');
      o.push_back(ch);
    } else if (u < 0x20u) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(u));
      o += buf;
    } else {
      o.push_back(ch);
    }
  }
  o.push_back('"');
  return o;
}

/* The --iif-probe-only / "iif.probe" JSON object; dev and reason are escaped. */
inline std::string iif_probe_json(const char* dev, const IifProbe& p, const IifAbi& abi) {
  auto tf = [](bool v) { return v ? "true" : "false"; };
  char mid[1024];
  std::snprintf(mid, sizeof(mid),
                ",\"probed\":%s,\"node_present\":%s,\"opened\":%s,\"create_ok\":%s,\"submit_ok\":%s,\"signal_ok\":%s,"
                "\"wait_ok\":%s,\"usable\":%s,\"open_errno\":%d,\"create_errno\":%d,\"submit_errno\":%d,"
                "\"signal_errno\":%d,\"wait_errno\":%d,\"remaining_after_signal\":%u,\"fence_is_sync_file\":%s,"
                "\"bridge_sync_file_ok\":%s,\"bridge_signaled\":%s,\"bridge_dma_ok\":%s,\"bridge_errno\":%d,"
                "\"reason\":",
                tf(p.probed), tf(p.node_present), tf(p.opened), tf(p.create_ok), tf(p.submit_ok), tf(p.signal_ok), tf(p.wait_ok),
                tf(p.usable), p.open_errno, p.create_errno, p.submit_errno, p.signal_errno, p.wait_errno,
                static_cast<unsigned>(p.remaining_after_signal), tf(p.fence_is_sync_file), tf(p.bridge_ok),
                tf(p.bridge_signaled), tf(p.bridge_dma_ok), p.bridge_errno);
  char tail[512];
  std::snprintf(tail, sizeof(tail),
                ",\"abi\":\"google-iif-uapi\",\"ioctl_create\":\"0x%lx\",\"ioctl_submit_signaler\":\"0x%lx\","
                "\"ioctl_signal\":\"0x%lx\",\"ioctl_bridge_dma\":\"0x%lx\",\"ioctl_signaler_done\":\"0x%lx\"}",
                abi.create_req, abi.submit_signaler_req, abi.signal_req, abi.bridge_dma_req, abi.signaler_done_req);
  return "{\"dev\":" + json_escape(dev ? dev : "") + mid + json_escape(p.reason ? p.reason : "") + tail;
}

/* =========================================================================
 * Strict CLI number parsing (the bench never uses atoi/atof/atol)
 *
 * The whole argument must parse: no leading whitespace, no trailing bytes
 * (so a Unicode minus in "1e\xe2\x88\x926" is rejected instead of
 * truncating to 1), no ERANGE, finite values only and an inclusive range.
 * Unsigned values also reject a sign (strtoull silently negates "-1").
 * ========================================================================= */

inline bool strict_number_start_ok(const char* s) {
  return s != nullptr && *s != '\0' && !std::isspace(static_cast<unsigned char>(*s));
}

/* base 10 for counts, 0 (decimal / 0x hex / 0 octal) for ioctl numbers and IP ids. */
inline bool parse_strict_uint(const char* s, int base, unsigned long long max, unsigned long long* out) {
  if (!strict_number_start_ok(s) || *s == '-' || *s == '+') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s, &end, base);
  if (errno != 0 || end == s || *end != '\0' || v > max) return false;
  *out = v;
  return true;
}

inline bool parse_strict_int(const char* s, long long min, long long max, long long* out) {
  if (!strict_number_start_ok(s)) return false;
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < min || v > max) return false;
  *out = v;
  return true;
}

inline bool parse_strict_u32(const char* s, int base, uint32_t* out) {
  unsigned long long v = 0u;
  if (!parse_strict_uint(s, base, 0xFFFFFFFFull, &v)) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

/* Finite double within [min, max]; NaN, +/-Inf, ERANGE and partial parses are rejected. */
inline bool parse_strict_double(const char* s, double min, double max, double* out) {
  if (!strict_number_start_ok(s)) return false;
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || !(v >= min && v <= max)) return false;
  *out = v;
  return true;
}

/* Finite and strictly positive (e.g. the --odpm-unit-j energy conversion factor). */
inline bool parse_strict_positive_double(const char* s, double* out) {
  double v = 0.0;
  if (!parse_strict_double(s, 0.0, std::numeric_limits<double>::max(), &v) || !(v > 0.0)) return false;
  *out = v;
  return true;
}

}  // namespace fs_tokloop

#endif /* FREESCHED_VOLCANIC_TOKEN_LOOP_UTIL_H_ */
