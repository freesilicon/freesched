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
 *   - Inter-IP fence (IIF) abstraction with three runtime backends:
 *       * FS_IIF_BACKEND_SW_EMULATED: deterministic in-process fence table
 *         (multi-signaler counting, error propagation, never blocks).
 *       * FS_IIF_BACKEND_KERNEL: /dev/iif character device driven through the
 *         clean-room candidate ioctl ABI below, with per-request overrides.
 *       * FS_IIF_BACKEND_NONE: graceful runtime detection failure
 *         (missing node, EACCES, ENOTTY/EINVAL ABI mismatch) -> arm skipped.
 *
 * Clean-room IIF ABI note: the request structs and ioctl numbers below are an
 * independently-authored candidate interface (create fence on the device node,
 * signal / wait on the returned fence fd). They have NOT been validated against
 * a shipping kernel. iif_probe() reports the errno of every step so on-device
 * runs can confirm or reject the candidate without crashing, and each request
 * number can be overridden at runtime (--iif-ioctl-{create,signal,wait}).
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
#include <string>
#include <vector>

#include <dirent.h>
#include <errno.h>
#include <sys/resource.h>
#include <sys/time.h>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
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
  std::string device; /* e.g. "iio:device0" */
  std::string name;   /* rail name between [] */
  int64_t     energy; /* raw accumulated energy counter (default unit: microjoules) */
};

enum OdpmClass { ODPM_CLASS_OTHER = 0, ODPM_CLASS_GPU = 1, ODPM_CLASS_TPU = 2 };

inline OdpmClass odpm_classify(const std::string& rail_name) {
  std::string up(rail_name);
  for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (up.find("G3D") != std::string::npos || up.find("GPU") != std::string::npos) return ODPM_CLASS_GPU;
  if (up.find("TPU") != std::string::npos) return ODPM_CLASS_TPU;
  return ODPM_CLASS_OTHER;
}

/*
 * Parses energy_value text. Accepted channel line shape:
 *   CH<n>(T=<timestamp>)[<RAIL_NAME>], <energy>
 * Any other line (e.g. a leading "t=<ms>" timestamp) is ignored.
 */
inline int parse_odpm_energy_text(const char* text, const char* device, std::vector<OdpmRail>* out) {
  if (!text || !out) return 0;
  int added = 0;
  const char* line = text;
  while (*line != '\0') {
    const char* nl = std::strchr(line, '\n');
    const size_t len = nl ? static_cast<size_t>(nl - line) : std::strlen(line);
    std::string l(line, len);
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
            r.device = device ? device : "";
            r.name = l.substr(lb + 1u, rb - lb - 1u);
            r.energy = static_cast<int64_t>(v);
            out->push_back(r);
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
inline int odpm_read_all(const char* iio_root, std::vector<OdpmRail>* out) {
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
    if (read_small_file(p.c_str(), &text)) total += parse_odpm_energy_text(text.c_str(), dev.c_str(), out);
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

inline OdpmDelta odpm_delta(const std::vector<OdpmRail>& before, const std::vector<OdpmRail>& after,
                            double unit_to_joule) {
  OdpmDelta dl{};
  for (const OdpmRail& a : after) {
    for (const OdpmRail& b : before) {
      if (a.device == b.device && a.name == b.name) {
        const double j = static_cast<double>(a.energy - b.energy) * unit_to_joule;
        dl.total_j += j;
        dl.rails += 1;
        switch (odpm_classify(a.name)) {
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
        break;
      }
    }
  }
  dl.available = dl.rails > 0;
  return dl;
}

/* =========================================================================
 * Inter-IP fence (IIF): clean-room candidate ABI + runtime backends
 * ========================================================================= */

/* Candidate IP identifiers for signaler roles (runtime-overridable). */
enum fs_iif_ip {
  FS_IIF_IP_DSP = 0,
  FS_IIF_IP_TPU = 1,
  FS_IIF_IP_GPU = 2,
  FS_IIF_IP_AP  = 3
};

struct fs_iif_create_fence_req {
  uint32_t signaler_ip;     /* in: producing IP */
  uint32_t total_signalers; /* in: number of signals required to retire */
  int32_t  fence_fd;        /* out: fence file descriptor */
  uint32_t flags;           /* in: reserved, 0 */
};

struct fs_iif_fence_signal_req {
  int32_t  error;           /* in: 0 = success, negative errno propagates to waiters */
  uint32_t flags;           /* in: reserved, 0 */
};

struct fs_iif_fence_wait_req {
  uint32_t timeout_ms;      /* in */
  int32_t  status;          /* out: 0 signaled OK, negative errno on error */
};

#if defined(__linux__)
#define FS_IIF_IOC_MAGIC 'I'
#define FS_IIF_IOCTL_CREATE_FENCE _IOWR(FS_IIF_IOC_MAGIC, 0x00, struct fs_iif_create_fence_req)
#define FS_IIF_IOCTL_SIGNAL       _IOWR(FS_IIF_IOC_MAGIC, 0x01, struct fs_iif_fence_signal_req)
#define FS_IIF_IOCTL_WAIT         _IOWR(FS_IIF_IOC_MAGIC, 0x02, struct fs_iif_fence_wait_req)
#endif

struct IifAbi {
  unsigned long create_req;
  unsigned long signal_req;
  unsigned long wait_req;
};

inline IifAbi iif_default_abi() {
  IifAbi a{};
#if defined(__linux__)
  a.create_req = static_cast<unsigned long>(FS_IIF_IOCTL_CREATE_FENCE);
  a.signal_req = static_cast<unsigned long>(FS_IIF_IOCTL_SIGNAL);
  a.wait_req = static_cast<unsigned long>(FS_IIF_IOCTL_WAIT);
#endif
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

/* Return codes of IifFences operations (0 == OK). */
enum IifRc {
  IIF_OK          = 0,
  IIF_ERR_ARG     = -1,
  IIF_ERR_STATE   = -2, /* over-signal, or backend not initialized */
  IIF_ERR_TIMEOUT = -3, /* waited on an unsignaled fence */
  IIF_ERR_FENCE   = -4, /* fence retired with a propagated error */
  IIF_ERR_SYS     = -5  /* kernel call failed (see last_errno) */
};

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
  uint64_t signaled() const { return signaled_; }
  uint64_t waited() const { return waited_; }
  size_t live_count() const {
    size_t n = 0u;
    for (const SwFence& f : sw_) n += f.live ? 1u : 0u;
    return n;
  }

  int create(uint32_t signaler_ip, uint32_t total_signalers, int* out_handle) {
    if (!out_handle || total_signalers == 0u || total_signalers > 0xFFFFu) return IIF_ERR_ARG;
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
      f.done = 0u;
      f.error = 0;
      *out_handle = static_cast<int>(idx);
      ++created_;
      return IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      fs_iif_create_fence_req req;
      std::memset(&req, 0, sizeof(req));
      req.signaler_ip = signaler_ip;
      req.total_signalers = total_signalers;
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

  int signal(int handle, int32_t error = 0) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      SwFence* f = sw_get(handle);
      if (!f) return IIF_ERR_ARG;
      if (f->done >= f->total) return IIF_ERR_STATE;
      f->done += 1u;
      if (error != 0 && f->error == 0) f->error = error;
      ++signaled_;
      return IIF_OK;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL) {
      if (handle < 0) return IIF_ERR_ARG;
      fs_iif_fence_signal_req req;
      std::memset(&req, 0, sizeof(req));
      req.error = error;
      errno = 0;
      if (ioctl(handle, abi_.signal_req, &req) != 0) {
        last_errno_ = errno ? errno : EIO;
        return IIF_ERR_SYS;
      }
      ++signaled_;
      return IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  /* Waits for all signalers. The software backend never blocks (single-threaded). */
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
      const int prc = poll(&pfd, 1, static_cast<int>(timeout_ms));
      if (prc > 0 && (pfd.revents & POLLIN) != 0 && (pfd.revents & (POLLERR | POLLNVAL)) == 0) {
        ++waited_;
        return IIF_OK;
      }
      if (prc == 0) return IIF_ERR_TIMEOUT;
      /* Not pollable: fall back to the explicit wait request. */
      fs_iif_fence_wait_req req;
      std::memset(&req, 0, sizeof(req));
      req.timeout_ms = timeout_ms;
      errno = 0;
      if (ioctl(handle, abi_.wait_req, &req) != 0) {
        last_errno_ = errno ? errno : EIO;
        return (last_errno_ == ETIMEDOUT) ? IIF_ERR_TIMEOUT : IIF_ERR_SYS;
      }
      ++waited_;
      return (req.status != 0) ? IIF_ERR_FENCE : IIF_OK;
    }
#endif
    return IIF_ERR_STATE;
  }

  void destroy(int handle) {
    if (kind_ == FS_IIF_BACKEND_SW_EMULATED) {
      SwFence* f = sw_get(handle);
      if (f) f->live = false;
      return;
    }
#if defined(__linux__)
    if (kind_ == FS_IIF_BACKEND_KERNEL && handle >= 0) close(handle);
#endif
  }

  void shutdown() {
#if defined(__linux__)
    if (dev_fd_ >= 0) close(dev_fd_);
#endif
    dev_fd_ = -1;
    sw_.clear();
    kind_ = FS_IIF_BACKEND_NONE;
  }

 private:
  struct SwFence {
    bool     live = false;
    uint32_t signaler_ip = 0u;
    uint32_t total = 0u;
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
  IifAbi               abi_{};
  std::vector<SwFence> sw_;
  int                  last_errno_ = 0;
  uint64_t             created_ = 0u;
  uint64_t             signaled_ = 0u;
  uint64_t             waited_ = 0u;
};

struct IifProbe {
  bool        node_present; /* open reached the node (any errno other than ENOENT/ENOTDIR) */
  bool        opened;       /* open(O_RDWR) succeeded */
  bool        create_ok;
  bool        signal_ok;
  bool        wait_ok;
  bool        usable;       /* full create -> signal -> wait round trip succeeded */
  int         open_errno;
  int         create_errno;
  int         signal_errno;
  int         wait_errno;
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
 * Probes the IIF node with a full create -> signal -> wait -> destroy round trip.
 * If `keep` is non-null and the probe succeeds, a fresh device fd is handed to
 * `keep` (kernel backend); otherwise everything is closed.
 */
inline IifProbe iif_probe(const char* dev_path, const IifAbi& abi, uint32_t signaler_ip, IifFences* keep) {
  IifProbe p{};
  p.reason = "unsupported_os";
#if defined(__linux__)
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
  if (f.signal(h, 0) != IIF_OK) {
    p.signal_errno = f.last_errno();
    p.reason = iif_errno_reason(p.signal_errno);
    f.destroy(h);
    return p;
  }
  p.signal_ok = true;
  const int wrc = f.wait(h, 1000u);
  f.destroy(h);
  if (wrc != IIF_OK) {
    p.wait_errno = (wrc == IIF_ERR_TIMEOUT) ? ETIMEDOUT : f.last_errno();
    p.reason = iif_errno_reason(p.wait_errno);
    return p;
  }
  p.wait_ok = true;
  p.usable = true;
  p.reason = "ok";
  if (keep) {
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

}  // namespace fs_tokloop

#endif /* FREESCHED_VOLCANIC_TOKEN_LOOP_UTIL_H_ */
