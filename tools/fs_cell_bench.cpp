/*
 * fs_cell_bench - Multi-Process Cell Router & TTFT Benchmark Harness
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Drives an inference cell over HTTP/1.1 TCP sockets comparing:
 *   1. round_robin      (baseline naive round-robin across hybrid replicas)
 *   2. prefix_affinity  (FreeSched prefix-block hashing + TTL + KV spillover)
 *   3. disaggregated    (FreeSched prefix-affinity + KV spillover + P/D pinning)
 *
 * Supports:
 *   - Local multi-process worker spawning (--spawn-local, default)
 *   - Pluggable external HTTP / USB-C backend URLs (--endpoints url0,url1,...)
 *     so a 3-4 Pixel 10 mini-cell or Cloud TPU slice plugs in with 0 changes
 *   - Calibrated profiles and public-spec memory traffic simulations (see README)
 */
#include "freesched/fs_cell_router.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

struct CellProfile {
  const char* name;
  double      prefill_tok_s;
  double      decode_tok_s;
  double      launch_ms;
  double      kv_hit_block_ms;
  double      kv_handoff_ms;
  double      weight_thrash_ms;
  uint64_t    base_weight_bytes;
  uint64_t    prefill_scratch_bytes;
  uint64_t    decode_scratch_bytes;
  uint64_t    kv_block_bytes;
  uint64_t    dmabuf_budget_bytes;
  uint32_t    replicas = 4u;
  double      memory_GB_s = 0.0;  /* Nonzero for public-spec simulations only */
  double      link_GB_s = 0.0;    /* One way, per replica */
};

/* Synthetic workload shared across public topologies. Decimal GB for advertised
 * capacity and bandwidth. No CPU memory spill, pooling or measured token rates.
 * Amortize one weight read over 512 prefill tokens or one decode token. */
constexpr uint64_t kGB = 1000000000ULL;
constexpr uint64_t kKvBytesPerToken = 128ULL * 1024ULL;

static CellProfile memory_profile(const char* name, uint32_t replicas, uint64_t memory_GB,
                                  double memory_GB_s, double link_GB_s) {
  CellProfile p{};
  p.name = name;
  p.replicas = replicas;
  p.memory_GB_s = memory_GB_s;
  p.link_GB_s = link_GB_s;
  p.dmabuf_budget_bytes = memory_GB * kGB;
  p.base_weight_bytes = 32 * kGB;
  p.prefill_scratch_bytes = 4 * kGB;
  p.decode_scratch_bytes = 4 * kGB;
  p.decode_tok_s = memory_GB_s * kGB / p.base_weight_bytes;
  p.prefill_tok_s = 512 * p.decode_tok_s;
  return p;
}

static const CellProfile kProfiles[] = {
    {
        "tensor_g5",
        151.2,                          /* Pixel 10 prefill tok/s */
        15.1,                           /* Pixel 10 decode tok/s */
        2.0,                            /* Dispatch launch floor ms */
        0.25,                           /* Warm KV block lookup ms */
        6.0,                            /* USB-C / DMA-BUF KV handoff ms */
        42.0,                           /* 1.5 GiB DMA-BUF weight-cache thrash penalty ms */
        960ULL * 1024ULL * 1024ULL,     /* 960 MiB resident model weights */
        384ULL * 1024ULL * 1024ULL,     /* 384 MiB pp512 scratch */
        64ULL * 1024ULL * 1024ULL,      /* 64 MiB tg128 scratch */
        2ULL * 1024ULL * 1024ULL,       /* 2 MiB per 16-token KV block */
        1536ULL * 1024ULL * 1024ULL     /* 1.5 GiB DMA-BUF working-set ceiling */
    },
    {
        "cloud_tpu_v5e",
        2400.0,
        180.0,
        0.5,
        0.04,
        0.8,
        4.5,
        4096ULL * 1024ULL * 1024ULL,
        1024ULL * 1024ULL * 1024ULL,
        256ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        16384ULL * 1024ULL * 1024ULL
    },
    {
        "cloud_tpu_v6e",
        4800.0,
        320.0,
        0.3,
        0.02,
        0.5,
        2.5,
        4096ULL * 1024ULL * 1024ULL,
        1024ULL * 1024ULL * 1024ULL,
        256ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        32768ULL * 1024ULL * 1024ULL
    },
    /* One memory domain per Spark, Mac or GPU. Never use rack aggregate bandwidth. */
    memory_profile("spark_1", 1, 128, 273, 0),
    memory_profile("spark_2", 2, 128, 273, 200.0 / 8),
    memory_profile("mac_studio_m5_512gb", 1, 512, 1200, 0),
    memory_profile("gb300_superchip", 2, 288, 8000, 1800.0 / 2),
    memory_profile("gb300_nvl72_4gpu", 4, 288, 8000, 1800.0 / 2)
};

static const CellProfile* find_profile(const char* name) {
  if (!name) {
    return &kProfiles[0];
  }
  for (size_t i = 0; i < sizeof(kProfiles) / sizeof(kProfiles[0]); ++i) {
    if (std::strcmp(kProfiles[i].name, name) == 0) {
      return &kProfiles[i];
    }
  }
  return nullptr;
}

static uint64_t steady_us(void) {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

static void sleep_scaled_ms(double ms, double time_scale) {
  if (ms <= 0.0 || time_scale <= 0.0) {
    return;
  }
  const double scaled_us = ms * 1000.0 * time_scale;
  if (scaled_us < 50.0) {
    return;
  }
  std::this_thread::sleep_for(
      std::chrono::microseconds(static_cast<uint64_t>(std::llround(scaled_us))));
}

static bool parse_u32(const char* s, uint32_t* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno     = 0;
  unsigned long v = std::strtoul(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v > 0xFFFFFFFFUL) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

static bool parse_f64(const char* s, double* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno     = 0;
  double v  = std::strtod(s, &end);
  if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

/* =========================================================================
 * Lightweight JSON Helpers (No external dependencies, -fno-exceptions)
 * ========================================================================= */

static bool json_get_str(const std::string& json, const char* key, std::string* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  size_t q1 = json.find('\"', pos + 1);
  if (q1 == std::string::npos) return false;
  size_t q2 = json.find('\"', q1 + 1);
  if (q2 == std::string::npos) return false;
  *out = json.substr(q1 + 1, q2 - q1 - 1);
  return true;
}

static bool json_get_u64(const std::string& json, const char* key, uint64_t* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  char* end = nullptr;
  errno     = 0;
  unsigned long long v = std::strtoull(json.c_str() + pos, &end, 10);
  if (errno != 0 || end == json.c_str() + pos) return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

static bool json_get_f64(const std::string& json, const char* key, double* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  char* end = nullptr;
  errno     = 0;
  double v  = std::strtod(json.c_str() + pos, &end);
  if (errno != 0 || end == json.c_str() + pos || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

static bool json_get_u64_array(const std::string& json,
                               const char*        key,
                               std::vector<uint64_t>* out) {
  out->clear();
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = json.find(pat);
  if (pos == std::string::npos) return false;
  pos = json.find('[', pos + pat.size());
  if (pos == std::string::npos) return false;
  size_t end_b = json.find(']', pos);
  if (end_b == std::string::npos) return false;

  const char* p = json.c_str() + pos + 1;
  const char* limit = json.c_str() + end_b;
  while (p < limit) {
    while (p < limit && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    if (p >= limit) break;
    char* next = nullptr;
    errno      = 0;
    unsigned long long v = std::strtoull(p, &next, 10);
    if (errno != 0 || next == p) break;
    out->push_back(static_cast<uint64_t>(v));
    p = next;
  }
  return true;
}

/* =========================================================================
 * POSIX Socket Helpers
 * ========================================================================= */

static bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

struct ParsedUrl {
  std::string host;
  uint16_t    port;
};

static bool parse_http_url(const std::string& url, ParsedUrl* out) {
  std::string rest = url;
  if (rest.rfind("http://", 0) == 0) {
    rest = rest.substr(7);
  } else if (rest.rfind("https://", 0) == 0) {
    return false;
  }
  size_t slash = rest.find('/');
  if (slash != std::string::npos) {
    rest = rest.substr(0, slash);
  }
  size_t colon = rest.rfind(':');
  if (colon == std::string::npos) {
    out->host = rest;
    out->port = 80u;
    return !out->host.empty();
  }
  out->host = rest.substr(0, colon);
  uint32_t p = 0u;
  if (!parse_u32(rest.substr(colon + 1).c_str(), &p) || p == 0u || p > 65535u) {
    return false;
  }
  out->port = static_cast<uint16_t>(p);
  return !out->host.empty();
}

static int connect_tcp(const ParsedUrl& url) {
  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family   = AF_INET;
  hints.ai_socktype = SOCK_STREAM;

  char port_buf[16];
  std::snprintf(port_buf, sizeof(port_buf), "%u", static_cast<unsigned>(url.port));

  struct addrinfo* res = nullptr;
  if (getaddrinfo(url.host.c_str(), port_buf, &hints, &res) != 0 || !res) {
    return -1;
  }

  int fd = -1;
  for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
    fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd < 0) continue;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv;
    tv.tv_sec  = 30;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
      break;
    }
    ::close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  return fd;
}

/* =========================================================================
 * Replica Server Implementation (--serve)
 * ========================================================================= */

struct ReplicaState {
  uint32_t           node_id;
  fs_cell_role_t     role;
  const CellProfile* profile;
  uint64_t           kv_capacity_blocks;
  double             time_scale;

  std::mutex               mu;
  std::list<uint64_t>      kv_lru;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> kv_map;
  uint64_t                 kv_used_blocks;
  uint32_t                 inflight;
  int                      last_phase_was_prefill;
  uint64_t                 weight_thrash_events;
  uint64_t                 exec_seq;

  std::mutex               exec_mu; /* Serializes accelerator hardware execution */
  std::atomic<bool>        stop_requested;
};

static bool is_loopback_peer(int fd) {
  struct sockaddr_storage ss;
  socklen_t               len = sizeof(ss);
  if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) != 0) {
    return false;
  }
  if (ss.ss_family == AF_INET) {
    const auto* sin = reinterpret_cast<const struct sockaddr_in*>(&ss);
    return ntohl(sin->sin_addr.s_addr) == INADDR_LOOPBACK;
  }
  if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
    return IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr);
  }
  return false;
}

static uint64_t replica_active_dmabuf_locked(const ReplicaState* st, int is_prefill) {
  const uint64_t scratch = is_prefill ? st->profile->prefill_scratch_bytes
                                      : st->profile->decode_scratch_bytes;
  return st->profile->base_weight_bytes + scratch +
         st->kv_used_blocks * st->profile->kv_block_bytes;
}

static void replica_touch_blocks_locked(ReplicaState* st,
                                        const std::vector<uint64_t>& hashes,
                                        uint32_t* out_hit_blocks,
                                        std::vector<uint64_t>* out_evicted) {
  if (out_evicted) out_evicted->clear();
  uint32_t hits = 0u;
  /* Contiguous longest-prefix check */
  for (size_t i = 0; i < hashes.size(); ++i) {
    auto it = st->kv_map.find(hashes[i]);
    if (it != st->kv_map.end()) {
      hits = static_cast<uint32_t>(i + 1u);
      st->kv_lru.splice(st->kv_lru.begin(), st->kv_lru, it->second);
    } else {
      break;
    }
  }
  /* Insert missing prefix blocks with bounded LRU eviction */
  for (size_t i = 0; i < hashes.size(); ++i) {
    const uint64_t h  = hashes[i];
    auto           it = st->kv_map.find(h);
    if (it != st->kv_map.end()) {
      st->kv_lru.splice(st->kv_lru.begin(), st->kv_lru, it->second);
    } else {
      while (st->kv_lru.size() >= st->kv_capacity_blocks && !st->kv_lru.empty()) {
        const uint64_t ev = st->kv_lru.back();
        st->kv_map.erase(ev);
        st->kv_lru.pop_back();
        if (out_evicted) out_evicted->push_back(ev);
      }
      st->kv_lru.push_front(h);
      st->kv_map[h] = st->kv_lru.begin();
    }
  }
  st->kv_used_blocks = static_cast<uint64_t>(st->kv_lru.size());
  *out_hit_blocks    = hits;
}

static std::string format_u64_array_json(const std::vector<uint64_t>& vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += std::to_string(vals[i]);
  }
  out.push_back(']');
  return out;
}

static void send_http_json(int fd, int code, const std::string& body) {
  char hdr[256];
  int  n = std::snprintf(
      hdr, sizeof(hdr),
      "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
      code, code == 200 ? "OK" : "BAD", body.size());
  if (n > 0) {
    send_all(fd, hdr, static_cast<size_t>(n));
    send_all(fd, body.data(), body.size());
  }
}

static void handle_client_conn(int cfd, ReplicaState* st, int listen_fd) {
  struct timeval tv;
  tv.tv_sec  = 10;
  tv.tv_usec = 0;
  setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  std::string raw;
  char        buf[4096];
  size_t      content_len = 0u;
  size_t      hdr_end     = std::string::npos;

  while (true) {
    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 16u * 1024u * 1024u) {
      send_http_json(cfd, 413, "{\"ok\":false,\"error\":\"payload_too_large\"}\n");
      ::close(cfd);
      return;
    }
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
      if (hdr_end != std::string::npos) {
        std::string hdrs = raw.substr(0, hdr_end);
        size_t      cl   = hdrs.find("Content-Length:");
        if (cl == std::string::npos) cl = hdrs.find("content-length:");
        if (cl != std::string::npos) {
          content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
          if (content_len > 16u * 1024u * 1024u) {
            send_http_json(cfd, 413, "{\"ok\":false,\"error\":\"payload_too_large\"}\n");
            ::close(cfd);
            return;
          }
        }
      }
    }
    if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4u + content_len) {
      break;
    }
  }

  if (hdr_end == std::string::npos || raw.size() < hdr_end + 4u + content_len) {
    ::close(cfd);
    return;
  }

  std::string first_line = raw.substr(0, raw.find("\r\n"));
  std::string body       = raw.substr(hdr_end + 4u, content_len);

  if (first_line.rfind("GET /health", 0) == 0) {
    std::lock_guard<std::mutex> lk(st->mu);
    char resp[512];
    std::snprintf(resp, sizeof(resp),
                  "{\"ok\":true,\"node_id\":%u,\"role\":\"%s\",\"profile\":\"%s\","
                  "\"kv_used_blocks\":%llu,\"kv_capacity_blocks\":%llu,"
                  "\"inflight\":%u,\"active_dmabuf_bytes\":%llu,\"weight_thrash_events\":%llu}\n",
                  st->node_id, fs_cell_role_name(st->role), st->profile->name,
                  static_cast<unsigned long long>(st->kv_used_blocks),
                  static_cast<unsigned long long>(st->kv_capacity_blocks),
                  st->inflight,
                  static_cast<unsigned long long>(replica_active_dmabuf_locked(st, 0)),
                  static_cast<unsigned long long>(st->weight_thrash_events));
    send_http_json(cfd, 200, resp);
    ::close(cfd);
    return;
  }

  if (first_line.rfind("POST /shutdown", 0) == 0) {
    if (!is_loopback_peer(cfd)) {
      send_http_json(cfd, 403, "{\"ok\":false,\"error\":\"loopback_only\"}\n");
      ::close(cfd);
      return;
    }
    st->stop_requested.store(true);
    send_http_json(cfd, 200, "{\"ok\":true,\"shutting_down\":true}\n");
    ::close(cfd);
    ::shutdown(listen_fd, SHUT_RD);
    return;
  }

  if (first_line.rfind("POST /reset", 0) == 0) {
    if (!is_loopback_peer(cfd)) {
      send_http_json(cfd, 403, "{\"ok\":false,\"error\":\"loopback_only\"}\n");
      ::close(cfd);
      return;
    }
    std::lock_guard<std::mutex> lk(st->mu);
    st->kv_lru.clear();
    st->kv_map.clear();
    st->kv_used_blocks         = 0ULL;
    st->inflight               = 0u;
    st->last_phase_was_prefill = -1;
    st->weight_thrash_events   = 0ULL;
    st->exec_seq               = 0ULL;
    send_http_json(cfd, 200, "{\"ok\":true,\"reset\":true}\n");
    ::close(cfd);
    return;
  }

  if (first_line.rfind("POST /v1/infer", 0) != 0) {
    send_http_json(cfd, 404, "{\"ok\":false,\"error\":\"not_found\"}\n");
    ::close(cfd);
    return;
  }

  std::string phase = "hybrid";
  json_get_str(body, "phase", &phase);
  uint64_t prompt_tokens = 512ULL;
  uint64_t gen_tokens    = 64ULL;
  uint64_t block_tokens  = 16ULL;
  json_get_u64(body, "prompt_tokens", &prompt_tokens);
  json_get_u64(body, "gen_tokens", &gen_tokens);
  json_get_u64(body, "block_tokens", &block_tokens);
  if (block_tokens == 0ULL) block_tokens = 16ULL;

  std::vector<uint64_t> prefix_hashes;
  json_get_u64_array(body, "prefix_hashes", &prefix_hashes);

  const uint64_t arrive_us = steady_us();
  {
    std::lock_guard<std::mutex> lk(st->mu);
    st->inflight++;
  }

  /* Wait for exclusive accelerator lane (real head-of-line queueing!) */
  std::unique_lock<std::mutex> exec_lk(st->exec_mu);
  const uint64_t               exec_start_us = steady_us();
  const double                 queue_wait_ms =
      static_cast<double>(exec_start_us - arrive_us) / 1000.0;

  uint32_t              hit_blocks  = 0u;
  uint64_t              kv_used_now = 0ULL;
  uint64_t              thrash_ev   = 0ULL;
  uint64_t              exec_seq    = 0ULL;
  double                thrash_ms   = 0.0;
  uint64_t              dmabuf_now  = 0ULL;
  std::vector<uint64_t> evicted_hashes;

  const bool do_prefill = (phase == "hybrid" || phase == "prefill");
  const bool do_decode  = (phase == "hybrid" || phase == "decode");

  {
    std::lock_guard<std::mutex> lk(st->mu);
    if (do_prefill) {
      replica_touch_blocks_locked(st, prefix_hashes, &hit_blocks, &evicted_hashes);
    } else {
      /* Decode-only checks whether KV blocks already live on this node */
      for (size_t i = 0; i < prefix_hashes.size(); ++i) {
        if (st->kv_map.find(prefix_hashes[i]) != st->kv_map.end()) {
          hit_blocks = static_cast<uint32_t>(i + 1u);
        } else {
          break;
        }
      }
      /* Ensure decode allocates output KV slots */
      if (!prefix_hashes.empty() && hit_blocks == 0u) {
        uint32_t ignored = 0u;
        replica_touch_blocks_locked(st, prefix_hashes, &ignored, &evicted_hashes);
      }
    }

    kv_used_now = st->kv_used_blocks;
    dmabuf_now  = replica_active_dmabuf_locked(st, do_prefill ? 1 : 0);

    /* Mixed pp512 + tg128 on a hybrid node triggers 1.5 GiB DMA-BUF weight thrash
     * whenever the active working set exceeds the working-set ceiling. */
    if (phase == "hybrid" && dmabuf_now > st->profile->dmabuf_budget_bytes) {
      thrash_ev = 1ULL;
      thrash_ms = st->profile->weight_thrash_ms;
      st->weight_thrash_events += thrash_ev;
    } else if (st->role == FS_CELL_ROLE_HYBRID &&
               st->last_phase_was_prefill != -1 &&
               st->last_phase_was_prefill != (do_prefill ? 1 : 0) &&
               dmabuf_now > st->profile->dmabuf_budget_bytes) {
      thrash_ev = 1ULL;
      thrash_ms = st->profile->weight_thrash_ms;
      st->weight_thrash_events += thrash_ev;
    }
    st->last_phase_was_prefill = do_decode ? 0 : 1;
    exec_seq                   = ++st->exec_seq;
  }

  uint64_t hit_tokens = static_cast<uint64_t>(hit_blocks) * block_tokens;
  if (hit_tokens > prompt_tokens) hit_tokens = prompt_tokens;
  const uint64_t miss_tokens = do_prefill ? (prompt_tokens - hit_tokens) : 0ULL;

  double prefill_ms = 0.0;
  if (do_prefill) {
    prefill_ms = st->profile->launch_ms +
                 (static_cast<double>(miss_tokens) / st->profile->prefill_tok_s) * 1000.0 +
                 static_cast<double>(hit_blocks) * st->profile->kv_hit_block_ms +
                 thrash_ms;
  }

  double first_tok_decode_ms = 0.0;
  double rem_decode_ms       = 0.0;
  double decode_ms           = 0.0;
  if (do_decode && gen_tokens > 0ULL) {
    const double thrash_slowdown =
        (phase == "hybrid" && dmabuf_now > st->profile->dmabuf_budget_bytes) ? 1.35 : 1.0;
    const double tok_ms = (1000.0 / st->profile->decode_tok_s) * thrash_slowdown;
    const double dec_launch = (phase == "decode") ? st->profile->launch_ms : 0.0;
    first_tok_decode_ms = dec_launch + tok_ms;
    rem_decode_ms       = static_cast<double>(gen_tokens - 1ULL) * tok_ms;
    decode_ms           = first_tok_decode_ms + rem_decode_ms;
  }

  const std::string evicted_json = format_u64_array_json(evicted_hashes);

  if (phase == "hybrid" || (phase == "decode" && gen_tokens > 0ULL)) {
    /* Stream 2-line chunked response: flush line 1 at equivalent first-token event
     * (after prefill + 1st decode token for hybrid, or decode launch + 1st decode token
     * for disaggregated decode) so both arms measure identical TTFT milestones. */
    const char* hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    send_all(cfd, hdr, std::strlen(hdr));

    sleep_scaled_ms(prefill_ms + first_tok_decode_ms, st->time_scale);

    char line1[512];
    int  l1_len = std::snprintf(
        line1, sizeof(line1),
        "{\"event\":\"first_token\",\"node_id\":%u,\"cache_hit_tokens\":%llu,"
        "\"cache_miss_tokens\":%llu,\"prefill_ms\":%.4f,\"queue_wait_ms\":%.4f}\n",
        st->node_id,
        static_cast<unsigned long long>(hit_tokens),
        static_cast<unsigned long long>(miss_tokens),
        prefill_ms, queue_wait_ms);
    if (l1_len > 0) {
      char chunk_hdr[32];
      int  ch_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%x\r\n", l1_len);
      send_all(cfd, chunk_hdr, static_cast<size_t>(ch_len));
      send_all(cfd, line1, static_cast<size_t>(l1_len));
      send_all(cfd, "\r\n", 2u);
    }

    sleep_scaled_ms(rem_decode_ms, st->time_scale);

    std::string line2;
    {
      char prefix_buf[512];
      std::snprintf(
          prefix_buf, sizeof(prefix_buf),
          "{\"event\":\"done\",\"ok\":true,\"node_id\":%u,\"exec_seq\":%llu,\"decode_ms\":%.4f,"
          "\"kv_used_blocks\":%llu,\"kv_capacity_blocks\":%llu,"
          "\"active_dmabuf_bytes\":%llu,\"weight_thrash_events\":%llu,\"evicted_hashes\":",
          st->node_id, static_cast<unsigned long long>(exec_seq), decode_ms,
          static_cast<unsigned long long>(kv_used_now),
          static_cast<unsigned long long>(st->kv_capacity_blocks),
          static_cast<unsigned long long>(dmabuf_now),
          static_cast<unsigned long long>(thrash_ev));
      line2 = std::string(prefix_buf) + evicted_json + "}\n";
    }
    char chunk_hdr[32];
    int  ch_len = std::snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", line2.size());
    send_all(cfd, chunk_hdr, static_cast<size_t>(ch_len));
    send_all(cfd, line2.data(), line2.size());
    send_all(cfd, "\r\n0\r\n\r\n", 7u);
  } else {
    sleep_scaled_ms(prefill_ms + decode_ms, st->time_scale);
    char prefix_buf[512];
    std::snprintf(
        prefix_buf, sizeof(prefix_buf),
        "{\"ok\":true,\"node_id\":%u,\"exec_seq\":%llu,\"phase\":\"%s\",\"cache_hit_tokens\":%llu,"
        "\"cache_miss_tokens\":%llu,\"prefill_ms\":%.4f,\"decode_ms\":%.4f,"
        "\"queue_wait_ms\":%.4f,\"kv_used_blocks\":%llu,\"kv_capacity_blocks\":%llu,"
        "\"active_dmabuf_bytes\":%llu,\"weight_thrash_events\":%llu,\"evicted_hashes\":",
        st->node_id, static_cast<unsigned long long>(exec_seq), phase.c_str(),
        static_cast<unsigned long long>(hit_tokens),
        static_cast<unsigned long long>(miss_tokens),
        prefill_ms, decode_ms, queue_wait_ms,
        static_cast<unsigned long long>(kv_used_now),
        static_cast<unsigned long long>(st->kv_capacity_blocks),
        static_cast<unsigned long long>(dmabuf_now),
        static_cast<unsigned long long>(thrash_ev));
    std::string resp = std::string(prefix_buf) + evicted_json + "}\n";
    send_http_json(cfd, 200, resp);
  }

  exec_lk.unlock();
  {
    std::lock_guard<std::mutex> lk(st->mu);
    if (st->inflight > 0u) st->inflight--;
  }
  ::close(cfd);
}

static int run_server(const char*       host,
                      uint16_t          port,
                      uint32_t          node_id,
                      fs_cell_role_t    role,
                      const CellProfile* profile,
                      uint64_t          kv_cap_blocks,
                      double            time_scale) {
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    std::perror("socket");
    return 1;
  }
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  struct sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port   = htons(port);
  if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  }

  if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    ::close(lfd);
    return 1;
  }
  if (::listen(lfd, 64) != 0) {
    std::perror("listen");
    ::close(lfd);
    return 1;
  }

  ReplicaState st;
  st.node_id                = node_id;
  st.role                   = role;
  st.profile                = profile;
  st.kv_capacity_blocks     = kv_cap_blocks;
  st.time_scale             = time_scale;
  st.kv_used_blocks         = 0ULL;
  st.inflight               = 0u;
  st.last_phase_was_prefill = -1;
  st.weight_thrash_events   = 0ULL;
  st.exec_seq               = 0ULL;
  st.stop_requested.store(false);

  std::mutex              q_mu;
  std::condition_variable q_cv;
  std::deque<int>         conn_queue;
  const size_t            kMaxPending = 128u;
  const size_t            kWorkerThreads = 16u;

  std::vector<std::thread> workers;
  workers.reserve(kWorkerThreads);
  for (size_t t = 0u; t < kWorkerThreads; ++t) {
    workers.emplace_back([&]() {
      while (true) {
        int cfd = -1;
        {
          std::unique_lock<std::mutex> lk(q_mu);
          q_cv.wait(lk, [&]() { return !conn_queue.empty() || st.stop_requested.load(); });
          if (conn_queue.empty() && st.stop_requested.load()) {
            break;
          }
          cfd = conn_queue.front();
          conn_queue.pop_front();
        }
        if (cfd >= 0) {
          handle_client_conn(cfd, &st, lfd);
        }
      }
      if (st.stop_requested.load()) {
        q_cv.notify_all();
      }
    });
  }

  while (!st.stop_requested.load()) {
    struct pollfd pfd;
    pfd.fd      = lfd;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    int pr      = ::poll(&pfd, 1, 50);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0) {
      continue;
    }
    int cfd = ::accept(lfd, nullptr, nullptr);
    if (cfd < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      break;
    }
    bool queued = false;
    {
      std::lock_guard<std::mutex> lk(q_mu);
      if (!st.stop_requested.load() && conn_queue.size() < kMaxPending) {
        conn_queue.push_back(cfd);
        queued = true;
      }
    }
    if (queued) {
      q_cv.notify_one();
    } else {
      send_http_json(cfd, 503, "{\"ok\":false,\"error\":\"server_busy\"}\n");
      ::close(cfd);
    }
  }

  q_cv.notify_all();
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }
  ::close(lfd);
  return 0;
}

/* =========================================================================
 * HTTP Client Helpers (Supports both chunked streaming and single JSON)
 * ========================================================================= */

struct InferResponse {
  bool                  ok;
  uint64_t              cache_hit_tokens;
  uint64_t              cache_miss_tokens;
  uint64_t              kv_used_blocks;
  uint64_t              kv_capacity_blocks;
  uint64_t              active_dmabuf_bytes;
  uint64_t              weight_thrash_events;
  uint64_t              exec_seq;
  std::vector<uint64_t> evicted_hashes;
  double                prefill_ms;
  double                decode_ms;
  double                queue_wait_ms;
  uint64_t              first_token_us;
  double                wall_ttft_ms;
  double                wall_total_ms;
};

static bool http_status_is_200(const std::string& raw, size_t hdr_end) {
  size_t eol = raw.find("\r\n");
  if (eol == std::string::npos || eol > hdr_end) return false;
  std::string line = raw.substr(0, eol);
  return line.rfind("HTTP/1.", 0) == 0 && line.find(" 200") != std::string::npos;
}

static bool http_simple_request(const ParsedUrl& url,
                                const char*      method,
                                const char*      path,
                                const std::string& body,
                                std::string*     out_body) {
  int fd = connect_tcp(url);
  if (fd < 0) return false;

  char hdr[512];
  int  n = std::snprintf(
      hdr, sizeof(hdr),
      "%s %s HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      method, path, url.host.c_str(), static_cast<unsigned>(url.port), body.size());
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n)) ||
      (!body.empty() && !send_all(fd, body.data(), body.size()))) {
    ::close(fd);
    return false;
  }

  std::string raw;
  char        buf[4096];
  while (true) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, static_cast<size_t>(r));
  }
  ::close(fd);

  size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos || !http_status_is_200(raw, hdr_end)) return false;
  if (out_body) {
    *out_body = raw.substr(hdr_end + 4u);
  }
  return true;
}

static bool http_infer_request(const ParsedUrl&             url,
                               uint64_t                     request_id,
                               const char*                  phase,
                               uint32_t                     prompt_tokens,
                               uint32_t                     gen_tokens,
                               uint32_t                     block_tokens,
                               const std::vector<uint64_t>& hashes,
                               InferResponse*               out) {
  out->ok                   = false;
  out->cache_hit_tokens     = 0ULL;
  out->cache_miss_tokens    = 0ULL;
  out->kv_used_blocks       = 0ULL;
  out->kv_capacity_blocks   = 0ULL;
  out->active_dmabuf_bytes  = 0ULL;
  out->weight_thrash_events = 0ULL;
  out->exec_seq             = 0ULL;
  out->evicted_hashes.clear();
  out->prefill_ms     = 0.0;
  out->decode_ms      = 0.0;
  out->queue_wait_ms  = 0.0;
  out->first_token_us = 0ULL;
  out->wall_ttft_ms   = 0.0;
  out->wall_total_ms  = 0.0;

  std::string body = "{\"request_id\":" + std::to_string(request_id) +
                     ",\"phase\":\"" + phase + "\"" +
                     ",\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                     ",\"gen_tokens\":" + std::to_string(gen_tokens) +
                     ",\"block_tokens\":" + std::to_string(block_tokens) +
                     ",\"prefix_hashes\":[";
  for (size_t i = 0; i < hashes.size(); ++i) {
    if (i > 0) body.push_back(',');
    body += std::to_string(hashes[i]);
  }
  body += "]}";

  const uint64_t t_start = steady_us();
  int            fd      = connect_tcp(url);
  if (fd < 0) return false;

  char hdr[512];
  int  n = std::snprintf(
      hdr, sizeof(hdr),
      "POST /v1/infer HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      url.host.c_str(), static_cast<unsigned>(url.port), body.size());
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n)) ||
      !send_all(fd, body.data(), body.size())) {
    ::close(fd);
    return false;
  }

  std::string raw;
  char        buf[4096];
  bool        saw_first_token = false;
  bool        recv_err        = false;
  uint64_t    t_first_token   = 0ULL;
  size_t      hdr_end         = std::string::npos;

  while (true) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r < 0) {
      if (errno == EINTR) continue;
      recv_err = true;
      break;
    }
    if (r == 0) break;
    raw.append(buf, static_cast<size_t>(r));
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
    }
    if (!saw_first_token && hdr_end != std::string::npos) {
      std::string payload = raw.substr(hdr_end + 4u);
      size_t      ft_pos  = payload.find("\"first_token\"");
      if (ft_pos != std::string::npos && payload.find('\n', ft_pos) != std::string::npos) {
        t_first_token   = steady_us();
        saw_first_token = true;
      }
    }
  }
  const uint64_t t_done = steady_us();
  ::close(fd);

  if (recv_err || hdr_end == std::string::npos || !http_status_is_200(raw, hdr_end)) {
    return false;
  }

  const std::string hdrs    = raw.substr(0, hdr_end);
  const std::string payload = raw.substr(hdr_end + 4u);
  const bool        chunked = (hdrs.find("Transfer-Encoding: chunked") != std::string::npos ||
                        hdrs.find("transfer-encoding: chunked") != std::string::npos);

  if (chunked) {
    const size_t done_pos = payload.find("\"done\"");
    if (!saw_first_token || done_pos == std::string::npos ||
        payload.find('\n', done_pos) == std::string::npos ||
        payload.find("\r\n0\r\n\r\n") == std::string::npos) {
      return false;
    }
    out->first_token_us = t_first_token;
    out->wall_ttft_ms   = static_cast<double>(t_first_token - t_start) / 1000.0;
  } else {
    if (payload.find("\"ok\":true") == std::string::npos) {
      return false;
    }
    out->first_token_us = t_done;
    out->wall_ttft_ms   = static_cast<double>(t_done - t_start) / 1000.0;
  }
  out->wall_total_ms = static_cast<double>(t_done - t_start) / 1000.0;

  /* Parse fields across chunked lines or single JSON body */
  json_get_u64(payload, "cache_hit_tokens", &out->cache_hit_tokens);
  json_get_u64(payload, "cache_miss_tokens", &out->cache_miss_tokens);
  json_get_u64(payload, "kv_used_blocks", &out->kv_used_blocks);
  json_get_u64(payload, "kv_capacity_blocks", &out->kv_capacity_blocks);
  json_get_u64(payload, "active_dmabuf_bytes", &out->active_dmabuf_bytes);
  json_get_u64(payload, "weight_thrash_events", &out->weight_thrash_events);
  json_get_u64(payload, "exec_seq", &out->exec_seq);
  json_get_u64_array(payload, "evicted_hashes", &out->evicted_hashes);
  json_get_f64(payload, "prefill_ms", &out->prefill_ms);
  json_get_f64(payload, "decode_ms", &out->decode_ms);
  json_get_f64(payload, "queue_wait_ms", &out->queue_wait_ms);
  out->ok = true;
  return true;
}

/* =========================================================================
 * Multi-Turn Agent Trace Generator & Benchmark Driver
 * ========================================================================= */

struct TraceTurn {
  uint64_t              request_id;
  uint32_t              session_id;
  uint32_t              archetype_id;
  uint32_t              turn_idx;
  uint32_t              prompt_tokens;
  uint32_t              gen_tokens;
  std::vector<uint64_t> block_hashes;
  uint64_t              hash_us;
};

static bool build_agent_trace(uint32_t num_sessions,
                              uint32_t turns_per_session,
                              uint32_t num_archetypes,
                              uint32_t shared_sys_tokens,
                              uint32_t turn_delta_tokens,
                              uint32_t gen_tokens,
                              uint32_t block_tokens,
                              uint32_t client_mutation_pct,
                              uint64_t seed,
                              std::vector<TraceTurn>* out_trace) {
  out_trace->clear();
  if (block_tokens == 0u || num_sessions == 0u || turns_per_session == 0u) {
    return false;
  }
  const uint64_t total_reqs = static_cast<uint64_t>(num_sessions) * turns_per_session;
  const uint64_t max_prompt = static_cast<uint64_t>(shared_sys_tokens) +
                              static_cast<uint64_t>(turns_per_session) * turn_delta_tokens;
  if (total_reqs > 100000ULL || max_prompt > 1048576ULL || max_prompt > UINT32_MAX) {
    return false;
  }
  out_trace->reserve(static_cast<size_t>(total_reqs));

  /* Interleave turns across concurrent agent sessions (realistic multi-turn arrivals) */
  uint64_t req_id = 1ULL;
  for (uint32_t t = 0; t < turns_per_session; ++t) {
    for (uint32_t s = 0; s < num_sessions; ++s) {
      /* Skew archetype 0 (25%) to exercise hot-prefix KV pressure & spillover */
      uint32_t arch = 0u;
      if (num_archetypes > 1u) {
        const uint32_t bucket = s % 4u;
        arch = (bucket == 0u) ? 0u : (1u + ((s - 1u) % (num_archetypes - 1u)));
        if (arch >= num_archetypes) arch = 0u;
      }

      const uint64_t prompt_toks64 = static_cast<uint64_t>(shared_sys_tokens) +
                                     static_cast<uint64_t>(t + 1u) * turn_delta_tokens;
      if (prompt_toks64 < shared_sys_tokens || prompt_toks64 > 1048576ULL) {
        return false;
      }
      const uint32_t        prompt_toks = static_cast<uint32_t>(prompt_toks64);
      std::vector<uint32_t> tokens(prompt_toks);

      for (uint32_t i = 0; i < shared_sys_tokens; ++i) {
        tokens[i] = static_cast<uint32_t>(0x100000u + arch * 10000u + i);
      }
      /* Optional mid-chat client prefix mutation (e.g. tool-schema drift at block 2) */
      if (t > 0u && client_mutation_pct > 0u) {
        const uint64_t roll = ((req_id * 2654435761ULL + seed) >> 16u) % 100ULL;
        if (roll < client_mutation_pct &&
            static_cast<uint64_t>(shared_sys_tokens) > static_cast<uint64_t>(block_tokens) * 2ULL) {
          tokens[block_tokens * 2u] ^= 0x5A5Au;
        }
      }
      for (uint32_t i = shared_sys_tokens; i < prompt_toks; ++i) {
        tokens[i] = static_cast<uint32_t>(
            0x2000000u + (static_cast<uint64_t>(s) * 100000ULL) + i + (seed & 0xFFu));
      }

      const uint64_t h0 = steady_us();
      size_t         num_blocks = 0u;
      fs_cell_hash_tokens(tokens.data(), tokens.size(), block_tokens, nullptr, 0u, &num_blocks);
      std::vector<uint64_t> hashes(num_blocks);
      fs_cell_hash_tokens(tokens.data(), tokens.size(), block_tokens,
                          hashes.data(), hashes.size(), &num_blocks);
      const uint64_t h1 = steady_us();

      TraceTurn item;
      item.request_id    = req_id++;
      item.session_id    = s;
      item.archetype_id  = arch;
      item.turn_idx      = t;
      item.prompt_tokens = prompt_toks;
      item.gen_tokens    = gen_tokens;
      item.block_hashes  = std::move(hashes);
      item.hash_us       = h1 - h0;
      out_trace->push_back(std::move(item));
    }
  }
  return true;
}

static double percentile_ms(std::vector<double> vals, double pct) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double pos = (pct / 100.0) * static_cast<double>(vals.size() - 1u);
  const size_t lo  = static_cast<size_t>(std::floor(pos));
  const size_t hi  = static_cast<size_t>(std::ceil(pos));
  const double f   = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - f) + vals[hi] * f;
}

struct ArmResult {
  bool        ok;
  std::string policy_name;
  double      wall_ms;
  double      cache_hit_rate_pct;
  double      cache_miss_rate_pct;
  double      p50_ttft_ms;
  double      p95_ttft_ms;
  double      p99_ttft_ms;
  double      effective_tok_s_per_node;
  double      decode_tok_s_per_node;
  uint64_t    total_prompt_tokens;
  uint64_t    total_gen_tokens;
  uint64_t    total_hit_tokens;
  uint64_t    total_miss_tokens;
  uint64_t    kv_spillovers;
  uint64_t    role_pinned_routes;
  uint64_t    kv_handoff_bytes;
  uint64_t    oom_rejections;
  uint64_t    transport_errors;
  uint64_t    weight_thrash_events;
  uint64_t    miss_cold;
  uint64_t    miss_server_routing;
  uint64_t    miss_server_eviction_or_spill;
  uint64_t    miss_server_alignment;
  uint64_t    miss_client_prefix_mutation;
  uint64_t    client_invalidated_blocks;
  double      avg_hash_us;
  double      avg_route_us;
  double      avg_queue_wait_ms;
  double      avg_prefill_ms;
  double      avg_kv_handoff_ms;
  double      avg_decode_ms;
};

static ArmResult run_arm(fs_cell_policy_t                policy,
                         const CellProfile*              profile,
                         const std::vector<ParsedUrl>&   urls,
                         const std::vector<fs_cell_role_t>& roles,
                         const std::vector<TraceTurn>&   trace,
                         uint64_t                        kv_cap_blocks,
                         uint32_t                        block_tokens,
                         uint32_t                        concurrency,
                         double                          time_scale,
                         float                           soft_wm,
                         float                           hard_wm) {
  const size_t num_nodes = urls.size();

  /* Reset all replica HTTP workers cleanly before this arm */
  for (size_t i = 0; i < num_nodes; ++i) {
    http_simple_request(urls[i], "POST", "/reset", "{}", nullptr);
  }

  fs_cell_router_config_t rcfg = fs_cell_router_config_default();
  rcfg.policy                   = policy;
  rcfg.block_tokens             = block_tokens;
  rcfg.kv_soft_watermark        = soft_wm;
  rcfg.kv_hard_watermark        = hard_wm;
  rcfg.affinity_ttl_ms          = 300000ULL;
  rcfg.dmabuf_working_set_bytes = profile->dmabuf_budget_bytes;

  fs_cell_router_t* router = nullptr;
  if (fs_cell_router_create(&rcfg, &router) != FS_OK || !router) {
    ArmResult err_res{};
    err_res.ok          = false;
    err_res.policy_name = fs_cell_policy_name(policy);
    return err_res;
  }

  for (size_t i = 0; i < num_nodes; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id             = static_cast<uint32_t>(i);
    nd.role                = roles[i];
    nd.healthy             = 1;
    nd.epoch_id            = 1ULL;
    nd.kv_capacity_blocks  = kv_cap_blocks;
    nd.dmabuf_budget_bytes = profile->dmabuf_budget_bytes;
    if (fs_cell_router_upsert_node(router, &nd) != FS_OK) {
      fs_cell_router_destroy(router);
      ArmResult err_res{};
      err_res.ok          = false;
      err_res.policy_name = fs_cell_policy_name(policy);
      return err_res;
    }
  }

  std::mutex              agg_mu;
  std::condition_variable slot_cv;
  std::vector<double>     ttfts_ms;
  ttfts_ms.reserve(trace.size());

  uint64_t total_prompt  = 0ULL;
  uint64_t total_gen     = 0ULL;
  uint64_t total_hits    = 0ULL;
  uint64_t total_misses  = 0ULL;
  uint64_t thrash_ev     = 0ULL;
  uint64_t handoff_bytes = 0ULL;
  uint64_t oom_rej       = 0ULL;
  uint64_t xport_err     = 0ULL;
  uint64_t sum_hash_us   = 0ULL;
  uint64_t sum_route_us  = 0ULL;
  double   sum_q_ms      = 0.0;
  double   sum_pre_ms    = 0.0;
  double   sum_ho_ms     = 0.0;
  double   sum_dec_ms    = 0.0;

  /* Track active pinned KV blocks + inflight counts + monotonic execution seq on coordinator */
  std::vector<uint32_t> node_inflight(num_nodes, 0u);
  std::vector<uint64_t> node_kv_active(num_nodes, 0ULL);
  std::vector<uint64_t> node_exec_seq(num_nodes, 0ULL);

  auto record_resident_after_evict = [&](uint32_t nid, uint64_t epoch_id,
                                         const std::vector<uint64_t>& hashes,
                                         const std::vector<uint64_t>& evicted,
                                         uint64_t exec_seq) {
    /* Only restore warm stamps if this response reflects a newer replica execution sequence. */
    if (!hashes.empty() && (exec_seq == 0ULL || exec_seq > node_exec_seq[nid])) {
      std::vector<uint64_t> resident;
      resident.reserve(hashes.size());
      for (uint64_t h : hashes) {
        if (std::find(evicted.begin(), evicted.end(), h) == evicted.end()) {
          resident.push_back(h);
        }
      }
      if (!resident.empty()) {
        fs_cell_router_record_warm_blocks(router, nid, epoch_id, resident.data(),
                                          static_cast<uint32_t>(resident.size()), 0ULL);
      }
    }
    if (exec_seq > node_exec_seq[nid]) {
      node_exec_seq[nid] = exec_seq;
    }
    if (!evicted.empty()) {
      fs_cell_router_evict_node_blocks(router, nid, epoch_id, evicted.data(),
                                       static_cast<uint32_t>(evicted.size()));
    }
  };

  auto projected_reservation_blocks = [&](const fs_cell_request_t* req,
                                          uint32_t matched_blocks) -> uint64_t {
    if (!req || req->estimated_kv_blocks == 0ULL) return 0ULL;
    const uint64_t gen_blks =
        (req->gen_tokens > 0u && block_tokens > 0u)
            ? ((static_cast<uint64_t>(req->gen_tokens) + static_cast<uint64_t>(block_tokens) - 1ULL) /
               static_cast<uint64_t>(block_tokens))
            : 0ULL;
    const uint64_t gen_est    = std::min(req->estimated_kv_blocks, gen_blks);
    const uint64_t prompt_est = req->estimated_kv_blocks - gen_est;
    uint64_t       new_prompt = prompt_est;
    if (req->num_blocks > 0u && prompt_est > 0ULL) {
      const uint64_t denom_b = static_cast<uint64_t>(req->num_blocks);
      const uint64_t miss_b =
          (req->num_blocks > matched_blocks)
              ? static_cast<uint64_t>(req->num_blocks - matched_blocks)
              : 0ULL;
      const uint64_t q = prompt_est / denom_b;
      const uint64_t r = prompt_est % denom_b;
      new_prompt       = q * miss_b + (r * miss_b + (denom_b - 1ULL)) / denom_b;
    }
    return new_prompt + gen_est;
  };

  auto select_with_backpressure = [&](const fs_cell_request_t* req,
                                      uint64_t*                out_reserved,
                                      fs_cell_decision_t*      dec) -> fs_status_t {
    std::unique_lock<std::mutex> lk(agg_mu);
    while (true) {
      const fs_status_t st = fs_cell_router_select(router, req, dec);
      if (st == FS_OK && dec->selected_node_id < num_nodes) {
        const uint32_t nid = dec->selected_node_id;
        const uint64_t resv = projected_reservation_blocks(req, dec->matched_blocks);
        if (out_reserved) *out_reserved = resv;
        node_inflight[nid]++;
        node_kv_active[nid] += resv;
        fs_cell_router_update_node_telemetry(router, nid, dec->selected_epoch_id,
                                             node_kv_active[nid], node_inflight[nid], 1);
        return FS_OK;
      }
      /* Wait briefly if failure is due to transient in-flight reservations; fail immediately if impossible. */
      uint64_t total_inflight = 0ULL;
      for (uint32_t inf : node_inflight) total_inflight += inf;
      if ((st == FS_ERR_NO_MEMORY || st == FS_ERR_BUSY) && total_inflight > 0ULL) {
        slot_cv.wait(lk);
        continue;
      }
      oom_rej++;
      return st != FS_OK ? st : FS_ERR_NO_BACKEND;
    }
  };

  std::atomic<size_t> next_idx(0u);
  const uint64_t      arm_start_us = steady_us();

  auto worker_fn = [&]() {
    while (true) {
      const size_t idx = next_idx.fetch_add(1u);
      if (idx >= trace.size()) break;

      const TraceTurn& item = trace[idx];
      const uint64_t   prompt_blocks = item.block_hashes.size() +
          (profile->memory_GB_s > 0.0 && item.prompt_tokens % block_tokens != 0u ? 1u : 0u);
      const uint64_t   gen_blocks =
          (static_cast<uint64_t>(item.gen_tokens) + block_tokens - 1ULL) / block_tokens;

      /* Warm hits save work, not space in a single request's live context. */
      if (profile->memory_GB_s > 0.0 && prompt_blocks + gen_blocks > kv_cap_blocks) {
        std::lock_guard<std::mutex> lk(agg_mu);
        ++oom_rej;
        continue;
      }

      if (policy == FS_CELL_POLICY_DISAGGREGATED) {
        const uint64_t req_start_us = steady_us();

        /* Step 1: Route & execute Prefill on a PREFILL-pinned replica */
        fs_cell_request_t pre_req;
        std::memset(&pre_req, 0, sizeof(pre_req));
        pre_req.request_id          = item.request_id;
        pre_req.session_id          = static_cast<uint64_t>(item.session_id) + 1ULL;
        pre_req.phase               = FS_CELL_PHASE_PREFILL;
        pre_req.block_hashes        = item.block_hashes.data();
        pre_req.num_blocks          = static_cast<uint32_t>(item.block_hashes.size());
        pre_req.prompt_tokens       = item.prompt_tokens;
        pre_req.gen_tokens          = 0u;
        pre_req.estimated_kv_blocks = prompt_blocks;
        pre_req.preferred_node_id   = FS_CELL_NODE_NONE;

        uint64_t           pre_reserved = 0ULL;
        fs_cell_decision_t pre_dec;
        if (select_with_backpressure(&pre_req, &pre_reserved, &pre_dec) != FS_OK) {
          continue;
        }

        InferResponse pre_resp;
        const bool ok1 = http_infer_request(urls[pre_dec.selected_node_id], item.request_id,
                                            "prefill", item.prompt_tokens, 0u,
                                            block_tokens, item.block_hashes, &pre_resp);

        {
          std::lock_guard<std::mutex> lk(agg_mu);
          const uint32_t nid = pre_dec.selected_node_id;
          if (node_inflight[nid] > 0u) node_inflight[nid]--;
          node_kv_active[nid] = (node_kv_active[nid] >= pre_reserved)
                                    ? (node_kv_active[nid] - pre_reserved)
                                    : 0ULL;
          fs_cell_router_update_node_telemetry(router, nid, pre_dec.selected_epoch_id,
                                               node_kv_active[nid], node_inflight[nid], 1);
          if (ok1) {
            record_resident_after_evict(nid, pre_dec.selected_epoch_id, item.block_hashes,
                                        pre_resp.evicted_hashes, pre_resp.exec_seq);
          } else {
            xport_err++;
          }
        }
        slot_cv.notify_all();
        if (!ok1) {
          continue;
        }

        /* Step 2: Route & execute Decode on a DECODE-pinned replica */
        const uint64_t    dec_est_blocks = prompt_blocks + gen_blocks;
        fs_cell_request_t dec_req;
        std::memset(&dec_req, 0, sizeof(dec_req));
        dec_req.request_id          = item.request_id;
        dec_req.session_id          = static_cast<uint64_t>(item.session_id) + 1ULL;
        dec_req.phase               = FS_CELL_PHASE_DECODE;
        dec_req.block_hashes        = item.block_hashes.data();
        dec_req.num_blocks          = static_cast<uint32_t>(item.block_hashes.size());
        dec_req.prompt_tokens       = item.prompt_tokens;
        dec_req.gen_tokens          = item.gen_tokens;
        dec_req.estimated_kv_blocks = dec_est_blocks;
        dec_req.preferred_node_id   = pre_dec.selected_node_id;
        dec_req.preferred_epoch_id  = pre_dec.selected_epoch_id;

        uint64_t           dec_reserved = 0ULL;
        fs_cell_decision_t dec_dec;
        if (select_with_backpressure(&dec_req, &dec_reserved, &dec_dec) != FS_OK) {
          continue;
        }

        double kv_ho_ms = 0.0;
        uint64_t kv_bytes = 0ULL;
        if (dec_dec.kv_transfer_required) {
          /* Transfer the full prompt, including a partial last block's live tokens.
           * A prefill hit does not establish residency on the decode replica. */
          if (profile->link_GB_s > 0.0) {
            kv_bytes = item.prompt_tokens * kKvBytesPerToken;
            kv_ho_ms = 1000.0 * kv_bytes / (profile->link_GB_s * kGB);
          } else {
            kv_ho_ms = profile->kv_handoff_ms;
          }
          sleep_scaled_ms(kv_ho_ms, time_scale);
        }

        InferResponse dec_resp;
        const bool ok2 = http_infer_request(urls[dec_dec.selected_node_id], item.request_id,
                                            "decode", item.prompt_tokens, item.gen_tokens,
                                            block_tokens, item.block_hashes, &dec_resp);

        {
          std::lock_guard<std::mutex> lk(agg_mu);
          const uint32_t nid = dec_dec.selected_node_id;
          if (node_inflight[nid] > 0u) node_inflight[nid]--;
          node_kv_active[nid] = (node_kv_active[nid] >= dec_reserved)
                                    ? (node_kv_active[nid] - dec_reserved)
                                    : 0ULL;
          fs_cell_router_update_node_telemetry(router, nid, dec_dec.selected_epoch_id,
                                               node_kv_active[nid], node_inflight[nid], 1);

          if (!ok2) {
            xport_err++;
          } else {
            /* Measure TTFT from req_start_us through prefill + handoff + decode route/queue + 1st token */
            const double ttft_ms =
                static_cast<double>(dec_resp.first_token_us - req_start_us) / 1000.0;
            ttfts_ms.push_back(ttft_ms);
            total_prompt += item.prompt_tokens;
            total_gen += item.gen_tokens;
            total_hits += pre_resp.cache_hit_tokens;
            total_misses += pre_resp.cache_miss_tokens;
            thrash_ev += pre_resp.weight_thrash_events + dec_resp.weight_thrash_events;
            sum_hash_us += item.hash_us;
            sum_route_us += pre_dec.route_us + dec_dec.route_us;
            sum_q_ms += (pre_resp.queue_wait_ms + dec_resp.queue_wait_ms);
            sum_pre_ms += pre_resp.prefill_ms;
            sum_ho_ms += kv_ho_ms;
            handoff_bytes += kv_bytes;
            sum_dec_ms += dec_resp.decode_ms;
          }
        }
        slot_cv.notify_all();
      } else {
        /* Hybrid execution (round_robin or prefix_affinity) */
        const uint64_t    req_start_us   = steady_us();
        const uint64_t    hyb_est_blocks = prompt_blocks + gen_blocks;
        fs_cell_request_t req;
        std::memset(&req, 0, sizeof(req));
        req.request_id          = item.request_id;
        req.session_id          = static_cast<uint64_t>(item.session_id) + 1ULL;
        req.phase               = FS_CELL_PHASE_AUTO;
        req.block_hashes        = item.block_hashes.data();
        req.num_blocks          = static_cast<uint32_t>(item.block_hashes.size());
        req.prompt_tokens       = item.prompt_tokens;
        req.gen_tokens          = item.gen_tokens;
        req.estimated_kv_blocks = hyb_est_blocks;
        req.preferred_node_id   = FS_CELL_NODE_NONE;

        uint64_t           hyb_reserved = 0ULL;
        fs_cell_decision_t dec;
        if (select_with_backpressure(&req, &hyb_reserved, &dec) != FS_OK) {
          continue;
        }

        InferResponse resp;
        const bool ok = http_infer_request(urls[dec.selected_node_id], item.request_id,
                                           "hybrid", item.prompt_tokens, item.gen_tokens,
                                           block_tokens, item.block_hashes, &resp);

        {
          std::lock_guard<std::mutex> lk(agg_mu);
          const uint32_t nid = dec.selected_node_id;
          if (node_inflight[nid] > 0u) node_inflight[nid]--;
          node_kv_active[nid] = (node_kv_active[nid] >= hyb_reserved)
                                    ? (node_kv_active[nid] - hyb_reserved)
                                    : 0ULL;
          fs_cell_router_update_node_telemetry(router, nid, dec.selected_epoch_id,
                                               node_kv_active[nid], node_inflight[nid], 1);
          if (!ok) {
            xport_err++;
          } else {
            record_resident_after_evict(nid, dec.selected_epoch_id, item.block_hashes,
                                        resp.evicted_hashes, resp.exec_seq);

            const double ttft_ms =
                static_cast<double>(resp.first_token_us - req_start_us) / 1000.0;
            ttfts_ms.push_back(ttft_ms);
            total_prompt += item.prompt_tokens;
            total_gen += item.gen_tokens;
            total_hits += resp.cache_hit_tokens;
            total_misses += resp.cache_miss_tokens;
            thrash_ev += resp.weight_thrash_events;
            sum_hash_us += item.hash_us;
            sum_route_us += dec.route_us;
            sum_q_ms += resp.queue_wait_ms;
            sum_pre_ms += resp.prefill_ms;
            sum_dec_ms += resp.decode_ms;
          }
        }
        slot_cv.notify_all();
      }
    }
  };

  std::vector<std::thread> clients;
  clients.reserve(concurrency);
  for (uint32_t c = 0; c < concurrency; ++c) {
    clients.emplace_back(worker_fn);
  }
  for (auto& th : clients) {
    th.join();
  }

  const uint64_t arm_end_us = steady_us();
  const double   wall_ms    = static_cast<double>(arm_end_us - arm_start_us) / 1000.0;

  fs_cell_stats_t rstats;
  fs_cell_router_get_stats(router, &rstats);
  fs_cell_router_destroy(router);

  /* Convert wall_ms / TTFT back to profile-calibrated effective seconds when time_scale < 1.0,
   * while preserving genuine multi-process socket & queueing ratios. */
  const double eff_wall_s = (wall_ms / 1000.0) / (time_scale > 0.0 ? time_scale : 1.0);
  const double inv_scale  = 1.0 / (time_scale > 0.0 ? time_scale : 1.0);
  for (double& v : ttfts_ms) {
    v *= inv_scale;
  }

  const double hit_pct =
      total_prompt > 0ULL ? (100.0 * static_cast<double>(total_hits) / static_cast<double>(total_prompt))
                          : 0.0;
  const double count_f = ttfts_ms.empty() ? 1.0 : static_cast<double>(ttfts_ms.size());

  ArmResult res;
  res.ok                       = (oom_rej == 0ULL && xport_err == 0ULL);
  res.policy_name              = fs_cell_policy_name(policy);
  res.wall_ms                  = wall_ms * inv_scale;
  res.cache_hit_rate_pct       = hit_pct;
  res.cache_miss_rate_pct      = 100.0 - hit_pct;
  res.p50_ttft_ms              = percentile_ms(ttfts_ms, 50.0);
  res.p95_ttft_ms              = percentile_ms(ttfts_ms, 95.0);
  res.p99_ttft_ms              = percentile_ms(ttfts_ms, 99.0);
  res.effective_tok_s_per_node =
      (eff_wall_s > 0.0) ? (static_cast<double>(total_prompt + total_gen) / eff_wall_s /
                            static_cast<double>(num_nodes))
                         : 0.0;
  res.decode_tok_s_per_node =
      (eff_wall_s > 0.0)
          ? (static_cast<double>(total_gen) / eff_wall_s / static_cast<double>(num_nodes))
          : 0.0;
  res.total_prompt_tokens         = total_prompt;
  res.total_gen_tokens            = total_gen;
  res.total_hit_tokens            = total_hits;
  res.total_miss_tokens           = total_misses;
  res.kv_spillovers               = rstats.spillovers;
  res.role_pinned_routes          = rstats.role_pinned_routes;
  res.kv_handoff_bytes            = handoff_bytes;
  res.oom_rejections              = oom_rej;
  res.transport_errors            = xport_err;
  res.weight_thrash_events        = thrash_ev;
  res.miss_cold                   = rstats.miss_cold;
  res.miss_server_routing         = rstats.miss_server_routing;
  res.miss_server_eviction_or_spill = rstats.miss_server_eviction_or_spill;
  res.miss_server_alignment       = rstats.miss_server_alignment;
  res.miss_client_prefix_mutation = rstats.miss_client_prefix_mutation;
  res.client_invalidated_blocks   = rstats.client_invalidated_blocks;
  res.avg_hash_us                 = static_cast<double>(sum_hash_us) / count_f;
  res.avg_route_us         = static_cast<double>(sum_route_us) / count_f;
  res.avg_queue_wait_ms    = (sum_q_ms * inv_scale) / count_f;
  res.avg_prefill_ms       = sum_pre_ms / count_f;
  res.avg_kv_handoff_ms    = sum_ho_ms / count_f;
  res.avg_decode_ms        = sum_dec_ms / count_f;
  return res;
}

static std::string self_exe_path(const char* argv0) {
#if defined(__APPLE__)
  char     buf[4096];
  uint32_t sz = sizeof(buf);
  if (_NSGetExecutablePath(buf, &sz) == 0) {
    return std::string(buf);
  }
#elif defined(__linux__)
  char    buf[4096];
  ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return std::string(buf);
  }
#endif
  return argv0 ? std::string(argv0) : std::string("fs_cell_bench");
}

static uint16_t pick_free_port(void) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return 0u;
  struct sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family      = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port        = 0;
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return 0u;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) != 0) {
    ::close(fd);
    return 0u;
  }
  const uint16_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

static bool spawn_worker(const std::string& exe,
                         uint16_t           port,
                         uint32_t           node_id,
                         fs_cell_role_t     role,
                         const char*        profile_name,
                         uint64_t           kv_cap_blocks,
                         uint32_t           block_tokens,
                         double             time_scale,
                         pid_t*             out_pid) {
  pid_t pid = ::fork();
  if (pid < 0) return false;
  if (pid == 0) {
    char port_s[16], id_s[16], kv_s[32], block_s[16], ts_s[32];
    std::snprintf(block_s, sizeof(block_s), "%u", block_tokens);
    std::snprintf(port_s, sizeof(port_s), "%u", static_cast<unsigned>(port));
    std::snprintf(id_s, sizeof(id_s), "%u", node_id);
    std::snprintf(kv_s, sizeof(kv_s), "%llu", static_cast<unsigned long long>(kv_cap_blocks));
    std::snprintf(ts_s, sizeof(ts_s), "%.6f", time_scale);
    const char* role_s = fs_cell_role_name(role);
    execl(exe.c_str(), exe.c_str(), "--serve", "--host", "127.0.0.1", "--port", port_s,
          "--node-id", id_s, "--role", role_s, "--profile", profile_name,
          "--kv-cap-blocks", kv_s, "--block-tokens", block_s, "--time-scale", ts_s,
          static_cast<char*>(nullptr));
    _exit(127);
  }
  *out_pid = pid;
  return true;
}

static bool wait_health(const ParsedUrl& url, int max_tries) {
  for (int i = 0; i < max_tries; ++i) {
    if (http_simple_request(url, "GET", "/health", "", nullptr)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  return false;
}

static void print_usage(const char* argv0) {
  std::fprintf(
      stderr,
      "Usage:\n"
      "  %s [--profile tensor_g5|cloud_tpu_v5e|cloud_tpu_v6e|spark_1|spark_2|\n"
      "                mac_studio_m5_512gb|gb300_superchip|gb300_nvl72_4gpu]\n"
      "     [--endpoints url0,url1,...] [--prefill-nodes N]\n"
      "     [--sessions 11] [--turns 4] [--archetypes 11] [--sys-tokens 384]\n"
      "     [--turn-delta 64] [--gen-tokens 24] [--block-tokens 16]\n"
      "     [--kv-cap-blocks N] [--concurrency 8] [--repeats 1]\n"
      "     [--client-mutation-pct 0] [--time-scale 0.05]\n"
      "     [--soft-wm 0.75] [--hard-wm 0.90] [--seed 42] [--json]\n\n"
      "  %s --serve --port <P> --node-id <N> --role hybrid|prefill|decode\n"
      "     --profile <P> --kv-cap-blocks <B> --time-scale <S>\n",
      argv0, argv0);
}

} /* namespace */

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  bool        serve_mode    = false;
  std::string host          = "127.0.0.1";
  uint32_t    port          = 18100u;
  uint32_t    node_id       = 0u;
  std::string role_str      = "hybrid";
  std::string profile_str   = "tensor_g5";
  std::string endpoints_str;
  uint32_t    prefill_nodes = 2u;
  uint32_t    sessions      = 11u;
  uint32_t    turns         = 4u;
  uint32_t    archetypes    = 11u;
  uint32_t    sys_tokens    = 384u;
  uint32_t    turn_delta    = 64u;
  uint32_t    gen_tokens    = 24u;
  uint32_t    block_tokens  = 16u;
  uint32_t    kv_cap_blocks = 256u;
  uint32_t    concurrency   = 8u;
  uint32_t    repeats       = 1u;
  double      time_scale    = 0.05;
  double      soft_wm       = 0.75;
  double      hard_wm       = 0.90;
  uint32_t    client_mut_pct = 0u;
  uint32_t    seed          = 42u;
  bool        json_out      = false;
  bool        cap_set       = false;
  bool        prefill_set   = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--serve") {
      serve_mode = true;
    } else if (arg == "--json") {
      json_out = true;
    } else if (arg == "--host") {
      const char* v = need_val("--host"); if (!v) return 1; host = v;
    } else if (arg == "--port") {
      const char* v = need_val("--port"); if (!v || !parse_u32(v, &port)) return 1;
    } else if (arg == "--node-id") {
      const char* v = need_val("--node-id"); if (!v || !parse_u32(v, &node_id)) return 1;
    } else if (arg == "--role") {
      const char* v = need_val("--role"); if (!v) return 1; role_str = v;
    } else if (arg == "--profile") {
      const char* v = need_val("--profile"); if (!v) return 1; profile_str = v;
    } else if (arg == "--endpoints") {
      const char* v = need_val("--endpoints"); if (!v) return 1; endpoints_str = v;
    } else if (arg == "--prefill-nodes") {
      prefill_set = true;
      const char* v = need_val("--prefill-nodes"); if (!v || !parse_u32(v, &prefill_nodes)) return 1;
    } else if (arg == "--sessions") {
      const char* v = need_val("--sessions"); if (!v || !parse_u32(v, &sessions)) return 1;
    } else if (arg == "--turns") {
      const char* v = need_val("--turns"); if (!v || !parse_u32(v, &turns)) return 1;
    } else if (arg == "--archetypes") {
      const char* v = need_val("--archetypes"); if (!v || !parse_u32(v, &archetypes)) return 1;
    } else if (arg == "--sys-tokens") {
      const char* v = need_val("--sys-tokens"); if (!v || !parse_u32(v, &sys_tokens)) return 1;
    } else if (arg == "--turn-delta") {
      const char* v = need_val("--turn-delta"); if (!v || !parse_u32(v, &turn_delta)) return 1;
    } else if (arg == "--gen-tokens") {
      const char* v = need_val("--gen-tokens"); if (!v || !parse_u32(v, &gen_tokens)) return 1;
    } else if (arg == "--block-tokens") {
      const char* v = need_val("--block-tokens"); if (!v || !parse_u32(v, &block_tokens)) return 1;
    } else if (arg == "--kv-cap-blocks") {
      cap_set = true;
      const char* v = need_val("--kv-cap-blocks"); if (!v || !parse_u32(v, &kv_cap_blocks)) return 1;
    } else if (arg == "--concurrency") {
      const char* v = need_val("--concurrency"); if (!v || !parse_u32(v, &concurrency)) return 1;
    } else if (arg == "--repeats") {
      const char* v = need_val("--repeats"); if (!v || !parse_u32(v, &repeats)) return 1;
    } else if (arg == "--time-scale") {
      const char* v = need_val("--time-scale"); if (!v || !parse_f64(v, &time_scale)) return 1;
    } else if (arg == "--soft-wm") {
      const char* v = need_val("--soft-wm"); if (!v || !parse_f64(v, &soft_wm)) return 1;
    } else if (arg == "--hard-wm") {
      const char* v = need_val("--hard-wm"); if (!v || !parse_f64(v, &hard_wm)) return 1;
    } else if (arg == "--client-mutation-pct") {
      const char* v = need_val("--client-mutation-pct"); if (!v || !parse_u32(v, &client_mut_pct)) return 1;
    } else if (arg == "--seed") {
      const char* v = need_val("--seed"); if (!v || !parse_u32(v, &seed)) return 1;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 1;
    }
  }

  const CellProfile* preset = find_profile(profile_str.c_str());
  if (!preset) {
    std::fprintf(stderr, "Unknown profile: %s\n", profile_str.c_str());
    return 1;
  }
  CellProfile resolved = *preset;
  CellProfile* profile = &resolved;
  const bool memory_sim = profile->memory_GB_s > 0.0;
  const bool split = profile->replicas > 1u;
  if (memory_sim) {
    if (!prefill_set) prefill_nodes = profile->replicas / 2u;
    if (prefill_nodes >= profile->replicas || (split && !prefill_nodes)) {
      std::fprintf(stderr, "Invalid prefill pool for %s\n", profile->name);
      return 1;
    }
    if (!block_tokens) return 1;
    profile->kv_block_bytes = kKvBytesPerToken * block_tokens;
    profile->kv_hit_block_ms = 1000.0 * profile->kv_block_bytes / (profile->memory_GB_s * kGB);
    const uint64_t available = profile->dmabuf_budget_bytes - profile->base_weight_bytes -
        std::max(profile->prefill_scratch_bytes, profile->decode_scratch_bytes);
    const uint64_t max_blocks = available / profile->kv_block_bytes;
    if (!cap_set) kv_cap_blocks = static_cast<uint32_t>(max_blocks);
    if (!kv_cap_blocks || kv_cap_blocks > max_blocks) {
      std::fprintf(stderr, "KV capacity outside per-replica budget for %s\n", profile->name);
      return 1;
    }
  }

  if (serve_mode) {
    fs_cell_role_t role = FS_CELL_ROLE_HYBRID;
    if (role_str == "prefill") role = FS_CELL_ROLE_PREFILL;
    else if (role_str == "decode") role = FS_CELL_ROLE_DECODE;
    else if (role_str != "hybrid") {
      std::fprintf(stderr, "Invalid role: %s\n", role_str.c_str());
      return 1;
    }
    return run_server(host.c_str(), static_cast<uint16_t>(port), node_id, role,
                      profile, kv_cap_blocks, time_scale);
  }

  if (repeats == 0u) repeats = 1u;
  if (concurrency == 0u) concurrency = 1u;
  if (block_tokens == 0u || kv_cap_blocks == 0u || time_scale <= 0.0 ||
      !std::isfinite(soft_wm) || !std::isfinite(hard_wm) ||
      soft_wm < 0.0 || hard_wm > 1.0 || soft_wm > hard_wm) {
    std::fprintf(stderr,
                 "Invalid configuration (require block_tokens>0, kv_cap_blocks>0, "
                 "time_scale>0, 0 <= soft_wm <= hard_wm <= 1)\n");
    return 1;
  }

  std::vector<ParsedUrl> urls;
  std::vector<pid_t>     spawned_pids;

  if (!endpoints_str.empty()) {
    size_t start = 0u;
    while (start < endpoints_str.size()) {
      size_t      comma = endpoints_str.find(',', start);
      std::string item  = (comma == std::string::npos)
                              ? endpoints_str.substr(start)
                              : endpoints_str.substr(start, comma - start);
      ParsedUrl u;
      if (!parse_http_url(item, &u)) {
        std::fprintf(stderr, "Invalid endpoint URL: %s\n", item.c_str());
        return 1;
      }
      urls.push_back(u);
      if (comma == std::string::npos) break;
      start = comma + 1u;
    }
    if (memory_sim && urls.size() != profile->replicas) {
      std::fprintf(stderr, "Expected %u endpoints for %s\n", profile->replicas, profile->name);
      return 1;
    }
  } else {
    const std::string exe = self_exe_path(argv[0]);
    for (uint32_t i = 0; i < profile->replicas; ++i) {
      const uint16_t p = pick_free_port();
      if (p == 0u) {
        std::fprintf(stderr, "Failed to pick free port\n");
        return 1;
      }
      const fs_cell_role_t r = !split ? FS_CELL_ROLE_HYBRID :
          (i < prefill_nodes ? FS_CELL_ROLE_PREFILL : FS_CELL_ROLE_DECODE);
      pid_t pid = -1;
      if (!spawn_worker(exe, p, i, r, profile->name, kv_cap_blocks, block_tokens, time_scale, &pid)) {
        std::fprintf(stderr, "Failed to fork worker %u\n", i);
        for (pid_t c : spawned_pids) {
          ::kill(c, SIGTERM);
          ::waitpid(c, nullptr, 0);
        }
        return 1;
      }
      spawned_pids.push_back(pid);
      urls.push_back(ParsedUrl{"127.0.0.1", p});
    }
  }

  auto cleanup_workers = [&]() {
    std::vector<bool> reaped(spawned_pids.size(), false);
    for (size_t i = 0; i < spawned_pids.size(); ++i) {
      if (!http_simple_request(urls[i], "POST", "/shutdown", "{}", nullptr)) {
        ::kill(spawned_pids[i], SIGTERM);
      }
    }
    const uint64_t deadline_us = steady_us() + 2000000ULL;
    while (steady_us() < deadline_us) {
      bool any_alive = false;
      for (size_t i = 0; i < spawned_pids.size(); ++i) {
        if (reaped[i]) continue;
        int         status = 0;
        const pid_t w      = ::waitpid(spawned_pids[i], &status, WNOHANG);
        if (w == spawned_pids[i] || w < 0) {
          reaped[i] = true;
        } else {
          any_alive = true;
        }
      }
      if (!any_alive) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    for (size_t i = 0; i < spawned_pids.size(); ++i) {
      if (reaped[i]) continue;
      ::kill(spawned_pids[i], SIGTERM);
      ::waitpid(spawned_pids[i], nullptr, 0);
    }
  };

  for (size_t i = 0; i < urls.size(); ++i) {
    if (!wait_health(urls[i], 200)) {
      std::fprintf(stderr, "Worker %zu (%s:%u) failed health check\n",
                   i, urls[i].host.c_str(), static_cast<unsigned>(urls[i].port));
      cleanup_workers();
      return 1;
    }
  }

  std::vector<fs_cell_role_t> hybrid_roles(urls.size(), FS_CELL_ROLE_HYBRID);
  std::vector<fs_cell_role_t> disagg_roles(urls.size(), FS_CELL_ROLE_DECODE);
  for (size_t i = 0; i < urls.size() && i < prefill_nodes; ++i) {
    disagg_roles[i] = FS_CELL_ROLE_PREFILL;
  }

  std::vector<TraceTurn> trace;
  if (!build_agent_trace(sessions, turns, archetypes, sys_tokens, turn_delta, gen_tokens,
                         block_tokens, client_mut_pct, seed, &trace)) {
    std::fprintf(stderr, "Invalid or oversized trace configuration\n");
    cleanup_workers();
    return 1;
  }

  auto median_arm = [](std::vector<ArmResult> runs) -> ArmResult {
    std::sort(runs.begin(), runs.end(), [](const ArmResult& a, const ArmResult& b) {
      return a.p95_ttft_ms < b.p95_ttft_ms;
    });
    return runs[runs.size() / 2u];
  };

  std::vector<ArmResult> rr_runs, aff_runs, dis_runs;
  for (uint32_t r = 0; r < repeats; ++r) {
    rr_runs.push_back(run_arm(FS_CELL_POLICY_ROUND_ROBIN, profile, urls, hybrid_roles, trace,
                              kv_cap_blocks, block_tokens, concurrency, time_scale,
                              static_cast<float>(soft_wm), static_cast<float>(hard_wm)));
    aff_runs.push_back(run_arm(FS_CELL_POLICY_PREFIX_AFFINITY, profile, urls, hybrid_roles, trace,
                               kv_cap_blocks, block_tokens, concurrency, time_scale,
                               static_cast<float>(soft_wm), static_cast<float>(hard_wm)));
    if (split) {
      dis_runs.push_back(run_arm(FS_CELL_POLICY_DISAGGREGATED, profile, urls, disagg_roles, trace,
                                 kv_cap_blocks, block_tokens, concurrency, time_scale,
                                 static_cast<float>(soft_wm), static_cast<float>(hard_wm)));
    }
  }

  cleanup_workers();

  auto all_runs_ok = [](const std::vector<ArmResult>& runs) -> bool {
    for (const auto& r : runs) {
      if (!r.ok) return false;
    }
    return !runs.empty();
  };

  if (!all_runs_ok(rr_runs) || !all_runs_ok(aff_runs) || (split && !all_runs_ok(dis_runs))) {
    std::fprintf(stderr,
                 "Benchmark failed in one or more repeat runs: rr_ok=%d aff_ok=%d dis_ok=%d\n",
                 all_runs_ok(rr_runs) ? 1 : 0,
                 all_runs_ok(aff_runs) ? 1 : 0,
                 all_runs_ok(dis_runs) ? 1 : 0);
    return 1;
  }

  const ArmResult rr  = median_arm(rr_runs);
  const ArmResult aff = median_arm(aff_runs);
  const ArmResult dis = split ? median_arm(dis_runs) : ArmResult{};

  auto miss_red = [&](const ArmResult& a) -> double {
    if (rr.cache_miss_rate_pct <= 0.0) return 0.0;
    return 100.0 * (rr.cache_miss_rate_pct - a.cache_miss_rate_pct) / rr.cache_miss_rate_pct;
  };

  if (json_out) {
    auto print_arm_json = [&](const ArmResult& a, bool trailing_comma) {
      std::printf("    {\n");
      if (memory_sim) {
        std::printf("      \"role_pinned_routes\": %llu,\n      \"kv_handoff_bytes\": %llu,\n",
                    static_cast<unsigned long long>(a.role_pinned_routes),
                    static_cast<unsigned long long>(a.kv_handoff_bytes));
      }
      std::printf(
          "      \"policy\": \"%s\",\n"
          "      \"wall_ms\": %.2f,\n"
          "      \"cache_hit_rate_pct\": %.2f,\n"
          "      \"cache_miss_rate_pct\": %.2f,\n"
          "      \"miss_rate_reduction_vs_rr_pct\": %.2f,\n"
          "      \"p50_ttft_ms\": %.2f,\n"
          "      \"p95_ttft_ms\": %.2f,\n"
          "      \"p99_ttft_ms\": %.2f,\n"
          "      \"effective_tok_s_per_node\": %.2f,\n"
          "      \"decode_tok_s_per_node\": %.2f,\n"
          "      \"kv_spillovers\": %llu,\n"
          "      \"oom_rejections\": %llu,\n"
          "      \"transport_errors\": %llu,\n"
          "      \"weight_thrash_events\": %llu,\n"
          "      \"miss_attribution\": {\n"
          "        \"cold\": %llu,\n"
          "        \"server_routing\": %llu,\n"
          "        \"server_eviction_or_spill\": %llu,\n"
          "        \"server_alignment\": %llu,\n"
          "        \"client_prefix_mutation\": %llu,\n"
          "        \"client_invalidated_blocks\": %llu\n"
          "      },\n"
          "      \"phase_breakdown_avg\": {\n"
          "        \"hash_us\": %.2f,\n"
          "        \"route_us\": %.2f,\n"
          "        \"queue_wait_ms\": %.2f,\n"
          "        \"prefill_ms\": %.2f,\n"
          "        \"kv_handoff_ms\": %.2f,\n"
          "        \"decode_ms\": %.2f\n"
          "      }\n"
          "    }%s\n",
          a.policy_name.c_str(), a.wall_ms, a.cache_hit_rate_pct, a.cache_miss_rate_pct,
          miss_red(a), a.p50_ttft_ms, a.p95_ttft_ms, a.p99_ttft_ms,
          a.effective_tok_s_per_node, a.decode_tok_s_per_node,
          static_cast<unsigned long long>(a.kv_spillovers),
          static_cast<unsigned long long>(a.oom_rejections),
          static_cast<unsigned long long>(a.transport_errors),
          static_cast<unsigned long long>(a.weight_thrash_events),
          static_cast<unsigned long long>(a.miss_cold),
          static_cast<unsigned long long>(a.miss_server_routing),
          static_cast<unsigned long long>(a.miss_server_eviction_or_spill),
          static_cast<unsigned long long>(a.miss_server_alignment),
          static_cast<unsigned long long>(a.miss_client_prefix_mutation),
          static_cast<unsigned long long>(a.client_invalidated_blocks),
          a.avg_hash_us, a.avg_route_us, a.avg_queue_wait_ms,
          a.avg_prefill_ms, a.avg_kv_handoff_ms, a.avg_decode_ms,
          trailing_comma ? "," : "");
    };

    std::printf("{\n");
    std::printf("  \"schema\": \"freesched.cell_bench.v1\",\n");
    std::printf("  \"mode\": \"%s\",\n", !endpoints_str.empty() ? "external_http_endpoints" :
                (memory_sim ? "local_memory_traffic_sim" : "local_multiprocess_calibrated_sim"));
    if (memory_sim) {
      std::printf("  \"memory_bytes_per_node\": %llu,\n  \"kv_block_bytes\": %llu,\n"
                  "  \"memory_GB_s\": %.0f,\n  \"one_way_link_GB_s\": %.0f,\n",
                  static_cast<unsigned long long>(profile->dmabuf_budget_bytes),
                  static_cast<unsigned long long>(profile->kv_block_bytes),
                  profile->memory_GB_s, profile->link_GB_s);
    }
    std::printf("  \"profile\": \"%s\",\n", profile->name);
    std::printf("  \"replicas\": %zu,\n", urls.size());
    std::printf("  \"prefill_nodes\": %u,\n", prefill_nodes);
    std::printf("  \"requests\": %zu,\n", trace.size());
    std::printf("  \"concurrency\": %u,\n", concurrency);
    std::printf("  \"repeats\": %u,\n", repeats);
    std::printf("  \"time_scale\": %.4f,\n", time_scale);
    std::printf("  \"kv_cap_blocks_per_node\": %u,\n", kv_cap_blocks);
    std::printf("  \"arms\": [\n");
    print_arm_json(rr, true);
    print_arm_json(aff, split);
    if (split) print_arm_json(dis, false);
    std::printf("  ]\n");
    std::printf("}\n");
  } else {
    std::printf(
        "=== freesched Cell Router Benchmark (%s, %zu replicas, %zu requests, concurrency=%u, repeats=%u, time_scale=%.3f) ===\n",
        profile->name, urls.size(), trace.size(), concurrency, repeats, time_scale);
    std::printf(
        "%-16s | %9s | %10s | %9s | %9s | %10s | %9s | %6s | %6s\n",
        "Policy", "HitRate%", "MissRed%", "p50TTFT", "p95TTFT", "Tok/s/Node", "DecTok/s/N", "Spill", "Thrash");
    auto print_row = [&](const ArmResult& a) {
      std::printf(
          "%-16s | %8.2f%% | %9.2f%% | %7.1fms | %7.1fms | %10.2f | %9.2f | %6llu | %6llu\n",
          a.policy_name.c_str(), a.cache_hit_rate_pct, miss_red(a),
          a.p50_ttft_ms, a.p95_ttft_ms, a.effective_tok_s_per_node,
          a.decode_tok_s_per_node,
          static_cast<unsigned long long>(a.kv_spillovers),
          static_cast<unsigned long long>(a.weight_thrash_events));
    };
    print_row(rr);
    print_row(aff);
    if (split) print_row(dis);
    if (memory_sim) {
      std::printf("  Memory traffic model (not hardware measurements): %u KV blocks/replica\n",
                  kv_cap_blocks);
    }
    std::printf(
        "  miss_attribution[prefix_affinity]: cold=%llu srv_route=%llu srv_evict_spill=%llu "
        "srv_align=%llu client_mut=%llu (invalidated_blocks=%llu)\n",
        static_cast<unsigned long long>(aff.miss_cold),
        static_cast<unsigned long long>(aff.miss_server_routing),
        static_cast<unsigned long long>(aff.miss_server_eviction_or_spill),
        static_cast<unsigned long long>(aff.miss_server_alignment),
        static_cast<unsigned long long>(aff.miss_client_prefix_mutation),
        static_cast<unsigned long long>(aff.client_invalidated_blocks));
  }

  return 0;  /* All repeats checked above, not just the median. */
}
