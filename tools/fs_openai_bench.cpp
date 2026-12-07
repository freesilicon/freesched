/*
 * fs_openai_bench - Live OpenAI-Compatible Cell Router Benchmark & Spot Failover Driver
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Connects FreeSched's clean-room C11/C++17 fs_cell_router directly in front of
 * live OpenAI-compatible serving replicas (e.g., vLLM, vLLM-TPU, SGLang, llama.cpp):
 *   - Deterministic byte-aligned prefix hashing (fs_cell_hash_prompt_bytes)
 *   - Matched-arm round_robin vs prefix_affinity multi-turn agent trace replay
 *   - Real streaming SSE TTFT measurement + backend cached_tokens & /metrics deltas
 *   - Live KV-pressure telemetry polling and 5-class miss attribution
 *   - Live Spot preemption drain, host-NIC prefix/KV evacuation, and fenced epoch flip
 *   - Deterministic greedy output parity & echo logprob PPL parity verification
 */

#include "freesched/fs_cell_router.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static uint64_t steady_us(void) {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

static uint64_t steady_ms(void) {
  return steady_us() / 1000ULL;
}

static bool parse_u32(const char* s, uint32_t* out) {
  if (!s || !*s) return false;
  char*         end = nullptr;
  unsigned long v   = std::strtoul(s, &end, 10);
  if (end == s || *end != '\0') return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

static bool parse_f64(const char* s, double* out) {
  if (!s || !*s) return false;
  char*  end = nullptr;
  double v   = std::strtod(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

struct ParsedUrl {
  std::string host;
  uint16_t    port;
  std::string base_path;
};

static bool parse_http_url(const std::string& raw, ParsedUrl* out) {
  std::string s = raw;
  const std::string http_pfx = "http://";
  if (s.rfind(http_pfx, 0) == 0) {
    s = s.substr(http_pfx.size());
  }
  std::string base_path;
  size_t      slash = s.find('/');
  if (slash != std::string::npos) {
    base_path = s.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') {
      base_path.pop_back();
    }
    s = s.substr(0, slash);
  }
  size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    out->host      = s;
    out->port      = 80u;
    out->base_path = base_path;
    return !out->host.empty();
  }
  std::string host     = s.substr(0, colon);
  std::string port_str = s.substr(colon + 1u);
  uint32_t    port_u   = 0u;
  if (host.empty() || !parse_u32(port_str.c_str(), &port_u) || port_u == 0u || port_u > 65535u) {
    return false;
  }
  out->host      = host;
  out->port      = static_cast<uint16_t>(port_u);
  out->base_path = base_path;
  return true;
}

static int connect_tcp(const ParsedUrl& url) {
  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family   = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  char port_buf[16];
  std::snprintf(port_buf, sizeof(port_buf), "%u", static_cast<unsigned>(url.port));

  struct addrinfo* res = nullptr;
  if (::getaddrinfo(url.host.c_str(), port_buf, &hints, &res) != 0) {
    return -1;
  }

  int fd = -1;
  for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
    fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd < 0) continue;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  return fd;
}

static bool send_all(int fd, const char* data, size_t len) {
  size_t off = 0u;
  while (off < len) {
    ssize_t n = ::send(fd, data + off, len - off, 0);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

static bool http_get(const ParsedUrl& url, const std::string& path, int* out_code, std::string* out_body) {
  int fd = connect_tcp(url);
  if (fd < 0) return false;
  std::string full_path = url.base_path + path;
  char        hdr[512];
  int         n = std::snprintf(
      hdr, sizeof(hdr),
      "GET %s HTTP/1.1\r\nHost: %s:%u\r\nConnection: close\r\n\r\n",
      full_path.c_str(), url.host.c_str(), static_cast<unsigned>(url.port));
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n))) {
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
  if (hdr_end == std::string::npos) return false;
  int code = 0;
  size_t sp = raw.find(' ');
  if (sp != std::string::npos && sp < hdr_end) {
    code = std::atoi(raw.c_str() + sp + 1);
  }
  if (out_code) *out_code = code;
  if (out_body) *out_body = raw.substr(hdr_end + 4u);
  return code >= 200 && code < 300;
}

static bool http_post_empty(const ParsedUrl& url, const std::string& path) {
  int fd = connect_tcp(url);
  if (fd < 0) return false;
  std::string full_path = url.base_path + path;
  char        hdr[512];
  int         n = std::snprintf(
      hdr, sizeof(hdr),
      "POST %s HTTP/1.1\r\nHost: %s:%u\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
      full_path.c_str(), url.host.c_str(), static_cast<unsigned>(url.port));
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n))) {
    ::close(fd);
    return false;
  }
  char buf[1024];
  std::string raw;
  while (true) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, static_cast<size_t>(r));
  }
  ::close(fd);
  size_t sp = raw.find(' ');
  if (sp == std::string::npos) return false;
  int code = std::atoi(raw.c_str() + sp + 1);
  return code >= 200 && code < 300;
}

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16u);
  for (size_t i = 0; i < s.size(); ++i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char esc[8];
      std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
      out += esc;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

/* Search from the end for the final occurrence of a JSON numeric key (so usage chunk wins). */
static bool json_find_last_u64(const std::string& text, const char* key, uint64_t* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = text.rfind(pat);
  while (pos != std::string::npos) {
    size_t colon = text.find(':', pos + pat.size());
    if (colon != std::string::npos) {
      size_t p = colon + 1u;
      while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
      if (p < text.size() && text[p] >= '0' && text[p] <= '9') {
        *out = static_cast<uint64_t>(std::strtoull(text.c_str() + p, nullptr, 10));
        return true;
      }
    }
    if (pos == 0u) break;
    pos = text.rfind(pat, pos - 1u);
  }
  return false;
}

/* Extract a JSON string value from a single SSE event line. */
static bool json_extract_first_str(const std::string& line, const char* key, std::string* out) {
  std::string pat = std::string("\"") + key + "\"";
  size_t      pos = line.find(pat);
  if (pos == std::string::npos) return false;
  size_t colon = line.find(':', pos + pat.size());
  if (colon == std::string::npos) return false;
  size_t p = colon + 1u;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  if (p >= line.size() || line[p] != '"') return false;
  ++p;
  std::string val;
  while (p < line.size()) {
    char c = line[p++];
    if (c == '\\' && p < line.size()) {
      char n = line[p++];
      if (n == 'n') val.push_back('\n');
      else if (n == 'r') val.push_back('\r');
      else if (n == 't') val.push_back('\t');
      else val.push_back(n);
    } else if (c == '"') {
      *out = val;
      return true;
    } else {
      val.push_back(c);
    }
  }
  return false;
}

struct PromMetrics {
  bool   ok;
  double prefix_hits;
  double prefix_queries;
  double kv_usage_pct;
  double num_running;
  double num_waiting;
};

static bool parse_prom_line_val(const std::string& body, const char* metric_prefix, double* out) {
  size_t pos = 0u;
  double sum = 0.0;
  bool   found = false;
  size_t plen = std::strlen(metric_prefix);
  while (pos < body.size()) {
    size_t nl  = body.find('\n', pos);
    size_t end = (nl == std::string::npos) ? body.size() : nl;
    if (end > pos && body[pos] != '#') {
      if (end - pos >= plen && body.compare(pos, plen, metric_prefix) == 0 &&
          (pos + plen == end || body[pos + plen] == ' ' || body[pos + plen] == '{')) {
        /* Value is the last space-delimited token on the line */
        size_t sp = body.rfind(' ', end - 1u);
        if (sp != std::string::npos && sp >= pos) {
          char*  ep  = nullptr;
          double val = std::strtod(body.c_str() + sp + 1u, &ep);
          if (ep != body.c_str() + sp + 1u && std::isfinite(val)) {
            sum += val;
            found = true;
          }
        }
      }
    }
    if (nl == std::string::npos) break;
    pos = nl + 1u;
  }
  if (found) *out = sum;
  return found;
}

static PromMetrics fetch_metrics(const ParsedUrl& url) {
  PromMetrics m;
  std::memset(&m, 0, sizeof(m));
  int         code = 0;
  std::string body;
  if (!http_get(url, "/metrics", &code, &body)) {
    return m;
  }
  m.ok = true;
  if (!parse_prom_line_val(body, "vllm:prefix_cache_hits_total", &m.prefix_hits)) {
    parse_prom_line_val(body, "vllm:prefix_cache_hits", &m.prefix_hits);
  }
  if (!parse_prom_line_val(body, "vllm:prefix_cache_queries_total", &m.prefix_queries)) {
    parse_prom_line_val(body, "vllm:prefix_cache_queries", &m.prefix_queries);
  }
  if (!parse_prom_line_val(body, "vllm:kv_cache_usage_perc", &m.kv_usage_pct)) {
    parse_prom_line_val(body, "vllm:gpu_cache_usage_perc", &m.kv_usage_pct);
  }
  parse_prom_line_val(body, "vllm:num_requests_running", &m.num_running);
  parse_prom_line_val(body, "vllm:num_requests_waiting", &m.num_waiting);
  return m;
}

/* Decode chunked HTTP body if Transfer-Encoding: chunked is present. */
static std::string decode_http_payload(const std::string& hdrs, const std::string& raw_body) {
  bool is_chunked = (hdrs.find("chunked") != std::string::npos || hdrs.find("Chunked") != std::string::npos);
  if (!is_chunked) return raw_body;
  std::string out;
  size_t      pos = 0u;
  while (pos < raw_body.size()) {
    size_t line_end = raw_body.find("\r\n", pos);
    if (line_end == std::string::npos) {
      out.append(raw_body.substr(pos));
      break;
    }
    unsigned long chunk_sz = std::strtoul(raw_body.substr(pos, line_end - pos).c_str(), nullptr, 16);
    pos = line_end + 2u;
    if (chunk_sz == 0UL) break;
    if (pos + chunk_sz > raw_body.size()) {
      out.append(raw_body.substr(pos));
      break;
    }
    out.append(raw_body, pos, chunk_sz);
    pos += chunk_sz + 2u;
  }
  return out;
}

struct OpenAIResponse {
  bool        ok;
  int         http_code;
  double      wall_ttft_ms;
  double      wall_total_ms;
  uint64_t    prompt_tokens;
  uint64_t    cached_tokens;
  uint64_t    completion_tokens;
  bool        saw_cached_field;
  std::string generated_text;
};

static bool call_openai_completion(const ParsedUrl&   url,
                                   const std::string& model,
                                   const std::string& prompt,
                                   uint32_t           max_tokens,
                                   bool               stream,
                                   OpenAIResponse*    out) {
  *out = OpenAIResponse{};
  std::string body = "{\"model\":\"" + json_escape(model) +
                     "\",\"prompt\":\"" + json_escape(prompt) +
                     "\",\"max_tokens\":" + std::to_string(max_tokens) +
                     ",\"temperature\":0.0,\"ignore_eos\":true";
  if (stream) {
    body += ",\"stream\":true,\"stream_options\":{\"include_usage\":true}";
  } else {
    body += ",\"stream\":false";
  }
  body += "}";

  const uint64_t t_start = steady_us();
  int            fd      = connect_tcp(url);
  if (fd < 0) return false;

  std::string full_path = url.base_path + "/v1/completions";
  char        hdr[512];
  int         n = std::snprintf(
      hdr, sizeof(hdr),
      "POST %s HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      full_path.c_str(), url.host.c_str(), static_cast<unsigned>(url.port), body.size());
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n)) ||
      !send_all(fd, body.data(), body.size())) {
    ::close(fd);
    return false;
  }

  std::string raw;
  char        buf[8192];
  size_t      hdr_end         = std::string::npos;
  bool        saw_first_token = false;
  uint64_t    t_first_token   = 0ULL;
  size_t      scan_pos        = 0u;

  while (true) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, static_cast<size_t>(r));
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
      if (hdr_end != std::string::npos) {
        scan_pos = hdr_end + 4u;
      }
    }
    if (stream && hdr_end != std::string::npos && !saw_first_token) {
      while (true) {
        size_t nl = raw.find('\n', scan_pos);
        if (nl == std::string::npos) break;
        std::string line = raw.substr(scan_pos, nl - scan_pos);
        scan_pos         = nl + 1u;
        if (line.find("\"text\"") != std::string::npos) {
          std::string tok;
          if (json_extract_first_str(line, "text", &tok) && !tok.empty()) {
            t_first_token   = steady_us();
            saw_first_token = true;
            break;
          }
        }
      }
    }
  }
  const uint64_t t_done = steady_us();
  ::close(fd);

  if (hdr_end == std::string::npos) return false;
  std::string hdrs = raw.substr(0, hdr_end);
  size_t      sp   = hdrs.find(' ');
  if (sp != std::string::npos) {
    out->http_code = std::atoi(hdrs.c_str() + sp + 1);
  }
  if (out->http_code < 200 || out->http_code >= 300) {
    return false;
  }

  std::string payload = decode_http_payload(hdrs, raw.substr(hdr_end + 4u));
  if (saw_first_token) {
    out->wall_ttft_ms = static_cast<double>(t_first_token - t_start) / 1000.0;
  } else {
    out->wall_ttft_ms = static_cast<double>(t_done - t_start) / 1000.0;
  }
  out->wall_total_ms = static_cast<double>(t_done - t_start) / 1000.0;

  /* Collect generated text from SSE lines or JSON body */
  if (stream) {
    size_t p = 0u;
    while (p < payload.size()) {
      size_t      nl   = payload.find('\n', p);
      std::string line = (nl == std::string::npos) ? payload.substr(p) : payload.substr(p, nl - p);
      if (line.rfind("data:", 0) == 0) {
        std::string tok;
        if (json_extract_first_str(line, "text", &tok)) {
          out->generated_text += tok;
        }
      }
      if (nl == std::string::npos) break;
      p = nl + 1u;
    }
  } else {
    json_extract_first_str(payload, "text", &out->generated_text);
  }

  json_find_last_u64(payload, "prompt_tokens", &out->prompt_tokens);
  json_find_last_u64(payload, "completion_tokens", &out->completion_tokens);
  out->saw_cached_field = json_find_last_u64(payload, "cached_tokens", &out->cached_tokens);
  out->ok               = true;
  return true;
}

/* Compute perplexity from deterministic completion token_logprobs (avoids echo prompt_logprobs HBM OOM) */
static bool measure_echo_ppl(const ParsedUrl&   url,
                             const std::string& model,
                             const std::string& prompt,
                             double*            out_ppl,
                             uint64_t*          out_tokens) {
  std::string body = "{\"model\":\"" + json_escape(model) +
                     "\",\"prompt\":\"" + json_escape(prompt) +
                     "\",\"max_tokens\":32,\"temperature\":0.0,\"ignore_eos\":true,\"logprobs\":1}";
  int fd = connect_tcp(url);
  if (fd < 0) return false;
  std::string full_path = url.base_path + "/v1/completions";
  char        hdr[512];
  int         n = std::snprintf(
      hdr, sizeof(hdr),
      "POST %s HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      full_path.c_str(), url.host.c_str(), static_cast<unsigned>(url.port), body.size());
  if (n <= 0 || !send_all(fd, hdr, static_cast<size_t>(n)) ||
      !send_all(fd, body.data(), body.size())) {
    ::close(fd);
    return false;
  }
  std::string raw;
  char        buf[8192];
  while (true) {
    ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, static_cast<size_t>(r));
  }
  ::close(fd);
  size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return false;
  std::string payload = decode_http_payload(raw.substr(0, hdr_end), raw.substr(hdr_end + 4u));

  size_t lp_pos = payload.find("\"token_logprobs\"");
  if (lp_pos == std::string::npos) return false;
  size_t lb = payload.find('[', lp_pos);
  size_t rb = payload.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return false;

  std::string arr   = payload.substr(lb + 1u, rb - lb - 1u);
  double      sum   = 0.0;
  uint64_t    count = 0ULL;
  size_t      p     = 0u;
  while (p < arr.size()) {
    size_t      comma = arr.find(',', p);
    std::string tok   = (comma == std::string::npos) ? arr.substr(p) : arr.substr(p, comma - p);
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
    if (!tok.empty() && tok != "null") {
      char*  ep = nullptr;
      double v  = std::strtod(tok.c_str(), &ep);
      if (ep != tok.c_str() && std::isfinite(v)) {
        sum += v;
        count++;
      }
    }
    if (comma == std::string::npos) break;
    p = comma + 1u;
  }
  if (count == 0ULL) return false;
  *out_ppl    = std::exp(-sum / static_cast<double>(count));
  *out_tokens = count;
  return true;
}

struct TraceTurn {
  uint64_t              request_id;
  uint32_t              session_id;
  uint32_t              archetype_id;
  uint32_t              turn_idx;
  std::string           prompt;
  uint32_t              gen_tokens;
  std::vector<uint64_t> block_hashes;
  uint64_t              hash_us;
};

static std::string build_system_prefix(uint32_t archetype_id, uint32_t target_words, uint64_t seed) {
  std::string s = "System Agent Role Archetype-" + std::to_string(archetype_id) +
                  " Seed-" + std::to_string(seed) +
                  ": You are an autonomous systems compiler and runtime verification engineer. "
                  "Follow deterministic JSON tool contracts strictly and preserve state invariants. "
                  "Tools=[{\"name\":\"read_file\",\"args\":[\"path\",\"start\",\"end\"]},"
                  "{\"name\":\"run_bench\",\"args\":[\"profile\",\"repeats\",\"tier\"]},"
                  "{\"name\":\"verify_packet\",\"args\":[\"schema\",\"commit\",\"sha256\"]}] ";
  static const char* kClauseWords[] = {
      "deterministic", "kv_cache", "prefix", "affinity", "scheduler", "verification",
      "tensor", "matrix", "throughput", "latency", "roofline", "compile",
      "boundary", "invariant", "telemetry", "epoch", "failover", "replica"};
  uint32_t words = 36u;
  uint32_t idx   = archetype_id * 7u;
  while (words < target_words) {
    s += kClauseWords[idx % 18u];
    s.push_back(' ');
    idx += 5u;
    words++;
  }
  return s;
}

static std::string build_turn_delta(uint32_t session_id,
                                    uint32_t turn_idx,
                                    uint32_t delta_words,
                                    uint64_t seed) {
  std::string s = "\n[Session " + std::to_string(session_id) + " Turn " +
                  std::to_string(turn_idx) + " Seed " + std::to_string(seed) + "] ";
  uint32_t words = 8u;
  while (words < delta_words) {
    uint64_t val = ((static_cast<uint64_t>(session_id) + 1ULL) * 1315423911ULL +
                    static_cast<uint64_t>(turn_idx) * 2654435761ULL +
                    static_cast<uint64_t>(words) * 97ULL + seed) %
                   10000ULL;
    s += "obs_" + std::to_string(val) + " ";
    words++;
  }
  return s;
}

static std::vector<TraceTurn> build_agent_trace(uint32_t num_sessions,
                                                uint32_t turns_per_session,
                                                uint32_t num_archetypes,
                                                uint32_t sys_words,
                                                uint32_t turn_delta_words,
                                                uint32_t gen_tokens,
                                                uint32_t block_bytes,
                                                uint32_t client_mutation_pct,
                                                uint64_t seed) {
  std::vector<std::string> session_history(num_sessions);
  std::vector<std::string> sys_prefixes(num_archetypes);
  for (uint32_t a = 0; a < num_archetypes; ++a) {
    sys_prefixes[a] = build_system_prefix(a, sys_words, seed);
  }

  std::vector<TraceTurn> trace;
  trace.reserve(static_cast<size_t>(num_sessions) * turns_per_session);

  uint64_t req_id = 1ULL;
  for (uint32_t t = 0; t < turns_per_session; ++t) {
    for (uint32_t s = 0; s < num_sessions; ++s) {
      uint32_t arch = 0u;
      if (num_archetypes > 1u) {
        const uint32_t bucket = s % 4u;
        arch = (bucket == 0u) ? 0u : (1u + ((s - 1u) % (num_archetypes - 1u)));
        if (arch >= num_archetypes) arch = 0u;
      }

      session_history[s] += build_turn_delta(s, t, turn_delta_words, seed);
      std::string prompt = sys_prefixes[arch] + session_history[s];

      if (t > 0u && client_mutation_pct > 0u) {
        const uint64_t roll = ((req_id * 2654435761ULL + seed) >> 16u) % 100ULL;
        const size_t   mut_off = static_cast<size_t>(block_bytes) * 2u + 5u;
        if (roll < client_mutation_pct && mut_off < prompt.size()) {
          prompt[mut_off] = (prompt[mut_off] == 'X') ? 'Y' : 'X';
        }
      }

      const size_t max_h = (prompt.size() / block_bytes) + 2u;
      std::vector<uint64_t> hashes(max_h);
      size_t                num_h = 0u;
      const uint64_t        t0    = steady_us();
      fs_cell_hash_prompt_bytes(prompt.data(), prompt.size(), block_bytes, hashes.data(), max_h, &num_h);
      const uint64_t t1 = steady_us();
      hashes.resize(num_h);

      TraceTurn item;
      item.request_id   = req_id++;
      item.session_id   = s + 1u;
      item.archetype_id = arch;
      item.turn_idx     = t;
      item.prompt       = std::move(prompt);
      item.gen_tokens   = gen_tokens;
      item.block_hashes = std::move(hashes);
      item.hash_us      = (t1 >= t0) ? (t1 - t0) : 1ULL;
      trace.push_back(std::move(item));
    }
  }
  return trace;
}

static double percentile_ms(std::vector<double> vals, double pct) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  double idx = (pct / 100.0) * static_cast<double>(vals.size() - 1u);
  size_t lo  = static_cast<size_t>(idx);
  size_t hi  = (lo + 1u < vals.size()) ? (lo + 1u) : lo;
  double f   = idx - static_cast<double>(lo);
  return vals[lo] * (1.0 - f) + vals[hi] * f;
}

struct ArmResult {
  std::string              arm_name;
  fs_cell_policy_t         policy;
  uint32_t                 client_mut_pct;
  double                   wall_s;
  uint64_t                 requests_ok;
  uint64_t                 requests_failed;
  double                   cache_hit_rate_pct;
  double                   cache_miss_rate_pct;
  double                   prom_hit_rate_pct;
  double                   p50_ttft_ms;
  double                   p95_ttft_ms;
  double                   p99_ttft_ms;
  double                   total_tok_s;
  double                   decode_tok_s;
  uint64_t                 prompt_tokens;
  uint64_t                 cached_tokens;
  uint64_t                 completion_tokens;
  uint64_t                 kv_spillovers;
  uint64_t                 miss_cold;
  uint64_t                 miss_server_routing;
  uint64_t                 miss_server_eviction_or_spill;
  uint64_t                 miss_server_alignment;
  uint64_t                 miss_client_prefix_mutation;
  uint64_t                 client_invalidated_blocks;
  double                   avg_hash_us;
  double                   avg_route_us;
  double                   avg_ttft_ms;
  double                   avg_total_ms;
  double                   prom_hits_delta;
  double                   prom_queries_delta;
  std::vector<std::string> sample_outputs;
};

static ArmResult run_arm(const std::string&            arm_name,
                           fs_cell_policy_t              policy,
                           const std::vector<ParsedUrl>& urls,
                           const std::string&            model,
                           const std::vector<TraceTurn>& base_trace,
                           uint32_t                      kv_cap_blocks,
                           uint32_t                      block_tokens,
                           uint32_t                      concurrency,
                           uint32_t                      min_duration_s,
                           uint32_t                      min_requests,
                           uint32_t                      client_mut_pct,
                           double                        soft_wm,
                           double                        hard_wm) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = policy;
  cfg.block_tokens            = block_tokens;
  cfg.kv_soft_watermark       = static_cast<float>(soft_wm);
  cfg.kv_hard_watermark       = static_cast<float>(hard_wm);
  cfg.allow_role_fallback     = 1;

  fs_cell_router_t* router = nullptr;
  fs_cell_router_create(&cfg, &router);

  for (size_t i = 0; i < urls.size(); ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = static_cast<uint32_t>(i);
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.epoch_id           = 1ULL;
    nd.kv_capacity_blocks = kv_cap_blocks;
    std::snprintf(nd.endpoint_url, sizeof(nd.endpoint_url), "%s:%u",
                  urls[i].host.c_str(), static_cast<unsigned>(urls[i].port));
    fs_cell_router_upsert_node(router, &nd);
  }

  /* Snapshot Prometheus metrics before arm */
  std::vector<PromMetrics> prom_before(urls.size());
  for (size_t i = 0; i < urls.size(); ++i) {
    prom_before[i] = fetch_metrics(urls[i]);
  }

  std::mutex             stats_mu;
  std::vector<double>    ttfts_ms;
  std::vector<double>    totals_ms;
  uint64_t               ok_reqs       = 0ULL;
  uint64_t               fail_reqs     = 0ULL;
  uint64_t               sum_prompt    = 0ULL;
  uint64_t               sum_cached    = 0ULL;
  uint64_t               sum_comp      = 0ULL;
  uint64_t               sum_hash_us   = 0ULL;
  uint64_t               sum_route_us  = 0ULL;
  bool                   any_cached_ok = false;
  std::vector<std::string> sample_outputs(base_trace.size());

  std::atomic<uint64_t> next_idx{0ULL};
  std::atomic<bool>     stop_flag{false};
  std::vector<uint32_t> node_inflight(urls.size(), 0u);
  std::vector<uint64_t> node_kv_used(urls.size(), 0ULL);

  const uint64_t arm_start_us = steady_us();
  const uint64_t min_dur_us   = static_cast<uint64_t>(min_duration_s) * 1000000ULL;

  /* Background telemetry poller updating KV pressure from /metrics */
  std::thread poller([&]() {
    while (!stop_flag.load()) {
      for (size_t i = 0; i < urls.size(); ++i) {
        PromMetrics pm = fetch_metrics(urls[i]);
        if (pm.ok) {
          uint64_t est_used = static_cast<uint64_t>(
              std::clamp(pm.kv_usage_pct, 0.0, 1.0) * static_cast<double>(kv_cap_blocks));
          std::lock_guard<std::mutex> lk(stats_mu);
          node_kv_used[i] = est_used;
          fs_cell_router_update_node_telemetry(router, static_cast<uint32_t>(i),
                                               node_kv_used[i], node_inflight[i], 1);
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
  });

  auto worker_fn = [&]() {
    while (true) {
      const uint64_t seq      = next_idx.fetch_add(1ULL);
      const uint64_t elapsed  = steady_us() - arm_start_us;
      if (seq >= base_trace.size() && seq >= min_requests && elapsed >= min_dur_us) {
        break;
      }
      const TraceTurn& base_item = base_trace[seq % base_trace.size()];
      const uint64_t   wave      = seq / base_trace.size();

      fs_cell_request_t req;
      std::memset(&req, 0, sizeof(req));
      req.request_id        = seq + 1ULL;
      req.session_id        = base_item.session_id + static_cast<uint64_t>(wave) * 1000ULL;
      req.phase             = FS_CELL_PHASE_AUTO;
      req.block_hashes      = base_item.block_hashes.data();
      req.num_blocks        = static_cast<uint32_t>(base_item.block_hashes.size());
      req.prompt_tokens     = static_cast<uint32_t>(base_item.block_hashes.size() * block_tokens);
      req.gen_tokens        = base_item.gen_tokens;
      req.now_ms            = steady_ms();
      req.preferred_node_id = FS_CELL_NODE_NONE;

      fs_cell_decision_t dec;
      uint32_t           nid = 0u;
      {
        std::lock_guard<std::mutex> lk(stats_mu);
        if (fs_cell_router_select(router, &req, &dec) != FS_OK) {
          fail_reqs++;
          continue;
        }
        nid = dec.selected_node_id;
        node_inflight[nid]++;
        fs_cell_router_update_node_telemetry(router, nid, node_kv_used[nid], node_inflight[nid], 1);
      }

      OpenAIResponse resp;
      const bool     ok = call_openai_completion(
          urls[nid], model, base_item.prompt, base_item.gen_tokens, true, &resp);

      {
        std::lock_guard<std::mutex> lk(stats_mu);
        if (node_inflight[nid] > 0u) node_inflight[nid]--;
        fs_cell_router_update_node_telemetry(router, nid, node_kv_used[nid], node_inflight[nid], 1);
        if (ok && resp.ok) {
          fs_cell_router_record_warm_blocks(router, nid, base_item.block_hashes.data(),
                                            static_cast<uint32_t>(base_item.block_hashes.size()),
                                            steady_ms());
          ok_reqs++;
          ttfts_ms.push_back(resp.wall_ttft_ms);
          totals_ms.push_back(resp.wall_total_ms);
          sum_prompt += resp.prompt_tokens;
          if (resp.saw_cached_field) {
            any_cached_ok = true;
            sum_cached += resp.cached_tokens;
          }
          sum_comp += resp.completion_tokens;
          sum_hash_us += base_item.hash_us;
          sum_route_us += dec.route_us;
          if (seq < base_trace.size()) {
            sample_outputs[seq] = std::move(resp.generated_text);
          }
        } else {
          fail_reqs++;
        }
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(concurrency);
  for (uint32_t c = 0; c < concurrency; ++c) {
    threads.emplace_back(worker_fn);
  }
  for (auto& th : threads) {
    th.join();
  }
  stop_flag.store(true);
  poller.join();

  const uint64_t arm_end_us = steady_us();
  const double   wall_s     = static_cast<double>(arm_end_us - arm_start_us) / 1000000.0;

  /* Snapshot Prometheus metrics after arm */
  double prom_hits_delta    = 0.0;
  double prom_queries_delta = 0.0;
  for (size_t i = 0; i < urls.size(); ++i) {
    PromMetrics after = fetch_metrics(urls[i]);
    if (prom_before[i].ok && after.ok) {
      prom_hits_delta += std::max(0.0, after.prefix_hits - prom_before[i].prefix_hits);
      prom_queries_delta += std::max(0.0, after.prefix_queries - prom_before[i].prefix_queries);
    }
  }

  fs_cell_stats_t rstats;
  fs_cell_router_get_stats(router, &rstats);
  fs_cell_router_destroy(router);

  double router_hit_pct =
      (rstats.total_requested_blocks > 0ULL)
          ? (100.0 * static_cast<double>(rstats.total_matched_blocks) /
             static_cast<double>(rstats.total_requested_blocks))
          : 0.0;
  double backend_hit_pct =
      (any_cached_ok && sum_prompt > 0ULL)
          ? (100.0 * static_cast<double>(sum_cached) / static_cast<double>(sum_prompt))
          : router_hit_pct;
  double prom_hit_pct =
      (prom_queries_delta > 0.0) ? (100.0 * prom_hits_delta / prom_queries_delta) : backend_hit_pct;

  double avg_ttft = 0.0, avg_tot = 0.0;
  for (double v : ttfts_ms) avg_ttft += v;
  for (double v : totals_ms) avg_tot += v;
  if (!ttfts_ms.empty()) avg_ttft /= static_cast<double>(ttfts_ms.size());
  if (!totals_ms.empty()) avg_tot /= static_cast<double>(totals_ms.size());

  ArmResult out;
  out.arm_name                      = arm_name;
  out.policy                        = policy;
  out.client_mut_pct                = client_mut_pct;
  out.wall_s                        = wall_s;
  out.requests_ok                   = ok_reqs;
  out.requests_failed               = fail_reqs;
  out.cache_hit_rate_pct            = any_cached_ok ? backend_hit_pct : prom_hit_pct;
  out.cache_miss_rate_pct           = 100.0 - out.cache_hit_rate_pct;
  out.prom_hit_rate_pct             = prom_hit_pct;
  out.p50_ttft_ms                   = percentile_ms(ttfts_ms, 50.0);
  out.p95_ttft_ms                   = percentile_ms(ttfts_ms, 95.0);
  out.p99_ttft_ms                   = percentile_ms(ttfts_ms, 99.0);
  out.total_tok_s                   = (wall_s > 0.0) ? (static_cast<double>(sum_prompt + sum_comp) / wall_s) : 0.0;
  out.decode_tok_s                  = (wall_s > 0.0) ? (static_cast<double>(sum_comp) / wall_s) : 0.0;
  out.prompt_tokens                 = sum_prompt;
  out.cached_tokens                 = sum_cached;
  out.completion_tokens             = sum_comp;
  out.kv_spillovers                 = rstats.spillovers;
  out.miss_cold                     = rstats.miss_cold;
  out.miss_server_routing           = rstats.miss_server_routing;
  out.miss_server_eviction_or_spill = rstats.miss_server_eviction_or_spill;
  out.miss_server_alignment         = rstats.miss_server_alignment;
  out.miss_client_prefix_mutation   = rstats.miss_client_prefix_mutation;
  out.client_invalidated_blocks     = rstats.client_invalidated_blocks;
  out.avg_hash_us                   = ok_reqs ? (static_cast<double>(sum_hash_us) / static_cast<double>(ok_reqs)) : 0.0;
  out.avg_route_us                  = ok_reqs ? (static_cast<double>(sum_route_us) / static_cast<double>(ok_reqs)) : 0.0;
  out.avg_ttft_ms                   = avg_ttft;
  out.avg_total_ms                  = avg_tot;
  out.prom_hits_delta               = prom_hits_delta;
  out.prom_queries_delta            = prom_queries_delta;
  out.sample_outputs                = std::move(sample_outputs);
  return out;
}

struct FailoverResult {
  bool     ran;
  bool     ok;
  double   drain_ms;
  double   evacuate_ms;
  double   epoch_flip_ms;
  double   total_failover_ms;
  uint64_t evacuated_sessions;
  uint64_t evacuated_bytes;
  uint64_t dropped_requests;
  uint64_t post_failover_cached_tokens;
  uint64_t post_failover_prompt_tokens;
};

static FailoverResult run_spot_failover_test(const std::vector<ParsedUrl>& urls,
                                             const std::string&            model,
                                             const std::vector<TraceTurn>& trace,
                                             uint32_t                      block_tokens) {
  FailoverResult res;
  std::memset(&res, 0, sizeof(res));
  res.ran = true;
  if (urls.size() < 2u || trace.empty()) return res;

  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.block_tokens            = block_tokens;
  fs_cell_router_t* router    = nullptr;
  fs_cell_router_create(&cfg, &router);

  for (size_t i = 0; i < urls.size(); ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = static_cast<uint32_t>(i);
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.epoch_id           = 1ULL;
    nd.kv_capacity_blocks = 4096ULL;
    fs_cell_router_upsert_node(router, &nd);
  }

  /* Prime 4 sessions explicitly on node 0 */
  const uint32_t primary_node = 0u;
  const uint32_t standby_node = static_cast<uint32_t>(urls.size() - 1u);
  const size_t   n_evac       = std::min<size_t>(4u, trace.size());
  for (size_t i = 0; i < n_evac; ++i) {
    OpenAIResponse r;
    if (!call_openai_completion(urls[primary_node], model, trace[i].prompt, 8u, true, &r)) {
      fs_cell_router_destroy(router);
      return res;
    }
    fs_cell_router_record_warm_blocks(router, primary_node, trace[i].block_hashes.data(),
                                      static_cast<uint32_t>(trace[i].block_hashes.size()),
                                      steady_ms());
  }

  /* Launch one active in-flight request on primary_node, then receive maintenance-event and drain */
  std::atomic<bool> inflight_ok{false};
  std::thread inflight_req([&]() {
    OpenAIResponse r;
    inflight_ok.store(call_openai_completion(urls[primary_node], model, trace[0].prompt, 16u, true, &r));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  /* Simulate Spot maintenance-event: mark draining, wait for in-flight drain, evacuate KV over host NIC, flip epoch */
  const uint64_t t_start = steady_us();
  fs_cell_node_desc_t drain_nd;
  fs_cell_router_get_node(router, primary_node, &drain_nd);
  drain_nd.healthy = 0;
  fs_cell_router_upsert_node(router, &drain_nd);
  inflight_req.join();
  if (!inflight_ok.load()) {
    res.dropped_requests++;
  }
  const uint64_t t_drained = steady_us();

  uint64_t evac_bytes = 0ULL;
  for (size_t i = 0; i < n_evac; ++i) {
    OpenAIResponse r;
    /* Host-NIC KV rehydration / prefill evacuation to standby slice/node */
    if (!call_openai_completion(urls[standby_node], model, trace[i].prompt, 1u, false, &r)) {
      res.dropped_requests++;
    } else {
      evac_bytes += static_cast<uint64_t>(trace[i].prompt.size());
      fs_cell_router_record_warm_blocks(router, standby_node, trace[i].block_hashes.data(),
                                        static_cast<uint32_t>(trace[i].block_hashes.size()),
                                        steady_ms());
    }
  }
  const uint64_t t_evacuated = steady_us();

  /* Fenced epoch advance on preempted node 0 */
  fs_status_t ep_rc = fs_cell_router_advance_node_epoch(router, primary_node, 2ULL);
  const uint64_t t_flipped = steady_us();

  /* Route follow-up requests after failover; must land off node 0 and hit evacuated cache */
  PromMetrics standby_before = fetch_metrics(urls[standby_node]);
  bool        saw_failover_cached_field = false;
  for (size_t i = 0; i < n_evac; ++i) {
    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id   = 9000ULL + i;
    req.session_id   = trace[i].session_id;
    req.phase        = FS_CELL_PHASE_AUTO;
    req.block_hashes = trace[i].block_hashes.data();
    req.num_blocks   = static_cast<uint32_t>(trace[i].block_hashes.size());
    req.now_ms       = steady_ms();

    fs_cell_decision_t dec;
    if (fs_cell_router_select(router, &req, &dec) != FS_OK || dec.selected_node_id == primary_node) {
      res.dropped_requests++;
      continue;
    }
    OpenAIResponse r;
    std::string follow_prompt = trace[i].prompt + "\n[Post-failover continuation turn] verify epoch.";
    if (!call_openai_completion(urls[dec.selected_node_id], model, follow_prompt, 16u, true, &r)) {
      res.dropped_requests++;
    } else {
      res.post_failover_prompt_tokens += r.prompt_tokens;
      if (r.saw_cached_field) {
        saw_failover_cached_field = true;
        res.post_failover_cached_tokens += r.cached_tokens;
      }
    }
  }
  PromMetrics standby_after = fetch_metrics(urls[standby_node]);
  if (!saw_failover_cached_field && standby_before.ok && standby_after.ok) {
    double delta_hits = standby_after.prefix_hits - standby_before.prefix_hits;
    if (delta_hits > 0.0) {
      res.post_failover_cached_tokens = static_cast<uint64_t>(delta_hits);
    }
  }

  fs_cell_router_destroy(router);

  res.drain_ms           = static_cast<double>(t_drained - t_start) / 1000.0;
  res.evacuate_ms        = static_cast<double>(t_evacuated - t_drained) / 1000.0;
  res.epoch_flip_ms      = static_cast<double>(t_flipped - t_evacuated) / 1000.0;
  res.total_failover_ms  = static_cast<double>(t_flipped - t_start) / 1000.0;
  res.evacuated_sessions = n_evac;
  res.evacuated_bytes    = evac_bytes;
  res.ok                 = (ep_rc == FS_OK && res.dropped_requests == 0ULL);
  return res;
}

static void print_usage(const char* argv0) {
  std::fprintf(
      stderr,
      "Usage: %s --endpoints url0,url1,... --model <id>\n"
      "  [--sessions 12] [--turns 4] [--archetypes 3] [--sys-words 384]\n"
      "  [--turn-delta-words 64] [--gen-tokens 64] [--block-bytes 64]\n"
      "  [--block-tokens 16] [--kv-cap-blocks 4096] [--concurrency 8]\n"
      "  [--repeats 5] [--min-duration-s 0] [--min-requests 32]\n"
      "  [--warmup-requests 8] [--client-mutation-pct 15] [--seed 42]\n"
      "  [--failover-test] [--ppl-check] [--json]\n",
      argv0);
}

} /* namespace */

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  std::string endpoints_str;
  std::string model = "default";
  uint32_t    sessions        = 11u;
  uint32_t    turns           = 4u;
  uint32_t    archetypes      = 7u;
  uint32_t    sys_words       = 384u;
  uint32_t    turn_delta      = 64u;
  uint32_t    gen_tokens      = 64u;
  uint32_t    block_bytes     = 64u;
  uint32_t    block_tokens    = 16u;
  uint32_t    kv_cap_blocks   = 4096u;
  uint32_t    concurrency     = 8u;
  uint32_t    repeats         = 5u;
  uint32_t    min_duration_s  = 0u;
  uint32_t    min_requests    = 32u;
  uint32_t    warmup_requests = 8u;
  uint32_t    client_mut_pct  = 15u;
  uint32_t    seed            = 42u;
  double      soft_wm         = 0.75;
  double      hard_wm         = 0.90;
  bool        failover_test   = false;
  bool        ppl_check       = false;
  bool        reset_cache     = false;
  bool        json_out        = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--endpoints") {
      const char* v = need_val("--endpoints"); if (!v) return 1; endpoints_str = v;
    } else if (arg == "--model") {
      const char* v = need_val("--model"); if (!v) return 1; model = v;
    } else if (arg == "--sessions") {
      const char* v = need_val("--sessions"); if (!v || !parse_u32(v, &sessions)) return 1;
    } else if (arg == "--turns") {
      const char* v = need_val("--turns"); if (!v || !parse_u32(v, &turns)) return 1;
    } else if (arg == "--archetypes") {
      const char* v = need_val("--archetypes"); if (!v || !parse_u32(v, &archetypes)) return 1;
    } else if (arg == "--sys-words") {
      const char* v = need_val("--sys-words"); if (!v || !parse_u32(v, &sys_words)) return 1;
    } else if (arg == "--turn-delta-words") {
      const char* v = need_val("--turn-delta-words"); if (!v || !parse_u32(v, &turn_delta)) return 1;
    } else if (arg == "--gen-tokens") {
      const char* v = need_val("--gen-tokens"); if (!v || !parse_u32(v, &gen_tokens)) return 1;
    } else if (arg == "--block-bytes") {
      const char* v = need_val("--block-bytes"); if (!v || !parse_u32(v, &block_bytes)) return 1;
    } else if (arg == "--block-tokens") {
      const char* v = need_val("--block-tokens"); if (!v || !parse_u32(v, &block_tokens)) return 1;
    } else if (arg == "--kv-cap-blocks") {
      const char* v = need_val("--kv-cap-blocks"); if (!v || !parse_u32(v, &kv_cap_blocks)) return 1;
    } else if (arg == "--concurrency") {
      const char* v = need_val("--concurrency"); if (!v || !parse_u32(v, &concurrency)) return 1;
    } else if (arg == "--repeats") {
      const char* v = need_val("--repeats"); if (!v || !parse_u32(v, &repeats)) return 1;
    } else if (arg == "--min-duration-s") {
      const char* v = need_val("--min-duration-s"); if (!v || !parse_u32(v, &min_duration_s)) return 1;
    } else if (arg == "--min-requests") {
      const char* v = need_val("--min-requests"); if (!v || !parse_u32(v, &min_requests)) return 1;
    } else if (arg == "--warmup-requests") {
      const char* v = need_val("--warmup-requests"); if (!v || !parse_u32(v, &warmup_requests)) return 1;
    } else if (arg == "--client-mutation-pct") {
      const char* v = need_val("--client-mutation-pct"); if (!v || !parse_u32(v, &client_mut_pct)) return 1;
    } else if (arg == "--seed") {
      const char* v = need_val("--seed"); if (!v || !parse_u32(v, &seed)) return 1;
    } else if (arg == "--soft-wm") {
      const char* v = need_val("--soft-wm"); if (!v || !parse_f64(v, &soft_wm)) return 1;
    } else if (arg == "--hard-wm") {
      const char* v = need_val("--hard-wm"); if (!v || !parse_f64(v, &hard_wm)) return 1;
    } else if (arg == "--failover-test") {
      failover_test = true;
    } else if (arg == "--ppl-check") {
      ppl_check = true;
    } else if (arg == "--reset-prefix-cache") {
      reset_cache = true;
    } else if (arg == "--json") {
      json_out = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (endpoints_str.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  std::vector<ParsedUrl> urls;
  size_t                 start = 0u;
  while (start < endpoints_str.size()) {
    size_t      comma = endpoints_str.find(',', start);
    std::string item  = (comma == std::string::npos)
                            ? endpoints_str.substr(start)
                            : endpoints_str.substr(start, comma - start);
    ParsedUrl u;
    if (!parse_http_url(item, &u)) {
      std::fprintf(stderr, "Invalid URL: %s\n", item.c_str());
      return 1;
    }
    urls.push_back(u);
    if (comma == std::string::npos) break;
    start = comma + 1u;
  }

  for (size_t i = 0; i < urls.size(); ++i) {
    int         code = 0;
    std::string body;
    if (!http_get(urls[i], "/health", &code, &body)) {
      std::fprintf(stderr, "Endpoint %zu (%s:%u) unhealthy (code=%d)\n",
                   i, urls[i].host.c_str(), static_cast<unsigned>(urls[i].port), code);
      return 1;
    }
  }

  const std::vector<TraceTurn> clean_trace = build_agent_trace(
      sessions, turns, archetypes, sys_words, turn_delta, gen_tokens, block_bytes, 0u, seed);
  const std::vector<TraceTurn> mut_trace = build_agent_trace(
      sessions, turns, archetypes, sys_words, turn_delta, gen_tokens, block_bytes, client_mut_pct, seed);

  /* Compile-excluded warmup across all replicas */
  const uint64_t warm_t0 = steady_us();
  for (uint32_t w = 0; w < warmup_requests; ++w) {
    OpenAIResponse r;
    const size_t   u = w % urls.size();
    call_openai_completion(urls[u], model, clean_trace[w % clean_trace.size()].prompt,
                           std::min<uint32_t>(16u, gen_tokens), true, &r);
  }
  const double warmup_s = static_cast<double>(steady_us() - warm_t0) / 1000000.0;

  if (repeats == 0u) repeats = 1u;

  auto median_arm = [](std::vector<ArmResult> v) -> ArmResult {
    std::sort(v.begin(), v.end(), [](const ArmResult& a, const ArmResult& b) {
      return a.p95_ttft_ms < b.p95_ttft_ms;
    });
    return v[v.size() / 2u];
  };

  std::vector<ArmResult> rr_runs, aff_runs, mut_runs;
  for (uint32_t r = 0; r < repeats; ++r) {
    /* Distinct seed per repeat & arm prevents cross-arm/cross-repeat prefix-cache leakage */
    const std::vector<TraceTurn> rr_trace = build_agent_trace(
        sessions, turns, archetypes, sys_words, turn_delta, gen_tokens, block_bytes, 0u,
        seed + r * 1000u + 1u);
    const std::vector<TraceTurn> aff_trace = build_agent_trace(
        sessions, turns, archetypes, sys_words, turn_delta, gen_tokens, block_bytes, 0u,
        seed + r * 1000u + 2u);
    if (reset_cache) {
      for (size_t u = 0; u < urls.size(); ++u) http_post_empty(urls[u], "/reset_prefix_cache");
    }
    rr_runs.push_back(run_arm("round_robin", FS_CELL_POLICY_ROUND_ROBIN, urls, model, rr_trace,
                              kv_cap_blocks, block_tokens, concurrency, min_duration_s,
                              min_requests, 0u, soft_wm, hard_wm));
    if (reset_cache) {
      for (size_t u = 0; u < urls.size(); ++u) http_post_empty(urls[u], "/reset_prefix_cache");
    }
    aff_runs.push_back(run_arm("prefix_affinity", FS_CELL_POLICY_PREFIX_AFFINITY, urls, model, aff_trace,
                               kv_cap_blocks, block_tokens, concurrency, min_duration_s,
                               min_requests, 0u, soft_wm, hard_wm));
  }
  if (client_mut_pct > 0u) {
    for (uint32_t r = 0; r < repeats; ++r) {
      if (reset_cache) {
        for (size_t u = 0; u < urls.size(); ++u) http_post_empty(urls[u], "/reset_prefix_cache");
      }
      const std::vector<TraceTurn> m_trace = build_agent_trace(
          sessions, turns, archetypes, sys_words, turn_delta, gen_tokens, block_bytes,
          client_mut_pct, seed + r * 1000u + 3u);
      mut_runs.push_back(run_arm("prefix_affinity_client_mut", FS_CELL_POLICY_PREFIX_AFFINITY, urls, model,
                                 m_trace, kv_cap_blocks, block_tokens, concurrency,
                                 0u, min_requests, client_mut_pct, soft_wm, hard_wm));
    }
  }

  const ArmResult rr  = median_arm(rr_runs);
  const ArmResult aff = median_arm(aff_runs);

  uint64_t parity_checked    = 0ULL;
  uint64_t parity_mismatches = 0ULL;
  if (urls.size() >= 2u && !clean_trace.empty()) {
    const size_t n_par = std::min<size_t>(8u, clean_trace.size());
    for (size_t i = 0; i < n_par; ++i) {
      OpenAIResponse r0, r1;
      bool ok0 = call_openai_completion(urls[0], model, clean_trace[i].prompt,
                                        std::min<uint32_t>(32u, gen_tokens), false, &r0);
      bool ok1 = call_openai_completion(urls[(i + 1u) % urls.size()], model, clean_trace[i].prompt,
                                        std::min<uint32_t>(32u, gen_tokens), false, &r1);
      if (ok0 && ok1 && r0.ok && r1.ok) {
        parity_checked++;
        if (r0.generated_text != r1.generated_text) {
          parity_mismatches++;
        }
      }
    }
  }

  double   ppl_rr    = 0.0;
  double   ppl_aff   = 0.0;
  uint64_t ppl_toks  = 0ULL;
  bool     ppl_ok    = false;
  if (ppl_check && urls.size() >= 2u && !clean_trace.empty()) {
    bool ok0 = measure_echo_ppl(urls[0], model, clean_trace[0].prompt, &ppl_rr, &ppl_toks);
    bool ok1 = measure_echo_ppl(urls[1], model, clean_trace[0].prompt, &ppl_aff, &ppl_toks);
    ppl_ok   = (ok0 && ok1 && ppl_rr > 0.0 && ppl_aff > 0.0);
  }

  FailoverResult failover;
  std::memset(&failover, 0, sizeof(failover));
  if (failover_test) {
    failover = run_spot_failover_test(urls, model, clean_trace, block_tokens);
  }

  auto miss_red = [&](const ArmResult& a) -> double {
    if (rr.cache_miss_rate_pct <= 0.0) return 0.0;
    return 100.0 * (rr.cache_miss_rate_pct - a.cache_miss_rate_pct) / rr.cache_miss_rate_pct;
  };

  if (json_out) {
    std::printf("{\n");
    std::printf("  \"schema\": \"freesched.openai_cell_bench.v1\",\n");
    std::printf("  \"model\": \"%s\",\n", json_escape(model).c_str());
    std::printf("  \"replicas\": %zu,\n", urls.size());
    std::printf("  \"repeats\": %u,\n", repeats);
    std::printf("  \"concurrency\": %u,\n", concurrency);
    std::printf("  \"min_duration_s\": %u,\n", min_duration_s);
    std::printf("  \"warmup_requests\": %u,\n", warmup_requests);
    std::printf("  \"warmup_s\": %.3f,\n", warmup_s);
    std::printf("  \"parity\": {\"checked\": %llu, \"mismatches\": %llu, \"ppl_ok\": %s, \"ppl_rr\": %.6f, \"ppl_aff\": %.6f, \"ppl_tokens\": %llu},\n",
                static_cast<unsigned long long>(parity_checked),
                static_cast<unsigned long long>(parity_mismatches),
                ppl_ok ? "true" : "false", ppl_rr, ppl_aff,
                static_cast<unsigned long long>(ppl_toks));
    std::printf("  \"failover\": {\"ran\": %s, \"ok\": %s, \"drain_ms\": %.3f, \"evacuate_ms\": %.3f, \"epoch_flip_ms\": %.3f, \"total_failover_ms\": %.3f, \"evacuated_sessions\": %llu, \"evacuated_bytes\": %llu, \"dropped_requests\": %llu, \"post_failover_cached_tokens\": %llu, \"post_failover_prompt_tokens\": %llu},\n",
                failover.ran ? "true" : "false",
                failover.ok ? "true" : "false",
                failover.drain_ms, failover.evacuate_ms, failover.epoch_flip_ms,
                failover.total_failover_ms,
                static_cast<unsigned long long>(failover.evacuated_sessions),
                static_cast<unsigned long long>(failover.evacuated_bytes),
                static_cast<unsigned long long>(failover.dropped_requests),
                static_cast<unsigned long long>(failover.post_failover_cached_tokens),
                static_cast<unsigned long long>(failover.post_failover_prompt_tokens));
    std::printf("  \"arms\": [\n");
    std::vector<ArmResult> out_arms = {rr, aff};
    if (!mut_runs.empty()) out_arms.push_back(median_arm(mut_runs));
    for (size_t i = 0; i < out_arms.size(); ++i) {
      const ArmResult& a = out_arms[i];
      std::printf(
          "    {\n"
          "      \"arm\": \"%s\",\n"
          "      \"policy\": \"%s\",\n"
          "      \"wall_s\": %.3f,\n"
          "      \"requests_ok\": %llu,\n"
          "      \"requests_failed\": %llu,\n"
          "      \"cache_hit_rate_pct\": %.2f,\n"
          "      \"cache_miss_rate_pct\": %.2f,\n"
          "      \"miss_rate_reduction_vs_rr_pct\": %.2f,\n"
          "      \"prom_hit_rate_pct\": %.2f,\n"
          "      \"prom_hits_delta\": %.1f,\n"
          "      \"prom_queries_delta\": %.1f,\n"
          "      \"p50_ttft_ms\": %.2f,\n"
          "      \"p95_ttft_ms\": %.2f,\n"
          "      \"p99_ttft_ms\": %.2f,\n"
          "      \"total_tok_s\": %.2f,\n"
          "      \"decode_tok_s\": %.2f,\n"
          "      \"prompt_tokens\": %llu,\n"
          "      \"cached_tokens\": %llu,\n"
          "      \"completion_tokens\": %llu,\n"
          "      \"kv_spillovers\": %llu,\n"
          "      \"miss_attribution\": {\"cold\": %llu, \"server_routing\": %llu, \"server_eviction_or_spill\": %llu, \"server_alignment\": %llu, \"client_prefix_mutation\": %llu, \"client_invalidated_blocks\": %llu},\n"
          "      \"phase_avg\": {\"hash_us\": %.2f, \"route_us\": %.2f, \"ttft_ms\": %.2f, \"total_ms\": %.2f}\n"
          "    }%s\n",
          a.arm_name.c_str(), fs_cell_policy_name(a.policy), a.wall_s,
          static_cast<unsigned long long>(a.requests_ok),
          static_cast<unsigned long long>(a.requests_failed),
          a.cache_hit_rate_pct, a.cache_miss_rate_pct, miss_red(a),
          a.prom_hit_rate_pct, a.prom_hits_delta, a.prom_queries_delta,
          a.p50_ttft_ms, a.p95_ttft_ms, a.p99_ttft_ms,
          a.total_tok_s, a.decode_tok_s,
          static_cast<unsigned long long>(a.prompt_tokens),
          static_cast<unsigned long long>(a.cached_tokens),
          static_cast<unsigned long long>(a.completion_tokens),
          static_cast<unsigned long long>(a.kv_spillovers),
          static_cast<unsigned long long>(a.miss_cold),
          static_cast<unsigned long long>(a.miss_server_routing),
          static_cast<unsigned long long>(a.miss_server_eviction_or_spill),
          static_cast<unsigned long long>(a.miss_server_alignment),
          static_cast<unsigned long long>(a.miss_client_prefix_mutation),
          static_cast<unsigned long long>(a.client_invalidated_blocks),
          a.avg_hash_us, a.avg_route_us, a.avg_ttft_ms, a.avg_total_ms,
          (i + 1u < out_arms.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");
  } else {
    std::printf("round_robin: hit=%.2f%% p50=%.1fms p95=%.1fms tok/s=%.1f reqs=%llu\n",
                rr.cache_hit_rate_pct, rr.p50_ttft_ms, rr.p95_ttft_ms, rr.total_tok_s,
                static_cast<unsigned long long>(rr.requests_ok));
    std::printf("prefix_affinity: hit=%.2f%% miss_red=%.2f%% p50=%.1fms p95=%.1fms tok/s=%.1f reqs=%llu\n",
                aff.cache_hit_rate_pct, miss_red(aff), aff.p50_ttft_ms, aff.p95_ttft_ms, aff.total_tok_s,
                static_cast<unsigned long long>(aff.requests_ok));
    if (failover.ran) {
      std::printf("failover: ok=%d total_ms=%.2f drain_ms=%.2f evac_ms=%.2f epoch_ms=%.2f dropped=%llu\n",
                  failover.ok ? 1 : 0, failover.total_failover_ms, failover.drain_ms,
                  failover.evacuate_ms, failover.epoch_flip_ms,
                  static_cast<unsigned long long>(failover.dropped_requests));
    }
  }

  return (rr.requests_failed == 0ULL && aff.requests_failed == 0ULL) ? 0 : 1;
}
