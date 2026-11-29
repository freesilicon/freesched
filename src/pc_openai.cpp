/*
 * Minimal OpenAI-compatible /v1/chat/completions framing (no network deps).
 *
 * Bounded JSON parser/formatter for the chat-completions subset a local
 * client needs. Pure C++17 over the public C11 API, no external dependencies.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "pocketcoder_runner.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct JsonCursor {
  const char* base;
  size_t      len;
  size_t      pos;

  bool at_end() const {
    return pos >= len;
  }

  char peek() const {
    return at_end() ? '\0' : base[pos];
  }

  void skip_ws() {
    while (!at_end()) {
      char c = base[pos];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        pos++;
      } else {
        break;
      }
    }
  }

  bool expect(char c) {
    skip_ws();
    if (at_end() || base[pos] != c) {
      return false;
    }
    pos++;
    return true;
  }

  bool expect_literal(const char* lit) {
    const size_t n = std::strlen(lit);
    if (pos > len || len - pos < n || std::memcmp(base + pos, lit, n) != 0) {
      return false;
    }
    pos += n;
    return true;
  }

  /* Reads a JSON string (already at opening quote) into a malloc'd buffer. */
  fs_status_t read_string(char** out) {
    *out = nullptr;
    if (!expect('"')) {
      return FS_ERR_INVALID_ARG;
    }
    std::vector<char> buf;
    while (!at_end()) {
      const char c = base[pos];
      if (buf.size() > PC_OAI_MAX_INPUT_BYTES) {
        return FS_ERR_OVERFLOW;
      }
      if (c == '"') {
        pos++;
        buf.push_back('\0');
        buf.shrink_to_fit();
        char* s = static_cast<char*>(std::malloc(buf.size()));
        if (!s) {
          return FS_ERR_NO_MEMORY;
        }
        std::memcpy(s, buf.data(), buf.size());
        *out = s;
        return FS_OK;
      }
      if (static_cast<unsigned char>(c) < 0x20u) {
        return FS_ERR_INVALID_ARG; /* unescaped control char */
      }
      if (c != '\\') {
        buf.push_back(c);
        pos++;
        continue;
      }
      pos++;
      if (at_end()) {
        return FS_ERR_INVALID_ARG;
      }
      const char esc = base[pos++];
      switch (esc) {
        case '"': buf.push_back('"'); break;
        case '\\': buf.push_back('\\'); break;
        case '/': buf.push_back('/'); break;
        case 'b': buf.push_back('\b'); break;
        case 'f': buf.push_back('\f'); break;
        case 'n': buf.push_back('\n'); break;
        case 'r': buf.push_back('\r'); break;
        case 't': buf.push_back('\t'); break;
        case 'u': {
          if (!read_unicode_escape(&buf)) {
            return FS_ERR_INVALID_ARG;
          }
          break;
        }
        default:
          return FS_ERR_INVALID_ARG;
      }
      if (buf.size() > PC_OAI_MAX_INPUT_BYTES) {
        return FS_ERR_OVERFLOW;
      }
    }
    return FS_ERR_INVALID_ARG; /* unterminated string */
  }

  bool read_hex4(uint32_t* out) {
    if (pos > len || len - pos < 4u) {
      return false;
    }
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) {
      const char c = base[pos++];
      v <<= 4u;
      if (c >= '0' && c <= '9') {
        v |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        v |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    *out = v;
    return true;
  }

  bool read_unicode_escape(std::vector<char>* buf) {
    uint32_t cp = 0u;
    if (!read_hex4(&cp)) {
      return false;
    }
    if (cp >= 0xd800u && cp <= 0xdbffu) {
      /* High surrogate: require a \uXXXX low surrogate pair. */
      if (len - pos < 2u || base[pos] != '\\' || base[pos + 1u] != 'u') {
        return false;
      }
      pos += 2u;
      uint32_t lo = 0u;
      if (!read_hex4(&lo) || lo < 0xdc00u || lo > 0xdfffu) {
        return false;
      }
      cp = 0x10000u + ((cp - 0xd800u) << 10u) + (lo - 0xdc00u);
    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
      return false; /* lone low surrogate */
    }
    if (cp == 0u) {
      return false; /* embedded NUL is rejected: strings are NUL-terminated */
    }
    if (cp < 0x80u) {
      buf->push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      buf->push_back(static_cast<char>(0xc0u | (cp >> 6u)));
      buf->push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else if (cp < 0x10000u) {
      buf->push_back(static_cast<char>(0xe0u | (cp >> 12u)));
      buf->push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      buf->push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else {
      buf->push_back(static_cast<char>(0xf0u | (cp >> 18u)));
      buf->push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
      buf->push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
      buf->push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    }
    return true;
  }

  /* Parses a JSON number into double; reports whether it is integral. */
  bool read_number(double* out_d, int* out_is_int) {
    skip_ws();
    const size_t start = pos;
    if (!at_end() && base[pos] == '-') {
      pos++;
    }
    size_t int_digits = 0u;
    while (!at_end() && base[pos] >= '0' && base[pos] <= '9') {
      pos++;
      int_digits++;
    }
    if (int_digits == 0u) {
      return false;
    }
    int is_int = 1;
    if (!at_end() && base[pos] == '.') {
      is_int = 0;
      pos++;
      size_t frac = 0u;
      while (!at_end() && base[pos] >= '0' && base[pos] <= '9') {
        pos++;
        frac++;
      }
      if (frac == 0u) {
        return false;
      }
    }
    if (!at_end() && (base[pos] == 'e' || base[pos] == 'E')) {
      is_int = 0;
      pos++;
      if (!at_end() && (base[pos] == '+' || base[pos] == '-')) {
        pos++;
      }
      size_t expd = 0u;
      while (!at_end() && base[pos] >= '0' && base[pos] <= '9') {
        pos++;
        expd++;
      }
      if (expd == 0u) {
        return false;
      }
    }
    const size_t n = pos - start;
    char* tmp = static_cast<char*>(std::malloc(n + 1u));
    if (!tmp) {
      return false;
    }
    std::memcpy(tmp, base + start, n);
    tmp[n] = '\0';
    const double v = std::strtod(tmp, nullptr);
    std::free(tmp);
    if (!std::isfinite(v)) {
      return false;
    }
    *out_d     = v;
    *out_is_int = is_int;
    return true;
  }

  /* Skips any JSON value (depth-bounded). Returns bool ok. */
  bool skip_value(uint32_t depth) {
    if (depth > 32u) {
      return false;
    }
    skip_ws();
    if (at_end()) {
      return false;
    }
    const char c = base[pos];
    if (c == '"') {
      char* s = nullptr;
      const fs_status_t rc = read_string(&s);
      if (rc != FS_OK) {
        return false;
      }
      std::free(s);
      return true;
    }
    if (c == '{') {
      pos++;
      skip_ws();
      if (!at_end() && base[pos] == '}') {
        pos++;
        return true;
      }
      while (true) {
        char* key = nullptr;
        if (read_string(&key) != FS_OK) {
          return false;
        }
        std::free(key);
        if (!expect(':') || !skip_value(depth + 1u)) {
          return false;
        }
        skip_ws();
        if (!at_end() && base[pos] == ',') {
          pos++;
          continue;
        }
        return expect('}');
      }
    }
    if (c == '[') {
      pos++;
      skip_ws();
      if (!at_end() && base[pos] == ']') {
        pos++;
        return true;
      }
      while (true) {
        if (!skip_value(depth + 1u)) {
          return false;
        }
        skip_ws();
        if (!at_end() && base[pos] == ',') {
          pos++;
          continue;
        }
        return expect(']');
      }
    }
    if (c == 't') {
      return expect_literal("true");
    }
    if (c == 'f') {
      return expect_literal("false");
    }
    if (c == 'n') {
      return expect_literal("null");
    }
    double d = 0.0;
    int is_int = 0;
    return read_number(&d, &is_int);
  }
};

char* dup_cstr(const char* s, size_t n) {
  char* out = static_cast<char*>(std::malloc(n + 1u));
  if (!out) {
    return nullptr;
  }
  std::memcpy(out, s, n);
  out[n] = '\0';
  return out;
}

fs_status_t read_content_string(JsonCursor* cur, char** out) {
  /* content: JSON string OR array of text parts joined with '\n'. */
  cur->skip_ws();
  if (cur->at_end()) {
    return FS_ERR_INVALID_ARG;
  }
  if (cur->peek() == '"') {
    return cur->read_string(out);
  }
  if (cur->peek() != '[') {
    return FS_ERR_INVALID_ARG;
  }
  cur->pos++; /* '[' */
  std::vector<char> joined;
  cur->skip_ws();
  if (!cur->at_end() && cur->peek() == ']') {
    cur->pos++;
    joined.push_back('\0');
    joined.shrink_to_fit();
    *out = static_cast<char*>(std::malloc(joined.size()));
    if (!*out) {
      return FS_ERR_NO_MEMORY;
    }
    std::memcpy(*out, joined.data(), joined.size());
    return FS_OK;
  }
  bool first = true;
  while (true) {
    if (!cur->expect('{')) {
      return FS_ERR_INVALID_ARG;
    }
    char* type = nullptr;
    char* text = nullptr;
    cur->skip_ws();
    if (!cur->at_end() && cur->peek() == '}') {
      cur->pos++;
    } else {
      while (true) {
        char* key = nullptr;
        if (cur->read_string(&key) != FS_OK) {
          std::free(type);
          std::free(text);
          return FS_ERR_INVALID_ARG;
        }
        const bool is_type = (std::strcmp(key, "type") == 0);
        const bool is_text = (std::strcmp(key, "text") == 0);
        std::free(key);
        if (!cur->expect(':')) {
          std::free(type);
          std::free(text);
          return FS_ERR_INVALID_ARG;
        }
        if (is_type || is_text) {
          char* val = nullptr;
          if (cur->read_string(&val) != FS_OK) {
            std::free(type);
            std::free(text);
            return FS_ERR_INVALID_ARG;
          }
          if (is_type) {
            std::free(type);
            type = val;
          } else {
            std::free(text);
            text = val;
          }
        } else {
          if (!cur->skip_value(1u)) {
            std::free(type);
            std::free(text);
            return FS_ERR_INVALID_ARG;
          }
        }
        cur->skip_ws();
        if (!cur->at_end() && cur->peek() == ',') {
          cur->pos++;
          continue;
        }
        break;
      }
      if (!cur->expect('}')) {
        std::free(type);
        std::free(text);
        return FS_ERR_INVALID_ARG;
      }
    }
    if (!type || std::strcmp(type, "text") != 0) {
      std::free(type);
      std::free(text);
      return FS_ERR_UNSUPPORTED; /* only text parts are supported */
    }
    if (!text) {
      std::free(type);
      return FS_ERR_INVALID_ARG; /* text part without text */
    }
    if (!first) {
      joined.push_back('\n');
    }
    first = false;
    joined.insert(joined.end(), text, text + std::strlen(text));
    std::free(type);
    std::free(text);
    if (joined.size() > PC_OAI_MAX_INPUT_BYTES) {
      return FS_ERR_OVERFLOW;
    }
    cur->skip_ws();
    if (!cur->at_end() && cur->peek() == ',') {
      cur->pos++;
      continue;
    }
    break;
  }
  if (!cur->expect(']')) {
    return FS_ERR_INVALID_ARG;
  }
  joined.push_back('\0');
  joined.shrink_to_fit();
  *out = static_cast<char*>(std::malloc(joined.size()));
  if (!*out) {
    return FS_ERR_NO_MEMORY;
  }
  std::memcpy(*out, joined.data(), joined.size());
  return FS_OK;
}

void json_escape_into(std::vector<char>* out, const char* s, size_t n) {
  out->push_back('"');
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    switch (c) {
      case '"': out->insert(out->end(), {'\\', '"'}); break;
      case '\\': out->insert(out->end(), {'\\', '\\'}); break;
      case '\b': out->insert(out->end(), {'\\', 'b'}); break;
      case '\f': out->insert(out->end(), {'\\', 'f'}); break;
      case '\n': out->insert(out->end(), {'\\', 'n'}); break;
      case '\r': out->insert(out->end(), {'\\', 'r'}); break;
      case '\t': out->insert(out->end(), {'\\', 't'}); break;
      default:
        if (c < 0x20u) {
          const char hexd[] = "0123456789abcdef";
          out->insert(out->end(), {'\\', 'u', '0', '0', hexd[c >> 4u], hexd[c & 0x0fu]});
        } else {
          out->push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out->push_back('"');
}

void json_append_u64(std::vector<char>* out, uint64_t v) {
  char tmp[32];
  int  n = 0;
  if (v == 0u) {
    tmp[n++] = '0';
  }
  char rev[32];
  int  rn = 0;
  while (v > 0u) {
    rev[rn++] = static_cast<char>('0' + (v % 10u));
    v /= 10u;
  }
  while (rn > 0) {
    tmp[n++] = rev[--rn];
  }
  tmp[n] = '\0';
  out->insert(out->end(), tmp, tmp + n);
}

void json_append_i64(std::vector<char>* out, int64_t v) {
  if (v < 0) {
    out->push_back('-');
    json_append_u64(out, static_cast<uint64_t>(-(v + 1)) + 1u);
  } else {
    json_append_u64(out, static_cast<uint64_t>(v));
  }
}

} /* namespace */

extern "C" {

void pc_oai_request_free(pc_oai_request_t* req) {
  if (!req) {
    return;
  }
  std::free(req->model);
  req->model = nullptr;
  for (uint32_t i = 0; i < req->n_messages; ++i) {
    std::free(req->messages[i].role);
    std::free(req->messages[i].content);
    req->messages[i].role    = nullptr;
    req->messages[i].content = nullptr;
  }
  req->n_messages = 0u;
}

fs_status_t pc_oai_parse_request(const char*        json,
                                 size_t             json_len,
                                 pc_oai_request_t*  out_req) {
  if (!json || !out_req || json_len == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (json_len > PC_OAI_MAX_INPUT_BYTES) {
    return FS_ERR_OVERFLOW;
  }
  std::memset(out_req, 0, sizeof(*out_req));
  out_req->max_tokens  = -1;
  out_req->temperature = -1.0;
  out_req->top_p       = -1.0;
  out_req->seed        = 0;
  out_req->stream      = 0;

  JsonCursor cur{json, json_len, 0u};
  fs_status_t rc = FS_ERR_INVALID_ARG;

  if (!cur.expect('{')) {
    goto done;
  }
  cur.skip_ws();
  if (!cur.at_end() && cur.peek() == '}') {
    cur.pos++;
  } else {
    while (true) {
      char* key = nullptr;
      if (cur.read_string(&key) != FS_OK) {
        goto done;
      }
      const bool is_model       = (std::strcmp(key, "model") == 0);
      const bool is_messages    = (std::strcmp(key, "messages") == 0);
      const bool is_max_tokens  = (std::strcmp(key, "max_tokens") == 0);
      const bool is_temperature = (std::strcmp(key, "temperature") == 0);
      const bool is_top_p       = (std::strcmp(key, "top_p") == 0);
      const bool is_seed        = (std::strcmp(key, "seed") == 0);
      const bool is_stream      = (std::strcmp(key, "stream") == 0);
      std::free(key);
      if (!cur.expect(':')) {
        goto done;
      }
      if (is_model) {
        char* val = nullptr;
        if (cur.read_string(&val) != FS_OK) {
          goto done;
        }
        std::free(out_req->model);
        out_req->model = val;
      } else if (is_messages) {
        if (!cur.expect('[')) {
          goto done;
        }
        cur.skip_ws();
        if (!cur.at_end() && cur.peek() == ']') {
          cur.pos++;
        } else {
          while (true) {
            if (out_req->n_messages >= PC_OAI_MAX_MESSAGES) {
              rc = FS_ERR_OVERFLOW;
              goto done;
            }
            pc_oai_message_t* msg = &out_req->messages[out_req->n_messages];
            if (!cur.expect('{')) {
              rc = FS_ERR_INVALID_ARG;
              goto done;
            }
            char* role    = nullptr;
            char* content = nullptr;
            cur.skip_ws();
            if (!cur.at_end() && cur.peek() == '}') {
              cur.pos++;
            } else {
              while (true) {
                char* mkey = nullptr;
                if (cur.read_string(&mkey) != FS_OK) {
                  std::free(role);
                  std::free(content);
                  rc = FS_ERR_INVALID_ARG;
                  goto done;
                }
                const bool is_role    = (std::strcmp(mkey, "role") == 0);
                const bool is_content = (std::strcmp(mkey, "content") == 0);
                std::free(mkey);
                if (!cur.expect(':')) {
                  std::free(role);
                  std::free(content);
                  rc = FS_ERR_INVALID_ARG;
                  goto done;
                }
                if (is_role) {
                  char* val = nullptr;
                  if (cur.read_string(&val) != FS_OK) {
                    std::free(role);
                    std::free(content);
                    rc = FS_ERR_INVALID_ARG;
                    goto done;
                  }
                  std::free(role);
                  role = val;
                } else if (is_content) {
                  char* val = nullptr;
                  const fs_status_t crc = read_content_string(&cur, &val);
                  if (crc != FS_OK) {
                    std::free(role);
                    std::free(content);
                    rc = crc;
                    goto done;
                  }
                  std::free(content);
                  content = val;
                } else {
                  if (!cur.skip_value(2u)) {
                    std::free(role);
                    std::free(content);
                    rc = FS_ERR_INVALID_ARG;
                    goto done;
                  }
                }
                cur.skip_ws();
                if (!cur.at_end() && cur.peek() == ',') {
                  cur.pos++;
                  continue;
                }
                break;
              }
              if (!cur.expect('}')) {
                std::free(role);
                std::free(content);
                goto done;
              }
            }
            if (!role || !content) {
              std::free(role);
              std::free(content);
              goto done; /* message requires role + content */
            }
            msg->role    = role;
            msg->content = content;
            out_req->n_messages++;
            cur.skip_ws();
            if (!cur.at_end() && cur.peek() == ',') {
              cur.pos++;
              continue;
            }
            break;
          }
        }
        if (!cur.expect(']')) {
          goto done;
        }
      } else if (is_max_tokens || is_seed || is_temperature || is_top_p) {
        double d = 0.0;
        int    is_int = 0;
        if (!cur.read_number(&d, &is_int)) {
          goto done;
        }
        if (is_temperature || is_top_p) {
          if (d < 0.0 || d > 2.0) {
            goto done; /* sampler params outside [0, 2] */
          }
          if (is_temperature) {
            out_req->temperature = d;
          } else {
            out_req->top_p = d;
          }
        } else {
          if (!is_int || d < -9.0e18 || d > 9.0e18) {
            goto done;
          }
          if (is_max_tokens) {
            if (d < 1.0) {
              goto done;
            }
            out_req->max_tokens = static_cast<int64_t>(d);
          } else {
            out_req->seed = static_cast<int64_t>(d);
          }
        }
      } else if (is_stream) {
        cur.skip_ws();
        if (cur.expect_literal("true")) {
          out_req->stream = 1;
          rc                = FS_ERR_UNSUPPORTED; /* non-streaming endpoint */
          goto done;
        }
        if (!cur.expect_literal("false")) {
          goto done;
        }
      } else {
        if (!cur.skip_value(1u)) {
          goto done;
        }
      }
      cur.skip_ws();
      if (!cur.at_end() && cur.peek() == ',') {
        cur.pos++;
        continue;
      }
      break;
    }
    if (!cur.expect('}')) {
      goto done;
    }
  }
  cur.skip_ws();
  if (!cur.at_end()) {
    goto done; /* trailing input */
  }
  if (out_req->n_messages == 0u) {
    goto done; /* messages required, non-empty */
  }
  if (!out_req->model) {
    out_req->model = dup_cstr(PC_OAI_DEFAULT_MODEL, std::strlen(PC_OAI_DEFAULT_MODEL));
    if (!out_req->model) {
      rc = FS_ERR_NO_MEMORY;
      goto done;
    }
  }
  rc = FS_OK;

done:
  if (rc != FS_OK) {
    pc_oai_request_free(out_req);
    std::memset(out_req, 0, sizeof(*out_req));
  }
  return rc;
}

uint32_t pc_oai_estimate_tokens(const char* text, size_t len) {
  if (!text || len == 0u) {
    return 0u;
  }
  /* Overflow-safe ceil(len/4), clamped to uint32 range. */
  const uint64_t est = static_cast<uint64_t>(len) / 4u +
                       ((static_cast<uint64_t>(len) % 4u) ? 1u : 0u);
  return (est > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(est);
}

fs_status_t pc_oai_format_response(const char*  model,
                                   const char*  id,
                                   int64_t      created_unix,
                                   const char*  content,
                                   const char*  finish_reason,
                                   uint32_t     prompt_tokens,
                                   uint32_t     completion_tokens,
                                   char**       out_json) {
  if (!id || !content || !finish_reason || !out_json) {
    return FS_ERR_INVALID_ARG;
  }
  *out_json = nullptr;
  const bool finish_ok =
      (std::strcmp(finish_reason, "stop") == 0 || std::strcmp(finish_reason, "length") == 0);
  if (!finish_ok) {
    return FS_ERR_INVALID_ARG;
  }
  const char* model_eff = model ? model : PC_OAI_DEFAULT_MODEL;

  std::vector<char> out;
  out.reserve(1024u);
  const char* pre = "{\"id\":";
  out.insert(out.end(), pre, pre + std::strlen(pre));
  json_escape_into(&out, id, std::strlen(id));
  const char* obj = ",\"object\":\"chat.completion\",\"created\":";
  out.insert(out.end(), obj, obj + std::strlen(obj));
  json_append_i64(&out, created_unix);
  const char* m = ",\"model\":";
  out.insert(out.end(), m, m + std::strlen(m));
  json_escape_into(&out, model_eff, std::strlen(model_eff));
  const char* ch =
      ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
  out.insert(out.end(), ch, ch + std::strlen(ch));
  json_escape_into(&out, content, std::strlen(content));
  const char* ch2 = "},\"finish_reason\":";
  out.insert(out.end(), ch2, ch2 + std::strlen(ch2));
  json_escape_into(&out, finish_reason, std::strlen(finish_reason));
  const char* us = "}],\"usage\":{\"prompt_tokens\":";
  out.insert(out.end(), us, us + std::strlen(us));
  json_append_u64(&out, prompt_tokens);
  const char* us2 = ",\"completion_tokens\":";
  out.insert(out.end(), us2, us2 + std::strlen(us2));
  json_append_u64(&out, completion_tokens);
  const char* us3 = ",\"total_tokens\":";
  out.insert(out.end(), us3, us3 + std::strlen(us3));
  json_append_u64(&out, static_cast<uint64_t>(prompt_tokens) +
                            static_cast<uint64_t>(completion_tokens));
  out.insert(out.end(), {'}', '}'});
  out.push_back('\0');

  char* s = static_cast<char*>(std::malloc(out.size()));
  if (!s) {
    return FS_ERR_NO_MEMORY;
  }
  std::memcpy(s, out.data(), out.size());
  *out_json = s;
  return FS_OK;
}

} /* extern "C" */
