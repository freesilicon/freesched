/*
 * fs_cell_router - Clean-Room Prefix-Affinity + KV-Pressure Cell Router
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched/fs_cell_router.h"
#include "fs_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

namespace {

static uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31u);
}

static uint64_t cell_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL +
         static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
}

static uint64_t monotonic_now_ms(void) {
  return cell_now_us() / 1000ULL;
}

static void copy_endpoint(char dst[FS_CELL_ENDPOINT_MAX], const char* src) {
  if (!dst) {
    return;
  }
  if (!src) {
    dst[0] = '\0';
    return;
  }
  size_t len = 0u;
  while (len < FS_CELL_ENDPOINT_MAX - 1u && src[len] != '\0') {
    ++len;
  }
  if (len > 0u) {
    std::memcpy(dst, src, len);
  }
  dst[len] = '\0';
}

struct ReplicaStamp {
  uint32_t node_id;
  uint64_t epoch_id;
  uint64_t last_seen_ms;
};

struct AffinityEntry {
  uint64_t                  block_hash;
  std::vector<ReplicaStamp> replicas;
};

struct SessionPrefixEntry {
  uint64_t              session_id;
  std::vector<uint64_t> block_hashes;
};

} /* namespace */

struct fs_cell_router {
  fs_cell_router_config_t config;
  mutable std::mutex      mu;
  std::vector<fs_cell_node_desc_t> nodes;
  std::list<AffinityEntry> lru_list;
  std::unordered_map<uint64_t, std::list<AffinityEntry>::iterator> prefix_index;
  std::list<SessionPrefixEntry> session_lru;
  std::unordered_map<uint64_t, std::list<SessionPrefixEntry>::iterator> session_index;
  uint32_t        rr_cursor;
  fs_cell_stats_t stats;
};

namespace {

static uint64_t compute_projected_kv_used(const fs_cell_node_desc_t& node,
                                          const fs_cell_request_t*   req,
                                          uint32_t                   matched_blocks,
                                          uint32_t                   block_tokens) {
  if (!req || req->estimated_kv_blocks == 0ULL) {
    return node.kv_used_blocks;
  }
  const uint64_t gen_blocks =
      (req->gen_tokens > 0u && block_tokens > 0u)
          ? ((static_cast<uint64_t>(req->gen_tokens) + static_cast<uint64_t>(block_tokens) - 1ULL) /
             static_cast<uint64_t>(block_tokens))
          : 0ULL;
  const uint64_t gen_est =
      (req->estimated_kv_blocks >= gen_blocks) ? gen_blocks : req->estimated_kv_blocks;
  const uint64_t prompt_est = req->estimated_kv_blocks - gen_est;

  uint64_t discounted_prompt = prompt_est;
  if (req->num_blocks > 0u && prompt_est > 0ULL) {
    const uint64_t denom_b = static_cast<uint64_t>(req->num_blocks);
    const uint64_t miss_b  = (req->num_blocks > matched_blocks)
                                 ? static_cast<uint64_t>(req->num_blocks - matched_blocks)
                                 : 0ULL;
    const uint64_t q       = prompt_est / denom_b;
    const uint64_t r       = prompt_est % denom_b;
    if (miss_b > 0ULL && q > UINT64_MAX / miss_b) {
      return UINT64_MAX;
    }
    const uint64_t term1 = q * miss_b;
    /* r < denom_b <= UINT32_MAX and miss_b <= UINT32_MAX, so r * miss_b + (denom_b - 1) cannot wrap. */
    const uint64_t term2 = (r * miss_b + (denom_b - 1ULL)) / denom_b;
    if (term1 > UINT64_MAX - term2) {
      return UINT64_MAX;
    }
    discounted_prompt = term1 + term2;
  }
  if (discounted_prompt > UINT64_MAX - gen_est) {
    return UINT64_MAX;
  }
  const uint64_t est_new = discounted_prompt + gen_est;
  if (node.kv_used_blocks > UINT64_MAX - est_new) {
    return UINT64_MAX;
  }
  return node.kv_used_blocks + est_new;
}

static float compute_kv_pressure_for_used(const fs_cell_node_desc_t& node,
                                          uint64_t                   used_blocks) {
  if (node.kv_capacity_blocks == 0ULL) {
    return 0.0f;
  }
  const double ratio = static_cast<double>(used_blocks) /
                       static_cast<double>(node.kv_capacity_blocks);
  if (ratio < 0.0) {
    return 0.0f;
  }
  if (ratio > 1.0) {
    return 1.0f;
  }
  return static_cast<float>(ratio);
}

static float compute_kv_pressure(const fs_cell_node_desc_t& node) {
  return compute_kv_pressure_for_used(node, node.kv_used_blocks);
}

static float compute_dmabuf_pressure(const fs_cell_node_desc_t& node,
                                     uint64_t default_budget_bytes) {
  const uint64_t budget = node.dmabuf_budget_bytes > 0ULL
                              ? node.dmabuf_budget_bytes
                              : default_budget_bytes;
  if (budget == 0ULL || node.active_dmabuf_bytes <= budget) {
    return 0.0f;
  }
  const double over = static_cast<double>(node.active_dmabuf_bytes - budget) /
                      static_cast<double>(budget);
  return static_cast<float>(std::min(over, 1.0));
}

static uint64_t expire_stamps_locked(fs_cell_router* router, uint64_t now_ms) {
  if (!router || router->config.affinity_ttl_ms == 0ULL) {
    return 0ULL;
  }
  const uint64_t ttl = router->config.affinity_ttl_ms;
  uint64_t expired   = 0ULL;

  for (auto it = router->lru_list.begin(); it != router->lru_list.end();) {
    auto& reps = it->replicas;
    const size_t before = reps.size();
    reps.erase(std::remove_if(reps.begin(), reps.end(),
                              [now_ms, ttl](const ReplicaStamp& s) {
                                return now_ms > s.last_seen_ms &&
                                       (now_ms - s.last_seen_ms) > ttl;
                              }),
               reps.end());
    expired += static_cast<uint64_t>(before - reps.size());
    if (reps.empty()) {
      router->prefix_index.erase(it->block_hash);
      it = router->lru_list.erase(it);
    } else {
      ++it;
    }
  }

  router->stats.ttl_expirations += expired;
  router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
  return expired;
}

static const fs_cell_node_desc_t* find_node_locked(const fs_cell_router* router,
                                                   uint32_t node_id,
                                                   size_t* out_idx) {
  for (size_t i = 0; i < router->nodes.size(); ++i) {
    if (router->nodes[i].node_id == node_id) {
      if (out_idx) {
        *out_idx = i;
      }
      return &router->nodes[i];
    }
  }
  return nullptr;
}

static fs_cell_node_desc_t* find_node_mut_locked(fs_cell_router* router, uint32_t node_id) {
  for (size_t i = 0; i < router->nodes.size(); ++i) {
    if (router->nodes[i].node_id == node_id) {
      return &router->nodes[i];
    }
  }
  return nullptr;
}

} /* namespace */

extern "C" {

fs_cell_router_config_t fs_cell_router_config_default(void) {
  fs_cell_router_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size              = sizeof(cfg);
  cfg.policy                   = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.block_tokens             = 16u;
  cfg.max_affinity_entries     = 4096u;
  cfg.affinity_ttl_ms          = 300000ULL;
  cfg.kv_soft_watermark        = 0.75f;
  cfg.kv_hard_watermark        = 0.90f;
  cfg.kv_pressure_weight       = 2.0f;
  cfg.queue_depth_weight       = 0.04f;
  cfg.max_inflight_per_node    = 0u;
  cfg.allow_role_fallback      = 1;
  cfg.dmabuf_working_set_bytes = FS_CELL_DEFAULT_DMABUF_BUDGET_BYTES;
  return cfg;
}

uint64_t fs_cell_hash_bytes(const void* data, size_t len, uint64_t seed) {
  uint64_t h = 14695981039346656037ULL ^ splitmix64(seed);
  if (data && len > 0u) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      h ^= static_cast<uint64_t>(bytes[i]);
      h *= 1099511628211ULL;
    }
  }
  return splitmix64(h);
}

fs_status_t fs_cell_hash_tokens(const uint32_t* tokens,
                                size_t          num_tokens,
                                uint32_t        block_tokens,
                                uint64_t*       out_hashes,
                                size_t          max_hashes,
                                size_t*         out_num_hashes) {
  if (!out_num_hashes || block_tokens == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (num_tokens > 0u && !tokens) {
    return FS_ERR_INVALID_ARG;
  }

  const size_t full_blocks = num_tokens / static_cast<size_t>(block_tokens);
  *out_num_hashes          = full_blocks;
  if (!out_hashes || max_hashes == 0u) {
    return FS_OK;
  }
  if (max_hashes < full_blocks) {
    return FS_ERR_OVERFLOW;
  }

  uint64_t chain = 0x517CC1B727220A95ULL;
  for (size_t b = 0; b < full_blocks; ++b) {
    const uint32_t* blk = tokens + b * static_cast<size_t>(block_tokens);
    chain               = fs_cell_hash_bytes(blk,
                                             static_cast<size_t>(block_tokens) * sizeof(uint32_t),
                                             chain ^ static_cast<uint64_t>(b));
    out_hashes[b]       = chain;
  }
  return FS_OK;
}

fs_status_t fs_cell_hash_prompt_bytes(const void* data,
                                      size_t      byte_len,
                                      size_t      block_bytes,
                                      uint64_t*   out_hashes,
                                      size_t      max_hashes,
                                      size_t*     out_num_hashes) {
  if (!out_num_hashes || block_bytes == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (byte_len > 0u && !data) {
    return FS_ERR_INVALID_ARG;
  }

  const size_t full_blocks = byte_len / block_bytes;
  *out_num_hashes          = full_blocks;
  if (!out_hashes || max_hashes == 0u) {
    return FS_OK;
  }
  if (max_hashes < full_blocks) {
    return FS_ERR_OVERFLOW;
  }

  const auto* bytes = static_cast<const uint8_t*>(data);
  uint64_t    chain = 0xA5A55A5A12345678ULL;
  for (size_t b = 0; b < full_blocks; ++b) {
    chain         = fs_cell_hash_bytes(bytes + b * block_bytes, block_bytes,
                                       chain ^ static_cast<uint64_t>(b));
    out_hashes[b] = chain;
  }
  return FS_OK;
}

fs_status_t fs_cell_router_create(const fs_cell_router_config_t* cfg,
                                  fs_cell_router_t**             out_router) {
  if (!out_router) {
    return FS_ERR_INVALID_ARG;
  }
  *out_router = nullptr;

  fs_cell_router_config_t resolved = cfg ? *cfg : fs_cell_router_config_default();
  if (resolved.struct_size != 0u && resolved.struct_size != sizeof(fs_cell_router_config_t)) {
    return FS_ERR_INVALID_ARG;
  }
  if (resolved.policy != FS_CELL_POLICY_ROUND_ROBIN &&
      resolved.policy != FS_CELL_POLICY_PREFIX_AFFINITY &&
      resolved.policy != FS_CELL_POLICY_DISAGGREGATED) {
    return FS_ERR_INVALID_ARG;
  }
  if (resolved.block_tokens == 0u) {
    resolved.block_tokens = 16u;
  }
  if (resolved.max_affinity_entries == 0u) {
    resolved.max_affinity_entries = 4096u;
  }
  if (!std::isfinite(resolved.kv_soft_watermark) ||
      !std::isfinite(resolved.kv_hard_watermark) ||
      !std::isfinite(resolved.kv_pressure_weight) ||
      !std::isfinite(resolved.queue_depth_weight) ||
      resolved.kv_soft_watermark < 0.0f || resolved.kv_hard_watermark > 1.0f ||
      resolved.kv_soft_watermark > resolved.kv_hard_watermark) {
    return FS_ERR_INVALID_ARG;
  }
  if (resolved.dmabuf_working_set_bytes == 0ULL) {
    resolved.dmabuf_working_set_bytes = FS_CELL_DEFAULT_DMABUF_BUDGET_BYTES;
  }

  auto* router = new (std::nothrow) fs_cell_router();
  if (!router) {
    return FS_ERR_NO_MEMORY;
  }
  router->config    = resolved;
  router->rr_cursor = 0u;
  std::memset(&router->stats, 0, sizeof(router->stats));

  *out_router = router;
  return FS_OK;
}

void fs_cell_router_destroy(fs_cell_router_t* router) {
  delete router;
}

fs_status_t fs_cell_router_upsert_node(fs_cell_router_t*          router,
                                       const fs_cell_node_desc_t* node) {
  if (!router || !node || node->node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }
  if (node->role != FS_CELL_ROLE_HYBRID &&
      node->role != FS_CELL_ROLE_PREFILL &&
      node->role != FS_CELL_ROLE_DECODE) {
    return FS_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(router->mu);
  fs_cell_node_desc_t clean = *node;
  clean.healthy             = clean.healthy ? 1 : 0;
  copy_endpoint(clean.endpoint_url, node->endpoint_url);

  fs_cell_node_desc_t* existing = find_node_mut_locked(router, node->node_id);
  if (existing) {
    const uint64_t prev_epoch = existing->epoch_id;
    if (clean.epoch_id == 0ULL) {
      clean.epoch_id = prev_epoch;
    } else if (clean.epoch_id < prev_epoch) {
      return FS_ERR_OWNERSHIP;
    }
    *existing = clean;
    if (clean.epoch_id != prev_epoch) {
      /* Epoch fenced: purge stale stamps from prior epoch */
      for (auto it = router->lru_list.begin(); it != router->lru_list.end();) {
        auto& reps = it->replicas;
        reps.erase(std::remove_if(reps.begin(), reps.end(),
                                  [clean](const ReplicaStamp& s) {
                                    return s.node_id == clean.node_id && s.epoch_id != clean.epoch_id;
                                  }),
                   reps.end());
        if (reps.empty()) {
          router->prefix_index.erase(it->block_hash);
          it = router->lru_list.erase(it);
        } else {
          ++it;
        }
      }
      router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
    }
  } else {
    if (clean.epoch_id == 0ULL) {
      clean.epoch_id = 1ULL;
    }
    router->nodes.push_back(clean);
  }
  return FS_OK;
}

fs_status_t fs_cell_router_update_node_telemetry(fs_cell_router_t* router,
                                                 uint32_t          node_id,
                                                 uint64_t          expected_epoch_id,
                                                 uint64_t          kv_used_blocks,
                                                 uint32_t          inflight_requests,
                                                 int               healthy) {
  if (!router || node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }

  std::lock_guard<std::mutex> lock(router->mu);
  fs_cell_node_desc_t* node = find_node_mut_locked(router, node_id);
  if (!node) {
    return FS_ERR_NOT_FOUND;
  }
  if (expected_epoch_id == 0ULL || expected_epoch_id != node->epoch_id) {
    return FS_ERR_OWNERSHIP;
  }
  node->kv_used_blocks    = kv_used_blocks;
  node->inflight_requests = inflight_requests;
  node->healthy           = healthy ? 1 : 0;
  return FS_OK;
}

fs_status_t fs_cell_router_get_node(const fs_cell_router_t* router,
                                    uint32_t                node_id,
                                    fs_cell_node_desc_t*    out_node) {
  if (!router || !out_node || node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  const fs_cell_node_desc_t* node = find_node_locked(router, node_id, nullptr);
  if (!node) {
    return FS_ERR_NOT_FOUND;
  }
  *out_node = *node;
  return FS_OK;
}

fs_status_t fs_cell_router_record_warm_blocks(fs_cell_router_t* router,
                                              uint32_t          node_id,
                                              uint64_t          expected_epoch_id,
                                              const uint64_t*   block_hashes,
                                              uint32_t          num_blocks,
                                              uint64_t          now_ms) {
  if (!router || node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }
  if (num_blocks > 0u && !block_hashes) {
    return FS_ERR_INVALID_ARG;
  }

  const uint64_t ts = now_ms > 0ULL ? now_ms : monotonic_now_ms();
  std::lock_guard<std::mutex> lock(router->mu);
  const fs_cell_node_desc_t* node = find_node_locked(router, node_id, nullptr);
  if (!node) {
    return FS_ERR_NOT_FOUND;
  }
  if (expected_epoch_id == 0ULL || expected_epoch_id != node->epoch_id) {
    return FS_ERR_OWNERSHIP;
  }
  const uint64_t cur_epoch = node->epoch_id;

  for (uint32_t i = 0; i < num_blocks; ++i) {
    const uint64_t h  = block_hashes[i];
    auto           it = router->prefix_index.find(h);
    if (it != router->prefix_index.end()) {
      router->lru_list.splice(router->lru_list.begin(), router->lru_list, it->second);
      auto& reps  = it->second->replicas;
      bool  found = false;
      for (auto& r : reps) {
        if (r.node_id == node_id) {
          r.epoch_id     = cur_epoch;
          r.last_seen_ms = ts;
          found          = true;
          break;
        }
      }
      if (!found) {
        reps.push_back(ReplicaStamp{node_id, cur_epoch, ts});
      }
    } else {
      if (router->lru_list.size() >= router->config.max_affinity_entries) {
        const uint64_t evict_h = router->lru_list.back().block_hash;
        router->prefix_index.erase(evict_h);
        router->lru_list.pop_back();
      }
      AffinityEntry entry;
      entry.block_hash = h;
      entry.replicas.push_back(ReplicaStamp{node_id, cur_epoch, ts});
      router->lru_list.push_front(entry);
      router->prefix_index[h] = router->lru_list.begin();
    }
  }
  router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
  return FS_OK;
}

fs_status_t fs_cell_router_evict_node_blocks(fs_cell_router_t* router,
                                             uint32_t          node_id,
                                             uint64_t          expected_epoch_id,
                                             const uint64_t*   block_hashes,
                                             uint32_t          num_blocks) {
  if (!router || node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }
  if (num_blocks > 0u && !block_hashes) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  const fs_cell_node_desc_t* node = find_node_locked(router, node_id, nullptr);
  if (!node) {
    return FS_ERR_NOT_FOUND;
  }
  if (expected_epoch_id == 0ULL || expected_epoch_id != node->epoch_id) {
    return FS_ERR_OWNERSHIP;
  }
  for (uint32_t i = 0u; i < num_blocks; ++i) {
    auto it = router->prefix_index.find(block_hashes[i]);
    if (it == router->prefix_index.end()) {
      continue;
    }
    auto& reps = it->second->replicas;
    reps.erase(std::remove_if(reps.begin(), reps.end(),
                              [node_id](const ReplicaStamp& s) { return s.node_id == node_id; }),
               reps.end());
    if (reps.empty()) {
      router->lru_list.erase(it->second);
      router->prefix_index.erase(it);
    }
  }
  router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
  return FS_OK;
}

fs_status_t fs_cell_router_clear_node_prefixes(fs_cell_router_t* router, uint32_t node_id) {
  if (!router || node_id == FS_CELL_NODE_NONE) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  for (auto it = router->lru_list.begin(); it != router->lru_list.end();) {
    auto& reps = it->replicas;
    reps.erase(std::remove_if(reps.begin(), reps.end(),
                              [node_id](const ReplicaStamp& s) { return s.node_id == node_id; }),
               reps.end());
    if (reps.empty()) {
      router->prefix_index.erase(it->block_hash);
      it = router->lru_list.erase(it);
    } else {
      ++it;
    }
  }
  router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
  return FS_OK;
}

fs_status_t fs_cell_router_advance_node_epoch(fs_cell_router_t* router,
                                              uint32_t          node_id,
                                              uint64_t          new_epoch_id) {
  if (!router || node_id == FS_CELL_NODE_NONE || new_epoch_id == 0ULL) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  fs_cell_node_desc_t* node = find_node_mut_locked(router, node_id);
  if (!node) {
    return FS_ERR_NOT_FOUND;
  }
  if (new_epoch_id <= node->epoch_id) {
    return FS_ERR_OWNERSHIP;
  }
  node->epoch_id = new_epoch_id;
  for (auto it = router->lru_list.begin(); it != router->lru_list.end();) {
    auto& reps = it->replicas;
    reps.erase(std::remove_if(reps.begin(), reps.end(),
                              [node_id, new_epoch_id](const ReplicaStamp& s) {
                                return s.node_id == node_id && s.epoch_id != new_epoch_id;
                              }),
               reps.end());
    if (reps.empty()) {
      router->prefix_index.erase(it->block_hash);
      it = router->lru_list.erase(it);
    } else {
      ++it;
    }
  }
  router->stats.affinity_entries = static_cast<uint64_t>(router->lru_list.size());
  return FS_OK;
}

fs_status_t fs_cell_router_expire_ttl(fs_cell_router_t* router,
                                      uint64_t          now_ms,
                                      uint64_t*         out_expired_count) {
  if (!router) {
    return FS_ERR_INVALID_ARG;
  }
  const uint64_t ts = now_ms > 0ULL ? now_ms : monotonic_now_ms();
  std::lock_guard<std::mutex> lock(router->mu);
  const uint64_t expired = expire_stamps_locked(router, ts);
  if (out_expired_count) {
    *out_expired_count = expired;
  }
  return FS_OK;
}

fs_status_t fs_cell_router_select(fs_cell_router_t*        router,
                                  const fs_cell_request_t* req,
                                  fs_cell_decision_t*      out_decision) {
  if (!router || !req || !out_decision) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->num_blocks > 0u && !req->block_hashes) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->phase != FS_CELL_PHASE_AUTO &&
      req->phase != FS_CELL_PHASE_PREFILL &&
      req->phase != FS_CELL_PHASE_DECODE) {
    return FS_ERR_INVALID_ARG;
  }

  const uint64_t start_us = cell_now_us();
  const uint64_t ts       = req->now_ms > 0ULL ? req->now_ms : monotonic_now_ms();

  std::lock_guard<std::mutex> lock(router->mu);
  expire_stamps_locked(router, ts);

  /* Validate named prefill source node & epoch before routing disaggregated decode. */
  uint64_t validated_source_epoch = req->preferred_epoch_id;
  if (router->config.policy == FS_CELL_POLICY_DISAGGREGATED &&
      req->phase == FS_CELL_PHASE_DECODE &&
      req->preferred_node_id != FS_CELL_NODE_NONE) {
    const fs_cell_node_desc_t* src_node = find_node_mut_locked(router, req->preferred_node_id);
    if (!src_node || !src_node->healthy) {
      return FS_ERR_OWNERSHIP;
    }
    const uint64_t src_epoch = src_node->epoch_id;
    if (req->preferred_epoch_id != 0ULL && src_epoch != req->preferred_epoch_id) {
      return FS_ERR_OWNERSHIP;
    }
    validated_source_epoch = src_epoch;
  }

  std::vector<size_t> eligible_indices;
  eligible_indices.reserve(router->nodes.size());

  int role_pinned_pool = 0;
  int degraded_role    = 0;

  if (router->config.policy == FS_CELL_POLICY_DISAGGREGATED &&
      req->phase != FS_CELL_PHASE_AUTO) {
    const fs_cell_role_t wanted_role =
        (req->phase == FS_CELL_PHASE_PREFILL) ? FS_CELL_ROLE_PREFILL : FS_CELL_ROLE_DECODE;
    for (size_t i = 0; i < router->nodes.size(); ++i) {
      if (router->nodes[i].healthy && router->nodes[i].role == wanted_role) {
        eligible_indices.push_back(i);
      }
    }
    if (!eligible_indices.empty()) {
      role_pinned_pool = 1;
    } else if (router->config.allow_role_fallback) {
      /* Fallback to HYBRID first, then any healthy node */
      for (size_t i = 0; i < router->nodes.size(); ++i) {
        if (router->nodes[i].healthy && router->nodes[i].role == FS_CELL_ROLE_HYBRID) {
          eligible_indices.push_back(i);
        }
      }
      if (eligible_indices.empty()) {
        for (size_t i = 0; i < router->nodes.size(); ++i) {
          if (router->nodes[i].healthy) {
            eligible_indices.push_back(i);
          }
        }
      }
      if (!eligible_indices.empty()) {
        degraded_role = 1;
      }
    }
  } else {
    for (size_t i = 0; i < router->nodes.size(); ++i) {
      if (router->nodes[i].healthy) {
        eligible_indices.push_back(i);
      }
    }
  }

  if (eligible_indices.empty()) {
    return FS_ERR_NO_BACKEND;
  }

  /* Compute longest contiguous prefix match starting from block 0 for every eligible node. */
  std::vector<uint32_t> matched_per_eligible(eligible_indices.size(), 0u);
  uint32_t              max_matched_any_eligible = 0u;
  if (req->num_blocks > 0u) {
    std::vector<uint8_t> still_contiguous(eligible_indices.size(), 1u);
    for (uint32_t b = 0u; b < req->num_blocks; ++b) {
      const uint64_t h       = req->block_hashes[b];
      auto           it      = router->prefix_index.find(h);
      bool           any_hit = false;
      for (size_t ei = 0; ei < eligible_indices.size(); ++ei) {
        if (!still_contiguous[ei]) {
          continue;
        }
        bool hit = false;
        if (it != router->prefix_index.end()) {
          const auto&    node = router->nodes[eligible_indices[ei]];
          const uint32_t nid  = node.node_id;
          for (const auto& stamp : it->second->replicas) {
            if (stamp.node_id == nid && stamp.epoch_id == node.epoch_id) {
              hit = true;
              break;
            }
          }
        }
        if (hit) {
          matched_per_eligible[ei] = b + 1u;
          if (b + 1u > max_matched_any_eligible) {
            max_matched_any_eligible = b + 1u;
          }
          any_hit = true;
        } else {
          still_contiguous[ei] = 0u;
        }
      }
      if (!any_hit) {
        break;
      }
    }
  }

  /* Prefix-break attribution against prior session prefix history (read-only until admitted) */
  uint32_t prior_session_blocks    = 0u;
  bool     client_mutated          = false;
  uint32_t divergence_block_idx    = FS_CELL_NODE_NONE;
  uint32_t divergence_token_offset = FS_CELL_NODE_NONE;
  uint32_t invalidated_blocks      = 0u;
  auto     session_it              = router->session_index.end();

  if (req->session_id != 0ULL && req->num_blocks > 0u) {
    session_it = router->session_index.find(req->session_id);
    if (session_it != router->session_index.end()) {
      const auto& prev     = session_it->second->block_hashes;
      prior_session_blocks = static_cast<uint32_t>(prev.size());
      const uint32_t cmp_n = std::min(prior_session_blocks, req->num_blocks);
      for (uint32_t b = 0u; b < cmp_n; ++b) {
        if (req->block_hashes[b] != prev[b]) {
          client_mutated          = true;
          divergence_block_idx    = b;
          divergence_token_offset = b * router->config.block_tokens;
          invalidated_blocks      = prior_session_blocks - b;
          break;
        }
      }
      if (!client_mutated && req->num_blocks < prior_session_blocks) {
        client_mutated          = true;
        divergence_block_idx    = req->num_blocks;
        divergence_token_offset = req->num_blocks * router->config.block_tokens;
        invalidated_blocks      = prior_session_blocks - req->num_blocks;
      }
    }
  }

  size_t           chosen_ei    = 0u;
  fs_cell_reason_t reason       = FS_CELL_REASON_ROUND_ROBIN;
  int              spilled_over = 0;

  /* Hard admission filter across all policies: projected KV must fit capacity and inflight < cap. */
  std::vector<size_t> admissible_eis;
  std::vector<size_t> cool_eis;
  std::vector<uint8_t> is_admissible(eligible_indices.size(), 0u);
  admissible_eis.reserve(eligible_indices.size());
  cool_eis.reserve(eligible_indices.size());
  bool any_queue_ok = false;
  bool any_cap_ok   = false;
  for (size_t ei = 0; ei < eligible_indices.size(); ++ei) {
    const auto&    node      = router->nodes[eligible_indices[ei]];
    const uint64_t proj_used = compute_projected_kv_used(
        node, req, matched_per_eligible[ei], router->config.block_tokens);
    const bool     cap_ok    = (node.kv_capacity_blocks == 0ULL) ||
                            (proj_used <= node.kv_capacity_blocks);
    const bool     q_ok      = (router->config.max_inflight_per_node == 0u) ||
                            (node.inflight_requests < router->config.max_inflight_per_node);
    if (q_ok) any_queue_ok = true;
    if (cap_ok) any_cap_ok = true;
    if (cap_ok && q_ok) {
      is_admissible[ei] = 1u;
      admissible_eis.push_back(ei);
      const float proj_press = compute_kv_pressure_for_used(node, proj_used);
      if (proj_press < router->config.kv_hard_watermark) {
        cool_eis.push_back(ei);
      }
    }
  }

  if (admissible_eis.empty()) {
    return any_queue_ok ? FS_ERR_NO_MEMORY : (any_cap_ok ? FS_ERR_BUSY : FS_ERR_BUSY);
  }

  if (router->config.policy == FS_CELL_POLICY_ROUND_ROBIN) {
    const size_t start = router->rr_cursor % eligible_indices.size();
    for (size_t k = 0u; k < eligible_indices.size(); ++k) {
      const size_t cand = (start + k) % eligible_indices.size();
      if (is_admissible[cand]) {
        chosen_ei         = cand;
        router->rr_cursor = static_cast<uint32_t>((cand + 1u) % eligible_indices.size());
        break;
      }
    }
    reason = FS_CELL_REASON_ROUND_ROBIN;
  } else {
    /* Identify top-affinity replica (longest match, tie-broken by projected pressure). */
    size_t   best_aff_ei     = admissible_eis[0];
    uint32_t best_aff_blocks = 0u;
    float    best_aff_press  = 2.0f;
    for (size_t ei = 0; ei < eligible_indices.size(); ++ei) {
      const auto&    node      = router->nodes[eligible_indices[ei]];
      const uint64_t proj_used = compute_projected_kv_used(
          node, req, matched_per_eligible[ei], router->config.block_tokens);
      const float    press     = compute_kv_pressure_for_used(node, proj_used);
      if (matched_per_eligible[ei] > best_aff_blocks ||
          (matched_per_eligible[ei] == best_aff_blocks && press < best_aff_press)) {
        best_aff_ei     = ei;
        best_aff_blocks = matched_per_eligible[ei];
        best_aff_press  = press;
      }
    }

    if (cool_eis.empty()) {
      /* All admissible nodes are between hard watermark and 100% capacity: pick lowest projected pressure. */
      chosen_ei             = admissible_eis[0];
      float    min_press    = 2.0f;
      uint32_t min_inflight = UINT32_MAX;
      bool     has_min      = false;
      for (size_t ei : admissible_eis) {
        const auto&    node      = router->nodes[eligible_indices[ei]];
        const uint64_t proj_used = compute_projected_kv_used(
            node, req, matched_per_eligible[ei], router->config.block_tokens);
        const float    press     = compute_kv_pressure_for_used(node, proj_used);
        if (!has_min || press < min_press ||
            (press == min_press && node.inflight_requests < min_inflight)) {
          has_min      = true;
          min_press    = press;
          min_inflight = node.inflight_requests;
          chosen_ei    = ei;
        }
      }
      spilled_over = 1;
      reason       = FS_CELL_REASON_KV_SPILLOVER;
    } else {
      chosen_ei         = cool_eis[0];
      double best_score = -std::numeric_limits<double>::infinity();
      bool   has_best   = false;
      const double denom = std::max(
          static_cast<double>(router->config.kv_hard_watermark - router->config.kv_soft_watermark),
          0.01);
      const double total_b = static_cast<double>(req->num_blocks > 0u ? req->num_blocks : 1u);

      for (size_t ei : cool_eis) {
        const auto&    node      = router->nodes[eligible_indices[ei]];
        const uint64_t proj_used = compute_projected_kv_used(
            node, req, matched_per_eligible[ei], router->config.block_tokens);
        const double   press     = static_cast<double>(compute_kv_pressure_for_used(node, proj_used));
        const double   dmabuf_p   = static_cast<double>(
            compute_dmabuf_pressure(node, router->config.dmabuf_working_set_bytes));
        const double   cache_gain = static_cast<double>(matched_per_eligible[ei]) / total_b;

        double pressure_pen = 0.10 * press;
        if (press > static_cast<double>(router->config.kv_soft_watermark)) {
          const double excess =
              (press - static_cast<double>(router->config.kv_soft_watermark)) / denom;
          pressure_pen += static_cast<double>(router->config.kv_pressure_weight) * excess * excess;
        }
        if (dmabuf_p > 0.0) {
          pressure_pen += 0.50 * dmabuf_p;
        }
        const double queue_pen =
            static_cast<double>(router->config.queue_depth_weight) *
            static_cast<double>(node.inflight_requests);

        const double score = cache_gain - pressure_pen - queue_pen;
        if (!has_best || score > best_score) {
          has_best   = true;
          best_score = score;
          chosen_ei  = ei;
        }
      }

      if (best_aff_blocks > 0u && chosen_ei != best_aff_ei) {
        spilled_over = 1;
        reason       = FS_CELL_REASON_KV_SPILLOVER;
      } else if (matched_per_eligible[chosen_ei] > 0u) {
        reason = FS_CELL_REASON_PREFIX_HIT;
      } else if (role_pinned_pool) {
        reason = FS_CELL_REASON_ROLE_PINNED;
      } else {
        reason = FS_CELL_REASON_PREFIX_MISS_LEAST_LOADED;
      }
    }

    if (degraded_role) {
      reason = FS_CELL_REASON_DEGRADED_FALLBACK;
    }
  }

  const fs_cell_node_desc_t& chosen_node = router->nodes[eligible_indices[chosen_ei]];
  const uint32_t             matched     = matched_per_eligible[chosen_ei];

  /* Hard admission succeeded: commit session prefix history update now. */
  if (req->session_id != 0ULL && req->num_blocks > 0u) {
    if (session_it != router->session_index.end()) {
      router->session_lru.splice(router->session_lru.begin(), router->session_lru, session_it->second);
      if (req->phase != FS_CELL_PHASE_DECODE) {
        session_it->second->block_hashes.assign(req->block_hashes,
                                                req->block_hashes + req->num_blocks);
      }
    } else {
      if (router->session_lru.size() >= 2048u) {
        router->session_index.erase(router->session_lru.back().session_id);
        router->session_lru.pop_back();
      }
      SessionPrefixEntry se;
      se.session_id = req->session_id;
      se.block_hashes.assign(req->block_hashes, req->block_hashes + req->num_blocks);
      router->session_lru.push_front(std::move(se));
      router->session_index[req->session_id] = router->session_lru.begin();
    }
  }

  fs_cell_miss_class_t miss_class = FS_CELL_MISS_NONE;
  if (router->config.policy == FS_CELL_POLICY_DISAGGREGATED &&
      req->phase == FS_CELL_PHASE_DECODE) {
    /* Decode phase receives KV from prefill; only decode KV spillover counts as a miss. */
    if (spilled_over) {
      miss_class = FS_CELL_MISS_SERVER_EVICTION_OR_SPILL;
    }
  } else if (client_mutated) {
    miss_class = FS_CELL_MISS_CLIENT_PREFIX_MUTATION;
  } else if (spilled_over ||
             (prior_session_blocks > 0u && matched < prior_session_blocks &&
              max_matched_any_eligible < prior_session_blocks)) {
    miss_class = FS_CELL_MISS_SERVER_EVICTION_OR_SPILL;
  } else if (matched < max_matched_any_eligible) {
    miss_class = FS_CELL_MISS_SERVER_ROUTING;
  } else if (req->num_blocks > 0u && matched == 0u && prior_session_blocks == 0u) {
    miss_class = FS_CELL_MISS_COLD;
  } else if (req->prompt_tokens > 0u &&
             (req->prompt_tokens % router->config.block_tokens) != 0u &&
             matched == req->num_blocks) {
    miss_class = FS_CELL_MISS_SERVER_ALIGNMENT;
  }

  std::memset(out_decision, 0, sizeof(*out_decision));
  out_decision->selected_node_id          = chosen_node.node_id;
  out_decision->selected_epoch_id         = chosen_node.epoch_id;
  out_decision->prefill_node_id           = req->preferred_node_id;
  out_decision->prefill_epoch_id          = validated_source_epoch;
  out_decision->reason                    = reason;
  out_decision->miss_class                = miss_class;
  out_decision->matched_blocks            = matched;
  out_decision->total_blocks              = req->num_blocks;
  out_decision->divergence_block_idx      = divergence_block_idx;
  out_decision->divergence_token_offset   = divergence_token_offset;
  out_decision->client_invalidated_blocks = invalidated_blocks;
  out_decision->prefix_hit_ratio          = req->num_blocks > 0u
                                                ? static_cast<float>(matched) /
                                                      static_cast<float>(req->num_blocks)
                                                : 0.0f;
  out_decision->selected_kv_pressure      = compute_kv_pressure(chosen_node);
  out_decision->spilled_over              = spilled_over;
  out_decision->role_pinned               = role_pinned_pool;

  if (router->config.policy == FS_CELL_POLICY_DISAGGREGATED) {
    if (req->phase == FS_CELL_PHASE_PREFILL) {
      out_decision->prefill_node_id      = chosen_node.node_id;
      out_decision->prefill_epoch_id     = chosen_node.epoch_id;
      out_decision->kv_transfer_required = 0;
    } else if (req->phase == FS_CELL_PHASE_DECODE &&
               req->preferred_node_id != FS_CELL_NODE_NONE) {
      if (req->preferred_node_id != chosen_node.node_id) {
        out_decision->kv_transfer_required = 1;
      }
    }
  }

  router->stats.total_routes++;
  if (matched > 0u) {
    router->stats.prefix_hits++;
  }
  if (req->num_blocks > 0u && matched == req->num_blocks) {
    router->stats.full_prefix_hits++;
  }
  if (spilled_over) {
    router->stats.spillovers++;
  }
  if (role_pinned_pool) {
    router->stats.role_pinned_routes++;
  }
  if (degraded_role) {
    router->stats.degraded_fallbacks++;
  }
  switch (miss_class) {
    case FS_CELL_MISS_COLD:
      router->stats.miss_cold++;
      break;
    case FS_CELL_MISS_SERVER_ROUTING:
      router->stats.miss_server_routing++;
      break;
    case FS_CELL_MISS_SERVER_EVICTION_OR_SPILL:
      router->stats.miss_server_eviction_or_spill++;
      break;
    case FS_CELL_MISS_SERVER_ALIGNMENT:
      router->stats.miss_server_alignment++;
      break;
    case FS_CELL_MISS_CLIENT_PREFIX_MUTATION:
      router->stats.miss_client_prefix_mutation++;
      router->stats.client_invalidated_blocks += invalidated_blocks;
      break;
    case FS_CELL_MISS_NONE:
    default:
      break;
  }
  router->stats.total_matched_blocks += matched;
  router->stats.total_requested_blocks += req->num_blocks;

  out_decision->route_us = cell_now_us() - start_us;
  return FS_OK;
}

fs_status_t fs_cell_router_get_stats(const fs_cell_router_t* router,
                                     fs_cell_stats_t*        out_stats) {
  if (!router || !out_stats) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  *out_stats = router->stats;
  return FS_OK;
}

void fs_cell_router_reset(fs_cell_router_t* router) {
  if (!router) {
    return;
  }
  std::lock_guard<std::mutex> lock(router->mu);
  router->lru_list.clear();
  router->prefix_index.clear();
  router->session_lru.clear();
  router->session_index.clear();
  router->rr_cursor = 0u;
  std::memset(&router->stats, 0, sizeof(router->stats));
}

const char* fs_cell_policy_name(fs_cell_policy_t policy) {
  switch (policy) {
    case FS_CELL_POLICY_ROUND_ROBIN:     return "round_robin";
    case FS_CELL_POLICY_PREFIX_AFFINITY: return "prefix_affinity";
    case FS_CELL_POLICY_DISAGGREGATED:   return "disaggregated";
    default:                             return "unknown";
  }
}

const char* fs_cell_role_name(fs_cell_role_t role) {
  switch (role) {
    case FS_CELL_ROLE_HYBRID:  return "hybrid";
    case FS_CELL_ROLE_PREFILL: return "prefill";
    case FS_CELL_ROLE_DECODE:  return "decode";
    default:                   return "unknown";
  }
}

const char* fs_cell_reason_name(fs_cell_reason_t reason) {
  switch (reason) {
    case FS_CELL_REASON_ROUND_ROBIN:              return "round_robin";
    case FS_CELL_REASON_PREFIX_HIT:               return "prefix_hit";
    case FS_CELL_REASON_PREFIX_MISS_LEAST_LOADED: return "prefix_miss_least_loaded";
    case FS_CELL_REASON_KV_SPILLOVER:             return "kv_spillover";
    case FS_CELL_REASON_ROLE_PINNED:              return "role_pinned";
    case FS_CELL_REASON_DEGRADED_FALLBACK:        return "degraded_fallback";
    default:                                      return "unknown";
  }
}

const char* fs_cell_miss_class_name(fs_cell_miss_class_t miss_class) {
  switch (miss_class) {
    case FS_CELL_MISS_NONE:                     return "none";
    case FS_CELL_MISS_COLD:                     return "cold";
    case FS_CELL_MISS_SERVER_ROUTING:           return "server_routing";
    case FS_CELL_MISS_SERVER_EVICTION_OR_SPILL: return "server_eviction_or_spill";
    case FS_CELL_MISS_SERVER_ALIGNMENT:         return "server_alignment";
    case FS_CELL_MISS_CLIENT_PREFIX_MUTATION:   return "client_prefix_mutation";
    default:                                    return "unknown";
  }
}

} /* extern "C" */
