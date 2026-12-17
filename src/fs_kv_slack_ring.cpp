/*
 * 1,024 + k physical slack FP16 KV ring buffer with speculative rollback cursor.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Expanding sliding-window physical rows from W (e.g. 1,024) to W + slack_k
 * guarantees speculative DSpark writes never clobber the oldest live window
 * token [committed_pos - W + 1], enabling atomic zero-copy rollback on rejected
 * draft tokens.
 */
#include "fs_moe_stream.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

struct fs_kv_layer_ring {
  uint32_t              is_sliding;
  uint32_t              window_size;   /* Logical attention window (1024 for SWA) */
  uint32_t              slack_k;       /* Physical extra slack rows for speculative drafts */
  uint32_t              phys_rows;     /* window_size + slack_k (SWA) or max_full_ctx (full) */
  uint32_t              committed_pos; /* Highest committed abs_pos + 1 (0 = empty) */
  int                   in_speculative;
  uint32_t              spec_base_pos; /* Snapshot of committed_pos at begin_speculative */
  uint32_t              spec_written;  /* Number of speculative positions written */
  std::vector<uint32_t> slot_abs_pos;
  std::vector<uint16_t> k_fp16;
  std::vector<uint16_t> v_fp16;
};

struct fs_kv_slack_ring {
  uint32_t                      num_layers;
  uint32_t                      kv_dim;
  uint64_t                      total_bytes;
  std::vector<fs_kv_layer_ring> layers;
  std::vector<uint16_t>         scratch_k;
  std::vector<uint16_t>         scratch_v;
};

extern "C" {

fs_kv_slack_config_t fs_kv_slack_config_default(void) {
  fs_kv_slack_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size  = sizeof(cfg);
  cfg.num_layers   = 48u;
  cfg.kv_dim       = 1024u; /* 8 KV heads * 128 head_dim */
  cfg.window_size  = 1024u;
  cfg.slack_k      = 16u;
  cfg.max_full_ctx = 4096u;
  cfg.is_sliding   = nullptr;
  return cfg;
}

fs_status_t fs_kv_slack_ring_create(const fs_kv_slack_config_t* cfg,
                                    fs_kv_slack_ring_t**        out_ring) {
  if (!cfg || !out_ring || cfg->num_layers == 0u || cfg->kv_dim == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  *out_ring = nullptr;

  const uint32_t win   = cfg->window_size ? cfg->window_size : 1024u;
  const uint32_t slack = cfg->slack_k ? cfg->slack_k : 16u;
  if (win > std::numeric_limits<uint32_t>::max() - slack) {
    return FS_ERR_OVERFLOW;
  }
  const uint32_t swa_phys = win + slack;

  auto* ring = new fs_kv_slack_ring();
  ring->num_layers  = cfg->num_layers;
  ring->kv_dim      = cfg->kv_dim;
  ring->total_bytes = 0u;
  ring->layers.resize(cfg->num_layers);
  ring->scratch_k.resize(cfg->kv_dim);
  ring->scratch_v.resize(cfg->kv_dim);

  for (uint32_t l = 0; l < cfg->num_layers; ++l) {
    fs_kv_layer_ring& r = ring->layers[l];
    r.is_sliding        = cfg->is_sliding ? (cfg->is_sliding[l] ? 1u : 0u) : 1u;
    r.window_size       = r.is_sliding ? win : cfg->max_full_ctx;
    r.slack_k           = slack;
    if (!r.is_sliding && cfg->max_full_ctx == 0u) {
      delete ring;
      return FS_ERR_INVALID_ARG;
    }
    r.phys_rows         = r.is_sliding ? swa_phys : cfg->max_full_ctx;
    r.committed_pos     = 0u;
    r.in_speculative    = 0;
    r.spec_base_pos     = 0u;
    r.spec_written      = 0u;
    r.slot_abs_pos.assign(r.phys_rows, UINT32_MAX);
    const size_t elems  = static_cast<size_t>(r.phys_rows) * cfg->kv_dim;
    r.k_fp16.assign(elems, 0u);
    r.v_fp16.assign(elems, 0u);
    ring->total_bytes += static_cast<uint64_t>(elems) * 2ULL * sizeof(uint16_t);
  }

  *out_ring = ring;
  return FS_OK;
}

void fs_kv_slack_ring_destroy(fs_kv_slack_ring_t* ring) {
  delete ring;
}

void fs_kv_slack_ring_reset(fs_kv_slack_ring_t* ring) {
  if (!ring) {
    return;
  }
  for (auto& r : ring->layers) {
    r.committed_pos  = 0u;
    r.in_speculative = 0;
    r.spec_base_pos  = 0u;
    r.spec_written   = 0u;
    std::fill(r.slot_abs_pos.begin(), r.slot_abs_pos.end(), UINT32_MAX);
  }
}

fs_status_t fs_kv_slack_ring_append_f16(fs_kv_slack_ring_t* ring,
                                        uint32_t            layer_idx,
                                        uint32_t            abs_pos,
                                        const uint16_t*     k_f16,
                                        const uint16_t*     v_f16) {
  if (!ring || layer_idx >= ring->num_layers || !k_f16 || !v_f16) {
    return FS_ERR_INVALID_ARG;
  }
  if (abs_pos == UINT32_MAX) {
    return FS_ERR_OVERFLOW;
  }
  fs_kv_layer_ring& r = ring->layers[layer_idx];
  if (!r.is_sliding && abs_pos >= r.phys_rows) {
    return FS_ERR_OVERFLOW;
  }
  if (r.in_speculative) {
    /* Speculative appends must stay within [spec_base_pos, spec_base_pos + slack_k). */
    if (abs_pos < r.spec_base_pos || (abs_pos - r.spec_base_pos) >= r.slack_k) {
      return FS_ERR_OVERFLOW;
    }
    const uint32_t offset_in_spec = abs_pos - r.spec_base_pos + 1u;
    if (offset_in_spec > r.spec_written) {
      r.spec_written = offset_in_spec;
    }
  } else {
    if (abs_pos + 1u > r.committed_pos) {
      r.committed_pos = abs_pos + 1u;
    }
  }

  const uint32_t slot = abs_pos % r.phys_rows;
  const size_t   off  = static_cast<size_t>(slot) * ring->kv_dim;
  std::memcpy(r.k_fp16.data() + off, k_f16, static_cast<size_t>(ring->kv_dim) * sizeof(uint16_t));
  std::memcpy(r.v_fp16.data() + off, v_f16, static_cast<size_t>(ring->kv_dim) * sizeof(uint16_t));
  r.slot_abs_pos[slot] = abs_pos;
  return FS_OK;
}

fs_status_t fs_kv_slack_ring_append_f32(fs_kv_slack_ring_t* ring,
                                        uint32_t            layer_idx,
                                        uint32_t            abs_pos,
                                        const float*        k_f32,
                                        const float*        v_f32) {
  if (!ring || layer_idx >= ring->num_layers || !k_f32 || !v_f32) {
    return FS_ERR_INVALID_ARG;
  }
  for (uint32_t i = 0; i < ring->kv_dim; ++i) {
    ring->scratch_k[i] = fs_f32_to_f16(k_f32[i]);
    ring->scratch_v[i] = fs_f32_to_f16(v_f32[i]);
  }
  return fs_kv_slack_ring_append_f16(ring, layer_idx, abs_pos,
                                     ring->scratch_k.data(), ring->scratch_v.data());
}

fs_status_t fs_kv_slack_ring_begin_speculative(fs_kv_slack_ring_t* ring, uint32_t layer_idx) {
  if (!ring || layer_idx >= ring->num_layers) {
    return FS_ERR_INVALID_ARG;
  }
  fs_kv_layer_ring& r = ring->layers[layer_idx];
  if (r.in_speculative) {
    return FS_ERR_BUSY;
  }
  r.in_speculative = 1;
  r.spec_base_pos  = r.committed_pos;
  r.spec_written   = 0u;
  return FS_OK;
}

fs_status_t fs_kv_slack_ring_commit_speculative(fs_kv_slack_ring_t* ring,
                                                uint32_t            layer_idx,
                                                uint32_t            accepted_tokens) {
  if (!ring || layer_idx >= ring->num_layers) {
    return FS_ERR_INVALID_ARG;
  }
  fs_kv_layer_ring& r = ring->layers[layer_idx];
  if (!r.in_speculative) {
    return FS_ERR_OWNERSHIP;
  }
  if (accepted_tokens > r.spec_written) {
    return FS_ERR_INVALID_ARG;
  }
  /* Invalidate rejected tail slots beyond spec_base_pos + accepted_tokens. */
  for (uint32_t i = accepted_tokens; i < r.spec_written; ++i) {
    const uint32_t pos  = r.spec_base_pos + i;
    const uint32_t slot = pos % r.phys_rows;
    if (r.slot_abs_pos[slot] == pos) {
      r.slot_abs_pos[slot] = UINT32_MAX;
    }
  }
  r.committed_pos  = r.spec_base_pos + accepted_tokens;
  r.in_speculative = 0;
  r.spec_written   = 0u;
  return FS_OK;
}

fs_status_t fs_kv_slack_ring_rollback_speculative(fs_kv_slack_ring_t* ring, uint32_t layer_idx) {
  return fs_kv_slack_ring_commit_speculative(ring, layer_idx, 0u);
}

fs_status_t fs_kv_slack_ring_read_window_f32(const fs_kv_slack_ring_t* ring,
                                             uint32_t                  layer_idx,
                                             uint32_t                  current_abs_pos,
                                             uint32_t                  max_out_tokens,
                                             float*                    out_k_f32,
                                             float*                    out_v_f32,
                                             uint32_t*                 out_abs_positions,
                                             uint32_t*                 out_count) {
  if (!ring || layer_idx >= ring->num_layers || !out_count) {
    return FS_ERR_INVALID_ARG;
  }
  if (current_abs_pos == UINT32_MAX) {
    return FS_ERR_OVERFLOW;
  }
  const fs_kv_layer_ring& r = ring->layers[layer_idx];
  if (!r.is_sliding && current_abs_pos >= r.phys_rows) {
    return FS_ERR_OVERFLOW;
  }

  const uint32_t total_toks = current_abs_pos + 1u;
  const uint32_t win_cap    = r.is_sliding ? r.window_size : r.phys_rows;
  const uint32_t win_len    = (total_toks < win_cap) ? total_toks : win_cap;
  const uint32_t start_pos  = total_toks - win_len;
  const uint32_t copy_n     = (win_len < max_out_tokens) ? win_len : max_out_tokens;

  for (uint32_t i = 0; i < copy_n; ++i) {
    const uint32_t pos  = start_pos + i;
    const uint32_t slot = pos % r.phys_rows;
    if (r.slot_abs_pos[slot] != pos) {
      return FS_ERR_NOT_FOUND;
    }
    const size_t src_off = static_cast<size_t>(slot) * ring->kv_dim;
    const size_t dst_off = static_cast<size_t>(i) * ring->kv_dim;
    if (out_k_f32) {
      for (uint32_t d = 0; d < ring->kv_dim; ++d) {
        out_k_f32[dst_off + d] = fs_f16_to_f32(r.k_fp16[src_off + d]);
      }
    }
    if (out_v_f32) {
      for (uint32_t d = 0; d < ring->kv_dim; ++d) {
        out_v_f32[dst_off + d] = fs_f16_to_f32(r.v_fp16[src_off + d]);
      }
    }
    if (out_abs_positions) {
      out_abs_positions[i] = pos;
    }
  }
  *out_count = copy_n;
  return FS_OK;
}

uint32_t fs_kv_slack_ring_physical_rows(const fs_kv_slack_ring_t* ring, uint32_t layer_idx) {
  if (!ring || layer_idx >= ring->num_layers) {
    return 0u;
  }
  return ring->layers[layer_idx].phys_rows;
}

uint32_t fs_kv_slack_ring_committed_pos(const fs_kv_slack_ring_t* ring, uint32_t layer_idx) {
  if (!ring || layer_idx >= ring->num_layers) {
    return 0u;
  }
  return ring->layers[layer_idx].committed_pos;
}

uint64_t fs_kv_slack_ring_total_bytes(const fs_kv_slack_ring_t* ring) {
  return ring ? ring->total_bytes : 0u;
}

} /* extern "C" */
