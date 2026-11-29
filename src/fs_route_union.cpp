/*
 * Route-Union DSpark speculative batch admission planner.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "fs_route_union.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

struct fs_ru_span {
  uint32_t layer_index;
  uint32_t layer_id;
  uint32_t expert_id;
  uint64_t file_offset;
  uint64_t byte_size;
  uint32_t token_mask;
  uint32_t first_token;
  int      missing;
};

int add_u64(uint64_t a, uint64_t b, uint64_t* out) {
  if (a > UINT64_MAX - b) {
    return 0;
  }
  *out = a + b;
  return 1;
}

int mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0u && b > UINT64_MAX / a) {
    return 0;
  }
  *out = a * b;
  return 1;
}

int span_less(const fs_ru_span* a, const fs_ru_span* b) {
  if (a->first_token != b->first_token) {
    return a->first_token < b->first_token ? 1 : 0;
  }
  if (a->layer_id != b->layer_id) {
    return a->layer_id < b->layer_id ? 1 : 0;
  }
  if (a->expert_id != b->expert_id) {
    return a->expert_id < b->expert_id ? 1 : 0;
  }
  return 0;
}

void sort_spans(fs_ru_span* spans, uint32_t n) {
  for (uint32_t i = 1u; i < n; ++i) {
    fs_ru_span key = spans[i];
    uint32_t   j   = i;
    while (j > 0u && span_less(&key, &spans[j - 1u])) {
      spans[j] = spans[j - 1u];
      --j;
    }
    spans[j] = key;
  }
}

int layer_is_resident(const fs_route_union_layer_t* layer, uint32_t expert_id) {
  if (layer->resident) {
    return layer->resident[expert_id] ? 1 : 0;
  }
  if (layer->streamer) {
    return fs_moe_streamer_is_resident(layer->streamer, expert_id);
  }
  return 0;
}

fs_status_t resolve_span(const fs_route_union_layer_t* layer,
                         uint32_t                      expert_id,
                         uint64_t*                     out_offset,
                         uint64_t*                     out_size) {
  if (layer->pack) {
    return fs_fspack_expert_offset(layer->pack, expert_id, out_offset, out_size);
  }
  if (layer->extent_bytes == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  uint64_t rel = 0u;
  if (!mul_u64(static_cast<uint64_t>(expert_id), layer->extent_bytes, &rel)) {
    return FS_ERR_OVERFLOW;
  }
  if (!add_u64(layer->base_file_offset, rel, out_offset)) {
    return FS_ERR_OVERFLOW;
  }
  *out_size = layer->extent_bytes;
  return FS_OK;
}

uint32_t layer_num_experts(const fs_route_union_layer_t* layer, fs_status_t* st) {
  uint32_t nexp = layer->num_experts;
  if (layer->pack) {
    const fs_fspack_header_t* hdr = fs_fspack_header(layer->pack);
    if (!hdr || hdr->num_experts == 0u) {
      *st = FS_ERR_INVALID_ARG;
      return 0u;
    }
    if (nexp == 0u) {
      nexp = hdr->num_experts;
    } else if (nexp != hdr->num_experts) {
      *st = FS_ERR_INVALID_ARG;
      return 0u;
    }
  }
  if (nexp == 0u || nexp > FS_MOE_MAX_EXPERTS) {
    *st = FS_ERR_INVALID_ARG;
    return 0u;
  }
  return nexp;
}

fs_status_t metrics_for_prefix(const fs_ru_span* spans,
                               uint32_t          nspans,
                               uint32_t          k,
                               uint64_t*         out_naive,
                               uint64_t*         out_union,
                               uint32_t*         out_extent_count) {
  uint64_t ub = 0u;
  uint32_t ec = 0u;
  for (uint32_t i = 0u; i < nspans; ++i) {
    if (!spans[i].missing || spans[i].first_token >= k) {
      continue;
    }
    if (!add_u64(ub, spans[i].byte_size, &ub)) {
      return FS_ERR_OVERFLOW;
    }
    ++ec;
  }

  uint64_t nb = 0u;
  for (uint32_t t = 0u; t < k; ++t) {
    const uint32_t bit = 1u << t;
    for (uint32_t i = 0u; i < nspans; ++i) {
      if (!spans[i].missing || (spans[i].token_mask & bit) == 0u) {
        continue;
      }
      if (!add_u64(nb, spans[i].byte_size, &nb)) {
        return FS_ERR_OVERFLOW;
      }
    }
  }

  *out_naive        = nb;
  *out_union        = ub;
  *out_extent_count = ec;
  return FS_OK;
}

void write_extent(const fs_ru_span* span, fs_route_union_extent_t* dst) {
  dst->layer_index = span->layer_index;
  dst->layer_id    = span->layer_id;
  dst->expert_id   = span->expert_id;
  dst->file_offset = span->file_offset;
  dst->byte_size   = span->byte_size;
  dst->token_mask  = span->token_mask;
  dst->first_token = span->first_token;
}

uint32_t unique_ids(const uint32_t* ids, uint32_t top_k) {
  uint32_t seen[FS_ROUTE_UNION_MAX_TOP_K];
  uint32_t n = 0u;
  for (uint32_t j = 0u; j < top_k; ++j) {
    int dup = 0;
    for (uint32_t u = 0u; u < n; ++u) {
      if (seen[u] == ids[j]) {
        dup = 1;
        break;
      }
    }
    if (!dup) {
      seen[n++] = ids[j];
    }
  }
  return n;
}

void fill_public_token(uint32_t* dst, uint32_t group, uint32_t local) {
  if (local == 0u) {
    dst[0] = 0u;
    dst[1] = 1u;
    dst[2] = 0u;
    dst[3] = 1u;
    return;
  }
  const uint32_t base = 2u + group * 8u;
  if (local == 1u) {
    dst[0] = base;
    dst[1] = base + 1u;
    dst[2] = base + 2u;
    dst[3] = base + 3u;
  } else if (local == 2u) {
    dst[0] = base;
    dst[1] = base + 1u;
    dst[2] = base + 4u;
    dst[3] = base + 5u;
  } else {
    dst[0] = base + 4u;
    dst[1] = base + 5u;
    dst[2] = base + 6u;
    dst[3] = base + 7u;
  }
}

int spec_is_public_pattern(const fs_route_union_fixture_spec_t* spec) {
  if (!spec) {
    return 0;
  }
  /* Cap groups like check_replay_spec(): num_tokens = groups * draft_k must
   * not wrap when widened to the caller-owned trace array. */
  if (spec->num_groups == 0u || spec->num_groups > 100000u) {
    return 0;
  }
  const uint64_t need = 2ull + static_cast<uint64_t>(spec->num_groups) * 8ull;
  if (spec->draft_k != 4u || spec->top_k != 4u || spec->accept_prefix != 1u) {
    return 0;
  }
  if (static_cast<uint64_t>(spec->num_experts) < need ||
      spec->num_experts > FS_MOE_MAX_EXPERTS) {
    return 0;
  }
  return 1;
}

fs_status_t check_replay_spec(const fs_route_union_fixture_spec_t* spec) {
  if (!spec || spec->num_groups == 0u || spec->num_groups > 100000u) {
    return FS_ERR_INVALID_ARG;
  }
  if (spec->draft_k == 0u || spec->draft_k > FS_ROUTE_UNION_MAX_K ||
      spec->top_k == 0u || spec->top_k > FS_ROUTE_UNION_MAX_TOP_K ||
      spec->accept_prefix == 0u || spec->accept_prefix > spec->draft_k) {
    return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

uint64_t page_align_bytes(uint64_t n) {
  const uint64_t page = 4096ull;
  const uint64_t rem  = n % page;
  if (rem == 0u) {
    return n;
  }
  return n + (page - rem);
}

} /* namespace */

extern "C" {

fs_route_union_config_t fs_route_union_config_default(void) {
  fs_route_union_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size    = static_cast<uint32_t>(sizeof(cfg));
  cfg.io_byte_budget = UINT64_MAX;
  cfg.hard_cap       = 1;
  return cfg;
}

uint64_t fs_route_union_mix_u64(uint64_t hash, uint64_t value) {
  hash ^= value;
  hash *= 0x100000001b3ULL;
  return hash;
}

uint64_t fs_route_union_causal_mask(uint32_t local_index) {
  if (local_index >= 63u) {
    return UINT64_MAX;
  }
  return (1ULL << (local_index + 1u)) - 1ULL;
}

uint64_t fs_route_union_reference_output(uint32_t        global_index,
                                        uint32_t        local_index,
                                        const uint32_t* expert_ids,
                                        uint32_t        top_k,
                                        uint64_t        payload_checksum,
                                        const uint64_t* prior_outputs) {
  uint64_t hash = FS_ROUTE_UNION_FNV_OFFSET;
  hash          = fs_route_union_mix_u64(hash, global_index);
  hash          = fs_route_union_mix_u64(hash, local_index);
  hash          = fs_route_union_mix_u64(hash, fs_route_union_causal_mask(local_index));
  if (expert_ids) {
    for (uint32_t j = 0u; j < top_k; ++j) {
      hash = fs_route_union_mix_u64(hash, expert_ids[j]);
    }
  }
  hash = fs_route_union_mix_u64(hash, payload_checksum);
  if (prior_outputs) {
    for (uint32_t i = 0u; i < local_index; ++i) {
      hash = fs_route_union_mix_u64(hash, prior_outputs[i]);
    }
  }
  return hash;
}

fs_status_t fs_route_union_admit(const fs_route_union_config_t* cfg,
                                 const fs_route_union_batch_t*  batch,
                                 fs_route_union_decision_t*     out_decision,
                                 fs_route_union_extent_t*       out_extents,
                                 uint32_t                       extent_capacity,
                                 uint32_t*                      out_extent_count) {
  fs_ru_span* spans = nullptr;
  fs_status_t st    = FS_OK;

  if (!batch || !out_decision || !batch->layers || !batch->expert_ids) {
    return FS_ERR_INVALID_ARG;
  }
  if (batch->k_tokens == 0u || batch->k_tokens > FS_ROUTE_UNION_MAX_K ||
      batch->top_k == 0u || batch->top_k > FS_ROUTE_UNION_MAX_TOP_K ||
      batch->num_layers == 0u || batch->num_layers > FS_ROUTE_UNION_MAX_LAYERS) {
    return FS_ERR_INVALID_ARG;
  }

  fs_route_union_config_t eff = fs_route_union_config_default();
  if (cfg) {
    eff = *cfg;
  }

  uint64_t cap64 = 0u;
  if (!mul_u64(batch->num_layers, batch->k_tokens, &cap64) ||
      !mul_u64(cap64, batch->top_k, &cap64) || cap64 == 0u || cap64 > 1000000ull) {
    return FS_ERR_OVERFLOW;
  }

  spans = static_cast<fs_ru_span*>(std::calloc(static_cast<size_t>(cap64), sizeof(fs_ru_span)));
  if (!spans) {
    return FS_ERR_NO_MEMORY;
  }
  uint32_t nspans     = 0u;
  uint64_t naive_all  = 0u;
  uint64_t union_all  = 0u;
  uint64_t naive_one  = 0u;
  uint64_t union_one  = 0u;
  uint64_t naive_adm  = 0u;
  uint64_t union_adm  = 0u;
  uint32_t ext_all    = 0u;
  uint32_t ext_one    = 0u;
  uint32_t ext_adm    = 0u;
  int      unlimited  = 0;
  int      single_fits = 0;
  uint32_t admitted   = 0u;

  for (uint32_t layer_i = 0u; layer_i < batch->num_layers; ++layer_i) {
    const fs_route_union_layer_t* layer = &batch->layers[layer_i];
    const uint32_t                nexp  = layer_num_experts(layer, &st);
    if (st != FS_OK) {
      goto done;
    }
    for (uint32_t token = 0u; token < batch->k_tokens; ++token) {
      for (uint32_t j = 0u; j < batch->top_k; ++j) {
        const size_t idx =
            (static_cast<size_t>(layer_i) * batch->k_tokens + token) * batch->top_k + j;
        const uint32_t eid = batch->expert_ids[idx];
        if (eid >= nexp) {
          st = FS_ERR_INVALID_ARG;
          goto done;
        }

        int found = -1;
        for (uint32_t s = 0u; s < nspans; ++s) {
          if (spans[s].layer_id == layer->layer_id && spans[s].expert_id == eid) {
            found = static_cast<int>(s);
            break;
          }
        }

        uint64_t off  = 0u;
        uint64_t size = 0u;
        st            = resolve_span(layer, eid, &off, &size);
        if (st != FS_OK) {
          goto done;
        }
        if (size == 0u) {
          st = FS_ERR_INVALID_ARG;
          goto done;
        }

        const int missing = layer_is_resident(layer, eid) ? 0 : 1;
        if (found < 0) {
          fs_ru_span* span  = &spans[nspans++];
          span->layer_index = layer_i;
          span->layer_id    = layer->layer_id;
          span->expert_id   = eid;
          span->file_offset = off;
          span->byte_size   = size;
          span->token_mask  = 0u;
          span->first_token = token;
          span->missing     = missing;
        } else if (spans[found].file_offset != off || spans[found].byte_size != size ||
                   spans[found].missing != missing) {
          /* Duplicate (layer_id, expert_id) with disagreeing extent or
           * residency is a contradictory layer entry: fail closed. */
          st = FS_ERR_INVALID_ARG;
          goto done;
        }

        const uint32_t bit = 1u << token;
        fs_ru_span*    span = (found < 0) ? &spans[nspans - 1u] : &spans[found];
        if ((span->token_mask & bit) == 0u) {
          span->token_mask |= bit;
        }
      }
    }
  }

  st = metrics_for_prefix(spans, nspans, batch->k_tokens, &naive_all, &union_all, &ext_all);
  if (st != FS_OK) {
    goto done;
  }
  if (naive_all < union_all) {
    st = FS_ERR_OVERFLOW;
    goto done;
  }

  st = metrics_for_prefix(spans, nspans, 1u, &naive_one, &union_one, &ext_one);
  if (st != FS_OK) {
    goto done;
  }

  unlimited   = (eff.io_byte_budget == UINT64_MAX) ? 1 : 0;
  single_fits = (unlimited || union_one <= eff.io_byte_budget) ? 1 : 0;

  admitted = 0u;
  if (unlimited || single_fits) {
    admitted = 1u;
    for (uint32_t n = 2u; n <= batch->k_tokens; ++n) {
      uint64_t nb = 0u;
      uint64_t ub = 0u;
      uint32_t ec = 0u;
      st          = metrics_for_prefix(spans, nspans, n, &nb, &ub, &ec);
      if (st != FS_OK) {
        goto done;
      }
      if (unlimited || ub <= eff.io_byte_budget) {
        admitted = n;
      } else {
        break;
      }
    }
  } else if (!eff.hard_cap) {
    admitted = 1u;
  }

  if (admitted > 0u) {
    st = metrics_for_prefix(spans, nspans, admitted, &naive_adm, &union_adm, &ext_adm);
    if (st != FS_OK) {
      goto done;
    }
  }
  if (union_all < union_adm || naive_adm < union_adm) {
    st = FS_ERR_OVERFLOW;
    goto done;
  }

  if (out_extents && extent_capacity < ext_all) {
    st = FS_ERR_OVERFLOW;
    goto done;
  }

  sort_spans(spans, nspans);

  if (out_extents) {
    uint32_t w = 0u;
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t i = 0u; i < nspans; ++i) {
        if (!spans[i].missing) {
          continue;
        }
        const int in_prefix = (admitted > 0u && spans[i].first_token < admitted) ? 1 : 0;
        if (pass == 0 && !in_prefix) {
          continue;
        }
        if (pass == 1 && in_prefix) {
          continue;
        }
        write_extent(&spans[i], &out_extents[w]);
        ++w;
      }
    }
    if (w != ext_all) {
      st = FS_ERR_OVERFLOW;
      goto done;
    }
  }

  {
    fs_route_union_decision_t dec;
    std::memset(&dec, 0, sizeof(dec));
    dec.requested_k                   = batch->k_tokens;
    dec.admitted_k                    = admitted;
    dec.io_byte_budget                = eff.io_byte_budget;
    dec.hard_cap                      = eff.hard_cap ? 1 : 0;
    dec.single_token_fits             = single_fits;
    dec.budget_unlimited              = unlimited;
    dec.naive_miss_bytes              = naive_all;
    dec.union_miss_bytes              = union_all;
    dec.dedup_bytes_saved             = naive_all - union_all;
    dec.admitted_naive_miss_bytes     = naive_adm;
    dec.admitted_union_miss_bytes     = union_adm;
    dec.admitted_dedup_bytes_saved    = naive_adm - union_adm;
    dec.discarded_speculative_bytes   = union_all - union_adm;
    dec.requested_extent_count        = ext_all;
    dec.admitted_extent_count         = ext_adm;
    *out_decision                     = dec;
  }
  if (out_extent_count) {
    *out_extent_count = ext_all;
  }

done:
  std::free(spans);
  return st;
}

fs_status_t fs_route_union_visit_admitted(const fs_route_union_extent_t* extents,
                                         uint32_t                       admitted_extent_count,
                                         uint32_t                       extent_count,
                                         fs_route_union_extent_fn       fn,
                                         void*                          user,
                                         uint32_t*                      out_visits) {
  if (admitted_extent_count > extent_count) {
    return FS_ERR_INVALID_ARG;
  }
  if (admitted_extent_count > 0u && (!extents || !fn)) {
    return FS_ERR_INVALID_ARG;
  }
  uint32_t visits = 0u;
  for (uint32_t i = 0u; i < admitted_extent_count; ++i) {
    const fs_status_t st = fn(&extents[i], user);
    if (st != FS_OK) {
      return st;
    }
    ++visits;
  }
  if (out_visits) {
    *out_visits = visits;
  }
  return FS_OK;
}

fs_status_t fs_route_union_load_admitted(const fs_route_union_batch_t*  batch,
                                        const fs_route_union_extent_t* extents,
                                        uint32_t                       admitted_extent_count,
                                        uint32_t                       extent_count,
                                        uint32_t*                      out_loads) {
  if (!batch) {
    return FS_ERR_INVALID_ARG;
  }
  if (admitted_extent_count > extent_count) {
    return FS_ERR_INVALID_ARG;
  }
  if (admitted_extent_count > 0u && !extents) {
    return FS_ERR_INVALID_ARG;
  }
  uint32_t loads = 0u;
  for (uint32_t i = 0u; i < admitted_extent_count; ++i) {
    const fs_route_union_extent_t* ext = &extents[i];
    if (ext->layer_index >= batch->num_layers || !batch->layers) {
      return FS_ERR_INVALID_ARG;
    }
    fs_moe_streamer_t* streamer = batch->layers[ext->layer_index].streamer;
    if (!streamer) {
      return FS_ERR_INVALID_ARG;
    }
    fs_slot_lease_t   lease;
    const fs_status_t ast =
        fs_moe_streamer_acquire_expert(streamer, ext->expert_id, 0, &lease);
    if (ast != FS_OK) {
      return ast;
    }
    const fs_status_t rst = fs_moe_streamer_release_lease(streamer, &lease, nullptr);
    if (rst != FS_OK) {
      return rst;
    }
    ++loads;
  }
  if (out_loads) {
    *out_loads = loads;
  }
  return FS_OK;
}

fs_route_union_fixture_spec_t fs_route_union_public_fixture_spec(void) {
  fs_route_union_fixture_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.struct_size                   = static_cast<uint32_t>(sizeof(spec));
  spec.num_experts                   = 160u;
  spec.expert_kib                    = 4u;
  spec.num_groups                    = 16u;
  spec.draft_k                       = 4u;
  spec.top_k                         = 4u;
  spec.slot_count                    = 32u;
  spec.accept_prefix                 = 1u;
  spec.layer_id                      = 0u;
  spec.seed                          = 1313u;
  spec.io_byte_budget                = 0u;
  spec.derive_cold_verified_budget   = 1;
  spec.hard_cap                      = 1;
  return spec;
}

fs_status_t fs_route_union_generate_public_trace(const fs_route_union_fixture_spec_t* spec,
                                                 fs_route_trace_t*                    out_trace) {
  if (!out_trace || !spec_is_public_pattern(spec)) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_trace, 0, sizeof(*out_trace));
  /* spec->seed names the declared fixture. Expert ids stay structural so the
   * canonical trace hash does not depend on that label. */

  const uint32_t num_tokens = spec->num_groups * spec->draft_k;
  const uint32_t top_k      = spec->top_k;
  const size_t   total      = static_cast<size_t>(num_tokens) * top_k;
  if (total > SIZE_MAX / sizeof(uint32_t)) {
    return FS_ERR_OVERFLOW;
  }
  uint32_t* ids = static_cast<uint32_t*>(std::malloc(total * sizeof(uint32_t)));
  if (!ids) {
    return FS_ERR_NO_MEMORY;
  }

  fs_sha256_ctx_t hasher;
  fs_sha256_init(&hasher);
  uint32_t max_eid = 0u;

  for (uint32_t g = 0u; g < spec->num_groups; ++g) {
    for (uint32_t local = 0u; local < spec->draft_k; ++local) {
      const uint32_t  token = g * spec->draft_k + local;
      uint32_t*       row   = ids + static_cast<size_t>(token) * top_k;
      fill_public_token(row, g, local);
      for (uint32_t j = 0u; j < top_k; ++j) {
        if (row[j] > max_eid) {
          max_eid = row[j];
        }
      }

      char line[256];
      int  pos = std::snprintf(line, sizeof(line), "%u", token);
      if (pos <= 0) {
        std::free(ids);
        return FS_ERR_OVERFLOW;
      }
      for (uint32_t j = 0u; j < top_k; ++j) {
        const int wrote = std::snprintf(line + pos, sizeof(line) - static_cast<size_t>(pos),
                                        " %u", row[j]);
        if (wrote <= 0 || static_cast<size_t>(pos + wrote) >= sizeof(line) - 1u) {
          std::free(ids);
          return FS_ERR_OVERFLOW;
        }
        pos += wrote;
      }
      line[pos++] = '\n';
      line[pos]   = '\0';
      fs_sha256_update(&hasher, line, static_cast<size_t>(pos));
    }
  }

  uint8_t digest[FS_SHA256_DIGEST_SIZE];
  fs_sha256_final(&hasher, digest);
  fs_sha256_hex(digest, out_trace->sha256_hex);
  out_trace->num_tokens    = num_tokens;
  out_trace->top_k         = top_k;
  out_trace->max_expert_id = max_eid;
  out_trace->expert_ids    = ids;
  return FS_OK;
}

fs_status_t fs_route_union_replay_policy(const fs_fspack_file_t*              pack,
                                        const fs_route_trace_t*              trace,
                                        const fs_route_union_fixture_spec_t* spec,
                                        fs_route_union_policy_t              policy,
                                        fs_route_union_policy_meter_t*       out_meter) {
  if (!pack || !trace || !trace->expert_ids || !out_meter) {
    return FS_ERR_INVALID_ARG;
  }
  const fs_status_t spec_st = check_replay_spec(spec);
  if (spec_st != FS_OK) {
    return spec_st;
  }
  if (policy != FS_ROUTE_UNION_POLICY_FIXED && policy != FS_ROUTE_UNION_POLICY_UNION) {
    return FS_ERR_INVALID_ARG;
  }

  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  if (!hdr || hdr->expert_stride == 0u || hdr->num_experts == 0u ||
      hdr->num_experts > FS_MOE_MAX_EXPERTS) {
    return FS_ERR_INVALID_ARG;
  }

  const uint32_t num_tokens = spec->num_groups * spec->draft_k;
  if (trace->num_tokens != num_tokens || trace->top_k != spec->top_k) {
    return FS_ERR_INVALID_ARG;
  }
  if (trace->max_expert_id >= hdr->num_experts) {
    return FS_ERR_INVALID_ARG;
  }

  const uint32_t slots = spec->slot_count ? spec->slot_count : FS_MOE_DEFAULT_SLOTS;
  uint64_t       budget = spec->io_byte_budget;
  if (spec->derive_cold_verified_budget) {
    const uint32_t uniq = unique_ids(trace->expert_ids, spec->top_k);
    if (!mul_u64(uniq, hdr->expert_stride, &budget)) {
      return FS_ERR_OVERFLOW;
    }
  }

  fs_route_replay_config_t rcfg = fs_route_replay_config_default();
  rcfg.slot_count               = slots;
  rcfg.io_threads               = 2u;
  rcfg.io_op                    = FS_REPLAY_IO_PREAD;
  rcfg.lane                     = FS_LANE_HOST_CLI;
  rcfg.storage_class            = FS_STORAGE_HOST_PATH;
  rcfg.cache_state              = FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY;
  rcfg.verify_payload           = 1;

  fs_replay_session_t* session  = nullptr;
  uint64_t*            freq     = nullptr;
  int32_t*             slot_ids = nullptr;
  uint64_t*            slot_use = nullptr;
  uint8_t*             resident = nullptr;
  fs_status_t          st       = FS_OK;

  freq = static_cast<uint64_t*>(std::calloc(hdr->num_experts, sizeof(uint64_t)));
  slot_ids = static_cast<int32_t*>(std::calloc(slots, sizeof(int32_t)));
  slot_use = static_cast<uint64_t*>(std::calloc(slots, sizeof(uint64_t)));
  resident = static_cast<uint8_t*>(std::calloc(hdr->num_experts, 1u));
  if (!freq || !slot_ids || !slot_use || !resident) {
    st = FS_ERR_NO_MEMORY;
    goto done;
  }

  st = fs_replay_session_create(pack, &rcfg, &session);
  if (st != FS_OK) {
    goto done;
  }

  {
    fs_route_union_policy_meter_t meter;
    std::memset(&meter, 0, sizeof(meter));
    meter.expert_stride_bytes = hdr->expert_stride;
    meter.requested_tokens    = num_tokens;
    meter.batches             = spec->num_groups;

    uint64_t ref_hash  = FS_ROUTE_UNION_FNV_OFFSET;
    uint64_t id_hash   = FS_ROUTE_UNION_FNV_OFFSET;
    uint64_t mask_hash = FS_ROUTE_UNION_FNV_OFFSET;
    uint64_t committed = 0u;

    fs_route_union_config_t acfg = fs_route_union_config_default();
    acfg.io_byte_budget          = budget;
    acfg.hard_cap                = spec->hard_cap ? 1 : 0;

    for (uint32_t g = 0u; g < spec->num_groups; ++g) {
      uint64_t use_clock = 0u;
      st = fs_replay_session_export_state(session, freq, hdr->num_experts, slot_ids, slot_use,
                                         slots, &use_clock, nullptr, nullptr, nullptr, nullptr,
                                         nullptr);
      if (st != FS_OK) {
        goto done;
      }
      std::memset(resident, 0, hdr->num_experts);
      for (uint32_t s = 0u; s < slots; ++s) {
        if (slot_ids[s] >= 0) {
          const uint32_t eid = static_cast<uint32_t>(slot_ids[s]);
          if (eid >= hdr->num_experts) {
            st = FS_ERR_INVALID_ARG;
            goto done;
          }
          resident[eid] = 1u;
        }
      }

      fs_route_union_layer_t layer;
      std::memset(&layer, 0, sizeof(layer));
      layer.layer_id   = spec->layer_id;
      layer.num_experts = hdr->num_experts;
      layer.pack        = pack;
      layer.resident    = resident;

      fs_route_union_batch_t batch;
      std::memset(&batch, 0, sizeof(batch));
      batch.k_tokens   = spec->draft_k;
      batch.top_k      = spec->top_k;
      batch.num_layers = 1u;
      batch.layers     = &layer;
      batch.expert_ids = trace->expert_ids +
                         static_cast<size_t>(g) * spec->draft_k * spec->top_k;

      fs_route_union_decision_t decision;
      std::memset(&decision, 0, sizeof(decision));
      st = fs_route_union_admit(&acfg, &batch, &decision, nullptr, 0u, nullptr);
      if (st != FS_OK) {
        goto done;
      }

      if (!add_u64(meter.planner_naive_miss_bytes, decision.naive_miss_bytes,
                   &meter.planner_naive_miss_bytes) ||
          !add_u64(meter.planner_union_miss_bytes, decision.union_miss_bytes,
                   &meter.planner_union_miss_bytes) ||
          !add_u64(meter.planner_dedup_bytes_saved, decision.dedup_bytes_saved,
                   &meter.planner_dedup_bytes_saved) ||
          !add_u64(meter.planner_admitted_union_miss_bytes, decision.admitted_union_miss_bytes,
                   &meter.planner_admitted_union_miss_bytes) ||
          !add_u64(meter.planner_discarded_speculative_bytes, decision.discarded_speculative_bytes,
                   &meter.planner_discarded_speculative_bytes)) {
        st = FS_ERR_OVERFLOW;
        goto done;
      }
      meter.controller_admitted_tokens += decision.admitted_k;

      const uint32_t step_n = (policy == FS_ROUTE_UNION_POLICY_FIXED) ? spec->draft_k
                                                                      : decision.admitted_k;
      uint64_t prior[FS_ROUTE_UNION_MAX_K];
      std::memset(prior, 0, sizeof(prior));

      for (uint32_t local = 0u; local < step_n; ++local) {
        const uint32_t* row = batch.expert_ids + static_cast<size_t>(local) * spec->top_k;
        fs_route_replay_step_t step;
        std::memset(&step, 0, sizeof(step));
        st = fs_replay_session_step_token(session, row, spec->top_k, &step);
        if (st != FS_OK) {
          goto done;
        }
        if (local < spec->accept_prefix) {
          for (uint32_t j = 0u; j < spec->top_k; ++j) {
            id_hash = fs_route_union_mix_u64(id_hash, row[j]);
          }
          const uint64_t mask = fs_route_union_causal_mask(local);
          mask_hash           = fs_route_union_mix_u64(mask_hash, mask);
          const uint64_t out  = fs_route_union_reference_output(
              static_cast<uint32_t>(committed), local, row, spec->top_k, step.token_checksum,
              prior);
          prior[local] = out;
          ref_hash     = fs_route_union_mix_u64(ref_hash, out);
          ++committed;
        } else if (!add_u64(meter.discarded_meter_miss_bytes, step.miss_bytes,
                            &meter.discarded_meter_miss_bytes)) {
          st = FS_ERR_OVERFLOW;
          goto done;
        }
      }
    }

    fs_route_replay_result_t result;
    std::memset(&result, 0, sizeof(result));
    st = fs_replay_session_finalize(session, trace->sha256_hex, spec->top_k, &result);
    if (st != FS_OK) {
      goto done;
    }

    meter.useful_miss_bytes  = result.useful_miss_bytes;
    meter.cache_hits         = result.cache_hits;
    meter.cache_misses       = result.cache_misses;
    meter.tokens_replayed    = result.tokens_replayed;
    meter.committed_tokens   = committed;
    meter.reference_checksum = ref_hash;
    meter.expert_id_checksum = id_hash;
    meter.causal_mask_checksum = mask_hash;
    meter.payload_checksum   = result.payload_checksum;
    meter.io_uring_probed    = result.io_uring_probed;
    meter.drain_violations   = result.drain_violations;
    meter.expert_stride_bytes = result.expert_stride_bytes;
    *out_meter               = meter;
  }

done:
  fs_replay_session_destroy(session);
  std::free(freq);
  std::free(slot_ids);
  std::free(slot_use);
  std::free(resident);
  return st;
}

fs_status_t fs_route_union_compare_replay(const fs_fspack_file_t*              pack,
                                         const fs_route_trace_t*              trace,
                                         const fs_route_union_fixture_spec_t* spec,
                                         fs_route_union_compare_result_t*     out_result) {
  if (!out_result) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_result, 0, sizeof(*out_result));

  fs_status_t st = fs_route_union_replay_policy(pack, trace, spec, FS_ROUTE_UNION_POLICY_FIXED,
                                               &out_result->fixed_batch);
  if (st != FS_OK) {
    return st;
  }
  st = fs_route_union_replay_policy(pack, trace, spec, FS_ROUTE_UNION_POLICY_UNION,
                                   &out_result->route_union);
  if (st != FS_OK) {
    return st;
  }

  out_result->io_byte_budget_used = spec->io_byte_budget;
  if (spec->derive_cold_verified_budget) {
    if (!mul_u64(out_result->fixed_batch.expert_stride_bytes,
                 unique_ids(trace->expert_ids, spec->top_k),
                 &out_result->io_byte_budget_used)) {
      return FS_ERR_OVERFLOW;
    }
  }
  out_result->waste_gate_percent = FS_ROUTE_UNION_WASTE_GATE_PERCENT;

  const uint64_t fixed_miss = out_result->fixed_batch.useful_miss_bytes;
  const uint64_t wasted     = out_result->fixed_batch.discarded_meter_miss_bytes;
  if (fixed_miss > 0u && wasted <= (UINT64_MAX / 5ull) && wasted * 5ull >= fixed_miss) {
    out_result->waste_gate_met = 1;
  }
  if (out_result->route_union.useful_miss_bytes < fixed_miss) {
    out_result->union_reduced_flash = 1;
  }
  if (out_result->fixed_batch.reference_checksum == out_result->route_union.reference_checksum &&
      out_result->fixed_batch.expert_id_checksum == out_result->route_union.expert_id_checksum &&
      out_result->fixed_batch.causal_mask_checksum ==
          out_result->route_union.causal_mask_checksum &&
      out_result->fixed_batch.committed_tokens == out_result->route_union.committed_tokens &&
      out_result->fixed_batch.committed_tokens ==
          static_cast<uint64_t>(spec->num_groups) * spec->accept_prefix) {
    out_result->outputs_exact = 1;
  }
  return FS_OK;
}

fs_status_t fs_route_union_compare_public(const fs_fspack_file_t*          pack,
                                         const fs_route_trace_t*          trace,
                                         fs_route_union_compare_result_t* out_result) {
  if (!pack || !trace || !trace->expert_ids || !out_result) {
    return FS_ERR_INVALID_ARG;
  }
  const fs_route_union_fixture_spec_t spec = fs_route_union_public_fixture_spec();
  const fs_fspack_header_t*           hdr  = fs_fspack_header(pack);
  if (!hdr) {
    return FS_ERR_INVALID_ARG;
  }
  const uint64_t payload = static_cast<uint64_t>(spec.expert_kib) * 1024ull;
  if (hdr->num_experts != spec.num_experts || hdr->layer_idx != spec.layer_id ||
      hdr->expert_stride != page_align_bytes(payload)) {
    return FS_ERR_INVALID_ARG;
  }

  fs_route_trace_t expect;
  std::memset(&expect, 0, sizeof(expect));
  const fs_status_t gst = fs_route_union_generate_public_trace(&spec, &expect);
  if (gst != FS_OK) {
    return gst;
  }
  int same = 1;
  if (trace->num_tokens != expect.num_tokens || trace->top_k != expect.top_k ||
      trace->max_expert_id != expect.max_expert_id) {
    same = 0;
  } else {
    const size_t bytes =
        static_cast<size_t>(expect.num_tokens) * expect.top_k * sizeof(uint32_t);
    if (std::memcmp(trace->expert_ids, expect.expert_ids, bytes) != 0) {
      same = 0;
    }
  }
  fs_route_trace_free(&expect);
  if (!same) {
    return FS_ERR_INVALID_ARG;
  }
  return fs_route_union_compare_replay(pack, trace, &spec, out_result);
}

} /* extern "C" */
