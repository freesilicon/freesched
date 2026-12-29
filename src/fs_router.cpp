/*
 * freesched deterministic cost-model heterogeneous router.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Partitions transformer & vision workloads across GPU (prefill/vision),
 * EdgeTPU or dual Hexagon HTP (low-watt decode & chained SwiGLU), and
 * ARMv9 NEON/SME2 CPU (attention softmax, RoPE, RMSNorm, small control)
 * with a zero-copy continuity bonus to prevent cross-accelerator
 * ping-ponging and automatic graceful degradation when any accelerator
 * is offline.
 */
#include "fs_internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>

static double fs_dtype_bytes_per_elem(fs_dtype_t dtype) {
  switch (dtype) {
    case FS_DTYPE_F32:  return 4.0;
    case FS_DTYPE_I32:  return 4.0;
    case FS_DTYPE_F16:  return 2.0;
    case FS_DTYPE_I8:   return 1.0;
    case FS_DTYPE_Q8_0: return 34.0 / 32.0;
    case FS_DTYPE_Q4_0: return 18.0 / 32.0;
    case FS_DTYPE_Q4_K: return 144.0 / 256.0;
    case FS_DTYPE_Q6_K: return 210.0 / 256.0;
    default:            return 4.0;
  }
}

static int fs_dev_is_htp(fs_dev_t dev) {
  return dev == FS_DEV_HTP0 || dev == FS_DEV_HTP1;
}

static fs_dev_t fs_decode_device(const fs_topology_t* topo) {
  if (topo->devices[FS_DEV_HTP0].available) {
    return FS_DEV_HTP0;
  }
  if (topo->devices[FS_DEV_HTP1].available) {
    return FS_DEV_HTP1;
  }
  return FS_DEV_TPU;
}

static fs_dev_t fs_primary_ideal_device(const fs_topology_t* topo, const fs_op_desc_t* op) {
  const uint32_t threshold =
      topo->prefill_m_threshold > 0u ? topo->prefill_m_threshold : FS_DEFAULT_PREFILL_M;
  const fs_dev_t decode_dev = fs_decode_device(topo);

  switch (op->type) {
    case FS_OP_PREFILL_GEMM:
      return (op->m_dim >= threshold) ? FS_DEV_GPU_VK : decode_dev;

    case FS_OP_VISION_CONV:
      return FS_DEV_GPU_VK;

    case FS_OP_DECODE_GEMV:
      return decode_dev;

    case FS_OP_SWIGLU:
      if (op->phase == FS_PHASE_PREFILL || op->m_dim >= threshold) {
        return FS_DEV_GPU_VK;
      }
      return decode_dev;

    case FS_OP_GEMM:
      if (op->phase == FS_PHASE_VISION) {
        return FS_DEV_GPU_VK;
      }
      if (op->phase == FS_PHASE_PREFILL) {
        return (op->m_dim >= threshold) ? FS_DEV_GPU_VK : decode_dev;
      }
      if (op->phase == FS_PHASE_DECODE) {
        return decode_dev;
      }
      return (op->m_dim >= threshold) ? FS_DEV_GPU_VK : decode_dev;

    case FS_OP_ATTN_SOFTMAX: {
      if (op->phase == FS_PHASE_PREFILL && op->m_dim >= threshold &&
          topo->devices[FS_DEV_GPU_VK].available &&
          (topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_VK_SUBGROUP_OPS) != 0u) {
        return FS_DEV_GPU_VK;
      }
      return topo->devices[FS_DEV_CPU_SME2].available ? FS_DEV_CPU_SME2 : FS_DEV_CPU_NEON;
    }
    case FS_OP_ROPE:
    case FS_OP_RMS_NORM:
      return topo->devices[FS_DEV_CPU_SME2].available ? FS_DEV_CPU_SME2 : FS_DEV_CPU_NEON;

    case FS_OP_ELEMENTWISE:
      if ((op->route_flags & FS_ROUTE_ALLOW_SPLINE) != 0u &&
          (op->activation == FS_ACT_SILU || op->activation == FS_ACT_GELU)) {
        return FS_DEV_TPU;
      }
      return topo->devices[FS_DEV_CPU_SME2].available ? FS_DEV_CPU_SME2 : FS_DEV_CPU_NEON;

    default:
      return FS_DEV_CPU_NEON;
  }
}

static void fs_estimate_op_work(const fs_op_desc_t* op, double* out_flops,
                                double* out_bytes, double* out_weight_bytes) {
  const double m  = static_cast<double>(op->m_dim > 0u ? op->m_dim : 1u);
  const double k  = static_cast<double>(op->k_dim > 0u ? op->k_dim : 1u);
  const double n  = static_cast<double>(op->n_dim > 0u ? op->n_dim : 1u);
  const double h  = static_cast<double>(op->h_dim > 0u ? op->h_dim : n);
  const double ab = fs_dtype_bytes_per_elem(op->act_dtype);
  const double wb = fs_dtype_bytes_per_elem(op->weight_dtype);

  switch (op->type) {
    case FS_OP_GEMM:
    case FS_OP_PREFILL_GEMM:
    case FS_OP_DECODE_GEMV:
    case FS_OP_VISION_CONV:
      *out_flops = 2.0 * m * k * n;
      *out_weight_bytes = n * k * wb;
      *out_bytes = (m * k + m * n) * ab + *out_weight_bytes;
      break;
    case FS_OP_SWIGLU:
      *out_flops = 2.0 * m * (2.0 * k * h + h * n) + 4.0 * m * h;
      *out_weight_bytes = (2.0 * h * k + n * h) * wb;
      *out_bytes = (m * k + m * n) * ab + *out_weight_bytes;
      break;
    case FS_OP_ATTN_SOFTMAX:
    case FS_OP_ROPE:
    case FS_OP_RMS_NORM:
    case FS_OP_ELEMENTWISE:
    default:
      *out_flops = 6.0 * m * n;
      *out_weight_bytes = 0.0;
      *out_bytes = 2.0 * m * n * ab;
      break;
  }
}

float fs_estimate_op_internal(const fs_context_t* ctx, const fs_dev_info_t* dev,
                              const fs_op_desc_t* op, uint32_t prefill_threshold, float* out_watts) {
  double flops, bytes, weight_bytes;
  fs_estimate_op_work(op, &flops, &bytes, &weight_bytes);
  const uint32_t threshold = prefill_threshold > 0u ? prefill_threshold : FS_DEFAULT_PREFILL_M;
  const bool is_quant = op->weight_dtype == FS_DTYPE_I8 || op->weight_dtype == FS_DTYPE_Q8_0 ||
                        op->weight_dtype == FS_DTYPE_Q4_0 || op->weight_dtype == FS_DTYPE_Q4_K ||
                        op->weight_dtype == FS_DTYPE_Q6_K;
  const double device_int8 = static_cast<double>(dev->peak_tops_int8) * 1000.0;
  const bool quant_gpu = is_quant && dev->dev == FS_DEV_GPU_VK;
  bool fp16_dequant = quant_gpu && (dev->prefer_fp16_dequant ||
                                    (device_int8 > 0.0 && device_int8 < dev->peak_gflops_fp16));
  const auto compute_rate = [is_quant, &fp16_dequant](double fp16, double int8) {
    const double rate = is_quant && !fp16_dequant && int8 > 0.0 ? int8 : fp16;
    return rate < 1.0 ? 100.0 : rate;
  };
  double peak_gops = compute_rate(dev->peak_gflops_fp16, device_int8);
  double bw_gbps = dev->mem_bw_gbps > 1.0f ? dev->mem_bw_gbps : 20.0;
  const bool spilling = dev->sram_kb > 0u && dev->sram_spill_bw_gbps > 0.0f &&
                        weight_bytes > static_cast<double>(dev->sram_kb) * 1024.0;
  const auto cap_spill = [dev, spilling](double bw) {
    return spilling && dev->sram_spill_bw_gbps < bw ? dev->sram_spill_bw_gbps : bw;
  };
  *out_watts = fs_resolve_device_watts_internal(ctx, dev);
  if (dev->opp_count != 0u) {
    const bool memory_bound = bytes / cap_spill(bw_gbps) > flops / peak_gops;
    fs_opp_point_t opp;
    if (fs_select_opp_point_internal(dev, dev->opp_policy, memory_bound, *out_watts, &opp) >= 0) {
      fp16_dequant = fp16_dequant || (quant_gpu && opp.int8_gops > 0.0f &&
                                     opp.int8_gops < opp.fp16_gflops);
      peak_gops = compute_rate(opp.fp16_gflops, opp.int8_gops);
      if (opp.mem_bw_gbps > 0.0f) bw_gbps = opp.mem_bw_gbps;
      *out_watts = opp.watts + opp.fabric_watts;
    }
  }
  bw_gbps = cap_spill(bw_gbps);

  /* Roofline: max(compute_time, memory_time) + launch_overhead */
  const double compute_us = (flops / (peak_gops * 1e9)) * 1e6;
  const double mem_us     = (bytes / (bw_gbps * 1e9)) * 1e6;
  double       total_us   = (compute_us > mem_us ? compute_us : mem_us) + dev->launch_overhead_us;

  /* Hardware affinity weights reflecting real architectural strengths */
  if (op->type == FS_OP_ATTN_SOFTMAX || op->type == FS_OP_ROPE || op->type == FS_OP_RMS_NORM) {
    if (op->type == FS_OP_ATTN_SOFTMAX && op->phase == FS_PHASE_PREFILL &&
        op->m_dim >= threshold) {
      if (dev->dev == FS_DEV_GPU_VK && (dev->caps & FS_CAP_VK_SUBGROUP_OPS) != 0u) {
        /* High-M prefill attention executes in-place on GPU with subgroup reductions */
        total_us = (compute_us > mem_us ? compute_us : mem_us) * 0.55 + 2.0;
      } else if (fs_dev_is_cpu(dev->dev)) {
        /* Offload high-M prefill attention to GPU when subgroup-capable GPU is online */
        total_us += 25.0;
      } else {
        total_us *= 8.0;
      }
    } else if (!fs_dev_is_cpu(dev->dev)) {
      total_us *= 8.0;
    }
  } else if (op->type == FS_OP_DECODE_GEMV ||
             (op->type == FS_OP_SWIGLU && op->m_dim < threshold)) {
    if (dev->dev == FS_DEV_TPU || fs_dev_is_htp(dev->dev)) {
      if (!spilling) total_us *= 0.55; /* In-SRAM tiled decode & chained SwiGLU advantage */
      if (fs_dev_is_htp(dev->dev) &&
          (op->type == FS_OP_DECODE_GEMV || op->type == FS_OP_SWIGLU) &&
          op->weight_dtype == FS_DTYPE_Q4_0 && (dev->caps & FS_CAP_HTP_VLUT4) != 0u) {
        total_us *= 0.80; /* 128-byte HVX 4-bit vlut codebook efficiency */
      }
    } else if (dev->dev == FS_DEV_GPU_VK) {
      total_us *= 1.60; /* Vulkan command submission & underfilled warp penalty at low M */
    } else if (dev->dev == FS_DEV_CPU_SME2 && (dev->caps & FS_CAP_SME2_MATMUL) != 0u) {
      total_us += 185.0; /* Prefer SME2 over NEON on CPU while keeping TPU/GPU primary */
    } else if (fs_dev_is_cpu(dev->dev)) {
      total_us += 200.0; /* Keep CPU free for attention/control when TPU/GPU are online */
    }
  } else if (op->type == FS_OP_PREFILL_GEMM || op->type == FS_OP_VISION_CONV ||
             (op->type == FS_OP_SWIGLU && op->m_dim >= threshold)) {
    if (dev->dev == FS_DEV_GPU_VK && (op->m_dim >= threshold || op->type == FS_OP_VISION_CONV)) {
      total_us *= 0.50; /* High-M GPU shader tile occupancy advantage */
      if ((dev->caps & FS_CAP_VK_COOP_MATRIX) != 0u) {
        total_us *= 0.80;
      }
      if (is_quant && !fp16_dequant && (dev->caps & FS_CAP_VK_INT8_DOT) != 0u) {
        total_us *= 0.85;
      }
    } else if ((dev->dev == FS_DEV_TPU || fs_dev_is_htp(dev->dev)) && op->m_dim >= threshold) {
      total_us *= 1.45; /* Multi-tile M-chunking overhead on the decode accelerator */
    } else if (dev->dev == FS_DEV_CPU_SME2 && (dev->caps & FS_CAP_SME2_MATMUL) != 0u) {
      total_us += 235.0; /* Prefer SME2 over NEON on CPU while keeping GPU/TPU primary */
    } else if (fs_dev_is_cpu(dev->dev)) {
      total_us += 250.0; /* Offload bulk prefill/vision GEMMs off CPU when accelerators are online */
    }
  } else if (op->type == FS_OP_GEMM) {
    if (op->m_dim >= threshold && dev->dev == FS_DEV_GPU_VK) {
      total_us *= 0.50;
    } else if (op->m_dim < threshold && !spilling &&
               (dev->dev == FS_DEV_TPU || fs_dev_is_htp(dev->dev))) {
      total_us *= 0.55;
    } else if (dev->dev == FS_DEV_CPU_SME2 && (dev->caps & FS_CAP_SME2_MATMUL) != 0u) {
      total_us += 145.0; /* Prefer SME2 over NEON on CPU unless TPU/GPU are online */
    } else if (fs_dev_is_cpu(dev->dev)) {
      total_us += 160.0; /* Prefer TPU/GPU for generic GEMM unless CPU is only option */
    }
  } else if (op->type == FS_OP_ELEMENTWISE && (op->route_flags & FS_ROUTE_ALLOW_SPLINE) != 0u &&
             (op->activation == FS_ACT_SILU || op->activation == FS_ACT_GELU)) {
    if (dev->dev == FS_DEV_TPU && (dev->caps & FS_CAP_TPU_SPLINE_0X640) != 0u) {
      /* Mode-A 0x640 degree-4 Horner spline fuses with zero extra launch cost */
      total_us = compute_us + 1.0;
    } else if (fs_dev_is_cpu(dev->dev)) {
      total_us += 20.0;
    }
  }

  return static_cast<float>(total_us);
}

static int fs_check_handoff_reconcile(const fs_topology_t* topo,
                                      const fs_op_desc_t*  op,
                                      fs_dev_t             prev_owner,
                                      fs_dev_t             target_dev,
                                      float*               out_extra_copy_us) {
  if (out_extra_copy_us) {
    *out_extra_copy_us = 0.0f;
  }
  if (!op || !op->input_a || prev_owner == FS_DEV_NONE || prev_owner == target_dev) {
    return 1;
  }
  if ((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_DMABUF) == 0u &&
      (prev_owner == FS_DEV_GPU_VK || target_dev == FS_DEV_GPU_VK)) {
    const double bw_gbps =
        topo->devices[target_dev].mem_bw_gbps > 1.0f
            ? static_cast<double>(topo->devices[target_dev].mem_bw_gbps)
            : 20.0;
    const double sz =
        static_cast<double>(op->input_a->size > 0u ? op->input_a->size : 4096u);
    if (out_extra_copy_us) {
      *out_extra_copy_us = static_cast<float>((2.0 * sz / (bw_gbps * 1e9)) * 1e6 + 45.0);
    }
    return 0;
  }
  if ((op->input_a->flags & FS_BUF_FORCE_HOST_COPY) != 0u ||
      (topo->global_caps & FS_CAP_DMABUF) == 0u) {
    const double bw_gbps = topo->devices[target_dev].mem_bw_gbps > 1.0f
                               ? static_cast<double>(topo->devices[target_dev].mem_bw_gbps)
                               : 20.0;
    const double sz      = static_cast<double>(op->input_a->size > 0u ? op->input_a->size : 4096u);
    if (out_extra_copy_us) {
      *out_extra_copy_us = static_cast<float>((2.0 * sz / (bw_gbps * 1e9)) * 1e6 + 45.0);
    }
    return 0;
  }

  fs_buf_attr_t pair[2];
  pair[0]              = fs_buf_attr_default(prev_owner);
  pair[0].layout       = op->input_a->layout != FS_LAYOUT_ANY ? op->input_a->layout : pair[0].layout;
  pair[0].layout_mask  = (pair[0].layout != FS_LAYOUT_ANY) ? FS_LAYOUT_BIT(pair[0].layout) : 0u;
  pair[0].coherency    = op->input_a->coherency != FS_COHERENCY_ANY ? op->input_a->coherency : pair[0].coherency;
  pair[0].coherency_mask = (pair[0].coherency != FS_COHERENCY_ANY) ? FS_COHERENCY_BIT(pair[0].coherency) : 0u;
  if (op->input_a->min_align > 0u) {
    pair[0].min_align = op->input_a->min_align;
  }
  if (op->input_a->stride_align > 0u) {
    pair[0].stride_align = op->input_a->stride_align;
  }

  pair[1] = fs_buf_attr_default(target_dev);
  if (op->input_layout_req != FS_LAYOUT_ANY) {
    pair[1].layout      = op->input_layout_req;
    pair[1].layout_mask = FS_LAYOUT_BIT(op->input_layout_req);
  }

  fs_buf_reconciled_t rec;
  int                 zc_ok = 1;
  if (fs_dmabuf_reconcile(pair, 2u, &rec, &zc_ok) != FS_OK) {
    zc_ok = 0;
  }
  if (!zc_ok && out_extra_copy_us) {
    const double bw_gbps = topo->devices[target_dev].mem_bw_gbps > 1.0f
                               ? static_cast<double>(topo->devices[target_dev].mem_bw_gbps)
                               : 20.0;
    const double sz = static_cast<double>(op->input_a->size > 0u ? op->input_a->size : 4096u);
    /* Upfront layout-convert + bounce-copy cost (e.g. tiled PBE -> linear TPU) */
    *out_extra_copy_us = static_cast<float>((2.0 * sz / (bw_gbps * 1e9)) * 1e6 + 65.0);
  }
  return zc_ok;
}

bool fs_ops_independent_internal(const fs_op_desc_t* a, const fs_op_desc_t* b) {
  const fs_dmabuf_t* lhs[] = {a->input_a, a->input_b, a->input_c, a->input_d, a->output};
  const fs_dmabuf_t* rhs[] = {b->input_a, b->input_b, b->input_c, b->input_d, b->output};
  const auto         ranges_overlap = [](uint64_t x, uint64_t xn, uint64_t y, uint64_t yn) {
    return x < y ? y - x < xn : x - y < yn;
  };
  for (const fs_dmabuf_t* x : lhs) {
    for (const fs_dmabuf_t* y : rhs) {
      if (!x || !y) continue;
      if ((x->flags & y->flags & FS_BUF_IMMUTABLE_WEIGHT) != 0u) continue;
      if (x == y || x->buf_id == y->buf_id) return false;
      /* Two descriptors may still alias one allocation. */
      if (x->dmabuf_fd >= 0 && x->dmabuf_fd == y->dmabuf_fd &&
          ranges_overlap(x->offset, x->size, y->offset, y->size)) {
        return false;
      }
      if (x->host_ptr && y->host_ptr &&
          ranges_overlap(reinterpret_cast<uintptr_t>(x->host_ptr), x->size,
                         reinterpret_cast<uintptr_t>(y->host_ptr), y->size)) {
        return false;
      }
    }
  }
  return true;
}

std::vector<fs_calendar_step> fs_calendar_resolve_internal(const fs_context_t*          ctx,
                                                           const fs_thermal_calendar_t* calendar,
                                                           const fs_topology_t&         topo,
                                                           const fs_op_desc_t*          ops,
                                                           uint32_t                     num_ops) {
  std::vector<fs_calendar_step> steps(num_ops,
                                      fs_calendar_step{FS_DEV_NONE, FS_CORE_TIER_ANY, false, false});
  if (!fs_calendar_active_internal(calendar, topo.profile)) {
    return steps;
  }
  const uint32_t threshold =
      topo.prefill_m_threshold > 0u ? topo.prefill_m_threshold : FS_DEFAULT_PREFILL_M;
  const auto usable = [&](fs_dev_t dev, const fs_op_desc_t& op) {
    return topo.devices[dev].available && fs_backend_supports_op_internal(ctx, dev, &op);
  };

  for (const fs_phase_t phase : {FS_PHASE_PREFILL, FS_PHASE_DECODE}) {
    const auto in_phase = [&](uint32_t i) {
      return i < num_ops && fs_calendar_phase_internal(&ops[i], threshold) == phase;
    };
    /* A split only pays off if some FFN has work to overlap with. */
    bool chunked = false;
    for (uint32_t i = 0; i < num_ops && !chunked; ++i) {
      chunked = in_phase(i) && ops[i].type == FS_OP_SWIGLU && i + 1u < num_ops &&
                ops[i + 1u].type != FS_OP_SWIGLU && fs_ops_independent_internal(&ops[i], &ops[i + 1u]);
    }

    /* The largest FFN decides the bucket for the rest of its phase. */
    fs_dispatch_hint_t anchor;
    double             anchor_gmac = -1.0;
    for (uint32_t i = 0; i < num_ops; ++i) {
      if (!in_phase(i)) continue;
      steps[i].covered = true;
      if (ops[i].type != FS_OP_SWIGLU) continue;
      fs_dispatch_hint_t hint;
      bool found = chunked &&
                   fs_calendar_lookup_internal(calendar, &ops[i], phase, FS_CALENDAR_CHUNK, &hint) &&
                   usable(hint.ffn_dev, ops[i]) && topo.devices[hint.companion_dev].available;
      found = found ||
              (fs_calendar_lookup_internal(calendar, &ops[i], phase, FS_CALENDAR_SINGLE, &hint) &&
               usable(hint.ffn_dev, ops[i]));
      if (!found) continue;
      steps[i].dev     = hint.ffn_dev;
      steps[i].overlap = hint.chunk_tokens != 0u;
      steps[i].tier    = fs_dev_is_cpu(hint.ffn_dev) ? hint.cpu_tier : FS_CORE_TIER_ANY;
      const double gmac = fs_op_gmac_internal(&ops[i]);
      if (gmac > anchor_gmac) {
        anchor      = hint;
        anchor_gmac = gmac;
      }
    }
    for (uint32_t i = 0; i < num_ops; ++i) {
      if (!in_phase(i) || ops[i].type == FS_OP_SWIGLU) continue;
      fs_dispatch_hint_t hint;
      if (anchor_gmac >= 0.0) {
        hint = anchor;
      } else if (!fs_calendar_lookup_internal(calendar, &ops[i], phase, FS_CALENDAR_SINGLE, &hint)) {
        continue;
      }
      if (!usable(hint.companion_dev, ops[i])) continue;
      steps[i].dev  = hint.companion_dev;
      steps[i].tier = fs_dev_is_cpu(hint.companion_dev) ? hint.cpu_tier : FS_CORE_TIER_ANY;
    }
  }
  return steps;
}

extern "C" {

fs_status_t fs_plan_create(fs_context_t*       ctx,
                           const fs_op_desc_t* ops,
                           uint32_t            num_ops,
                           fs_plan_t**         out_plan) {
  if (out_plan) {
    *out_plan = nullptr;
  }
  if (!ctx || !ops || num_ops == 0u || !out_plan) {
    return FS_ERR_INVALID_ARG;
  }

  auto* plan = static_cast<fs_plan_t*>(std::calloc(1u, sizeof(fs_plan_t)));
  if (!plan) {
    return FS_ERR_NO_MEMORY;
  }
  plan->steps = static_cast<fs_plan_step_t*>(std::calloc(num_ops, sizeof(fs_plan_step_t)));
  if (!plan->steps) {
    std::free(plan);
    return FS_ERR_NO_MEMORY;
  }
  plan->num_steps = num_ops;

  fs_topology_t                topo;
  const fs_thermal_calendar_t* calendar;
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    topo     = ctx->topo;
    calendar = ctx->calendar;
  }
  const std::vector<fs_calendar_step> routes =
      fs_calendar_resolve_internal(ctx, calendar, topo, ops, num_ops);
  const float continuity_bonus =
      ctx->config.continuity_bonus_us > 0.0f ? ctx->config.continuity_bonus_us : 45.0f;

  /* Track simulated buffer ownership across multi-op pipelines */
  std::unordered_map<uint64_t, fs_dev_t> sim_owner;
  uint32_t htp_load[2] = {0u, 0u};

  for (uint32_t i = 0; i < num_ops; ++i) {
    const fs_op_desc_t& op   = ops[i];
    fs_plan_step_t&     step = plan->steps[i];
    step.op_index            = i;

    fs_dev_t prev_owner = FS_DEV_NONE;
    if (op.input_a) {
      if (num_ops > 1u && !sim_owner.empty()) {
        auto it = sim_owner.find(op.input_a->buf_id);
        prev_owner = (it != sim_owner.end()) ? it->second : op.input_a->owner_dev;
      } else {
        prev_owner = op.input_a->owner_dev;
      }
    }
    step.prev_input_owner = prev_owner;

    const fs_dev_t ideal_dev = fs_primary_ideal_device(&topo, &op);
    fs_dev_t       chosen    = FS_DEV_NONE;
    double         best_cost = std::numeric_limits<double>::infinity();
    float          best_comp = 0.0f;
    float          best_ho   = 0.0f;
    float          best_mj   = 0.0f;
    int            best_zc   = 1;
    const char*    reason    = "cost_model";

    /* 1. Explicit device override, then the calibrated schedule table */
    const bool forced = (op.route_flags & FS_ROUTE_FORCE_DEVICE) != 0u;
    if (forced || routes[i].dev != FS_DEV_NONE) {
      if (!forced) {
        chosen = routes[i].dev;
      } else if (!fs_dev_is_valid(op.preferred_dev) || !topo.devices[op.preferred_dev].available ||
          !fs_backend_supports_op_internal(ctx, op.preferred_dev, &op)) {
        fs_set_error(ctx, "forced device %s unavailable or unsupported for op %u (%s)",
                     fs_dev_name(op.preferred_dev), i, fs_op_type_name(op.type));
        fs_plan_destroy(plan);
        return FS_ERR_NO_BACKEND;
      } else {
        chosen = op.preferred_dev;
      }
      const fs_dev_info_t& di       = topo.devices[chosen];
      float                extra_us = 0.0f;
      best_zc   = fs_check_handoff_reconcile(&topo, &op, prev_owner, chosen, &extra_us);
      float watts;
      best_comp = fs_estimate_op_internal(ctx, &di, &op, topo.prefill_m_threshold, &watts);
      const float base_ho_us = fs_topology_handoff_us(&topo, prev_owner, chosen);
      best_ho                = (prev_owner != FS_DEV_NONE && prev_owner != chosen)
                                   ? (base_ho_us + extra_us)
                                   : 0.0f;
      best_mj           = (best_comp * 1e-6f) * watts * 1000.0f;
      reason            = !best_zc            ? "layout_convert_copy"
                          : forced            ? "forced_override"
                          : routes[i].overlap ? "calendar_overlap"
                                              : "calendar";
    } else {
      /* 2. Evaluate all online backends supporting this op. Devices the table
       * excludes come second and are scored only if nothing else can run it. */
      for (int d = FS_DEV_TPU; d < 2 * FS_DEV_COUNT; ++d) {
        const fs_dev_t       dev = static_cast<fs_dev_t>(d % FS_DEV_COUNT);
        const fs_dev_info_t& di  = topo.devices[dev];
        const bool last_resort   = routes[i].covered && fs_calendar_excludes_internal(calendar, dev);
        if (d == FS_DEV_COUNT && chosen != FS_DEV_NONE) {
          break;
        }
        if (!di.available || last_resort != (d >= FS_DEV_COUNT)) {
          continue;
        }
        if (!fs_backend_supports_op_internal(ctx, dev, &op)) {
          continue;
        }

        float watts;
        const float comp_us = fs_estimate_op_internal(ctx, &di, &op, topo.prefill_m_threshold, &watts);
        const int   needs_ho =
            (prev_owner != FS_DEV_NONE && prev_owner != dev) ? 1 : 0;
        float       extra_copy_us = 0.0f;
        const int   zc_ok =
            needs_ho ? fs_check_handoff_reconcile(&topo, &op, prev_owner, dev, &extra_copy_us)
                     : 1;
        const float dir_ho_us = needs_ho ? fs_topology_handoff_us(&topo, prev_owner, dev) : 0.0f;
        const float ho_us     = needs_ho ? (dir_ho_us + extra_copy_us) : 0.0f;
        const float energy_mj = (comp_us * 1e-6f) * watts * 1000.0f;

        /* Score combines compute + directional handoff + energy, phase bias, then copy cost */
        double score = static_cast<double>(comp_us) + static_cast<double>(dir_ho_us);
        if ((op.route_flags & FS_ROUTE_PREFER_LOW_POWER) != 0u) {
          score += static_cast<double>(energy_mj) * 120.0;
        } else {
          score += static_cast<double>(energy_mj) * 15.0;
        }

        /* Strong architectural phase bias when the ideal device family is online.
         * Both Hexagon HTPs share decode affinity; a 1 us bias keeps them
         * balanced without ever outweighing the GPU/CPU gap. */
        const int ideal_family = (dev == ideal_dev) || (fs_dev_is_htp(ideal_dev) && fs_dev_is_htp(dev));
        if (ideal_family) {
          score *= 0.72;
        }
        if (fs_dev_is_htp(dev)) {
          const uint32_t mine  = (dev == FS_DEV_HTP0) ? htp_load[0] : htp_load[1];
          const uint32_t other = (dev == FS_DEV_HTP0) ? htp_load[1] : htp_load[0];
          if (mine > other) {
            score += 1.0;
          }
        }

        /* Layout-convert / host bounce copy penalty is never discounted by phase affinity */
        score += static_cast<double>(extra_copy_us);

        /* Zero-copy continuity bonus prevents ping-ponging across accelerators */
        const int allow_continuity =
            (op.route_flags & FS_ROUTE_NO_CONTINUITY_BONUS) == 0u &&
            prev_owner != FS_DEV_NONE && prev_owner == dev &&
            (!fs_dev_is_cpu(dev) || op.type == FS_OP_ATTN_SOFTMAX || op.type == FS_OP_ROPE ||
             op.type == FS_OP_RMS_NORM || op.type == FS_OP_ELEMENTWISE);
        if (allow_continuity) {
          score -= static_cast<double>(continuity_bonus);
        }

        /* Optional soft hint */
        if (op.preferred_dev == dev) {
          score -= 5.0;
        }

        if (!std::isnan(score) && (chosen == FS_DEV_NONE || score < best_cost)) {
          best_cost = score;
          chosen    = dev;
          best_comp = comp_us;
          best_ho   = ho_us;
          best_mj   = energy_mj;
          best_zc   = zc_ok;
        }
      }

      if (chosen == FS_DEV_NONE) {
        fs_set_error(ctx, "no available backend supports op %u (%s)", i, fs_op_type_name(op.type));
        fs_plan_destroy(plan);
        return FS_ERR_NO_BACKEND;
      }

      if (!best_zc) {
        reason = "layout_convert_copy";
      } else if (chosen != ideal_dev && !topo.devices[ideal_dev].available) {
        step.degraded = 1;
        plan->degraded_ops++;
        reason = "degraded_fallback";
      } else if (routes[i].covered) {
        reason = "calendar_fallback"; /* No usable row for this op */
      } else if (prev_owner == chosen && (op.route_flags & FS_ROUTE_NO_CONTINUITY_BONUS) == 0u &&
                 chosen != ideal_dev) {
        reason = "continuity_keep";
      } else if (op.type == FS_OP_ATTN_SOFTMAX && op.phase == FS_PHASE_PREFILL &&
                 op.m_dim >= topo.prefill_m_threshold && chosen == FS_DEV_GPU_VK) {
        reason = "prefill_attn_gpu";
      } else if (op.type == FS_OP_ATTN_SOFTMAX) {
        reason = "cpu_control_attn";
      } else if (op.type == FS_OP_PREFILL_GEMM ||
                 (op.type == FS_OP_GEMM && op.m_dim >= topo.prefill_m_threshold)) {
        reason = "prefill_gpu";
      } else if (op.type == FS_OP_DECODE_GEMV || op.type == FS_OP_SWIGLU ||
                 (op.type == FS_OP_GEMM && op.m_dim < topo.prefill_m_threshold)) {
        reason = fs_dev_is_htp(chosen) ? "decode_htp" : "decode_tpu";
      } else if (op.type == FS_OP_VISION_CONV) {
        reason = "vision_gpu";
      } else if (op.type == FS_OP_ELEMENTWISE && chosen == FS_DEV_TPU) {
        reason = "tpu_spline";
      } else {
        reason = fs_dev_is_cpu(chosen) ? "cpu_control_attn" : "cost_model";
      }
    }

    const int req_handoff = (prev_owner != FS_DEV_NONE && prev_owner != chosen) ? 1 : 0;
    const int zero_copy   = req_handoff ? best_zc : 1;

    step.assigned_dev     = chosen;
    step.requires_handoff = req_handoff;
    step.zero_copy        = zero_copy;
    step.est_compute_us   = best_comp;
    step.est_handoff_us   = best_ho;
    step.est_total_us     = best_comp + best_ho;
    step.est_energy_mj    = best_mj;
    std::snprintf(step.reason, sizeof(step.reason), "%s", reason);
    if (chosen == FS_DEV_HTP0) {
      htp_load[0]++;
    } else if (chosen == FS_DEV_HTP1) {
      htp_load[1]++;
    }

    plan->total_est_us        += step.est_total_us;
    plan->total_est_energy_mj += step.est_energy_mj;
    if (req_handoff) {
      if (zero_copy) {
        plan->planned_zero_copy_handoffs++;
      } else {
        plan->planned_fallback_copies++;
      }
    }

    /* Update simulated ownership for subsequent pipeline stages */
    if (num_ops > 1u) {
      if (op.input_a && (op.input_a->flags & FS_BUF_IMMUTABLE_WEIGHT) == 0u) {
        sim_owner[op.input_a->buf_id] = chosen;
      }
      if (op.output) {
        sim_owner[op.output->buf_id] = chosen;
      }
    }
  }

  *out_plan = plan;
  return FS_OK;
}

void fs_plan_destroy(fs_plan_t* plan) {
  if (!plan) {
    return;
  }
  std::free(plan->steps);
  std::free(plan);
}

} /* extern "C" */
