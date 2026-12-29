#define _POSIX_C_SOURCE 200809L
/*
 * Strict C11 ABI verification test for freesched.h and ggml_freesilicon.h.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"
#include "freesched/fs_cell_router.h"
#include "fs_android_ahb_nnapi.h"
#include "fs_iova_pool.h"
#include "fs_moe_stream.h"
#include "fs_android_sdk.h"
#include "fs_route_replay.h"
#include "fs_thermal_calendar.h"
#include "ggml_freesilicon.h"
#include "pocketcoder_runner.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(fs_block_q8_0_t) == 34u, "fs_block_q8_0_t must be 34 bytes");
_Static_assert(sizeof(fs_block_q4_0_t) == 18u, "fs_block_q4_0_t must be 18 bytes");
_Static_assert(sizeof(fs_block_q4_k_t) == 144u, "fs_block_q4_k_t must be 144 bytes");
_Static_assert(FS_ACT_SILU == 4, "FS_ACT_SILU must match libfreetpu FREETPU_ACT_SILU");
_Static_assert(FS_ACT_GELU == 5, "FS_ACT_GELU must match libfreetpu FREETPU_ACT_GELU");

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

int main(void) {
  fs_topology_t topo;
  CHECK(fs_topology_probe(FS_PROFILE_PIXEL10_LAGUNA, &topo) == FS_OK);
  CHECK(strcmp(topo.soc_name, "laguna") == 0);
  CHECK(fs_topology_has_device(&topo, FS_DEV_TPU) == 1);
  CHECK(fs_topology_has_device(&topo, FS_DEV_GPU_VK) == 1);
  CHECK(fs_topology_has_device(&topo, FS_DEV_CPU_NEON) == 1);
  CHECK(fs_topology_has_device(&topo, FS_DEV_CPU_SME2) == 0);

  fs_topology_t iq;
  CHECK(fs_topology_probe(FS_PROFILE_QCOM_IQ9075, &iq) == FS_OK);
  CHECK(strcmp(iq.soc_name, "iq9075") == 0);
  CHECK(strcmp(fs_profile_name(FS_PROFILE_QCOM_IQ9075), "iq9075") == 0);
  CHECK(iq.unified_ram_bytes == FS_QCOM_IQ9075_RAM_BYTES);
  CHECK((iq.global_caps & FS_CAP_INLINE_ECC) != 0u);
  CHECK((iq.global_caps & FS_CAP_EDGETPU_MAP_DMABUF) == 0u);
  CHECK(fs_topology_has_device(&iq, FS_DEV_GPU_VK) == 1);
  CHECK(fs_topology_has_device(&iq, FS_DEV_HTP0) == 1);
  CHECK(fs_topology_has_device(&iq, FS_DEV_HTP1) == 1);
  CHECK(fs_topology_has_device(&iq, FS_DEV_TPU) == 0);
  CHECK(fs_topology_has_device(&iq, FS_DEV_CPU_SME2) == 0);
  CHECK(strcmp(iq.devices[FS_DEV_GPU_VK].name, "Adreno 663 (Vulkan)") == 0);
  CHECK(strcmp(iq.devices[FS_DEV_HTP0].name, "Hexagon HTP0") == 0);
  CHECK(strcmp(iq.devices[FS_DEV_HTP1].name, "Hexagon HTP1") == 0);
  CHECK(strcmp(fs_dev_name(FS_DEV_HTP0), "HTP0") == 0);
  CHECK(strcmp(fs_dev_name(FS_DEV_HTP1), "HTP1") == 0);

  /* Adversarial: invalid profile IDs must fail closed, never alias to a real profile. */
  CHECK((FS_QCOM_IQ9075_RAM_BYTES >> 32) != 0ULL);
  CHECK(fs_topology_probe((fs_hw_profile_t)99, &iq) == FS_ERR_INVALID_ARG);
  CHECK(fs_topology_probe((fs_hw_profile_t)-1, &iq) == FS_ERR_INVALID_ARG);
  CHECK(fs_topology_probe(FS_PROFILE_QCOM_IQ9075, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fs_topology_has_device(&iq, (fs_dev_t)99) == 0);
  CHECK(fs_topology_has_device(NULL, FS_DEV_GPU_VK) == 0);
  CHECK(strcmp(fs_dev_name((fs_dev_t)99), "UNKNOWN") == 0);
  CHECK(strcmp(fs_profile_name((fs_hw_profile_t)99), "unknown") == 0);

  /* Adversarial: every public IQ-9075 alias resolves via the environment. */
  CHECK(setenv("FREESCHED_PROFILE", "qcs9075", 1) == 0);
  fs_topology_t via_alias;
  CHECK(fs_topology_probe(FS_PROFILE_AUTO, &via_alias) == FS_OK);
  CHECK(via_alias.profile == FS_PROFILE_QCOM_IQ9075);
  CHECK(setenv("FREESCHED_PROFILE", "qcom-iq9075", 1) == 0);
  CHECK(fs_topology_probe(FS_PROFILE_AUTO, &via_alias) == FS_OK);
  CHECK(via_alias.profile == FS_PROFILE_QCOM_IQ9075);
  CHECK(unsetenv("FREESCHED_PROFILE") == 0);

  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL11_MALIBU;

  fs_context_t* ctx = NULL;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  CHECK(ctx != NULL);
  CHECK(fs_context_is_mock(ctx) == 1);

  const fs_topology_t* live_topo = fs_context_topology(ctx);
  CHECK(live_topo != NULL);
  CHECK(strcmp(live_topo->soc_name, "malibu") == 0);
  CHECK(fs_topology_has_device(live_topo, FS_DEV_CPU_SME2) == 1);

  fs_dmabuf_t* buf_a = NULL;
  fs_dmabuf_t* buf_b = NULL;
  fs_dmabuf_t* buf_c = NULL;
  CHECK(fs_buffer_alloc(ctx, 32u * sizeof(float), FS_DEV_CPU_SME2, FS_BUF_ZERO_INIT, &buf_a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 4u * 32u * sizeof(float), FS_DEV_TPU,
                        FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &buf_b) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 4u * sizeof(float), FS_DEV_TPU, FS_BUF_ZERO_INIT, &buf_c) == FS_OK);

  float* a = (float*)buf_a->host_ptr;
  float* b = (float*)buf_b->host_ptr;
  for (uint32_t k = 0; k < 32u; ++k) {
    a[k] = 1.0f;
  }
  for (uint32_t n = 0; n < 4u; ++n) {
    for (uint32_t k = 0; k < 32u; ++k) {
      b[n * 32u + k] = (float)(n + 1u);
    }
  }

  fs_op_desc_t op;
  memset(&op, 0, sizeof(op));
  op.type         = FS_OP_DECODE_GEMV;
  op.phase        = FS_PHASE_DECODE;
  op.m_dim        = 1u;
  op.k_dim        = 32u;
  op.n_dim        = 4u;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_F32;
  op.input_a      = buf_a;
  op.input_b      = buf_b;
  op.output       = buf_c;

  fs_plan_step_t step;
  CHECK(fs_execute_op(ctx, &op, &step) == FS_OK);
  CHECK(step.assigned_dev == FS_DEV_TPU);
  CHECK(step.requires_handoff == 1);
  CHECK(step.zero_copy == 1);

  float* out = (float*)buf_c->host_ptr;
  for (uint32_t n = 0; n < 4u; ++n) {
    CHECK(out[n] == (float)(32u * (n + 1u)));
  }

  fs_telemetry_t tel;
  CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
  CHECK(tel.zero_copy_handoffs >= 1u);
  CHECK(tel.fallback_copies == 0u);
  CHECK(tel.tpu_ops == 1u);

  fs_buffer_release(ctx, buf_a);
  fs_buffer_release(ctx, buf_b);
  fs_buffer_release(ctx, buf_c);

  /* Verify C11 NvSciBuf-style upfront buffer reconciliation */
  fs_buf_attr_t attrs[3];
  attrs[0] = fs_buf_attr_default(FS_DEV_GPU_VK);
  attrs[1] = fs_buf_attr_default(FS_DEV_TPU);
  attrs[2] = fs_buf_attr_default(FS_DEV_CPU_SME2);
  fs_buf_reconciled_t rec;
  int                 zc_ok = 0;
  CHECK(fs_dmabuf_reconcile(attrs, 3u, &rec, &zc_ok) == FS_OK);
  CHECK(zc_ok == 1);
  CHECK(rec.zero_copy_compatible == 1);
  CHECK(rec.min_align == 128u);
  CHECK(rec.stride_align == 64u);
  CHECK(rec.layout == FS_LAYOUT_LINEAR);
  CHECK(rec.coherency == FS_COHERENCY_NON_COHERENT);
  CHECK(rec.requires_dma_sync == 1);

  fs_dmabuf_t* rec_buf = NULL;
  CHECK(fs_buffer_alloc_reconciled(ctx, 256u, attrs, 3u, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT,
                                   &rec_buf, NULL) == FS_OK);
  CHECK(rec_buf != NULL);
  CHECK(rec_buf->zero_copy_compatible == 1);
  CHECK(rec_buf->min_align == 128u);
  CHECK(fs_buffer_dma_sync(ctx, rec_buf, FS_DMA_SYNC_END | FS_DMA_SYNC_RW) == FS_OK);
  CHECK(rec_buf->dma_sync_count == 1u);
  fs_fence_t sf = fs_fence_init(FS_DEV_GPU_VK);
  CHECK(fs_buffer_export_sync_file(ctx, rec_buf, FS_DMA_SYNC_RW, &sf) == FS_OK);
  CHECK(sf.state == FS_FENCE_SIGNALED);
  fs_fence_close(&sf);
  fs_buffer_release(ctx, rec_buf);

  /* Verify C11 optional backend adapter registration & telemetry APIs */
  fs_freetpu_config_t ob_cfg = fs_freetpu_config_default();
  CHECK(ob_cfg.enable_freetile == 1);
  CHECK(ob_cfg.perf_mode == 5u);
  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  CHECK(fs_backend_register_freetpu(ctx, &ob_cfg) == FS_OK);
  fs_freetpu_profile_t ob_prof;
  CHECK(fs_backend_freetpu_get_profile(ctx, &ob_prof) == FS_OK);
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg) == FS_OK);

  fs_context_destroy(ctx);

  /* Verify ggml_freesilicon C11 init/free seam and direct SME2 bridge */
  ggml_fs_backend_t* gg = ggml_fs_backend_init(&cfg);
  CHECK(gg != NULL);
  CHECK(strcmp(ggml_fs_backend_name(gg), "FreeSilicon") == 0);
  CHECK(ggml_fs_backend_is_mock(gg) == 1);
  ggml_fs_backend_free(gg);
  {
    const int    sme2_ok = ggml_fs_sme2_available();
    const size_t svl     = ggml_fs_sme2_svl_bytes();
    CHECK(sme2_ok == 0 || (sme2_ok == 1 && svl >= 16u));
    float w_f32[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float x_f32[2] = {5.0f, 6.0f};
    float y_f32[2] = {0.0f, 0.0f};
    CHECK(ggml_fs_mul_mat_sme2(w_f32, FS_DTYPE_F32, 0u, x_f32, FS_DTYPE_F32, 0u, y_f32,
                               FS_DTYPE_F32, 0u, 1u, 2u, 2u, 1u) == FS_OK);
    CHECK(fabsf(y_f32[0] - 17.0f) < 1e-5f && fabsf(y_f32[1] - 39.0f) < 1e-5f);
  }

  /* Verify pocketcoder_runner C11 ABI types & graph config */
  pc_graph_config_t pc_cfg = pc_graph_config_default();
  CHECK(pc_cfg.hidden_dim == 2304u);
  CHECK(pc_cfg.expert_ffn_dim == 1152u);
  CHECK(pc_cfg.perf_mode == 5u);
  CHECK(pc_cfg.require_tpu_hw == 0);
  CHECK(pc_ggml_type_block_elems(PC_GGML_TYPE_IQ4_XS) == 256u);
  CHECK(pc_ggml_type_block_bytes(PC_GGML_TYPE_IQ4_XS) == 136u);

  /* Verify fs_moe_stream C11 ABI defaults & METH-01 helper */
  fs_moe_stream_config_t moe_cfg = fs_moe_stream_config_default();
  CHECK(moe_cfg.slot_count == FS_MOE_DEFAULT_SLOTS);
  CHECK(moe_cfg.miss_tile_max == FS_MOE_MISS_TILE_MAX);
  fs_kv_slack_config_t kv_cfg = fs_kv_slack_config_default();
  CHECK(kv_cfg.window_size == 1024u);
  CHECK(kv_cfg.slack_k == 16u);
  const float ref_l[4] = {1.0f, 3.0f, 0.5f, -1.0f};
  fs_meth01_parity_t m01;
  CHECK(fs_compute_meth01_parity(ref_l, ref_l, 4u, 1u, &m01) == FS_OK);
  CHECK(m01.top1_exact_match == 1);
  CHECK(m01.delta_nll == 0.0);

  /* Verify generation-safe slot retirement C11 ABI (#18): token structs are
   * plain C11 and NULL-streamer calls fail cleanly without publishing. */
  fs_slot_reservation_t retire_res;
  fs_io_token_t         retire_tok;
  fs_slot_lease_t       retire_lease;
  memset(&retire_res, 0, sizeof(retire_res));
  memset(&retire_tok, 0, sizeof(retire_tok));
  memset(&retire_lease, 0, sizeof(retire_lease));
  CHECK(fs_moe_streamer_reserve_expert(NULL, 0u, 0, &retire_res, &retire_tok) ==
        FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_complete_io(NULL, &retire_tok, FS_OK) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_retire_io(NULL, &retire_tok) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_cancel_reservation(NULL, &retire_res) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_evict_expert(NULL, 0u) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_acquire_accel_lease(NULL, &retire_res, &retire_lease) ==
        FS_ERR_INVALID_ARG);

  /* Verify fs_route_replay C11 ABI defaults, enums & built-in SHA-256 */
  fs_route_replay_config_t rr_cfg = fs_route_replay_config_default();
  CHECK(rr_cfg.slot_count == FS_MOE_DEFAULT_SLOTS);
  CHECK(rr_cfg.io_op == FS_REPLAY_IO_PREAD);
  CHECK(strcmp(fs_exec_lane_name(FS_LANE_ADB_SHELL), "adb_shell") == 0);
  CHECK(strcmp(fs_exec_lane_name(FS_LANE_TERMUX_APP), "termux_app") == 0);
  CHECK(strcmp(fs_cache_state_name(FS_CACHE_FADVISE_DONTNEED), "fadvise_dontneed") == 0);
  CHECK(strcmp(fs_storage_class_name(FS_STORAGE_SAF_FD), "saf_fd") == 0);
  fs_sha256_ctx_t sha;
  fs_sha256_init(&sha);
  fs_sha256_update(&sha, "abc", 3u);
  uint8_t dig[FS_SHA256_DIGEST_SIZE];
  char    hex[FS_SHA256_HEX_SIZE];
  fs_sha256_final(&sha, dig);
  fs_sha256_hex(dig, hex);
  CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

  /* Verify fs_android_sdk C11 ABI (#19) */
  CHECK(fs_android_sdk_abi_version() == ((FS_ANDROID_SDK_ABI_MAJOR << 16) | FS_ANDROID_SDK_ABI_MINOR));
  fs_android_config_t a_cfg = fs_android_config_default();
  CHECK(a_cfg.slot_count == 24u && a_cfg.io_threads == 4u);
  CHECK(FS_ANDROID_SDK_PAGE_SIZE_16K == 16384u);
  CHECK(fs_android_session_open(NULL, NULL, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_read(NULL, 0u, NULL, 0u, NULL) == FS_ERR_INVALID_ARG);
  fs_android_session_close(NULL);

  /* Verify pure C11 ABI for generic thermal power & directional handoff helpers */
  CHECK(cfg.junction_temp_c == 0.0f);
  CHECK(cfg.iif_kthread_quirk == 0);
  CHECK(cfg.iif_kthread_penalty_us == 0.0f);
  fs_topology_t malibu_t;
  CHECK(fs_topology_probe(FS_PROFILE_PIXEL11_MALIBU, &malibu_t) == FS_OK);
  const fs_device_info_t* tpu_info = &malibu_t.devices[FS_DEV_TPU];
  CHECK(tpu_info->thermal_model.kind == FS_THERMAL_NONE);
  CHECK(fabsf(fs_eval_device_watts(tpu_info, 75.0f) - tpu_info->typical_watts) < 1e-6f);
  CHECK(fabsf(fs_topology_handoff_us(&malibu_t, FS_DEV_GPU_VK, FS_DEV_TPU) -
              tpu_info->handoff_overhead_us) < 1e-6f);

  fs_thermal_power_model_t syn_lin;
  memset(&syn_lin, 0, sizeof(syn_lin));
  syn_lin.kind       = FS_THERMAL_LINEAR;
  syn_lin.p_dyn_w    = 2.0f;
  syn_lin.p_leak0_w  = 0.5f;
  syn_lin.coeff      = 0.05f;
  syn_lin.ref_temp_c = 40.0f;
  CHECK(fs_topology_set_device_thermal_model(&malibu_t, FS_DEV_TPU, &syn_lin, 60.0f) == FS_OK);
  CHECK(fabsf(fs_eval_device_watts(&malibu_t.devices[FS_DEV_TPU], 0.0f) - 2.5f) < 1e-5f);
  CHECK(fabsf(fs_eval_device_watts(&malibu_t.devices[FS_DEV_TPU], 60.0f) - 3.5f) < 1e-5f);
  CHECK(fs_topology_set_handoff_us(&malibu_t, FS_DEV_TPU, FS_DEV_GPU_VK, 4.0f) == FS_OK);
  CHECK(fabsf(fs_topology_handoff_us(&malibu_t, FS_DEV_TPU, FS_DEV_GPU_VK) - 4.0f) < 1e-5f);

  const float buses[] = {48.0f, 21.0f, 35.0f};
  const float invalid_buses[] = {48.0f, NAN};
  CHECK(fs_eval_serial_bus_bw_gbps(buses, 3u) == 21.0f);
  CHECK(fs_eval_serial_bus_bw_gbps(buses, 0u) == 0.0f);
  CHECK(fs_eval_serial_bus_bw_gbps(invalid_buses, 2u) == 0.0f);
  CHECK(fs_eval_serial_bus_bw_gbps(NULL, 3u) == 0.0f);

  fs_dev_info_t synthetic = {0};
  fs_opp_point_t selected = {0};
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_PEAK, 0, &selected) == -1);
  synthetic.peak_gflops_fp16 = 400.0f;
  synthetic.peak_tops_int8 = 0.8f;
  synthetic.mem_bw_gbps = 40.0f;
  synthetic.typical_watts = 5.5f;
  synthetic.opp_count = 4u;
  synthetic.opp_table[0] = (fs_opp_point_t){.freq_mhz = 100u, .fp16_gflops = 70.0f, .watts = 0.8f};
  synthetic.opp_table[1] = (fs_opp_point_t){
      .freq_mhz = 200u, .mem_bw_gbps = 50.0f, .watts = 1.2f, .fabric_watts = 0.2f,
      .serial_bus_count = 3u, .serial_bus_bw_gbps = {48.0f, 21.0f, 35.0f}};
  synthetic.opp_table[2] = (fs_opp_point_t){.freq_mhz = 300u, .watts = 2.7f};
  synthetic.opp_table[3] = (fs_opp_point_t){.freq_mhz = 400u, .fabric_watts = 0.5f};
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_PEAK, 0, &selected) == 3);
  CHECK(selected.fp16_gflops == 400.0f && selected.watts == 5.5f);
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_EFFICIENCY, 0, &selected) == 1);
  CHECK(selected.freq_mhz == 200u && selected.mem_bw_gbps == 21.0f);
  CHECK(selected.fp16_gflops == 200.0f && selected.int8_gops == 400.0f);
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_BALANCED, 0, &selected) == 2);
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_PEAK, 1, &selected) == 0);
  synthetic.opp_table[1].serial_bus_bw_gbps[0] = 0.0f;
  CHECK(fs_select_opp_point(&synthetic, FS_OPP_POLICY_PEAK, 0, &selected) == -1);

  fs_topology_t bridge_topo = {0};
  fs_handoff_policy_t bridge = {0};
  CHECK(fs_select_sync_bridge(&bridge_topo, FS_DEV_GPU_VK, FS_DEV_TPU) == FS_SYNC_BRIDGE_IIF_TIMER);
  bridge.iif_kthread_quirk = 1;
  CHECK(fs_topology_set_handoff_policy(&bridge_topo, &bridge) == FS_OK);
  CHECK(fs_select_sync_bridge(&bridge_topo, FS_DEV_GPU_VK, FS_DEV_TPU) == FS_SYNC_BRIDGE_SYNC_FILE);
  bridge.sync_bridge_mode = FS_SYNC_BRIDGE_IIF_KTHREAD;
  CHECK(fs_topology_set_handoff_policy(&bridge_topo, &bridge) == FS_OK);
  CHECK(fs_select_sync_bridge(&bridge_topo, FS_DEV_GPU_VK, FS_DEV_TPU) == FS_SYNC_BRIDGE_IIF_KTHREAD);

  /* Verify pure C11 ABI for fs_iova_pool (upfront pinning, fence-drain & coherency policy) */
  fs_iova_pool_config_t ip_cfg = fs_iova_pool_config_default();
  CHECK(ip_cfg.slot_count == 4u && ip_cfg.slot_bytes == 65536u);
  CHECK(ip_cfg.cacheability == FS_CACHE_CACHED);
  CHECK(ip_cfg.coherency_policy == FS_COHERENCY_POLICY_DEVICE_ONLY);
  CHECK(strcmp(fs_cacheability_name(FS_CACHE_UNCACHED), "UNCACHED") == 0);
  CHECK(strcmp(fs_coherency_policy_name(FS_COHERENCY_POLICY_DEVICE_ONLY), "DEVICE_ONLY") == 0);
  CHECK(strcmp(fs_iova_slot_state_name(FS_IOVA_SLOT_CANCELED_DRAINING), "CANCELED_DRAINING") == 0);
  CHECK(fs_context_set_hot_loop_mode(NULL, 1) == FS_ERR_INVALID_ARG);
  CHECK(fs_iova_pool_create(NULL, &ip_cfg, NULL) == FS_ERR_INVALID_ARG);

  /* Verify pure C11 ABI for fs_cell_router */
  fs_cell_router_config_t cr_cfg = fs_cell_router_config_default();
  CHECK(cr_cfg.policy == FS_CELL_POLICY_PREFIX_AFFINITY);
  CHECK(cr_cfg.block_tokens == 16u);
  CHECK(cr_cfg.dmabuf_working_set_bytes == FS_CELL_DEFAULT_DMABUF_BUDGET_BYTES);
  CHECK(strcmp(fs_cell_policy_name(FS_CELL_POLICY_DISAGGREGATED), "disaggregated") == 0);
  CHECK(strcmp(fs_cell_role_name(FS_CELL_ROLE_PREFILL), "prefill") == 0);
  CHECK(fs_cell_router_create(NULL, NULL) == FS_ERR_INVALID_ARG);

  /* Verify pure C11 ABI for FreePVR Vulkan & FreeTPU adapter observability profiles */
  {
    fs_context_t*              obs_ctx = NULL;
    fs_vulkan_dmabuf_profile_t vk_prof;
    fs_freetpu_profile_t       ft_prof;
    memset(&vk_prof, 0, sizeof(vk_prof));
    memset(&ft_prof, 0, sizeof(ft_prof));
    CHECK(fs_context_create(&cfg, &obs_ctx) == FS_OK);
    CHECK(fs_backend_register_vulkan_dmabuf(obs_ctx, NULL) == FS_OK);
    CHECK(fs_backend_vulkan_dmabuf_get_profile(obs_ctx, &vk_prof) == FS_OK);
    CHECK(vk_prof.is_freepvr == 0);
    CHECK(vk_prof.gpu_dispatches == 0u);
    CHECK(vk_prof.gpu_timestamp_deltas == 0u);
    CHECK(vk_prof.staging_copies == 0u);
    CHECK(fs_backend_register_freetpu(obs_ctx, NULL) == FS_OK);
    CHECK(fs_backend_freetpu_get_profile(obs_ctx, &ft_prof) == FS_OK);
    CHECK(ft_prof.dmabuf_w8a16_calls == 0u);
    CHECK(ft_prof.mock_fallbacks == 0u);
    CHECK(ft_prof.cpu_fallback_rejections == 0u);
    fs_context_destroy(obs_ctx);
  }

  /* Schedule table API from plain C */
  {
    static const char kTable[] =
        "{\"schema\": \"fs_thermal_calendar.v1\", \"target\": \"host_mock\", \"exclude_engines\": [],"
        " \"entries\": [{\"thermal_state\": \"nominal\", \"phase\": \"decode\", \"objective\": \"any\","
        " \"min_tokens\": 1, \"min_gmac_per_chunk\": 0, \"ffn_engine\": \"cpu_sme2\", \"ffn_dtype\": \"i8\","
        " \"companion_engine\": \"cpu_sme2\", \"chunk_tokens\": 0, \"cpu_threads\": 1, \"cpu_tier\": \"mid\"}]}";
    fs_thermal_calendar_t* cal = NULL;
    fs_dispatch_hint_t     hint;
    fs_op_desc_t           op;
    memset(&op, 0, sizeof(op));
    op.type  = FS_OP_DECODE_GEMV;
    op.m_dim = 1u;
    CHECK(fs_thermal_calendar_create(NULL, NULL, &cal) == FS_OK);
    CHECK(fs_thermal_calendar_route(cal, &op, &hint) == FS_ERR_NOT_FOUND);
    CHECK(fs_thermal_calendar_load_schedule(cal, kTable, sizeof(kTable) - 1u) == FS_OK);
    CHECK(fs_thermal_calendar_route(cal, &op, &hint) == FS_OK);
    CHECK(hint.ffn_dev == FS_DEV_CPU_SME2 && hint.cpu_tier == FS_CORE_TIER_MID && hint.cpu_threads == 1u);
    CHECK(fs_thermal_calendar_load_schedule(cal, kTable, sizeof(kTable) - 2u) == FS_ERR_INVALID_ARG);
    fs_thermal_calendar_destroy(cal);
  }

  printf("[PASS] test_c11_abi: pure C11 header + runtime ABI verified.\n");
  return 0;
}
