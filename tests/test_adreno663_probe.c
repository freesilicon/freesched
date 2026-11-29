/*
 * freesched - Adreno 663 Vulkan DMA-BUF Probe Tests
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 tests for mock fixtures, cap-flag mapping, JSON formatting,
 * live-probe fallback, and clean-room string hygiene.
 */
#define _POSIX_C_SOURCE 200809L

#include "fs_vk_adreno.h"

#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

static int contains(const char* hay, const char* needle) {
  return (hay != NULL && needle != NULL && strstr(hay, needle) != NULL) ? 1 : 0;
}

static int check_no_private_strings(const char* s) {
  /* Built by concatenation so this test file itself stays audit-clean. */
  const char* bad_home_mac = "/" "User" "s/";
  const char* bad_home_linux = "/" "hom" "e/";
  const char* bad_vendor = "/" "ven" "dor/";
  const char* bad_trailer = "Co-Auth" "ored-By:";
  if (contains(s, bad_home_mac)) return 0;
  if (contains(s, bad_home_linux)) return 0;
  if (contains(s, bad_vendor)) return 0;
  if (contains(s, bad_trailer)) return 0;
  return 1;
}

int main(void) {
  char json[8192];
  uint32_t flags = 0u;

  /* FULL fixture */
  fs_vk_gpu_caps_t full = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_FULL);
  CHECK(full.struct_size == (uint32_t)sizeof(fs_vk_gpu_caps_t));
  CHECK(full.is_mock == 1);
  CHECK(full.vendor_id == 0x5143u);
  CHECK(strcmp(full.device_name, "Adreno 663 (Mock)") == 0);
  CHECK(strcmp(full.driver_name, "turnip/adreno-mock") == 0);
  CHECK(full.api_version == ((1u << 22) | (3u << 12)));
  CHECK(full.subgroup_size == 64u);
  CHECK((full.subgroup_stages & FS_VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_BASIC_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_VOTE_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0u);
  CHECK((full.subgroup_ops & FS_VK_SUBGROUP_FEATURE_QUAD_BIT) != 0u);
  CHECK(full.has_coop_matrix == 0);
  CHECK(full.has_int8_dot_ext == 1);
  CHECK(full.has_int8_dot_4x8_signed == 1 && full.has_int8_dot_4x8_unsigned == 1);
  CHECK(full.has_int8_dot_4x8_mixed == 1);
  CHECK(full.has_storage_8bit == 1 && full.has_storage_16bit == 1);
  CHECK(full.has_shader_float16 == 1 && full.has_shader_int8 == 1);
  CHECK(full.has_ext_memory_fd == 1 && full.has_ext_memory_dmabuf == 1);
  CHECK(full.has_ext_semaphore_fd == 1 && full.has_buffer_device_address == 1);
  CHECK(full.dmabuf_import_ok == 1 && full.sync_file_ok == 1);
  CHECK(full.dma_sync_latency_us == 3.5f);
  CHECK(full.fence_handoff_min_us == 4.0f && full.fence_handoff_p50_us == 6.5f);
  CHECK(full.fence_handoff_p95_us == 11.0f && full.fence_handoff_max_us == 14.0f);
  CHECK(full.measured_iters == 16u);

  flags = fs_vk_caps_to_fs_cap_flags(&full);
  CHECK((flags & FS_CAP_MOCK) != 0u);
  CHECK((flags & FS_CAP_FP16) != 0u);
  CHECK((flags & FS_CAP_INT8) != 0u);
  CHECK((flags & FS_CAP_VK_SUBGROUP_OPS) != 0u);
  CHECK((flags & FS_CAP_VK_COOP_MATRIX) == 0u);
  CHECK((flags & FS_CAP_VK_INT8_DOT) != 0u);
  CHECK((flags & FS_CAP_VK_STORAGE_8_16) != 0u);
  CHECK((flags & FS_CAP_VK_EXT_MEMORY_FD) != 0u);
  CHECK((flags & FS_CAP_DMABUF) != 0u);
  CHECK((flags & FS_CAP_SYNC_FILE) != 0u);

  /* COOP_MATRIX fixture */
  fs_vk_gpu_caps_t coop = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_COOP_MATRIX);
  CHECK(coop.has_coop_matrix == 1);
  CHECK(coop.coop_matrix_count == 2u);
  CHECK(coop.coop_matrix_props[0].m_size == 16u);
  CHECK(coop.coop_matrix_props[0].n_size == 16u);
  CHECK(coop.coop_matrix_props[0].k_size == 16u);
  CHECK(coop.coop_matrix_props[0].a_type == (uint32_t)FS_VK_COMP_FLOAT16);
  CHECK(coop.coop_matrix_props[0].scope == 3u);
  CHECK(coop.coop_matrix_props[1].m_size == 16u);
  CHECK(coop.coop_matrix_props[1].k_size == 32u);
  CHECK(coop.coop_matrix_props[1].a_type == (uint32_t)FS_VK_COMP_SINT8);
  CHECK(coop.coop_matrix_props[1].result_type == (uint32_t)FS_VK_COMP_SINT32);
  CHECK(coop.coop_matrix_props[1].scope == 3u);
  CHECK(coop.dmabuf_import_ok == 1 && coop.sync_file_ok == 1);
  flags = fs_vk_caps_to_fs_cap_flags(&coop);
  CHECK((flags & FS_CAP_VK_COOP_MATRIX) != 0u);
  CHECK((flags & FS_CAP_VK_INT8_DOT) != 0u);
  CHECK((flags & FS_CAP_DMABUF) != 0u);

  /* MINIMAL fixture */
  fs_vk_gpu_caps_t minc = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_MINIMAL);
  CHECK(minc.subgroup_size == 64u);
  CHECK((minc.subgroup_ops & FS_VK_SUBGROUP_FEATURE_BASIC_BIT) != 0u);
  CHECK((minc.subgroup_ops & FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u);
  CHECK((minc.subgroup_ops & FS_VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
  CHECK(minc.has_shader_float16 == 1);
  CHECK(minc.has_storage_16bit == 1 && minc.has_storage_8bit == 0);
  CHECK(minc.has_int8_dot_ext == 0);
  CHECK(minc.has_coop_matrix == 0 && minc.coop_matrix_count == 0u);
  CHECK(minc.dmabuf_import_ok == 1 && minc.sync_file_ok == 1);
  CHECK(minc.fence_handoff_p50_us == 12.0f);
  flags = fs_vk_caps_to_fs_cap_flags(&minc);
  CHECK((flags & FS_CAP_FP16) != 0u);
  CHECK((flags & FS_CAP_VK_INT8_DOT) == 0u);
  CHECK((flags & FS_CAP_VK_STORAGE_8_16) == 0u);
  CHECK((flags & FS_CAP_VK_COOP_MATRIX) == 0u);
  CHECK((flags & FS_CAP_DMABUF) != 0u);
  CHECK((flags & FS_CAP_SYNC_FILE) != 0u);

  /* NO_DMABUF fixture: fail-closed zero-copy flags */
  fs_vk_gpu_caps_t nodma = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_NO_DMABUF);
  CHECK(nodma.has_ext_memory_fd == 0);
  CHECK(nodma.has_ext_memory_dmabuf == 0);
  CHECK(nodma.has_ext_semaphore_fd == 0);
  CHECK(nodma.dmabuf_import_ok == 0 && nodma.sync_file_ok == 0);
  flags = fs_vk_caps_to_fs_cap_flags(&nodma);
  CHECK((flags & FS_CAP_DMABUF) == 0u);
  CHECK((flags & FS_CAP_SYNC_FILE) == 0u);
  CHECK((flags & FS_CAP_VK_EXT_MEMORY_FD) == 0u);

  /* QCS9075_EVK fixture: calibrated to measured physical Adreno 663 silicon */
  fs_vk_gpu_caps_t evk = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_QCS9075_EVK);
  CHECK(evk.vendor_id == 0x5143u);
  CHECK(evk.device_id == 0x06060300u);
  CHECK(evk.api_version == 4206887u);
  CHECK(evk.driver_id == 8u);
  CHECK(evk.subgroup_size == 64u);
  CHECK(evk.subgroup_stages == 0x30u);
  CHECK(evk.subgroup_ops == 0xBFu);
  CHECK(evk.has_coop_matrix == 0);
  CHECK(evk.has_int8_dot_ext == 1 && evk.has_int8_dot_4x8_signed == 1);
  CHECK(evk.has_storage_8bit == 0 && evk.has_storage_16bit == 1);
  CHECK(evk.dmabuf_memory_type_bits == 0x0Au);
  CHECK(evk.dma_sync_latency_us == 3.0f);
  CHECK(evk.fence_handoff_min_us == 31.0f && evk.fence_handoff_p50_us == 41.0f);
  CHECK(evk.fence_handoff_p95_us == 94.0f && evk.fence_handoff_max_us == 94.0f);
  CHECK(evk.measured_iters == 16u);
  CHECK(evk.has_kgsl_node == 1 && evk.has_dri_render_node == 1 && evk.has_dma_heap_system == 1);
  CHECK(evk.has_fastrpc_cdsp0 == 1 && evk.has_fastrpc_cdsp1 == 1);
  flags = fs_vk_caps_to_fs_cap_flags(&evk);
  CHECK((flags & FS_CAP_VK_SUBGROUP_OPS) != 0u);
  CHECK((flags & FS_CAP_VK_INT8_DOT) != 0u);
  CHECK((flags & FS_CAP_VK_COOP_MATRIX) == 0u);
  CHECK((flags & FS_CAP_VK_STORAGE_8_16) == 0u);
  CHECK((flags & FS_CAP_DMABUF) != 0u);

  /* Unknown fixture falls back to MINIMAL without UB */
  fs_vk_gpu_caps_t unk = fs_vk_adreno663_mock_caps((fs_vk_adreno_fixture_t)99);
  CHECK(unk.subgroup_size == 64u);
  CHECK(unk.has_int8_dot_ext == 0);
  CHECK(unk.has_storage_8bit == 0);
  CHECK(unk.dmabuf_import_ok == 1);
  fs_vk_gpu_caps_t neg = fs_vk_adreno663_mock_caps((fs_vk_adreno_fixture_t)-1);
  CHECK(neg.subgroup_size == 64u);

  /* Cap-flag mapping edge cases */
  CHECK(fs_vk_caps_to_fs_cap_flags(NULL) == 0u);
  fs_vk_gpu_caps_t edge;
  memset(&edge, 0, sizeof(edge));
  CHECK(fs_vk_caps_to_fs_cap_flags(&edge) == 0u);
  edge.has_coop_matrix = 1;
  edge.coop_matrix_count = 0u;
  CHECK((fs_vk_caps_to_fs_cap_flags(&edge) & FS_CAP_VK_COOP_MATRIX) == 0u);
  edge.subgroup_size = 8u;
  edge.subgroup_stages = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  edge.subgroup_ops = FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  CHECK((fs_vk_caps_to_fs_cap_flags(&edge) & FS_CAP_VK_SUBGROUP_OPS) == 0u);
  edge.subgroup_size = 16u;
  CHECK((fs_vk_caps_to_fs_cap_flags(&edge) & FS_CAP_VK_SUBGROUP_OPS) != 0u);
  edge.has_int8_dot_ext = 1;
  CHECK((fs_vk_caps_to_fs_cap_flags(&edge) & FS_CAP_VK_INT8_DOT) == 0u);
  edge.has_int8_dot_4x8_unsigned = 1;
  CHECK((fs_vk_caps_to_fs_cap_flags(&edge) & FS_CAP_VK_INT8_DOT) != 0u);

  /* JSON formatting */
  CHECK(fs_vk_gpu_caps_format_json(&full, json, sizeof(json)) == FS_OK);
  CHECK(contains(json, "\"device_name\":\"Adreno 663 (Mock)\""));
  CHECK(contains(json, "\"driver_name\":\"turnip/adreno-mock\""));
  CHECK(contains(json, "\"vendor_id\":20803"));
  CHECK(contains(json, "\"is_mock\":true"));
  CHECK(contains(json, "\"subgroup_size\":64"));
  CHECK(contains(json, "\"dmabuf_import_ok\":true"));
  CHECK(contains(json, "\"sync_file_ok\":true"));
  CHECK(contains(json, "\"fence_handoff_p50_us\":6.500"));
  CHECK(check_no_private_strings(json) == 1);
  CHECK(check_no_private_strings(full.device_name) == 1);
  CHECK(check_no_private_strings(full.driver_name) == 1);

  CHECK(fs_vk_gpu_caps_format_json(&coop, json, sizeof(json)) == FS_OK);
  CHECK(contains(json, "\"has_coop_matrix\":true"));
  CHECK(contains(json, "\"coop_matrix_count\":2"));
  CHECK(contains(json, "\"k\":32"));

  /* JSON argument validation and truncation fail-closed */
  CHECK(fs_vk_gpu_caps_format_json(NULL, json, sizeof(json)) == FS_ERR_INVALID_ARG);
  CHECK(fs_vk_gpu_caps_format_json(&full, NULL, sizeof(json)) == FS_ERR_INVALID_ARG);
  CHECK(fs_vk_gpu_caps_format_json(&full, json, 63u) == FS_ERR_INVALID_ARG);
  CHECK(fs_vk_gpu_caps_format_json(&full, json, 64u) == FS_ERR_NO_MEMORY);
  CHECK(fs_vk_gpu_caps_format_json(&full, json, 128u) == FS_ERR_NO_MEMORY);

  /* JSON escaping: quotes and backslashes must be escaped */
  fs_vk_gpu_caps_t esc = full;
  (void)snprintf(esc.device_name, sizeof(esc.device_name), "Adreno \"663\" \\ Mock");
  (void)snprintf(esc.driver_name, sizeof(esc.driver_name), "drv\"\\x");
  CHECK(fs_vk_gpu_caps_format_json(&esc, json, sizeof(json)) == FS_OK);
  CHECK(contains(json, "Adreno \\\"663\\\" \\\\ Mock"));
  CHECK(contains(json, "drv\\\"\\\\x"));
  CHECK(check_no_private_strings(json) == 1);

  /* Live probe: invalid args fail closed, fallback yields FULL mock */
  CHECK(fs_vk_adreno663_probe_live(NULL, NULL, 16u, 1, NULL) == FS_ERR_INVALID_ARG);
  fs_vk_gpu_caps_t live;
  memset(&live, 0, sizeof(live));
  CHECK(fs_vk_adreno663_probe_live(NULL, NULL, 0u, 1, &live) == FS_OK);
  CHECK(live.struct_size == (uint32_t)sizeof(fs_vk_gpu_caps_t));
  CHECK(live.vendor_id == 0x5143u);
  CHECK(live.subgroup_size == 64u);
  CHECK(check_no_private_strings(live.device_name) == 1);
  CHECK(check_no_private_strings(live.driver_name) == 1);
#ifndef __linux__
  CHECK(live.is_mock == 1);
  fs_vk_gpu_caps_t nofb;
  CHECK(fs_vk_adreno663_probe_live(NULL, NULL, 16u, 0, &nofb) == FS_ERR_NO_BACKEND);
#endif

  printf("[PASS] test_adreno663_probe: fixtures, cap flags, JSON, live fallback verified.\n");
  return 0;
}
