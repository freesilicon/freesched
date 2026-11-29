/*
 * freesched - Adreno 663 Vulkan Compute & Zero-Copy DMA-BUF Probe CLI
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 standalone probe: prints mock fixtures offline or runs the live
 * Linux dlopen(libvulkan) + DMA-BUF heap micro-probe on hardware.
 */
#define _POSIX_C_SOURCE 200809L

#include "fs_vk_adreno.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char* argv0) {
  printf("Usage: %s [options]\n", argv0 ? argv0 : "adreno663_vk_dmabuf_probe");
  printf("  --mock                 Use mock fixture (default: full)\n");
  printf("  --fixture NAME         full|coop|minimal|no-dmabuf|qcs9075 (implies --mock)\n");
  printf("  --heap PATH            DMA heap path (default: /dev/dma_heap/system)\n");
  printf("  --loader PATH          Vulkan loader path (default: libvulkan.so.1)\n");
  printf("  --iters N              Timed fence iterations (default: 16, max: 256)\n");
  printf("  --json                 Print JSON\n");
  printf("  --no-fallback          Fail instead of mock fallback when live probe fails\n");
  printf("  --help                 Show this help\n");
}

static int parse_fixture(const char* s, fs_vk_adreno_fixture_t* out) {
  if (!s || !out) return 0;
  if (strcmp(s, "full") == 0) { *out = FS_ADRENO663_FIXTURE_FULL; return 1; }
  if (strcmp(s, "coop") == 0 || strcmp(s, "coop-matrix") == 0) {
    *out = FS_ADRENO663_FIXTURE_COOP_MATRIX; return 1;
  }
  if (strcmp(s, "minimal") == 0) { *out = FS_ADRENO663_FIXTURE_MINIMAL; return 1; }
  if (strcmp(s, "no-dmabuf") == 0) { *out = FS_ADRENO663_FIXTURE_NO_DMABUF; return 1; }
  if (strcmp(s, "qcs9075") == 0 || strcmp(s, "qcs9075-evk") == 0) {
    *out = FS_ADRENO663_FIXTURE_QCS9075_EVK; return 1;
  }
  return 0;
}

static const char* yes_no(int v) { return v ? "yes" : "no"; }

static void print_human(const fs_vk_gpu_caps_t* c) {
  uint32_t flags = fs_vk_caps_to_fs_cap_flags(c);
  uint32_t i = 0u;
  printf("Adreno 663 Vulkan DMA-BUF probe\n");
  printf("  device: %s (vendor 0x%04x, device 0x%08x)\n", c->device_name,
         (unsigned int)c->vendor_id, (unsigned int)c->device_id);
  printf("  driver: %s (id %u, version %u)\n", c->driver_name,
         (unsigned int)c->driver_id, (unsigned int)c->driver_version);
  printf("  api_version: %u.%u.%u  mock: %s  hw_probe_ok: %s\n",
         (unsigned int)(c->api_version >> 22),
         (unsigned int)((c->api_version >> 12) & 0x3ffu),
         (unsigned int)(c->api_version & 0xfffu), yes_no(c->is_mock), yes_no(c->hw_probe_ok));
  printf("  cap_flags: 0x%08x\n", (unsigned int)flags);
  printf("  subgroup: size=%u stages=0x%x ops=0x%x\n", (unsigned int)c->subgroup_size,
         (unsigned int)c->subgroup_stages, (unsigned int)c->subgroup_ops);
  printf("  coop_matrix: %s (count=%u)\n", yes_no(c->has_coop_matrix),
         (unsigned int)c->coop_matrix_count);
  for (i = 0u; i < c->coop_matrix_count && i < FS_VK_MAX_COOP_MATRIX_PROPS; ++i) {
    const fs_vk_coop_matrix_prop_t* cm = &c->coop_matrix_props[i];
    printf("    [%u] %ux%ux%u a=%u b=%u c=%u result=%u sat=%s scope=%u\n",
           (unsigned int)i, (unsigned int)cm->m_size, (unsigned int)cm->n_size,
           (unsigned int)cm->k_size, (unsigned int)cm->a_type, (unsigned int)cm->b_type,
           (unsigned int)cm->c_type, (unsigned int)cm->result_type,
           yes_no(cm->saturating_accumulation), (unsigned int)cm->scope);
  }
  printf("  int8_dot: ext=%s 4x8_signed=%s 4x8_unsigned=%s 4x8_mixed=%s\n",
         yes_no(c->has_int8_dot_ext), yes_no(c->has_int8_dot_4x8_signed),
         yes_no(c->has_int8_dot_4x8_unsigned), yes_no(c->has_int8_dot_4x8_mixed));
  printf("  storage/fp: 8bit=%s 16bit=%s float16=%s int8=%s bda=%s\n",
         yes_no(c->has_storage_8bit), yes_no(c->has_storage_16bit),
         yes_no(c->has_shader_float16), yes_no(c->has_shader_int8),
         yes_no(c->has_buffer_device_address));
  printf("  zero-copy: ext_memory_fd=%s dmabuf_ext=%s semaphore_fd=%s import_ok=%s sync_file_ok=%s\n",
         yes_no(c->has_ext_memory_fd), yes_no(c->has_ext_memory_dmabuf),
         yes_no(c->has_ext_semaphore_fd), yes_no(c->dmabuf_import_ok), yes_no(c->sync_file_ok));
  printf("  nodes: kgsl=%s dri=%s dma_heap=%s fastrpc_cdsp0=%s fastrpc_cdsp1=%s\n",
         yes_no(c->has_kgsl_node), yes_no(c->has_dri_render_node),
         yes_no(c->has_dma_heap_system), yes_no(c->has_fastrpc_cdsp0),
         yes_no(c->has_fastrpc_cdsp1));
  printf("  latency_us: dma_sync=%.3f fence min=%.3f p50=%.3f p95=%.3f max=%.3f iters=%u\n",
         (double)c->dma_sync_latency_us, (double)c->fence_handoff_min_us,
         (double)c->fence_handoff_p50_us, (double)c->fence_handoff_p95_us,
         (double)c->fence_handoff_max_us, (unsigned int)c->measured_iters);
}

int main(int argc, char** argv) {
  int use_mock = 0;
  int as_json = 0;
  int allow_fallback = 1;
  fs_vk_adreno_fixture_t fixture = FS_ADRENO663_FIXTURE_FULL;
  const char* heap_path = NULL;
  const char* loader_path = NULL;
  uint32_t iters = 16u;
  fs_vk_gpu_caps_t caps;
  int i = 1;
  for (i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (strcmp(a, "--mock") == 0) {
      use_mock = 1;
    } else if (strcmp(a, "--json") == 0) {
      as_json = 1;
    } else if (strcmp(a, "--no-fallback") == 0) {
      allow_fallback = 0;
    } else if (strcmp(a, "--fixture") == 0) {
      if (++i >= argc || !parse_fixture(argv[i], &fixture)) {
        fprintf(stderr, "error: --fixture requires full|coop|minimal|no-dmabuf\n");
        return 2;
      }
      use_mock = 1;
    } else if (strncmp(a, "--fixture=", 10) == 0) {
      if (!parse_fixture(a + 10, &fixture)) {
        fprintf(stderr, "error: unknown fixture '%s'\n", a + 10);
        return 2;
      }
      use_mock = 1;
    } else if (strcmp(a, "--heap") == 0) {
      if (++i >= argc) { fprintf(stderr, "error: --heap requires PATH\n"); return 2; }
      heap_path = argv[i];
    } else if (strncmp(a, "--heap=", 7) == 0) {
      heap_path = a + 7;
    } else if (strcmp(a, "--loader") == 0) {
      if (++i >= argc) { fprintf(stderr, "error: --loader requires PATH\n"); return 2; }
      loader_path = argv[i];
    } else if (strncmp(a, "--loader=", 9) == 0) {
      loader_path = a + 9;
    } else if (strcmp(a, "--iters") == 0) {
      char* end = NULL;
      unsigned long v = 0ul;
      if (++i >= argc) { fprintf(stderr, "error: --iters requires N\n"); return 2; }
      v = strtoul(argv[i], &end, 10);
      if (!end || *end != '\0' || v > 256ul) {
        fprintf(stderr, "error: --iters must be 0..256\n");
        return 2;
      }
      iters = (uint32_t)v;
    } else if (strncmp(a, "--iters=", 8) == 0) {
      char* end = NULL;
      unsigned long v = strtoul(a + 8, &end, 10);
      if (!end || *end != '\0' || v > 256ul) {
        fprintf(stderr, "error: --iters must be 0..256\n");
        return 2;
      }
      iters = (uint32_t)v;
    } else {
      fprintf(stderr, "error: unknown argument '%s'\n", a);
      print_usage(argv[0]);
      return 2;
    }
  }
  memset(&caps, 0, sizeof(caps));
  if (use_mock) {
    caps = fs_vk_adreno663_mock_caps(fixture);
  } else {
    fs_status_t st = fs_vk_adreno663_probe_live(loader_path, heap_path, iters, allow_fallback, &caps);
    if (st != FS_OK) {
      fprintf(stderr, "error: live probe failed (status %d)\n", (int)st);
      return 1;
    }
  }
  if (as_json) {
    char buf[8192];
    fs_status_t st = fs_vk_gpu_caps_format_json(&caps, buf, sizeof(buf));
    if (st != FS_OK) {
      fprintf(stderr, "error: JSON formatting failed (status %d)\n", (int)st);
      return 1;
    }
    printf("%s\n", buf);
  } else {
    print_human(&caps);
  }
  return 0;
}
