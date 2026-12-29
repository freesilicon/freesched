/*
 * FreeSched CPU_SME2 ggml-cpu extra_buffer_type interface.
 *
 * Consumes the frozen 6-symbol fs_priv_sme2_*_v1 ABI from libfreesched.so
 * via dlopen/dlsym so runtime-llamacpp stays decoupled from libfreesched
 * internal headers and degrades cleanly to NEON on non-SME2 hardware.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FREESCHED_GGML_SME2_PLUGIN_H_
#define FREESCHED_GGML_SME2_PLUGIN_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fs_sme2_plugin_telemetry {
  int32_t  symbols_resolved;
  int32_t  sme2_available;
  int32_t  sme2_active;
  int32_t  reserved;
  uint64_t prefill_dispatches;
  uint64_t decode_dispatches;
  uint64_t direct_fallbacks;
  uint64_t packed_tensors;
  uint64_t packed_bytes;
  uint64_t evicted_bytes;
} fs_sme2_plugin_telemetry_t;

typedef int  (*fs_sme2_probe_available_fn)(void);
typedef void (*fs_sme2_get_telemetry_fn)(fs_sme2_plugin_telemetry_t* out);
typedef void (*fs_sme2_reset_counters_fn)(void);
typedef void (*fs_sme2_clear_telemetry_fn)(void);
typedef void (*fs_sme2_set_mmap_evict_fn)(int allowed);

int  fs_sme2_plugin_probe_available(void);
void fs_sme2_plugin_get_telemetry(fs_sme2_plugin_telemetry_t* out);
void fs_sme2_plugin_reset_counters(void);
void fs_sme2_plugin_clear_telemetry(void);
void fs_sme2_plugin_set_mmap_evict(int allowed);

#ifdef __cplusplus
}
#endif

#endif  // FREESCHED_GGML_SME2_PLUGIN_H_
