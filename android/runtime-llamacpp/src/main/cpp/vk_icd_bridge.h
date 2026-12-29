/*
 * Explicit fail-closed Vulkan ICD bridge for Android unrooted apps.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FREESCHED_VK_ICD_BRIDGE_H_
#define FREESCHED_VK_ICD_BRIDGE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fs_vk_bridge_mode {
  FS_VK_BRIDGE_UNCONFIGURED = 0,
  FS_VK_BRIDGE_STOCK = 1,
  FS_VK_BRIDGE_FREEPVR = 2,
  FS_VK_BRIDGE_EXPLICIT_PATH = 3
} fs_vk_bridge_mode_t;

typedef enum fs_vk_expected_identity {
  FS_VK_EXPECT_ANY = 0,
  FS_VK_EXPECT_STOCK = 1,
  FS_VK_EXPECT_FREEPVR = 2
} fs_vk_expected_identity_t;

typedef enum fs_vk_bridge_error {
  FS_VK_ERR_NONE = 0,
  FS_VK_ERR_UNCONFIGURED = 1,
  FS_VK_ERR_MISSING_DRIVER = 2,
  FS_VK_ERR_DLOPEN_FAILED = 3,
  FS_VK_ERR_MISSING_ICD_ENTRYPOINT = 4,
  FS_VK_ERR_IDENTITY_MISMATCH = 5,
  FS_VK_ERR_INIT_FAILED = 6
} fs_vk_bridge_error_t;

typedef struct fs_vk_bridge_telemetry {
  int32_t configured;
  int32_t loaded;
  int32_t identity_verified;
  int32_t identity_mismatch;
  int32_t is_freepvr;
  int32_t has_ext_memory_dmabuf;
  int32_t has_ext_semaphore_fd;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t api_version;
  uint32_t driver_version;
  uint32_t driver_id;
  int32_t error_code;
  uint64_t cmd_dispatch_count;
  uint64_t queue_submit_count;
  uint64_t mock_fallbacks;
  char driver_name[256];
  char driver_info[256];
  char device_name[256];
  char error_detail[256];
} fs_vk_bridge_telemetry_t;

/* Configures and loads the requested Vulkan library/ICD fail-closed. Returns 0 on success. */
int fs_vk_bridge_configure(int mode, const char* explicit_path, int expected_identity);

/* Resets atomic dispatch and queue-submit counters before a benchmark leg. */
void fs_vk_bridge_reset_counters(void);

/* Copies current identity, capability, counter, and error telemetry. */
void fs_vk_bridge_get_telemetry(fs_vk_bridge_telemetry_t* out);

#ifdef __cplusplus
}
#endif

#endif /* FREESCHED_VK_ICD_BRIDGE_H_ */
