/*
 * freesched - Adreno 663 Vulkan Compute & Zero-Copy DMA-BUF Capability Probe
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 implementation with zero Vulkan SDK header dependencies.
 * Provides deterministic mock fixtures, capability flag mapping, JSON
 * formatting, and a live Linux dlopen(libvulkan) + DMA-BUF heap probe.
 */
#define _POSIX_C_SOURCE 200809L

#include "fs_vk_adreno.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#endif

#define FS_VK_API_VERSION_1_3_0 ((1u << 22) | (3u << 12) | 0u)
#define FS_VK_API_VERSION_1_2_0 ((1u << 22) | (2u << 12) | 0u)
#define FS_VK_API_VERSION_1_1_0 ((1u << 22) | (1u << 12) | 0u)

static void fs_vk_copy_name(char* dst, size_t dst_size, const char* src) {
  if (dst == NULL || dst_size == 0u) {
    return;
  }
  if (src == NULL) {
    dst[0] = '\0';
    return;
  }
  (void)snprintf(dst, dst_size, "%s", src);
}

static void fs_vk_mock_fill_full(fs_vk_gpu_caps_t* caps) {
  caps->subgroup_size = 64u;
  caps->subgroup_stages = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  caps->subgroup_ops = FS_VK_SUBGROUP_FEATURE_BASIC_BIT |
                       FS_VK_SUBGROUP_FEATURE_VOTE_BIT |
                       FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                       FS_VK_SUBGROUP_FEATURE_BALLOT_BIT |
                       FS_VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                       FS_VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                       FS_VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                       FS_VK_SUBGROUP_FEATURE_QUAD_BIT;
  caps->has_coop_matrix = 0;
  caps->coop_matrix_count = 0u;
  caps->has_int8_dot_ext = 1;
  caps->has_int8_dot_4x8_signed = 1;
  caps->has_int8_dot_4x8_unsigned = 1;
  caps->has_int8_dot_4x8_mixed = 1;
  caps->has_storage_8bit = 1;
  caps->has_storage_16bit = 1;
  caps->has_shader_float16 = 1;
  caps->has_shader_int8 = 1;
  caps->has_ext_memory_fd = 1;
  caps->has_ext_memory_dmabuf = 1;
  caps->has_ext_semaphore_fd = 1;
  caps->has_buffer_device_address = 1;
  caps->dmabuf_import_ok = 1;
  caps->sync_file_ok = 1;
  caps->dmabuf_memory_type_bits = 0x1u;
  caps->dma_sync_latency_us = 3.5f;
  caps->fence_handoff_min_us = 4.0f;
  caps->fence_handoff_p50_us = 6.5f;
  caps->fence_handoff_p95_us = 11.0f;
  caps->fence_handoff_max_us = 14.0f;
  caps->measured_iters = 16u;
}
static void fs_vk_mock_fill_common(fs_vk_gpu_caps_t* caps) {
  memset(caps, 0, sizeof(*caps));
  caps->struct_size = (uint32_t)sizeof(*caps);
  caps->is_mock = 1;
  caps->hw_probe_ok = 0;
  caps->vendor_id = FS_VK_VENDOR_ID_QUALCOMM;
  caps->device_id = 0x06030500u;
  caps->api_version = FS_VK_API_VERSION_1_3_0;
  caps->driver_version = 1u;
  caps->driver_id = 0u;
  fs_vk_copy_name(caps->device_name, sizeof(caps->device_name), "Adreno 663 (Mock)");
  fs_vk_copy_name(caps->driver_name, sizeof(caps->driver_name), "turnip/adreno-mock");
}

static void fs_vk_mock_fill_minimal(fs_vk_gpu_caps_t* caps) {
  caps->subgroup_size = 64u;
  caps->subgroup_stages = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  caps->subgroup_ops = FS_VK_SUBGROUP_FEATURE_BASIC_BIT |
                       FS_VK_SUBGROUP_FEATURE_VOTE_BIT |
                       FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                       FS_VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  caps->has_coop_matrix = 0;
  caps->coop_matrix_count = 0u;
  caps->has_int8_dot_ext = 0;
  caps->has_int8_dot_4x8_signed = 0;
  caps->has_int8_dot_4x8_unsigned = 0;
  caps->has_int8_dot_4x8_mixed = 0;
  caps->has_storage_8bit = 0;
  caps->has_storage_16bit = 1;
  caps->has_shader_float16 = 1;
  caps->has_shader_int8 = 0;
  caps->has_ext_memory_fd = 1;
  caps->has_ext_memory_dmabuf = 1;
  caps->has_ext_semaphore_fd = 1;
  caps->has_buffer_device_address = 0;
  caps->dmabuf_import_ok = 1;
  caps->sync_file_ok = 1;
  caps->dmabuf_memory_type_bits = 0x1u;
  caps->dma_sync_latency_us = 5.0f;
  caps->fence_handoff_min_us = 8.0f;
  caps->fence_handoff_p50_us = 12.0f;
  caps->fence_handoff_p95_us = 18.0f;
  caps->fence_handoff_max_us = 22.0f;
  caps->measured_iters = 16u;
}

fs_vk_gpu_caps_t fs_vk_adreno663_mock_caps(fs_vk_adreno_fixture_t fixture) {
  fs_vk_gpu_caps_t caps;
  fs_vk_mock_fill_common(&caps);
  switch (fixture) {
    case FS_ADRENO663_FIXTURE_FULL:
      fs_vk_mock_fill_full(&caps);
      break;
    case FS_ADRENO663_FIXTURE_COOP_MATRIX: {
      fs_vk_mock_fill_full(&caps);
      caps.has_coop_matrix = 1;
      caps.coop_matrix_count = 2u;
      caps.coop_matrix_props[0].m_size = 16u;
      caps.coop_matrix_props[0].n_size = 16u;
      caps.coop_matrix_props[0].k_size = 16u;
      caps.coop_matrix_props[0].a_type = (uint32_t)FS_VK_COMP_FLOAT16;
      caps.coop_matrix_props[0].b_type = (uint32_t)FS_VK_COMP_FLOAT16;
      caps.coop_matrix_props[0].c_type = (uint32_t)FS_VK_COMP_FLOAT32;
      caps.coop_matrix_props[0].result_type = (uint32_t)FS_VK_COMP_FLOAT32;
      caps.coop_matrix_props[0].saturating_accumulation = 0;
      caps.coop_matrix_props[0].scope = 3u;
      caps.coop_matrix_props[1].m_size = 16u;
      caps.coop_matrix_props[1].n_size = 16u;
      caps.coop_matrix_props[1].k_size = 32u;
      caps.coop_matrix_props[1].a_type = (uint32_t)FS_VK_COMP_SINT8;
      caps.coop_matrix_props[1].b_type = (uint32_t)FS_VK_COMP_SINT8;
      caps.coop_matrix_props[1].c_type = (uint32_t)FS_VK_COMP_SINT32;
      caps.coop_matrix_props[1].result_type = (uint32_t)FS_VK_COMP_SINT32;
      caps.coop_matrix_props[1].saturating_accumulation = 0;
      caps.coop_matrix_props[1].scope = 3u;
      break;
    }
    case FS_ADRENO663_FIXTURE_NO_DMABUF:
      fs_vk_mock_fill_full(&caps);
      caps.has_ext_memory_fd = 0;
      caps.has_ext_memory_dmabuf = 0;
      caps.has_ext_semaphore_fd = 0;
      caps.dmabuf_import_ok = 0;
      caps.sync_file_ok = 0;
      caps.dmabuf_memory_type_bits = 0u;
      caps.dma_sync_latency_us = 0.0f;
      caps.fence_handoff_min_us = 0.0f;
      caps.fence_handoff_p50_us = 0.0f;
      caps.fence_handoff_p95_us = 0.0f;
      caps.fence_handoff_max_us = 0.0f;
      caps.measured_iters = 0u;
      break;
    case FS_ADRENO663_FIXTURE_QCS9075_EVK:
      /* Matches measured QCS9075 EVK Adreno 663 Vulkan 1.3.295 hardware truth:
       * subgroup=64 (ops 0xBF, no CLUSTERED), DP4A 4x8 s/u/mixed, 16-bit storage,
       * no 8-bit storage (use packed 32-bit SSBO words), no coop_matrix,
       * 3.0 us dma_sync, 31/41/94 us sync_file fence round-trip (16 iters). */
      fs_vk_mock_fill_full(&caps);
      caps.device_id = 0x06060300u;
      caps.api_version = ((1u << 22) | (3u << 12) | 295u);
      caps.driver_version = 2150985731u;
      caps.driver_id = 8u;
      fs_vk_copy_name(caps.device_name, sizeof(caps.device_name), "Adreno (TM) 663 (Mock)");
      fs_vk_copy_name(caps.driver_name, sizeof(caps.driver_name),
                      "Qualcomm Technologies Inc. Adreno Vulkan Driver (Mock)");
      caps.subgroup_stages = 0x30u;
      caps.subgroup_ops = 0xBFu;
      caps.has_storage_8bit = 0;
      caps.has_storage_16bit = 1;
      caps.dmabuf_memory_type_bits = 0x0Au;
      caps.dma_sync_latency_us = 3.0f;
      caps.fence_handoff_min_us = 31.0f;
      caps.fence_handoff_p50_us = 41.0f;
      caps.fence_handoff_p95_us = 94.0f;
      caps.fence_handoff_max_us = 94.0f;
      caps.measured_iters = 16u;
      caps.has_kgsl_node = 1;
      caps.has_dri_render_node = 1;
      caps.has_dma_heap_system = 1;
      caps.has_fastrpc_cdsp0 = 1;
      caps.has_fastrpc_cdsp1 = 1;
      break;
    case FS_ADRENO663_FIXTURE_MINIMAL:
    default:
      fs_vk_mock_fill_minimal(&caps);
      break;
  }
  return caps;
}

uint32_t fs_vk_caps_to_fs_cap_flags(const fs_vk_gpu_caps_t* caps) {
  uint32_t flags = 0u;
  if (!caps) {
    return 0u;
  }
  if (caps->is_mock) {
    flags |= (uint32_t)FS_CAP_MOCK;
  }
  if (caps->has_shader_float16) {
    flags |= (uint32_t)FS_CAP_FP16;
  }
  if (caps->has_shader_int8) {
    flags |= (uint32_t)FS_CAP_INT8;
  }
  if (caps->subgroup_size >= 16u &&
      (caps->subgroup_stages & FS_VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
      (caps->subgroup_ops & FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u) {
    flags |= (uint32_t)FS_CAP_VK_SUBGROUP_OPS;
  }
  if (caps->has_coop_matrix && caps->coop_matrix_count > 0u) {
    flags |= (uint32_t)FS_CAP_VK_COOP_MATRIX;
  }
  if (caps->has_int8_dot_ext && (caps->has_int8_dot_4x8_signed ||
                                 caps->has_int8_dot_4x8_unsigned ||
                                 caps->has_int8_dot_4x8_mixed)) {
    flags |= (uint32_t)FS_CAP_VK_INT8_DOT;
  }
  if (caps->has_storage_8bit && caps->has_storage_16bit) {
    flags |= (uint32_t)FS_CAP_VK_STORAGE_8_16;
  }
  if (caps->has_ext_memory_fd) {
    flags |= (uint32_t)FS_CAP_VK_EXT_MEMORY_FD;
  }
  if (caps->has_ext_memory_fd && caps->has_ext_memory_dmabuf && caps->dmabuf_import_ok) {
    flags |= (uint32_t)FS_CAP_DMABUF;
  }
  if (caps->has_ext_semaphore_fd && caps->sync_file_ok) {
    flags |= (uint32_t)FS_CAP_SYNC_FILE;
  }
  return flags;
}
typedef struct fs_vk_json_writer {
  char* buf;
  size_t buf_size;
  size_t len;
  int overflow;
} fs_vk_json_writer_t;

static void fs_vk_json_append(fs_vk_json_writer_t* w, const char* fmt, ...) {
  va_list ap;
  int n = 0;
  if (w->overflow) {
    return;
  }
  va_start(ap, fmt);
  n = vsnprintf(w->buf + w->len, w->buf_size - w->len, fmt, ap);
  va_end(ap);
  if (n < 0 || (size_t)n >= w->buf_size - w->len) {
    w->overflow = 1;
    return;
  }
  w->len += (size_t)n;
}

static void fs_vk_json_append_escaped(fs_vk_json_writer_t* w, const char* s) {
  const unsigned char* p = (const unsigned char*)(s ? s : "");
  fs_vk_json_append(w, "\"");
  for (; *p != '\0'; ++p) {
    unsigned char c = *p;
    if (c == '"') {
      fs_vk_json_append(w, "\\\"");
    } else if (c == '\\') {
      fs_vk_json_append(w, "\\\\");
    } else if (c == '\n') {
      fs_vk_json_append(w, "\\n");
    } else if (c == '\r') {
      fs_vk_json_append(w, "\\r");
    } else if (c == '\t') {
      fs_vk_json_append(w, "\\t");
    } else if (c == '\b') {
      fs_vk_json_append(w, "\\b");
    } else if (c == '\f') {
      fs_vk_json_append(w, "\\f");
    } else if (c < 0x20u) {
      fs_vk_json_append(w, "\\u%04x", (unsigned int)c);
    } else {
      fs_vk_json_append(w, "%c", (int)c);
    }
    if (w->overflow) {
      return;
    }
  }
  fs_vk_json_append(w, "\"");
}

static const char* fs_vk_json_bool(int v) { return v ? "true" : "false"; }

fs_status_t fs_vk_gpu_caps_format_json(const fs_vk_gpu_caps_t* caps, char* buf,
                                       size_t buf_size) {
  fs_vk_json_writer_t w;
  uint32_t i = 0u;
  uint32_t coop_n = 0u;
  if (!caps || !buf || buf_size < 64u) {
    return FS_ERR_INVALID_ARG;
  }
  w.buf = buf;
  w.buf_size = buf_size;
  w.len = 0u;
  w.overflow = 0;
  buf[0] = '\0';
  coop_n = caps->coop_matrix_count;
  if (coop_n > FS_VK_MAX_COOP_MATRIX_PROPS) {
    coop_n = FS_VK_MAX_COOP_MATRIX_PROPS;
  }
  fs_vk_json_append(&w, "{\"struct_size\":%u,\"is_mock\":%s,\"hw_probe_ok\":%s,",
                    (unsigned int)caps->struct_size, fs_vk_json_bool(caps->is_mock),
                    fs_vk_json_bool(caps->hw_probe_ok));
  fs_vk_json_append(&w, "\"vendor_id\":%u,\"vendor_id_hex\":\"0x%04x\",\"device_id\":%u,",
                    (unsigned int)caps->vendor_id, (unsigned int)caps->vendor_id,
                    (unsigned int)caps->device_id);
  fs_vk_json_append(&w, "\"api_version\":%u,\"driver_version\":%u,\"driver_id\":%u,",
                    (unsigned int)caps->api_version, (unsigned int)caps->driver_version,
                    (unsigned int)caps->driver_id);
  fs_vk_json_append(&w, "\"device_name\":");
  fs_vk_json_append_escaped(&w, caps->device_name);
  fs_vk_json_append(&w, ",\"driver_name\":");
  fs_vk_json_append_escaped(&w, caps->driver_name);
  fs_vk_json_append(&w, ",\"cap_flags\":%u,", (unsigned int)fs_vk_caps_to_fs_cap_flags(caps));
  fs_vk_json_append(&w,
                    "\"subgroup_size\":%u,\"subgroup_stages\":%u,\"subgroup_ops\":%u,",
                    (unsigned int)caps->subgroup_size, (unsigned int)caps->subgroup_stages,
                    (unsigned int)caps->subgroup_ops);
  fs_vk_json_append(&w, "\"has_coop_matrix\":%s,\"coop_matrix_count\":%u,\"coop_matrix\":[",
                    fs_vk_json_bool(caps->has_coop_matrix), (unsigned int)coop_n);
  for (i = 0u; i < coop_n; ++i) {
    const fs_vk_coop_matrix_prop_t* cm = &caps->coop_matrix_props[i];
    fs_vk_json_append(
        &w, "%s{\"m\":%u,\"n\":%u,\"k\":%u,\"a_type\":%u,\"b_type\":%u,\"c_type\":%u,"
            "\"result_type\":%u,\"saturating_accumulation\":%s,\"scope\":%u}",
        (i == 0u) ? "" : ",", (unsigned int)cm->m_size, (unsigned int)cm->n_size,
        (unsigned int)cm->k_size, (unsigned int)cm->a_type, (unsigned int)cm->b_type,
        (unsigned int)cm->c_type, (unsigned int)cm->result_type,
        fs_vk_json_bool(cm->saturating_accumulation), (unsigned int)cm->scope);
  }
  fs_vk_json_append(&w, "],");
  fs_vk_json_append(&w,
                    "\"has_int8_dot_ext\":%s,\"int8_dot_4x8_signed\":%s,"
                    "\"int8_dot_4x8_unsigned\":%s,\"int8_dot_4x8_mixed\":%s,",
                    fs_vk_json_bool(caps->has_int8_dot_ext),
                    fs_vk_json_bool(caps->has_int8_dot_4x8_signed),
                    fs_vk_json_bool(caps->has_int8_dot_4x8_unsigned),
                    fs_vk_json_bool(caps->has_int8_dot_4x8_mixed));
  fs_vk_json_append(&w,
                    "\"has_storage_8bit\":%s,\"has_storage_16bit\":%s,"
                    "\"has_shader_float16\":%s,\"has_shader_int8\":%s,",
                    fs_vk_json_bool(caps->has_storage_8bit),
                    fs_vk_json_bool(caps->has_storage_16bit),
                    fs_vk_json_bool(caps->has_shader_float16),
                    fs_vk_json_bool(caps->has_shader_int8));
  fs_vk_json_append(&w,
                    "\"has_ext_memory_fd\":%s,\"has_ext_memory_dmabuf\":%s,"
                    "\"has_ext_semaphore_fd\":%s,\"has_buffer_device_address\":%s,",
                    fs_vk_json_bool(caps->has_ext_memory_fd),
                    fs_vk_json_bool(caps->has_ext_memory_dmabuf),
                    fs_vk_json_bool(caps->has_ext_semaphore_fd),
                    fs_vk_json_bool(caps->has_buffer_device_address));
  fs_vk_json_append(&w, "\"dmabuf_import_ok\":%s,\"sync_file_ok\":%s,\"dmabuf_memory_type_bits\":%u,",
                    fs_vk_json_bool(caps->dmabuf_import_ok), fs_vk_json_bool(caps->sync_file_ok),
                    (unsigned int)caps->dmabuf_memory_type_bits);
  fs_vk_json_append(&w,
                    "\"has_kgsl_node\":%s,\"has_dri_render_node\":%s,\"has_dma_heap_system\":%s,"
                    "\"has_fastrpc_cdsp0\":%s,\"has_fastrpc_cdsp1\":%s,",
                    fs_vk_json_bool(caps->has_kgsl_node), fs_vk_json_bool(caps->has_dri_render_node),
                    fs_vk_json_bool(caps->has_dma_heap_system),
                    fs_vk_json_bool(caps->has_fastrpc_cdsp0),
                    fs_vk_json_bool(caps->has_fastrpc_cdsp1));
  fs_vk_json_append(&w,
                    "\"dma_sync_latency_us\":%.3f,\"fence_handoff_min_us\":%.3f,"
                    "\"fence_handoff_p50_us\":%.3f,\"fence_handoff_p95_us\":%.3f,"
                    "\"fence_handoff_max_us\":%.3f,\"measured_iters\":%u}",
                    (double)caps->dma_sync_latency_us, (double)caps->fence_handoff_min_us,
                    (double)caps->fence_handoff_p50_us, (double)caps->fence_handoff_p95_us,
                    (double)caps->fence_handoff_max_us, (unsigned int)caps->measured_iters);
  if (w.overflow) {
    if (buf_size > 0u) {
      buf[buf_size - 1u] = '\0';
    }
    return FS_ERR_NO_MEMORY;
  }
  return FS_OK;
}
#ifdef __linux__
/* Minimal Khronos Vulkan 1.1/1.2/1.3 C ABI (zero Vulkan SDK header dependency). */
typedef int32_t VkResult;
typedef uint32_t VkBool32;
typedef uint32_t VkFlags;
typedef void* VkInstance;
typedef void* VkPhysicalDevice;
typedef void* VkDevice;
typedef void* VkQueue;
typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkSemaphore;
typedef void (*PFN_vkVoidFunction)(void);
#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO 9
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO 1000072000
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR 1000074000
#define VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR 1000074001
#define VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO 1000077000
#define VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR 1000079000
#define VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR 1000079001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES 1000082000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES 1000083000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 1000059000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 1000059001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES 1000094000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES 1000177000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES 1000196000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES 1000280000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES 1000280001
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR 1000506001
#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT 0x00000200u
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT 0x00000010u
#define VK_SEMAPHORE_IMPORT_TEMPORARY_BIT 0x00000001u
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT 0x00010000u
typedef struct VkApplicationInfo {
  uint32_t sType; const void* pNext; const char* pApplicationName;
  uint32_t applicationVersion; const char* pEngineName; uint32_t engineVersion;
  uint32_t apiVersion;
} VkApplicationInfo;
typedef struct VkInstanceCreateInfo {
  uint32_t sType; const void* pNext; VkFlags flags;
  const VkApplicationInfo* pApplicationInfo; uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo;
typedef struct VkDeviceQueueCreateInfo {
  uint32_t sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex;
  uint32_t queueCount; const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;
typedef struct VkDeviceCreateInfo {
  uint32_t sType; const void* pNext; VkFlags flags; uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo* pQueueCreateInfos; uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames; uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames; const void* pEnabledFeatures;
} VkDeviceCreateInfo;
typedef struct VkSubmitInfo {
  uint32_t sType; const void* pNext; uint32_t waitSemaphoreCount;
  const VkSemaphore* pWaitSemaphores; const uint32_t* pWaitDstStageMask;
  uint32_t commandBufferCount; const void* pCommandBuffers;
  uint32_t signalSemaphoreCount; const VkSemaphore* pSignalSemaphores;
} VkSubmitInfo;
typedef struct VkMemoryAllocateInfo {
  uint32_t sType; const void* pNext; uint64_t allocationSize; uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;
typedef struct VkSemaphoreCreateInfo { uint32_t sType; const void* pNext; VkFlags flags; } VkSemaphoreCreateInfo;
typedef struct VkBufferCreateInfo {
  uint32_t sType; const void* pNext; VkFlags flags; uint64_t size; uint32_t usage;
  uint32_t sharingMode; uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;
typedef struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties;
typedef struct VkPhysicalDeviceProperties {
  uint32_t apiVersion; uint32_t driverVersion; uint32_t vendorID; uint32_t deviceID;
  uint32_t deviceType; char deviceName[256]; uint8_t pipelineCacheUUID[16];
  uint8_t props_tail[1024];
} VkPhysicalDeviceProperties;
typedef struct VkPhysicalDeviceProperties2 {
  uint32_t sType; void* pNext; VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;
typedef struct VkPhysicalDeviceFeatures2 {
  uint32_t sType; void* pNext; uint32_t features[64];
} VkPhysicalDeviceFeatures2;
typedef struct VkPhysicalDeviceSubgroupProperties {
  uint32_t sType; void* pNext; uint32_t subgroupSize; uint32_t supportedStages;
  uint32_t supportedOperations; uint32_t quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;
typedef struct VkPhysicalDevice16BitStorageFeatures {
  uint32_t sType; void* pNext; VkBool32 storageBuffer16BitAccess;
  VkBool32 uniformAndStorageBuffer16BitAccess; VkBool32 storagePushConstant16;
  VkBool32 storageInputOutput16;
} VkPhysicalDevice16BitStorageFeatures;
typedef struct VkPhysicalDeviceShaderFloat16Int8Features {
  uint32_t sType; void* pNext; VkBool32 shaderFloat16; VkBool32 shaderInt8;
} VkPhysicalDeviceShaderFloat16Int8Features;
typedef struct VkPhysicalDevice8BitStorageFeatures {
  uint32_t sType; void* pNext; VkBool32 storageBuffer8BitAccess;
  VkBool32 uniformAndStorageBuffer8BitAccess; VkBool32 storagePushConstant8;
} VkPhysicalDevice8BitStorageFeatures;
typedef struct VkPhysicalDeviceDriverProperties {
  uint32_t sType; void* pNext; uint32_t driverID; char driverName[256];
  char driverInfo[256]; uint8_t conformanceVersion[4];
} VkPhysicalDeviceDriverProperties;
typedef struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
  uint32_t sType; void* pNext; VkBool32 shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;
typedef struct VkPhysicalDeviceShaderIntegerDotProductProperties {
  uint32_t sType; void* pNext;
  VkBool32 integerDotProduct8BitUnsignedAccelerated;
  VkBool32 integerDotProduct8BitSignedAccelerated;
  VkBool32 integerDotProduct8BitMixedSignednessAccelerated;
  VkBool32 integerDotProduct4x8BitPackedUnsignedAccelerated;
  VkBool32 integerDotProduct4x8BitPackedSignedAccelerated;
  VkBool32 integerDotProduct4x8BitPackedMixedSignednessAccelerated;
  uint32_t reserved_tail[26];
} VkPhysicalDeviceShaderIntegerDotProductProperties;
typedef struct VkCooperativeMatrixPropertiesKHR {
  uint32_t sType; void* pNext; uint32_t MSize; uint32_t NSize; uint32_t KSize;
  uint32_t AType; uint32_t BType; uint32_t CType; uint32_t ResultType;
  uint32_t saturatingAccumulation; uint32_t scope;
} VkCooperativeMatrixPropertiesKHR;
typedef struct VkExternalMemoryBufferCreateInfo {
  uint32_t sType; const void* pNext; uint32_t handleTypes;
} VkExternalMemoryBufferCreateInfo;
typedef struct VkImportMemoryFdInfoKHR {
  uint32_t sType; const void* pNext; uint32_t handleType; int fd;
} VkImportMemoryFdInfoKHR;
typedef struct VkMemoryFdPropertiesKHR {
  uint32_t sType; void* pNext; uint32_t memoryTypeBits;
} VkMemoryFdPropertiesKHR;
typedef struct VkExportSemaphoreCreateInfo {
  uint32_t sType; const void* pNext; uint32_t handleTypes;
} VkExportSemaphoreCreateInfo;
typedef struct VkImportSemaphoreFdInfoKHR {
  uint32_t sType; const void* pNext; VkSemaphore semaphore; uint32_t flags;
  uint32_t handleType; int fd;
} VkImportSemaphoreFdInfoKHR;
typedef struct VkSemaphoreGetFdInfoKHR {
  uint32_t sType; const void* pNext; VkSemaphore semaphore; uint32_t handleType;
} VkSemaphoreGetFdInfoKHR;
typedef struct VkQueueFamilyProperties {
  uint32_t queueFlags; uint32_t queueCount; uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;
typedef struct VkMemoryRequirements {
  uint64_t size; uint64_t alignment; uint32_t memoryTypeBits;
} VkMemoryRequirements;
typedef PFN_vkVoidFunction (*PFN_fsGetInstanceProcAddr)(VkInstance, const char*);
typedef PFN_vkVoidFunction (*PFN_fsGetDeviceProcAddr)(VkDevice, const char*);
typedef VkResult (*PFN_fsCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
typedef void (*PFN_fsDestroyInstance)(VkInstance, const void*);
typedef VkResult (*PFN_fsEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef void (*PFN_fsGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void (*PFN_fsGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
typedef void (*PFN_fsGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
typedef VkResult (*PFN_fsEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
typedef VkResult (*PFN_fsEnumerateInstanceExtensionProperties)(const char*, uint32_t*, VkExtensionProperties*);
typedef VkResult (*PFN_fsGetCoopMatrixProps)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
typedef void (*PFN_fsGetQueueFamilyProps)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef VkResult (*PFN_fsCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
typedef void (*PFN_fsDestroyDevice)(VkDevice, const void*);
typedef void (*PFN_fsGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
typedef VkResult (*PFN_fsCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void (*PFN_fsDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef void (*PFN_fsGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef VkResult (*PFN_fsAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void (*PFN_fsFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef VkResult (*PFN_fsBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, uint64_t);
typedef VkResult (*PFN_fsGetMemoryFdProperties)(VkDevice, uint32_t, int, VkMemoryFdPropertiesKHR*);
typedef VkResult (*PFN_fsCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
typedef void (*PFN_fsDestroySemaphore)(VkDevice, VkSemaphore, const void*);
typedef VkResult (*PFN_fsImportSemaphoreFd)(VkDevice, const VkImportSemaphoreFdInfoKHR*);
typedef VkResult (*PFN_fsGetSemaphoreFd)(VkDevice, const VkSemaphoreGetFdInfoKHR*, int*);
typedef VkResult (*PFN_fsQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, uint64_t);
typedef VkResult (*PFN_fsQueueWaitIdle)(VkQueue);
typedef VkResult (*PFN_fsDeviceWaitIdle)(VkDevice);
struct fs_priv_dma_heap_allocation_data { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
struct fs_priv_dma_buf_sync { uint64_t flags; };
struct fs_priv_dma_buf_export_sync_file { uint32_t flags; int32_t fd; };
#define FS_PRIV_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct fs_priv_dma_heap_allocation_data)
#define FS_PRIV_DMA_BUF_IOCTL_SYNC _IOW('b', 0, struct fs_priv_dma_buf_sync)
#define FS_PRIV_DMA_BUF_IOCTL_EXPORT_SYNC_FILE _IOWR('b', 2, struct fs_priv_dma_buf_export_sync_file)
#define FS_PRIV_DMA_BUF_SYNC_RW ((1ULL << 0) | (2ULL << 0))
#define FS_PRIV_DMA_BUF_SYNC_END (1ULL << 2)
static int fs_priv_contains_ci(const char* hay, const char* needle) {
  size_t nl = 0u; size_t hl = 0u; size_t i = 0u; size_t j = 0u;
  if (!hay || !needle) return 0;
  nl = strlen(needle); hl = strlen(hay);
  if (nl == 0u) return 1;
  if (hl < nl) return 0;
  for (i = 0u; i + nl <= hl; ++i) {
    int ok = 1;
    for (j = 0u; j < nl; ++j) {
      if (tolower((unsigned char)hay[i + j]) != tolower((unsigned char)needle[j])) { ok = 0; break; }
    }
    if (ok) return 1;
  }
  return 0;
}
static int fs_priv_has_ext(const VkExtensionProperties* exts, uint32_t n, const char* name) {
  uint32_t i = 0u;
  if (!exts || !name) return 0;
  for (i = 0u; i < n; ++i) if (strcmp(exts[i].extensionName, name) == 0) return 1;
  return 0;
}
static uint64_t fs_priv_now_us(void) {
  struct timespec ts;
  (void)clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}
static int fs_priv_cmp_float(const void* a, const void* b) {
  float fa = *(const float*)a; float fb = *(const float*)b;
  return (fa > fb) - (fa < fb);
}
static int fs_priv_node_exists(const char* path) { return (path && access(path, F_OK) == 0) ? 1 : 0; }
typedef struct fs_priv_vk {
  void* dl; VkInstance instance; VkPhysicalDevice phys; VkDevice device; VkQueue queue;
  uint32_t queue_family; PFN_fsGetInstanceProcAddr gipa; PFN_fsGetDeviceProcAddr gdpa;
  PFN_fsDestroyInstance destroy_instance; PFN_fsCreateDevice create_device;
  PFN_fsDestroyDevice destroy_device; PFN_fsGetDeviceQueue get_queue;
  PFN_fsCreateBuffer create_buffer; PFN_fsDestroyBuffer destroy_buffer;
  PFN_fsGetBufferMemoryRequirements get_buf_reqs; PFN_fsAllocateMemory alloc_mem;
  PFN_fsFreeMemory free_mem; PFN_fsBindBufferMemory bind_mem;
  PFN_fsGetMemoryFdProperties get_mem_fd_props; PFN_fsCreateSemaphore create_sem;
  PFN_fsDestroySemaphore destroy_sem; PFN_fsImportSemaphoreFd import_sem_fd;
  PFN_fsGetSemaphoreFd get_sem_fd; PFN_fsQueueSubmit queue_submit;
  PFN_fsQueueWaitIdle queue_wait_idle; PFN_fsDeviceWaitIdle device_wait_idle;
} fs_priv_vk_t;
static PFN_vkVoidFunction fs_priv_dlsym_fn(void* dl, const char* n) {
  void* sym = (dl && n) ? dlsym(dl, n) : NULL;
  PFN_vkVoidFunction fn = NULL;
  if (sym != NULL) {
    memcpy(&fn, &sym, sizeof(fn));
  }
  return fn;
}
static PFN_vkVoidFunction fs_priv_ipa(fs_priv_vk_t* vk, const char* n) {
  return (vk && vk->gipa) ? vk->gipa(vk->instance, n) : NULL;
}
static PFN_vkVoidFunction fs_priv_dpa(fs_priv_vk_t* vk, const char* n) {
  return (vk && vk->gdpa && vk->device) ? vk->gdpa(vk->device, n) : NULL;
}
static int fs_priv_fence_once(fs_priv_vk_t* vk, int dmabuf_fd, VkSemaphore wait_sem, VkSemaphore sig_sem) {
  struct fs_priv_dma_buf_export_sync_file req; int in_fd = -1; int out_fd = -1; int rc = 0;
  VkImportSemaphoreFdInfoKHR imp; VkSubmitInfo sub; VkSemaphoreGetFdInfoKHR gi;
  uint32_t stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; struct pollfd pfd;
  memset(&req, 0, sizeof(req)); req.flags = (uint32_t)FS_PRIV_DMA_BUF_SYNC_RW; req.fd = -1;
  do { rc = ioctl(dmabuf_fd, FS_PRIV_DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &req); } while (rc != 0 && errno == EINTR);
  if (rc == 0) { in_fd = req.fd; }
  else if (errno == ENOTTY || errno == EOPNOTSUPP || errno == EINVAL) { in_fd = -1; }
  else { return 0; }
  if (in_fd >= 0) {
    memset(&imp, 0, sizeof(imp)); imp.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    imp.semaphore = wait_sem; imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
    imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; imp.fd = in_fd;
    if (!vk->import_sem_fd || vk->import_sem_fd(vk->device, &imp) != VK_SUCCESS) { (void)close(in_fd); return 0; }
  }
  memset(&sub, 0, sizeof(sub)); sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  sub.waitSemaphoreCount = (in_fd >= 0) ? 1u : 0u; sub.pWaitSemaphores = (in_fd >= 0) ? &wait_sem : NULL;
  sub.pWaitDstStageMask = (in_fd >= 0) ? &stage : NULL; sub.signalSemaphoreCount = 1u; sub.pSignalSemaphores = &sig_sem;
  if (!vk->queue_submit || vk->queue_submit(vk->queue, 1u, &sub, 0u) != VK_SUCCESS) return 0;
  memset(&gi, 0, sizeof(gi)); gi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
  gi.semaphore = sig_sem; gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
  if (!vk->get_sem_fd || vk->get_sem_fd(vk->device, &gi, &out_fd) != VK_SUCCESS || out_fd < 0) return 0;
  memset(&pfd, 0, sizeof(pfd)); pfd.fd = out_fd; pfd.events = POLLIN;
  do { rc = poll(&pfd, 1, 1000); } while (rc < 0 && errno == EINTR);
  (void)close(out_fd);
  if (rc <= 0 || (pfd.revents & POLLERR) != 0) return 0;
  if (vk->queue_wait_idle && vk->queue_wait_idle(vk->queue) != VK_SUCCESS) return 0;
  return 1;
}
static void fs_priv_load_device_procs(fs_priv_vk_t* vk) {
  vk->gdpa = (PFN_fsGetDeviceProcAddr)fs_priv_ipa(vk, "vkGetDeviceProcAddr");
  if (!vk->gdpa && vk->dl) vk->gdpa = (PFN_fsGetDeviceProcAddr)fs_priv_dlsym_fn(vk->dl, "vkGetDeviceProcAddr");
  vk->destroy_device = (PFN_fsDestroyDevice)fs_priv_dpa(vk, "vkDestroyDevice");
  vk->get_queue = (PFN_fsGetDeviceQueue)fs_priv_dpa(vk, "vkGetDeviceQueue");
  vk->create_buffer = (PFN_fsCreateBuffer)fs_priv_dpa(vk, "vkCreateBuffer");
  vk->destroy_buffer = (PFN_fsDestroyBuffer)fs_priv_dpa(vk, "vkDestroyBuffer");
  vk->get_buf_reqs = (PFN_fsGetBufferMemoryRequirements)fs_priv_dpa(vk, "vkGetBufferMemoryRequirements");
  vk->alloc_mem = (PFN_fsAllocateMemory)fs_priv_dpa(vk, "vkAllocateMemory");
  vk->free_mem = (PFN_fsFreeMemory)fs_priv_dpa(vk, "vkFreeMemory");
  vk->bind_mem = (PFN_fsBindBufferMemory)fs_priv_dpa(vk, "vkBindBufferMemory");
  vk->get_mem_fd_props = (PFN_fsGetMemoryFdProperties)fs_priv_dpa(vk, "vkGetMemoryFdPropertiesKHR");
  vk->create_sem = (PFN_fsCreateSemaphore)fs_priv_dpa(vk, "vkCreateSemaphore");
  vk->destroy_sem = (PFN_fsDestroySemaphore)fs_priv_dpa(vk, "vkDestroySemaphore");
  vk->import_sem_fd = (PFN_fsImportSemaphoreFd)fs_priv_dpa(vk, "vkImportSemaphoreFdKHR");
  vk->get_sem_fd = (PFN_fsGetSemaphoreFd)fs_priv_dpa(vk, "vkGetSemaphoreFdKHR");
  vk->queue_submit = (PFN_fsQueueSubmit)fs_priv_dpa(vk, "vkQueueSubmit");
  vk->queue_wait_idle = (PFN_fsQueueWaitIdle)fs_priv_dpa(vk, "vkQueueWaitIdle");
  vk->device_wait_idle = (PFN_fsDeviceWaitIdle)fs_priv_dpa(vk, "vkDeviceWaitIdle");
}
static void fs_priv_probe_dmabuf(fs_priv_vk_t* vk, fs_vk_gpu_caps_t* caps, const char* heap_path, uint32_t iters) {
  int heap_fd = -1; int dmabuf_fd = -1; VkBuffer buffer = 0u; VkDeviceMemory mem = 0u;
  VkSemaphore wait_sem = 0u; VkSemaphore sig_sem = 0u; int rc = 0; uint32_t i = 0u;
  struct fs_priv_dma_heap_allocation_data alloc_req; struct fs_priv_dma_buf_sync sync_req;
  heap_fd = open(heap_path, O_RDONLY | O_CLOEXEC);
  if (heap_fd < 0) return;
  memset(&alloc_req, 0, sizeof(alloc_req)); alloc_req.len = 65536ULL; alloc_req.fd_flags = (uint32_t)(O_RDWR | O_CLOEXEC);
  do { rc = ioctl(heap_fd, FS_PRIV_DMA_HEAP_IOCTL_ALLOC, &alloc_req); } while (rc != 0 && errno == EINTR);
  (void)close(heap_fd);
  if (rc != 0) return;
  dmabuf_fd = (int)alloc_req.fd;
  { uint64_t t0 = fs_priv_now_us(); uint64_t t1 = 0u;
    memset(&sync_req, 0, sizeof(sync_req)); sync_req.flags = FS_PRIV_DMA_BUF_SYNC_RW;
    (void)ioctl(dmabuf_fd, FS_PRIV_DMA_BUF_IOCTL_SYNC, &sync_req);
    sync_req.flags = FS_PRIV_DMA_BUF_SYNC_RW | FS_PRIV_DMA_BUF_SYNC_END;
    (void)ioctl(dmabuf_fd, FS_PRIV_DMA_BUF_IOCTL_SYNC, &sync_req);
    t1 = fs_priv_now_us(); caps->dma_sync_latency_us = (float)(t1 - t0); }
  { PFN_fsGetQueueFamilyProps get_qfp = (PFN_fsGetQueueFamilyProps)fs_priv_ipa(vk, "vkGetPhysicalDeviceQueueFamilyProperties");
    uint32_t qn = 0u; VkQueueFamilyProperties qfps[16]; int found = 0;
    if (!get_qfp) goto done;
    get_qfp(vk->phys, &qn, NULL); if (qn > 16u) qn = 16u; if (qn == 0u) goto done;
    memset(qfps, 0, sizeof(qfps)); get_qfp(vk->phys, &qn, qfps);
    for (i = 0u; i < qn; ++i) if ((qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u && qfps[i].queueCount > 0u) { vk->queue_family = i; found = 1; break; }
    if (!found) goto done; }
  { const char* en[8]; uint32_t en_n = 0u; float prio = 1.0f; VkDeviceQueueCreateInfo qci; VkDeviceCreateInfo dci;
    en[en_n++] = "VK_KHR_external_memory"; en[en_n++] = "VK_KHR_external_memory_fd";
    en[en_n++] = "VK_EXT_external_memory_dma_buf";
    if (caps->has_ext_semaphore_fd) { en[en_n++] = "VK_KHR_external_semaphore"; en[en_n++] = "VK_KHR_external_semaphore_fd"; }
    if (caps->has_buffer_device_address) en[en_n++] = "VK_KHR_buffer_device_address";
    memset(&qci, 0, sizeof(qci)); qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = vk->queue_family; qci.queueCount = 1u; qci.pQueuePriorities = &prio;
    memset(&dci, 0, sizeof(dci)); dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = en_n; dci.ppEnabledExtensionNames = en;
    if (!vk->create_device || vk->create_device(vk->phys, &dci, NULL, &vk->device) != VK_SUCCESS || !vk->device) goto done; }
  fs_priv_load_device_procs(vk);
  if (!vk->get_queue || !vk->create_buffer || !vk->alloc_mem || !vk->bind_mem || !vk->get_mem_fd_props) goto done;
  vk->get_queue(vk->device, vk->queue_family, 0u, &vk->queue);
  if (!vk->queue) goto done;
  { VkExternalMemoryBufferCreateInfo ext_ci; VkBufferCreateInfo bci; VkMemoryRequirements reqs; VkMemoryFdPropertiesKHR fd_props;
    VkImportMemoryFdInfoKHR imp_fd; VkMemoryAllocateInfo mai; uint32_t bits = 0u; uint32_t type_idx = 0u; int dup_fd = -1;
    memset(&ext_ci, 0, sizeof(ext_ci)); ext_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    memset(&bci, 0, sizeof(bci)); bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.pNext = &ext_ci;
    bci.size = 65536ULL; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = 0u;
    if (vk->create_buffer(vk->device, &bci, NULL, &buffer) != VK_SUCCESS || buffer == 0u) goto done;
    memset(&reqs, 0, sizeof(reqs)); vk->get_buf_reqs(vk->device, buffer, &reqs);
    memset(&fd_props, 0, sizeof(fd_props)); fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (vk->get_mem_fd_props(vk->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf_fd, &fd_props) != VK_SUCCESS) goto done;
    caps->dmabuf_memory_type_bits = fd_props.memoryTypeBits;
    bits = fd_props.memoryTypeBits & reqs.memoryTypeBits; if (bits == 0u) goto done;
    while (((bits >> type_idx) & 1u) == 0u) ++type_idx;
    dup_fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0); if (dup_fd < 0) goto done;
    memset(&imp_fd, 0, sizeof(imp_fd)); imp_fd.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp_fd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp_fd.fd = dup_fd;
    memset(&mai, 0, sizeof(mai)); mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.pNext = &imp_fd;
    mai.allocationSize = (reqs.size > 65536ULL) ? reqs.size : 65536ULL; mai.memoryTypeIndex = type_idx;
    if (vk->alloc_mem(vk->device, &mai, NULL, &mem) != VK_SUCCESS || mem == 0u) { (void)close(dup_fd); goto done; }
    if (vk->bind_mem(vk->device, buffer, mem, 0u) != VK_SUCCESS) goto done;
    caps->dmabuf_import_ok = 1; }
  if (caps->has_ext_semaphore_fd && vk->create_sem && vk->import_sem_fd && vk->get_sem_fd && vk->queue_submit) {
    VkExportSemaphoreCreateInfo exp_ci; VkSemaphoreCreateInfo sci; float samples[256]; uint32_t ok_n = 0u; uint32_t w = 0u;
    memset(&exp_ci, 0, sizeof(exp_ci)); exp_ci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exp_ci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    memset(&sci, 0, sizeof(sci)); sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO; sci.pNext = &exp_ci;
    if (vk->create_sem(vk->device, &sci, NULL, &sig_sem) == VK_SUCCESS &&
        vk->create_sem(vk->device, &sci, NULL, &wait_sem) == VK_SUCCESS) {
      for (w = 0u; w < 2u; ++w) (void)fs_priv_fence_once(vk, dmabuf_fd, wait_sem, sig_sem);
      for (i = 0u; i < iters && i < 256u; ++i) {
        uint64_t t0 = fs_priv_now_us();
        if (!fs_priv_fence_once(vk, dmabuf_fd, wait_sem, sig_sem)) break;
        samples[ok_n++] = (float)(fs_priv_now_us() - t0);
      }
      if (ok_n > 0u) {
        qsort(samples, ok_n, sizeof(float), fs_priv_cmp_float);
        caps->fence_handoff_min_us = samples[0]; caps->fence_handoff_max_us = samples[ok_n - 1u];
        caps->fence_handoff_p50_us = samples[(ok_n * 50u) / 100u];
        caps->fence_handoff_p95_us = samples[((ok_n * 95u) / 100u < ok_n) ? (ok_n * 95u) / 100u : (ok_n - 1u)];
        caps->measured_iters = ok_n; caps->sync_file_ok = (ok_n == iters) ? 1 : 0;
      }
    }
  }
done:
  if (vk->device && vk->device_wait_idle) (void)vk->device_wait_idle(vk->device);
  if (wait_sem != 0u && vk->destroy_sem) vk->destroy_sem(vk->device, wait_sem, NULL);
  if (sig_sem != 0u && vk->destroy_sem) vk->destroy_sem(vk->device, sig_sem, NULL);
  if (buffer != 0u && vk->destroy_buffer) vk->destroy_buffer(vk->device, buffer, NULL);
  if (mem != 0u && vk->free_mem) vk->free_mem(vk->device, mem, NULL);
  if (vk->device && vk->destroy_device) vk->destroy_device(vk->device, NULL);
  vk->device = NULL; vk->queue = NULL;
  if (dmabuf_fd >= 0) (void)close(dmabuf_fd);
}
static int fs_priv_probe_linux(const char* loader_path, const char* heap_path, uint32_t iters, fs_vk_gpu_caps_t* caps) {
  fs_priv_vk_t vk; int hw_ok = 0; VkPhysicalDevice* devs = NULL; VkExtensionProperties* exts = NULL;
  VkExtensionProperties* iexts = NULL; uint32_t dev_n = 0u; uint32_t ext_n = 0u; uint32_t iext_n = 0u; uint32_t i = 0u;
  PFN_fsCreateInstance create_inst = NULL; PFN_fsEnumeratePhysicalDevices enum_devs = NULL;
  PFN_fsGetPhysicalDeviceProperties get_props = NULL; PFN_fsEnumerateDeviceExtensionProperties enum_exts = NULL;
  PFN_fsEnumerateInstanceExtensionProperties enum_iexts = NULL;
  const char* heap = heap_path ? heap_path : "/dev/dma_heap/system";
  memset(&vk, 0, sizeof(vk));
  caps->has_kgsl_node = fs_priv_node_exists("/dev/kgsl-3d0");
  caps->has_dri_render_node = fs_priv_node_exists("/dev/dri/renderD128");
  caps->has_dma_heap_system = fs_priv_node_exists(heap);
  caps->has_fastrpc_cdsp0 = fs_priv_node_exists("/dev/fastrpc-cdsp");
  caps->has_fastrpc_cdsp1 = fs_priv_node_exists("/dev/fastrpc-cdsp1");
  if (loader_path && loader_path[0] != '\0') vk.dl = dlopen(loader_path, RTLD_NOW | RTLD_LOCAL);
  if (!vk.dl && (!loader_path || loader_path[0] == '\0')) {
    vk.dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk.dl) vk.dl = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  }
  if (!vk.dl) goto done;
  vk.gipa = (PFN_fsGetInstanceProcAddr)fs_priv_dlsym_fn(vk.dl, "vkGetInstanceProcAddr");
  create_inst = (PFN_fsCreateInstance)fs_priv_dlsym_fn(vk.dl, "vkCreateInstance");
  enum_iexts = (PFN_fsEnumerateInstanceExtensionProperties)fs_priv_dlsym_fn(vk.dl, "vkEnumerateInstanceExtensionProperties");
  if (!vk.gipa && create_inst) { /* loader without GIPA export is unusable for device procs */ goto done; }
  if (!create_inst && vk.gipa) create_inst = (PFN_fsCreateInstance)vk.gipa(NULL, "vkCreateInstance");
  if (!create_inst) goto done;
  if (enum_iexts && enum_iexts(NULL, &iext_n, NULL) == VK_SUCCESS && iext_n > 0u && iext_n < 1024u) {
    iexts = (VkExtensionProperties*)calloc(iext_n, sizeof(VkExtensionProperties));
    if (iexts && enum_iexts(NULL, &iext_n, iexts) != VK_SUCCESS) { free(iexts); iexts = NULL; iext_n = 0u; }
  }
  { const char* want_i[3] = {"VK_KHR_get_physical_device_properties2", "VK_KHR_external_memory_capabilities", "VK_KHR_external_semaphore_capabilities"};
    const char* en_i[3]; uint32_t en_i_n = 0u; uint32_t api_try[3] = {FS_VK_API_VERSION_1_3_0, FS_VK_API_VERSION_1_2_0, FS_VK_API_VERSION_1_1_0}; uint32_t a = 0u;
    for (i = 0u; i < 3u; ++i) if (fs_priv_has_ext(iexts, iext_n, want_i[i])) en_i[en_i_n++] = want_i[i];
    for (a = 0u; a < 3u && !vk.instance; ++a) {
      VkApplicationInfo app; VkInstanceCreateInfo ici;
      memset(&app, 0, sizeof(app)); app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      app.pApplicationName = "freesched-adreno663-probe"; app.applicationVersion = 1u;
      app.pEngineName = "freesched"; app.engineVersion = 1u; app.apiVersion = api_try[a];
      memset(&ici, 0, sizeof(ici)); ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
      ici.pApplicationInfo = &app; ici.enabledExtensionCount = en_i_n; ici.ppEnabledExtensionNames = en_i;
      if (create_inst(&ici, NULL, &vk.instance) != VK_SUCCESS) vk.instance = NULL;
    } }
  if (!vk.instance) goto done;
  vk.destroy_instance = (PFN_fsDestroyInstance)fs_priv_ipa(&vk, "vkDestroyInstance");
  vk.create_device = (PFN_fsCreateDevice)fs_priv_ipa(&vk, "vkCreateDevice");
  enum_devs = (PFN_fsEnumeratePhysicalDevices)fs_priv_ipa(&vk, "vkEnumeratePhysicalDevices");
  get_props = (PFN_fsGetPhysicalDeviceProperties)fs_priv_ipa(&vk, "vkGetPhysicalDeviceProperties");
  enum_exts = (PFN_fsEnumerateDeviceExtensionProperties)fs_priv_ipa(&vk, "vkEnumerateDeviceExtensionProperties");
  if (!enum_devs || !get_props) goto done;
  if (enum_devs(vk.instance, &dev_n, NULL) != VK_SUCCESS || dev_n == 0u || dev_n > 64u) goto done;
  devs = (VkPhysicalDevice*)calloc(dev_n, sizeof(VkPhysicalDevice)); if (!devs) goto done;
  if (enum_devs(vk.instance, &dev_n, devs) != VK_SUCCESS) goto done;
  { int best = -1; VkPhysicalDeviceProperties best_props;
    memset(&best_props, 0, sizeof(best_props));
    for (i = 0u; i < dev_n; ++i) {
      VkPhysicalDeviceProperties p; int score = 0;
      memset(&p, 0, sizeof(p)); get_props(devs[i], &p);
      if (p.vendorID == FS_VK_VENDOR_ID_QUALCOMM) score += 100;
      if (fs_priv_contains_ci(p.deviceName, "Adreno")) score += 50;
      if (fs_priv_contains_ci(p.deviceName, "Turnip")) score += 40;
      if (fs_priv_contains_ci(p.deviceName, "Freedreno")) score += 40;
      if (fs_priv_contains_ci(p.deviceName, "663")) score += 25;
      if (p.deviceType == 2u) score += 5;
      if (score > best) { best = score; vk.phys = devs[i]; best_props = p; }
    }
    if (!vk.phys) goto done;
    caps->vendor_id = best_props.vendorID; caps->device_id = best_props.deviceID;
    caps->api_version = best_props.apiVersion; caps->driver_version = best_props.driverVersion;
    fs_vk_copy_name(caps->device_name, sizeof(caps->device_name), best_props.deviceName); }
  if (enum_exts && enum_exts(vk.phys, NULL, &ext_n, NULL) == VK_SUCCESS && ext_n > 0u && ext_n < 2048u) {
    exts = (VkExtensionProperties*)calloc(ext_n, sizeof(VkExtensionProperties));
    if (exts && enum_exts(vk.phys, NULL, &ext_n, exts) != VK_SUCCESS) { free(exts); exts = NULL; ext_n = 0u; }
  }
  caps->has_coop_matrix = fs_priv_has_ext(exts, ext_n, "VK_KHR_cooperative_matrix");
  caps->has_int8_dot_ext = fs_priv_has_ext(exts, ext_n, "VK_KHR_shader_integer_dot_product");
  caps->has_ext_memory_fd = fs_priv_has_ext(exts, ext_n, "VK_KHR_external_memory_fd");
  caps->has_ext_memory_dmabuf = fs_priv_has_ext(exts, ext_n, "VK_EXT_external_memory_dma_buf");
  caps->has_ext_semaphore_fd = fs_priv_has_ext(exts, ext_n, "VK_KHR_external_semaphore_fd");
  caps->has_buffer_device_address = fs_priv_has_ext(exts, ext_n, "VK_KHR_buffer_device_address");
  /* Extension presence is a hint; feature structs below are authoritative when readable. */
  caps->has_storage_8bit = fs_priv_has_ext(exts, ext_n, "VK_KHR_8bit_storage");
  caps->has_storage_16bit = fs_priv_has_ext(exts, ext_n, "VK_KHR_16bit_storage");
  if (fs_priv_has_ext(exts, ext_n, "VK_KHR_shader_float16_int8")) { caps->has_shader_float16 = 1; caps->has_shader_int8 = 1; }
  { PFN_fsGetPhysicalDeviceProperties2 get_p2 = (PFN_fsGetPhysicalDeviceProperties2)fs_priv_ipa(&vk, "vkGetPhysicalDeviceProperties2");
    PFN_fsGetPhysicalDeviceFeatures2 get_f2 = (PFN_fsGetPhysicalDeviceFeatures2)fs_priv_ipa(&vk, "vkGetPhysicalDeviceFeatures2");
    if (!get_p2) get_p2 = (PFN_fsGetPhysicalDeviceProperties2)fs_priv_ipa(&vk, "vkGetPhysicalDeviceProperties2KHR");
    if (!get_f2) get_f2 = (PFN_fsGetPhysicalDeviceFeatures2)fs_priv_ipa(&vk, "vkGetPhysicalDeviceFeatures2KHR");
    if (get_p2) {
      VkPhysicalDeviceSubgroupProperties sub; VkPhysicalDeviceDriverProperties drv;
      VkPhysicalDeviceShaderIntegerDotProductProperties dotp; VkPhysicalDeviceProperties2 p2;
      memset(&sub, 0, sizeof(sub)); sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
      memset(&drv, 0, sizeof(drv)); drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
      memset(&dotp, 0, sizeof(dotp)); dotp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
      sub.pNext = &drv; drv.pNext = &dotp;
      memset(&p2, 0, sizeof(p2)); p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2; p2.pNext = &sub;
      get_p2(vk.phys, &p2);
      caps->api_version = p2.properties.apiVersion; caps->driver_version = p2.properties.driverVersion;
      caps->vendor_id = p2.properties.vendorID; caps->device_id = p2.properties.deviceID;
      if (p2.properties.deviceName[0] != '\0') fs_vk_copy_name(caps->device_name, sizeof(caps->device_name), p2.properties.deviceName);
      caps->subgroup_size = sub.subgroupSize; caps->subgroup_stages = sub.supportedStages; caps->subgroup_ops = sub.supportedOperations;
      caps->driver_id = drv.driverID;
      if (drv.driverName[0] != '\0') fs_vk_copy_name(caps->driver_name, sizeof(caps->driver_name), drv.driverName);
      else if (caps->driver_name[0] == '\0') fs_vk_copy_name(caps->driver_name, sizeof(caps->driver_name), drv.driverInfo);
      caps->has_int8_dot_4x8_unsigned = dotp.integerDotProduct4x8BitPackedUnsignedAccelerated ? 1 : 0;
      caps->has_int8_dot_4x8_signed = dotp.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0;
      caps->has_int8_dot_4x8_mixed = dotp.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? 1 : 0;
    }
    if (get_f2) {
      VkPhysicalDevice16BitStorageFeatures f16; VkPhysicalDeviceShaderFloat16Int8Features ffp;
      VkPhysicalDevice8BitStorageFeatures f8; VkPhysicalDeviceShaderIntegerDotProductFeatures fdot; VkPhysicalDeviceFeatures2 f2;
      memset(&f16, 0, sizeof(f16)); f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
      memset(&ffp, 0, sizeof(ffp)); ffp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
      memset(&f8, 0, sizeof(f8)); f8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
      memset(&fdot, 0, sizeof(fdot)); fdot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
      f16.pNext = &ffp; ffp.pNext = &f8; f8.pNext = &fdot;
      memset(&f2, 0, sizeof(f2)); f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; f2.pNext = &f16;
      get_f2(vk.phys, &f2);
      /* Feature structs are authoritative; core-promoted features may have
       * no KHR extension token on Vulkan >= 1.2/1.3 drivers. */
      caps->has_storage_16bit = (f16.storageBuffer16BitAccess || f16.uniformAndStorageBuffer16BitAccess) ? 1 : 0;
      caps->has_storage_8bit = (f8.storageBuffer8BitAccess || f8.uniformAndStorageBuffer8BitAccess) ? 1 : 0;
      caps->has_shader_float16 = ffp.shaderFloat16 ? 1 : 0;
      caps->has_shader_int8 = ffp.shaderInt8 ? 1 : 0;
      if (fdot.shaderIntegerDotProduct) caps->has_int8_dot_ext = 1;
    } }
  if (caps->has_coop_matrix) {
    PFN_fsGetCoopMatrixProps get_cm = (PFN_fsGetCoopMatrixProps)fs_priv_ipa(&vk, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (get_cm) {
      uint32_t cm_n = 0u;
      if (get_cm(vk.phys, &cm_n, NULL) == VK_SUCCESS && cm_n > 0u) {
        VkCooperativeMatrixPropertiesKHR cm[FS_VK_MAX_COOP_MATRIX_PROPS]; uint32_t fill = cm_n;
        if (fill > FS_VK_MAX_COOP_MATRIX_PROPS) fill = FS_VK_MAX_COOP_MATRIX_PROPS;
        memset(cm, 0, sizeof(cm));
        for (i = 0u; i < fill; ++i) cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        if (get_cm(vk.phys, &fill, cm) == VK_SUCCESS) {
          caps->coop_matrix_count = fill;
          for (i = 0u; i < fill; ++i) {
            caps->coop_matrix_props[i].m_size = cm[i].MSize; caps->coop_matrix_props[i].n_size = cm[i].NSize;
            caps->coop_matrix_props[i].k_size = cm[i].KSize; caps->coop_matrix_props[i].a_type = cm[i].AType;
            caps->coop_matrix_props[i].b_type = cm[i].BType; caps->coop_matrix_props[i].c_type = cm[i].CType;
            caps->coop_matrix_props[i].result_type = cm[i].ResultType;
            caps->coop_matrix_props[i].saturating_accumulation = cm[i].saturatingAccumulation ? 1 : 0;
            caps->coop_matrix_props[i].scope = cm[i].scope;
          }
        }
      }
    }
  }
  caps->is_mock = 0; caps->hw_probe_ok = 1; hw_ok = 1;
  if (caps->has_ext_memory_fd && caps->has_ext_memory_dmabuf && caps->has_dma_heap_system) {
    fs_priv_probe_dmabuf(&vk, caps, heap, iters);
  }
done:
  free(exts); free(iexts); free(devs);
  if (vk.instance && vk.destroy_instance) vk.destroy_instance(vk.instance, NULL);
  if (vk.dl) (void)dlclose(vk.dl);
  return hw_ok;
}
#endif /* __linux__ */

fs_status_t fs_vk_adreno663_probe_live(const char* loader_path, const char* heap_path,
                                       uint32_t iters, int allow_mock_fallback,
                                       fs_vk_gpu_caps_t* out_caps) {
  int hw_probe_ok = 0;
  if (!out_caps) {
    return FS_ERR_INVALID_ARG;
  }
  memset(out_caps, 0, sizeof(*out_caps));
  out_caps->struct_size = (uint32_t)sizeof(*out_caps);
  iters = (iters == 0u) ? 16u : (iters > 256u ? 256u : iters);
#ifdef __linux__
  hw_probe_ok = fs_priv_probe_linux(loader_path, heap_path, iters, out_caps);
#else
  (void)loader_path; (void)heap_path; (void)iters;
#endif
  if (hw_probe_ok) {
    out_caps->struct_size = (uint32_t)sizeof(*out_caps);
    out_caps->hw_probe_ok = 1;
    return FS_OK;
  }
  if (allow_mock_fallback) {
#ifdef __linux__
    int kgsl = out_caps->has_kgsl_node; int dri = out_caps->has_dri_render_node;
    int heapf = out_caps->has_dma_heap_system; int cdsp0 = out_caps->has_fastrpc_cdsp0;
    int cdsp1 = out_caps->has_fastrpc_cdsp1;
    *out_caps = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_FULL);
    out_caps->has_kgsl_node = kgsl; out_caps->has_dri_render_node = dri;
    out_caps->has_dma_heap_system = heapf; out_caps->has_fastrpc_cdsp0 = cdsp0;
    out_caps->has_fastrpc_cdsp1 = cdsp1;
#else
    *out_caps = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_FULL);
#endif
    return FS_OK;
  }
  return FS_ERR_NO_BACKEND;
}
