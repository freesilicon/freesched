/*
 * Explicit fail-closed Vulkan ICD bridge for Android unrooted apps.
 *
 * Replaces direct linking against /system/lib64/libvulkan.so so ggml-vulkan
 * dispatches exclusively through the configured backend (Stock Android loader
 * OR an explicitly bundled FreePVR ICD) with identity verification and live
 * VkCmdDispatch / VkQueueSubmit telemetry. Zero silent fallback.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vk_icd_bridge.h"

#include <android/log.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan_core.h>

#define LOG_TAG "FreeSchedVkBridge"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#define STOCK_VULKAN_PATH "/system/lib64/libvulkan.so"
#define EXPORT __attribute__((visibility("default")))

typedef VkResult (*PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t* pVersion);

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static void* g_dl = NULL;
static int g_mode = FS_VK_BRIDGE_UNCONFIGURED;
static int g_expected_identity = FS_VK_EXPECT_ANY;
static char g_driver_path[512] = {0};

static int g_configured = 0;
static int g_loaded = 0;
static int g_identity_verified = 0;
static int g_identity_mismatch = 0;
static int g_is_freepvr = 0;
static int g_has_ext_memory_dmabuf = 0;
static int g_has_ext_semaphore_fd = 0;
static uint32_t g_vendor_id = 0;
static uint32_t g_device_id = 0;
static uint32_t g_api_version = 0;
static uint32_t g_driver_version = 0;
static uint32_t g_driver_id = 0;
static int g_error_code = FS_VK_ERR_UNCONFIGURED;
static char g_driver_name[256] = {0};
static char g_driver_info[256] = {0};
static char g_device_name[256] = {0};
static char g_error_detail[256] = "bridge not configured";

static _Atomic uint64_t g_cmd_dispatch_count = 0;
static _Atomic uint64_t g_queue_submit_count = 0;

static PFN_vkGetInstanceProcAddr g_real_gipa = NULL;
static PFN_vkGetDeviceProcAddr g_real_gdpa = NULL;
static VkInstance g_instance = VK_NULL_HANDLE;

static PFN_vkCreateInstance g_real_create_instance = NULL;
static PFN_vkDestroyInstance g_real_destroy_instance = NULL;
static PFN_vkEnumerateInstanceLayerProperties g_real_enum_inst_layers = NULL;
static PFN_vkEnumerateInstanceExtensionProperties g_real_enum_inst_exts = NULL;
static PFN_vkEnumeratePhysicalDevices g_real_enum_pdevs = NULL;
static PFN_vkGetPhysicalDeviceProperties g_real_get_pdev_props = NULL;
static PFN_vkGetPhysicalDeviceProperties2 g_real_get_pdev_props2 = NULL;
static PFN_vkGetPhysicalDeviceFeatures2 g_real_get_pdev_feats2 = NULL;
static PFN_vkEnumerateDeviceExtensionProperties g_real_enum_dev_exts = NULL;
static PFN_vkCreateDevice g_real_create_device = NULL;

static PFN_vkDestroyDevice g_real_destroy_device = NULL;
static PFN_vkCmdCopyBuffer g_real_cmd_copy_buffer = NULL;
static PFN_vkCmdDispatch g_real_cmd_dispatch = NULL;
static PFN_vkCmdDispatchIndirect g_real_cmd_dispatch_indirect = NULL;
static PFN_vkQueueSubmit g_real_queue_submit = NULL;
static PFN_vkQueueSubmit2 g_real_queue_submit2 = NULL;
static PFN_vkQueueSubmit2 g_real_queue_submit2_khr = NULL;

static void set_error_locked(int code, const char* msg) {
  g_error_code = code;
  snprintf(g_error_detail, sizeof(g_error_detail), "%s", msg ? msg : "");
  LOGE("error=%d detail=%s", code, g_error_detail);
}

static void reset_driver_state_locked(void) {
  g_identity_verified = 0;
  g_identity_mismatch = 0;
  g_is_freepvr = 0;
  g_has_ext_memory_dmabuf = 0;
  g_has_ext_semaphore_fd = 0;
  g_vendor_id = 0;
  g_device_id = 0;
  g_api_version = 0;
  g_driver_version = 0;
  g_driver_id = 0;
  g_driver_name[0] = '\0';
  g_driver_info[0] = '\0';
  g_device_name[0] = '\0';
  g_instance = VK_NULL_HANDLE;
  g_real_gipa = NULL;
  g_real_gdpa = NULL;
  g_real_create_instance = NULL;
  g_real_destroy_instance = NULL;
  g_real_enum_inst_layers = NULL;
  g_real_enum_inst_exts = NULL;
  g_real_enum_pdevs = NULL;
  g_real_get_pdev_props = NULL;
  g_real_get_pdev_props2 = NULL;
  g_real_get_pdev_feats2 = NULL;
  g_real_enum_dev_exts = NULL;
  g_real_create_device = NULL;
  g_real_destroy_device = NULL;
  g_real_cmd_copy_buffer = NULL;
  g_real_cmd_dispatch = NULL;
  g_real_cmd_dispatch_indirect = NULL;
  g_real_queue_submit = NULL;
  g_real_queue_submit2 = NULL;
  g_real_queue_submit2_khr = NULL;
}

static void resolve_device_wrappers_locked(VkDevice dev) {
  PFN_vkGetDeviceProcAddr gdpa = g_real_gdpa;
  if (gdpa && dev != VK_NULL_HANDLE) {
    PFN_vkVoidFunction fn;
    fn = gdpa(dev, "vkDestroyDevice");
    if (fn) g_real_destroy_device = (PFN_vkDestroyDevice)fn;
    fn = gdpa(dev, "vkCmdCopyBuffer");
    if (fn) g_real_cmd_copy_buffer = (PFN_vkCmdCopyBuffer)fn;
    fn = gdpa(dev, "vkCmdDispatch");
    if (fn) g_real_cmd_dispatch = (PFN_vkCmdDispatch)fn;
    fn = gdpa(dev, "vkCmdDispatchIndirect");
    if (fn) g_real_cmd_dispatch_indirect = (PFN_vkCmdDispatchIndirect)fn;
    fn = gdpa(dev, "vkQueueSubmit");
    if (fn) g_real_queue_submit = (PFN_vkQueueSubmit)fn;
    fn = gdpa(dev, "vkQueueSubmit2");
    if (fn) g_real_queue_submit2 = (PFN_vkQueueSubmit2)fn;
    fn = gdpa(dev, "vkQueueSubmit2KHR");
    if (fn) g_real_queue_submit2_khr = (PFN_vkQueueSubmit2)fn;
  }
  if (g_real_gipa && g_instance != VK_NULL_HANDLE) {
    if (!g_real_destroy_device)
      g_real_destroy_device = (PFN_vkDestroyDevice)g_real_gipa(g_instance, "vkDestroyDevice");
    if (!g_real_cmd_copy_buffer)
      g_real_cmd_copy_buffer = (PFN_vkCmdCopyBuffer)g_real_gipa(g_instance, "vkCmdCopyBuffer");
    if (!g_real_cmd_dispatch)
      g_real_cmd_dispatch = (PFN_vkCmdDispatch)g_real_gipa(g_instance, "vkCmdDispatch");
    if (!g_real_cmd_dispatch_indirect)
      g_real_cmd_dispatch_indirect =
          (PFN_vkCmdDispatchIndirect)g_real_gipa(g_instance, "vkCmdDispatchIndirect");
    if (!g_real_queue_submit)
      g_real_queue_submit = (PFN_vkQueueSubmit)g_real_gipa(g_instance, "vkQueueSubmit");
    if (!g_real_queue_submit2)
      g_real_queue_submit2 = (PFN_vkQueueSubmit2)g_real_gipa(g_instance, "vkQueueSubmit2");
    if (!g_real_queue_submit2_khr)
      g_real_queue_submit2_khr = (PFN_vkQueueSubmit2)g_real_gipa(g_instance, "vkQueueSubmit2KHR");
  }
}

static int str_contains_ci(const char* hay, const char* needle) {
  if (!hay || !needle || !needle[0]) return 0;
  size_t nlen = strlen(needle);
  for (const char* p = hay; *p; ++p) {
    size_t i = 0;
    while (i < nlen && p[i]) {
      unsigned char a = (unsigned char)p[i];
      unsigned char b = (unsigned char)needle[i];
      if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
      if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
      if (a != b) break;
      ++i;
    }
    if (i == nlen) return 1;
  }
  return 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL
bridge_vkEnumerateInstanceLayerProperties(uint32_t* pPropertyCount, VkLayerProperties* pProperties) {
  if (g_real_enum_inst_layers) {
    return g_real_enum_inst_layers(pPropertyCount, pProperties);
  }
  if (pPropertyCount) *pPropertyCount = 0;
  return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
bridge_vkEnumerateInstanceExtensionProperties(
    const char* pLayerName,
    uint32_t* pPropertyCount,
    VkExtensionProperties* pProperties) {
  if (pLayerName != NULL && pLayerName[0] != '\0') {
    if (g_real_enum_inst_exts) {
      return g_real_enum_inst_exts(pLayerName, pPropertyCount, pProperties);
    }
    if (pPropertyCount) *pPropertyCount = 0;
    return VK_SUCCESS;
  }
  if (g_real_enum_inst_exts) {
    return g_real_enum_inst_exts(NULL, pPropertyCount, pProperties);
  }
  if (pPropertyCount) *pPropertyCount = 0;
  return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkCreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance) {
  pthread_mutex_lock(&g_mu);
  if (!g_loaded || !g_real_gipa) {
    set_error_locked(FS_VK_ERR_UNCONFIGURED, "vkCreateInstance called before driver loaded");
    pthread_mutex_unlock(&g_mu);
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  PFN_vkCreateInstance fn = g_real_create_instance;
  if (!fn) {
    fn = (PFN_vkCreateInstance)g_real_gipa(NULL, "vkCreateInstance");
    g_real_create_instance = fn;
  }
  pthread_mutex_unlock(&g_mu);
  if (!fn) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  VkResult r = fn(pCreateInfo, pAllocator, pInstance);
  if (r != VK_SUCCESS || !pInstance || *pInstance == VK_NULL_HANDLE) {
    pthread_mutex_lock(&g_mu);
    char msg[256];
    snprintf(msg, sizeof(msg), "vkCreateInstance failed rc=%d", (int)r);
    set_error_locked(FS_VK_ERR_INIT_FAILED, msg);
    pthread_mutex_unlock(&g_mu);
    return r;
  }

  pthread_mutex_lock(&g_mu);
  VkInstance inst = *pInstance;
  g_instance = inst;
  g_real_destroy_instance = (PFN_vkDestroyInstance)g_real_gipa(inst, "vkDestroyInstance");
  g_real_enum_pdevs = (PFN_vkEnumeratePhysicalDevices)g_real_gipa(inst, "vkEnumeratePhysicalDevices");
  g_real_get_pdev_props =
      (PFN_vkGetPhysicalDeviceProperties)g_real_gipa(inst, "vkGetPhysicalDeviceProperties");
  g_real_get_pdev_props2 =
      (PFN_vkGetPhysicalDeviceProperties2)g_real_gipa(inst, "vkGetPhysicalDeviceProperties2");
  g_real_get_pdev_feats2 =
      (PFN_vkGetPhysicalDeviceFeatures2)g_real_gipa(inst, "vkGetPhysicalDeviceFeatures2");
  g_real_enum_dev_exts = (PFN_vkEnumerateDeviceExtensionProperties)g_real_gipa(
      inst, "vkEnumerateDeviceExtensionProperties");
  g_real_create_device = (PFN_vkCreateDevice)g_real_gipa(inst, "vkCreateDevice");
  g_real_gdpa = (PFN_vkGetDeviceProcAddr)g_real_gipa(inst, "vkGetDeviceProcAddr");
  pthread_mutex_unlock(&g_mu);
  return r;
}

static VKAPI_ATTR void VKAPI_CALL
bridge_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
  pthread_mutex_lock(&g_mu);
  PFN_vkDestroyInstance fn = g_real_destroy_instance;
  if (instance == g_instance) {
    g_instance = VK_NULL_HANDLE;
  }
  pthread_mutex_unlock(&g_mu);
  if (fn) fn(instance, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkEnumeratePhysicalDevices(
    VkInstance instance,
    uint32_t* pPhysicalDeviceCount,
    VkPhysicalDevice* pPhysicalDevices) {
  pthread_mutex_lock(&g_mu);
  PFN_vkEnumeratePhysicalDevices fn = g_real_enum_pdevs;
  pthread_mutex_unlock(&g_mu);
  if (!fn) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  VkResult r = fn(instance, pPhysicalDeviceCount, pPhysicalDevices);
  if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
    return r;
  }
  if (!pPhysicalDevices || !pPhysicalDeviceCount || *pPhysicalDeviceCount == 0) {
    return r;
  }

  pthread_mutex_lock(&g_mu);
  VkPhysicalDevice pdev = pPhysicalDevices[0];
  VkPhysicalDeviceProperties props;
  memset(&props, 0, sizeof(props));
  if (g_real_get_pdev_props) {
    g_real_get_pdev_props(pdev, &props);
    g_vendor_id = props.vendorID;
    g_device_id = props.deviceID;
    g_api_version = props.apiVersion;
    g_driver_version = props.driverVersion;
    snprintf(g_device_name, sizeof(g_device_name), "%s", props.deviceName);
  }
  if (g_real_get_pdev_props2) {
    VkPhysicalDeviceDriverProperties drv;
    VkPhysicalDeviceProperties2 p2;
    memset(&drv, 0, sizeof(drv));
    memset(&p2, 0, sizeof(p2));
    drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &drv;
    g_real_get_pdev_props2(pdev, &p2);
    g_driver_id = (uint32_t)drv.driverID;
    snprintf(g_driver_name, sizeof(g_driver_name), "%s", drv.driverName);
    snprintf(g_driver_info, sizeof(g_driver_info), "%s", drv.driverInfo);
  }
  g_has_ext_memory_dmabuf = 0;
  g_has_ext_semaphore_fd = 0;
  if (g_real_enum_dev_exts) {
    uint32_t ext_count = 0;
    if (g_real_enum_dev_exts(pdev, NULL, &ext_count, NULL) == VK_SUCCESS && ext_count > 0 &&
        ext_count < 4096) {
      VkExtensionProperties stack_exts[256];
      uint32_t cap = ext_count > 256 ? 256 : ext_count;
      if (g_real_enum_dev_exts(pdev, NULL, &cap, stack_exts) == VK_SUCCESS ||
          ext_count > 256) {
        for (uint32_t i = 0; i < cap; ++i) {
          if (strcmp(stack_exts[i].extensionName, "VK_EXT_external_memory_dma_buf") == 0) {
            g_has_ext_memory_dmabuf = 1;
          } else if (strcmp(stack_exts[i].extensionName, "VK_KHR_external_semaphore_fd") == 0) {
            g_has_ext_semaphore_fd = 1;
          }
        }
      }
    }
  }

  g_is_freepvr = (str_contains_ci(g_driver_name, "FreePVR") ||
                  str_contains_ci(g_device_name, "FreePVR") ||
                  str_contains_ci(g_driver_info, "FreePVR"))
                     ? 1
                     : 0;

  int mismatch = 0;
  if (g_expected_identity == FS_VK_EXPECT_FREEPVR && !g_is_freepvr) {
    mismatch = 1;
  } else if (g_expected_identity == FS_VK_EXPECT_STOCK && g_is_freepvr) {
    mismatch = 1;
  }

  if (mismatch) {
    g_identity_verified = 0;
    g_identity_mismatch = 1;
    char msg[256];
    snprintf(msg, sizeof(msg),
             "driver identity mismatch: expected=%d got driverName=\"%s\" isFreePvr=%d",
             g_expected_identity, g_driver_name, g_is_freepvr);
    set_error_locked(FS_VK_ERR_IDENTITY_MISMATCH, msg);
    *pPhysicalDeviceCount = 0;
    pthread_mutex_unlock(&g_mu);
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  g_identity_verified = 1;
  g_identity_mismatch = 0;
  g_error_code = FS_VK_ERR_NONE;
  g_error_detail[0] = '\0';
  LOGI("VERIFIED_GPU mode=%d device=\"%s\" driver=\"%s\" info=\"%s\" isFreePvr=%d dmabuf=%d semfd=%d",
       g_mode, g_device_name, g_driver_name, g_driver_info, g_is_freepvr,
       g_has_ext_memory_dmabuf, g_has_ext_semaphore_fd);
  pthread_mutex_unlock(&g_mu);
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkCreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice) {
  pthread_mutex_lock(&g_mu);
  PFN_vkCreateDevice fn = g_real_create_device;
  int mismatch = g_identity_mismatch;
  pthread_mutex_unlock(&g_mu);
  if (mismatch || !fn) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  VkResult r = fn(physicalDevice, pCreateInfo, pAllocator, pDevice);
  if (r == VK_SUCCESS && pDevice && *pDevice != VK_NULL_HANDLE) {
    pthread_mutex_lock(&g_mu);
    resolve_device_wrappers_locked(*pDevice);
    pthread_mutex_unlock(&g_mu);
    LOGI("vkCreateDevice OK");
  } else {
    LOGE("vkCreateDevice failed rc=%d", (int)r);
  }
  return r;
}

static VKAPI_ATTR void VKAPI_CALL
bridge_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
  pthread_mutex_lock(&g_mu);
  PFN_vkDestroyDevice fn = g_real_destroy_device;
  pthread_mutex_unlock(&g_mu);
  if (fn) fn(device, pAllocator);
}

static VKAPI_ATTR void VKAPI_CALL bridge_vkCmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ) {
  atomic_fetch_add_explicit(&g_cmd_dispatch_count, 1u, memory_order_relaxed);
  if (g_real_cmd_dispatch) {
    g_real_cmd_dispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
  }
}

static VKAPI_ATTR void VKAPI_CALL bridge_vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset) {
  atomic_fetch_add_explicit(&g_cmd_dispatch_count, 1u, memory_order_relaxed);
  if (g_real_cmd_dispatch_indirect) {
    g_real_cmd_dispatch_indirect(commandBuffer, buffer, offset);
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkQueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo* pSubmits,
    VkFence fence) {
  atomic_fetch_add_explicit(&g_queue_submit_count, 1u, memory_order_relaxed);
  if (!g_real_queue_submit) return VK_ERROR_INITIALIZATION_FAILED;
  return g_real_queue_submit(queue, submitCount, pSubmits, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkQueueSubmit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence) {
  atomic_fetch_add_explicit(&g_queue_submit_count, 1u, memory_order_relaxed);
  if (!g_real_queue_submit2) return VK_ERROR_INITIALIZATION_FAILED;
  return g_real_queue_submit2(queue, submitCount, pSubmits, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_vkQueueSubmit2KHR(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence) {
  atomic_fetch_add_explicit(&g_queue_submit_count, 1u, memory_order_relaxed);
  PFN_vkQueueSubmit2 fn = g_real_queue_submit2_khr ? g_real_queue_submit2_khr : g_real_queue_submit2;
  if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
  return fn(queue, submitCount, pSubmits, fence);
}

EXPORT int fs_vk_bridge_configure(int mode, const char* explicit_path, int expected_identity) {
  pthread_mutex_lock(&g_mu);
  if (g_loaded) {
    /* Allow re-verification if caller passes identical configuration inside the same worker. */
    const char* req_path = (mode == FS_VK_BRIDGE_STOCK) ? STOCK_VULKAN_PATH
                                                        : (explicit_path ? explicit_path : "");
    if (g_mode == mode && g_expected_identity == expected_identity &&
        strcmp(g_driver_path, req_path) == 0) {
      pthread_mutex_unlock(&g_mu);
      return 0;
    }
    set_error_locked(FS_VK_ERR_INIT_FAILED,
                     "bridge already loaded in this process; restart worker to switch ICD");
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_INIT_FAILED;
  }

  reset_driver_state_locked();
  g_configured = 1;
  g_loaded = 0;
  g_mode = mode;
  g_expected_identity = expected_identity;
  g_driver_path[0] = '\0';
  atomic_store_explicit(&g_cmd_dispatch_count, 0u, memory_order_relaxed);
  atomic_store_explicit(&g_queue_submit_count, 0u, memory_order_relaxed);

  const char* path = NULL;
  if (mode == FS_VK_BRIDGE_STOCK) {
    path = STOCK_VULKAN_PATH;
  } else if (mode == FS_VK_BRIDGE_FREEPVR || mode == FS_VK_BRIDGE_EXPLICIT_PATH) {
    path = explicit_path;
  } else {
    set_error_locked(FS_VK_ERR_UNCONFIGURED, "unsupported bridge mode");
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_UNCONFIGURED;
  }

  if (!path || !path[0]) {
    set_error_locked(FS_VK_ERR_MISSING_DRIVER, "explicit driver path is empty");
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_MISSING_DRIVER;
  }

  snprintf(g_driver_path, sizeof(g_driver_path), "%s", path);
  if (path[0] == '/' && strstr(path, "!/") == NULL && access(path, R_OK) != 0) {
    char msg[256];
    snprintf(msg, sizeof(msg), "driver file missing or unreadable: %s", path);
    set_error_locked(FS_VK_ERR_MISSING_DRIVER, msg);
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_MISSING_DRIVER;
  }

  g_dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!g_dl) {
    char msg[256];
    snprintf(msg, sizeof(msg), "dlopen failed: %s", dlerror());
    set_error_locked(FS_VK_ERR_DLOPEN_FAILED, msg);
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_DLOPEN_FAILED;
  }

  if (mode == FS_VK_BRIDGE_FREEPVR || mode == FS_VK_BRIDGE_EXPLICIT_PATH) {
    PFN_vk_icdNegotiateLoaderICDInterfaceVersion neg =
        (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)dlsym(
            g_dl, "vk_icdNegotiateLoaderICDInterfaceVersion");
    if (neg) {
      uint32_t ver = 5u;
      if (neg(&ver) != VK_SUCCESS) {
        ver = 1u;
        (void)neg(&ver);
      }
      LOGI("negotiated ICD interface version=%u", ver);
    }
  }

  PFN_vkGetInstanceProcAddr gipa = NULL;
  if (mode == FS_VK_BRIDGE_FREEPVR) {
    gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_dl, "vk_icdGetInstanceProcAddr");
    if (!gipa) {
      set_error_locked(FS_VK_ERR_MISSING_ICD_ENTRYPOINT,
                       "missing vk_icdGetInstanceProcAddr in FreePVR ICD");
      dlclose(g_dl);
      g_dl = NULL;
      pthread_mutex_unlock(&g_mu);
      return FS_VK_ERR_MISSING_ICD_ENTRYPOINT;
    }
  } else if (mode == FS_VK_BRIDGE_EXPLICIT_PATH) {
    gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_dl, "vk_icdGetInstanceProcAddr");
    if (!gipa) {
      gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_dl, "vkGetInstanceProcAddr");
    }
  } else {
    gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_dl, "vkGetInstanceProcAddr");
  }

  if (!gipa) {
    set_error_locked(FS_VK_ERR_MISSING_ICD_ENTRYPOINT,
                     "no vk_icdGetInstanceProcAddr or vkGetInstanceProcAddr symbol");
    dlclose(g_dl);
    g_dl = NULL;
    pthread_mutex_unlock(&g_mu);
    return FS_VK_ERR_MISSING_ICD_ENTRYPOINT;
  }

  g_real_gipa = gipa;
  g_real_create_instance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
  g_real_enum_inst_layers =
      (PFN_vkEnumerateInstanceLayerProperties)gipa(NULL, "vkEnumerateInstanceLayerProperties");
  g_real_enum_inst_exts =
      (PFN_vkEnumerateInstanceExtensionProperties)gipa(NULL, "vkEnumerateInstanceExtensionProperties");
  g_loaded = 1;
  g_error_code = FS_VK_ERR_NONE;
  g_error_detail[0] = '\0';
  LOGI("configured mode=%d expected=%d path=%s", g_mode, g_expected_identity, g_driver_path);
  pthread_mutex_unlock(&g_mu);
  return 0;
}

EXPORT void fs_vk_bridge_reset_counters(void) {
  atomic_store_explicit(&g_cmd_dispatch_count, 0u, memory_order_relaxed);
  atomic_store_explicit(&g_queue_submit_count, 0u, memory_order_relaxed);
}

EXPORT void fs_vk_bridge_get_telemetry(fs_vk_bridge_telemetry_t* out) {
  if (!out) return;
  pthread_mutex_lock(&g_mu);
  memset(out, 0, sizeof(*out));
  out->configured = g_configured;
  out->loaded = g_loaded;
  out->identity_verified = g_identity_verified;
  out->identity_mismatch = g_identity_mismatch;
  out->is_freepvr = g_is_freepvr;
  out->has_ext_memory_dmabuf = g_has_ext_memory_dmabuf;
  out->has_ext_semaphore_fd = g_has_ext_semaphore_fd;
  out->vendor_id = g_vendor_id;
  out->device_id = g_device_id;
  out->api_version = g_api_version;
  out->driver_version = g_driver_version;
  out->driver_id = g_driver_id;
  out->error_code = g_error_code;
  out->cmd_dispatch_count = atomic_load_explicit(&g_cmd_dispatch_count, memory_order_relaxed);
  out->queue_submit_count = atomic_load_explicit(&g_queue_submit_count, memory_order_relaxed);
  out->mock_fallbacks = 0u;
  snprintf(out->driver_name, sizeof(out->driver_name), "%s", g_driver_name);
  snprintf(out->driver_info, sizeof(out->driver_info), "%s", g_driver_info);
  snprintf(out->device_name, sizeof(out->device_name), "%s", g_device_name);
  snprintf(out->error_detail, sizeof(out->error_detail), "%s", g_error_detail);
  pthread_mutex_unlock(&g_mu);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
  if (!pName) return NULL;
  pthread_mutex_lock(&g_mu);
  int loaded = g_loaded;
  PFN_vkGetInstanceProcAddr gipa = g_real_gipa;
  pthread_mutex_unlock(&g_mu);

  if (!loaded || !gipa) return NULL;

  if (strcmp(pName, "vkGetInstanceProcAddr") == 0)
    return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
  if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
    return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
  if (strcmp(pName, "vkCreateInstance") == 0)
    return (PFN_vkVoidFunction)bridge_vkCreateInstance;
  if (strcmp(pName, "vkDestroyInstance") == 0)
    return (PFN_vkVoidFunction)bridge_vkDestroyInstance;
  if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
    return (PFN_vkVoidFunction)bridge_vkEnumerateInstanceLayerProperties;
  if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0)
    return (PFN_vkVoidFunction)bridge_vkEnumerateInstanceExtensionProperties;
  if (strcmp(pName, "vkEnumeratePhysicalDevices") == 0)
    return (PFN_vkVoidFunction)bridge_vkEnumeratePhysicalDevices;
  if (strcmp(pName, "vkCreateDevice") == 0)
    return (PFN_vkVoidFunction)bridge_vkCreateDevice;
  if (strcmp(pName, "vkDestroyDevice") == 0)
    return (PFN_vkVoidFunction)bridge_vkDestroyDevice;
  if (strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0)
    return (PFN_vkVoidFunction)vkGetPhysicalDeviceFeatures2;
  if (strcmp(pName, "vkCmdCopyBuffer") == 0)
    return (PFN_vkVoidFunction)vkCmdCopyBuffer;
  if (strcmp(pName, "vkCmdDispatch") == 0)
    return (PFN_vkVoidFunction)bridge_vkCmdDispatch;
  if (strcmp(pName, "vkCmdDispatchIndirect") == 0)
    return (PFN_vkVoidFunction)bridge_vkCmdDispatchIndirect;
  if (strcmp(pName, "vkQueueSubmit") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit;
  if (strcmp(pName, "vkQueueSubmit2") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit2;
  if (strcmp(pName, "vkQueueSubmit2KHR") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit2KHR;

  return gipa(instance, pName);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char* pName) {
  if (!pName) return NULL;
  pthread_mutex_lock(&g_mu);
  int loaded = g_loaded;
  PFN_vkGetDeviceProcAddr gdpa = g_real_gdpa;
  pthread_mutex_unlock(&g_mu);

  if (!loaded || !gdpa) return NULL;

  if (strcmp(pName, "vkGetDeviceProcAddr") == 0)
    return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
  if (strcmp(pName, "vkDestroyDevice") == 0)
    return (PFN_vkVoidFunction)bridge_vkDestroyDevice;
  if (strcmp(pName, "vkCmdCopyBuffer") == 0)
    return (PFN_vkVoidFunction)vkCmdCopyBuffer;
  if (strcmp(pName, "vkCmdDispatch") == 0)
    return (PFN_vkVoidFunction)bridge_vkCmdDispatch;
  if (strcmp(pName, "vkCmdDispatchIndirect") == 0)
    return (PFN_vkVoidFunction)bridge_vkCmdDispatchIndirect;
  if (strcmp(pName, "vkQueueSubmit") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit;
  if (strcmp(pName, "vkQueueSubmit2") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit2;
  if (strcmp(pName, "vkQueueSubmit2KHR") == 0)
    return (PFN_vkVoidFunction)bridge_vkQueueSubmit2KHR;

  return gdpa(device, pName);
}

EXPORT VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures) {
  if (g_real_get_pdev_feats2) {
    g_real_get_pdev_feats2(physicalDevice, pFeatures);
  }
}

EXPORT VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferCopy* pRegions) {
  if (g_real_cmd_copy_buffer) {
    g_real_cmd_copy_buffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
  }
}
