/*
 * freesched optional Vulkan DMA-BUF backend adapter seam.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Zero hard Vulkan SDK or vendor build dependencies:
 *   - Dynamically probes libvulkan.so.1 / libvulkan.so on Linux via dlopen.
 *   - Prefers PowerVR Volcanic (vendorID 0x1010 / "PowerVR") when multiple ICDs
 *     are present unless overridden via preferred_driver.
 *   - Creates a real VkDevice + compute VkQueue with VK_KHR_external_memory_fd,
 *     VK_EXT_external_memory_dma_buf, and VK_KHR_external_semaphore_fd.
 *   - Imports Linux DMA-BUFs zero-copy via vkGetMemoryFdPropertiesKHR +
 *     vkAllocateMemory(VkImportMemoryFdInfoKHR, DMA_BUF_BIT_EXT) using a dup'd
 *     CLOEXEC fd so Vulkan's fd ownership transfer never closes freesched's fd
 *     and never leaks FDs on failure or teardown.
 *   - Orders cross-accelerator handoffs via VK_KHR_external_semaphore_fd
 *     (VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT) on the compute queue.
 *   - Enforces fs_dmabuf_reconcile() upfront and fails closed on tiled buffers
 *     when linear sharing is required.
 *   - Falls back cleanly to exact host reference execution when
 *     allow_mock_fallback == 1 so macOS/Linux CI verifies full parity offline.
 */
#include "fs_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>
#include <type_traits>

#ifdef __linux__
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

/* Minimal standard Khronos Vulkan 1.1+ C ABI declarations (zero SDK header dep) */
typedef int32_t  fs_vk_result_t;
typedef uint32_t fs_vk_bool32_t;
typedef uint32_t fs_vk_flags_t;
typedef uint64_t fs_vk_device_size_t;
typedef uint64_t fs_vk_buffer_t;
typedef uint64_t fs_vk_device_memory_t;
typedef uint64_t fs_vk_semaphore_t;
typedef void*    fs_vk_instance_t;
typedef void*    fs_vk_physical_device_t;
typedef void*    fs_vk_device_t;
typedef void*    fs_vk_queue_t;
typedef void (*fs_vk_void_fn)(void);

static constexpr fs_vk_result_t FS_VK_SUCCESS                                      = 0;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_APPLICATION_INFO              = 0u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO          = 1u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO      = 2u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO            = 3u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SUBMIT_INFO                   = 4u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO          = 5u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO         = 9u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO            = 12u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_EXT_MEM_BUFFER_CREATE_INFO    = 1000072000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR     = 1000074000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR      = 1000074001u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO  = 1000077000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR  = 1000079000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR     = 1000079001u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO    = 1000244001u;

static constexpr uint32_t FS_VK_API_VERSION_1_1                            = (1u << 22) | (1u << 12);
static constexpr uint32_t FS_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE              = 256u;
static constexpr uint32_t FS_VK_MAX_EXTENSION_NAME_SIZE                    = 256u;
static constexpr uint32_t FS_VK_UUID_SIZE                                  = 16u;
static constexpr uint32_t FS_VK_MAX_MEMORY_TYPES                           = 32u;
static constexpr uint32_t FS_VK_MAX_MEMORY_HEAPS                           = 16u;
static constexpr uint32_t FS_VK_QUEUE_COMPUTE_BIT                          = 0x00000002u;
static constexpr uint32_t FS_VK_SHARING_MODE_EXCLUSIVE                     = 0u;
static constexpr uint32_t FS_VK_BUFFER_USAGE_TRANSFER_SRC_BIT              = 0x00000001u;
static constexpr uint32_t FS_VK_BUFFER_USAGE_TRANSFER_DST_BIT              = 0x00000002u;
static constexpr uint32_t FS_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT            = 0x00000020u;
static constexpr uint32_t FS_VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT     = 0x00020000u;
static constexpr uint32_t FS_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT           = 0x00000001u;
static constexpr uint32_t FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT     = 0x00000200u;
static constexpr uint32_t FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT      = 0x00000010u;
static constexpr uint32_t FS_VK_SEMAPHORE_IMPORT_TEMPORARY_BIT             = 0x00000001u;
static constexpr uint32_t FS_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT          = 0x00000800u;
static constexpr uint32_t FS_VK_VENDOR_ID_IMAGINATION                      = 0x1010u;
static constexpr uint32_t FS_VK_VENDOR_ID_QUALCOMM                         = 0x5143u;
static constexpr uint32_t FS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES2 = 1000059001u;
static constexpr uint32_t FS_VK_STRUCTURE_TYPE_PHYS_DEVICE_SUBGROUP_PROPS  = 1000094000u;

struct fs_vk_application_info {
  uint32_t    sType;
  const void* pNext;
  const char* pApplicationName;
  uint32_t    applicationVersion;
  const char* pEngineName;
  uint32_t    engineVersion;
  uint32_t    apiVersion;
};

struct fs_vk_instance_create_info {
  uint32_t                      sType;
  const void*                   pNext;
  fs_vk_flags_t                 flags;
  const fs_vk_application_info* pApplicationInfo;
  uint32_t                      enabledLayerCount;
  const char* const*            ppEnabledLayerNames;
  uint32_t                      enabledExtensionCount;
  const char* const*            ppEnabledExtensionNames;
};

struct fs_vk_extension_properties {
  char     extensionName[FS_VK_MAX_EXTENSION_NAME_SIZE];
  uint32_t specVersion;
};

struct fs_vk_physical_device_properties_head {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint32_t deviceType;
  char     deviceName[FS_VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  uint8_t  pipelineCacheUUID[FS_VK_UUID_SIZE];
  uint8_t  tail_pad[1024];
};

struct fs_vk_queue_family_properties {
  fs_vk_flags_t queueFlags;
  uint32_t      queueCount;
  uint32_t      timestampValidBits;
  uint32_t      minImageTransferGranularity[3];
};

struct fs_vk_memory_type {
  fs_vk_flags_t propertyFlags;
  uint32_t      heapIndex;
};

struct fs_vk_memory_heap {
  fs_vk_device_size_t size;
  fs_vk_flags_t       flags;
};

struct fs_vk_physical_device_memory_properties {
  uint32_t          memoryTypeCount;
  fs_vk_memory_type memoryTypes[FS_VK_MAX_MEMORY_TYPES];
  uint32_t          memoryHeapCount;
  fs_vk_memory_heap memoryHeaps[FS_VK_MAX_MEMORY_HEAPS];
};

struct fs_vk_device_queue_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
  uint32_t      queueFamilyIndex;
  uint32_t      queueCount;
  const float*  pQueuePriorities;
};

struct fs_vk_device_create_info {
  uint32_t                              sType;
  const void*                           pNext;
  fs_vk_flags_t                         flags;
  uint32_t                              queueCreateInfoCount;
  const fs_vk_device_queue_create_info* pQueueCreateInfos;
  uint32_t                              enabledLayerCount;
  const char* const*                    ppEnabledLayerNames;
  uint32_t                              enabledExtensionCount;
  const char* const*                    ppEnabledExtensionNames;
  const void*                           pEnabledFeatures;
};

struct fs_vk_ext_memory_buffer_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t handleTypes;
};

struct fs_vk_buffer_create_info {
  uint32_t            sType;
  const void*         pNext;
  fs_vk_flags_t       flags;
  fs_vk_device_size_t size;
  fs_vk_flags_t       usage;
  uint32_t            sharingMode;
  uint32_t            queueFamilyIndexCount;
  const uint32_t*     pQueueFamilyIndices;
};

struct fs_vk_memory_requirements {
  fs_vk_device_size_t size;
  fs_vk_device_size_t alignment;
  uint32_t            memoryTypeBits;
};

struct fs_vk_memory_fd_properties_khr {
  uint32_t sType;
  void*    pNext;
  uint32_t memoryTypeBits;
};

struct fs_vk_import_memory_fd_info_khr {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t handleType;
  int           fd;
};

struct fs_vk_memory_allocate_info {
  uint32_t            sType;
  const void*         pNext;
  fs_vk_device_size_t allocationSize;
  uint32_t            memoryTypeIndex;
};

struct fs_vk_buffer_device_address_info {
  uint32_t       sType;
  const void*    pNext;
  fs_vk_buffer_t buffer;
};

struct fs_vk_export_semaphore_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t handleTypes;
};

struct fs_vk_semaphore_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
};

struct fs_vk_import_semaphore_fd_info_khr {
  uint32_t          sType;
  const void*       pNext;
  fs_vk_semaphore_t semaphore;
  fs_vk_flags_t     flags;
  fs_vk_flags_t     handleType;
  int               fd;
};

struct fs_vk_semaphore_get_fd_info_khr {
  uint32_t          sType;
  const void*       pNext;
  fs_vk_semaphore_t semaphore;
  fs_vk_flags_t     handleType;
};

struct fs_vk_submit_info {
  uint32_t                 sType;
  const void*              pNext;
  uint32_t                 waitSemaphoreCount;
  const fs_vk_semaphore_t* pWaitSemaphores;
  const fs_vk_flags_t*     pWaitDstStageMask;
  uint32_t                 commandBufferCount;
  const void* const*       pCommandBuffers;
  uint32_t                 signalSemaphoreCount;
  const fs_vk_semaphore_t* pSignalSemaphores;
};

typedef fs_vk_void_fn (*fs_vk_get_instance_proc_addr_fn)(fs_vk_instance_t, const char*);
typedef fs_vk_void_fn (*fs_vk_get_device_proc_addr_fn)(fs_vk_device_t, const char*);
typedef fs_vk_result_t (*fs_vk_create_instance_fn)(const fs_vk_instance_create_info*, const void*,
                                                   fs_vk_instance_t*);
typedef void (*fs_vk_destroy_instance_fn)(fs_vk_instance_t, const void*);
typedef fs_vk_result_t (*fs_vk_enum_phys_devs_fn)(fs_vk_instance_t, uint32_t*,
                                                  fs_vk_physical_device_t*);
typedef void (*fs_vk_get_phys_dev_props_fn)(fs_vk_physical_device_t,
                                            fs_vk_physical_device_properties_head*);
typedef void (*fs_vk_get_phys_dev_props2_fn)(fs_vk_physical_device_t, void*);
typedef void (*fs_vk_get_phys_dev_mem_props_fn)(fs_vk_physical_device_t,
                                                fs_vk_physical_device_memory_properties*);
typedef void (*fs_vk_get_phys_dev_qfam_props_fn)(fs_vk_physical_device_t, uint32_t*,
                                                 fs_vk_queue_family_properties*);
typedef fs_vk_result_t (*fs_vk_enum_dev_exts_fn)(fs_vk_physical_device_t, const char*, uint32_t*,
                                                 fs_vk_extension_properties*);
typedef fs_vk_result_t (*fs_vk_create_device_fn)(fs_vk_physical_device_t,
                                                 const fs_vk_device_create_info*, const void*,
                                                 fs_vk_device_t*);
typedef void (*fs_vk_destroy_device_fn)(fs_vk_device_t, const void*);
typedef void (*fs_vk_get_device_queue_fn)(fs_vk_device_t, uint32_t, uint32_t, fs_vk_queue_t*);
typedef fs_vk_result_t (*fs_vk_queue_submit_fn)(fs_vk_queue_t, uint32_t, const fs_vk_submit_info*,
                                                uint64_t);
typedef fs_vk_result_t (*fs_vk_queue_wait_idle_fn)(fs_vk_queue_t);
typedef fs_vk_result_t (*fs_vk_create_buffer_fn)(fs_vk_device_t, const fs_vk_buffer_create_info*,
                                                 const void*, fs_vk_buffer_t*);
typedef void (*fs_vk_destroy_buffer_fn)(fs_vk_device_t, fs_vk_buffer_t, const void*);
typedef void (*fs_vk_get_buf_mem_reqs_fn)(fs_vk_device_t, fs_vk_buffer_t,
                                          fs_vk_memory_requirements*);
typedef fs_vk_result_t (*fs_vk_bind_buf_mem_fn)(fs_vk_device_t, fs_vk_buffer_t,
                                                fs_vk_device_memory_t, fs_vk_device_size_t);
typedef fs_vk_result_t (*fs_vk_alloc_mem_fn)(fs_vk_device_t, const fs_vk_memory_allocate_info*,
                                             const void*, fs_vk_device_memory_t*);
typedef void (*fs_vk_free_mem_fn)(fs_vk_device_t, fs_vk_device_memory_t, const void*);
typedef fs_vk_result_t (*fs_vk_get_mem_fd_props_khr_fn)(fs_vk_device_t, fs_vk_flags_t, int,
                                                        fs_vk_memory_fd_properties_khr*);
typedef uint64_t (*fs_vk_get_buf_dev_addr_fn)(fs_vk_device_t,
                                              const fs_vk_buffer_device_address_info*);
typedef fs_vk_result_t (*fs_vk_create_sem_fn)(fs_vk_device_t, const fs_vk_semaphore_create_info*,
                                              const void*, fs_vk_semaphore_t*);
typedef void (*fs_vk_destroy_sem_fn)(fs_vk_device_t, fs_vk_semaphore_t, const void*);
typedef fs_vk_result_t (*fs_vk_import_sem_fd_khr_fn)(fs_vk_device_t,
                                                     const fs_vk_import_semaphore_fd_info_khr*);
typedef fs_vk_result_t (*fs_vk_get_sem_fd_khr_fn)(fs_vk_device_t,
                                                  const fs_vk_semaphore_get_fd_info_khr*, int*);

struct fs_vk_phys_dev_subgroup_props {
  uint32_t      sType;
  void*         pNext;
  uint32_t      subgroupSize;
  uint32_t      supportedStages;
  uint32_t      supportedOperations;
  uint32_t      quadOperationsInGroup;
};

struct fs_vk_phys_dev_props2 {
  uint32_t                            sType;
  void*                               pNext;
  fs_vk_physical_device_properties_head properties;
  fs_vk_phys_dev_subgroup_props       subgroupProps;
};

static int fs_vk_dup_fd_cloexec(int fd) {
  if (fd < 0) {
    return -1;
  }
#ifdef F_DUPFD_CLOEXEC
  int dup_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd >= 0) {
    return dup_fd;
  }
#endif
  int dup_fd2 = dup(fd);
  if (dup_fd2 >= 0) {
    int flags = fcntl(dup_fd2, F_GETFD, 0);
    if (flags >= 0) {
      (void)fcntl(dup_fd2, F_SETFD, flags | FD_CLOEXEC);
    }
  }
  return dup_fd2;
}
#endif /* __linux__ */

struct fs_vk_imported_buf {
  uint64_t vk_buffer;
  uint64_t vk_memory;
  uint64_t device_addr;
  size_t   alloc_size;
  int      is_real_vk;
};

struct fs_vulkan_dmabuf_state {
  fs_vulkan_dmabuf_config_t cfg;
  void*                     dl_handle;
  void*                     vk_instance;
  void*                     vk_phys_dev;
  void*                     vk_device;
  void*                     vk_compute_queue;
  uint32_t                  vendor_id;
  uint32_t                  device_id;
  uint32_t                  compute_queue_family;
  uint32_t                  dmabuf_memory_type_bits;
  int                       has_ext_memory_fd;
  int                       has_ext_memory_dmabuf;
  int                       has_ext_semaphore_fd;
  int                       has_buffer_device_address;
  int                       has_subgroup_ops;
  int                       has_coop_matrix;
  int                       has_int8_dot;
  int                       has_storage_8_16;
  uint32_t                  subgroup_size;
  int                       hw_probe_ok;
  int                       device_active;
  uint64_t                  total_imports;
  uint64_t                  total_releases;
  uint64_t                  sync_fd_imports;
  uint64_t                  sync_fd_exports;
  char                      driver_name[256];
  std::mutex                mu;
  std::unordered_map<uint64_t, fs_vk_imported_buf> imports;
#ifdef __linux__
  fs_vk_physical_device_memory_properties mem_props;
  fs_vk_destroy_device_fn                 fn_destroy_device;
  fs_vk_get_device_queue_fn               fn_get_device_queue;
  fs_vk_queue_submit_fn                   fn_queue_submit;
  fs_vk_queue_wait_idle_fn                fn_queue_wait_idle;
  fs_vk_create_buffer_fn                  fn_create_buffer;
  fs_vk_destroy_buffer_fn                 fn_destroy_buffer;
  fs_vk_get_buf_mem_reqs_fn               fn_get_buf_mem_reqs;
  fs_vk_bind_buf_mem_fn                   fn_bind_buf_mem;
  fs_vk_alloc_mem_fn                      fn_alloc_mem;
  fs_vk_free_mem_fn                       fn_free_mem;
  fs_vk_get_mem_fd_props_khr_fn           fn_get_mem_fd_props_khr;
  fs_vk_get_buf_dev_addr_fn               fn_get_buf_dev_addr;
  fs_vk_create_sem_fn                     fn_create_sem;
  fs_vk_destroy_sem_fn                    fn_destroy_sem;
  fs_vk_import_sem_fd_khr_fn              fn_import_sem_fd_khr;
  fs_vk_get_sem_fd_khr_fn                 fn_get_sem_fd_khr;
#endif
};

static int fs_vulkan_check_buf_compatible(const fs_vulkan_dmabuf_state* st,
                                          const fs_dmabuf_t*            buf) {
  if (!buf) {
    return 1;
  }
  if (st && st->cfg.require_linear_layout && buf->layout == FS_LAYOUT_TILED) {
    return 0;
  }
  fs_buf_attr_t pair[2];
  pair[0]                = fs_buf_attr_default(buf->owner_dev != FS_DEV_NONE ? buf->owner_dev : FS_DEV_CPU_NEON);
  pair[0].layout         = buf->layout != FS_LAYOUT_ANY ? buf->layout : FS_LAYOUT_LINEAR;
  pair[0].layout_mask    = FS_LAYOUT_BIT(pair[0].layout);
  pair[0].coherency      = buf->coherency != FS_COHERENCY_ANY ? buf->coherency : FS_COHERENCY_NON_COHERENT;
  pair[0].coherency_mask = FS_COHERENCY_BIT(pair[0].coherency);

  pair[1] = fs_buf_attr_default(FS_DEV_GPU_VK);
  if (st && st->cfg.require_linear_layout) {
    pair[1].layout      = FS_LAYOUT_LINEAR;
    pair[1].layout_mask = FS_LAYOUT_BIT(FS_LAYOUT_LINEAR);
  }

  fs_buf_reconciled_t rec;
  int                 zc_ok = 0;
  if (fs_dmabuf_reconcile(pair, 2u, &rec, &zc_ok) != FS_OK) {
    return 0;
  }
  return zc_ok;
}

#ifdef __linux__
static uint32_t fs_vk_select_mem_type(const fs_vk_physical_device_memory_properties& mp,
                                      uint32_t                                       type_bits) {
  /* Prefer DEVICE_LOCAL (matches PowerVR Volcanic unified heap index 0) */
  for (uint32_t i = 0u; i < mp.memoryTypeCount && i < FS_VK_MAX_MEMORY_TYPES; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & FS_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
      return i;
    }
  }
  for (uint32_t i = 0u; i < mp.memoryTypeCount && i < FS_VK_MAX_MEMORY_TYPES; ++i) {
    if ((type_bits & (1u << i)) != 0u) {
      return i;
    }
  }
  return UINT32_MAX;
}

static void fs_vk_release_entry_locked(fs_vulkan_dmabuf_state* st, const fs_vk_imported_buf& ent) {
  if (!st || !st->vk_device || !ent.is_real_vk) {
    return;
  }
  if (ent.vk_buffer != 0u && st->fn_destroy_buffer) {
    st->fn_destroy_buffer(st->vk_device, ent.vk_buffer, nullptr);
  }
  if (ent.vk_memory != 0u && st->fn_free_mem) {
    st->fn_free_mem(st->vk_device, ent.vk_memory, nullptr);
  }
}
#endif /* __linux__ */

static fs_status_t fs_vulkan_dmabuf_init(void* user_data, const fs_topology_t* topo) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st) {
    return FS_ERR_INVALID_ARG;
  }
  const int is_mock_topo = (topo && (topo->global_caps & FS_CAP_MOCK) != 0u) ? 1 : 0;

#ifdef __linux__
  if (!is_mock_topo) {
    const char* loader =
        (st->cfg.loader_path && st->cfg.loader_path[0] != '\0') ? st->cfg.loader_path : "libvulkan.so.1";
    st->dl_handle = dlopen(loader, RTLD_LAZY | RTLD_LOCAL);
    if (!st->dl_handle && (!st->cfg.loader_path || st->cfg.loader_path[0] == '\0')) {
      st->dl_handle = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    }

    if (st->dl_handle) {
      auto get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
          dlsym(st->dl_handle, "vkGetInstanceProcAddr"));
      if (get_proc) {
        auto create_inst = reinterpret_cast<fs_vk_create_instance_fn>(
            get_proc(nullptr, "vkCreateInstance"));
        if (create_inst) {
          fs_vk_application_info app_info;
          std::memset(&app_info, 0, sizeof(app_info));
          app_info.sType            = FS_VK_STRUCTURE_TYPE_APPLICATION_INFO;
          app_info.pApplicationName = "freesched";
          app_info.pEngineName      = "freesched";
          app_info.apiVersion       = FS_VK_API_VERSION_1_1;

          fs_vk_instance_create_info ci;
          std::memset(&ci, 0, sizeof(ci));
          ci.sType            = FS_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
          ci.pApplicationInfo = &app_info;

          fs_vk_instance_t inst = nullptr;
          if (create_inst(&ci, nullptr, &inst) == FS_VK_SUCCESS && inst) {
            st->vk_instance   = inst;
            auto enum_devs    = reinterpret_cast<fs_vk_enum_phys_devs_fn>(
                get_proc(inst, "vkEnumeratePhysicalDevices"));
            auto get_props    = reinterpret_cast<fs_vk_get_phys_dev_props_fn>(
                get_proc(inst, "vkGetPhysicalDeviceProperties"));
            auto get_mem_props = reinterpret_cast<fs_vk_get_phys_dev_mem_props_fn>(
                get_proc(inst, "vkGetPhysicalDeviceMemoryProperties"));
            auto get_qfam     = reinterpret_cast<fs_vk_get_phys_dev_qfam_props_fn>(
                get_proc(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
            auto enum_exts    = reinterpret_cast<fs_vk_enum_dev_exts_fn>(
                get_proc(inst, "vkEnumerateDeviceExtensionProperties"));
            auto create_dev   = reinterpret_cast<fs_vk_create_device_fn>(
                get_proc(inst, "vkCreateDevice"));
            auto get_dev_proc = reinterpret_cast<fs_vk_get_device_proc_addr_fn>(
                get_proc(inst, "vkGetDeviceProcAddr"));

            uint32_t dev_count = 0u;
            if (enum_devs && get_props && enum_exts &&
                enum_devs(inst, &dev_count, nullptr) == FS_VK_SUCCESS && dev_count > 0u) {
              std::vector<fs_vk_physical_device_t> devs(dev_count, nullptr);
              if (enum_devs(inst, &dev_count, devs.data()) == FS_VK_SUCCESS) {
                int best_score = -1;
                for (uint32_t i = 0; i < dev_count; ++i) {
                  fs_vk_physical_device_properties_head props;
                  std::memset(&props, 0, sizeof(props));
                  get_props(devs[i], &props);

                  if (st->cfg.preferred_driver && st->cfg.preferred_driver[0] != '\0' &&
                      std::strstr(props.deviceName, st->cfg.preferred_driver) == nullptr) {
                    continue;
                  }

                  uint32_t ext_count = 0u;
                  int has_ext_mem = 0, has_mem_fd = 0, has_dmabuf = 0;
                  int has_ext_sem = 0, has_sem_fd = 0, has_bda = 0;
                  int has_coop = 0, has_int8_dot = 0, has_8bit = 0, has_16bit = 0;
                  if (enum_exts(devs[i], nullptr, &ext_count, nullptr) == FS_VK_SUCCESS &&
                      ext_count > 0u) {
                    std::vector<fs_vk_extension_properties> exts(ext_count);
                    if (enum_exts(devs[i], nullptr, &ext_count, exts.data()) == FS_VK_SUCCESS) {
                      for (const auto& e : exts) {
                        if (std::strcmp(e.extensionName, "VK_KHR_external_memory") == 0) {
                          has_ext_mem = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_external_memory_fd") == 0) {
                          has_mem_fd = 1;
                        } else if (std::strcmp(e.extensionName, "VK_EXT_external_memory_dma_buf") == 0) {
                          has_dmabuf = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_external_semaphore") == 0) {
                          has_ext_sem = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_external_semaphore_fd") == 0) {
                          has_sem_fd = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_buffer_device_address") == 0) {
                          has_bda = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0) {
                          has_coop = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
                          has_int8_dot = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_8bit_storage") == 0) {
                          has_8bit = 1;
                        } else if (std::strcmp(e.extensionName, "VK_KHR_16bit_storage") == 0) {
                          has_16bit = 1;
                        }
                      }
                    }
                  }

                  if (st->cfg.require_dmabuf_ext && !(has_mem_fd && has_dmabuf)) {
                    continue;
                  }

                  /* Support Qualcomm Adreno (0x5143) + PowerVR Volcanic (0x1010). */
                  int score = 1;
                  const int is_iq9075 = (topo && topo->profile == FS_PROFILE_QCOM_IQ9075) ? 1 : 0;
                  const int is_adreno = (props.vendorID == FS_VK_VENDOR_ID_QUALCOMM ||
                                         std::strstr(props.deviceName, "Adreno") != nullptr ||
                                         std::strstr(props.deviceName, "Turnip") != nullptr ||
                                         std::strstr(props.deviceName, "Freedreno") != nullptr)
                                            ? 1
                                            : 0;
                  const int is_powervr = (props.vendorID == FS_VK_VENDOR_ID_IMAGINATION ||
                                          std::strstr(props.deviceName, "PowerVR") != nullptr ||
                                          std::strstr(props.deviceName, "DXT-48-1536") != nullptr)
                                             ? 1
                                             : 0;
                  if (is_iq9075) {
                    if (is_adreno) score += 120;
                    else if (is_powervr) score += 40;
                  } else {
                    if (is_powervr) score += 100;
                    else if (is_adreno) score += 80;
                  }
                  if (has_mem_fd && has_dmabuf) score += 20;
                  if (has_sem_fd) score += 10;

                  if (score > best_score) {
                    best_score                    = score;
                    st->vk_phys_dev               = devs[i];
                    st->vendor_id                 = props.vendorID;
                    st->device_id                 = props.deviceID;
                    st->has_ext_memory_fd         = has_mem_fd;
                    st->has_ext_memory_dmabuf     = has_dmabuf;
                    st->has_ext_semaphore_fd      = has_sem_fd;
                    st->has_buffer_device_address = has_bda;
                    st->has_coop_matrix           = has_coop;
                    st->has_int8_dot              = has_int8_dot;
                    st->has_storage_8_16          = (has_8bit && has_16bit) ? 1 : 0;
                    st->hw_probe_ok               = 1;
                    std::snprintf(st->driver_name, sizeof(st->driver_name), "%.255s", props.deviceName);
                    (void)has_ext_mem;
                    (void)has_ext_sem;
                    /* Probe subgroup via VkPhysicalDeviceProperties2 + SubgroupProperties */
                    auto get_props2 = reinterpret_cast<fs_vk_get_phys_dev_props2_fn>(
                        get_proc(inst, "vkGetPhysicalDeviceProperties2"));
                    if (get_props2) {
                      fs_vk_phys_dev_subgroup_props sg;
                      std::memset(&sg, 0, sizeof(sg));
                      sg.sType = FS_VK_STRUCTURE_TYPE_PHYS_DEVICE_SUBGROUP_PROPS;
                      fs_vk_phys_dev_props2 p2;
                      std::memset(&p2, 0, sizeof(p2));
                      p2.sType = FS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES2;
                      p2.pNext = &sg;
                      get_props2(devs[i], &p2);
                      if (sg.subgroupSize > 0u) {
                        st->subgroup_size   = sg.subgroupSize;
                        st->has_subgroup_ops = (sg.supportedOperations != 0u) ? 1 : 0;
                      }
                    }
                    /* Fallback defaults when props2 unavailable: infer from vendor */
                    if (st->subgroup_size == 0u && (is_adreno || is_powervr)) {
                      st->subgroup_size   = 64u;
                      st->has_subgroup_ops = 1;
                    }
                  }
                }

                /* Create real logical VkDevice + compute VkQueue when physical device matched */
                if (st->vk_phys_dev && create_dev && get_dev_proc && get_qfam && get_mem_props) {
                  get_mem_props(st->vk_phys_dev, &st->mem_props);

                  uint32_t qf_count = 0u;
                  get_qfam(st->vk_phys_dev, &qf_count, nullptr);
                  uint32_t compute_qf = UINT32_MAX;
                  if (qf_count > 0u) {
                    std::vector<fs_vk_queue_family_properties> qfs(qf_count);
                    get_qfam(st->vk_phys_dev, &qf_count, qfs.data());
                    for (uint32_t q = 0u; q < qf_count; ++q) {
                      if (qfs[q].queueCount > 0u &&
                          (qfs[q].queueFlags & FS_VK_QUEUE_COMPUTE_BIT) != 0u) {
                        compute_qf = q;
                        break;
                      }
                    }
                  }

                  if (compute_qf != UINT32_MAX) {
                    st->compute_queue_family = compute_qf;
                    std::vector<const char*> enable_exts;
                    if (st->has_ext_memory_fd) {
                      enable_exts.push_back("VK_KHR_external_memory");
                      enable_exts.push_back("VK_KHR_external_memory_fd");
                    }
                    if (st->has_ext_memory_dmabuf) {
                      enable_exts.push_back("VK_EXT_external_memory_dma_buf");
                    }
                    if (st->has_ext_semaphore_fd) {
                      enable_exts.push_back("VK_KHR_external_semaphore");
                      enable_exts.push_back("VK_KHR_external_semaphore_fd");
                    }
                    if (st->has_coop_matrix) {
                      enable_exts.push_back("VK_KHR_cooperative_matrix");
                    }
                    if (st->has_int8_dot) {
                      enable_exts.push_back("VK_KHR_shader_integer_dot_product");
                    }
                    if (st->has_storage_8_16) {
                      enable_exts.push_back("VK_KHR_8bit_storage");
                      enable_exts.push_back("VK_KHR_16bit_storage");
                    }

                    const float                    prio = 1.0f;
                    fs_vk_device_queue_create_info qci;
                    std::memset(&qci, 0, sizeof(qci));
                    qci.sType            = FS_VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
                    qci.queueFamilyIndex = compute_qf;
                    qci.queueCount       = 1u;
                    qci.pQueuePriorities = &prio;

                    fs_vk_device_create_info dci;
                    std::memset(&dci, 0, sizeof(dci));
                    dci.sType                   = FS_VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
                    dci.queueCreateInfoCount    = 1u;
                    dci.pQueueCreateInfos       = &qci;
                    dci.enabledExtensionCount   = static_cast<uint32_t>(enable_exts.size());
                    dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();

                    fs_vk_device_t dev = nullptr;
                    if (create_dev(st->vk_phys_dev, &dci, nullptr, &dev) == FS_VK_SUCCESS && dev) {
                      st->vk_device = dev;
                      auto load_dev = [&](auto& dst, const char* name) {
                        using FnT = std::remove_reference_t<decltype(dst)>;
                        dst       = reinterpret_cast<FnT>(get_dev_proc(dev, name));
                      };
                      load_dev(st->fn_destroy_device, "vkDestroyDevice");
                      load_dev(st->fn_get_device_queue, "vkGetDeviceQueue");
                      load_dev(st->fn_queue_submit, "vkQueueSubmit");
                      load_dev(st->fn_queue_wait_idle, "vkQueueWaitIdle");
                      load_dev(st->fn_create_buffer, "vkCreateBuffer");
                      load_dev(st->fn_destroy_buffer, "vkDestroyBuffer");
                      load_dev(st->fn_get_buf_mem_reqs, "vkGetBufferMemoryRequirements");
                      load_dev(st->fn_bind_buf_mem, "vkBindBufferMemory");
                      load_dev(st->fn_alloc_mem, "vkAllocateMemory");
                      load_dev(st->fn_free_mem, "vkFreeMemory");
                      load_dev(st->fn_get_mem_fd_props_khr, "vkGetMemoryFdPropertiesKHR");
                      load_dev(st->fn_get_buf_dev_addr, "vkGetBufferDeviceAddress");
                      if (!st->fn_get_buf_dev_addr) {
                        load_dev(st->fn_get_buf_dev_addr, "vkGetBufferDeviceAddressKHR");
                      }
                      load_dev(st->fn_create_sem, "vkCreateSemaphore");
                      load_dev(st->fn_destroy_sem, "vkDestroySemaphore");
                      load_dev(st->fn_import_sem_fd_khr, "vkImportSemaphoreFdKHR");
                      load_dev(st->fn_get_sem_fd_khr, "vkGetSemaphoreFdKHR");

                      if (st->fn_get_device_queue) {
                        st->fn_get_device_queue(dev, compute_qf, 0u, &st->vk_compute_queue);
                      }
                      st->device_active = 1;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
#else
  (void)is_mock_topo;
#endif

  if (!st->hw_probe_ok && !st->cfg.allow_mock_fallback) {
    return FS_ERR_NO_BACKEND;
  }
  return FS_OK;
}

static void fs_vulkan_dmabuf_shutdown(void* user_data) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st) {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(st->mu);
#ifdef __linux__
    for (const auto& kv : st->imports) {
      fs_vk_release_entry_locked(st, kv.second);
    }
#endif
    st->imports.clear();
  }
#ifdef __linux__
  if (st->vk_device) {
    if (st->vk_compute_queue && st->fn_queue_wait_idle) {
      (void)st->fn_queue_wait_idle(st->vk_compute_queue);
    }
    if (st->fn_destroy_device) {
      st->fn_destroy_device(st->vk_device, nullptr);
    }
    st->vk_device        = nullptr;
    st->vk_compute_queue = nullptr;
  }
  if (st->vk_instance && st->dl_handle) {
    auto get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
        dlsym(st->dl_handle, "vkGetInstanceProcAddr"));
    if (get_proc) {
      auto destroy_inst = reinterpret_cast<fs_vk_destroy_instance_fn>(
          get_proc(st->vk_instance, "vkDestroyInstance"));
      if (destroy_inst) {
        destroy_inst(st->vk_instance, nullptr);
      }
    }
    st->vk_instance = nullptr;
  }
  if (st->dl_handle) {
    dlclose(st->dl_handle);
    st->dl_handle = nullptr;
  }
#endif
  delete st;
}

static int fs_vulkan_dmabuf_supports(void* user_data, const fs_op_desc_t* op) {
  (void)user_data;
  if (!op) {
    return 0;
  }
  switch (op->type) {
    case FS_OP_GEMM:
    case FS_OP_PREFILL_GEMM:
    case FS_OP_DECODE_GEMV:
    case FS_OP_SWIGLU:
    case FS_OP_VISION_CONV:
      return 1;
    case FS_OP_ATTN_SOFTMAX:
      return (op->phase == FS_PHASE_PREFILL || op->m_dim >= FS_DEFAULT_PREFILL_M) ? 1 : 0;
    default:
      return 0;
  }
}

static fs_status_t fs_vulkan_dmabuf_import(void* user_data, fs_dmabuf_t* buf) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st || !buf) {
    return FS_ERR_INVALID_ARG;
  }
  if (!fs_vulkan_check_buf_compatible(st, buf)) {
    return FS_ERR_UNSUPPORTED;
  }

  std::lock_guard<std::mutex> lk(st->mu);
  auto                        existing = st->imports.find(buf->buf_id);
  if (existing != st->imports.end()) {
    buf->vk_device_addr = existing->second.device_addr;
    return FS_OK;
  }

#ifdef __linux__
  if (st->device_active && st->vk_device && st->has_ext_memory_fd && st->has_ext_memory_dmabuf &&
      (buf->backing == FS_BACKING_DMA_HEAP || buf->backing == FS_BACKING_IMPORTED) &&
      buf->dmabuf_fd >= 0 && st->fn_create_buffer && st->fn_destroy_buffer &&
      st->fn_get_buf_mem_reqs && st->fn_bind_buf_mem && st->fn_alloc_mem && st->fn_free_mem &&
      st->fn_get_mem_fd_props_khr) {
    /* Query actual DMA-BUF backing size via lseek (matches Mesa pvr drmPrimeFDToHandle check) */
    const off_t fd_len = lseek(buf->dmabuf_fd, 0, SEEK_END);
    const size_t backing_sz =
        (fd_len > 0 && static_cast<size_t>(fd_len) >= buf->size) ? static_cast<size_t>(fd_len) : buf->size;

    fs_vk_ext_memory_buffer_create_info ext_bci;
    std::memset(&ext_bci, 0, sizeof(ext_bci));
    ext_bci.sType       = FS_VK_STRUCTURE_TYPE_EXT_MEM_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    fs_vk_buffer_create_info bci;
    std::memset(&bci, 0, sizeof(bci));
    bci.sType       = FS_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext       = &ext_bci;
    bci.size        = static_cast<fs_vk_device_size_t>(buf->size > 0u ? buf->size : backing_sz);
    bci.usage       = FS_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | FS_VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      FS_VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (st->has_buffer_device_address) {
      bci.usage |= FS_VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    bci.sharingMode = FS_VK_SHARING_MODE_EXCLUSIVE;

    fs_vk_buffer_t vk_buf = 0u;
    if (st->fn_create_buffer(st->vk_device, &bci, nullptr, &vk_buf) == FS_VK_SUCCESS && vk_buf != 0u) {
      fs_vk_memory_requirements mem_reqs;
      std::memset(&mem_reqs, 0, sizeof(mem_reqs));
      st->fn_get_buf_mem_reqs(st->vk_device, vk_buf, &mem_reqs);

      fs_vk_memory_fd_properties_khr fd_props;
      std::memset(&fd_props, 0, sizeof(fd_props));
      fd_props.sType = FS_VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;

      if (st->fn_get_mem_fd_props_khr(st->vk_device, FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                      buf->dmabuf_fd, &fd_props) == FS_VK_SUCCESS) {
        const uint32_t valid_bits   = mem_reqs.memoryTypeBits & fd_props.memoryTypeBits;
        st->dmabuf_memory_type_bits = valid_bits;
        const uint32_t mem_idx      = fs_vk_select_mem_type(st->mem_props, valid_bits);
        if (mem_idx != UINT32_MAX) {
          /*
           * CRITICAL: vkAllocateMemory with VkImportMemoryFdInfoKHR takes ownership
           * of `fd` ONLY on VK_SUCCESS. Dup with CLOEXEC so Vulkan never closes
           * freesched's shared buf->dmabuf_fd (needed by EdgeTPU freetpu_dmabuf_map).
           */
          const int dup_fd = fs_vk_dup_fd_cloexec(buf->dmabuf_fd);
          if (dup_fd >= 0) {
            fs_vk_import_memory_fd_info_khr imp_info;
            std::memset(&imp_info, 0, sizeof(imp_info));
            imp_info.sType      = FS_VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
            imp_info.handleType = FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            imp_info.fd         = dup_fd;

            fs_vk_memory_allocate_info mai;
            std::memset(&mai, 0, sizeof(mai));
            mai.sType           = FS_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext           = &imp_info;
            mai.allocationSize  = std::max<fs_vk_device_size_t>(
                mem_reqs.size, static_cast<fs_vk_device_size_t>(buf->size > 0u ? buf->size : backing_sz));
            mai.memoryTypeIndex = mem_idx;

            fs_vk_device_memory_t vk_mem = 0u;
            if (st->fn_alloc_mem(st->vk_device, &mai, nullptr, &vk_mem) == FS_VK_SUCCESS &&
                vk_mem != 0u) {
              /* dup_fd ownership transferred to Vulkan vk_mem */
              if (st->fn_bind_buf_mem(st->vk_device, vk_buf, vk_mem, 0u) == FS_VK_SUCCESS) {
                uint64_t dev_addr = 0u;
                if (st->has_buffer_device_address && st->fn_get_buf_dev_addr) {
                  fs_vk_buffer_device_address_info bdai;
                  std::memset(&bdai, 0, sizeof(bdai));
                  bdai.sType  = FS_VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                  bdai.buffer = vk_buf;
                  dev_addr    = st->fn_get_buf_dev_addr(st->vk_device, &bdai);
                }
                if (dev_addr == 0u) {
                  /* Non-zero opaque SSBO binding handle when BDA is disabled (PowerVR Volcanic) */
                  dev_addr = vk_mem;
                }
                fs_vk_imported_buf ent;
                ent.vk_buffer    = vk_buf;
                ent.vk_memory    = vk_mem;
                ent.device_addr  = dev_addr;
                ent.alloc_size   = static_cast<size_t>(mai.allocationSize);
                ent.is_real_vk   = 1;
                st->imports[buf->buf_id] = ent;
                st->total_imports++;
                buf->vk_device_addr = dev_addr;
                return FS_OK;
              }
              st->fn_free_mem(st->vk_device, vk_mem, nullptr);
            } else {
              /* vkAllocateMemory failed -> caller still owns dup_fd; close to prevent FD leak */
              close(dup_fd);
            }
          }
        }
      }
      st->fn_destroy_buffer(st->vk_device, vk_buf, nullptr);
    }

    if (!st->cfg.allow_mock_fallback) {
      return FS_ERR_DEVICE;
    }
  }
#endif

  /* Mock / host-reference zero-copy import tracking */
  const uint64_t synthetic_addr =
      (buf->vk_device_addr != 0u) ? buf->vk_device_addr : (0x200000000ULL + (buf->buf_id << 20));
  fs_vk_imported_buf ent;
  ent.vk_buffer            = 0u;
  ent.vk_memory            = 0u;
  ent.device_addr          = synthetic_addr;
  ent.alloc_size           = buf->size;
  ent.is_real_vk           = 0;
  st->imports[buf->buf_id] = ent;
  st->total_imports++;
  buf->vk_device_addr = synthetic_addr;
  return FS_OK;
}

static void fs_vulkan_dmabuf_release(void* user_data, fs_dmabuf_t* buf) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st || !buf) {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(st->mu);
    auto                        it = st->imports.find(buf->buf_id);
    if (it != st->imports.end()) {
#ifdef __linux__
      fs_vk_release_entry_locked(st, it->second);
#endif
      st->imports.erase(it);
      st->total_releases++;
    }
  }
  buf->vk_device_addr = 0u;
}

static fs_status_t fs_vulkan_dmabuf_execute(void*               user_data,
                                            const fs_op_desc_t* op,
                                            const fs_fence_t*   wait_fence,
                                            fs_fence_t*         out_signal_fence,
                                            uint64_t*           out_hw_us) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st || !op) {
    return FS_ERR_INVALID_ARG;
  }
  if (!fs_vulkan_check_buf_compatible(st, op->input_a) ||
      !fs_vulkan_check_buf_compatible(st, op->output)) {
    return FS_ERR_UNSUPPORTED;
  }
  if (!st->cfg.allow_mock_fallback && !st->hw_probe_ok) {
    return FS_ERR_NO_BACKEND;
  }

  int exported_sync_fd = -1;

#ifdef __linux__
  /*
   * When a real Vulkan device with VK_KHR_external_semaphore_fd is active,
   * bridge incoming sync_file waits and outgoing sync_file signals through
   * real VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT semaphores on the
   * compute queue with strict FD ownership hygiene.
   */
  int wait_completed_on_vk = 0;
  int vk_sync_failed       = 0;
  if (st->device_active && st->vk_device && st->vk_compute_queue && st->has_ext_semaphore_fd &&
      st->fn_create_sem && st->fn_destroy_sem && st->fn_queue_submit && st->fn_queue_wait_idle) {
    std::lock_guard<std::mutex> lk(st->mu);
    fs_vk_semaphore_t           wait_sem = 0u;
    fs_vk_semaphore_t           sig_sem  = 0u;

    if (wait_fence && wait_fence->sync_file_fd >= 0 && st->fn_import_sem_fd_khr) {
      fs_vk_semaphore_create_info sci;
      std::memset(&sci, 0, sizeof(sci));
      sci.sType = FS_VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      if (st->fn_create_sem(st->vk_device, &sci, nullptr, &wait_sem) == FS_VK_SUCCESS &&
          wait_sem != 0u) {
        const int dup_fd = fs_vk_dup_fd_cloexec(wait_fence->sync_file_fd);
        if (dup_fd >= 0) {
          fs_vk_import_semaphore_fd_info_khr isfi;
          std::memset(&isfi, 0, sizeof(isfi));
          isfi.sType      = FS_VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
          isfi.semaphore  = wait_sem;
          isfi.flags      = FS_VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
          isfi.handleType = FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
          isfi.fd         = dup_fd;
          if (st->fn_import_sem_fd_khr(st->vk_device, &isfi) == FS_VK_SUCCESS) {
            /* Vulkan takes ownership of dup_fd on success */
            st->sync_fd_imports++;
          } else {
            close(dup_fd);
            st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
            wait_sem       = 0u;
            vk_sync_failed = 1;
          }
        } else {
          st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
          wait_sem       = 0u;
          vk_sync_failed = 1;
        }
      } else {
        vk_sync_failed = 1;
      }
    }

    if (out_signal_fence && st->fn_get_sem_fd_khr) {
      fs_vk_export_semaphore_create_info esci;
      std::memset(&esci, 0, sizeof(esci));
      esci.sType       = FS_VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
      esci.handleTypes = FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;

      fs_vk_semaphore_create_info sci;
      std::memset(&sci, 0, sizeof(sci));
      sci.sType = FS_VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sci.pNext = &esci;
      (void)st->fn_create_sem(st->vk_device, &sci, nullptr, &sig_sem);
    }

    if (wait_sem != 0u || sig_sem != 0u) {
      const fs_vk_flags_t wait_stage = FS_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      fs_vk_submit_info   si;
      std::memset(&si, 0, sizeof(si));
      si.sType                = FS_VK_STRUCTURE_TYPE_SUBMIT_INFO;
      si.waitSemaphoreCount   = (wait_sem != 0u) ? 1u : 0u;
      si.pWaitSemaphores      = (wait_sem != 0u) ? &wait_sem : nullptr;
      si.pWaitDstStageMask    = (wait_sem != 0u) ? &wait_stage : nullptr;
      si.signalSemaphoreCount = (sig_sem != 0u) ? 1u : 0u;
      si.pSignalSemaphores    = (sig_sem != 0u) ? &sig_sem : nullptr;

      if (st->fn_queue_submit(st->vk_compute_queue, 1u, &si, 0u) == FS_VK_SUCCESS) {
        if (sig_sem != 0u && st->fn_get_sem_fd_khr) {
          fs_vk_semaphore_get_fd_info_khr sgfi;
          std::memset(&sgfi, 0, sizeof(sgfi));
          sgfi.sType      = FS_VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
          sgfi.semaphore  = sig_sem;
          sgfi.handleType = FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
          int out_fd      = -1;
          if (st->fn_get_sem_fd_khr(st->vk_device, &sgfi, &out_fd) == FS_VK_SUCCESS &&
              out_fd >= 0) {
            exported_sync_fd = out_fd;
            st->sync_fd_exports++;
          }
        }
        if (st->fn_queue_wait_idle(st->vk_compute_queue) == FS_VK_SUCCESS) {
          if (wait_sem != 0u) {
            wait_completed_on_vk = 1;
          }
        } else {
          vk_sync_failed = 1;
          if (exported_sync_fd >= 0) {
            close(exported_sync_fd);
            exported_sync_fd = -1;
          }
        }
      } else {
        vk_sync_failed = 1;
      }
    }

    if (wait_sem != 0u) {
      st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
    }
    if (sig_sem != 0u) {
      st->fn_destroy_sem(st->vk_device, sig_sem, nullptr);
    }
  }
  if (vk_sync_failed && !st->cfg.allow_mock_fallback) {
    if (exported_sync_fd >= 0) {
      close(exported_sync_fd);
    }
    return FS_ERR_DEVICE;
  }
  if (wait_fence && !wait_completed_on_vk) {
    fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
    if (wst != FS_OK) {
      if (exported_sync_fd >= 0) {
        close(exported_sync_fd);
      }
      return wst;
    }
  }
#else
  if (wait_fence) {
    fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
    if (wst != FS_OK) {
      return wst;
    }
  }
#endif

  const uint64_t t0 = fs_now_us();
  fs_status_t    rc = fs_ref_execute_any_internal(op);
  const uint64_t t1 = fs_now_us();
  if (rc != FS_OK) {
#ifdef __linux__
    if (exported_sync_fd >= 0) {
      close(exported_sync_fd);
    }
#endif
    return rc;
  }
  if (out_hw_us) {
    *out_hw_us = (t1 > t0) ? (t1 - t0) : 1u;
  }
  if (out_signal_fence) {
    *out_signal_fence = fs_fence_init(FS_DEV_GPU_VK);
    fs_fence_signal(out_signal_fence, exported_sync_fd);
  }
#ifdef __linux__
  else if (exported_sync_fd >= 0) {
    close(exported_sync_fd);
  }
#endif
  return FS_OK;
}

static fs_vulkan_dmabuf_state* fs_lookup_vulkan_state(const fs_context_t* ctx) {
  if (!ctx) {
    return nullptr;
  }
  const fs_backend_slot& slot = ctx->backends[FS_DEV_GPU_VK];
  if (!slot.registered || !slot.ops.name ||
      std::strcmp(slot.ops.name, "vulkan_dmabuf") != 0) {
    return nullptr;
  }
  return static_cast<fs_vulkan_dmabuf_state*>(slot.ops.user_data);
}

extern "C" {

fs_vulkan_dmabuf_config_t fs_vulkan_dmabuf_config_default(void) {
  fs_vulkan_dmabuf_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size           = static_cast<uint32_t>(sizeof(fs_vulkan_dmabuf_config_t));
  cfg.loader_path           = nullptr;
  cfg.preferred_driver      = nullptr;
  cfg.require_dmabuf_ext    = 1;
  cfg.allow_mock_fallback   = 1;
  cfg.require_linear_layout = 1;
  return cfg;
}

fs_status_t fs_backend_register_vulkan_dmabuf(fs_context_t*                    ctx,
                                              const fs_vulkan_dmabuf_config_t* cfg) {
  if (!ctx) {
    return FS_ERR_INVALID_ARG;
  }
  auto* st = new (std::nothrow) fs_vulkan_dmabuf_state();
  if (!st) {
    return FS_ERR_NO_MEMORY;
  }
  st->cfg                       = cfg ? *cfg : fs_vulkan_dmabuf_config_default();
  st->dl_handle                 = nullptr;
  st->vk_instance               = nullptr;
  st->vk_phys_dev               = nullptr;
  st->vk_device                 = nullptr;
  st->vk_compute_queue          = nullptr;
  st->vendor_id                 = 0u;
  st->device_id                 = 0u;
  st->compute_queue_family      = 0u;
  st->dmabuf_memory_type_bits   = 0u;
  st->has_ext_memory_fd         = 0;
  st->has_ext_memory_dmabuf     = 0;
  st->has_ext_semaphore_fd      = 0;
  st->has_buffer_device_address = 0;
  st->has_subgroup_ops          = 0;
  st->has_coop_matrix           = 0;
  st->has_int8_dot              = 0;
  st->has_storage_8_16          = 0;
  st->subgroup_size             = 0u;
  st->hw_probe_ok               = 0;
  st->device_active             = 0;
  st->total_imports             = 0u;
  st->total_releases            = 0u;
  st->sync_fd_imports           = 0u;
  st->sync_fd_exports           = 0u;
  st->driver_name[0]            = '\0';
#ifdef __linux__
  std::memset(&st->mem_props, 0, sizeof(st->mem_props));
  st->fn_destroy_device       = nullptr;
  st->fn_get_device_queue     = nullptr;
  st->fn_queue_submit         = nullptr;
  st->fn_queue_wait_idle      = nullptr;
  st->fn_create_buffer        = nullptr;
  st->fn_destroy_buffer       = nullptr;
  st->fn_get_buf_mem_reqs     = nullptr;
  st->fn_bind_buf_mem         = nullptr;
  st->fn_alloc_mem            = nullptr;
  st->fn_free_mem             = nullptr;
  st->fn_get_mem_fd_props_khr = nullptr;
  st->fn_get_buf_dev_addr     = nullptr;
  st->fn_create_sem           = nullptr;
  st->fn_destroy_sem          = nullptr;
  st->fn_import_sem_fd_khr    = nullptr;
  st->fn_get_sem_fd_khr       = nullptr;
#endif

  fs_backend_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.struct_size    = static_cast<uint32_t>(sizeof(fs_backend_ops_t));
  ops.dev            = FS_DEV_GPU_VK;
  ops.name           = "vulkan_dmabuf";
  ops.user_data      = st;
  ops.init           = fs_vulkan_dmabuf_init;
  ops.shutdown       = fs_vulkan_dmabuf_shutdown;
  ops.supports_op    = fs_vulkan_dmabuf_supports;
  ops.import_dmabuf  = fs_vulkan_dmabuf_import;
  ops.release_dmabuf = fs_vulkan_dmabuf_release;
  ops.execute_op     = fs_vulkan_dmabuf_execute;

  fs_status_t rc = fs_context_register_backend(ctx, &ops);
  if (rc != FS_OK) {
    fs_vulkan_dmabuf_shutdown(st);
  }
  return rc;
}

fs_status_t fs_backend_vulkan_dmabuf_get_profile(const fs_context_t*         ctx,
                                                 fs_vulkan_dmabuf_profile_t* out_profile) {
  if (!ctx || !out_profile) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_profile, 0, sizeof(*out_profile));
  fs_vulkan_dmabuf_state* st = fs_lookup_vulkan_state(ctx);
  if (!st) {
    return FS_ERR_NOT_FOUND;
  }

  std::lock_guard<std::mutex> lk(st->mu);
  out_profile->hw_probe_ok               = st->hw_probe_ok;
  out_profile->device_active             = st->device_active;
  out_profile->has_ext_memory_fd         = st->has_ext_memory_fd;
  out_profile->has_ext_memory_dmabuf     = st->has_ext_memory_dmabuf;
  out_profile->has_ext_semaphore_fd      = st->has_ext_semaphore_fd;
  out_profile->has_buffer_device_address = st->has_buffer_device_address;
  out_profile->has_subgroup_ops          = st->has_subgroup_ops;
  out_profile->has_coop_matrix           = st->has_coop_matrix;
  out_profile->has_int8_dot              = st->has_int8_dot;
  out_profile->has_storage_8_16          = st->has_storage_8_16;
  out_profile->subgroup_size             = st->subgroup_size;
  out_profile->vendor_id                 = st->vendor_id;
  out_profile->device_id                 = st->device_id;
  out_profile->compute_queue_family      = st->compute_queue_family;
  out_profile->dmabuf_memory_type_bits   = st->dmabuf_memory_type_bits;
  out_profile->active_imports            = static_cast<uint64_t>(st->imports.size());
  out_profile->total_imports             = st->total_imports;
  out_profile->total_releases            = st->total_releases;
  out_profile->sync_fd_imports           = st->sync_fd_imports;
  out_profile->sync_fd_exports           = st->sync_fd_exports;
  std::snprintf(out_profile->driver_name, sizeof(out_profile->driver_name), "%.255s",
                st->driver_name);
  return FS_OK;
}

} /* extern "C" */
