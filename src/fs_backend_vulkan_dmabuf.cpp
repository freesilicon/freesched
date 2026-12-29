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
#include "fs_vk_volcanic_spirv_embed.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <android/log.h>
#define FS_VK_DIAG_WARN(...) __android_log_print(ANDROID_LOG_WARN, "FreeSchedVkDmabuf", __VA_ARGS__)
#else
#define FS_VK_DIAG_WARN(...) ((void)0)
#endif

/* Minimal standard Khronos Vulkan 1.1+ C ABI declarations (zero SDK header dep) */
typedef int32_t  fs_vk_result_t;
typedef uint32_t fs_vk_bool32_t;
typedef uint32_t fs_vk_flags_t;
typedef uint64_t fs_vk_device_size_t;
typedef uint64_t fs_vk_buffer_t;
typedef uint64_t fs_vk_device_memory_t;
typedef uint64_t fs_vk_semaphore_t;
typedef uint64_t fs_vk_shader_module_t;
typedef uint64_t fs_vk_pipeline_t;
typedef uint64_t fs_vk_pipeline_layout_t;
typedef uint64_t fs_vk_pipeline_cache_t;
typedef uint64_t fs_vk_descriptor_set_layout_t;
typedef uint64_t fs_vk_descriptor_pool_t;
typedef uint64_t fs_vk_descriptor_set_t;
typedef uint64_t fs_vk_command_pool_t;
typedef uint64_t fs_vk_fence_t;
typedef uint64_t fs_vk_query_pool_t;
typedef void*    fs_vk_instance_t;
typedef void*    fs_vk_physical_device_t;
typedef void*    fs_vk_device_t;
typedef void*    fs_vk_queue_t;
typedef void*    fs_vk_command_buffer_t;
typedef void (*fs_vk_void_fn)(void);

static constexpr fs_vk_result_t FS_VK_SUCCESS                                      = 0;
static constexpr fs_vk_result_t FS_VK_TIMEOUT                                      = 2;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_APPLICATION_INFO              = 0u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO          = 1u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO      = 2u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO            = 3u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SUBMIT_INFO                   = 4u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO          = 5u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_FENCE_CREATE_INFO             = 8u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO         = 9u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO        = 11u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO            = 12u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO     = 16u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CI      = 18u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO  = 29u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO   = 30u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CI      = 32u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO   = 33u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO  = 34u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET          = 35u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO      = 39u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO  = 40u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO     = 42u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_EXT_MEM_BUFFER_CREATE_INFO    = 1000072000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR     = 1000074000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR      = 1000074001u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR  = 1000079000u;
static constexpr uint32_t       FS_VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO    = 1000244001u;

static constexpr uint32_t FS_VK_API_VERSION_1_1                            = (1u << 22) | (1u << 12);
static constexpr uint32_t FS_VK_API_VERSION_1_2                            = (1u << 22) | (2u << 12);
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
static constexpr uint32_t FS_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT           = 0x00000002u;
static constexpr uint32_t FS_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT          = 0x00000004u;
static constexpr uint32_t FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT     = 0x00000200u;
static constexpr uint32_t FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT      = 0x00000010u;
static constexpr uint32_t FS_VK_SEMAPHORE_IMPORT_TEMPORARY_BIT             = 0x00000001u;
static constexpr uint32_t FS_VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT             = 0x00000001u;
static constexpr uint32_t FS_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT          = 0x00000800u;
static constexpr uint32_t FS_VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT          = 0x00002000u;
static constexpr uint32_t FS_VK_SHADER_STAGE_COMPUTE_BIT                   = 0x00000020u;
static constexpr uint32_t FS_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER             = 7u;
static constexpr uint32_t FS_VK_PIPELINE_BIND_POINT_COMPUTE                = 1u;
static constexpr uint32_t FS_VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT      = 0x00000002u;
static constexpr uint32_t FS_VK_COMMAND_BUFFER_LEVEL_PRIMARY               = 0u;
static constexpr uint32_t FS_VK_QUERY_TYPE_TIMESTAMP                       = 2u;
static constexpr uint32_t FS_VK_QUERY_RESULT_64_BIT                        = 1u;
static constexpr uint32_t FS_VK_QUERY_RESULT_WAIT_BIT                      = 2u;
static constexpr uint64_t FS_VK_WHOLE_SIZE                                 = ~0ULL;
static constexpr uint32_t FS_VK_VENDOR_ID_IMAGINATION                      = 0x1010u;
static constexpr uint32_t FS_VK_VENDOR_ID_QUALCOMM                         = 0x5143u;
static constexpr uint32_t FS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES2 = 1000059001u;
static constexpr uint32_t FS_VK_STRUCTURE_TYPE_PHYS_DEVICE_SUBGROUP_PROPS  = 1000094000u;
static constexpr uint32_t FS_VK_STRUCTURE_TYPE_PHYS_DEVICE_DRIVER_PROPS    = 1000196000u;

struct fs_vk_phys_dev_driver_props {
  uint32_t sType;
  void*    pNext;
  uint32_t driverID;
  char     driverName[256];
  char     driverInfo[256];
  uint8_t  conformanceVersion[4];
};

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
static_assert(sizeof(fs_vk_physical_device_properties_head) >= 824u,
              "fs_vk_physical_device_properties_head must cover VkPhysicalDeviceProperties");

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
typedef fs_vk_result_t (*fs_vk_negotiate_icd_fn)(uint32_t*);

struct fs_vk_shader_module_create_info {
  uint32_t        sType;
  const void*     pNext;
  fs_vk_flags_t   flags;
  size_t          codeSize;
  const uint32_t* pCode;
};
static_assert(sizeof(fs_vk_shader_module_create_info) == 40u, "VkShaderModuleCreateInfo size");

struct fs_vk_pipeline_shader_stage_create_info {
  uint32_t               sType;
  const void*            pNext;
  fs_vk_flags_t          flags;
  fs_vk_flags_t          stage;
  fs_vk_shader_module_t  module;
  const char*            pName;
  const void*            pSpecializationInfo;
};
static_assert(sizeof(fs_vk_pipeline_shader_stage_create_info) == 48u,
              "VkPipelineShaderStageCreateInfo size");

struct fs_vk_compute_pipeline_create_info {
  uint32_t                                sType;
  const void*                             pNext;
  fs_vk_flags_t                           flags;
  fs_vk_pipeline_shader_stage_create_info stage;
  fs_vk_pipeline_layout_t                 layout;
  fs_vk_pipeline_t                        basePipelineHandle;
  int32_t                                 basePipelineIndex;
};
static_assert(sizeof(fs_vk_compute_pipeline_create_info) == 96u,
              "VkComputePipelineCreateInfo size");

struct fs_vk_push_constant_range {
  fs_vk_flags_t stageFlags;
  uint32_t      offset;
  uint32_t      size;
};
static_assert(sizeof(fs_vk_push_constant_range) == 12u, "VkPushConstantRange size");

struct fs_vk_pipeline_layout_create_info {
  uint32_t                         sType;
  const void*                      pNext;
  fs_vk_flags_t                    flags;
  uint32_t                         setLayoutCount;
  const fs_vk_descriptor_set_layout_t* pSetLayouts;
  uint32_t                         pushConstantRangeCount;
  const fs_vk_push_constant_range* pPushConstantRanges;
};
static_assert(sizeof(fs_vk_pipeline_layout_create_info) == 48u, "VkPipelineLayoutCreateInfo size");

struct fs_vk_descriptor_set_layout_binding {
  uint32_t      binding;
  uint32_t      descriptorType;
  uint32_t      descriptorCount;
  fs_vk_flags_t stageFlags;
  const void*   pImmutableSamplers;
};
static_assert(sizeof(fs_vk_descriptor_set_layout_binding) == 24u,
              "VkDescriptorSetLayoutBinding size");

struct fs_vk_descriptor_set_layout_create_info {
  uint32_t                                   sType;
  const void*                                pNext;
  fs_vk_flags_t                              flags;
  uint32_t                                   bindingCount;
  const fs_vk_descriptor_set_layout_binding* pBindings;
};
static_assert(sizeof(fs_vk_descriptor_set_layout_create_info) == 32u,
              "VkDescriptorSetLayoutCreateInfo size");

struct fs_vk_descriptor_pool_size {
  uint32_t type;
  uint32_t descriptorCount;
};
static_assert(sizeof(fs_vk_descriptor_pool_size) == 8u, "VkDescriptorPoolSize size");

struct fs_vk_descriptor_pool_create_info {
  uint32_t                          sType;
  const void*                       pNext;
  fs_vk_flags_t                     flags;
  uint32_t                          maxSets;
  uint32_t                          poolSizeCount;
  const fs_vk_descriptor_pool_size* pPoolSizes;
};
static_assert(sizeof(fs_vk_descriptor_pool_create_info) == 40u, "VkDescriptorPoolCreateInfo size");

struct fs_vk_descriptor_set_allocate_info {
  uint32_t                             sType;
  const void*                          pNext;
  fs_vk_descriptor_pool_t              descriptorPool;
  uint32_t                             descriptorSetCount;
  const fs_vk_descriptor_set_layout_t* pSetLayouts;
};
static_assert(sizeof(fs_vk_descriptor_set_allocate_info) == 40u,
              "VkDescriptorSetAllocateInfo size");

struct fs_vk_descriptor_buffer_info {
  fs_vk_buffer_t      buffer;
  fs_vk_device_size_t offset;
  fs_vk_device_size_t range;
};
static_assert(sizeof(fs_vk_descriptor_buffer_info) == 24u, "VkDescriptorBufferInfo size");

struct fs_vk_write_descriptor_set {
  uint32_t                            sType;
  const void*                         pNext;
  fs_vk_descriptor_set_t              dstSet;
  uint32_t                            dstBinding;
  uint32_t                            dstArrayElement;
  uint32_t                            descriptorCount;
  uint32_t                            descriptorType;
  const void*                         pImageInfo;
  const fs_vk_descriptor_buffer_info* pBufferInfo;
  const void*                         pTexelBufferView;
};
static_assert(sizeof(fs_vk_write_descriptor_set) == 64u, "VkWriteDescriptorSet size");

struct fs_vk_command_pool_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
  uint32_t      queueFamilyIndex;
};
static_assert(sizeof(fs_vk_command_pool_create_info) == 24u, "VkCommandPoolCreateInfo size");

struct fs_vk_command_buffer_allocate_info {
  uint32_t             sType;
  const void*          pNext;
  fs_vk_command_pool_t commandPool;
  uint32_t             level;
  uint32_t             commandBufferCount;
};
static_assert(sizeof(fs_vk_command_buffer_allocate_info) == 32u,
              "VkCommandBufferAllocateInfo size");

struct fs_vk_command_buffer_begin_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
  const void*   pInheritanceInfo;
};
static_assert(sizeof(fs_vk_command_buffer_begin_info) == 32u, "VkCommandBufferBeginInfo size");

struct fs_vk_fence_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
};
static_assert(sizeof(fs_vk_fence_create_info) == 24u, "VkFenceCreateInfo size");

struct fs_vk_query_pool_create_info {
  uint32_t      sType;
  const void*   pNext;
  fs_vk_flags_t flags;
  uint32_t      queryType;
  uint32_t      queryCount;
  fs_vk_flags_t pipelineStatistics;
};
static_assert(sizeof(fs_vk_query_pool_create_info) == 32u, "VkQueryPoolCreateInfo size");

struct fs_vk_gemm_push_consts {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t act_kind;
  uint32_t reserved;
};
static_assert(sizeof(fs_vk_gemm_push_consts) == 20u, "Push constants must be 20 bytes");

typedef fs_vk_result_t (*fs_vk_create_shader_module_fn)(fs_vk_device_t,
                                                        const fs_vk_shader_module_create_info*,
                                                        const void*, fs_vk_shader_module_t*);
typedef void (*fs_vk_destroy_shader_module_fn)(fs_vk_device_t, fs_vk_shader_module_t, const void*);
typedef fs_vk_result_t (*fs_vk_create_desc_set_layout_fn)(fs_vk_device_t,
                                                          const fs_vk_descriptor_set_layout_create_info*,
                                                          const void*, fs_vk_descriptor_set_layout_t*);
typedef void (*fs_vk_destroy_desc_set_layout_fn)(fs_vk_device_t, fs_vk_descriptor_set_layout_t,
                                                 const void*);
typedef fs_vk_result_t (*fs_vk_create_pipeline_layout_fn)(fs_vk_device_t,
                                                          const fs_vk_pipeline_layout_create_info*,
                                                          const void*, fs_vk_pipeline_layout_t*);
typedef void (*fs_vk_destroy_pipeline_layout_fn)(fs_vk_device_t, fs_vk_pipeline_layout_t,
                                                 const void*);
typedef fs_vk_result_t (*fs_vk_create_compute_pipelines_fn)(
    fs_vk_device_t, fs_vk_pipeline_cache_t, uint32_t,
    const fs_vk_compute_pipeline_create_info*, const void*, fs_vk_pipeline_t*);
typedef void (*fs_vk_destroy_pipeline_fn)(fs_vk_device_t, fs_vk_pipeline_t, const void*);
typedef fs_vk_result_t (*fs_vk_create_desc_pool_fn)(fs_vk_device_t,
                                                    const fs_vk_descriptor_pool_create_info*,
                                                    const void*, fs_vk_descriptor_pool_t*);
typedef void (*fs_vk_destroy_desc_pool_fn)(fs_vk_device_t, fs_vk_descriptor_pool_t, const void*);
typedef fs_vk_result_t (*fs_vk_alloc_desc_sets_fn)(fs_vk_device_t,
                                                    const fs_vk_descriptor_set_allocate_info*,
                                                    fs_vk_descriptor_set_t*);
typedef void (*fs_vk_update_desc_sets_fn)(fs_vk_device_t, uint32_t,
                                          const fs_vk_write_descriptor_set*, uint32_t, const void*);
typedef fs_vk_result_t (*fs_vk_create_cmd_pool_fn)(fs_vk_device_t,
                                                   const fs_vk_command_pool_create_info*,
                                                   const void*, fs_vk_command_pool_t*);
typedef void (*fs_vk_destroy_cmd_pool_fn)(fs_vk_device_t, fs_vk_command_pool_t, const void*);
typedef fs_vk_result_t (*fs_vk_alloc_cmd_bufs_fn)(fs_vk_device_t,
                                                  const fs_vk_command_buffer_allocate_info*,
                                                  fs_vk_command_buffer_t*);
typedef fs_vk_result_t (*fs_vk_reset_cmd_buf_fn)(fs_vk_command_buffer_t, fs_vk_flags_t);
typedef fs_vk_result_t (*fs_vk_begin_cmd_buf_fn)(fs_vk_command_buffer_t,
                                                 const fs_vk_command_buffer_begin_info*);
typedef fs_vk_result_t (*fs_vk_end_cmd_buf_fn)(fs_vk_command_buffer_t);
typedef void (*fs_vk_cmd_bind_pipeline_fn)(fs_vk_command_buffer_t, uint32_t, fs_vk_pipeline_t);
typedef void (*fs_vk_cmd_bind_desc_sets_fn)(fs_vk_command_buffer_t, uint32_t,
                                            fs_vk_pipeline_layout_t, uint32_t, uint32_t,
                                            const fs_vk_descriptor_set_t*, uint32_t,
                                            const uint32_t*);
typedef void (*fs_vk_cmd_push_constants_fn)(fs_vk_command_buffer_t, fs_vk_pipeline_layout_t,
                                            fs_vk_flags_t, uint32_t, uint32_t, const void*);
typedef void (*fs_vk_cmd_dispatch_fn)(fs_vk_command_buffer_t, uint32_t, uint32_t, uint32_t);
typedef fs_vk_result_t (*fs_vk_create_fence_fn)(fs_vk_device_t, const fs_vk_fence_create_info*,
                                                const void*, fs_vk_fence_t*);
typedef void (*fs_vk_destroy_fence_fn)(fs_vk_device_t, fs_vk_fence_t, const void*);
typedef fs_vk_result_t (*fs_vk_reset_fences_fn)(fs_vk_device_t, uint32_t, const fs_vk_fence_t*);
typedef fs_vk_result_t (*fs_vk_wait_for_fences_fn)(fs_vk_device_t, uint32_t, const fs_vk_fence_t*,
                                                  fs_vk_bool32_t, uint64_t);
typedef fs_vk_result_t (*fs_vk_create_query_pool_fn)(fs_vk_device_t,
                                                     const fs_vk_query_pool_create_info*,
                                                     const void*, fs_vk_query_pool_t*);
typedef void (*fs_vk_destroy_query_pool_fn)(fs_vk_device_t, fs_vk_query_pool_t, const void*);
typedef void (*fs_vk_cmd_reset_query_pool_fn)(fs_vk_command_buffer_t, fs_vk_query_pool_t,
                                              uint32_t, uint32_t);
typedef void (*fs_vk_cmd_write_timestamp_fn)(fs_vk_command_buffer_t, fs_vk_flags_t,
                                             fs_vk_query_pool_t, uint32_t);
typedef fs_vk_result_t (*fs_vk_get_query_pool_results_fn)(fs_vk_device_t, fs_vk_query_pool_t,
                                                          uint32_t, uint32_t, size_t, void*,
                                                          fs_vk_device_size_t, fs_vk_flags_t);
typedef fs_vk_result_t (*fs_vk_map_memory_fn)(fs_vk_device_t, fs_vk_device_memory_t,
                                              fs_vk_device_size_t, fs_vk_device_size_t,
                                              fs_vk_flags_t, void**);
typedef void (*fs_vk_unmap_memory_fn)(fs_vk_device_t, fs_vk_device_memory_t);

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
  size_t   vk_size;
  size_t   vk_offset;
  size_t   data_size;
  void*    mapped_ptr;
  uint64_t uploaded_gen;
  int      is_real_vk;
  int      is_staging;
};

#ifdef __linux__
static constexpr uint32_t FS_VK_DESC_CACHE_CAP = 16u;
#endif

struct fs_vk_desc_cache_slot {
  uint64_t set;
  uint64_t buf_a;
  uint64_t buf_b;
  uint64_t buf_c;
  size_t   off_a;
  size_t   off_b;
  size_t   off_c;
  size_t   sz_a;
  size_t   sz_b;
  size_t   sz_c;
  uint64_t last_used;
};

struct fs_vulkan_dmabuf_state {
  fs_vulkan_dmabuf_config_t cfg;
  char                      loader_path_buf[512];
  char                      preferred_driver_buf[128];
  void*                     dl_handle;
  void*                     vk_instance;
  void*                     vk_phys_dev;
  void*                     vk_device;
  void*                     vk_compute_queue;
  uint32_t                  vendor_id;
  uint32_t                  device_id;
  uint32_t                  api_version;
  uint32_t                  compute_queue_family;
  uint32_t                  dmabuf_memory_type_bits;
  uint32_t                  timestamp_valid_bits;
  float                     timestamp_period_ns;
  int                       has_ext_memory_fd;
  int                       has_ext_memory_dmabuf;
  int                       has_ext_semaphore_fd;
  int                       has_buffer_device_address;
  int                       has_subgroup_ops;
  int                       has_coop_matrix;
  int                       has_int8_dot;
  int                       has_storage_8_16;
  int                       has_timestamp_cg;
  uint32_t                  subgroup_size;
  int                       hw_probe_ok;
  int                       device_active;
  int                       is_freepvr;
  uint64_t                  total_imports;
  uint64_t                  total_releases;
  uint64_t                  sync_fd_imports;
  uint64_t                  sync_fd_exports;
  uint64_t                  gpu_dispatches;
  uint64_t                  gpu_timestamp_deltas;
  uint64_t                  gpu_hw_us;
  uint64_t                  gpu_wall_us;
  uint64_t                  staging_copies;
  uint64_t                  mock_fallbacks;
  char                      driver_name[256];
  std::mutex                mu;
  std::unordered_map<uint64_t, fs_vk_imported_buf> imports;
#ifdef __linux__
  int                                     gpu_work_pending;
  fs_vk_semaphore_t                       pending_wait_sem;
  uint64_t                                pending_buf_ids[3];
  fs_vk_physical_device_memory_properties mem_props;
  fs_vk_get_instance_proc_addr_fn         fn_get_instance_proc_addr;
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
  fs_vk_create_shader_module_fn           fn_create_shader_module;
  fs_vk_destroy_shader_module_fn          fn_destroy_shader_module;
  fs_vk_create_desc_set_layout_fn         fn_create_desc_set_layout;
  fs_vk_destroy_desc_set_layout_fn        fn_destroy_desc_set_layout;
  fs_vk_create_pipeline_layout_fn         fn_create_pipeline_layout;
  fs_vk_destroy_pipeline_layout_fn        fn_destroy_pipeline_layout;
  fs_vk_create_compute_pipelines_fn       fn_create_compute_pipelines;
  fs_vk_destroy_pipeline_fn               fn_destroy_pipeline;
  fs_vk_create_desc_pool_fn               fn_create_desc_pool;
  fs_vk_destroy_desc_pool_fn              fn_destroy_desc_pool;
  fs_vk_alloc_desc_sets_fn                fn_alloc_desc_sets;
  fs_vk_update_desc_sets_fn               fn_update_desc_sets;
  fs_vk_create_cmd_pool_fn                fn_create_cmd_pool;
  fs_vk_destroy_cmd_pool_fn               fn_destroy_cmd_pool;
  fs_vk_alloc_cmd_bufs_fn                 fn_alloc_cmd_bufs;
  fs_vk_reset_cmd_buf_fn                  fn_reset_cmd_buf;
  fs_vk_begin_cmd_buf_fn                  fn_begin_cmd_buf;
  fs_vk_end_cmd_buf_fn                    fn_end_cmd_buf;
  fs_vk_cmd_bind_pipeline_fn              fn_cmd_bind_pipeline;
  fs_vk_cmd_bind_desc_sets_fn             fn_cmd_bind_desc_sets;
  fs_vk_cmd_push_constants_fn             fn_cmd_push_constants;
  fs_vk_cmd_dispatch_fn                   fn_cmd_dispatch;
  fs_vk_create_fence_fn                   fn_create_fence;
  fs_vk_destroy_fence_fn                  fn_destroy_fence;
  fs_vk_reset_fences_fn                   fn_reset_fences;
  fs_vk_wait_for_fences_fn                fn_wait_for_fences;
  fs_vk_create_query_pool_fn              fn_create_query_pool;
  fs_vk_destroy_query_pool_fn             fn_destroy_query_pool;
  fs_vk_cmd_reset_query_pool_fn           fn_cmd_reset_query_pool;
  fs_vk_cmd_write_timestamp_fn            fn_cmd_write_timestamp;
  fs_vk_get_query_pool_results_fn         fn_get_query_pool_results;
  fs_vk_map_memory_fn                     fn_map_memory;
  fs_vk_unmap_memory_fn                   fn_unmap_memory;

  fs_vk_descriptor_set_layout_t           vk_desc_set_layout;
  fs_vk_pipeline_layout_t                 vk_pipe_layout;
  fs_vk_pipeline_t                        vk_pipe_f32;
  fs_vk_pipeline_t                        vk_pipe_i8;
  fs_vk_pipeline_t                        vk_pipe_q8_0;
  fs_vk_descriptor_pool_t                 vk_desc_pool;
  fs_vk_command_pool_t                    vk_cmd_pool;
  fs_vk_command_buffer_t                  vk_cmd_buf;
  fs_vk_fence_t                           vk_fence;
  fs_vk_query_pool_t                      vk_query_pool;
  fs_vk_desc_cache_slot                   desc_cache[FS_VK_DESC_CACHE_CAP];
  uint64_t                                desc_use_seq;
  uint64_t                                desc_update_gen;

  int                                     cached_cmd_valid;
  fs_vk_pipeline_t                        cached_cmd_pipe;
  fs_vk_descriptor_set_t                  cached_cmd_desc_set;
  uint64_t                                cached_cmd_desc_gen;
  fs_vk_buffer_t                          cached_cmd_buf_a;
  fs_vk_buffer_t                          cached_cmd_buf_b;
  fs_vk_buffer_t                          cached_cmd_buf_c;
  uint32_t                                cached_cmd_m;
  uint32_t                                cached_cmd_k;
  uint32_t                                cached_cmd_n;
  uint32_t                                cached_cmd_act;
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
static uint32_t fs_vk_select_mem_type_flags(const fs_vk_physical_device_memory_properties& mp,
                                            uint32_t                                       type_bits,
                                            fs_vk_flags_t                                  req_flags) {
  for (uint32_t i = 0u; i < mp.memoryTypeCount && i < FS_VK_MAX_MEMORY_TYPES; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (mp.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
      return i;
    }
  }
  return UINT32_MAX;
}

static uint32_t fs_vk_select_mem_type(const fs_vk_physical_device_memory_properties& mp,
                                      uint32_t                                       type_bits) {
  /* Prefer DEVICE_LOCAL (matches PowerVR Volcanic unified heap index 0) */
  const uint32_t dev_idx = fs_vk_select_mem_type_flags(mp, type_bits, FS_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (dev_idx != UINT32_MAX) {
    return dev_idx;
  }
  for (uint32_t i = 0u; i < mp.memoryTypeCount && i < FS_VK_MAX_MEMORY_TYPES; ++i) {
    if ((type_bits & (1u << i)) != 0u) {
      return i;
    }
  }
  return UINT32_MAX;
}

static bool fs_vk_drain_queue_locked(fs_vulkan_dmabuf_state* st) {
  if (!st) {
    return true;
  }
  constexpr fs_vk_result_t kFsVkErrorDeviceLost = -4;
  bool                     drained              = true;
  if (st->vk_device && st->vk_compute_queue && st->fn_queue_wait_idle) {
    const fs_vk_result_t idle_rc = st->fn_queue_wait_idle(st->vk_compute_queue);
    drained                      = (idle_rc == FS_VK_SUCCESS || idle_rc == kFsVkErrorDeviceLost);
  } else if (st->gpu_work_pending != 0) {
    /* Submitted work exists without a queue-wait entry point: fail closed. */
    drained = false;
  }
  if (drained) {
    st->gpu_work_pending   = 0;
    st->pending_buf_ids[0] = 0u;
    st->pending_buf_ids[1] = 0u;
    st->pending_buf_ids[2] = 0u;
    if (st->pending_wait_sem != 0u && st->vk_device && st->fn_destroy_sem) {
      st->fn_destroy_sem(st->vk_device, st->pending_wait_sem, nullptr);
      st->pending_wait_sem = 0u;
    }
  }
  return drained;
}

static void fs_vk_release_entry_locked(fs_vulkan_dmabuf_state* st, const fs_vk_imported_buf& ent) {
  if (!st || !st->vk_device || !ent.is_real_vk) {
    return;
  }
  for (uint32_t i = 0u; i < FS_VK_DESC_CACHE_CAP; ++i) {
    fs_vk_desc_cache_slot& slot = st->desc_cache[i];
    if (slot.buf_a == ent.vk_buffer || slot.buf_b == ent.vk_buffer || slot.buf_c == ent.vk_buffer) {
      slot.buf_a     = 0u;
      slot.buf_b     = 0u;
      slot.buf_c     = 0u;
      slot.last_used = 0u;
    }
  }
  if (st->cached_cmd_buf_a == ent.vk_buffer || st->cached_cmd_buf_b == ent.vk_buffer ||
      st->cached_cmd_buf_c == ent.vk_buffer) {
    st->cached_cmd_valid = 0;
  }
  if (ent.mapped_ptr && ent.vk_memory != 0u && st->fn_unmap_memory) {
    st->fn_unmap_memory(st->vk_device, ent.vk_memory);
  }
  if (ent.vk_buffer != 0u && st->fn_destroy_buffer) {
    st->fn_destroy_buffer(st->vk_device, ent.vk_buffer, nullptr);
  }
  if (ent.vk_memory != 0u && st->fn_free_mem) {
    st->fn_free_mem(st->vk_device, ent.vk_memory, nullptr);
  }
}

static void fs_vk_destroy_compute_resources(fs_vulkan_dmabuf_state* st) {
  if (!st || !st->vk_device) {
    return;
  }
  if (st->vk_query_pool != 0u && st->fn_destroy_query_pool) {
    st->fn_destroy_query_pool(st->vk_device, st->vk_query_pool, nullptr);
    st->vk_query_pool = 0u;
  }
  if (st->vk_fence != 0u && st->fn_destroy_fence) {
    st->fn_destroy_fence(st->vk_device, st->vk_fence, nullptr);
    st->vk_fence = 0u;
  }
  if (st->vk_cmd_pool != 0u && st->fn_destroy_cmd_pool) {
    st->fn_destroy_cmd_pool(st->vk_device, st->vk_cmd_pool, nullptr);
    st->vk_cmd_pool = 0u;
    st->vk_cmd_buf  = nullptr;
  }
  if (st->vk_desc_pool != 0u && st->fn_destroy_desc_pool) {
    st->fn_destroy_desc_pool(st->vk_device, st->vk_desc_pool, nullptr);
    st->vk_desc_pool = 0u;
  }
  for (uint32_t i = 0u; i < FS_VK_DESC_CACHE_CAP; ++i) {
    std::memset(&st->desc_cache[i], 0, sizeof(st->desc_cache[i]));
  }
  if (st->fn_destroy_pipeline) {
    if (st->vk_pipe_f32 != 0u) st->fn_destroy_pipeline(st->vk_device, st->vk_pipe_f32, nullptr);
    if (st->vk_pipe_i8 != 0u) st->fn_destroy_pipeline(st->vk_device, st->vk_pipe_i8, nullptr);
    if (st->vk_pipe_q8_0 != 0u) st->fn_destroy_pipeline(st->vk_device, st->vk_pipe_q8_0, nullptr);
  }
  st->vk_pipe_f32  = 0u;
  st->vk_pipe_i8   = 0u;
  st->vk_pipe_q8_0 = 0u;
  if (st->vk_pipe_layout != 0u && st->fn_destroy_pipeline_layout) {
    st->fn_destroy_pipeline_layout(st->vk_device, st->vk_pipe_layout, nullptr);
    st->vk_pipe_layout = 0u;
  }
  if (st->vk_desc_set_layout != 0u && st->fn_destroy_desc_set_layout) {
    st->fn_destroy_desc_set_layout(st->vk_device, st->vk_desc_set_layout, nullptr);
    st->vk_desc_set_layout = 0u;
  }
  st->cached_cmd_valid = 0;
}

static int fs_vk_create_compute_pipeline_from_spv(fs_vulkan_dmabuf_state* st,
                                                  const uint32_t*         words,
                                                  size_t                  word_count,
                                                  fs_vk_pipeline_t*       out_pipe) {
  *out_pipe = 0u;
  fs_vk_shader_module_create_info smci;
  std::memset(&smci, 0, sizeof(smci));
  smci.sType    = FS_VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = word_count * sizeof(uint32_t);
  smci.pCode    = words;

  fs_vk_shader_module_t mod = 0u;
  const fs_vk_result_t sm_rc = st->fn_create_shader_module(st->vk_device, &smci, nullptr, &mod);
  if (sm_rc != FS_VK_SUCCESS || mod == 0u) {
    return 0;
  }

  fs_vk_compute_pipeline_create_info cpci;
  std::memset(&cpci, 0, sizeof(cpci));
  cpci.sType             = FS_VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType       = FS_VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CI;
  cpci.stage.stage       = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module      = mod;
  cpci.stage.pName       = "main";
  cpci.layout            = st->vk_pipe_layout;
  cpci.basePipelineIndex = -1;

  const fs_vk_result_t rc =
      st->fn_create_compute_pipelines(st->vk_device, 0u, 1u, &cpci, nullptr, out_pipe);
  st->fn_destroy_shader_module(st->vk_device, mod, nullptr);
  if (rc != FS_VK_SUCCESS || *out_pipe == 0u) {
    return 0;
  }
  return 1;
}

static int fs_vk_init_compute_resources(fs_vulkan_dmabuf_state* st) {
  if (!st || !st->vk_device || !st->vk_compute_queue || !st->fn_queue_submit ||
      !st->fn_create_shader_module || !st->fn_destroy_shader_module ||
      !st->fn_create_desc_set_layout || !st->fn_destroy_desc_set_layout ||
      !st->fn_create_pipeline_layout || !st->fn_destroy_pipeline_layout ||
      !st->fn_create_compute_pipelines || !st->fn_destroy_pipeline ||
      !st->fn_create_desc_pool || !st->fn_destroy_desc_pool || !st->fn_alloc_desc_sets ||
      !st->fn_update_desc_sets || !st->fn_create_cmd_pool || !st->fn_destroy_cmd_pool ||
      !st->fn_alloc_cmd_bufs || !st->fn_reset_cmd_buf || !st->fn_begin_cmd_buf ||
      !st->fn_end_cmd_buf || !st->fn_cmd_bind_pipeline || !st->fn_cmd_bind_desc_sets ||
      !st->fn_cmd_push_constants || !st->fn_cmd_dispatch || !st->fn_create_fence ||
      !st->fn_destroy_fence || !st->fn_reset_fences || !st->fn_wait_for_fences) {
    return 0;
  }

  fs_vk_descriptor_set_layout_binding bindings[3];
  std::memset(bindings, 0, sizeof(bindings));
  for (uint32_t b = 0u; b < 3u; ++b) {
    bindings[b].binding         = b;
    bindings[b].descriptorType  = FS_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[b].descriptorCount = 1u;
    bindings[b].stageFlags      = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  }

  fs_vk_descriptor_set_layout_create_info dslci;
  std::memset(&dslci, 0, sizeof(dslci));
  dslci.sType        = FS_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CI;
  dslci.bindingCount = 3u;
  dslci.pBindings    = bindings;
  fs_vk_descriptor_set_layout_t dsl = 0u;
  if (st->fn_create_desc_set_layout(st->vk_device, &dslci, nullptr, &dsl) != FS_VK_SUCCESS ||
      dsl == 0u) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  st->vk_desc_set_layout = dsl;

  fs_vk_push_constant_range pcr;
  pcr.stageFlags = FS_VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset     = 0u;
  pcr.size       = static_cast<uint32_t>(sizeof(fs_vk_gemm_push_consts));

  fs_vk_pipeline_layout_create_info plci;
  std::memset(&plci, 0, sizeof(plci));
  plci.sType                  = FS_VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount         = 1u;
  plci.pSetLayouts            = &st->vk_desc_set_layout;
  plci.pushConstantRangeCount = 1u;
  plci.pPushConstantRanges    = &pcr;
  fs_vk_pipeline_layout_t pl = 0u;
  if (st->fn_create_pipeline_layout(st->vk_device, &plci, nullptr, &pl) != FS_VK_SUCCESS ||
      pl == 0u) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  st->vk_pipe_layout = pl;

  if (!fs_vk_create_compute_pipeline_from_spv(st, fs_vk_gemm_f32_spv,
                                              fs_vk_gemm_f32_spv_words, &st->vk_pipe_f32)) {
    FS_VK_DIAG_WARN("init_compute: f32 compute pipeline creation failed");
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  /* Optional integer/quantized compute shaders: keep device usable if driver rejects them. */
  (void)fs_vk_create_compute_pipeline_from_spv(st, fs_vk_gemm_i8_spv,
                                               fs_vk_gemm_i8_spv_words, &st->vk_pipe_i8);
  (void)fs_vk_create_compute_pipeline_from_spv(st, fs_vk_gemm_q8_0_spv,
                                               fs_vk_gemm_q8_0_spv_words, &st->vk_pipe_q8_0);

  fs_vk_descriptor_pool_size dps;
  dps.type            = FS_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  dps.descriptorCount = 3u * FS_VK_DESC_CACHE_CAP;

  fs_vk_descriptor_pool_create_info dpci;
  std::memset(&dpci, 0, sizeof(dpci));
  dpci.sType         = FS_VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets       = FS_VK_DESC_CACHE_CAP;
  dpci.poolSizeCount = 1u;
  dpci.pPoolSizes    = &dps;
  fs_vk_descriptor_pool_t dp = 0u;
  if (st->fn_create_desc_pool(st->vk_device, &dpci, nullptr, &dp) != FS_VK_SUCCESS ||
      dp == 0u) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  st->vk_desc_pool = dp;

  fs_vk_descriptor_set_layout_t layouts[FS_VK_DESC_CACHE_CAP];
  fs_vk_descriptor_set_t        alloc_sets[FS_VK_DESC_CACHE_CAP];
  for (uint32_t i = 0u; i < FS_VK_DESC_CACHE_CAP; ++i) {
    layouts[i]    = st->vk_desc_set_layout;
    alloc_sets[i] = 0u;
  }
  fs_vk_descriptor_set_allocate_info dsai;
  std::memset(&dsai, 0, sizeof(dsai));
  dsai.sType              = FS_VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool     = st->vk_desc_pool;
  dsai.descriptorSetCount = FS_VK_DESC_CACHE_CAP;
  dsai.pSetLayouts        = layouts;
  if (st->fn_alloc_desc_sets(st->vk_device, &dsai, alloc_sets) != FS_VK_SUCCESS) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  for (uint32_t i = 0u; i < FS_VK_DESC_CACHE_CAP; ++i) {
    std::memset(&st->desc_cache[i], 0, sizeof(st->desc_cache[i]));
    st->desc_cache[i].set = alloc_sets[i];
  }

  fs_vk_command_pool_create_info cpci;
  std::memset(&cpci, 0, sizeof(cpci));
  cpci.sType            = FS_VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags            = FS_VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT;
  cpci.queueFamilyIndex = st->compute_queue_family;
  fs_vk_command_pool_t cp = 0u;
  if (st->fn_create_cmd_pool(st->vk_device, &cpci, nullptr, &cp) != FS_VK_SUCCESS ||
      cp == 0u) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  st->vk_cmd_pool = cp;

  fs_vk_command_buffer_allocate_info cbai;
  std::memset(&cbai, 0, sizeof(cbai));
  cbai.sType              = FS_VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool        = st->vk_cmd_pool;
  cbai.level              = FS_VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1u;
  if (st->fn_alloc_cmd_bufs(st->vk_device, &cbai, &st->vk_cmd_buf) != FS_VK_SUCCESS ||
      !st->vk_cmd_buf) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }

  fs_vk_fence_create_info fci;
  std::memset(&fci, 0, sizeof(fci));
  fci.sType = FS_VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  fs_vk_fence_t fence = 0u;
  if (st->fn_create_fence(st->vk_device, &fci, nullptr, &fence) != FS_VK_SUCCESS ||
      fence == 0u) {
    fs_vk_destroy_compute_resources(st);
    return 0;
  }
  st->vk_fence = fence;

  if (st->timestamp_valid_bits > 0u && st->timestamp_period_ns > 0.0f &&
      st->fn_create_query_pool && st->fn_destroy_query_pool && st->fn_cmd_reset_query_pool &&
      st->fn_cmd_write_timestamp && st->fn_get_query_pool_results) {
    fs_vk_query_pool_create_info qpci;
    std::memset(&qpci, 0, sizeof(qpci));
    qpci.sType      = FS_VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = FS_VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2u;
    if (st->fn_create_query_pool(st->vk_device, &qpci, nullptr, &st->vk_query_pool) !=
        FS_VK_SUCCESS) {
      st->vk_query_pool = 0u;
    }
  }

  return 1;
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
    const char* env_loader = std::getenv("FREESCHED_VULKAN_LOADER");
    const char* loader     = (st->loader_path_buf[0] != '\0')
                                 ? st->loader_path_buf
                                 : ((env_loader && env_loader[0] != '\0') ? env_loader
                                                                          : "libvulkan.so.1");
    st->dl_handle = dlopen(loader, RTLD_LAZY | RTLD_LOCAL);
    if (!st->dl_handle && st->loader_path_buf[0] == '\0' &&
        (!env_loader || env_loader[0] == '\0')) {
      st->dl_handle = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    }

    if (!st->dl_handle) {
      const char* dl_err = dlerror();
      (void)dl_err;
      FS_VK_DIAG_WARN("dlopen failed loader='%s' err='%s'", loader ? loader : "(null)",
                      dl_err ? dl_err : "unknown");
    }

    if (st->dl_handle) {
      auto negotiate = reinterpret_cast<fs_vk_negotiate_icd_fn>(
          dlsym(st->dl_handle, "vk_icdNegotiateLoaderICDInterfaceVersion"));
      if (negotiate) {
        uint32_t icd_ver = 5u;
        if (negotiate(&icd_ver) != FS_VK_SUCCESS) {
          icd_ver = 1u;
          (void)negotiate(&icd_ver);
        }
      }
      auto get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
          dlsym(st->dl_handle, "vkGetInstanceProcAddr"));
      if (!get_proc) {
        get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
            dlsym(st->dl_handle, "vk_icdGetInstanceProcAddr"));
      }
      st->fn_get_instance_proc_addr = get_proc;
      if (get_proc) {
        auto create_inst = reinterpret_cast<fs_vk_create_instance_fn>(
            get_proc(nullptr, "vkCreateInstance"));
        if (create_inst) {
          fs_vk_application_info app_info;
          std::memset(&app_info, 0, sizeof(app_info));
          app_info.sType            = FS_VK_STRUCTURE_TYPE_APPLICATION_INFO;
          app_info.pApplicationName = "freesched";
          app_info.pEngineName      = "freesched";
          app_info.apiVersion       = FS_VK_API_VERSION_1_2;

          fs_vk_instance_create_info ci;
          std::memset(&ci, 0, sizeof(ci));
          ci.sType            = FS_VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
          ci.pApplicationInfo = &app_info;

          fs_vk_instance_t inst = nullptr;
          fs_vk_result_t inst_rc = create_inst(&ci, nullptr, &inst);
          if (inst_rc != FS_VK_SUCCESS || !inst) {
            app_info.apiVersion = FS_VK_API_VERSION_1_1;
            inst                = nullptr;
            inst_rc             = create_inst(&ci, nullptr, &inst);
          }
          if (inst_rc != FS_VK_SUCCESS || !inst) {
            FS_VK_DIAG_WARN("vkCreateInstance failed rc=%d", inst_rc);
          }
          if (inst_rc == FS_VK_SUCCESS && inst) {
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

                  if (st->preferred_driver_buf[0] != '\0' &&
                      std::strstr(props.deviceName, st->preferred_driver_buf) == nullptr) {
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
                                          std::strstr(props.deviceName, "DXT-48-1536") != nullptr ||
                                          std::strstr(props.deviceName, "CXTP-48-1536") != nullptr ||
                                          std::strstr(props.deviceName, "FreePVR") != nullptr)
                                             ? 1
                                             : 0;
                  fs_vk_phys_dev_driver_props drv_props;
                  std::memset(&drv_props, 0, sizeof(drv_props));
                  auto get_props2_probe = reinterpret_cast<fs_vk_get_phys_dev_props2_fn>(
                      get_proc(inst, "vkGetPhysicalDeviceProperties2"));
                  if (get_props2_probe) {
                    drv_props.sType = FS_VK_STRUCTURE_TYPE_PHYS_DEVICE_DRIVER_PROPS;
                    fs_vk_phys_dev_props2 p2_drv;
                    std::memset(&p2_drv, 0, sizeof(p2_drv));
                    p2_drv.sType = FS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES2;
                    p2_drv.pNext = &drv_props;
                    get_props2_probe(devs[i], &p2_drv);
                  }
                  const int is_freepvr = (std::strstr(props.deviceName, "FreePVR") != nullptr ||
                                          std::strstr(drv_props.driverName, "FreePVR") != nullptr ||
                                          std::strstr(drv_props.driverInfo, "FreePVR") != nullptr)
                                             ? 1
                                             : 0;
                  if (is_iq9075) {
                    if (is_adreno) score += 120;
                    else if (is_powervr) score += 40;
                  } else {
                    if (is_powervr) score += 100;
                    else if (is_adreno) score += 80;
                  }
                  if (is_freepvr) score += 50;
                  if (has_mem_fd && has_dmabuf) score += 20;
                  if (has_sem_fd) score += 10;

                  if (score > best_score) {
                    best_score                    = score;
                    st->vk_phys_dev               = devs[i];
                    st->vendor_id                 = props.vendorID;
                    st->device_id                 = props.deviceID;
                    st->api_version               = props.apiVersion;
                    uint32_t ts_cg                = 0u;
                    float    ts_period            = 0.0f;
                    std::memcpy(&ts_cg, reinterpret_cast<const uint8_t*>(&props) + 716u,
                                sizeof(ts_cg));
                    std::memcpy(&ts_period, reinterpret_cast<const uint8_t*>(&props) + 720u,
                                sizeof(ts_period));
                    st->has_timestamp_cg          = ts_cg != 0u ? 1 : 0;
                    st->timestamp_period_ns       = (ts_period > 0.0f) ? ts_period : 0.0f;
                    st->is_freepvr                = is_freepvr;
                    st->has_ext_memory_fd         = has_mem_fd;
                    st->has_ext_memory_dmabuf     = has_dmabuf;
                    st->has_ext_semaphore_fd      = has_sem_fd;
                    st->has_buffer_device_address = has_bda;
                    st->has_coop_matrix           = has_coop;
                    st->has_int8_dot              = has_int8_dot;
                    st->has_storage_8_16          = (has_8bit && has_16bit) ? 1 : 0;
                    st->hw_probe_ok               = 1;
                    if (drv_props.driverName[0] != '\0') {
                      std::snprintf(st->driver_name, sizeof(st->driver_name), "%.120s (%.120s)",
                                    drv_props.driverName, props.deviceName);
                    } else {
                      std::snprintf(st->driver_name, sizeof(st->driver_name), "%.255s", props.deviceName);
                    }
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
                        compute_qf               = q;
                        st->timestamp_valid_bits = qfs[q].timestampValidBits;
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
                    fs_vk_result_t dev_rc = create_dev(st->vk_phys_dev, &dci, nullptr, &dev);
                    if (dev_rc != FS_VK_SUCCESS || !dev) {
                      /* Retry with core/external-memory extensions only when optional compute extensions reject creation. */
                      std::vector<const char*> minimal_exts;
                      if (st->has_ext_memory_fd) {
                        minimal_exts.push_back("VK_KHR_external_memory");
                        minimal_exts.push_back("VK_KHR_external_memory_fd");
                      }
                      if (st->has_ext_memory_dmabuf) {
                        minimal_exts.push_back("VK_EXT_external_memory_dma_buf");
                      }
                      if (st->has_ext_semaphore_fd) {
                        minimal_exts.push_back("VK_KHR_external_semaphore");
                        minimal_exts.push_back("VK_KHR_external_semaphore_fd");
                      }
                      dci.enabledExtensionCount   = static_cast<uint32_t>(minimal_exts.size());
                      dci.ppEnabledExtensionNames = minimal_exts.empty() ? nullptr : minimal_exts.data();
                      dev                         = nullptr;
                      dev_rc                      = create_dev(st->vk_phys_dev, &dci, nullptr, &dev);
                      if (dev_rc == FS_VK_SUCCESS && dev) {
                        st->has_coop_matrix  = 0;
                        st->has_int8_dot     = 0;
                        st->has_storage_8_16 = 0;
                      } else if (!st->cfg.require_dmabuf_ext) {
                        dci.enabledExtensionCount   = 0u;
                        dci.ppEnabledExtensionNames = nullptr;
                        dev                         = nullptr;
                        dev_rc                      = create_dev(st->vk_phys_dev, &dci, nullptr, &dev);
                        if (dev_rc == FS_VK_SUCCESS && dev) {
                          st->has_ext_memory_fd     = 0;
                          st->has_ext_memory_dmabuf = 0;
                          st->has_ext_semaphore_fd  = 0;
                          st->has_coop_matrix       = 0;
                          st->has_int8_dot          = 0;
                          st->has_storage_8_16      = 0;
                        }
                      }
                    }
                    if (dev_rc == FS_VK_SUCCESS && dev) {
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
                      load_dev(st->fn_create_shader_module, "vkCreateShaderModule");
                      load_dev(st->fn_destroy_shader_module, "vkDestroyShaderModule");
                      load_dev(st->fn_create_desc_set_layout, "vkCreateDescriptorSetLayout");
                      load_dev(st->fn_destroy_desc_set_layout, "vkDestroyDescriptorSetLayout");
                      load_dev(st->fn_create_pipeline_layout, "vkCreatePipelineLayout");
                      load_dev(st->fn_destroy_pipeline_layout, "vkDestroyPipelineLayout");
                      load_dev(st->fn_create_compute_pipelines, "vkCreateComputePipelines");
                      load_dev(st->fn_destroy_pipeline, "vkDestroyPipeline");
                      load_dev(st->fn_create_desc_pool, "vkCreateDescriptorPool");
                      load_dev(st->fn_destroy_desc_pool, "vkDestroyDescriptorPool");
                      load_dev(st->fn_alloc_desc_sets, "vkAllocateDescriptorSets");
                      load_dev(st->fn_update_desc_sets, "vkUpdateDescriptorSets");
                      load_dev(st->fn_create_cmd_pool, "vkCreateCommandPool");
                      load_dev(st->fn_destroy_cmd_pool, "vkDestroyCommandPool");
                      load_dev(st->fn_alloc_cmd_bufs, "vkAllocateCommandBuffers");
                      load_dev(st->fn_reset_cmd_buf, "vkResetCommandBuffer");
                      load_dev(st->fn_begin_cmd_buf, "vkBeginCommandBuffer");
                      load_dev(st->fn_end_cmd_buf, "vkEndCommandBuffer");
                      load_dev(st->fn_cmd_bind_pipeline, "vkCmdBindPipeline");
                      load_dev(st->fn_cmd_bind_desc_sets, "vkCmdBindDescriptorSets");
                      load_dev(st->fn_cmd_push_constants, "vkCmdPushConstants");
                      load_dev(st->fn_cmd_dispatch, "vkCmdDispatch");
                      load_dev(st->fn_create_fence, "vkCreateFence");
                      load_dev(st->fn_destroy_fence, "vkDestroyFence");
                      load_dev(st->fn_reset_fences, "vkResetFences");
                      load_dev(st->fn_wait_for_fences, "vkWaitForFences");
                      load_dev(st->fn_create_query_pool, "vkCreateQueryPool");
                      load_dev(st->fn_destroy_query_pool, "vkDestroyQueryPool");
                      load_dev(st->fn_cmd_reset_query_pool, "vkCmdResetQueryPool");
                      load_dev(st->fn_cmd_write_timestamp, "vkCmdWriteTimestamp");
                      load_dev(st->fn_get_query_pool_results, "vkGetQueryPoolResults");
                      load_dev(st->fn_map_memory, "vkMapMemory");
                      load_dev(st->fn_unmap_memory, "vkUnmapMemory");

                      if (st->fn_get_device_queue) {
                        st->fn_get_device_queue(dev, compute_qf, 0u, &st->vk_compute_queue);
                      }
                      if (fs_vk_init_compute_resources(st)) {
                        st->device_active = 1;
                      } else {
                        FS_VK_DIAG_WARN("fs_vk_init_compute_resources failed");
                        if (st->fn_destroy_device) {
                          st->fn_destroy_device(dev, nullptr);
                        }
                        st->vk_device        = nullptr;
                        st->vk_compute_queue = nullptr;
                        st->device_active    = 0;
                        st->hw_probe_ok      = 0;
                      }
                    } else {
                      FS_VK_DIAG_WARN("vkCreateDevice failed rc=%d", dev_rc);
                      st->hw_probe_ok = 0;
                    }
                  } else {
                    FS_VK_DIAG_WARN("no compute queue family found");
                    st->hw_probe_ok = 0;
                  }
                } else {
                  FS_VK_DIAG_WARN("no physical device matched (best_score=%d)", best_score);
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

  if ((!st->hw_probe_ok || !st->device_active) && !st->cfg.allow_mock_fallback) {
    return FS_ERR_NO_BACKEND;
  }
  return FS_OK;
}

static void fs_vulkan_dmabuf_shutdown(void* user_data) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!st) {
    return;
  }
#ifdef __linux__
  bool safe_to_destroy_device = true;
#endif
  {
    std::lock_guard<std::mutex> lk(st->mu);
#ifdef __linux__
    safe_to_destroy_device = fs_vk_drain_queue_locked(st);
    if (safe_to_destroy_device) {
      for (const auto& kv : st->imports) {
        fs_vk_release_entry_locked(st, kv.second);
      }
      st->imports.clear();
    }
#else
    st->imports.clear();
#endif
  }
#ifdef __linux__
  if (safe_to_destroy_device) {
    if (st->vk_device) {
      fs_vk_destroy_compute_resources(st);
      if (st->fn_destroy_device) {
        st->fn_destroy_device(st->vk_device, nullptr);
      }
      st->vk_device        = nullptr;
      st->vk_compute_queue = nullptr;
    }
    if (st->vk_instance && st->dl_handle) {
      auto get_proc = st->fn_get_instance_proc_addr;
      if (!get_proc) {
        get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
            dlsym(st->dl_handle, "vkGetInstanceProcAddr"));
      }
      if (!get_proc) {
        get_proc = reinterpret_cast<fs_vk_get_instance_proc_addr_fn>(
            dlsym(st->dl_handle, "vk_icdGetInstanceProcAddr"));
      }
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
  }
#endif
  delete st;
}

static int fs_vulkan_dmabuf_supports(void* user_data, const fs_op_desc_t* op) {
  auto* st = static_cast<fs_vulkan_dmabuf_state*>(user_data);
  if (!op) {
    return 0;
  }
  if (st && (st->device_active || !st->cfg.allow_mock_fallback)) {
    if (!st->device_active) {
      return 0;
    }
    if (op->act_dtype != FS_DTYPE_F32 || op->m_dim == 0u || op->k_dim == 0u || op->n_dim == 0u) {
      return 0;
    }
    if (op->type != FS_OP_GEMM && op->type != FS_OP_PREFILL_GEMM &&
        op->type != FS_OP_DECODE_GEMV && op->type != FS_OP_VISION_CONV) {
      return 0;
    }
    if (op->activation != FS_ACT_NONE && op->activation != FS_ACT_RELU &&
        op->activation != FS_ACT_RELU6 && op->activation != FS_ACT_SILU &&
        op->activation != FS_ACT_GELU) {
      return 0;
    }
    if (op->weight_dtype == FS_DTYPE_F32) {
#ifdef __linux__
      return (st->vk_pipe_f32 != 0u) ? 1 : 0;
#else
      return 1;
#endif
    }
    if (op->weight_dtype == FS_DTYPE_I8 && (op->k_dim % 4u) == 0u) {
#ifdef __linux__
      return (st->vk_pipe_i8 != 0u) ? 1 : 0;
#else
      return 1;
#endif
    }
    if (op->weight_dtype == FS_DTYPE_Q8_0 && (op->k_dim % 32u) == 0u) {
#ifdef __linux__
      return (st->vk_pipe_q8_0 != 0u) ? 1 : 0;
#else
      return 1;
#endif
    }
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
    const size_t raw_sz     = (buf->size > 0u) ? buf->size : backing_sz;
    const size_t aligned4   = fs_align_up(raw_sz, 4u);
    const size_t vk_sz      = (backing_sz >= buf->offset + aligned4 && aligned4 >= raw_sz) ? aligned4 : raw_sz;
    const size_t vk_off     = (backing_sz >= buf->offset + vk_sz) ? buf->offset : 0u;

    fs_vk_ext_memory_buffer_create_info ext_bci;
    std::memset(&ext_bci, 0, sizeof(ext_bci));
    ext_bci.sType       = FS_VK_STRUCTURE_TYPE_EXT_MEM_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = FS_VK_EXT_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    fs_vk_buffer_create_info bci;
    std::memset(&bci, 0, sizeof(bci));
    bci.sType       = FS_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext       = &ext_bci;
    bci.size        = static_cast<fs_vk_device_size_t>(vk_off + vk_sz);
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
                mem_reqs.size, static_cast<fs_vk_device_size_t>(vk_off + vk_sz));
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
                std::memset(&ent, 0, sizeof(ent));
                ent.vk_buffer    = vk_buf;
                ent.vk_memory    = vk_mem;
                ent.device_addr  = dev_addr;
                ent.alloc_size   = static_cast<size_t>(mai.allocationSize);
                ent.vk_size      = vk_sz;
                ent.vk_offset    = vk_off;
                ent.data_size    = raw_sz;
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

    if (st->cfg.require_dmabuf_ext && !st->cfg.allow_mock_fallback) {
      return FS_ERR_DEVICE;
    }
  }

  /* Explicit host-visible staging fallback only when require_dmabuf_ext == 0 */
  if (st->device_active && st->vk_device && !st->cfg.require_dmabuf_ext &&
      st->fn_create_buffer && st->fn_destroy_buffer && st->fn_get_buf_mem_reqs &&
      st->fn_bind_buf_mem && st->fn_alloc_mem && st->fn_free_mem && st->fn_map_memory) {
    const size_t raw_sz = (buf->size > 0u) ? buf->size : 4u;
    const size_t vk_sz  = std::max<size_t>(4u, fs_align_up(raw_sz, 4u));

    fs_vk_buffer_create_info bci;
    std::memset(&bci, 0, sizeof(bci));
    bci.sType       = FS_VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = static_cast<fs_vk_device_size_t>(vk_sz);
    bci.usage       = FS_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | FS_VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      FS_VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = FS_VK_SHARING_MODE_EXCLUSIVE;

    fs_vk_buffer_t vk_buf = 0u;
    if (st->fn_create_buffer(st->vk_device, &bci, nullptr, &vk_buf) == FS_VK_SUCCESS && vk_buf != 0u) {
      fs_vk_memory_requirements mem_reqs;
      std::memset(&mem_reqs, 0, sizeof(mem_reqs));
      st->fn_get_buf_mem_reqs(st->vk_device, vk_buf, &mem_reqs);

      const uint32_t mem_idx = fs_vk_select_mem_type_flags(
          st->mem_props, mem_reqs.memoryTypeBits,
          FS_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | FS_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      if (mem_idx != UINT32_MAX) {
        fs_vk_memory_allocate_info mai;
        std::memset(&mai, 0, sizeof(mai));
        mai.sType           = FS_VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = std::max<fs_vk_device_size_t>(mem_reqs.size, vk_sz);
        mai.memoryTypeIndex = mem_idx;

        fs_vk_device_memory_t vk_mem = 0u;
        if (st->fn_alloc_mem(st->vk_device, &mai, nullptr, &vk_mem) == FS_VK_SUCCESS &&
            vk_mem != 0u) {
          void* mapped = nullptr;
          if (st->fn_bind_buf_mem(st->vk_device, vk_buf, vk_mem, 0u) == FS_VK_SUCCESS &&
              st->fn_map_memory(st->vk_device, vk_mem, 0u, FS_VK_WHOLE_SIZE, 0u, &mapped) ==
                  FS_VK_SUCCESS &&
              mapped != nullptr) {
            if (buf->host_ptr && buf->size > 0u) {
              std::memcpy(mapped, buf->host_ptr, buf->size);
            }
            fs_vk_imported_buf ent;
            std::memset(&ent, 0, sizeof(ent));
            ent.vk_buffer            = vk_buf;
            ent.vk_memory            = vk_mem;
            ent.device_addr          = vk_mem;
            ent.alloc_size           = static_cast<size_t>(mai.allocationSize);
            ent.vk_size              = vk_sz;
            ent.vk_offset            = 0u;
            ent.data_size            = buf->size;
            ent.mapped_ptr           = mapped;
            ent.uploaded_gen         = buf->generation;
            ent.is_real_vk           = 1;
            ent.is_staging           = 1;
            st->imports[buf->buf_id] = ent;
            st->total_imports++;
            buf->vk_device_addr = vk_mem;
            return FS_OK;
          }
          st->fn_free_mem(st->vk_device, vk_mem, nullptr);
        }
      }
      st->fn_destroy_buffer(st->vk_device, vk_buf, nullptr);
    }
    if (!st->cfg.allow_mock_fallback) {
      return FS_ERR_DEVICE;
    }
  }
  if (st->device_active && !st->cfg.allow_mock_fallback) {
    return FS_ERR_DEVICE;
  }
#endif

  if (!st->cfg.allow_mock_fallback) {
    return FS_ERR_NO_BACKEND;
  }

  /* Mock / host-reference zero-copy import tracking */
  const uint64_t synthetic_addr =
      (buf->vk_device_addr != 0u) ? buf->vk_device_addr : (0x200000000ULL + (buf->buf_id << 20));
  fs_vk_imported_buf ent;
  std::memset(&ent, 0, sizeof(ent));
  ent.vk_buffer            = 0u;
  ent.vk_memory            = 0u;
  ent.device_addr          = synthetic_addr;
  ent.alloc_size           = buf->size;
  ent.vk_size              = buf->size;
  ent.data_size            = buf->size;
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
      if (it->second.is_real_vk && st->gpu_work_pending != 0) {
        if (!fs_vk_drain_queue_locked(st)) {
          const bool referenced_by_pending =
              (buf->buf_id == st->pending_buf_ids[0] || buf->buf_id == st->pending_buf_ids[1] ||
               buf->buf_id == st->pending_buf_ids[2]);
          if (referenced_by_pending) {
            /* Fail closed: keep imported VkBuffer/VkDeviceMemory alive and forbid pooling/reuse. */
            buf->flags |= FS_BUF_NO_POOL;
            return;
          }
        }
      }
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
  if (wait_fence && wait_fence->state == FS_FENCE_ERROR) {
    return FS_ERR_FENCE;
  }
  if (!fs_vulkan_check_buf_compatible(st, op->input_a) ||
      !fs_vulkan_check_buf_compatible(st, op->input_b) ||
      !fs_vulkan_check_buf_compatible(st, op->output)) {
    return FS_ERR_UNSUPPORTED;
  }
  {
    fs_status_t bounds = fs_ref_check_op_bounds(op);
    if (bounds != FS_OK) {
      return bounds;
    }
  }
  if (!st->cfg.allow_mock_fallback && (!st->hw_probe_ok || !st->device_active)) {
    return FS_ERR_NO_BACKEND;
  }

#ifdef __linux__
  if (st->device_active && st->vk_device && st->vk_compute_queue) {
    fs_vk_pipeline_t pipe = 0u;
    if (op->act_dtype == FS_DTYPE_F32 && op->m_dim > 0u && op->k_dim > 0u && op->n_dim > 0u &&
        (op->type == FS_OP_GEMM || op->type == FS_OP_PREFILL_GEMM ||
         op->type == FS_OP_DECODE_GEMV || op->type == FS_OP_VISION_CONV) &&
        (op->activation == FS_ACT_NONE || op->activation == FS_ACT_RELU ||
         op->activation == FS_ACT_RELU6 || op->activation == FS_ACT_SILU ||
         op->activation == FS_ACT_GELU)) {
      if (op->weight_dtype == FS_DTYPE_F32) {
        pipe = st->vk_pipe_f32;
      } else if (op->weight_dtype == FS_DTYPE_I8 && (op->k_dim % 4u) == 0u) {
        pipe = st->vk_pipe_i8;
      } else if (op->weight_dtype == FS_DTYPE_Q8_0 && (op->k_dim % 32u) == 0u) {
        pipe = st->vk_pipe_q8_0;
      }
    }
    if (pipe == 0u || !op->input_a || !op->input_b || !op->output) {
      return FS_ERR_UNSUPPORTED;
    }

    std::lock_guard<std::mutex> lk(st->mu);
    if (st->gpu_work_pending != 0 && !fs_vk_drain_queue_locked(st)) {
      return FS_ERR_DEVICE;
    }
    auto                        it_a = st->imports.find(op->input_a->buf_id);
    auto                        it_b = st->imports.find(op->input_b->buf_id);
    auto                        it_c = st->imports.find(op->output->buf_id);
    if (it_a == st->imports.end() || it_b == st->imports.end() || it_c == st->imports.end()) {
      return FS_ERR_DEVICE;
    }
    fs_vk_imported_buf& ent_a = it_a->second;
    fs_vk_imported_buf& ent_b = it_b->second;
    fs_vk_imported_buf& ent_c = it_c->second;
    if (!ent_a.is_real_vk || !ent_b.is_real_vk || !ent_c.is_real_vk ||
        ent_a.vk_buffer == 0u || ent_b.vk_buffer == 0u || ent_c.vk_buffer == 0u) {
      return FS_ERR_DEVICE;
    }

    if (ent_a.is_staging && ent_a.mapped_ptr && op->input_a->host_ptr && ent_a.data_size > 0u) {
      std::memcpy(ent_a.mapped_ptr, op->input_a->host_ptr, ent_a.data_size);
      st->staging_copies++;
    }
    if (ent_b.is_staging && ent_b.mapped_ptr && op->input_b->host_ptr && ent_b.data_size > 0u &&
        ((op->input_b->flags & FS_BUF_IMMUTABLE_WEIGHT) == 0u ||
         ent_b.uploaded_gen != op->input_b->generation)) {
      std::memcpy(ent_b.mapped_ptr, op->input_b->host_ptr, ent_b.data_size);
      ent_b.uploaded_gen = op->input_b->generation;
      st->staging_copies++;
    }

    fs_vk_semaphore_t wait_sem = 0u;
    if (wait_fence && wait_fence->sync_file_fd >= 0) {
      if (st->has_ext_semaphore_fd && st->fn_create_sem && st->fn_destroy_sem &&
          st->fn_import_sem_fd_khr) {
        fs_vk_semaphore_create_info sci;
        std::memset(&sci, 0, sizeof(sci));
        sci.sType = FS_VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (st->fn_create_sem(st->vk_device, &sci, nullptr, &wait_sem) != FS_VK_SUCCESS ||
            wait_sem == 0u) {
          return FS_ERR_FENCE;
        }
        const int dup_fd = fs_vk_dup_fd_cloexec(wait_fence->sync_file_fd);
        if (dup_fd < 0) {
          st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
          return FS_ERR_FENCE;
        }
        fs_vk_import_semaphore_fd_info_khr isfi;
        std::memset(&isfi, 0, sizeof(isfi));
        isfi.sType      = FS_VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        isfi.semaphore  = wait_sem;
        isfi.flags      = FS_VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        isfi.handleType = FS_VK_EXT_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        isfi.fd         = dup_fd;
        if (st->fn_import_sem_fd_khr(st->vk_device, &isfi) != FS_VK_SUCCESS) {
          close(dup_fd);
          st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
          return FS_ERR_FENCE;
        }
        st->sync_fd_imports++;
      } else {
        fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
        if (wst != FS_OK) {
          return wst;
        }
      }
    } else if (wait_fence) {
      fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
      if (wst != FS_OK) {
        return wst;
      }
    }

    auto destroy_wait_sem = [&]() {
      if (wait_sem != 0u && st->fn_destroy_sem) {
        st->fn_destroy_sem(st->vk_device, wait_sem, nullptr);
        wait_sem = 0u;
      }
    };

    /* Look up or update a preallocated descriptor set */
    uint32_t slot_idx = UINT32_MAX;
    uint32_t lru_idx  = 0u;
    for (uint32_t i = 0u; i < FS_VK_DESC_CACHE_CAP; ++i) {
      const fs_vk_desc_cache_slot& s = st->desc_cache[i];
      if (s.buf_a == ent_a.vk_buffer && s.buf_b == ent_b.vk_buffer &&
          s.buf_c == ent_c.vk_buffer && s.off_a == ent_a.vk_offset &&
          s.off_b == ent_b.vk_offset && s.off_c == ent_c.vk_offset &&
          s.sz_a == ent_a.vk_size && s.sz_b == ent_b.vk_size && s.sz_c == ent_c.vk_size) {
        slot_idx = i;
        break;
      }
      if (s.last_used < st->desc_cache[lru_idx].last_used) {
        lru_idx = i;
      }
    }
    if (slot_idx == UINT32_MAX) {
      slot_idx                       = lru_idx;
      fs_vk_desc_cache_slot& dst     = st->desc_cache[slot_idx];
      fs_vk_descriptor_buffer_info infos[3];
      infos[0] = {ent_a.vk_buffer, static_cast<fs_vk_device_size_t>(ent_a.vk_offset),
                  static_cast<fs_vk_device_size_t>(ent_a.vk_size)};
      infos[1] = {ent_b.vk_buffer, static_cast<fs_vk_device_size_t>(ent_b.vk_offset),
                  static_cast<fs_vk_device_size_t>(ent_b.vk_size)};
      infos[2] = {ent_c.vk_buffer, static_cast<fs_vk_device_size_t>(ent_c.vk_offset),
                  static_cast<fs_vk_device_size_t>(ent_c.vk_size)};

      fs_vk_write_descriptor_set writes[3];
      std::memset(writes, 0, sizeof(writes));
      for (uint32_t b = 0u; b < 3u; ++b) {
        writes[b].sType           = FS_VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet          = dst.set;
        writes[b].dstBinding      = b;
        writes[b].descriptorCount = 1u;
        writes[b].descriptorType  = FS_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo     = &infos[b];
      }
      st->fn_update_desc_sets(st->vk_device, 3u, writes, 0u, nullptr);
      dst.buf_a = ent_a.vk_buffer;
      dst.buf_b = ent_b.vk_buffer;
      dst.buf_c = ent_c.vk_buffer;
      dst.off_a = ent_a.vk_offset;
      dst.off_b = ent_b.vk_offset;
      dst.off_c = ent_c.vk_offset;
      dst.sz_a  = ent_a.vk_size;
      dst.sz_b  = ent_b.vk_size;
      dst.sz_c  = ent_c.vk_size;
      st->desc_update_gen++;
      st->cached_cmd_valid = 0;
    }
    st->desc_cache[slot_idx].last_used = ++st->desc_use_seq;
    const fs_vk_descriptor_set_t dset  = st->desc_cache[slot_idx].set;

    const uint32_t act_kind = static_cast<uint32_t>(op->activation);
    if (!st->cached_cmd_valid || st->cached_cmd_pipe != pipe || st->cached_cmd_desc_set != dset ||
        st->cached_cmd_desc_gen != st->desc_update_gen ||
        st->cached_cmd_buf_a != ent_a.vk_buffer || st->cached_cmd_buf_b != ent_b.vk_buffer ||
        st->cached_cmd_buf_c != ent_c.vk_buffer || st->cached_cmd_m != op->m_dim ||
        st->cached_cmd_k != op->k_dim || st->cached_cmd_n != op->n_dim ||
        st->cached_cmd_act != act_kind) {
      if (st->fn_reset_cmd_buf(st->vk_cmd_buf, 0u) != FS_VK_SUCCESS) {
        destroy_wait_sem();
        return FS_ERR_DEVICE;
      }
      fs_vk_command_buffer_begin_info cbbi;
      std::memset(&cbbi, 0, sizeof(cbbi));
      cbbi.sType = FS_VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      if (st->fn_begin_cmd_buf(st->vk_cmd_buf, &cbbi) != FS_VK_SUCCESS) {
        destroy_wait_sem();
        return FS_ERR_DEVICE;
      }
      if (st->vk_query_pool != 0u) {
        st->fn_cmd_reset_query_pool(st->vk_cmd_buf, st->vk_query_pool, 0u, 2u);
        st->fn_cmd_write_timestamp(st->vk_cmd_buf, FS_VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   st->vk_query_pool, 0u);
      }
      st->fn_cmd_bind_pipeline(st->vk_cmd_buf, FS_VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      st->fn_cmd_bind_desc_sets(st->vk_cmd_buf, FS_VK_PIPELINE_BIND_POINT_COMPUTE,
                                st->vk_pipe_layout, 0u, 1u, &dset, 0u, nullptr);
      fs_vk_gemm_push_consts pc{op->m_dim, op->k_dim, op->n_dim, act_kind, 0u};
      st->fn_cmd_push_constants(st->vk_cmd_buf, st->vk_pipe_layout,
                                FS_VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                                static_cast<uint32_t>(sizeof(pc)), &pc);
      const uint32_t gx = (op->n_dim + 15u) / 16u;
      const uint32_t gy = (op->m_dim + 3u) / 4u;
      st->fn_cmd_dispatch(st->vk_cmd_buf, gx, gy, 1u);
      if (st->vk_query_pool != 0u) {
        st->fn_cmd_write_timestamp(st->vk_cmd_buf, FS_VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                   st->vk_query_pool, 1u);
      }
      if (st->fn_end_cmd_buf(st->vk_cmd_buf) != FS_VK_SUCCESS) {
        st->cached_cmd_valid = 0;
        destroy_wait_sem();
        return FS_ERR_DEVICE;
      }
      st->cached_cmd_valid    = 1;
      st->cached_cmd_pipe     = pipe;
      st->cached_cmd_desc_set = dset;
      st->cached_cmd_desc_gen = st->desc_update_gen;
      st->cached_cmd_buf_a    = ent_a.vk_buffer;
      st->cached_cmd_buf_b    = ent_b.vk_buffer;
      st->cached_cmd_buf_c    = ent_c.vk_buffer;
      st->cached_cmd_m        = op->m_dim;
      st->cached_cmd_k        = op->k_dim;
      st->cached_cmd_n        = op->n_dim;
      st->cached_cmd_act      = act_kind;
    }

    const uint64_t t0 = fs_now_us();
    if (st->fn_reset_fences(st->vk_device, 1u, &st->vk_fence) != FS_VK_SUCCESS) {
      destroy_wait_sem();
      return FS_ERR_DEVICE;
    }
    const fs_vk_flags_t wait_stage = FS_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    fs_vk_submit_info   si;
    std::memset(&si, 0, sizeof(si));
    si.sType              = FS_VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = (wait_sem != 0u) ? 1u : 0u;
    si.pWaitSemaphores    = (wait_sem != 0u) ? &wait_sem : nullptr;
    si.pWaitDstStageMask  = (wait_sem != 0u) ? &wait_stage : nullptr;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &st->vk_cmd_buf;

    const fs_vk_result_t sub_rc = st->fn_queue_submit(st->vk_compute_queue, 1u, &si, st->vk_fence);
    fs_vk_result_t       wait_rc = FS_VK_SUCCESS;
    if (sub_rc == FS_VK_SUCCESS) {
      st->gpu_work_pending = 1;
      wait_rc = st->fn_wait_for_fences(st->vk_device, 1u, &st->vk_fence, 1u, 5000000000ULL);
      if (wait_rc == FS_VK_SUCCESS) {
        st->gpu_work_pending = 0;
      }
    }
    if (sub_rc != FS_VK_SUCCESS) {
      destroy_wait_sem();
      return FS_ERR_DEVICE;
    }
    if (wait_rc != FS_VK_SUCCESS) {
      /* Defer wait_sem destruction until queue drain confirms submitted work finished,
       * track the referenced buffers, and forbid allocator pooling/reuse of their backing storage. */
      st->pending_wait_sem   = wait_sem;
      st->pending_buf_ids[0] = op->input_a->buf_id;
      st->pending_buf_ids[1] = op->input_b->buf_id;
      st->pending_buf_ids[2] = op->output->buf_id;
      wait_sem               = 0u;
      op->input_a->flags |= FS_BUF_NO_POOL;
      op->input_b->flags |= FS_BUF_NO_POOL;
      op->output->flags  |= FS_BUF_NO_POOL;
      return (wait_rc == FS_VK_TIMEOUT) ? FS_ERR_TIMEOUT : FS_ERR_DEVICE;
    }
    destroy_wait_sem();
    const uint64_t t1      = fs_now_us();
    const uint64_t wall_us = (t1 > t0) ? (t1 - t0) : 1u;

    if (ent_c.is_staging && ent_c.mapped_ptr && op->output->host_ptr && ent_c.data_size > 0u) {
      std::memcpy(op->output->host_ptr, ent_c.mapped_ptr, ent_c.data_size);
      st->staging_copies++;
    }

    uint64_t hw_us = wall_us;
    if (st->vk_query_pool != 0u && st->timestamp_period_ns > 0.0f) {
      uint64_t ts[2] = {0u, 0u};
      if (st->fn_get_query_pool_results(
              st->vk_device, st->vk_query_pool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
              FS_VK_QUERY_RESULT_64_BIT | FS_VK_QUERY_RESULT_WAIT_BIT) == FS_VK_SUCCESS) {
        const uint64_t mask = (st->timestamp_valid_bits >= 64u)
                                  ? UINT64_MAX
                                  : ((1ULL << st->timestamp_valid_bits) - 1ULL);
        const uint64_t delta_ticks = (ts[1] - ts[0]) & mask;
        if (ts[1] != ts[0] && delta_ticks > 0u) {
          const double ns =
              static_cast<double>(delta_ticks) * static_cast<double>(st->timestamp_period_ns);
          const uint64_t q_us = static_cast<uint64_t>(ns / 1000.0);
          hw_us               = (q_us > 0u) ? q_us : 1u;
          st->gpu_timestamp_deltas++;
        }
      }
    }

    st->gpu_dispatches++;
    st->gpu_hw_us += hw_us;
    st->gpu_wall_us += wall_us;

    if (out_hw_us) {
      *out_hw_us = hw_us;
    }
    if (out_signal_fence) {
      *out_signal_fence = fs_fence_init(FS_DEV_GPU_VK);
      fs_fence_signal(out_signal_fence, -1);
    }
    return FS_OK;
  }
#endif

  if (!st->cfg.allow_mock_fallback) {
    return FS_ERR_NO_BACKEND;
  }

  if (wait_fence) {
    fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
    if (wst != FS_OK) {
      return wst;
    }
  }

  const uint64_t t0 = fs_now_us();
  fs_status_t    rc = fs_ref_execute_any_internal(op);
  const uint64_t t1 = fs_now_us();
  if (rc != FS_OK) {
    return rc;
  }
  {
    std::lock_guard<std::mutex> lk(st->mu);
    st->mock_fallbacks++;
  }
  if (out_hw_us) {
    *out_hw_us = (t1 > t0) ? (t1 - t0) : 1u;
  }
  if (out_signal_fence) {
    *out_signal_fence = fs_fence_init(FS_DEV_GPU_VK);
    fs_fence_signal(out_signal_fence, -1);
  }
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
  st->loader_path_buf[0]        = '\0';
  st->preferred_driver_buf[0]   = '\0';
  if (st->cfg.loader_path && st->cfg.loader_path[0] != '\0') {
    std::snprintf(st->loader_path_buf, sizeof(st->loader_path_buf), "%s", st->cfg.loader_path);
    st->cfg.loader_path = st->loader_path_buf;
  }
  if (st->cfg.preferred_driver && st->cfg.preferred_driver[0] != '\0') {
    std::snprintf(st->preferred_driver_buf, sizeof(st->preferred_driver_buf), "%s",
                  st->cfg.preferred_driver);
    st->cfg.preferred_driver = st->preferred_driver_buf;
  }
  st->dl_handle                 = nullptr;
  st->vk_instance               = nullptr;
  st->vk_phys_dev               = nullptr;
  st->vk_device                 = nullptr;
  st->vk_compute_queue          = nullptr;
  st->vendor_id                 = 0u;
  st->device_id                 = 0u;
  st->api_version               = 0u;
  st->compute_queue_family      = 0u;
  st->dmabuf_memory_type_bits   = 0u;
  st->timestamp_valid_bits      = 0u;
  st->timestamp_period_ns       = 0.0f;
  st->has_ext_memory_fd         = 0;
  st->has_ext_memory_dmabuf     = 0;
  st->has_ext_semaphore_fd      = 0;
  st->has_buffer_device_address = 0;
  st->has_subgroup_ops          = 0;
  st->has_coop_matrix           = 0;
  st->has_int8_dot              = 0;
  st->has_storage_8_16          = 0;
  st->has_timestamp_cg          = 0;
  st->subgroup_size             = 0u;
  st->hw_probe_ok               = 0;
  st->device_active             = 0;
  st->is_freepvr                = 0;
  st->total_imports             = 0u;
  st->total_releases            = 0u;
  st->sync_fd_imports           = 0u;
  st->sync_fd_exports           = 0u;
  st->gpu_dispatches            = 0u;
  st->gpu_timestamp_deltas      = 0u;
  st->gpu_hw_us                 = 0u;
  st->gpu_wall_us               = 0u;
  st->staging_copies            = 0u;
  st->mock_fallbacks            = 0u;
  st->driver_name[0]            = '\0';
#ifdef __linux__
  std::memset(&st->mem_props, 0, sizeof(st->mem_props));
  st->fn_get_instance_proc_addr   = nullptr;
  st->fn_destroy_device           = nullptr;
  st->fn_get_device_queue         = nullptr;
  st->fn_queue_submit             = nullptr;
  st->fn_queue_wait_idle          = nullptr;
  st->fn_create_buffer            = nullptr;
  st->fn_destroy_buffer           = nullptr;
  st->fn_get_buf_mem_reqs         = nullptr;
  st->fn_bind_buf_mem             = nullptr;
  st->fn_alloc_mem                = nullptr;
  st->fn_free_mem                 = nullptr;
  st->fn_get_mem_fd_props_khr     = nullptr;
  st->fn_get_buf_dev_addr         = nullptr;
  st->fn_create_sem               = nullptr;
  st->fn_destroy_sem              = nullptr;
  st->fn_import_sem_fd_khr        = nullptr;
  st->fn_get_sem_fd_khr           = nullptr;
  st->fn_create_shader_module     = nullptr;
  st->fn_destroy_shader_module    = nullptr;
  st->fn_create_desc_set_layout   = nullptr;
  st->fn_destroy_desc_set_layout  = nullptr;
  st->fn_create_pipeline_layout   = nullptr;
  st->fn_destroy_pipeline_layout  = nullptr;
  st->fn_create_compute_pipelines = nullptr;
  st->fn_destroy_pipeline         = nullptr;
  st->fn_create_desc_pool         = nullptr;
  st->fn_destroy_desc_pool        = nullptr;
  st->fn_alloc_desc_sets          = nullptr;
  st->fn_update_desc_sets         = nullptr;
  st->fn_create_cmd_pool          = nullptr;
  st->fn_destroy_cmd_pool         = nullptr;
  st->fn_alloc_cmd_bufs           = nullptr;
  st->fn_reset_cmd_buf            = nullptr;
  st->fn_begin_cmd_buf            = nullptr;
  st->fn_end_cmd_buf              = nullptr;
  st->fn_cmd_bind_pipeline        = nullptr;
  st->fn_cmd_bind_desc_sets       = nullptr;
  st->fn_cmd_push_constants       = nullptr;
  st->fn_cmd_dispatch             = nullptr;
  st->fn_create_fence             = nullptr;
  st->fn_destroy_fence            = nullptr;
  st->fn_reset_fences             = nullptr;
  st->fn_wait_for_fences          = nullptr;
  st->fn_create_query_pool        = nullptr;
  st->fn_destroy_query_pool       = nullptr;
  st->fn_cmd_reset_query_pool     = nullptr;
  st->fn_cmd_write_timestamp      = nullptr;
  st->fn_get_query_pool_results   = nullptr;
  st->fn_map_memory               = nullptr;
  st->fn_unmap_memory             = nullptr;
  st->vk_desc_set_layout          = 0u;
  st->vk_pipe_layout              = 0u;
  st->vk_pipe_f32                 = 0u;
  st->vk_pipe_i8                  = 0u;
  st->vk_pipe_q8_0                = 0u;
  st->vk_desc_pool                = 0u;
  st->vk_cmd_pool                 = 0u;
  st->vk_cmd_buf                  = nullptr;
  st->vk_fence                    = 0u;
  st->vk_query_pool               = 0u;
  std::memset(st->desc_cache, 0, sizeof(st->desc_cache));
  st->desc_use_seq                = 0u;
  st->desc_update_gen             = 0u;
  st->cached_cmd_valid            = 0;
  st->cached_cmd_pipe             = 0u;
  st->cached_cmd_desc_set         = 0u;
  st->cached_cmd_desc_gen         = 0u;
  st->cached_cmd_buf_a            = 0u;
  st->cached_cmd_buf_b            = 0u;
  st->cached_cmd_buf_c            = 0u;
  st->cached_cmd_m                = 0u;
  st->cached_cmd_k                = 0u;
  st->cached_cmd_n                = 0u;
  st->cached_cmd_act              = 0u;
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
  out_profile->is_freepvr                = st->is_freepvr;
  out_profile->api_version               = st->api_version;
  out_profile->timestamp_valid_bits      = st->timestamp_valid_bits;
  out_profile->timestamp_period_ns       = st->timestamp_period_ns;
  out_profile->gpu_dispatches            = st->gpu_dispatches;
  out_profile->gpu_timestamp_deltas      = st->gpu_timestamp_deltas;
  out_profile->gpu_hw_us                 = st->gpu_hw_us;
  out_profile->gpu_wall_us               = st->gpu_wall_us;
  out_profile->staging_copies            = st->staging_copies;
  out_profile->mock_fallbacks            = st->mock_fallbacks;
  return FS_OK;
}

} /* extern "C" */
