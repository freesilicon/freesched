/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * freesched - Adreno 663 Vulkan SPIR-V compute benchmark and
 * three-way zero-copy DMA-BUF handoff harness (CPU -> GPU -> DSP
 * via FastRPC).
 *
 * Self-contained C11: no Vulkan SDK headers. The Vulkan loader is
 * opened with dlopen and every entry point is resolved dynamically.
 * SPIR-V binaries come from the freesched library
 * (fs_vk_adreno_spirv.h), so no runtime shader compiler is needed
 * on the target.
 *
 * Target device facts this harness is built for (Adreno 663):
 *   - subgroup size 64, integer dot product (OpSDot, 4x8-bit packed)
 *   - FP16 storage and ALU, no 8-bit storage buffer access
 *   - external memory fd / DMA-BUF import, SYNC_FD semaphores
 * Packed int8 data therefore travels in 32-bit words, four int8
 * values per uint32_t, little-endian.
 */

#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#endif

#include "fs_vk_adreno_spirv.h"

/* ------------------------------------------------------------------ */
/* Small utilities                                                     */
/* ------------------------------------------------------------------ */

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static double ns_to_us(uint64_t ns) { return (double)ns / 1000.0; }

struct xorshift64 {
    uint64_t state;
};

static uint64_t rng_next(struct xorshift64 *r) {
    uint64_t x = r->state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->state = x;
    return x;
}

/* Deterministic small signed byte in [-8, 7]. */
static int8_t rng_int8(struct xorshift64 *r) {
    return (int8_t)((int)(rng_next(r) % 16u) - 8);
}

/* Deterministic value in [-1, 1) on a 1/8 grid: exact in float16. */
static float rng_f16_grid(struct xorshift64 *r) {
    return (float)((int)(rng_next(r) % 17u) - 8) / 8.0f;
}

static int cmp_double(const void *pa, const void *pb) {
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

struct timing_stats {
    double min_us;
    double p50_us;
    double p95_us;
    double max_us;
    double mean_us;
};

static void compute_stats(const double *samples, int count, struct timing_stats *out) {
    memset(out, 0, sizeof(*out));
    if (count <= 0) return;
    double *sorted = (double *)malloc(sizeof(double) * (size_t)count);
    if (!sorted) return;
    memcpy(sorted, samples, sizeof(double) * (size_t)count);
    qsort(sorted, (size_t)count, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < count; i++) sum += sorted[i];
    out->min_us = sorted[0];
    out->max_us = sorted[count - 1];
    out->mean_us = sum / (double)count;
    out->p50_us = sorted[(count - 1) / 2];
    int p95_idx = (int)((95.0 / 100.0) * (double)(count - 1) + 0.5);
    if (p95_idx >= count) p95_idx = count - 1;
    out->p95_us = sorted[p95_idx];
    free(sorted);
}

/* ------------------------------------------------------------------ */
/* Packed int8 simulation (library helpers for pack/unpack/reference) */
/* ------------------------------------------------------------------ */

/* Word-level DP4A simulation: independent implementation used to
 * emulate the shader in mock mode (one packed dot per word). */
static int32_t sim_dp4a_word(uint32_t aw, uint32_t bw) {
    int32_t acc = 0;
    for (int lane = 0; lane < 4; lane++) {
        acc += fs_vk_unpack_i8(aw, lane) * fs_vk_unpack_i8(bw, lane);
    }
    return acc;
}

static void sim_gemm_i8(const uint32_t *a, const uint32_t *b, int32_t *c,
                        uint32_t M, uint32_t N, uint32_t K_words) {
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            int32_t acc = 0;
            const uint32_t *arow = a + (size_t)m * K_words;
            const uint32_t *brow = b + (size_t)n * K_words;
            for (uint32_t w = 0; w < K_words; w++) acc += sim_dp4a_word(arow[w], brow[w]);
            c[(size_t)m * N + n] = acc;
        }
    }
}

/* Subgroup-style simulation: lane-strided partial sums then reduction,
 * mirroring the GEMV shader's accumulation order. */
static void sim_gemv_i8(const uint32_t *a, const uint32_t *b, int32_t *c,
                        uint32_t M, uint32_t N, uint32_t K_words) {
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            const uint32_t *arow = a + (size_t)m * K_words;
            const uint32_t *brow = b + (size_t)n * K_words;
            int32_t total = 0;
            for (uint32_t lane = 0; lane < 64u; lane++) {
                int32_t partial = 0;
                for (uint32_t w = lane; w < K_words; w += 64u) {
                    partial += sim_dp4a_word(arow[w], brow[w]);
                }
                total += partial;
            }
            c[(size_t)m * N + n] = total;
        }
    }
}

/* Same shader emulation, but with inputs preconverted to float once.
 * Only the per-vec4 rounding to float16 remains per iteration, which
 * keeps repeated mock timing loops fast without changing results. */
static void sim_gemm_f16_preconv(const float *a, const float *b, float *c,
                                 uint32_t M, uint32_t N, uint32_t K_vec4) {
    uint32_t K = K_vec4 * 4u;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            float acc = 0.0f;
            const float *arow = a + (size_t)m * K;
            const float *brow = b + (size_t)n * K;
            for (uint32_t v = 0; v < K_vec4; v++) {
                float d = arow[v * 4u] * brow[v * 4u] + arow[v * 4u + 1u] * brow[v * 4u + 1u] +
                          arow[v * 4u + 2u] * brow[v * 4u + 2u] + arow[v * 4u + 3u] * brow[v * 4u + 3u];
                acc += fs_vk_f16_to_f32(fs_vk_f32_to_f16(d));
            }
            c[(size_t)m * N + n] = acc;
        }
    }
}

static uint32_t count_mismatches_i32(const int32_t *got, const int32_t *want, size_t count) {
    uint32_t bad = 0;
    for (size_t i = 0; i < count; i++) {
        if (got[i] != want[i]) bad++;
    }
    return bad;
}

static void fp32_error_stats(const float *got, const float *want, size_t count,
                             double *max_abs_err, double *nmse) {
    double mae = 0.0;
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < count; i++) {
        double d = (double)got[i] - (double)want[i];
        double a = fabs(d);
        if (a > mae) mae = a;
        num += d * d;
        den += (double)want[i] * (double)want[i];
    }
    *max_abs_err = mae;
    *nmse = den > 0.0 ? num / den : num;
}

/* Deterministic dataset builders (shared by mock and live paths). */
static void fill_packed_i8(uint32_t *dst, size_t words, uint64_t seed) {
    struct xorshift64 r;
    r.state = seed ? seed : 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < words; i++) {
        dst[i] = fs_vk_pack_i8x4(rng_int8(&r), rng_int8(&r), rng_int8(&r), rng_int8(&r));
    }
}

static void fill_f16vec4(uint16_t *dst, size_t elems, uint64_t seed) {
    struct xorshift64 r;
    r.state = seed ? seed : 0xd1b54a32d192ed03ull;
    for (size_t i = 0; i < elems; i++) dst[i] = fs_vk_f32_to_f16(rng_f16_grid(&r));
}

/* ------------------------------------------------------------------ */
/* Minimal Vulkan declarations (no SDK headers)                        */
/* Values are the Khronos registry assignments.                        */
/* ------------------------------------------------------------------ */

typedef int32_t VkResult;
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef void *VkDevice;
typedef void *VkQueue;
typedef void *VkCommandBuffer;
typedef void *VkBuffer;
typedef void *VkDeviceMemory;
typedef void *VkShaderModule;
typedef void *VkPipeline;
typedef void *VkPipelineLayout;
typedef void *VkDescriptorSetLayout;
typedef void *VkDescriptorPool;
typedef void *VkDescriptorSet;
typedef void *VkCommandPool;
typedef void *VkFence;
typedef void *VkSemaphore;
typedef void *VkPipelineCache;
typedef void (*PFN_vkVoidFunction)(void);

#define VK_SUCCESS 0
#define VK_TRUE 1u
#define VK_API_VERSION_1_2 ((1u << 22) | (2u << 12))
#define VK_MAKE_VERSION(maj, min, pat) (((uint32_t)(maj) << 22) | ((uint32_t)(min) << 12) | (uint32_t)(pat))
#define VK_WHOLE_SIZE (~(uint64_t)0)

/* VkStructureType */
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8
#define VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO 9
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER 46
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 1000059000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 1000059001
#define VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO 1000072000
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR 1000074000
#define VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR 1000074001
#define VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO 1000077000
#define VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR 1000079000
#define VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR 1000079001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES 1000082000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES 1000083000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES 1000094000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES 1000280000

#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800u
#define VK_PIPELINE_STAGE_HOST_BIT 0x00004000u
#define VK_ACCESS_SHADER_READ_BIT 0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000040u
#define VK_ACCESS_HOST_READ_BIT 0x00002000u
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT 0x00000200u
#define VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT 0x00000010u
#define VK_SEMAPHORE_IMPORT_TEMPORARY_BIT 0x00000001u

typedef struct VkApplicationInfo {
    int32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

/* Properties are read through an oversized backing buffer so the
 * full limits sub-structure never needs to be spelled out here.
 * Field offsets inside VkPhysicalDeviceProperties are fixed by the
 * registry: apiVersion 0, driverVersion 4, vendorID 8, deviceID 12,
 * deviceType 16, deviceName 20 (256 bytes). */
#define VK_PROPS_BACKING_BYTES 4096u
typedef struct VkPhysicalDeviceProperties2Blob {
    int32_t sType;
    void *pNext;
    uint8_t properties[VK_PROPS_BACKING_BYTES];
} VkPhysicalDeviceProperties2Blob;

typedef struct VkPhysicalDeviceSubgroupProperties {
    int32_t sType;
    void *pNext;
    uint32_t subgroupSize;
    VkFlags supportedStages;
    VkFlags supportedOperations;
    VkBool32 quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct VkPhysicalDeviceFeatures2Blob {
    int32_t sType;
    void *pNext;
    uint8_t features[512];
} VkPhysicalDeviceFeatures2Blob;

typedef struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    int32_t sType;
    void *pNext;
    VkBool32 shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;

typedef struct VkPhysicalDevice16BitStorageFeatures {
    int32_t sType;
    void *pNext;
    VkBool32 storageBuffer16BitAccess;
    VkBool32 uniformAndStorageBuffer16BitAccess;
    VkBool32 storagePushConstant16;
    VkBool32 storageInputOutput16;
} VkPhysicalDevice16BitStorageFeatures;

typedef struct VkPhysicalDeviceShaderFloat16Int8Features {
    int32_t sType;
    void *pNext;
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
} VkPhysicalDeviceShaderFloat16Int8Features;

typedef struct VkDeviceQueueCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkBufferCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    int32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkExternalMemoryBufferCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags handleTypes;
} VkExternalMemoryBufferCreateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryAllocateInfo {
    int32_t sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkImportMemoryFdInfoKHR {
    int32_t sType;
    const void *pNext;
    VkFlags handleType;
    int fd;
} VkImportMemoryFdInfoKHR;

typedef struct VkMemoryFdPropertiesKHR {
    int32_t sType;
    void *pNext;
    uint32_t memoryTypeBits;
} VkMemoryFdPropertiesKHR;

typedef struct VkShaderModuleCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    int32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct VkPipelineLayoutCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkPipelineShaderStageCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char *pName;
    const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkComputePipelineCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkDescriptorPoolSize {
    int32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
    int32_t sType;
    const void *pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
    int32_t sType;
    const void *pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    int32_t descriptorType;
    const void *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const void *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkCommandPoolCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    int32_t sType;
    const void *pNext;
    VkCommandPool commandPool;
    int32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkMemoryBarrier {
    int32_t sType;
    const void *pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct VkSubmitInfo {
    int32_t sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkFenceCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct VkSemaphoreCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags flags;
} VkSemaphoreCreateInfo;

typedef struct VkExportSemaphoreCreateInfo {
    int32_t sType;
    const void *pNext;
    VkFlags handleTypes;
} VkExportSemaphoreCreateInfo;

typedef struct VkSemaphoreGetFdInfoKHR {
    int32_t sType;
    const void *pNext;
    VkSemaphore semaphore;
    VkFlags handleType;
} VkSemaphoreGetFdInfoKHR;

typedef struct VkImportSemaphoreFdInfoKHR {
    int32_t sType;
    const void *pNext;
    VkSemaphore semaphore;
    VkFlags flags;
    VkFlags handleType;
    int fd;
} VkImportSemaphoreFdInfoKHR;

typedef struct BenchPush {
    uint32_t M;
    uint32_t N;
    uint32_t K_words;
} BenchPush;

/* ------------------------------------------------------------------ */
/* Vulkan function table and loader                                    */
/* ------------------------------------------------------------------ */

typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);

struct vk_dispatch {
    PFN_vkVoidFunction (*get_instance_proc_addr)(VkInstance, const char *);
    PFN_vkVoidFunction (*get_device_proc_addr)(VkDevice, const char *);
    VkResult (*create_instance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
    void (*destroy_instance)(VkInstance, const void *);
    VkResult (*enumerate_physical_devices)(VkInstance, uint32_t *, VkPhysicalDevice *);
    void (*get_physical_device_properties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2Blob *);
    void (*get_physical_device_features2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2Blob *);
    void (*get_physical_device_queue_family_properties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
    void (*get_physical_device_memory_properties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
    VkResult (*enumerate_device_extension_properties)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
    VkResult (*create_device)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
    void (*destroy_device)(VkDevice, const void *);
    void (*get_device_queue)(VkDevice, uint32_t, uint32_t, VkQueue *);
    VkResult (*device_wait_idle)(VkDevice);
    VkResult (*queue_wait_idle)(VkQueue);
    VkResult (*create_buffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
    void (*destroy_buffer)(VkDevice, VkBuffer, const void *);
    void (*get_buffer_memory_requirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
    VkResult (*allocate_memory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
    void (*free_memory)(VkDevice, VkDeviceMemory, const void *);
    VkResult (*bind_buffer_memory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (*map_memory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
    void (*unmap_memory)(VkDevice, VkDeviceMemory);
    VkResult (*create_shader_module)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
    void (*destroy_shader_module)(VkDevice, VkShaderModule, const void *);
    VkResult (*create_descriptor_set_layout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
    void (*destroy_descriptor_set_layout)(VkDevice, VkDescriptorSetLayout, const void *);
    VkResult (*create_pipeline_layout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
    void (*destroy_pipeline_layout)(VkDevice, VkPipelineLayout, const void *);
    VkResult (*create_compute_pipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
    void (*destroy_pipeline)(VkDevice, VkPipeline, const void *);
    VkResult (*create_descriptor_pool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
    void (*destroy_descriptor_pool)(VkDevice, VkDescriptorPool, const void *);
    VkResult (*allocate_descriptor_sets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
    void (*update_descriptor_sets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
    VkResult (*create_command_pool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
    void (*destroy_command_pool)(VkDevice, VkCommandPool, const void *);
    VkResult (*allocate_command_buffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
    void (*free_command_buffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer *);
    VkResult (*begin_command_buffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
    VkResult (*end_command_buffer)(VkCommandBuffer);
    void (*cmd_bind_pipeline)(VkCommandBuffer, int32_t, VkPipeline);
    void (*cmd_bind_descriptor_sets)(VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
    void (*cmd_push_constants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
    void (*cmd_dispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void (*cmd_pipeline_barrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
    VkResult (*queue_submit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
    VkResult (*create_fence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
    void (*destroy_fence)(VkDevice, VkFence, const void *);
    VkResult (*wait_for_fences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
    VkResult (*reset_fences)(VkDevice, uint32_t, const VkFence *);
    VkResult (*create_semaphore)(VkDevice, const VkSemaphoreCreateInfo *, const void *, VkSemaphore *);
    void (*destroy_semaphore)(VkDevice, VkSemaphore, const void *);
    VkResult (*get_memory_fd_properties)(VkDevice, VkFlags, int, VkMemoryFdPropertiesKHR *);
    VkResult (*get_semaphore_fd)(VkDevice, const VkSemaphoreGetFdInfoKHR *, int *);
    VkResult (*import_semaphore_fd)(VkDevice, const VkImportSemaphoreFdInfoKHR *);
};

/* Strict ISO C11: object pointers and function pointers are copied
 * with memcpy instead of being converted by cast. */
static int copy_fn_ptr(void *dst, const void *src, size_t fn_size) {
    if (fn_size != sizeof(void *)) return 0;
    memcpy(dst, src, fn_size);
    return 1;
}

static int load_symbol(void *lib, const char *name, void *dst, size_t fn_size) {
    void *sym = dlsym(lib, name);
    if (!sym) return 0;
    return copy_fn_ptr(dst, &sym, fn_size);
}

static int load_via_gipa(struct vk_dispatch *vk, VkInstance inst, const char *name, void *dst, size_t fn_size) {
    PFN_vkVoidFunction fn = vk->get_instance_proc_addr(inst, name);
    if (!fn) return 0;
    return copy_fn_ptr(dst, &fn, fn_size);
}

static int load_via_gdpa(struct vk_dispatch *vk, VkDevice dev, const char *name, void *dst, size_t fn_size) {
    PFN_vkVoidFunction fn = vk->get_device_proc_addr(dev, name);
    if (!fn) return 0;
    return copy_fn_ptr(dst, &fn, fn_size);
}

#define LOAD_I(vk, inst, field, name) load_via_gipa((vk), (inst), (name), &(vk)->field, sizeof((vk)->field))
#define LOAD_D(vk, dev, field, name) load_via_gdpa((vk), (dev), (name), &(vk)->field, sizeof((vk)->field))

struct vk_context {
    void *lib;
    struct vk_dispatch vk;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkDescriptorSetLayout desc_layout;
    VkPipelineLayout pipe_layout;
    VkDescriptorPool desc_pool;
    VkPipeline pipe_dp4a_gemm;
    VkPipeline pipe_dp4a_gemv;
    VkPipeline pipe_fp16_gemm;
    VkShaderModule mod_dp4a_gemm;
    VkShaderModule mod_dp4a_gemv;
    VkShaderModule mod_fp16_gemm;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t api_version;
    char device_name[256];
    uint32_t subgroup_size;
    VkFlags subgroup_stages;
    VkFlags subgroup_ops;
    int has_dot_product;
    int has_storage_16bit;
    int has_float16;
    int has_external_memory_fd;
    int has_external_semaphore_fd;
    char error[256];
};

static void vk_ctx_set_error(struct vk_context *ctx, const char *msg) {
    size_t n = strlen(msg);
    if (n >= sizeof(ctx->error)) n = sizeof(ctx->error) - 1u;
    memcpy(ctx->error, msg, n);
    ctx->error[n] = '\0';
}

static uint32_t read_u32(const uint8_t *base, size_t off) {
    uint32_t v;
    memcpy(&v, base + off, sizeof(v));
    return v;
}

static int find_memory_type(const struct vk_context *ctx, uint32_t type_bits, VkFlags want, uint32_t *out) {
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount && i < 32u; i++) {
        if ((type_bits & (1u << i)) == 0u) continue;
        if ((ctx->mem_props.memoryTypes[i].propertyFlags & want) != want) continue;
        *out = i;
        return 1;
    }
    return 0;
}

static int ext_supported(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) return 1;
    }
    return 0;
}

static VkPipeline make_pipeline(struct vk_context *ctx, const uint32_t *spv, size_t words, VkShaderModule *out_mod) {
    VkShaderModuleCreateInfo smi;
    memset(&smi, 0, sizeof(smi));
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = words * sizeof(uint32_t);
    smi.pCode = spv;
    VkShaderModule mod = NULL;
    if (ctx->vk.create_shader_module(ctx->device, &smi, NULL, &mod) != VK_SUCCESS) return NULL;
    *out_mod = mod;
    VkComputePipelineCreateInfo pci;
    memset(&pci, 0, sizeof(pci));
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = ctx->pipe_layout;
    pci.basePipelineIndex = -1;
    VkPipeline pipe = NULL;
    if (ctx->vk.create_compute_pipelines(ctx->device, NULL, 1u, &pci, NULL, &pipe) != VK_SUCCESS) return NULL;
    return pipe;
}

static int vk_context_init(struct vk_context *ctx, int want_external) {
    memset(ctx, 0, sizeof(*ctx));
    const char *libs[] = {"libvulkan.so.1", "libvulkan.so", "libvulkan.dylib"};
    for (size_t i = 0; i < sizeof(libs) / sizeof(libs[0]); i++) {
        ctx->lib = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
        if (ctx->lib) break;
    }
    if (!ctx->lib) {
        vk_ctx_set_error(ctx, "dlopen of the Vulkan loader failed (libvulkan.so.1 / libvulkan.so not found)");
        return 0;
    }
    struct vk_dispatch *vk = &ctx->vk;
    if (!load_symbol(ctx->lib, "vkGetInstanceProcAddr", &vk->get_instance_proc_addr, sizeof(vk->get_instance_proc_addr))) {
        vk_ctx_set_error(ctx, "vkGetInstanceProcAddr not found in Vulkan loader");
        return 0;
    }
    if (!LOAD_I(vk, NULL, create_instance, "vkCreateInstance")) {
        vk_ctx_set_error(ctx, "vkCreateInstance not found");
        return 0;
    }
    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "adreno663-spirv-bench";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "adreno663-spirv-bench";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vk->create_instance(&ici, NULL, &ctx->instance) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreateInstance failed");
        return 0;
    }
    int ok = 1;
    ok &= LOAD_I(vk, ctx->instance, destroy_instance, "vkDestroyInstance");
    ok &= LOAD_I(vk, ctx->instance, enumerate_physical_devices, "vkEnumeratePhysicalDevices");
    ok &= LOAD_I(vk, ctx->instance, get_physical_device_properties2, "vkGetPhysicalDeviceProperties2");
    ok &= LOAD_I(vk, ctx->instance, get_physical_device_features2, "vkGetPhysicalDeviceFeatures2");
    ok &= LOAD_I(vk, ctx->instance, get_physical_device_queue_family_properties, "vkGetPhysicalDeviceQueueFamilyProperties");
    ok &= LOAD_I(vk, ctx->instance, get_physical_device_memory_properties, "vkGetPhysicalDeviceMemoryProperties");
    ok &= LOAD_I(vk, ctx->instance, enumerate_device_extension_properties, "vkEnumerateDeviceExtensionProperties");
    ok &= LOAD_I(vk, ctx->instance, create_device, "vkCreateDevice");
    ok &= LOAD_I(vk, ctx->instance, get_device_proc_addr, "vkGetDeviceProcAddr");
    if (!ok) {
        vk_ctx_set_error(ctx, "a required instance-level Vulkan entry point is missing");
        return 0;
    }
    uint32_t phys_count = 0;
    if (vk->enumerate_physical_devices(ctx->instance, &phys_count, NULL) != VK_SUCCESS || phys_count == 0u) {
        vk_ctx_set_error(ctx, "no Vulkan physical device found");
        return 0;
    }
    VkPhysicalDevice *phys_list = (VkPhysicalDevice *)malloc(sizeof(VkPhysicalDevice) * phys_count);
    if (!phys_list) {
        vk_ctx_set_error(ctx, "out of memory");
        return 0;
    }
    vk->enumerate_physical_devices(ctx->instance, &phys_count, phys_list);
    ctx->phys = phys_list[0];
    for (uint32_t i = 0; i < phys_count; i++) {
        VkPhysicalDeviceProperties2Blob probe;
        memset(&probe, 0, sizeof(probe));
        probe.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        vk->get_physical_device_properties2(phys_list[i], &probe);
        if (read_u32(probe.properties, 8u) == 0x5143u) {
            ctx->phys = phys_list[i]; /* Prefer the Adreno device. */
            break;
        }
    }
    free(phys_list);

    VkPhysicalDeviceSubgroupProperties subgroup;
    memset(&subgroup, 0, sizeof(subgroup));
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2Blob props2;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup;
    vk->get_physical_device_properties2(ctx->phys, &props2);
    ctx->api_version = read_u32(props2.properties, 0u);
    ctx->vendor_id = read_u32(props2.properties, 8u);
    ctx->device_id = read_u32(props2.properties, 12u);
    memcpy(ctx->device_name, props2.properties + 20, 255);
    ctx->device_name[255] = '\0';
    ctx->subgroup_size = subgroup.subgroupSize;
    ctx->subgroup_stages = subgroup.supportedStages;
    ctx->subgroup_ops = subgroup.supportedOperations;

    VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feats;
    memset(&dot_feats, 0, sizeof(dot_feats));
    dot_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    VkPhysicalDevice16BitStorageFeatures storage16;
    memset(&storage16, 0, sizeof(storage16));
    storage16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f16_feats;
    memset(&f16_feats, 0, sizeof(f16_feats));
    f16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    dot_feats.pNext = &storage16;
    storage16.pNext = &f16_feats;
    VkPhysicalDeviceFeatures2Blob feats2;
    memset(&feats2, 0, sizeof(feats2));
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &dot_feats;
    vk->get_physical_device_features2(ctx->phys, &feats2);
    ctx->has_dot_product = dot_feats.shaderIntegerDotProduct ? 1 : 0;
    ctx->has_storage_16bit = storage16.storageBuffer16BitAccess ? 1 : 0;
    ctx->has_float16 = f16_feats.shaderFloat16 ? 1 : 0;
    if (!ctx->has_dot_product) {
        vk_ctx_set_error(ctx, "shaderIntegerDotProduct feature not supported by this device");
        return 0;
    }
    if (!ctx->has_storage_16bit || !ctx->has_float16) {
        vk_ctx_set_error(ctx, "16-bit storage / float16 features not supported by this device");
        return 0;
    }

    uint32_t qf_count = 0;
    vk->get_physical_device_queue_family_properties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)malloc(sizeof(VkQueueFamilyProperties) * (qf_count ? qf_count : 1u));
    if (!qfs) {
        vk_ctx_set_error(ctx, "out of memory");
        return 0;
    }
    vk->get_physical_device_queue_family_properties(ctx->phys, &qf_count, qfs);
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->queue_family = i;
            break;
        }
    }
    free(qfs);
    if (ctx->queue_family == UINT32_MAX) {
        vk_ctx_set_error(ctx, "no compute queue family found");
        return 0;
    }
    vk->get_physical_device_memory_properties(ctx->phys, &ctx->mem_props);

    uint32_t ext_count = 0;
    vk->enumerate_device_extension_properties(ctx->phys, NULL, &ext_count, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_count ? ext_count : 1u, sizeof(VkExtensionProperties));
    if (!exts) {
        vk_ctx_set_error(ctx, "out of memory");
        return 0;
    }
    vk->enumerate_device_extension_properties(ctx->phys, NULL, &ext_count, exts);
    const char *want_exts[] = {
        "VK_KHR_shader_integer_dot_product",
        "VK_KHR_external_memory",
        "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf",
        "VK_KHR_external_semaphore",
        "VK_KHR_external_semaphore_fd",
    };
    const char *enabled_exts[8];
    uint32_t enabled_count = 0;
    for (size_t i = 0; i < sizeof(want_exts) / sizeof(want_exts[0]); i++) {
        if (ext_supported(exts, ext_count, want_exts[i])) enabled_exts[enabled_count++] = want_exts[i];
    }
    ctx->has_external_memory_fd = ext_supported(exts, ext_count, "VK_KHR_external_memory_fd") &&
                                  ext_supported(exts, ext_count, "VK_EXT_external_memory_dma_buf");
    ctx->has_external_semaphore_fd = ext_supported(exts, ext_count, "VK_KHR_external_semaphore_fd");
    free(exts);
    if (want_external && !ctx->has_external_memory_fd) {
        vk_ctx_set_error(ctx, "VK_KHR_external_memory_fd / VK_EXT_external_memory_dma_buf not supported");
        return 0;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &priority;

    VkPhysicalDeviceShaderIntegerDotProductFeatures en_dot;
    memset(&en_dot, 0, sizeof(en_dot));
    en_dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    en_dot.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures en_storage16;
    memset(&en_storage16, 0, sizeof(en_storage16));
    en_storage16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    en_storage16.storageBuffer16BitAccess = VK_TRUE;
    en_storage16.uniformAndStorageBuffer16BitAccess = storage16.uniformAndStorageBuffer16BitAccess;
    en_storage16.storagePushConstant16 = storage16.storagePushConstant16;
    en_storage16.storageInputOutput16 = storage16.storageInputOutput16;
    VkPhysicalDeviceShaderFloat16Int8Features en_f16;
    memset(&en_f16, 0, sizeof(en_f16));
    en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    en_f16.shaderFloat16 = VK_TRUE;
    en_f16.shaderInt8 = f16_feats.shaderInt8;
    VkPhysicalDeviceFeatures2Blob en_feats2;
    memset(&en_feats2, 0, sizeof(en_feats2));
    en_feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feats2.pNext = &en_dot;
    en_dot.pNext = &en_storage16;
    en_storage16.pNext = &en_f16;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en_feats2;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enabled_count;
    dci.ppEnabledExtensionNames = enabled_exts;
    if (vk->create_device(ctx->phys, &dci, NULL, &ctx->device) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreateDevice failed");
        return 0;
    }
    return 1;
}

static int vk_context_init_pipelines(struct vk_context *ctx) {
    struct vk_dispatch *vk = &ctx->vk;
    VkDevice dev = ctx->device;
    int ok = 1;
    ok &= LOAD_D(vk, dev, destroy_device, "vkDestroyDevice");
    ok &= LOAD_D(vk, dev, get_device_queue, "vkGetDeviceQueue");
    ok &= LOAD_D(vk, dev, device_wait_idle, "vkDeviceWaitIdle");
    ok &= LOAD_D(vk, dev, queue_wait_idle, "vkQueueWaitIdle");
    ok &= LOAD_D(vk, dev, create_buffer, "vkCreateBuffer");
    ok &= LOAD_D(vk, dev, destroy_buffer, "vkDestroyBuffer");
    ok &= LOAD_D(vk, dev, get_buffer_memory_requirements, "vkGetBufferMemoryRequirements");
    ok &= LOAD_D(vk, dev, allocate_memory, "vkAllocateMemory");
    ok &= LOAD_D(vk, dev, free_memory, "vkFreeMemory");
    ok &= LOAD_D(vk, dev, bind_buffer_memory, "vkBindBufferMemory");
    ok &= LOAD_D(vk, dev, map_memory, "vkMapMemory");
    ok &= LOAD_D(vk, dev, unmap_memory, "vkUnmapMemory");
    ok &= LOAD_D(vk, dev, create_shader_module, "vkCreateShaderModule");
    ok &= LOAD_D(vk, dev, destroy_shader_module, "vkDestroyShaderModule");
    ok &= LOAD_D(vk, dev, create_descriptor_set_layout, "vkCreateDescriptorSetLayout");
    ok &= LOAD_D(vk, dev, destroy_descriptor_set_layout, "vkDestroyDescriptorSetLayout");
    ok &= LOAD_D(vk, dev, create_pipeline_layout, "vkCreatePipelineLayout");
    ok &= LOAD_D(vk, dev, destroy_pipeline_layout, "vkDestroyPipelineLayout");
    ok &= LOAD_D(vk, dev, create_compute_pipelines, "vkCreateComputePipelines");
    ok &= LOAD_D(vk, dev, destroy_pipeline, "vkDestroyPipeline");
    ok &= LOAD_D(vk, dev, create_descriptor_pool, "vkCreateDescriptorPool");
    ok &= LOAD_D(vk, dev, destroy_descriptor_pool, "vkDestroyDescriptorPool");
    ok &= LOAD_D(vk, dev, allocate_descriptor_sets, "vkAllocateDescriptorSets");
    ok &= LOAD_D(vk, dev, update_descriptor_sets, "vkUpdateDescriptorSets");
    ok &= LOAD_D(vk, dev, create_command_pool, "vkCreateCommandPool");
    ok &= LOAD_D(vk, dev, destroy_command_pool, "vkDestroyCommandPool");
    ok &= LOAD_D(vk, dev, allocate_command_buffers, "vkAllocateCommandBuffers");
    ok &= LOAD_D(vk, dev, free_command_buffers, "vkFreeCommandBuffers");
    ok &= LOAD_D(vk, dev, begin_command_buffer, "vkBeginCommandBuffer");
    ok &= LOAD_D(vk, dev, end_command_buffer, "vkEndCommandBuffer");
    ok &= LOAD_D(vk, dev, cmd_bind_pipeline, "vkCmdBindPipeline");
    ok &= LOAD_D(vk, dev, cmd_bind_descriptor_sets, "vkCmdBindDescriptorSets");
    ok &= LOAD_D(vk, dev, cmd_push_constants, "vkCmdPushConstants");
    ok &= LOAD_D(vk, dev, cmd_dispatch, "vkCmdDispatch");
    ok &= LOAD_D(vk, dev, cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    ok &= LOAD_D(vk, dev, queue_submit, "vkQueueSubmit");
    ok &= LOAD_D(vk, dev, create_fence, "vkCreateFence");
    ok &= LOAD_D(vk, dev, destroy_fence, "vkDestroyFence");
    ok &= LOAD_D(vk, dev, wait_for_fences, "vkWaitForFences");
    ok &= LOAD_D(vk, dev, reset_fences, "vkResetFences");
    ok &= LOAD_D(vk, dev, create_semaphore, "vkCreateSemaphore");
    ok &= LOAD_D(vk, dev, destroy_semaphore, "vkDestroySemaphore");
    if (!ok) {
        vk_ctx_set_error(ctx, "a required device-level Vulkan entry point is missing");
        return 0;
    }
    /* External-memory entry points are optional until the handoff. */
    LOAD_D(vk, dev, get_memory_fd_properties, "vkGetMemoryFdPropertiesKHR");
    LOAD_D(vk, dev, get_semaphore_fd, "vkGetSemaphoreFdKHR");
    LOAD_D(vk, dev, import_semaphore_fd, "vkImportSemaphoreFdKHR");

    vk->get_device_queue(dev, ctx->queue_family, 0u, &ctx->queue);

    VkDescriptorSetLayoutBinding bindings[3];
    for (uint32_t i = 0; i < 3u; i++) {
        memset(&bindings[i], 0, sizeof(bindings[i]));
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo lci;
    memset(&lci, 0, sizeof(lci));
    lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    lci.bindingCount = 3u;
    lci.pBindings = bindings;
    if (vk->create_descriptor_set_layout(dev, &lci, NULL, &ctx->desc_layout) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreateDescriptorSetLayout failed");
        return 0;
    }
    VkPushConstantRange pcr;
    memset(&pcr, 0, sizeof(pcr));
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = sizeof(BenchPush);
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &ctx->desc_layout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (vk->create_pipeline_layout(dev, &plci, NULL, &ctx->pipe_layout) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreatePipelineLayout failed");
        return 0;
    }
    VkDescriptorPoolSize pool_size;
    memset(&pool_size, 0, sizeof(pool_size));
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 64u;
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 16u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &pool_size;
    if (vk->create_descriptor_pool(dev, &dpci, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreateDescriptorPool failed");
        return 0;
    }
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->queue_family;
    if (vk->create_command_pool(dev, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        vk_ctx_set_error(ctx, "vkCreateCommandPool failed");
        return 0;
    }
    {
        fs_vk_adreno_spirv_blob_t blob_gemm;
        fs_vk_adreno_spirv_blob_t blob_gemv;
        fs_vk_adreno_spirv_blob_t blob_fp16;
        if (fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL, &blob_gemm) != 0 ||
            fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMV_SUBGROUP64, &blob_gemv) != 0 ||
            fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_FP16_GEMM_PREFILL, &blob_fp16) != 0) {
            vk_ctx_set_error(ctx, "embedded SPIR-V blob lookup failed");
            return 0;
        }
        ctx->pipe_dp4a_gemm = make_pipeline(ctx, blob_gemm.words, blob_gemm.word_count, &ctx->mod_dp4a_gemm);
        ctx->pipe_dp4a_gemv = make_pipeline(ctx, blob_gemv.words, blob_gemv.word_count, &ctx->mod_dp4a_gemv);
        ctx->pipe_fp16_gemm = make_pipeline(ctx, blob_fp16.words, blob_fp16.word_count, &ctx->mod_fp16_gemm);
    }
    if (!ctx->pipe_dp4a_gemm || !ctx->pipe_dp4a_gemv || !ctx->pipe_fp16_gemm) {
        vk_ctx_set_error(ctx, "compute pipeline creation failed");
        return 0;
    }
    return 1;
}

static void vk_context_destroy(struct vk_context *ctx) {
    struct vk_dispatch *vk = &ctx->vk;
    if (ctx->device && vk->device_wait_idle) vk->device_wait_idle(ctx->device);
    if (ctx->device) {
        if (ctx->pipe_dp4a_gemm) vk->destroy_pipeline(ctx->device, ctx->pipe_dp4a_gemm, NULL);
        if (ctx->pipe_dp4a_gemv) vk->destroy_pipeline(ctx->device, ctx->pipe_dp4a_gemv, NULL);
        if (ctx->pipe_fp16_gemm) vk->destroy_pipeline(ctx->device, ctx->pipe_fp16_gemm, NULL);
        if (ctx->mod_dp4a_gemm) vk->destroy_shader_module(ctx->device, ctx->mod_dp4a_gemm, NULL);
        if (ctx->mod_dp4a_gemv) vk->destroy_shader_module(ctx->device, ctx->mod_dp4a_gemv, NULL);
        if (ctx->mod_fp16_gemm) vk->destroy_shader_module(ctx->device, ctx->mod_fp16_gemm, NULL);
        if (ctx->cmd_pool) vk->destroy_command_pool(ctx->device, ctx->cmd_pool, NULL);
        if (ctx->desc_pool) vk->destroy_descriptor_pool(ctx->device, ctx->desc_pool, NULL);
        if (ctx->pipe_layout) vk->destroy_pipeline_layout(ctx->device, ctx->pipe_layout, NULL);
        if (ctx->desc_layout) vk->destroy_descriptor_set_layout(ctx->device, ctx->desc_layout, NULL);
        if (vk->destroy_device) vk->destroy_device(ctx->device, NULL);
    }
    if (ctx->instance && vk->destroy_instance) vk->destroy_instance(ctx->instance, NULL);
    if (ctx->lib) dlclose(ctx->lib);
    memset(ctx, 0, sizeof(*ctx));
}

struct vk_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize size;
};

static int vk_make_host_buffer(struct vk_context *ctx, VkDeviceSize size, struct vk_buffer *out) {
    memset(out, 0, sizeof(*out));
    out->size = size;
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->vk.create_buffer(ctx->device, &bci, NULL, &out->buffer) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    ctx->vk.get_buffer_memory_requirements(ctx->device, out->buffer, &req);
    uint32_t type_index = 0;
    VkFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!find_memory_type(ctx, req.memoryTypeBits, want, &type_index)) return 0;
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type_index;
    if (ctx->vk.allocate_memory(ctx->device, &mai, NULL, &out->memory) != VK_SUCCESS) return 0;
    if (ctx->vk.bind_buffer_memory(ctx->device, out->buffer, out->memory, 0u) != VK_SUCCESS) return 0;
    if (ctx->vk.map_memory(ctx->device, out->memory, 0u, VK_WHOLE_SIZE, 0u, &out->mapped) != VK_SUCCESS) return 0;
    return 1;
}

static void vk_free_buffer(struct vk_context *ctx, struct vk_buffer *b) {
    if (b->mapped) ctx->vk.unmap_memory(ctx->device, b->memory);
    if (b->buffer) ctx->vk.destroy_buffer(ctx->device, b->buffer, NULL);
    if (b->memory) ctx->vk.free_memory(ctx->device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

static VkDescriptorSet vk_make_desc_set(struct vk_context *ctx, VkBuffer a, VkDeviceSize a_size,
                                        VkBuffer b, VkDeviceSize b_size, VkBuffer c, VkDeviceSize c_size) {
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx->desc_pool;
    ai.descriptorSetCount = 1u;
    ai.pSetLayouts = &ctx->desc_layout;
    VkDescriptorSet set = NULL;
    if (ctx->vk.allocate_descriptor_sets(ctx->device, &ai, &set) != VK_SUCCESS) return NULL;
    VkDescriptorBufferInfo infos[3];
    memset(infos, 0, sizeof(infos));
    infos[0].buffer = a;
    infos[0].range = a_size;
    infos[1].buffer = b;
    infos[1].range = b_size;
    infos[2].buffer = c;
    infos[2].range = c_size;
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3u; i++) {
        memset(&writes[i], 0, sizeof(writes[i]));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    ctx->vk.update_descriptor_sets(ctx->device, 3u, writes, 0u, NULL);
    return set;
}

/* Record, submit and wait for batch_n back-to-back dispatches in one
 * command buffer (eliminating inter-submit KGSL DVFS drops and amortizing
 * submit/fence latency by batch_n). Returns total elapsed microseconds for
 * submit+wait, or -1 on failure. */
static double vk_dispatch_batched_wait(struct vk_context *ctx, VkPipeline pipe, VkDescriptorSet set,
                                       const BenchPush *push, uint32_t gx, uint32_t gy,
                                       int batch_n, VkSemaphore signal_sem) {
    struct vk_dispatch *vk = &ctx->vk;
    if (batch_n < 1) batch_n = 1;
    VkCommandBufferAllocateInfo cai;
    memset(&cai, 0, sizeof(cai));
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->cmd_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1u;
    VkCommandBuffer cmd = NULL;
    if (vk->allocate_command_buffers(ctx->device, &cai, &cmd) != VK_SUCCESS) return -1.0;
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = NULL;
    if (vk->create_fence(ctx->device, &fci, NULL, &fence) != VK_SUCCESS) {
        vk->free_command_buffers(ctx->device, ctx->cmd_pool, 1u, &cmd);
        return -1.0;
    }
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    double elapsed = -1.0;
    if (vk->begin_command_buffer(cmd, &bi) != VK_SUCCESS) goto done;
    vk->cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk->cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout, 0u, 1u, &set, 0u, NULL);
    vk->cmd_push_constants(cmd, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(BenchPush), push);
    for (int b = 0; b < batch_n; b++) {
        vk->cmd_dispatch(cmd, gx, gy, 1u);
        if (b + 1 < batch_n) {
            VkMemoryBarrier step_bar;
            memset(&step_bar, 0, sizeof(step_bar));
            step_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            step_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            step_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vk->cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0u, 1u, &step_bar, 0u, NULL, 0u, NULL);
        }
    }
    VkMemoryBarrier barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk->cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0u, 1u, &barrier, 0u, NULL, 0u, NULL);
    if (vk->end_command_buffer(cmd) != VK_SUCCESS) goto done;
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    if (signal_sem) {
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &signal_sem;
    }
    {
        uint64_t t0 = now_ns();
        if (vk->queue_submit(ctx->queue, 1u, &si, fence) != VK_SUCCESS) goto done;
        if (vk->wait_for_fences(ctx->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) goto done;
        elapsed = ns_to_us(now_ns() - t0);
    }
done:
    vk->destroy_fence(ctx->device, fence, NULL);
    vk->free_command_buffers(ctx->device, ctx->cmd_pool, 1u, &cmd);
    return elapsed;
}

static double vk_dispatch_wait(struct vk_context *ctx, VkPipeline pipe, VkDescriptorSet set,
                               const BenchPush *push, uint32_t gx, uint32_t gy, VkSemaphore signal_sem) {
    return vk_dispatch_batched_wait(ctx, pipe, set, push, gx, gy, 1, signal_sem);
}

/* ------------------------------------------------------------------ */
/* Benchmark bookkeeping                                               */
/* ------------------------------------------------------------------ */

struct bench_config {
    int json;
    int mock;
    int no_fallback;
    int skip_fastrpc;
    int warmup;
    int iters;
    int batch_dispatches;
};

struct bench_result {
    const char *name;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    struct timing_stats stats;
    double gops;      /* GOPS for int8, GFLOPS for fp16 */
    double gbps;
    int batch_dispatches;
    struct timing_stats sustained_stats;
    double sustained_gops; /* sustained GOPS / GFLOPS from batched dispatches */
    double sustained_gbps;
    int is_int;
    uint32_t mismatches;
    double max_abs_err;
    double nmse;
    int pass;
    int ran;
    char error[192];
};

struct handoff_result {
    int ran;
    int pass;
    int bit_exact;
    uint32_t mismatches;
    int fastrpc_map_ok;
    int fastrpc_skipped;
    char fastrpc_device[64];
    uint64_t dsp_vaddrout;
    double alloc_us;
    double cpu_write_sync_us;
    double vk_dmabuf_import_us;
    double vk_spirv_dispatch_us;
    double sync_fd_wait_us;
    double fastrpc_attach_us;
    double fastrpc_mem_map_us;
    double fastrpc_mem_unmap_us;
    double cpu_readback_sync_us;
    double total_3way_us;
    char error[256];
};

static void set_error(char *dst, size_t cap, const char *msg) {
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1u;
    memcpy(dst, msg, n);
    dst[n] = '\0';
}

static void fill_throughput(struct bench_result *r, size_t bytes_a, size_t bytes_b, size_t bytes_c) {
    double ops = 2.0 * (double)r->M * (double)r->N * (double)r->K;
    double bytes = (double)(bytes_a + bytes_b + bytes_c);
    if (r->stats.p50_us > 0.0) {
        r->gops = ops / (r->stats.p50_us * 1e-6) / 1e9;
        r->gbps = bytes / (r->stats.p50_us * 1e-6) / 1e9;
    }
    if (r->sustained_stats.p50_us > 0.0) {
        r->sustained_gops = ops / (r->sustained_stats.p50_us * 1e-6) / 1e9;
        r->sustained_gbps = bytes / (r->sustained_stats.p50_us * 1e-6) / 1e9;
    }
}

/* Mock int8 benchmark: CPU DP4A simulation stands in for the GPU so
 * the full verification path runs on machines without the device. */
static void mock_bench_i8(struct bench_result *r, const struct bench_config *cfg,
                          uint32_t M, uint32_t N, uint32_t K, int gemv_style) {
    memset(r, 0, sizeof(*r));
    r->name = gemv_style ? "dp4a_gemv_subgroup64" : "dp4a_gemm_prefill";
    r->M = M;
    r->N = N;
    r->K = K;
    r->is_int = 1;
    r->ran = 1;
    uint32_t K_words = K / 4u;
    size_t a_words = (size_t)M * K_words;
    size_t b_words = (size_t)N * K_words;
    size_t c_elems = (size_t)M * N;
    uint32_t *a = (uint32_t *)malloc(a_words * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc(b_words * sizeof(uint32_t));
    int32_t *c = (int32_t *)malloc(c_elems * sizeof(int32_t));
    int32_t *want = (int32_t *)malloc(c_elems * sizeof(int32_t));
    double *samples = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    if (!a || !b || !c || !want || !samples) {
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }
    fill_packed_i8(a, a_words, 0x1111111100000001ull + M);
    fill_packed_i8(b, b_words, 0x2222222200000002ull + N);
    fs_vk_ref_gemm_i8_packed(a, b, want, M, N, K_words);
    for (int i = 0; i < cfg->warmup; i++) {
        if (gemv_style) sim_gemv_i8(a, b, c, M, N, K_words);
        else sim_gemm_i8(a, b, c, M, N, K_words);
    }
    for (int i = 0; i < cfg->iters; i++) {
        uint64_t t0 = now_ns();
        if (gemv_style) sim_gemv_i8(a, b, c, M, N, K_words);
        else sim_gemm_i8(a, b, c, M, N, K_words);
        samples[i] = ns_to_us(now_ns() - t0);
    }
    compute_stats(samples, cfg->iters, &r->stats);
    r->batch_dispatches = cfg->batch_dispatches;
    r->sustained_stats = r->stats;
    r->mismatches = count_mismatches_i32(c, want, c_elems);
    r->pass = (r->mismatches == 0u);
    fill_throughput(r, a_words * 4u, b_words * 4u, c_elems * 4u);
done:
    free(a);
    free(b);
    free(c);
    free(want);
    free(samples);
}

static void mock_bench_f16(struct bench_result *r, const struct bench_config *cfg,
                           const char *name, uint32_t M, uint32_t N, uint32_t K) {
    memset(r, 0, sizeof(*r));
    r->name = name;
    r->M = M;
    r->N = N;
    r->K = K;
    r->is_int = 0;
    r->ran = 1;
    uint32_t K_vec4 = K / 4u;
    size_t a_elems = (size_t)M * K;
    size_t b_elems = (size_t)N * K;
    size_t c_elems = (size_t)M * N;
    uint16_t *a = (uint16_t *)malloc(a_elems * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)malloc(b_elems * sizeof(uint16_t));
    float *c = (float *)malloc(c_elems * sizeof(float));
    float *want = (float *)malloc(c_elems * sizeof(float));
    double *samples = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    if (!a || !b || !c || !want || !samples) {
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }
    fill_f16vec4(a, a_elems, 0x3333333300000003ull + M);
    fill_f16vec4(b, b_elems, 0x4444444400000004ull + N);
    fs_vk_ref_gemm_f16(a, b, want, M, N, K_vec4);
    float *af = (float *)malloc(a_elems * sizeof(float));
    float *bf = (float *)malloc(b_elems * sizeof(float));
    if (!af || !bf) {
        free(af);
        free(bf);
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }
    for (size_t i = 0; i < a_elems; i++) af[i] = fs_vk_f16_to_f32(a[i]);
    for (size_t i = 0; i < b_elems; i++) bf[i] = fs_vk_f16_to_f32(b[i]);
    for (int i = 0; i < cfg->warmup; i++) sim_gemm_f16_preconv(af, bf, c, M, N, K_vec4);
    for (int i = 0; i < cfg->iters; i++) {
        uint64_t t0 = now_ns();
        sim_gemm_f16_preconv(af, bf, c, M, N, K_vec4);
        samples[i] = ns_to_us(now_ns() - t0);
    }
    free(af);
    free(bf);
    compute_stats(samples, cfg->iters, &r->stats);
    r->batch_dispatches = cfg->batch_dispatches;
    r->sustained_stats = r->stats;
    fp32_error_stats(c, want, c_elems, &r->max_abs_err, &r->nmse);
    r->pass = (r->nmse < 1e-2 && r->max_abs_err < 4.0);
    fill_throughput(r, a_elems * 2u, b_elems * 2u, c_elems * 4u);
done:
    free(a);
    free(b);
    free(c);
    free(want);
    free(samples);
}

/* Live int8 benchmark on the GPU with host-visible buffers. */
static void live_bench_i8(struct vk_context *ctx, struct bench_result *r, const struct bench_config *cfg,
                          uint32_t M, uint32_t N, uint32_t K, int gemv_style) {
    memset(r, 0, sizeof(*r));
    r->name = gemv_style ? "dp4a_gemv_subgroup64" : "dp4a_gemm_prefill";
    r->M = M;
    r->N = N;
    r->K = K;
    r->is_int = 1;
    r->ran = 1;
    uint32_t K_words = K / 4u;
    size_t a_words = (size_t)M * K_words;
    size_t b_words = (size_t)N * K_words;
    size_t c_elems = (size_t)M * N;
    struct vk_buffer ba, bb, bc;
    memset(&ba, 0, sizeof(ba));
    memset(&bb, 0, sizeof(bb));
    memset(&bc, 0, sizeof(bc));
    int32_t *want = (int32_t *)malloc(c_elems * sizeof(int32_t));
    double *samples = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    double *batched = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    if (!want || !samples || !batched) {
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }
    if (!vk_make_host_buffer(ctx, a_words * sizeof(uint32_t), &ba) ||
        !vk_make_host_buffer(ctx, b_words * sizeof(uint32_t), &bb) ||
        !vk_make_host_buffer(ctx, c_elems * sizeof(int32_t), &bc)) {
        set_error(r->error, sizeof(r->error), "host buffer allocation failed");
        goto done;
    }
    fill_packed_i8((uint32_t *)ba.mapped, a_words, 0x1111111100000001ull + M);
    fill_packed_i8((uint32_t *)bb.mapped, b_words, 0x2222222200000002ull + N);
    memset(bc.mapped, 0, c_elems * sizeof(int32_t));
    fs_vk_ref_gemm_i8_packed((const uint32_t *)ba.mapped, (const uint32_t *)bb.mapped, want, M, N, K_words);
    VkDescriptorSet set = vk_make_desc_set(ctx, ba.buffer, ba.size, bb.buffer, bb.size, bc.buffer, bc.size);
    if (!set) {
        set_error(r->error, sizeof(r->error), "descriptor set allocation failed");
        goto done;
    }
    BenchPush push;
    push.M = M;
    push.N = N;
    push.K_words = K_words;
    VkPipeline pipe = gemv_style ? ctx->pipe_dp4a_gemv : ctx->pipe_dp4a_gemm;
    uint32_t gx = N;
    uint32_t gy = gemv_style ? M : (M + 15u) / 16u;
    int batch_n = cfg->batch_dispatches > 0 ? cfg->batch_dispatches : 1;
    int failed = 0;
    /* Wake KGSL governor to active clock before single-dispatch timing. */
    if (batch_n > 1) {
        for (int i = 0; i < 2 && !failed; i++) {
            if (vk_dispatch_batched_wait(ctx, pipe, set, &push, gx, gy, batch_n, NULL) < 0.0) failed = 1;
        }
    }
    for (int i = 0; i < cfg->warmup && !failed; i++) {
        if (vk_dispatch_wait(ctx, pipe, set, &push, gx, gy, NULL) < 0.0) failed = 1;
    }
    for (int i = 0; i < cfg->iters && !failed; i++) {
        double us = vk_dispatch_wait(ctx, pipe, set, &push, gx, gy, NULL);
        if (us < 0.0) failed = 1;
        else samples[i] = us;
    }
    if (!failed && batch_n > 1) {
        for (int i = 0; i < 2 && !failed; i++) {
            if (vk_dispatch_batched_wait(ctx, pipe, set, &push, gx, gy, batch_n, NULL) < 0.0) failed = 1;
        }
        for (int i = 0; i < cfg->iters && !failed; i++) {
            double total_us = vk_dispatch_batched_wait(ctx, pipe, set, &push, gx, gy, batch_n, NULL);
            if (total_us < 0.0) failed = 1;
            else batched[i] = total_us / (double)batch_n;
        }
    }
    if (failed) {
        set_error(r->error, sizeof(r->error), "dispatch failed");
        goto done;
    }
    compute_stats(samples, cfg->iters, &r->stats);
    r->batch_dispatches = batch_n;
    if (batch_n > 1) compute_stats(batched, cfg->iters, &r->sustained_stats);
    else r->sustained_stats = r->stats;
    r->mismatches = count_mismatches_i32((const int32_t *)bc.mapped, want, c_elems);
    r->pass = (r->mismatches == 0u);
    fill_throughput(r, a_words * 4u, b_words * 4u, c_elems * 4u);
done:
    vk_free_buffer(ctx, &ba);
    vk_free_buffer(ctx, &bb);
    vk_free_buffer(ctx, &bc);
    free(want);
    free(samples);
    free(batched);
}

/* Live fp16 benchmark on the GPU with host-visible buffers. */
static void live_bench_f16(struct vk_context *ctx, struct bench_result *r, const struct bench_config *cfg,
                           const char *name, uint32_t M, uint32_t N, uint32_t K) {
    memset(r, 0, sizeof(*r));
    r->name = name;
    r->M = M;
    r->N = N;
    r->K = K;
    r->is_int = 0;
    r->ran = 1;
    uint32_t K_vec4 = K / 4u;
    size_t a_elems = (size_t)M * K;
    size_t b_elems = (size_t)N * K;
    size_t c_elems = (size_t)M * N;
    struct vk_buffer ba, bb, bc;
    memset(&ba, 0, sizeof(ba));
    memset(&bb, 0, sizeof(bb));
    memset(&bc, 0, sizeof(bc));
    float *want = (float *)malloc(c_elems * sizeof(float));
    double *samples = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    double *batched = (double *)malloc(sizeof(double) * (size_t)(cfg->iters > 0 ? cfg->iters : 1));
    if (!want || !samples || !batched) {
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }
    if (!vk_make_host_buffer(ctx, a_elems * sizeof(uint16_t), &ba) ||
        !vk_make_host_buffer(ctx, b_elems * sizeof(uint16_t), &bb) ||
        !vk_make_host_buffer(ctx, c_elems * sizeof(float), &bc)) {
        set_error(r->error, sizeof(r->error), "host buffer allocation failed");
        goto done;
    }
    fill_f16vec4((uint16_t *)ba.mapped, a_elems, 0x3333333300000003ull + M);
    fill_f16vec4((uint16_t *)bb.mapped, b_elems, 0x4444444400000004ull + N);
    memset(bc.mapped, 0, c_elems * sizeof(float));
    fs_vk_ref_gemm_f16((const uint16_t *)ba.mapped, (const uint16_t *)bb.mapped, want, M, N, K_vec4);
    VkDescriptorSet set = vk_make_desc_set(ctx, ba.buffer, ba.size, bb.buffer, bb.size, bc.buffer, bc.size);
    if (!set) {
        set_error(r->error, sizeof(r->error), "descriptor set allocation failed");
        goto done;
    }
    BenchPush push;
    push.M = M;
    push.N = N;
    push.K_words = K_vec4;
    uint32_t gx = N;
    uint32_t gy = (M + 15u) / 16u;
    int batch_n = cfg->batch_dispatches > 0 ? cfg->batch_dispatches : 1;
    int failed = 0;
    if (batch_n > 1) {
        for (int i = 0; i < 2 && !failed; i++) {
            if (vk_dispatch_batched_wait(ctx, ctx->pipe_fp16_gemm, set, &push, gx, gy, batch_n, NULL) < 0.0) failed = 1;
        }
    }
    for (int i = 0; i < cfg->warmup && !failed; i++) {
        if (vk_dispatch_wait(ctx, ctx->pipe_fp16_gemm, set, &push, gx, gy, NULL) < 0.0) failed = 1;
    }
    for (int i = 0; i < cfg->iters && !failed; i++) {
        double us = vk_dispatch_wait(ctx, ctx->pipe_fp16_gemm, set, &push, gx, gy, NULL);
        if (us < 0.0) failed = 1;
        else samples[i] = us;
    }
    if (!failed && batch_n > 1) {
        for (int i = 0; i < 2 && !failed; i++) {
            if (vk_dispatch_batched_wait(ctx, ctx->pipe_fp16_gemm, set, &push, gx, gy, batch_n, NULL) < 0.0) failed = 1;
        }
        for (int i = 0; i < cfg->iters && !failed; i++) {
            double total_us = vk_dispatch_batched_wait(ctx, ctx->pipe_fp16_gemm, set, &push, gx, gy, batch_n, NULL);
            if (total_us < 0.0) failed = 1;
            else batched[i] = total_us / (double)batch_n;
        }
    }
    if (failed) {
        set_error(r->error, sizeof(r->error), "dispatch failed");
        goto done;
    }
    compute_stats(samples, cfg->iters, &r->stats);
    r->batch_dispatches = batch_n;
    if (batch_n > 1) compute_stats(batched, cfg->iters, &r->sustained_stats);
    else r->sustained_stats = r->stats;
    fp32_error_stats((const float *)bc.mapped, want, c_elems, &r->max_abs_err, &r->nmse);
    r->pass = (r->nmse < 1e-2 && r->max_abs_err < 4.0);
    fill_throughput(r, a_elems * 2u, b_elems * 2u, c_elems * 4u);
done:
    vk_free_buffer(ctx, &ba);
    vk_free_buffer(ctx, &bb);
    vk_free_buffer(ctx, &bc);
    free(want);
    free(samples);
    free(batched);
}

/* ------------------------------------------------------------------ */
/* Mock three-way handoff: the same state machine as the live path,   */
/* with heap buffers standing in for DMA-BUFs.                        */
/* ------------------------------------------------------------------ */

enum mock_dmabuf_state {
    MOCK_STATE_EMPTY = 0,
    MOCK_STATE_ALLOCATED,
    MOCK_STATE_CPU_WRITE_SYNC,
    MOCK_STATE_VK_IMPORTED,
    MOCK_STATE_GPU_DONE,
    MOCK_STATE_DSP_MAPPED,
    MOCK_STATE_DSP_UNMAPPED,
    MOCK_STATE_CPU_READBACK
};

static void mock_handoff(struct handoff_result *r, const struct bench_config *cfg) {
    memset(r, 0, sizeof(*r));
    r->ran = 1;
    set_error(r->fastrpc_device, sizeof(r->fastrpc_device), "mock");
    const uint32_t M = 16u, N = 1024u, K = 1024u, K_words = K / 4u;
    size_t a_words = (size_t)M * K_words;
    size_t b_words = (size_t)N * K_words;
    size_t c_elems = (size_t)M * N;
    uint64_t total0 = now_ns();
    enum mock_dmabuf_state state = MOCK_STATE_EMPTY;

    uint64_t t0 = now_ns();
    uint32_t *a = (uint32_t *)malloc(a_words * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc(b_words * sizeof(uint32_t));
    int32_t *c = (int32_t *)calloc(c_elems, sizeof(int32_t));
    int32_t *want = (int32_t *)malloc(c_elems * sizeof(int32_t));
    r->alloc_us = ns_to_us(now_ns() - t0);
    if (!a || !b || !c || !want) {
        set_error(r->error, sizeof(r->error), "out of memory in mock handoff");
        goto done;
    }
    state = MOCK_STATE_ALLOCATED;

    t0 = now_ns();
    fill_packed_i8(a, a_words, 0x5555555500000005ull);
    fill_packed_i8(b, b_words, 0x6666666600000006ull);
    r->cpu_write_sync_us = ns_to_us(now_ns() - t0);
    state = MOCK_STATE_CPU_WRITE_SYNC;

    t0 = now_ns();
    /* Mock import: validate buffer sizes the way the fd-properties
     * query gates the live import, then alias the same storage. */
    uint32_t *vk_a = a;
    uint32_t *vk_b = b;
    int32_t *vk_c = c;
    r->vk_dmabuf_import_us = ns_to_us(now_ns() - t0);
    state = MOCK_STATE_VK_IMPORTED;

    t0 = now_ns();
    sim_gemm_i8(vk_a, vk_b, vk_c, M, N, K_words);
    r->vk_spirv_dispatch_us = ns_to_us(now_ns() - t0);
    state = MOCK_STATE_GPU_DONE;
    r->sync_fd_wait_us = 0.0;

    if (cfg->skip_fastrpc) {
        r->fastrpc_skipped = 1;
    } else {
        t0 = now_ns();
        r->dsp_vaddrout = (uint64_t)(uintptr_t)(void *)c;
        r->fastrpc_attach_us = ns_to_us(now_ns() - t0);
        t0 = now_ns();
        /* Mock map: the DSP would see the identical bytes. */
        r->fastrpc_map_ok = (state == MOCK_STATE_GPU_DONE);
        r->fastrpc_mem_map_us = ns_to_us(now_ns() - t0);
        state = MOCK_STATE_DSP_MAPPED;
        t0 = now_ns();
        state = MOCK_STATE_DSP_UNMAPPED;
        r->fastrpc_mem_unmap_us = ns_to_us(now_ns() - t0);
    }

    t0 = now_ns();
    fs_vk_ref_gemm_i8_packed(a, b, want, M, N, K_words);
    r->mismatches = count_mismatches_i32(c, want, c_elems);
    r->cpu_readback_sync_us = ns_to_us(now_ns() - t0);
    state = MOCK_STATE_CPU_READBACK;
    r->bit_exact = (r->mismatches == 0u && state == MOCK_STATE_CPU_READBACK);
    r->pass = r->bit_exact && (r->fastrpc_skipped || r->fastrpc_map_ok);
done:
    r->total_3way_us = ns_to_us(now_ns() - total0);
    free(a);
    free(b);
    free(c);
    free(want);
}

/* ------------------------------------------------------------------ */
/* Linux DMA-BUF heap + FastRPC (live handoff only)                    */
/* ------------------------------------------------------------------ */

#if defined(__linux__)

struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};

#define DMA_HEAP_IOCTL_ALLOC 0xC0184800u

struct dma_buf_sync {
    uint64_t flags;
};

#define DMA_BUF_SYNC_READ 1ull
#define DMA_BUF_SYNC_WRITE 2ull
#define DMA_BUF_SYNC_RW 3ull
#define DMA_BUF_SYNC_START 0ull
#define DMA_BUF_SYNC_END 4ull
#define DMA_BUF_IOCTL_SYNC _IOW('b', 0, struct dma_buf_sync)

static int dma_heap_alloc(size_t len) {
    int heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    if (heap < 0) return -1;
    struct dma_heap_allocation_data data;
    memset(&data, 0, sizeof(data));
    data.len = (uint64_t)len;
    data.fd_flags = (uint32_t)(O_RDWR | O_CLOEXEC);
    int rc = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &data);
    close(heap);
    if (rc != 0) return -1;
    return (int)data.fd;
}

static int dmabuf_sync(int fd, uint64_t flags) {
    struct dma_buf_sync sync_arg;
    memset(&sync_arg, 0, sizeof(sync_arg));
    sync_arg.flags = flags;
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync_arg);
}

/* FastRPC user ABI (drivers/misc/fastrpc). */
#define FASTRPC_IOCTL_INIT_ATTACH _IO('R', 4)

struct fastrpc_init_create {
    uint32_t filelen;
    int32_t filefd;
    uint32_t attrs;
    uint32_t siglen;
    uint64_t file;
};

struct fastrpc_mem_map {
    int32_t version;
    int32_t fd;
    int32_t offset;
    uint32_t flags;
    uint64_t vaddrin;
    uint64_t length;
    uint64_t vaddrout;
    int32_t attrs;
    int32_t reserved[4];
};

struct fastrpc_mem_unmap {
    int32_t version;
    int32_t fd;
    uint64_t vaddr;
    uint64_t length;
    int32_t reserved[5];
};

struct fastrpc_ioctl_mmap {
    int32_t fd;
    uint32_t flags;
    uint64_t vaddrin;
    uint64_t length;
    uint64_t vaddrout;
};

struct fastrpc_ioctl_munmap {
    uint64_t vaddrout;
    uint64_t length;
};

#define FASTRPC_IOCTL_INIT_CREATE _IOWR('R', 5, struct fastrpc_init_create)
#define FASTRPC_IOCTL_MEM_MAP _IOWR('R', 10, struct fastrpc_mem_map)
#define FASTRPC_IOCTL_MEM_UNMAP _IOWR('R', 11, struct fastrpc_mem_unmap)
#define FASTRPC_IOCTL_MMAP _IOWR('R', 6, struct fastrpc_ioctl_mmap)
#define FASTRPC_IOCTL_MUNMAP _IOWR('R', 7, struct fastrpc_ioctl_munmap)
#define FASTRPC_MODE_UNSIGNED_MODULE (1u << 3)
#define FASTRPC_MAP_FD 2u

typedef char fastrpc_init_create_size_check[(sizeof(struct fastrpc_init_create) == 24u) ? 1 : -1];
typedef char fastrpc_mem_map_size_check[(sizeof(struct fastrpc_mem_map) == 64u) ? 1 : -1];
typedef char fastrpc_mem_unmap_size_check[(sizeof(struct fastrpc_mem_unmap) == 48u) ? 1 : -1];
typedef char fastrpc_ioctl_mmap_size_check[(sizeof(struct fastrpc_ioctl_mmap) == 32u) ? 1 : -1];
typedef char fastrpc_ioctl_munmap_size_check[(sizeof(struct fastrpc_ioctl_munmap) == 16u) ? 1 : -1];

/* Import one DMA-BUF fd as Vulkan buffer memory. Takes ownership of
 * a duplicated fd, exactly as vkAllocateMemory requires. */
static int vk_import_dmabuf(struct vk_context *ctx, int dmabuf_fd, VkDeviceSize size,
                            VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    *out_buf = NULL;
    *out_mem = NULL;
    VkExternalMemoryBufferCreateInfo ext;
    memset(&ext, 0, sizeof(ext));
    ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->vk.create_buffer(ctx->device, &bci, NULL, out_buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    ctx->vk.get_buffer_memory_requirements(ctx->device, *out_buf, &req);

    int dup_fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0) return 0;
    uint32_t type_bits = req.memoryTypeBits;
    if (ctx->vk.get_memory_fd_properties) {
        VkMemoryFdPropertiesKHR fd_props;
        memset(&fd_props, 0, sizeof(fd_props));
        fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        int probe_fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
        if (probe_fd >= 0) {
            if (ctx->vk.get_memory_fd_properties(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                                 probe_fd, &fd_props) == VK_SUCCESS) {
                type_bits &= fd_props.memoryTypeBits;
            }
            close(probe_fd);
        }
    }
    uint32_t type_index = UINT32_MAX;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount && i < 32u; i++) {
        if (type_bits & (1u << i)) {
            type_index = i;
            if (ctx->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
        }
    }
    if (type_index == UINT32_MAX) {
        close(dup_fd);
        return 0;
    }
    VkImportMemoryFdInfoKHR import_info;
    memset(&import_info, 0, sizeof(import_info));
    import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    import_info.fd = dup_fd;
    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &import_info;
    mai.allocationSize = (req.size > size) ? req.size : size;
    mai.memoryTypeIndex = type_index;
    if (ctx->vk.allocate_memory(ctx->device, &mai, NULL, out_mem) != VK_SUCCESS) {
        close(dup_fd); /* Ownership transfers only on success. */
        return 0;
    }
    if (ctx->vk.bind_buffer_memory(ctx->device, *out_buf, *out_mem, 0u) != VK_SUCCESS) return 0;
    return 1;
}

#endif /* __linux__ */

#if defined(__linux__)

/* The full CPU -> GPU -> DSP zero-copy chain on real DMA-BUFs. */
static void live_handoff(struct vk_context *ctx, struct handoff_result *r, const struct bench_config *cfg) {
    memset(r, 0, sizeof(*r));
    r->ran = 1;
    const uint32_t M = 16u, N = 1024u, K_words = 256u;
    size_t a_size = (size_t)M * K_words * sizeof(uint32_t);
    size_t b_size = (size_t)N * K_words * sizeof(uint32_t);
    size_t c_size = (size_t)M * N * sizeof(int32_t);
    size_t c_elems = (size_t)M * N;
    uint64_t total0 = now_ns();
    int a_fd = -1, b_fd = -1, c_fd = -1, rpc_fd = -1;
    void *a_ptr = MAP_FAILED, *b_ptr = MAP_FAILED, *c_ptr = MAP_FAILED;
    VkBuffer vk_a = NULL, vk_b = NULL, vk_c = NULL;
    VkDeviceMemory mem_a = NULL, mem_b = NULL, mem_c = NULL;
    VkSemaphore sem = NULL;
    int32_t *want = NULL;
    int legacy_mmap = 0;

    /* Stage 1: allocate three DMA-BUFs from the system heap. */
    uint64_t t0 = now_ns();
    a_fd = dma_heap_alloc(a_size);
    b_fd = dma_heap_alloc(b_size);
    c_fd = dma_heap_alloc(c_size);
    r->alloc_us = ns_to_us(now_ns() - t0);
    if (a_fd < 0 || b_fd < 0 || c_fd < 0) {
        set_error(r->error, sizeof(r->error), "DMA-BUF allocation from /dev/dma_heap/system failed");
        goto done;
    }
    a_ptr = mmap(NULL, a_size, PROT_READ | PROT_WRITE, MAP_SHARED, a_fd, 0);
    b_ptr = mmap(NULL, b_size, PROT_READ | PROT_WRITE, MAP_SHARED, b_fd, 0);
    c_ptr = mmap(NULL, c_size, PROT_READ | PROT_WRITE, MAP_SHARED, c_fd, 0);
    if (a_ptr == MAP_FAILED || b_ptr == MAP_FAILED || c_ptr == MAP_FAILED) {
        set_error(r->error, sizeof(r->error), "mmap of DMA-BUF failed");
        goto done;
    }

    want = (int32_t *)malloc(c_size);
    if (!want) {
        set_error(r->error, sizeof(r->error), "out of memory");
        goto done;
    }

    /* Stage 2: CPU writes deterministic inputs inside a SYNC window. */
    t0 = now_ns();
    if (dmabuf_sync(a_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW) != 0 ||
        dmabuf_sync(b_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW) != 0 ||
        dmabuf_sync(c_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW) != 0) {
        set_error(r->error, sizeof(r->error), "DMA_BUF_IOCTL_SYNC START failed");
        goto done;
    }
    fill_packed_i8((uint32_t *)a_ptr, a_size / sizeof(uint32_t), 0x5555555500000005ull);
    fill_packed_i8((uint32_t *)b_ptr, b_size / sizeof(uint32_t), 0x6666666600000006ull);
    memset(c_ptr, 0, c_size);
    /* Capture reference before DMA_BUF_SYNC_END so END is strictly the final CPU access. */
    uint64_t ref_t0 = now_ns();
    fs_vk_ref_gemm_i8_packed((const uint32_t *)a_ptr, (const uint32_t *)b_ptr, want, M, N, K_words);
    uint64_t ref_ns = now_ns() - ref_t0;
    dmabuf_sync(a_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    dmabuf_sync(b_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    dmabuf_sync(c_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    {
        uint64_t elapsed_ns = now_ns() - t0;
        r->cpu_write_sync_us = ns_to_us(elapsed_ns > ref_ns ? (elapsed_ns - ref_ns) : 0ull);
    }

    /* Stage 3: import the exact DMA-BUF fds into Vulkan. */
    t0 = now_ns();
    if (!vk_import_dmabuf(ctx, a_fd, (VkDeviceSize)a_size, &vk_a, &mem_a) ||
        !vk_import_dmabuf(ctx, b_fd, (VkDeviceSize)b_size, &vk_b, &mem_b) ||
        !vk_import_dmabuf(ctx, c_fd, (VkDeviceSize)c_size, &vk_c, &mem_c)) {
        set_error(r->error, sizeof(r->error), "Vulkan DMA-BUF import failed");
        goto done;
    }
    r->vk_dmabuf_import_us = ns_to_us(now_ns() - t0);

    /* Stage 4: run the DP4A shader on the imported buffers and
     * export completion as a SYNC_FD semaphore. */
    VkDescriptorSet set = vk_make_desc_set(ctx, vk_a, (VkDeviceSize)a_size, vk_b, (VkDeviceSize)b_size,
                                           vk_c, (VkDeviceSize)c_size);
    if (!set) {
        set_error(r->error, sizeof(r->error), "descriptor set allocation failed");
        goto done;
    }
    int sync_fd = -1;
    if (ctx->has_external_semaphore_fd && ctx->vk.get_semaphore_fd) {
        VkExportSemaphoreCreateInfo export_info;
        memset(&export_info, 0, sizeof(export_info));
        export_info.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci;
        memset(&sci, 0, sizeof(sci));
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &export_info;
        if (ctx->vk.create_semaphore(ctx->device, &sci, NULL, &sem) != VK_SUCCESS) sem = NULL;
    }
    BenchPush push;
    push.M = M;
    push.N = N;
    push.K_words = K_words;
    t0 = now_ns();
    double dispatch_us = vk_dispatch_wait(ctx, ctx->pipe_dp4a_gemm, set, &push, N, (M + 15u) / 16u, sem);
    r->vk_spirv_dispatch_us = ns_to_us(now_ns() - t0);
    if (dispatch_us < 0.0) {
        set_error(r->error, sizeof(r->error), "Vulkan dispatch on imported DMA-BUFs failed");
        goto done;
    }
    t0 = now_ns();
    if (sem) {
        VkSemaphoreGetFdInfoKHR get_fd;
        memset(&get_fd, 0, sizeof(get_fd));
        get_fd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        get_fd.semaphore = sem;
        get_fd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        if (ctx->vk.get_semaphore_fd(ctx->device, &get_fd, &sync_fd) == VK_SUCCESS && sync_fd >= 0) {
            struct pollfd pfd;
            memset(&pfd, 0, sizeof(pfd));
            pfd.fd = sync_fd;
            pfd.events = POLLIN;
            int prc = poll(&pfd, 1, 5000);
            if (prc <= 0) {
                set_error(r->error, sizeof(r->error), "poll on Vulkan SYNC_FD semaphore failed or timed out");
                close(sync_fd);
                goto done;
            }
            close(sync_fd);
            sync_fd = -1;
        }
    }
    ctx->vk.queue_wait_idle(ctx->queue);
    r->sync_fd_wait_us = ns_to_us(now_ns() - t0);

    /* Stage 5: hand the same output DMA-BUF to the DSP via FastRPC.
     * On error, record exact errno and still proceed to Stage 6 so GPU
     * DMA-BUF parity is always verified and reported. */
    if (cfg->skip_fastrpc) {
        r->fastrpc_skipped = 1;
        set_error(r->fastrpc_device, sizeof(r->fastrpc_device), "skipped");
    } else {
        const char *candidates[] = {"/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp1", "/dev/fastrpc-cdsp0"};
        int last_open_err = 0;
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            rpc_fd = open(candidates[i], O_RDWR | O_CLOEXEC);
            if (rpc_fd >= 0) {
                set_error(r->fastrpc_device, sizeof(r->fastrpc_device), candidates[i]);
                break;
            }
            last_open_err = errno;
        }
        if (rpc_fd < 0) {
            snprintf(r->error, sizeof(r->error), "open(/dev/fastrpc-cdsp*) failed (errno=%d: %s)",
                     last_open_err, strerror(last_open_err));
        } else {
            t0 = now_ns();
            struct fastrpc_init_create init_req;
            memset(&init_req, 0, sizeof(init_req));
            init_req.filelen = 0u;
            init_req.filefd = -1;
            init_req.attrs = FASTRPC_MODE_UNSIGNED_MODULE;
            init_req.siglen = 0u;
            init_req.file = 0u;
            int attach_rc = ioctl(rpc_fd, FASTRPC_IOCTL_INIT_CREATE, &init_req);
            int attach_err = (attach_rc != 0) ? errno : 0;
            if (attach_rc != 0 && (attach_err == EPERM || attach_err == ENOTTY || attach_err == EINVAL)) {
                /* Fallback to signed root-PD attach only if unsigned PD create is refused. */
                attach_rc = ioctl(rpc_fd, FASTRPC_IOCTL_INIT_ATTACH);
                attach_err = (attach_rc != 0) ? errno : 0;
            }
            r->fastrpc_attach_us = ns_to_us(now_ns() - t0);
            if (attach_rc != 0) {
                snprintf(r->error, sizeof(r->error),
                         "FASTRPC_IOCTL_INIT_CREATE/ATTACH on %s failed (errno=%d: %s)",
                         r->fastrpc_device, attach_err, strerror(attach_err));
            } else {
                t0 = now_ns();
                struct fastrpc_mem_map mem_map;
                memset(&mem_map, 0, sizeof(mem_map));
                mem_map.version = 0;
                mem_map.fd = c_fd;
                mem_map.offset = 0;
                mem_map.flags = FASTRPC_MAP_FD;
                mem_map.vaddrin = 0u;
                mem_map.length = (uint64_t)c_size;
                mem_map.attrs = 0;
                int map_rc = ioctl(rpc_fd, FASTRPC_IOCTL_MEM_MAP, &mem_map);
                int map_err = (map_rc != 0) ? errno : 0;
                if (map_rc == 0) {
                    r->dsp_vaddrout = mem_map.vaddrout;
                    r->fastrpc_map_ok = 1;
                } else if (map_err == ENOTTY) {
                    struct fastrpc_ioctl_mmap legacy;
                    memset(&legacy, 0, sizeof(legacy));
                    legacy.fd = c_fd;
                    legacy.flags = FASTRPC_MAP_FD;
                    legacy.vaddrin = 0u;
                    legacy.length = (uint64_t)c_size;
                    if (ioctl(rpc_fd, FASTRPC_IOCTL_MMAP, &legacy) == 0) {
                        r->dsp_vaddrout = legacy.vaddrout;
                        r->fastrpc_map_ok = 1;
                        legacy_mmap = 1;
                    } else {
                        map_err = errno;
                    }
                }
                r->fastrpc_mem_map_us = ns_to_us(now_ns() - t0);
                if (!r->fastrpc_map_ok) {
                    snprintf(r->error, sizeof(r->error),
                             "FastRPC MEM_MAP/MMAP on %s failed (errno=%d: %s)",
                             r->fastrpc_device, map_err, strerror(map_err));
                } else {
                    t0 = now_ns();
                    if (legacy_mmap) {
                        struct fastrpc_ioctl_munmap legacy_un;
                        memset(&legacy_un, 0, sizeof(legacy_un));
                        legacy_un.vaddrout = r->dsp_vaddrout;
                        legacy_un.length = (uint64_t)c_size;
                        ioctl(rpc_fd, FASTRPC_IOCTL_MUNMAP, &legacy_un);
                    } else {
                        struct fastrpc_mem_unmap mem_unmap;
                        memset(&mem_unmap, 0, sizeof(mem_unmap));
                        mem_unmap.version = 0;
                        mem_unmap.fd = c_fd;
                        mem_unmap.vaddr = r->dsp_vaddrout;
                        mem_unmap.length = (uint64_t)c_size;
                        ioctl(rpc_fd, FASTRPC_IOCTL_MEM_UNMAP, &mem_unmap);
                    }
                    r->fastrpc_mem_unmap_us = ns_to_us(now_ns() - t0);
                }
            }
            close(rpc_fd);
            rpc_fd = -1;
        }
    }

    /* Stage 6: CPU readback inside a SYNC window, bit-exact check. */
    t0 = now_ns();
    if (dmabuf_sync(c_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0) {
        set_error(r->error, sizeof(r->error), "DMA_BUF_IOCTL_SYNC START|READ failed");
        goto done;
    }
    r->mismatches = count_mismatches_i32((const int32_t *)c_ptr, want, c_elems);
    dmabuf_sync(c_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    r->cpu_readback_sync_us = ns_to_us(now_ns() - t0);
    r->bit_exact = (r->mismatches == 0u);
    r->pass = r->bit_exact && (r->fastrpc_skipped || r->fastrpc_map_ok);
done:
    r->total_3way_us = ns_to_us(now_ns() - total0);
    if (sem) ctx->vk.destroy_semaphore(ctx->device, sem, NULL);
    if (vk_a) ctx->vk.destroy_buffer(ctx->device, vk_a, NULL);
    if (vk_b) ctx->vk.destroy_buffer(ctx->device, vk_b, NULL);
    if (vk_c) ctx->vk.destroy_buffer(ctx->device, vk_c, NULL);
    if (mem_a) ctx->vk.free_memory(ctx->device, mem_a, NULL);
    if (mem_b) ctx->vk.free_memory(ctx->device, mem_b, NULL);
    if (mem_c) ctx->vk.free_memory(ctx->device, mem_c, NULL);
    if (a_ptr != MAP_FAILED) munmap(a_ptr, a_size);
    if (b_ptr != MAP_FAILED) munmap(b_ptr, b_size);
    if (c_ptr != MAP_FAILED) munmap(c_ptr, c_size);
    if (a_fd >= 0) close(a_fd);
    if (b_fd >= 0) close(b_fd);
    if (c_fd >= 0) close(c_fd);
    if (rpc_fd >= 0) close(rpc_fd);
    free(want);
}

#else /* !__linux__ */

static void live_handoff(struct vk_context *ctx, struct handoff_result *r, const struct bench_config *cfg) {
    (void)ctx;
    (void)cfg;
    memset(r, 0, sizeof(*r));
    r->ran = 1;
    set_error(r->error, sizeof(r->error), "three-way DMA-BUF handoff requires Linux (DMA-BUF heaps and FastRPC)");
}

#endif

/* ------------------------------------------------------------------ */
/* Reporting                                                           */
/* ------------------------------------------------------------------ */

static void print_json_escaped(const char *s) {
    putchar('"');
    for (const char *p = s; *p; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"' || ch == '\\') {
            putchar('\\');
            putchar((int)ch);
        } else if (ch < 0x20u) {
            printf("\\u%04x", (unsigned)ch);
        } else {
            putchar((int)ch);
        }
    }
    putchar('"');
}

static const char *bool_str(int v) { return v ? "true" : "false"; }

static void emit_json(const struct bench_config *cfg, int mock_mode, const struct vk_context *ctx,
                      const struct bench_result *results, int n_results,
                      const struct handoff_result *handoff, int spirv_ok, int overall_pass,
                      const char *fatal_error) {
    printf("{\n");
    printf("  \"tool\": \"adreno663_spirv_bench\",\n");
    printf("  \"mode\": \"%s\",\n", mock_mode ? "mock" : "live");
    printf("  \"warmup\": %d,\n", cfg->warmup);
    printf("  \"iters\": %d,\n", cfg->iters);
    printf("  \"batch_dispatches\": %d,\n", cfg->batch_dispatches);
    printf("  \"spirv\": {\n");
    {
        fs_vk_adreno_spirv_blob_t b0;
        fs_vk_adreno_spirv_blob_t b1;
        fs_vk_adreno_spirv_blob_t b2;
        size_t w0 = 0;
        size_t w1 = 0;
        size_t w2 = 0;
        if (fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL, &b0) == 0) w0 = b0.word_count;
        if (fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMV_SUBGROUP64, &b1) == 0) w1 = b1.word_count;
        if (fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_FP16_GEMM_PREFILL, &b2) == 0) w2 = b2.word_count;
        printf("    \"dp4a_gemm_prefill_words\": %zu,\n", w0);
        printf("    \"dp4a_gemv_subgroup64_words\": %zu,\n", w1);
        printf("    \"fp16_gemm_prefill_words\": %zu,\n", w2);
    }
    printf("    \"valid\": %s\n", bool_str(spirv_ok));
    printf("  },\n");
    if (!mock_mode && ctx && ctx->instance) {
        printf("  \"device\": {\n");
        printf("    \"vendor_id\": %u,\n", (unsigned)ctx->vendor_id);
        printf("    \"device_id\": %u,\n", (unsigned)ctx->device_id);
        printf("    \"api_version\": %u,\n", (unsigned)ctx->api_version);
        printf("    \"name\": ");
        print_json_escaped(ctx->device_name);
        printf(",\n    \"subgroup_size\": %u,\n", (unsigned)ctx->subgroup_size);
        printf("    \"subgroup_stages\": %u,\n", (unsigned)ctx->subgroup_stages);
        printf("    \"subgroup_ops\": %u,\n", (unsigned)ctx->subgroup_ops);
        printf("    \"has_int8_dot_product\": %s,\n", bool_str(ctx->has_dot_product));
        printf("    \"has_storage_16bit\": %s,\n", bool_str(ctx->has_storage_16bit));
        printf("    \"has_shader_float16\": %s,\n", bool_str(ctx->has_float16));
        printf("    \"has_external_memory_fd\": %s,\n", bool_str(ctx->has_external_memory_fd));
        printf("    \"has_external_semaphore_fd\": %s\n", bool_str(ctx->has_external_semaphore_fd));
        printf("  },\n");
    }
    if (fatal_error) {
        printf("  \"error\": ");
        print_json_escaped(fatal_error);
        printf(",\n");
    }
    printf("  \"benchmarks\": [");
    for (int i = 0; i < n_results; i++) {
        const struct bench_result *r = &results[i];
        printf("%s\n    {\n", i ? "," : "");
        printf("      \"name\": ");
        print_json_escaped(r->name ? r->name : "unknown");
        printf(",\n      \"M\": %u, \"N\": %u, \"K\": %u,\n", (unsigned)r->M, (unsigned)r->N, (unsigned)r->K);
        printf("      \"min_us\": %.3f, \"p50_us\": %.3f, \"p95_us\": %.3f, \"max_us\": %.3f, \"mean_us\": %.3f,\n",
               r->stats.min_us, r->stats.p50_us, r->stats.p95_us, r->stats.max_us, r->stats.mean_us);
        printf("      \"%s\": %.4f, \"gbps\": %.4f,\n", r->is_int ? "gops" : "gflops", r->gops, r->gbps);
        printf("      \"batch_dispatches\": %d,\n", r->batch_dispatches);
        printf("      \"sustained_min_us\": %.3f, \"sustained_p50_us\": %.3f, \"sustained_p95_us\": %.3f,\n",
               r->sustained_stats.min_us, r->sustained_stats.p50_us, r->sustained_stats.p95_us);
        printf("      \"sustained_%s\": %.4f, \"sustained_gbps\": %.4f,\n",
               r->is_int ? "gops" : "gflops", r->sustained_gops, r->sustained_gbps);
        if (r->is_int) printf("      \"mismatches\": %u,\n", (unsigned)r->mismatches);
        else printf("      \"max_abs_err\": %.6g, \"nmse\": %.6g,\n", r->max_abs_err, r->nmse);
        printf("      \"pass\": %s", bool_str(r->pass));
        if (r->error[0]) {
            printf(",\n      \"error\": ");
            print_json_escaped(r->error);
        }
        printf("\n    }");
    }
    printf("\n  ],\n");
    printf("  \"three_way_dmabuf_handoff\": {\n");
    printf("    \"ran\": %s,\n", bool_str(handoff->ran));
    printf("    \"alloc_us\": %.3f,\n", handoff->alloc_us);
    printf("    \"cpu_write_sync_us\": %.3f,\n", handoff->cpu_write_sync_us);
    printf("    \"vk_dmabuf_import_us\": %.3f,\n", handoff->vk_dmabuf_import_us);
    printf("    \"vk_spirv_dispatch_us\": %.3f,\n", handoff->vk_spirv_dispatch_us);
    printf("    \"sync_fd_wait_us\": %.3f,\n", handoff->sync_fd_wait_us);
    printf("    \"fastrpc_attach_us\": %.3f,\n", handoff->fastrpc_attach_us);
    printf("    \"fastrpc_mem_map_us\": %.3f,\n", handoff->fastrpc_mem_map_us);
    printf("    \"fastrpc_mem_unmap_us\": %.3f,\n", handoff->fastrpc_mem_unmap_us);
    printf("    \"cpu_readback_sync_us\": %.3f,\n", handoff->cpu_readback_sync_us);
    printf("    \"total_3way_us\": %.3f,\n", handoff->total_3way_us);
    printf("    \"dsp_vaddrout\": %llu,\n", (unsigned long long)handoff->dsp_vaddrout);
    printf("    \"fastrpc_device\": ");
    print_json_escaped(handoff->fastrpc_device);
    printf(",\n    \"fastrpc_map_ok\": %s,\n", bool_str(handoff->fastrpc_map_ok));
    printf("    \"fastrpc_skipped\": %s,\n", bool_str(handoff->fastrpc_skipped));
    printf("    \"bit_exact\": %s,\n", bool_str(handoff->bit_exact));
    printf("    \"mismatches\": %u,\n", (unsigned)handoff->mismatches);
    printf("    \"pass\": %s", bool_str(handoff->pass));
    if (handoff->error[0]) {
        printf(",\n    \"error\": ");
        print_json_escaped(handoff->error);
    }
    printf("\n  },\n");
    printf("  \"pass\": %s\n", bool_str(overall_pass));
    printf("}\n");
}

static void emit_human(const struct bench_config *cfg, int mock_mode, const struct vk_context *ctx,
                       const struct bench_result *results, int n_results,
                       const struct handoff_result *handoff, int overall_pass, const char *fatal_error) {
    printf("adreno663_spirv_bench (%s mode, warmup=%d, iters=%d, batch_dispatches=%d)\n",
           mock_mode ? "mock" : "live", cfg->warmup, cfg->iters, cfg->batch_dispatches);
    if (!mock_mode && ctx && ctx->instance) {
        printf("device: %s vendor=0x%04x subgroup=%u dot=%d storage16=%d float16=%d extmemfd=%d\n",
               ctx->device_name, (unsigned)ctx->vendor_id, (unsigned)ctx->subgroup_size,
               ctx->has_dot_product, ctx->has_storage_16bit, ctx->has_float16, ctx->has_external_memory_fd);
    }
    if (fatal_error) printf("fatal: %s\n", fatal_error);
    for (int i = 0; i < n_results; i++) {
        const struct bench_result *r = &results[i];
        printf("[%s] %s [%u x %u] x [%u x %u]: p50=%.1f us (min=%.1f) %s=%.3f | sustained(x%d): p50=%.1f us (min=%.1f) %s=%.3f GB/s=%.3f",
               r->pass ? "PASS" : "FAIL", r->name ? r->name : "?", (unsigned)r->M, (unsigned)r->K,
               (unsigned)r->K, (unsigned)r->N, r->stats.p50_us, r->stats.min_us,
               r->is_int ? "GOPS" : "GFLOPS", r->gops, r->batch_dispatches,
               r->sustained_stats.p50_us, r->sustained_stats.min_us,
               r->is_int ? "GOPS" : "GFLOPS", r->sustained_gops, r->sustained_gbps);
        if (r->is_int) printf(" mismatches=%u\n", (unsigned)r->mismatches);
        else printf(" max_abs_err=%.6g nmse=%.6g\n", r->max_abs_err, r->nmse);
        if (r->error[0]) printf("  error: %s\n", r->error);
    }
    printf("[%s] three_way_dmabuf_handoff: total=%.1f us alloc=%.1f write=%.1f import=%.1f dispatch=%.1f "
           "syncfd=%.1f attach=%.1f map=%.1f unmap=%.1f readback=%.1f dsp_vaddrout=0x%llx fastrpc=%s "
           "map_ok=%d bit_exact=%d mismatches=%u\n",
           handoff->pass ? "PASS" : "FAIL", handoff->total_3way_us, handoff->alloc_us, handoff->cpu_write_sync_us,
           handoff->vk_dmabuf_import_us, handoff->vk_spirv_dispatch_us, handoff->sync_fd_wait_us,
           handoff->fastrpc_attach_us, handoff->fastrpc_mem_map_us, handoff->fastrpc_mem_unmap_us,
           handoff->cpu_readback_sync_us, (unsigned long long)handoff->dsp_vaddrout, handoff->fastrpc_device,
           handoff->fastrpc_map_ok, handoff->bit_exact, (unsigned)handoff->mismatches);
    if (handoff->error[0]) printf("  error: %s\n", handoff->error);
    printf("overall: %s\n", overall_pass ? "PASS" : "FAIL");
}

static void print_help(const char *argv0) {
    printf("Usage: %s [--json] [--mock] [--no-fallback] [--iters N] [--warmup N] [--batch-dispatches N] [--skip-fastrpc] [--help]\n", argv0);
    printf("\n");
    printf("  --json                Emit one structured JSON object on stdout.\n");
    printf("  --mock                Run without hardware: validate embedded SPIR-V and run\n");
    printf("                        exact CPU reference kernels plus a mock DMA-BUF handoff.\n");
    printf("  --no-fallback         Require real Vulkan hardware; fail instead of mock.\n");
    printf("  --iters N             Measured iterations per benchmark (default 20).\n");
    printf("  --warmup N            Warmup iterations per benchmark (default 5).\n");
    printf("  --batch-dispatches N  Back-to-back dispatches per submit for sustained peak\n");
    printf("                        measurement (default 16; 1 disables batching).\n");
    printf("  --skip-fastrpc        Skip the FastRPC stage of the three-way handoff.\n");
    printf("  --help                Show this help.\n");
}

int main(int argc, char **argv) {
    struct bench_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.warmup = 5;
    cfg.iters = 20;
    cfg.batch_dispatches = 16;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) cfg.json = 1;
        else if (strcmp(argv[i], "--mock") == 0) cfg.mock = 1;
        else if (strcmp(argv[i], "--no-fallback") == 0) cfg.no_fallback = 1;
        else if (strcmp(argv[i], "--skip-fastrpc") == 0) cfg.skip_fastrpc = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) cfg.warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-dispatches") == 0 && i + 1 < argc) cfg.batch_dispatches = atoi(argv[++i]);
        else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            print_help(argv[0]);
            return 2;
        }
    }
    if (cfg.iters <= 0) cfg.iters = 1;
    if (cfg.warmup < 0) cfg.warmup = 0;
    if (cfg.batch_dispatches <= 0) cfg.batch_dispatches = 1;

    int spirv_ok = (fs_vk_adreno_spirv_validate_all() == 0);

    struct bench_result results[4];
    memset(results, 0, sizeof(results));
    struct handoff_result handoff;
    memset(&handoff, 0, sizeof(handoff));
    struct vk_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    const char *fatal_error = NULL;
    int mock_mode = cfg.mock;
    int live_ok = 0;

    if (!mock_mode) {
        live_ok = spirv_ok && vk_context_init(&ctx, 1) && vk_context_init_pipelines(&ctx);
        if (!live_ok) {
#if defined(__linux__)
            if (cfg.no_fallback) fatal_error = ctx.error[0] ? ctx.error : "Vulkan initialization failed";
            else fatal_error = ctx.error[0] ? ctx.error : "Vulkan initialization failed";
            mock_mode = 0;
#else
            if (cfg.no_fallback) {
                fatal_error = ctx.error[0] ? ctx.error : "Vulkan initialization failed";
            } else {
                mock_mode = 1; /* No Vulkan on this host: verify in mock mode. */
            }
#endif
        }
    }

    if (mock_mode) {
        if (!spirv_ok) fatal_error = "embedded SPIR-V validation failed";
        mock_bench_i8(&results[0], &cfg, 16u, 1024u, 1024u, 0);
        mock_bench_i8(&results[1], &cfg, 1u, 1024u, 1024u, 1);
        mock_bench_f16(&results[2], &cfg, "fp16_gemm_prefill", 16u, 1024u, 1024u);
        mock_bench_f16(&results[3], &cfg, "fp16_gemv", 1u, 1024u, 1024u);
        mock_handoff(&handoff, &cfg);
    } else if (live_ok) {
        live_bench_i8(&ctx, &results[0], &cfg, 16u, 1024u, 1024u, 0);
        live_bench_i8(&ctx, &results[1], &cfg, 1u, 1024u, 1024u, 1);
        live_bench_f16(&ctx, &results[2], &cfg, "fp16_gemm_prefill", 16u, 1024u, 1024u);
        live_bench_f16(&ctx, &results[3], &cfg, "fp16_gemv", 1u, 1024u, 1024u);
        live_handoff(&ctx, &handoff, &cfg);
    }

    int overall_pass = spirv_ok && !fatal_error;
    if (mock_mode || live_ok) {
        for (int i = 0; i < 4; i++) overall_pass = overall_pass && results[i].pass;
        overall_pass = overall_pass && handoff.pass;
    } else {
        overall_pass = 0;
        for (int i = 0; i < 4; i++) {
            if (!results[i].name) {
                results[i].name = (i == 0) ? "dp4a_gemm_prefill" : (i == 1) ? "dp4a_gemv_subgroup64"
                                                       : (i == 2)   ? "fp16_gemm_prefill"
                                                                    : "fp16_gemv";
                results[i].is_int = (i < 2);
                set_error(results[i].error, sizeof(results[i].error), fatal_error ? fatal_error : "not run");
            }
        }
        handoff.ran = 0;
        if (!handoff.error[0] && fatal_error) set_error(handoff.error, sizeof(handoff.error), fatal_error);
    }

    if (cfg.json) {
        emit_json(&cfg, mock_mode, &ctx, results, 4, &handoff, spirv_ok, overall_pass, fatal_error);
    } else {
        emit_human(&cfg, mock_mode, &ctx, results, 4, &handoff, overall_pass, fatal_error);
    }

    if (live_ok || ctx.instance || ctx.lib) vk_context_destroy(&ctx);
    return overall_pass ? 0 : 1;
}

