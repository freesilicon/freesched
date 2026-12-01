/*
 * fs_android_ahb_nnapi - Stock-Android GPU<->NPU Async Pipeline
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room public Android NDK (API 29+) implementation of:
 *   1. Bit-identical 2-op FFN -> NHWC/OHWI 1x1 CONV_2D lowering + memfd weight packing.
 *   2. Pre-pinned AHardwareBuffer (USAGE_GPU_DATA_BUFFER = 0x1000000, DEVICE_ONLY)
 *      double-buffered ring with zero hot-loop allocations, locks, or DMA-BUF sync ioctls.
 *   3. Async sync_file GPU<->NPU handover orchestrator with Pinning != Synchronization
 *      fence-drain quarantine, graceful serial fallback, and runtime dlopen bindings
 *      for libandroid.so / libneuralnetworks.so on stock unrooted Android.
 */
#include "fs_android_ahb_nnapi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#elif defined(__APPLE__) || defined(__unix__)
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t kWeightAlignBytes = 16u;

size_t align_up_size(size_t val, size_t align) {
  if (align == 0u) return val;
  const size_t rem = val % align;
  if (rem == 0u) return val;
  const size_t add = align - rem;
  if (val > (std::numeric_limits<size_t>::max() - add)) return 0u;
  return val + add;
}

bool mul_size_overflow(size_t a, size_t b, size_t* out) {
  if (a == 0u || b == 0u) {
    *out = 0u;
    return false;
  }
  if (a > (std::numeric_limits<size_t>::max() / b)) {
    return true;
  }
  *out = a * b;
  return false;
}

bool add_size_overflow(size_t a, size_t b, size_t* out) {
  if (a > (std::numeric_limits<size_t>::max() - b)) {
    return true;
  }
  *out = a + b;
  return false;
}

int valid_activation(fs_ahb_nnapi_activation_t a) {
  return (a == FS_AHB_ACT_NONE || a == FS_AHB_ACT_RELU) ? 1 : 0;
}

int valid_ffn_spec(const fs_nnapi_ffn_conv1x1_spec_t* s) {
  if (!s) return 0;
  if (s->seq_len == 0u || s->d_in == 0u || s->d_mid == 0u || s->d_out == 0u) return 0;
  if (s->nhwc_h == 0u || s->nhwc_w == 0u) return 0;
  if (static_cast<uint64_t>(s->nhwc_h) * static_cast<uint64_t>(s->nhwc_w) !=
      static_cast<uint64_t>(s->seq_len)) {
    return 0;
  }
  if (!valid_activation(s->mid_activation) || !valid_activation(s->out_activation)) {
    return 0;
  }
  return 1;
}

/* Creates an anonymous read-writable fd containing [data, data + size) for NNAPI weights. */
int create_weight_memfd(const void* data, size_t size) {
  if (!data || size == 0u) return -1;
  int fd = -1;
#if defined(__linux__) || defined(__ANDROID__)
#if defined(SYS_memfd_create)
  fd = static_cast<int>(syscall(SYS_memfd_create, "fs_conv1x1_weights", MFD_CLOEXEC));
#endif
#endif
  if (fd < 0) {
#if defined(__APPLE__) || defined(__unix__)
    char tmpl[] = "/tmp/fs_conv1x1_w_XXXXXX";
    fd          = mkstemp(tmpl);
    if (fd >= 0) {
      (void)unlink(tmpl);
      const int flags = fcntl(fd, F_GETFD);
      if (flags >= 0) {
        (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
      }
    }
#endif
  }
  if (fd < 0) return -1;

  const uint8_t* ptr       = static_cast<const uint8_t*>(data);
  size_t         remaining = size;
  while (remaining > 0u) {
    const ssize_t n = write(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) continue;
      close(fd);
      return -1;
    }
    ptr += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }
  if (lseek(fd, 0, SEEK_SET) < 0) {
    close(fd);
    return -1;
  }
  return fd;
}

/* =========================================================================
 * Built-in Host / Stock-Android Runtime Ops
 * ========================================================================= */

#if defined(__ANDROID__)

/* Public Android NDK ABI constants (API 29/30+ headers, loaded via dlsym). */
struct fs_ahb_desc {
  uint32_t width;
  uint32_t height;
  uint32_t layers;
  uint32_t format;
  uint64_t usage;
  uint32_t stride;
  uint32_t rfu0;
  uint32_t rfu1;
};

struct fs_nn_operand_type {
  int32_t         type;
  uint32_t        dimensionCount;
  const uint32_t* dimensions;
  float           scale;
  int32_t         zeroPoint;
};

constexpr uint32_t kAhbFormatBlob           = 0x21u;
constexpr int32_t  kNnNoError               = 0;
constexpr int32_t  kNnInt32                 = 1;
constexpr int32_t  kNnTensorFloat32         = 3;
constexpr int32_t  kNnConv2d                = 3;
constexpr int32_t  kNnFusedNone             = 0;
constexpr int32_t  kNnFusedRelu             = 1;
constexpr int32_t  kNnPaddingValid          = 2;
constexpr int32_t  kNnPreferSustainedSpeed  = 2;
constexpr int32_t  kNnDeviceAccelerator     = 4;

struct AndroidNdkRuntime {
  void* libandroid = nullptr;
  void* libnnapi   = nullptr;

  /* libandroid.so */
  int (*ahb_allocate)(const fs_ahb_desc*, void**)                          = nullptr;
  void (*ahb_release)(void*)                                               = nullptr;
  int (*ahb_lock)(void*, uint64_t, int32_t, const void*, void**)           = nullptr;
  int (*ahb_unlock)(void*, int32_t*)                                       = nullptr;

  /* libneuralnetworks.so */
  int (*nn_get_device_count)(uint32_t*)                                    = nullptr;
  int (*nn_get_device)(uint32_t, void**)                                   = nullptr;
  int (*nn_device_get_name)(const void*, const char**)                     = nullptr;
  int (*nn_device_get_type)(const void*, int32_t*)                         = nullptr;
  int (*nn_mem_create_from_fd)(size_t, int, int, size_t, void**)           = nullptr;
  int (*nn_mem_create_from_ahb)(const void*, void**)                       = nullptr;
  void (*nn_mem_free)(void*)                                               = nullptr;
  int (*nn_model_create)(void**)                                           = nullptr;
  void (*nn_model_free)(void*)                                             = nullptr;
  int (*nn_model_add_operand)(void*, const fs_nn_operand_type*)            = nullptr;
  int (*nn_model_set_val)(void*, int32_t, const void*, size_t)             = nullptr;
  int (*nn_model_set_val_mem)(void*, int32_t, const void*, size_t, size_t) = nullptr;
  int (*nn_model_add_op)(void*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*) =
      nullptr;
  int (*nn_model_id_io)(void*, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
  int (*nn_model_finish)(void*)                                            = nullptr;
  int (*nn_comp_create_for_devs)(void*, const void* const*, uint32_t, void**) = nullptr;
  int (*nn_comp_create)(void*, void**)                                     = nullptr;
  int (*nn_comp_set_pref)(void*, int32_t)                                  = nullptr;
  int (*nn_comp_finish)(void*)                                             = nullptr;
  void (*nn_comp_free)(void*)                                              = nullptr;
  int (*nn_exec_create)(void*, void**)                                     = nullptr;
  void (*nn_exec_free)(void*)                                              = nullptr;
  int (*nn_exec_set_in_mem)(void*, int32_t, const fs_nn_operand_type*, const void*, size_t,
                            size_t)                                        = nullptr;
  int (*nn_exec_set_out_mem)(void*, int32_t, const fs_nn_operand_type*, const void*, size_t,
                             size_t)                                       = nullptr;
  int (*nn_exec_compute)(void*)                                            = nullptr;
  int (*nn_exec_start_with_deps)(void*, const void* const*, uint32_t, uint64_t, void**) = nullptr;
  int (*nn_event_create_from_sync_fd)(int, void**)                         = nullptr;
  int (*nn_event_get_sync_fd)(const void*, int*)                           = nullptr;
  int (*nn_event_wait)(void*)                                              = nullptr;
  void (*nn_event_free)(void*)                                             = nullptr;

  void* accel_device = nullptr;
  char  accel_name[FS_AHB_ACCEL_NAME_CAP]{};
  int   initialized = 0;

  void init_once() {
    if (initialized) return;
    initialized   = 1;
    accel_name[0] = '\0';

    libandroid = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (libandroid) {
      ahb_allocate =
          reinterpret_cast<decltype(ahb_allocate)>(dlsym(libandroid, "AHardwareBuffer_allocate"));
      ahb_release =
          reinterpret_cast<decltype(ahb_release)>(dlsym(libandroid, "AHardwareBuffer_release"));
      ahb_lock = reinterpret_cast<decltype(ahb_lock)>(dlsym(libandroid, "AHardwareBuffer_lock"));
      ahb_unlock =
          reinterpret_cast<decltype(ahb_unlock)>(dlsym(libandroid, "AHardwareBuffer_unlock"));
    }

    libnnapi = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (libnnapi) {
      nn_get_device_count = reinterpret_cast<decltype(nn_get_device_count)>(
          dlsym(libnnapi, "ANeuralNetworks_getDeviceCount"));
      nn_get_device =
          reinterpret_cast<decltype(nn_get_device)>(dlsym(libnnapi, "ANeuralNetworks_getDevice"));
      nn_device_get_name = reinterpret_cast<decltype(nn_device_get_name)>(
          dlsym(libnnapi, "ANeuralNetworksDevice_getName"));
      nn_device_get_type = reinterpret_cast<decltype(nn_device_get_type)>(
          dlsym(libnnapi, "ANeuralNetworksDevice_getType"));
      nn_mem_create_from_fd = reinterpret_cast<decltype(nn_mem_create_from_fd)>(
          dlsym(libnnapi, "ANeuralNetworksMemory_createFromFd"));
      nn_mem_create_from_ahb = reinterpret_cast<decltype(nn_mem_create_from_ahb)>(
          dlsym(libnnapi, "ANeuralNetworksMemory_createFromAHardwareBuffer"));
      nn_mem_free =
          reinterpret_cast<decltype(nn_mem_free)>(dlsym(libnnapi, "ANeuralNetworksMemory_free"));
      nn_model_create = reinterpret_cast<decltype(nn_model_create)>(
          dlsym(libnnapi, "ANeuralNetworksModel_create"));
      nn_model_free =
          reinterpret_cast<decltype(nn_model_free)>(dlsym(libnnapi, "ANeuralNetworksModel_free"));
      nn_model_add_operand = reinterpret_cast<decltype(nn_model_add_operand)>(
          dlsym(libnnapi, "ANeuralNetworksModel_addOperand"));
      nn_model_set_val = reinterpret_cast<decltype(nn_model_set_val)>(
          dlsym(libnnapi, "ANeuralNetworksModel_setOperandValue"));
      nn_model_set_val_mem = reinterpret_cast<decltype(nn_model_set_val_mem)>(
          dlsym(libnnapi, "ANeuralNetworksModel_setOperandValueFromMemory"));
      nn_model_add_op = reinterpret_cast<decltype(nn_model_add_op)>(
          dlsym(libnnapi, "ANeuralNetworksModel_addOperation"));
      nn_model_id_io = reinterpret_cast<decltype(nn_model_id_io)>(
          dlsym(libnnapi, "ANeuralNetworksModel_identifyInputsAndOutputs"));
      nn_model_finish = reinterpret_cast<decltype(nn_model_finish)>(
          dlsym(libnnapi, "ANeuralNetworksModel_finish"));
      nn_comp_create_for_devs = reinterpret_cast<decltype(nn_comp_create_for_devs)>(
          dlsym(libnnapi, "ANeuralNetworksCompilation_createForDevices"));
      nn_comp_create = reinterpret_cast<decltype(nn_comp_create)>(
          dlsym(libnnapi, "ANeuralNetworksCompilation_create"));
      nn_comp_set_pref = reinterpret_cast<decltype(nn_comp_set_pref)>(
          dlsym(libnnapi, "ANeuralNetworksCompilation_setPreference"));
      nn_comp_finish = reinterpret_cast<decltype(nn_comp_finish)>(
          dlsym(libnnapi, "ANeuralNetworksCompilation_finish"));
      nn_comp_free = reinterpret_cast<decltype(nn_comp_free)>(
          dlsym(libnnapi, "ANeuralNetworksCompilation_free"));
      nn_exec_create = reinterpret_cast<decltype(nn_exec_create)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_create"));
      nn_exec_free = reinterpret_cast<decltype(nn_exec_free)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_free"));
      nn_exec_set_in_mem = reinterpret_cast<decltype(nn_exec_set_in_mem)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_setInputFromMemory"));
      nn_exec_set_out_mem = reinterpret_cast<decltype(nn_exec_set_out_mem)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_setOutputFromMemory"));
      nn_exec_compute = reinterpret_cast<decltype(nn_exec_compute)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_compute"));
      nn_exec_start_with_deps = reinterpret_cast<decltype(nn_exec_start_with_deps)>(
          dlsym(libnnapi, "ANeuralNetworksExecution_startComputeWithDependencies"));
      nn_event_create_from_sync_fd = reinterpret_cast<decltype(nn_event_create_from_sync_fd)>(
          dlsym(libnnapi, "ANeuralNetworksEvent_createFromSyncFenceFd"));
      nn_event_get_sync_fd = reinterpret_cast<decltype(nn_event_get_sync_fd)>(
          dlsym(libnnapi, "ANeuralNetworksEvent_getSyncFenceFd"));
      nn_event_wait =
          reinterpret_cast<decltype(nn_event_wait)>(dlsym(libnnapi, "ANeuralNetworksEvent_wait"));
      nn_event_free =
          reinterpret_cast<decltype(nn_event_free)>(dlsym(libnnapi, "ANeuralNetworksEvent_free"));

      if (nn_get_device_count && nn_get_device && nn_device_get_type && nn_device_get_name) {
        uint32_t count = 0u;
        if (nn_get_device_count(&count) == kNnNoError) {
          for (uint32_t i = 0u; i < count; ++i) {
            void* dev = nullptr;
            if (nn_get_device(i, &dev) == kNnNoError && dev) {
              int32_t dtype = 0;
              if (nn_device_get_type(dev, &dtype) == kNnNoError && dtype == kNnDeviceAccelerator) {
                accel_device    = dev;
                const char* nm  = nullptr;
                if (nn_device_get_name(dev, &nm) == kNnNoError && nm) {
                  std::snprintf(accel_name, sizeof(accel_name), "%s", nm);
                } else {
                  std::snprintf(accel_name, sizeof(accel_name), "nnapi-accelerator");
                }
                break;
              }
            }
          }
        }
      }
    }
  }
};

AndroidNdkRuntime& android_ndk_rt() {
  static AndroidNdkRuntime rt;
  static std::mutex        rt_mu;
  std::lock_guard<std::mutex> lock(rt_mu);
  rt.init_once();
  return rt;
}

struct AndroidCompiledConv1x1 {
  void* model       = nullptr;
  void* compilation = nullptr;
  void* weight_mem  = nullptr;
  size_t in_bytes   = 0u;
  size_t out_bytes  = 0u;
};

struct AndroidExecEvent {
  void* execution = nullptr;
  void* in_mem    = nullptr;
  void* out_mem   = nullptr;
  void* dep_event = nullptr;
  void* out_event = nullptr;
};

fs_status_t android_probe_npu(void* /*ud*/,
                              int*   out_has_npu,
                              int*   out_supports_sync_fd,
                              char*  out_accel_name,
                              size_t accel_name_cap) {
  AndroidNdkRuntime& rt = android_ndk_rt();
  const int has_npu     = (rt.accel_device != nullptr) ? 1 : 0;
  const int has_sync_fd = (has_npu && rt.nn_exec_start_with_deps &&
                           rt.nn_event_create_from_sync_fd && rt.nn_event_get_sync_fd &&
                           rt.nn_mem_create_from_ahb && rt.ahb_allocate)
                              ? 1
                              : 0;
  if (out_has_npu) *out_has_npu = has_npu;
  if (out_supports_sync_fd) *out_supports_sync_fd = has_sync_fd;
  if (out_accel_name && accel_name_cap > 0u) {
    std::snprintf(out_accel_name, accel_name_cap, "%s",
                  has_npu ? rt.accel_name : "cpu-serial-fallback");
  }
  return FS_OK;
}

fs_status_t android_ahb_alloc(void* /*ud*/, size_t bytes, uint64_t usage_flags, void** out_ahb) {
  if (!out_ahb || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return FS_ERR_INVALID_ARG;
  }
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!rt.ahb_allocate) return FS_ERR_UNSUPPORTED;
  fs_ahb_desc desc;
  std::memset(&desc, 0, sizeof(desc));
  desc.width  = static_cast<uint32_t>(bytes);
  desc.height = 1u;
  desc.layers = 1u;
  desc.format = kAhbFormatBlob;
  desc.usage  = usage_flags;
  void* ahb   = nullptr;
  if (rt.ahb_allocate(&desc, &ahb) != 0 || !ahb) {
    return FS_ERR_NO_MEMORY;
  }
  *out_ahb = ahb;
  return FS_OK;
}

void android_ahb_release(void* /*ud*/, void* ahb) {
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (ahb && rt.ahb_release) {
    rt.ahb_release(ahb);
  }
}

fs_status_t android_ahb_lock(void* /*ud*/, void* ahb, uint64_t usage_flags, void** out_ptr) {
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!ahb || !out_ptr || !rt.ahb_lock) return FS_ERR_UNSUPPORTED;
  return (rt.ahb_lock(ahb, usage_flags, -1, nullptr, out_ptr) == 0) ? FS_OK : FS_ERR_IO;
}

fs_status_t android_ahb_unlock(void* /*ud*/, void* ahb) {
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!ahb || !rt.ahb_unlock) return FS_ERR_UNSUPPORTED;
  return (rt.ahb_unlock(ahb, nullptr) == 0) ? FS_OK : FS_ERR_IO;
}

fs_status_t android_compile_conv1x1(void*                              /*ud*/,
                                    const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                    const fs_nnapi_conv1x1_packed_t*   packed,
                                    int                                use_npu_accelerator,
                                    void**                             out_compiled) {
  if (!spec || !packed || !out_compiled) return FS_ERR_INVALID_ARG;
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!rt.nn_model_create || !rt.nn_model_add_operand || !rt.nn_model_set_val ||
      !rt.nn_model_set_val_mem || !rt.nn_model_add_op || !rt.nn_model_id_io ||
      !rt.nn_model_finish || !rt.nn_comp_finish || !rt.nn_mem_create_from_fd) {
    return FS_ERR_UNSUPPORTED;
  }
  if (packed->weight_memfd < 0) return FS_ERR_INVALID_ARG;

  auto* c = new (std::nothrow) AndroidCompiledConv1x1();
  if (!c) return FS_ERR_NO_MEMORY;
  c->in_bytes  = static_cast<size_t>(spec->seq_len) * static_cast<size_t>(spec->d_in) * sizeof(float);
  c->out_bytes = static_cast<size_t>(spec->seq_len) * static_cast<size_t>(spec->d_out) * sizeof(float);

  auto cleanup_fail = [&](fs_status_t err) -> fs_status_t {
    if (c->compilation && rt.nn_comp_free) rt.nn_comp_free(c->compilation);
    if (c->model && rt.nn_model_free) rt.nn_model_free(c->model);
    if (c->weight_mem && rt.nn_mem_free) rt.nn_mem_free(c->weight_mem);
    delete c;
    return err;
  };

  if (rt.nn_mem_create_from_fd(packed->total_bytes, PROT_READ, packed->weight_memfd, 0u,
                               &c->weight_mem) != kNnNoError) {
    return cleanup_fail(FS_ERR_IO);
  }
  if (rt.nn_model_create(&c->model) != kNnNoError) {
    return cleanup_fail(FS_ERR_NO_MEMORY);
  }

  /* Operands:
   * 0: input  [1, H, W, d_in]
   * 1: W1     [d_mid, 1, 1, d_in]   (OHWI, from weight_mem)
   * 2: b1     [d_mid]               (from weight_mem)
   * 3: pad    INT32 (VALID)
   * 4: stride INT32 (1)
   * 5: act1   INT32 (mid_activation)
   * 6: mid    [1, H, W, d_mid]
   * 7: W2     [d_out, 1, 1, d_mid]  (OHWI, from weight_mem)
   * 8: b2     [d_out]               (from weight_mem)
   * 9: act2   INT32 (out_activation)
   * 10: out   [1, H, W, d_out]
   */
  const uint32_t d_in_dims[4]  = {1u, spec->nhwc_h, spec->nhwc_w, spec->d_in};
  const uint32_t w1_dims[4]    = {spec->d_mid, 1u, 1u, spec->d_in};
  const uint32_t b1_dims[1]    = {spec->d_mid};
  const uint32_t mid_dims[4]   = {1u, spec->nhwc_h, spec->nhwc_w, spec->d_mid};
  const uint32_t w2_dims[4]    = {spec->d_out, 1u, 1u, spec->d_mid};
  const uint32_t b2_dims[1]    = {spec->d_out};
  const uint32_t d_out_dims[4] = {1u, spec->nhwc_h, spec->nhwc_w, spec->d_out};

  const fs_nn_operand_type scalar_i32 = {kNnInt32, 0u, nullptr, 0.0f, 0};
  const fs_nn_operand_type ops_desc[11] = {
      {kNnTensorFloat32, 4u, d_in_dims, 0.0f, 0},
      {kNnTensorFloat32, 4u, w1_dims, 0.0f, 0},
      {kNnTensorFloat32, 1u, b1_dims, 0.0f, 0},
      scalar_i32,
      scalar_i32,
      scalar_i32,
      {kNnTensorFloat32, 4u, mid_dims, 0.0f, 0},
      {kNnTensorFloat32, 4u, w2_dims, 0.0f, 0},
      {kNnTensorFloat32, 1u, b2_dims, 0.0f, 0},
      scalar_i32,
      {kNnTensorFloat32, 4u, d_out_dims, 0.0f, 0},
  };
  for (int i = 0; i < 11; ++i) {
    if (rt.nn_model_add_operand(c->model, &ops_desc[i]) != kNnNoError) {
      return cleanup_fail(FS_ERR_INVALID_ARG);
    }
  }

  const int32_t pad_valid = kNnPaddingValid;
  const int32_t stride_1  = 1;
  const int32_t act1      = (spec->mid_activation == FS_AHB_ACT_RELU) ? kNnFusedRelu : kNnFusedNone;
  const int32_t act2      = (spec->out_activation == FS_AHB_ACT_RELU) ? kNnFusedRelu : kNnFusedNone;

  if (rt.nn_model_set_val_mem(c->model, 1, c->weight_mem, packed->w1_offset_bytes,
                              packed->w1_size_bytes) != kNnNoError ||
      rt.nn_model_set_val_mem(c->model, 2, c->weight_mem, packed->b1_offset_bytes,
                              packed->b1_size_bytes) != kNnNoError ||
      rt.nn_model_set_val(c->model, 3, &pad_valid, sizeof(pad_valid)) != kNnNoError ||
      rt.nn_model_set_val(c->model, 4, &stride_1, sizeof(stride_1)) != kNnNoError ||
      rt.nn_model_set_val(c->model, 5, &act1, sizeof(act1)) != kNnNoError ||
      rt.nn_model_set_val_mem(c->model, 7, c->weight_mem, packed->w2_offset_bytes,
                              packed->w2_size_bytes) != kNnNoError ||
      rt.nn_model_set_val_mem(c->model, 8, c->weight_mem, packed->b2_offset_bytes,
                              packed->b2_size_bytes) != kNnNoError ||
      rt.nn_model_set_val(c->model, 9, &act2, sizeof(act2)) != kNnNoError) {
    return cleanup_fail(FS_ERR_IO);
  }

  const uint32_t conv1_in[7]  = {0u, 1u, 2u, 3u, 4u, 4u, 5u};
  const uint32_t conv1_out[1] = {6u};
  const uint32_t conv2_in[7]  = {6u, 7u, 8u, 3u, 4u, 4u, 9u};
  const uint32_t conv2_out[1] = {10u};
  const uint32_t model_in[1]  = {0u};
  const uint32_t model_out[1] = {10u};

  if (rt.nn_model_add_op(c->model, kNnConv2d, 7u, conv1_in, 1u, conv1_out) != kNnNoError ||
      rt.nn_model_add_op(c->model, kNnConv2d, 7u, conv2_in, 1u, conv2_out) != kNnNoError ||
      rt.nn_model_id_io(c->model, 1u, model_in, 1u, model_out) != kNnNoError ||
      rt.nn_model_finish(c->model) != kNnNoError) {
    return cleanup_fail(FS_ERR_INVALID_ARG);
  }

  int cr = -1;
  if (use_npu_accelerator && rt.accel_device && rt.nn_comp_create_for_devs) {
    const void* devs[1] = {rt.accel_device};
    cr                  = rt.nn_comp_create_for_devs(c->model, devs, 1u, &c->compilation);
  } else if (rt.nn_comp_create) {
    cr = rt.nn_comp_create(c->model, &c->compilation);
  }
  if (cr != kNnNoError || !c->compilation) {
    return cleanup_fail(FS_ERR_UNSUPPORTED);
  }
  if (rt.nn_comp_set_pref) {
    (void)rt.nn_comp_set_pref(c->compilation, kNnPreferSustainedSpeed);
  }
  if (rt.nn_comp_finish(c->compilation) != kNnNoError) {
    return cleanup_fail(FS_ERR_UNSUPPORTED);
  }

  *out_compiled = c;
  return FS_OK;
}

void android_free_compiled(void* /*ud*/, void* compiled) {
  auto* c = static_cast<AndroidCompiledConv1x1*>(compiled);
  if (!c) return;
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (c->compilation && rt.nn_comp_free) rt.nn_comp_free(c->compilation);
  if (c->model && rt.nn_model_free) rt.nn_model_free(c->model);
  if (c->weight_mem && rt.nn_mem_free) rt.nn_mem_free(c->weight_mem);
  delete c;
}

void android_free_event(void* /*ud*/, void* event_handle) {
  auto* ev = static_cast<AndroidExecEvent*>(event_handle);
  if (!ev) return;
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (ev->out_event && rt.nn_event_free) rt.nn_event_free(ev->out_event);
  if (ev->dep_event && rt.nn_event_free) rt.nn_event_free(ev->dep_event);
  if (ev->execution && rt.nn_exec_free) rt.nn_exec_free(ev->execution);
  if (ev->out_mem && rt.nn_mem_free) rt.nn_mem_free(ev->out_mem);
  if (ev->in_mem && rt.nn_mem_free) rt.nn_mem_free(ev->in_mem);
  delete ev;
}

fs_status_t android_start_compute_with_deps(void*  /*ud*/,
                                            void*  compiled,
                                            void*  in_ahb,
                                            void*  out_ahb,
                                            int    wait_sync_fd,
                                            int    async_mode,
                                            int*   out_done_sync_fd,
                                            void** out_event_handle) {
  auto* c = static_cast<AndroidCompiledConv1x1*>(compiled);
  if (!c || !in_ahb || !out_ahb || !out_done_sync_fd || !out_event_handle) {
    return FS_ERR_INVALID_ARG;
  }
  *out_done_sync_fd = -1;
  *out_event_handle = nullptr;

  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!rt.nn_exec_create || !rt.nn_mem_create_from_ahb || !rt.nn_exec_set_in_mem ||
      !rt.nn_exec_set_out_mem) {
    return FS_ERR_UNSUPPORTED;
  }

  auto* ev = new (std::nothrow) AndroidExecEvent();
  if (!ev) return FS_ERR_NO_MEMORY;

  if (rt.nn_mem_create_from_ahb(in_ahb, &ev->in_mem) != kNnNoError ||
      rt.nn_mem_create_from_ahb(out_ahb, &ev->out_mem) != kNnNoError ||
      rt.nn_exec_create(c->compilation, &ev->execution) != kNnNoError ||
      rt.nn_exec_set_in_mem(ev->execution, 0, nullptr, ev->in_mem, 0u, c->in_bytes) != kNnNoError ||
      rt.nn_exec_set_out_mem(ev->execution, 0, nullptr, ev->out_mem, 0u, c->out_bytes) !=
          kNnNoError) {
    android_free_event(nullptr, ev);
    return FS_ERR_IO;
  }

  if (async_mode && rt.nn_exec_start_with_deps && rt.nn_event_create_from_sync_fd &&
      rt.nn_event_get_sync_fd) {
    const void* deps[1]   = {nullptr};
    uint32_t    dep_count = 0u;
    if (wait_sync_fd >= 0) {
      if (rt.nn_event_create_from_sync_fd(wait_sync_fd, &ev->dep_event) != kNnNoError) {
        android_free_event(nullptr, ev);
        return FS_ERR_IO;
      }
      deps[0]   = ev->dep_event;
      dep_count = 1u;
    }
    if (rt.nn_exec_start_with_deps(ev->execution, dep_count > 0u ? deps : nullptr, dep_count, 0u,
                                   &ev->out_event) != kNnNoError) {
      android_free_event(nullptr, ev);
      return FS_ERR_IO;
    }
    int done_fd = -1;
    if (ev->out_event && rt.nn_event_get_sync_fd(ev->out_event, &done_fd) == kNnNoError &&
        done_fd >= 0) {
      *out_done_sync_fd = done_fd;
    }
    *out_event_handle = ev;
    return FS_OK;
  }

  /* Serial fallback: wait on wait_sync_fd if present, then synchronous compute. */
  if (wait_sync_fd >= 0) {
    struct pollfd pfd;
    pfd.fd      = wait_sync_fd;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    int prc     = 0;
    do {
      prc = poll(&pfd, 1, 5000);
    } while (prc < 0 && errno == EINTR);
    if (prc <= 0) {
      android_free_event(nullptr, ev);
      return (prc == 0) ? FS_ERR_TIMEOUT : FS_ERR_IO;
    }
  }
  if (!rt.nn_exec_compute || rt.nn_exec_compute(ev->execution) != kNnNoError) {
    android_free_event(nullptr, ev);
    return FS_ERR_IO;
  }
  android_free_event(nullptr, ev);
  return FS_OK;
}

fs_status_t android_wait_event(void* /*ud*/, void* event_handle, uint32_t /*timeout_ms*/) {
  auto* ev = static_cast<AndroidExecEvent*>(event_handle);
  if (!ev || !ev->out_event) return FS_OK;
  AndroidNdkRuntime& rt = android_ndk_rt();
  if (!rt.nn_event_wait) return FS_OK;
  return (rt.nn_event_wait(ev->out_event) == kNnNoError) ? FS_OK : FS_ERR_IO;
}

#else /* !__ANDROID__ */

/* Built-in clean-room host serial fallback ops (used when ops_or_null == NULL on non-Android). */
struct HostAhbBuffer {
  std::vector<uint8_t> bytes;
  uint64_t             usage = 0u;
};

struct HostCompiledConv1x1 {
  fs_nnapi_ffn_conv1x1_spec_t spec;
  fs_nnapi_conv1x1_packed_t   packed_copy;
};

fs_status_t host_probe_npu(void* /*ud*/,
                           int*   out_has_npu,
                           int*   out_supports_sync_fd,
                           char*  out_accel_name,
                           size_t accel_name_cap) {
  if (out_has_npu) *out_has_npu = 0;
  if (out_supports_sync_fd) *out_supports_sync_fd = 0;
  if (out_accel_name && accel_name_cap > 0u) {
    std::snprintf(out_accel_name, accel_name_cap, "host-serial-fallback");
  }
  return FS_OK;
}

fs_status_t host_ahb_alloc(void* /*ud*/, size_t bytes, uint64_t usage_flags, void** out_ahb) {
  if (!out_ahb || bytes == 0u) return FS_ERR_INVALID_ARG;
  auto* b = new (std::nothrow) HostAhbBuffer();
  if (!b) return FS_ERR_NO_MEMORY;
  b->bytes.assign(bytes, 0u);
  b->usage = usage_flags;
  *out_ahb = b;
  return FS_OK;
}

void host_ahb_release(void* /*ud*/, void* ahb) {
  delete static_cast<HostAhbBuffer*>(ahb);
}

fs_status_t host_ahb_lock(void* /*ud*/, void* ahb, uint64_t /*usage*/, void** out_ptr) {
  auto* b = static_cast<HostAhbBuffer*>(ahb);
  if (!b || !out_ptr) return FS_ERR_INVALID_ARG;
  *out_ptr = b->bytes.data();
  return FS_OK;
}

fs_status_t host_ahb_unlock(void* /*ud*/, void* ahb) {
  return ahb ? FS_OK : FS_ERR_INVALID_ARG;
}

fs_status_t host_compile_conv1x1(void*                              /*ud*/,
                                 const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                 const fs_nnapi_conv1x1_packed_t*   packed,
                                 int                                /*use_npu*/,
                                 void**                             out_compiled) {
  if (!spec || !packed || !packed->host_blob || !out_compiled) return FS_ERR_INVALID_ARG;
  auto* c = new (std::nothrow) HostCompiledConv1x1();
  if (!c) return FS_ERR_NO_MEMORY;
  c->spec                   = *spec;
  c->packed_copy            = *packed;
  c->packed_copy.weight_memfd = -1;
  c->packed_copy.host_blob  = static_cast<float*>(std::malloc(packed->total_bytes));
  if (!c->packed_copy.host_blob) {
    delete c;
    return FS_ERR_NO_MEMORY;
  }
  std::memcpy(c->packed_copy.host_blob, packed->host_blob, packed->total_bytes);
  *out_compiled = c;
  return FS_OK;
}

void host_free_compiled(void* /*ud*/, void* compiled) {
  auto* c = static_cast<HostCompiledConv1x1*>(compiled);
  if (!c) return;
  std::free(c->packed_copy.host_blob);
  delete c;
}

fs_status_t host_start_compute_with_deps(void*  /*ud*/,
                                         void*  compiled,
                                         void*  in_ahb,
                                         void*  out_ahb,
                                         int    /*wait_sync_fd*/,
                                         int    /*async_mode*/,
                                         int*   out_done_sync_fd,
                                         void** out_event_handle) {
  auto* c   = static_cast<HostCompiledConv1x1*>(compiled);
  auto* inb = static_cast<HostAhbBuffer*>(in_ahb);
  auto* oub = static_cast<HostAhbBuffer*>(out_ahb);
  if (!c || !inb || !oub || !out_done_sync_fd || !out_event_handle) return FS_ERR_INVALID_ARG;
  *out_done_sync_fd = -1;
  *out_event_handle = nullptr;
  return fs_nnapi_ffn_eval_conv1x1_ref(&c->spec, &c->packed_copy,
                                       reinterpret_cast<const float*>(inb->bytes.data()),
                                       reinterpret_cast<float*>(oub->bytes.data()));
}

fs_status_t host_wait_event(void* /*ud*/, void* /*ev*/, uint32_t /*timeout_ms*/) {
  return FS_OK;
}

void host_free_event(void* /*ud*/, void* /*ev*/) {}

#endif /* __ANDROID__ */

fs_status_t posix_sync_fd_poll(void* /*ud*/, int sync_fd, uint32_t timeout_ms, int* out_signaled) {
  if (!out_signaled) return FS_ERR_INVALID_ARG;
  if (sync_fd < 0) {
    *out_signaled = 1;
    return FS_OK;
  }
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__) || defined(__unix__)
  struct pollfd pfd;
  pfd.fd      = sync_fd;
  pfd.events  = POLLIN;
  pfd.revents = 0;
  const int t = (timeout_ms > static_cast<uint32_t>(std::numeric_limits<int>::max()))
                    ? std::numeric_limits<int>::max()
                    : static_cast<int>(timeout_ms);
  int rc = 0;
  do {
    rc = poll(&pfd, 1, t);
  } while (rc < 0 && errno == EINTR);
  if (rc < 0) return FS_ERR_IO;
  *out_signaled = (rc > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP)) != 0) ? 1 : 0;
  return (*out_signaled != 0 || timeout_ms == 0u) ? FS_OK : FS_ERR_TIMEOUT;
#else
  (void)timeout_ms;
  *out_signaled = 1;
  return FS_OK;
#endif
}

void posix_sync_fd_close(void* /*ud*/, int sync_fd) {
  if (sync_fd >= 0) {
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__) || defined(__unix__)
    close(sync_fd);
#endif
  }
}

fs_ahb_nnapi_ops_t make_default_ops() {
  fs_ahb_nnapi_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
#if defined(__ANDROID__)
  ops.probe_npu_accelerator         = android_probe_npu;
  ops.ahb_alloc                     = android_ahb_alloc;
  ops.ahb_release                   = android_ahb_release;
  ops.ahb_lock                      = android_ahb_lock;
  ops.ahb_unlock                    = android_ahb_unlock;
  ops.nnapi_compile_ffn_conv1x1     = android_compile_conv1x1;
  ops.nnapi_free_compiled           = android_free_compiled;
  ops.nnapi_start_compute_with_deps = android_start_compute_with_deps;
  ops.nnapi_wait_event              = android_wait_event;
  ops.nnapi_free_event              = android_free_event;
  ops.sync_fd_poll                  = posix_sync_fd_poll;
  ops.sync_fd_close                 = posix_sync_fd_close;
#else
  ops.probe_npu_accelerator         = host_probe_npu;
  ops.ahb_alloc                     = host_ahb_alloc;
  ops.ahb_release                   = host_ahb_release;
  ops.ahb_lock                      = host_ahb_lock;
  ops.ahb_unlock                    = host_ahb_unlock;
  ops.nnapi_compile_ffn_conv1x1     = host_compile_conv1x1;
  ops.nnapi_free_compiled           = host_free_compiled;
  ops.nnapi_start_compute_with_deps = host_start_compute_with_deps;
  ops.nnapi_wait_event              = host_wait_event;
  ops.nnapi_free_event              = host_free_event;
  ops.sync_fd_poll                  = posix_sync_fd_poll;
  ops.sync_fd_close                 = posix_sync_fd_close;
#endif
  return ops;
}

struct fs_ahb_ring_slot {
  void*                     in_ahb              = nullptr;
  void*                     out_ahb             = nullptr;
  fs_ahb_nnapi_slot_state_t state               = FS_AHB_SLOT_UNPINNED;
  uint64_t                  generation          = 0u;
  uint64_t                  active_token_id     = 0u;
  int                       g2n_sync_fd         = -1;
  int                       n2g_sync_fd         = -1;
  void*                     event_handle        = nullptr;
  int                       canceled            = 0;
  int                       handoff_in_progress = 0;
};

} /* namespace */

struct fs_ahb_nnapi_pipeline {
  fs_ahb_nnapi_config_t        cfg;
  fs_ahb_nnapi_ops_t           ops;
  void*                        compiled_model;
  fs_ahb_nnapi_mode_t          active_mode;
  int                          npu_accelerator_found;
  int                          sync_fd_async_supported;
  char                         accelerator_name[FS_AHB_ACCEL_NAME_CAP];
  std::mutex                   mu;
  std::vector<fs_ahb_ring_slot> slots;
  int                          hot_loop_active;
  uint64_t                     next_token_id;
  uint64_t                     upfront_ahb_allocs;
  uint64_t                     upfront_ahb_releases;
  uint64_t                     hot_loop_ahb_allocs;
  uint64_t                     hot_loop_ahb_locks;
  uint64_t                     hot_loop_dmabuf_sync_ioctls;
  uint64_t                     hot_loop_guard_rejections;
  uint64_t                     gpu_submissions;
  uint64_t                     npu_submissions;
  uint64_t                     completed_frames;
  uint64_t                     overlapped_dispatches;
  uint64_t                     g2n_handovers;
  uint64_t                     g2n_unsignaled_handovers;
  uint64_t                     n2g_handovers;
  uint64_t                     n2g_unsignaled_handovers;
  uint64_t                     serial_fallback_dispatches;
  uint64_t                     canceled_pending_drains;
  uint64_t                     completed_drains;
  uint64_t                     premature_reuse_rejections;
  uint64_t                     premature_destroy_rejections;
  uint64_t                     stale_completion_rejections;
  uint64_t                     sync_fds_imported;
  uint64_t                     sync_fds_closed;
};

static uint64_t next_pipeline_token(fs_ahb_nnapi_pipeline_t* pipe) {
  uint64_t t = ++pipe->next_token_id;
  if (t == 0u) t = ++pipe->next_token_id;
  return t;
}

static void close_owned_fd_locked(fs_ahb_nnapi_pipeline_t* pipe, int* fd_slot) {
  if (fd_slot && *fd_slot >= 0) {
    const int fd = *fd_slot;
    *fd_slot     = -1;
    if (pipe->ops.sync_fd_close) {
      pipe->ops.sync_fd_close(pipe->ops.user_data, fd);
    }
    pipe->sync_fds_closed++;
  }
}

extern "C" {

/* =========================================================================
 * 1x1 CONV_2D NHWC/OHWI FFN Lowering Helpers
 * ========================================================================= */

fs_status_t fs_nnapi_ffn_plan_conv1x1(uint32_t                     seq_len,
                                      uint32_t                     d_in,
                                      uint32_t                     d_mid,
                                      uint32_t                     d_out,
                                      uint32_t                     max_spatial_dim,
                                      fs_nnapi_ffn_conv1x1_spec_t* out_spec) {
  if (!out_spec || seq_len == 0u || d_in == 0u || d_mid == 0u || d_out == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t cap = (max_spatial_dim == 0u) ? FS_NNAPI_DEFAULT_MAX_SPATIAL : max_spatial_dim;

  uint32_t h = 1u;
  uint32_t w = seq_len;
  if (seq_len > cap) {
    /* Factor seq_len = h * w with both <= cap, preferring largest valid divisor <= cap. */
    uint32_t best_h = 0u;
    for (uint32_t cand = cap; cand >= 1u; --cand) {
      if ((seq_len % cand) == 0u) {
        const uint32_t other = seq_len / cand;
        if (other <= cap) {
          best_h = other;
          w      = cand;
          break;
        }
      }
      if (cand == 1u) break;
    }
    if (best_h == 0u) {
      return FS_ERR_UNSUPPORTED;
    }
    h = best_h;
  }

  /* Guard against downstream FP32 tensor byte-size overflow. */
  size_t elems_in = 0u, elems_mid = 0u, elems_out = 0u, bytes_tmp = 0u;
  if (mul_size_overflow(seq_len, d_in, &elems_in) ||
      mul_size_overflow(elems_in, sizeof(float), &bytes_tmp) ||
      mul_size_overflow(seq_len, d_mid, &elems_mid) ||
      mul_size_overflow(elems_mid, sizeof(float), &bytes_tmp) ||
      mul_size_overflow(seq_len, d_out, &elems_out) ||
      mul_size_overflow(elems_out, sizeof(float), &bytes_tmp)) {
    return FS_ERR_INVALID_ARG;
  }

  std::memset(out_spec, 0, sizeof(*out_spec));
  out_spec->seq_len        = seq_len;
  out_spec->d_in           = d_in;
  out_spec->d_mid          = d_mid;
  out_spec->d_out          = d_out;
  out_spec->nhwc_h         = h;
  out_spec->nhwc_w         = w;
  out_spec->mid_activation = FS_AHB_ACT_RELU;
  out_spec->out_activation = FS_AHB_ACT_NONE;
  return FS_OK;
}

fs_status_t fs_nnapi_ffn_pack_conv1x1_weights(const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                              const float*                       w1_row_major,
                                              const float*                       b1,
                                              const float*                       w2_row_major,
                                              const float*                       b2,
                                              int                                create_memfd,
                                              fs_nnapi_conv1x1_packed_t*         out_packed) {
  if (!valid_ffn_spec(spec) || !w1_row_major || !w2_row_major || !out_packed) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_packed, 0, sizeof(*out_packed));
  out_packed->weight_memfd = -1;

  size_t w1_elems = 0u, w1_bytes = 0u, b1_bytes = 0u;
  size_t w2_elems = 0u, w2_bytes = 0u, b2_bytes = 0u;
  if (mul_size_overflow(spec->d_mid, spec->d_in, &w1_elems) ||
      mul_size_overflow(w1_elems, sizeof(float), &w1_bytes) ||
      mul_size_overflow(spec->d_mid, sizeof(float), &b1_bytes) ||
      mul_size_overflow(spec->d_out, spec->d_mid, &w2_elems) ||
      mul_size_overflow(w2_elems, sizeof(float), &w2_bytes) ||
      mul_size_overflow(spec->d_out, sizeof(float), &b2_bytes)) {
    return FS_ERR_INVALID_ARG;
  }

  size_t off = 0u;
  const size_t w1_off = off;
  if (add_size_overflow(off, w1_bytes, &off)) return FS_ERR_INVALID_ARG;
  off = align_up_size(off, kWeightAlignBytes);
  if (off == 0u) return FS_ERR_INVALID_ARG;

  const size_t b1_off = off;
  if (add_size_overflow(off, b1_bytes, &off)) return FS_ERR_INVALID_ARG;
  off = align_up_size(off, kWeightAlignBytes);
  if (off == 0u) return FS_ERR_INVALID_ARG;

  const size_t w2_off = off;
  if (add_size_overflow(off, w2_bytes, &off)) return FS_ERR_INVALID_ARG;
  off = align_up_size(off, kWeightAlignBytes);
  if (off == 0u) return FS_ERR_INVALID_ARG;

  const size_t b2_off = off;
  if (add_size_overflow(off, b2_bytes, &off)) return FS_ERR_INVALID_ARG;
  off = align_up_size(off, kWeightAlignBytes);
  if (off == 0u) return FS_ERR_INVALID_ARG;

  auto* blob = static_cast<uint8_t*>(std::calloc(1u, off));
  if (!blob) return FS_ERR_NO_MEMORY;

  /* OHWI [O, 1, 1, I] layout is bit-identical to row-major [O, I]. */
  std::memcpy(blob + w1_off, w1_row_major, w1_bytes);
  if (b1) std::memcpy(blob + b1_off, b1, b1_bytes);
  std::memcpy(blob + w2_off, w2_row_major, w2_bytes);
  if (b2) std::memcpy(blob + b2_off, b2, b2_bytes);

  int memfd = -1;
  if (create_memfd != 0) {
    memfd = create_weight_memfd(blob, off);
    if (memfd < 0) {
      std::free(blob);
      return FS_ERR_IO;
    }
  }

  out_packed->spec            = *spec;
  out_packed->host_blob       = reinterpret_cast<float*>(blob);
  out_packed->total_bytes     = off;
  out_packed->w1_offset_bytes = w1_off;
  out_packed->w1_size_bytes   = w1_bytes;
  out_packed->b1_offset_bytes = b1_off;
  out_packed->b1_size_bytes   = b1_bytes;
  out_packed->w2_offset_bytes = w2_off;
  out_packed->w2_size_bytes   = w2_bytes;
  out_packed->b2_offset_bytes = b2_off;
  out_packed->b2_size_bytes   = b2_bytes;
  out_packed->weight_memfd    = memfd;
  return FS_OK;
}

void fs_nnapi_conv1x1_packed_destroy(fs_nnapi_conv1x1_packed_t* packed) {
  if (!packed) return;
  if (packed->weight_memfd >= 0) {
    posix_sync_fd_close(nullptr, packed->weight_memfd);
    packed->weight_memfd = -1;
  }
  std::free(packed->host_blob);
  std::memset(packed, 0, sizeof(*packed));
  packed->weight_memfd = -1;
}

fs_status_t fs_nnapi_ffn_eval_conv1x1_ref(const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                          const fs_nnapi_conv1x1_packed_t*   packed,
                                          const float*                       nhwc_input,
                                          float*                             nhwc_output) {
  if (!valid_ffn_spec(spec) || !packed || !packed->host_blob || !nhwc_input || !nhwc_output) {
    return FS_ERR_INVALID_ARG;
  }
  const auto* base = reinterpret_cast<const uint8_t*>(packed->host_blob);
  const auto* w1   = reinterpret_cast<const float*>(base + packed->w1_offset_bytes);
  const auto* b1   = reinterpret_cast<const float*>(base + packed->b1_offset_bytes);
  const auto* w2   = reinterpret_cast<const float*>(base + packed->w2_offset_bytes);
  const auto* b2   = reinterpret_cast<const float*>(base + packed->b2_offset_bytes);

  const uint32_t H     = spec->nhwc_h;
  const uint32_t W     = spec->nhwc_w;
  const uint32_t d_in  = spec->d_in;
  const uint32_t d_mid = spec->d_mid;
  const uint32_t d_out = spec->d_out;

  std::vector<float> mid(d_mid, 0.0f);

  /* Explicit NHWC [1, H, W, C] x OHWI [O, 1, 1, I] 1x1 CONV_2D traversal. */
  for (uint32_t y = 0u; y < H; ++y) {
    for (uint32_t x = 0u; x < W; ++x) {
      const size_t spatial_idx = static_cast<size_t>(y) * static_cast<size_t>(W) + x;
      const float* in_pix      = nhwc_input + spatial_idx * static_cast<size_t>(d_in);
      float*       out_pix     = nhwc_output + spatial_idx * static_cast<size_t>(d_out);

      for (uint32_t m = 0u; m < d_mid; ++m) {
        const float* w1_o = w1 + static_cast<size_t>(m) * static_cast<size_t>(d_in);
        float        acc  = b1[m];
        for (uint32_t i = 0u; i < d_in; ++i) {
          acc += in_pix[i] * w1_o[i];
        }
        if (spec->mid_activation == FS_AHB_ACT_RELU && acc < 0.0f) {
          acc = 0.0f;
        }
        mid[m] = acc;
      }

      for (uint32_t o = 0u; o < d_out; ++o) {
        const float* w2_o = w2 + static_cast<size_t>(o) * static_cast<size_t>(d_mid);
        float        acc  = b2[o];
        for (uint32_t m = 0u; m < d_mid; ++m) {
          acc += mid[m] * w2_o[m];
        }
        if (spec->out_activation == FS_AHB_ACT_RELU && acc < 0.0f) {
          acc = 0.0f;
        }
        out_pix[o] = acc;
      }
    }
  }
  return FS_OK;
}

/* =========================================================================
 * Pre-Pinned AHardwareBuffer 2-Slot Ring & Async sync_file Orchestrator
 * ========================================================================= */

fs_ahb_nnapi_config_t fs_ahb_nnapi_config_default(void) {
  fs_ahb_nnapi_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size           = static_cast<uint32_t>(sizeof(cfg));
  cfg.slot_count            = FS_AHB_RING_SLOTS_DEFAULT;
  cfg.input_bytes           = 0u;
  cfg.output_bytes          = 0u;
  cfg.ahb_usage             = FS_AHB_USAGE_GPU_DATA_BUFFER;
  cfg.require_device_only   = 1;
  cfg.allow_serial_fallback = 1;
  (void)fs_nnapi_ffn_plan_conv1x1(64u, 64u, 128u, 64u, 0u, &cfg.ffn_spec);
  return cfg;
}

fs_status_t fs_ahb_nnapi_pipeline_create(const fs_ahb_nnapi_config_t*     cfg,
                                         const fs_nnapi_conv1x1_packed_t* packed_weights,
                                         const fs_ahb_nnapi_ops_t*        ops_or_null,
                                         fs_ahb_nnapi_pipeline_t**        out_pipe) {
  if (!cfg || !packed_weights || !out_pipe) return FS_ERR_INVALID_ARG;
  *out_pipe = nullptr;

  if (cfg->slot_count == 0u || cfg->slot_count > FS_AHB_RING_MAX_SLOTS ||
      !valid_ffn_spec(&cfg->ffn_spec)) {
    return FS_ERR_INVALID_ARG;
  }
  if (cfg->require_device_only != 0) {
    if ((cfg->ahb_usage & FS_AHB_USAGE_CPU_ANY_MASK) != 0u ||
        (cfg->ahb_usage & FS_AHB_USAGE_GPU_DATA_BUFFER) == 0u) {
      return FS_ERR_UNSUPPORTED;
    }
  }

  size_t req_in_bytes  = 0u;
  size_t req_out_bytes = 0u;
  size_t tmp_elems     = 0u;
  if (mul_size_overflow(cfg->ffn_spec.seq_len, cfg->ffn_spec.d_in, &tmp_elems) ||
      mul_size_overflow(tmp_elems, sizeof(float), &req_in_bytes) ||
      mul_size_overflow(cfg->ffn_spec.seq_len, cfg->ffn_spec.d_out, &tmp_elems) ||
      mul_size_overflow(tmp_elems, sizeof(float), &req_out_bytes)) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t in_bytes =
      (cfg->input_bytes == 0u) ? align_up_size(req_in_bytes, 64u) : cfg->input_bytes;
  const size_t out_bytes =
      (cfg->output_bytes == 0u) ? align_up_size(req_out_bytes, 64u) : cfg->output_bytes;
  if (in_bytes < req_in_bytes || out_bytes < req_out_bytes || in_bytes == 0u || out_bytes == 0u) {
    return FS_ERR_INVALID_ARG;
  }

  const fs_ahb_nnapi_ops_t ops = ops_or_null ? *ops_or_null : make_default_ops();
  if (!ops.ahb_alloc || !ops.ahb_release || !ops.nnapi_compile_ffn_conv1x1 ||
      !ops.nnapi_free_compiled || !ops.nnapi_start_compute_with_deps) {
    return FS_ERR_INVALID_ARG;
  }

  int  has_npu     = 0;
  int  has_sync_fd = 0;
  char accel_name[FS_AHB_ACCEL_NAME_CAP];
  std::memset(accel_name, 0, sizeof(accel_name));
  if (ops.probe_npu_accelerator) {
    fs_status_t pst = ops.probe_npu_accelerator(ops.user_data, &has_npu, &has_sync_fd, accel_name,
                                                sizeof(accel_name));
    if (pst != FS_OK) {
      has_npu     = 0;
      has_sync_fd = 0;
    }
  }

  fs_ahb_nnapi_mode_t mode = FS_AHB_NNAPI_MODE_SERIAL_FALLBACK;
  if (has_npu && has_sync_fd) {
    mode = FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD;
  } else if (!cfg->allow_serial_fallback) {
    return FS_ERR_UNSUPPORTED;
  }

  auto* pipe = new (std::nothrow) fs_ahb_nnapi_pipeline_t();
  if (!pipe) return FS_ERR_NO_MEMORY;

  pipe->cfg                          = *cfg;
  pipe->cfg.input_bytes              = in_bytes;
  pipe->cfg.output_bytes             = out_bytes;
  pipe->ops                          = ops;
  pipe->compiled_model               = nullptr;
  pipe->active_mode                  = mode;
  pipe->npu_accelerator_found        = has_npu;
  pipe->sync_fd_async_supported      = has_sync_fd;
  std::snprintf(pipe->accelerator_name, sizeof(pipe->accelerator_name), "%s",
                accel_name[0] ? accel_name : "none");
  pipe->hot_loop_active              = 0;
  pipe->next_token_id                = 0u;
  pipe->upfront_ahb_allocs           = 0u;
  pipe->upfront_ahb_releases         = 0u;
  pipe->hot_loop_ahb_allocs          = 0u;
  pipe->hot_loop_ahb_locks           = 0u;
  pipe->hot_loop_dmabuf_sync_ioctls  = 0u;
  pipe->hot_loop_guard_rejections    = 0u;
  pipe->gpu_submissions              = 0u;
  pipe->npu_submissions              = 0u;
  pipe->completed_frames             = 0u;
  pipe->overlapped_dispatches        = 0u;
  pipe->g2n_handovers                = 0u;
  pipe->g2n_unsignaled_handovers     = 0u;
  pipe->n2g_handovers                = 0u;
  pipe->n2g_unsignaled_handovers     = 0u;
  pipe->serial_fallback_dispatches   = 0u;
  pipe->canceled_pending_drains      = 0u;
  pipe->completed_drains             = 0u;
  pipe->premature_reuse_rejections   = 0u;
  pipe->premature_destroy_rejections = 0u;
  pipe->stale_completion_rejections  = 0u;
  pipe->sync_fds_imported            = 0u;
  pipe->sync_fds_closed              = 0u;

  /* Compile 1x1 CONV_2D model upfront; downgrade cleanly to serial if NPU compile fails. */
  fs_status_t cst = ops.nnapi_compile_ffn_conv1x1(
      ops.user_data, &cfg->ffn_spec, packed_weights,
      (mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD) ? 1 : 0, &pipe->compiled_model);
  if (cst != FS_OK && mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD && cfg->allow_serial_fallback) {
    pipe->active_mode = FS_AHB_NNAPI_MODE_SERIAL_FALLBACK;
    cst               = ops.nnapi_compile_ffn_conv1x1(ops.user_data, &cfg->ffn_spec, packed_weights,
                                                      0, &pipe->compiled_model);
  }
  if (cst != FS_OK || !pipe->compiled_model) {
    delete pipe;
    return (cst != FS_OK) ? cst : FS_ERR_UNSUPPORTED;
  }

  /* Upfront allocate & pre-pin all ring slots before hot-loop entry. */
  pipe->slots.resize(cfg->slot_count);
  for (uint32_t i = 0u; i < cfg->slot_count; ++i) {
    void*       in_h  = nullptr;
    void*       out_h = nullptr;
    fs_status_t st    = ops.ahb_alloc(ops.user_data, in_bytes, cfg->ahb_usage, &in_h);
    if (st == FS_OK) {
      pipe->upfront_ahb_allocs++;
      st = ops.ahb_alloc(ops.user_data, out_bytes, cfg->ahb_usage, &out_h);
      if (st == FS_OK) {
        pipe->upfront_ahb_allocs++;
      }
    }
    if (st != FS_OK || !in_h || !out_h) {
      if (out_h) {
        ops.ahb_release(ops.user_data, out_h);
        pipe->upfront_ahb_releases++;
      }
      if (in_h) {
        ops.ahb_release(ops.user_data, in_h);
        pipe->upfront_ahb_releases++;
      }
      for (uint32_t j = 0u; j < i; ++j) {
        if (pipe->slots[j].out_ahb) {
          ops.ahb_release(ops.user_data, pipe->slots[j].out_ahb);
          pipe->upfront_ahb_releases++;
        }
        if (pipe->slots[j].in_ahb) {
          ops.ahb_release(ops.user_data, pipe->slots[j].in_ahb);
          pipe->upfront_ahb_releases++;
        }
      }
      ops.nnapi_free_compiled(ops.user_data, pipe->compiled_model);
      delete pipe;
      return (st != FS_OK) ? st : FS_ERR_NO_MEMORY;
    }

    pipe->slots[i].in_ahb     = in_h;
    pipe->slots[i].out_ahb    = out_h;
    pipe->slots[i].state      = FS_AHB_SLOT_IDLE;
    pipe->slots[i].generation = 1u;
  }

  *out_pipe = pipe;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_pipeline_destroy(fs_ahb_nnapi_pipeline_t* pipe) {
  if (!pipe) return FS_ERR_INVALID_ARG;
  {
    std::lock_guard<std::mutex> lock(pipe->mu);
    if (pipe->hot_loop_active != 0) {
      pipe->hot_loop_guard_rejections++;
      pipe->premature_destroy_rejections++;
      return FS_ERR_BUSY;
    }
    for (uint32_t i = 0u; i < pipe->slots.size(); ++i) {
      const fs_ahb_ring_slot& slot = pipe->slots[i];
      if (slot.handoff_in_progress != 0 || slot.state == FS_AHB_SLOT_GPU_INFLIGHT ||
          slot.state == FS_AHB_SLOT_NPU_INFLIGHT ||
          slot.state == FS_AHB_SLOT_CANCELED_DRAINING) {
        pipe->premature_destroy_rejections++;
        return FS_ERR_BUSY;
      }
    }
    for (fs_ahb_ring_slot& slot : pipe->slots) {
      close_owned_fd_locked(pipe, &slot.g2n_sync_fd);
      close_owned_fd_locked(pipe, &slot.n2g_sync_fd);
      if (slot.event_handle && pipe->ops.nnapi_free_event) {
        pipe->ops.nnapi_free_event(pipe->ops.user_data, slot.event_handle);
        slot.event_handle = nullptr;
      }
      if (slot.out_ahb) {
        pipe->ops.ahb_release(pipe->ops.user_data, slot.out_ahb);
        pipe->upfront_ahb_releases++;
        slot.out_ahb = nullptr;
      }
      if (slot.in_ahb) {
        pipe->ops.ahb_release(pipe->ops.user_data, slot.in_ahb);
        pipe->upfront_ahb_releases++;
        slot.in_ahb = nullptr;
      }
      slot.state = FS_AHB_SLOT_UNPINNED;
    }
    if (pipe->compiled_model) {
      pipe->ops.nnapi_free_compiled(pipe->ops.user_data, pipe->compiled_model);
      pipe->compiled_model = nullptr;
    }
  }
  delete pipe;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_pipeline_enter_hot_loop(fs_ahb_nnapi_pipeline_t* pipe) {
  if (!pipe) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(pipe->mu);
  pipe->hot_loop_active = 1;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_pipeline_exit_hot_loop(fs_ahb_nnapi_pipeline_t* pipe) {
  if (!pipe) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(pipe->mu);
  pipe->hot_loop_active = 0;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_acquire_slot(fs_ahb_nnapi_pipeline_t* pipe, uint32_t* out_slot_index) {
  if (!pipe || !out_slot_index) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(pipe->mu);
  for (uint32_t i = 0u; i < pipe->slots.size(); ++i) {
    if (pipe->slots[i].state == FS_AHB_SLOT_IDLE && pipe->slots[i].handoff_in_progress == 0) {
      *out_slot_index = i;
      return FS_OK;
    }
  }
  return FS_ERR_BUSY;
}

fs_status_t fs_ahb_nnapi_slot_handles(const fs_ahb_nnapi_pipeline_t* pipe,
                                      uint32_t                       slot_index,
                                      void**                         out_in_ahb,
                                      void**                         out_out_ahb) {
  if (!pipe) return FS_ERR_INVALID_ARG;
  auto*                       mp = const_cast<fs_ahb_nnapi_pipeline_t*>(pipe);
  std::lock_guard<std::mutex> lock(mp->mu);
  if (slot_index >= pipe->slots.size()) return FS_ERR_INVALID_ARG;
  if (out_in_ahb) *out_in_ahb = pipe->slots[slot_index].in_ahb;
  if (out_out_ahb) *out_out_ahb = pipe->slots[slot_index].out_ahb;
  return FS_OK;
}

fs_ahb_nnapi_slot_state_t fs_ahb_nnapi_slot_state(const fs_ahb_nnapi_pipeline_t* pipe,
                                                  uint32_t                       slot_index) {
  if (!pipe) return FS_AHB_SLOT_UNPINNED;
  auto*                       mp = const_cast<fs_ahb_nnapi_pipeline_t*>(pipe);
  std::lock_guard<std::mutex> lock(mp->mu);
  if (slot_index >= pipe->slots.size()) return FS_AHB_SLOT_UNPINNED;
  return pipe->slots[slot_index].state;
}

uint64_t fs_ahb_nnapi_slot_generation(const fs_ahb_nnapi_pipeline_t* pipe, uint32_t slot_index) {
  if (!pipe) return 0u;
  auto*                       mp = const_cast<fs_ahb_nnapi_pipeline_t*>(pipe);
  std::lock_guard<std::mutex> lock(mp->mu);
  if (slot_index >= pipe->slots.size()) return 0u;
  return pipe->slots[slot_index].generation;
}

fs_status_t fs_ahb_nnapi_submit_gpu_stage(fs_ahb_nnapi_pipeline_t* pipe,
                                          uint32_t                 slot_index,
                                          int                      g2n_sync_fd,
                                          fs_ahb_nnapi_token_t*    out_tok) {
  if (!pipe || !out_tok || g2n_sync_fd < -1) return FS_ERR_INVALID_ARG;
  std::memset(out_tok, 0, sizeof(*out_tok));
  out_tok->g2n_sync_fd = -1;
  out_tok->n2g_sync_fd = -1;

  std::lock_guard<std::mutex> lock(pipe->mu);
  if (slot_index >= pipe->slots.size()) return FS_ERR_INVALID_ARG;

  fs_ahb_ring_slot& slot = pipe->slots[slot_index];
  if (slot.state == FS_AHB_SLOT_GPU_INFLIGHT || slot.state == FS_AHB_SLOT_NPU_INFLIGHT ||
      slot.state == FS_AHB_SLOT_CANCELED_DRAINING || slot.handoff_in_progress != 0) {
    pipe->premature_reuse_rejections++;
    return FS_ERR_BUSY;
  }
  if (slot.state != FS_AHB_SLOT_IDLE || !slot.in_ahb || !slot.out_ahb) {
    return FS_ERR_OWNERSHIP;
  }

  /* Detect genuine double-buffered overlap with another in-flight slot. */
  int other_active = 0;
  for (uint32_t i = 0u; i < pipe->slots.size(); ++i) {
    if (i != slot_index && (pipe->slots[i].state == FS_AHB_SLOT_GPU_INFLIGHT ||
                            pipe->slots[i].state == FS_AHB_SLOT_NPU_INFLIGHT)) {
      other_active = 1;
      break;
    }
  }
  if (other_active) {
    pipe->overlapped_dispatches++;
  }

  if (g2n_sync_fd >= 0) {
    pipe->sync_fds_imported++;
    pipe->g2n_handovers++;
    int signaled = 1;
    if (pipe->ops.sync_fd_poll &&
        pipe->ops.sync_fd_poll(pipe->ops.user_data, g2n_sync_fd, 0u, &signaled) == FS_OK &&
        signaled == 0) {
      pipe->g2n_unsignaled_handovers++;
    }
  }

  slot.generation++;
  slot.active_token_id = next_pipeline_token(pipe);
  slot.g2n_sync_fd     = g2n_sync_fd;
  slot.n2g_sync_fd     = -1;
  slot.event_handle    = nullptr;
  slot.canceled        = 0;
  slot.state           = FS_AHB_SLOT_GPU_INFLIGHT;
  pipe->gpu_submissions++;

  out_tok->slot_index  = slot_index;
  out_tok->generation  = slot.generation;
  out_tok->token_id    = slot.active_token_id;
  out_tok->g2n_sync_fd = g2n_sync_fd;
  out_tok->n2g_sync_fd = -1;
  out_tok->canceled    = 0;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_handoff_gpu_to_npu(fs_ahb_nnapi_pipeline_t* pipe,
                                            fs_ahb_nnapi_token_t*    tok,
                                            int*                     out_n2g_sync_fd) {
  if (!pipe || !tok) return FS_ERR_INVALID_ARG;
  if (out_n2g_sync_fd) *out_n2g_sync_fd = -1;

  void* in_ahb       = nullptr;
  void* out_ahb      = nullptr;
  void* compiled     = nullptr;
  int   wait_sync_fd = -1;
  int   async_mode   = 0;

  {
    std::lock_guard<std::mutex> lock(pipe->mu);
    if (tok->slot_index >= pipe->slots.size() || tok->token_id == 0u) {
      pipe->stale_completion_rejections++;
      return FS_ERR_OWNERSHIP;
    }
    fs_ahb_ring_slot& slot = pipe->slots[tok->slot_index];
    if (slot.active_token_id != tok->token_id || slot.generation != tok->generation) {
      pipe->stale_completion_rejections++;
      return FS_ERR_OWNERSHIP;
    }
    if (slot.state == FS_AHB_SLOT_CANCELED_DRAINING || slot.canceled != 0) {
      return FS_ERR_BUSY;
    }
    if (slot.state != FS_AHB_SLOT_GPU_INFLIGHT || slot.handoff_in_progress != 0) {
      return FS_ERR_BUSY;
    }
    slot.handoff_in_progress = 1;
    in_ahb                   = slot.in_ahb;
    out_ahb                  = slot.out_ahb;
    compiled                 = pipe->compiled_model;
    wait_sync_fd             = slot.g2n_sync_fd;
    async_mode               = (pipe->active_mode == FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD) ? 1 : 0;
  }

  /* Execute NNAPI startComputeWithDependencies outside pipe->mu for concurrent slot overlap. */
  int         done_sync_fd = -1;
  void*       event_handle = nullptr;
  fs_status_t st           = pipe->ops.nnapi_start_compute_with_deps(
      pipe->ops.user_data, compiled, in_ahb, out_ahb, wait_sync_fd, async_mode, &done_sync_fd,
      &event_handle);

  std::lock_guard<std::mutex> lock(pipe->mu);
  fs_ahb_ring_slot&           slot = pipe->slots[tok->slot_index];
  slot.handoff_in_progress         = 0;

  if (st != FS_OK) {
    if (done_sync_fd >= 0 && pipe->ops.sync_fd_close) {
      pipe->ops.sync_fd_close(pipe->ops.user_data, done_sync_fd);
    }
    if (event_handle && pipe->ops.nnapi_free_event) {
      pipe->ops.nnapi_free_event(pipe->ops.user_data, event_handle);
    }
    return st;
  }

  if (done_sync_fd >= 0) {
    pipe->sync_fds_imported++;
    pipe->n2g_handovers++;
    int signaled = 1;
    if (pipe->ops.sync_fd_poll &&
        pipe->ops.sync_fd_poll(pipe->ops.user_data, done_sync_fd, 0u, &signaled) == FS_OK &&
        signaled == 0) {
      pipe->n2g_unsignaled_handovers++;
    }
  }

  slot.n2g_sync_fd  = done_sync_fd;
  slot.event_handle = event_handle;
  pipe->npu_submissions++;
  if (!async_mode) {
    pipe->serial_fallback_dispatches++;
  }
  if (slot.canceled == 0) {
    slot.state = FS_AHB_SLOT_NPU_INFLIGHT;
  }
  tok->n2g_sync_fd = done_sync_fd;
  if (out_n2g_sync_fd) *out_n2g_sync_fd = done_sync_fd;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_cancel_slot(fs_ahb_nnapi_pipeline_t* pipe, fs_ahb_nnapi_token_t* tok) {
  if (!pipe || !tok) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(pipe->mu);
  if (tok->slot_index >= pipe->slots.size() || tok->token_id == 0u) {
    pipe->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }
  fs_ahb_ring_slot& slot = pipe->slots[tok->slot_index];
  if (slot.active_token_id != tok->token_id || slot.generation != tok->generation) {
    pipe->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }
  if (slot.state == FS_AHB_SLOT_CANCELED_DRAINING) {
    tok->canceled = 1;
    return FS_OK;
  }
  if (slot.state != FS_AHB_SLOT_GPU_INFLIGHT && slot.state != FS_AHB_SLOT_NPU_INFLIGHT) {
    pipe->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }

  /* Pinning != Synchronization: quarantine slot until late hardware fence drains! */
  slot.state    = FS_AHB_SLOT_CANCELED_DRAINING;
  slot.canceled = 1;
  tok->canceled = 1;
  pipe->canceled_pending_drains++;
  return FS_OK;
}

fs_status_t fs_ahb_nnapi_complete_slot(fs_ahb_nnapi_pipeline_t* pipe,
                                       fs_ahb_nnapi_token_t*    tok,
                                       uint32_t                 timeout_ms,
                                       fs_status_t              completion_status) {
  if (!pipe || !tok) return FS_ERR_INVALID_ARG;

  void* event_handle = nullptr;
  int   wait_fd      = -1;

  {
    std::lock_guard<std::mutex> lock(pipe->mu);
    if (tok->slot_index >= pipe->slots.size() || tok->token_id == 0u) {
      pipe->stale_completion_rejections++;
      return FS_ERR_OWNERSHIP;
    }
    fs_ahb_ring_slot& slot = pipe->slots[tok->slot_index];
    if (slot.handoff_in_progress != 0) {
      return FS_ERR_BUSY;
    }
    if ((slot.state != FS_AHB_SLOT_GPU_INFLIGHT && slot.state != FS_AHB_SLOT_NPU_INFLIGHT &&
         slot.state != FS_AHB_SLOT_CANCELED_DRAINING) ||
        slot.active_token_id != tok->token_id || slot.generation != tok->generation) {
      pipe->stale_completion_rejections++;
      return FS_ERR_OWNERSHIP;
    }
    event_handle = slot.event_handle;
    wait_fd      = (slot.n2g_sync_fd >= 0) ? slot.n2g_sync_fd : slot.g2n_sync_fd;
  }

  /* Wait on hardware fence/event OUTSIDE pipe->mu; NEVER retire slot on timeout! */
  if (wait_fd >= 0 && pipe->ops.sync_fd_poll) {
    int         signaled = 0;
    fs_status_t pst      = pipe->ops.sync_fd_poll(pipe->ops.user_data, wait_fd, timeout_ms, &signaled);
    if (pst != FS_OK) return pst;
    if (signaled == 0) return FS_ERR_TIMEOUT;
  }
  if (event_handle && pipe->ops.nnapi_wait_event) {
    fs_status_t wst = pipe->ops.nnapi_wait_event(pipe->ops.user_data, event_handle, timeout_ms);
    if (wst != FS_OK) return wst;
  }

  std::lock_guard<std::mutex> lock(pipe->mu);
  fs_ahb_ring_slot&           slot = pipe->slots[tok->slot_index];
  if (slot.handoff_in_progress != 0) return FS_ERR_BUSY;
  if ((slot.state != FS_AHB_SLOT_GPU_INFLIGHT && slot.state != FS_AHB_SLOT_NPU_INFLIGHT &&
       slot.state != FS_AHB_SLOT_CANCELED_DRAINING) ||
      slot.active_token_id != tok->token_id || slot.generation != tok->generation) {
    pipe->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }

  const int was_canceled = slot.canceled;
  close_owned_fd_locked(pipe, &slot.g2n_sync_fd);
  close_owned_fd_locked(pipe, &slot.n2g_sync_fd);
  if (slot.event_handle && pipe->ops.nnapi_free_event) {
    pipe->ops.nnapi_free_event(pipe->ops.user_data, slot.event_handle);
    slot.event_handle = nullptr;
  }

  slot.active_token_id = 0u;
  slot.canceled        = 0;
  slot.state           = FS_AHB_SLOT_IDLE;
  pipe->completed_drains++;
  if (!was_canceled && completion_status == FS_OK) {
    pipe->completed_frames++;
  }

  tok->token_id    = 0u;
  tok->g2n_sync_fd = -1;
  tok->n2g_sync_fd = -1;
  return (completion_status == FS_OK) ? FS_OK : completion_status;
}

fs_status_t fs_ahb_nnapi_guarded_ahb_lock(fs_ahb_nnapi_pipeline_t* pipe,
                                          uint32_t                 slot_index,
                                          int                      is_output,
                                          uint64_t                 usage_flags,
                                          void**                   out_ptr) {
  if (!pipe || !out_ptr) return FS_ERR_INVALID_ARG;
  *out_ptr = nullptr;
  std::lock_guard<std::mutex> lock(pipe->mu);
  if (slot_index >= pipe->slots.size()) return FS_ERR_INVALID_ARG;
  if (pipe->hot_loop_active != 0) {
    pipe->hot_loop_guard_rejections++;
    return FS_ERR_BUSY;
  }
  if (pipe->cfg.require_device_only != 0) {
    pipe->hot_loop_guard_rejections++;
    return FS_ERR_UNSUPPORTED;
  }
  if (!pipe->ops.ahb_lock) return FS_ERR_UNSUPPORTED;
  void* ahb = is_output ? pipe->slots[slot_index].out_ahb : pipe->slots[slot_index].in_ahb;
  if (!ahb) return FS_ERR_OWNERSHIP;
  return pipe->ops.ahb_lock(pipe->ops.user_data, ahb, usage_flags, out_ptr);
}

fs_status_t fs_ahb_nnapi_guarded_dmabuf_sync(fs_ahb_nnapi_pipeline_t* pipe,
                                             uint32_t                 slot_index,
                                             int                      is_output,
                                             uint32_t                 sync_flags) {
  if (!pipe) return FS_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lock(pipe->mu);
  if (slot_index >= pipe->slots.size()) return FS_ERR_INVALID_ARG;
  if (pipe->hot_loop_active != 0) {
    pipe->hot_loop_guard_rejections++;
    return FS_ERR_BUSY;
  }
  if (pipe->cfg.require_device_only != 0) {
    pipe->hot_loop_guard_rejections++;
    return FS_ERR_UNSUPPORTED;
  }
  if (!pipe->ops.dmabuf_sync_ioctl) return FS_OK;
  void* ahb = is_output ? pipe->slots[slot_index].out_ahb : pipe->slots[slot_index].in_ahb;
  if (!ahb) return FS_ERR_OWNERSHIP;
  return pipe->ops.dmabuf_sync_ioctl(pipe->ops.user_data, ahb, sync_flags);
}

fs_status_t fs_ahb_nnapi_pipeline_get_stats(const fs_ahb_nnapi_pipeline_t* pipe,
                                            fs_ahb_nnapi_stats_t*          out_stats) {
  if (!pipe || !out_stats) return FS_ERR_INVALID_ARG;
  std::memset(out_stats, 0, sizeof(*out_stats));

  auto*                       mp = const_cast<fs_ahb_nnapi_pipeline_t*>(pipe);
  std::lock_guard<std::mutex> lock(mp->mu);

  out_stats->active_mode                  = pipe->active_mode;
  out_stats->npu_accelerator_found        = pipe->npu_accelerator_found;
  out_stats->sync_fd_async_supported      = pipe->sync_fd_async_supported;
  out_stats->hot_loop_active              = pipe->hot_loop_active;
  out_stats->slot_count                   = static_cast<uint32_t>(pipe->slots.size());
  out_stats->upfront_ahb_allocs           = pipe->upfront_ahb_allocs;
  out_stats->upfront_ahb_releases         = pipe->upfront_ahb_releases;
  out_stats->hot_loop_ahb_allocs          = pipe->hot_loop_ahb_allocs;
  out_stats->hot_loop_ahb_locks           = pipe->hot_loop_ahb_locks;
  out_stats->hot_loop_dmabuf_sync_ioctls  = pipe->hot_loop_dmabuf_sync_ioctls;
  out_stats->hot_loop_guard_rejections    = pipe->hot_loop_guard_rejections;
  out_stats->gpu_submissions              = pipe->gpu_submissions;
  out_stats->npu_submissions              = pipe->npu_submissions;
  out_stats->completed_frames             = pipe->completed_frames;
  out_stats->overlapped_dispatches        = pipe->overlapped_dispatches;
  out_stats->g2n_handovers                = pipe->g2n_handovers;
  out_stats->g2n_unsignaled_handovers     = pipe->g2n_unsignaled_handovers;
  out_stats->n2g_handovers                = pipe->n2g_handovers;
  out_stats->n2g_unsignaled_handovers     = pipe->n2g_unsignaled_handovers;
  out_stats->serial_fallback_dispatches   = pipe->serial_fallback_dispatches;
  out_stats->canceled_pending_drains      = pipe->canceled_pending_drains;
  out_stats->completed_drains             = pipe->completed_drains;
  out_stats->premature_reuse_rejections   = pipe->premature_reuse_rejections;
  out_stats->premature_destroy_rejections = pipe->premature_destroy_rejections;
  out_stats->stale_completion_rejections  = pipe->stale_completion_rejections;
  out_stats->sync_fds_imported            = pipe->sync_fds_imported;
  out_stats->sync_fds_closed              = pipe->sync_fds_closed;
  std::snprintf(out_stats->accelerator_name, sizeof(out_stats->accelerator_name), "%s",
                pipe->accelerator_name);

  for (const fs_ahb_ring_slot& slot : pipe->slots) {
    if (slot.state == FS_AHB_SLOT_IDLE) {
      out_stats->idle_slots++;
    } else if (slot.state == FS_AHB_SLOT_GPU_INFLIGHT) {
      out_stats->gpu_inflight_slots++;
    } else if (slot.state == FS_AHB_SLOT_NPU_INFLIGHT) {
      out_stats->npu_inflight_slots++;
    } else if (slot.state == FS_AHB_SLOT_CANCELED_DRAINING) {
      out_stats->canceled_draining_slots++;
    }
  }
  return FS_OK;
}

const char* fs_ahb_nnapi_mode_name(fs_ahb_nnapi_mode_t mode) {
  switch (mode) {
    case FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD: return "ASYNC_SYNC_FD";
    case FS_AHB_NNAPI_MODE_SERIAL_FALLBACK: return "SERIAL_FALLBACK";
    default: return "UNKNOWN";
  }
}

const char* fs_ahb_nnapi_slot_state_name(fs_ahb_nnapi_slot_state_t state) {
  switch (state) {
    case FS_AHB_SLOT_UNPINNED: return "UNPINNED";
    case FS_AHB_SLOT_IDLE: return "IDLE";
    case FS_AHB_SLOT_GPU_INFLIGHT: return "GPU_INFLIGHT";
    case FS_AHB_SLOT_NPU_INFLIGHT: return "NPU_INFLIGHT";
    case FS_AHB_SLOT_CANCELED_DRAINING: return "CANCELED_DRAINING";
    default: return "UNKNOWN";
  }
}

} /* extern "C" */
