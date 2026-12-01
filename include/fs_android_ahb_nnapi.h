/*
 * fs_android_ahb_nnapi - Multi-Vendor Stock-Android GPU<->NPU Async Pipeline
 * (AHardwareBuffer GPU_DATA_BUFFER + 1x1 CONV_2D / FC NNAPI + sync_file)
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room public Android NDK (API 29+) interface for unrooted untrusted_app
 * workloads combining Vulkan GPU compute and multi-vendor NNAPI accelerators
 * (Google Tensor EdgeTPU, Qualcomm Snapdragon Hexagon HTP/DSP, MediaTek APU)
 * over pre-pinned DEVICE_ONLY AHardwareBuffers and sync_file fences.
 *
 * Design invariants:
 *   - Upfront AHardwareBuffer ring pinning before hot-loop entry:
 *     hot_loop_ahb_allocs == 0, hot_loop_ahb_locks == 0,
 *     hot_loop_dmabuf_sync_ioctls == 0.
 *   - Pinning != Synchronization: canceled in-flight slots enter
 *     FS_AHB_SLOT_CANCELED_DRAINING and stay quarantined until late hardware
 *     fences signal; strict sync_file fd ownership with zero leaks on error
 *     or cancellation.
 *   - Multi-vendor NPU discovery & op-lowering selector (bit-identical NHWC/OHWI
 *     1x1 CONV_2D vs 2D FULLY_CONNECTED) packed for memfd_create +
 *     ANeuralNetworksModel_setOperandValueFromMemory.
 *   - Runtime dlopen(libandroid.so / libneuralnetworks.so) on Android, plus an
 *     optional caller-supplied public QNN HTP runtime dlopen hook (zero vendor
 *     binaries bundled) and graceful serial fallback when no NPU accelerator is
 *     present; injectable ops vtable for deterministic host verification.
 *   - Pure C11/C++17 ABI; leaves include/freesched.h untouched.
 */
#ifndef FS_ANDROID_AHB_NNAPI_H_
#define FS_ANDROID_AHB_NNAPI_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public Android NDK AHardwareBuffer usage flags (API 29+). */
#define FS_AHB_USAGE_CPU_READ_OFTEN   0x00000003ULL
#define FS_AHB_USAGE_CPU_WRITE_OFTEN  0x00000030ULL
#define FS_AHB_USAGE_CPU_ANY_MASK     0x000000FFULL
#define FS_AHB_USAGE_GPU_SAMPLED_IMG  0x00000100ULL
#define FS_AHB_USAGE_GPU_DATA_BUFFER  0x01000000ULL

#define FS_AHB_RING_SLOTS_DEFAULT     2u
#define FS_AHB_RING_MAX_SLOTS         8u
#define FS_AHB_ACCEL_NAME_CAP         64u
#define FS_AHB_MAX_DISCOVERED_DEVICES 16u
#define FS_NNAPI_DEFAULT_MAX_SPATIAL  16384u

typedef enum fs_ahb_nnapi_mode {
  FS_AHB_NNAPI_MODE_ASYNC_SYNC_FD   = 0, /* startComputeWithDependencies + sync_file */
  FS_AHB_NNAPI_MODE_SERIAL_FALLBACK = 1  /* graceful fallback when no NPU / sync_fd */
} fs_ahb_nnapi_mode_t;

typedef enum fs_ahb_npu_vendor {
  FS_AHB_NPU_VENDOR_NONE          = 0,
  FS_AHB_NPU_VENDOR_GOOGLE_EDGETPU = 1, /* google-edgetpu */
  FS_AHB_NPU_VENDOR_QUALCOMM_HTP  = 2, /* qti-htp, qti-dsp, qti-default, QNN HTP */
  FS_AHB_NPU_VENDOR_MEDIATEK_APU  = 3, /* mtk-neuron, mtk-mdla */
  FS_AHB_NPU_VENDOR_GENERIC_NNAPI = 4  /* other NNAPI ACCELERATOR device */
} fs_ahb_npu_vendor_t;

typedef enum fs_ahb_npu_backend {
  FS_AHB_BACKEND_AUTO            = 0, /* auto-select best available accelerator */
  FS_AHB_BACKEND_NNAPI_SYNC_FD   = 1, /* NNAPI startComputeWithDependencies + sync_file */
  FS_AHB_BACKEND_QNN_HTP_DLOPEN  = 2, /* optional caller-supplied public QNN HTP dlopen */
  FS_AHB_BACKEND_SERIAL_FALLBACK = 3  /* graceful serial fallback */
} fs_ahb_npu_backend_t;

typedef enum fs_nnapi_op_lowering {
  FS_NNAPI_LOWERING_AUTO            = 0, /* vendor-profile optimal lowering */
  FS_NNAPI_LOWERING_CONV1X1         = 1, /* NHWC [1,H,W,C] + OHWI 1x1 CONV_2D */
  FS_NNAPI_LOWERING_FULLY_CONNECTED = 2  /* 2D [S,C] FULLY_CONNECTED */
} fs_nnapi_op_lowering_t;

typedef enum fs_ahb_nnapi_slot_state {
  FS_AHB_SLOT_UNPINNED          = 0,
  FS_AHB_SLOT_IDLE              = 1,
  FS_AHB_SLOT_GPU_INFLIGHT      = 2,
  FS_AHB_SLOT_NPU_INFLIGHT      = 3,
  FS_AHB_SLOT_CANCELED_DRAINING = 4
} fs_ahb_nnapi_slot_state_t;

typedef enum fs_ahb_nnapi_activation {
  FS_AHB_ACT_NONE = 0,
  FS_AHB_ACT_RELU = 1
} fs_ahb_nnapi_activation_t;

/* Discovered NNAPI / NPU device metadata from vendor-agnostic enumeration. */
typedef struct fs_ahb_npu_device_info {
  char                   name[FS_AHB_ACCEL_NAME_CAP];
  int32_t                nnapi_device_type; /* 4=ACCELERATOR, 3=GPU, 2=CPU */
  fs_ahb_npu_vendor_t    vendor;
  fs_nnapi_op_lowering_t preferred_lowering;
  int                    priority_rank;
  int                    supports_sync_fd;
} fs_ahb_npu_device_info_t;

/*
 * 2-op FFN/linear block lowered to two NHWC 1x1 CONV_2D (or 2D FULLY_CONNECTED) ops:
 *   Op 1: [1, nhwc_h, nhwc_w, d_in]  * W1_OHWI[d_mid, 1, 1, d_in]  + b1 -> mid_activation
 *   Op 2: [1, nhwc_h, nhwc_w, d_mid] * W2_OHWI[d_out, 1, 1, d_mid] + b2 -> out_activation
 * where nhwc_h * nhwc_w == seq_len.
 */
typedef struct fs_nnapi_ffn_conv1x1_spec {
  uint32_t                  seq_len;
  uint32_t                  d_in;
  uint32_t                  d_mid;
  uint32_t                  d_out;
  uint32_t                  nhwc_h;
  uint32_t                  nhwc_w;
  fs_ahb_nnapi_activation_t mid_activation;
  fs_ahb_nnapi_activation_t out_activation;
} fs_nnapi_ffn_conv1x1_spec_t;

/*
 * Contiguous 16-byte-aligned OHWI / row-major weight blob ready for memfd_create +
 * ANeuralNetworksMemory_createFromFd + setOperandValueFromMemory.
 */
typedef struct fs_nnapi_conv1x1_packed {
  fs_nnapi_ffn_conv1x1_spec_t spec;
  float*                      host_blob;
  size_t                      total_bytes;
  size_t                      w1_offset_bytes;
  size_t                      w1_size_bytes;
  size_t                      b1_offset_bytes;
  size_t                      b1_size_bytes;
  size_t                      w2_offset_bytes;
  size_t                      w2_size_bytes;
  size_t                      b2_offset_bytes;
  size_t                      b2_size_bytes;
  int                         weight_memfd; /* owned fd >= 0 if created, else -1 */
} fs_nnapi_conv1x1_packed_t;

/*
 * Injectable NDK / NNAPI / sync_file operations vtable.
 * Pass NULL to fs_ahb_nnapi_pipeline_create() to use the built-in stock-Android
 * runtime dlopen(libandroid.so / libneuralnetworks.so) backend on __ANDROID__
 * or the clean-room serial fallback backend on non-Android hosts.
 */
typedef struct fs_ahb_nnapi_ops {
  void* user_data;

  fs_status_t (*probe_npu_accelerator)(void*  user_data,
                                       int*   out_has_npu,
                                       int*   out_supports_sync_fd,
                                       char*  out_accel_name,
                                       size_t accel_name_cap);

  /* Optional multi-vendor NNAPI device enumeration (takes precedence over probe_npu_accelerator). */
  fs_status_t (*enumerate_npu_devices)(void*                     user_data,
                                       fs_ahb_npu_device_info_t* out_devs,
                                       uint32_t                  max_devs,
                                       uint32_t*                 out_count);

  /* Optional caller-supplied public QNN HTP runtime dlopen probe. */
  fs_status_t (*probe_qnn_htp_dlopen)(void*       user_data,
                                      const char* lib_path,
                                      int*        out_available,
                                      int*        out_supports_sync_fd,
                                      char*       out_name,
                                      size_t      name_cap);

  fs_status_t (*ahb_alloc)(void*    user_data,
                           size_t   bytes,
                           uint64_t usage_flags,
                           void**   out_ahb);
  void (*ahb_release)(void* user_data, void* ahb);
  fs_status_t (*ahb_lock)(void* user_data, void* ahb, uint64_t usage_flags, void** out_ptr);
  fs_status_t (*ahb_unlock)(void* user_data, void* ahb);

  fs_status_t (*nnapi_compile_ffn_conv1x1)(void*                              user_data,
                                           const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                           const fs_nnapi_conv1x1_packed_t*   packed,
                                           int                                use_npu_accelerator,
                                           void**                             out_compiled);

  /* Optional extended compiler receiving target device name and selected op lowering. */
  fs_status_t (*nnapi_compile_ffn_ex)(void*                              user_data,
                                      const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                      const fs_nnapi_conv1x1_packed_t*   packed,
                                      const char*                        target_device_name,
                                      fs_nnapi_op_lowering_t             lowering,
                                      int                                use_npu_accelerator,
                                      void**                             out_compiled);

  void (*nnapi_free_compiled)(void* user_data, void* compiled);

  /*
   * Starts async NNAPI compute waiting on wait_sync_fd (borrowed; caller retains
   * wait_sync_fd ownership and closes it when done/drained, or callback dups if
   * needed). Returns an owned out_done_sync_fd (>= 0 for async, -1 for serial)
   * and optional out_event_handle for ANeuralNetworksEvent_wait/free.
   */
  fs_status_t (*nnapi_start_compute_with_deps)(void*  user_data,
                                               void*  compiled,
                                               void*  in_ahb,
                                               void*  out_ahb,
                                               int    wait_sync_fd,
                                               int    async_mode,
                                               int*   out_done_sync_fd,
                                               void** out_event_handle);

  fs_status_t (*nnapi_wait_event)(void* user_data, void* event_handle, uint32_t timeout_ms);
  void (*nnapi_free_event)(void* user_data, void* event_handle);

  /* Non-blocking/timed sync_file poll (timeout_ms == 0 checks unsignaled handover). */
  fs_status_t (*sync_fd_poll)(void* user_data, int sync_fd, uint32_t timeout_ms, int* out_signaled);
  void (*sync_fd_close)(void* user_data, int sync_fd);

  /* Optional hook used to assert zero DMA_BUF_IOCTL_SYNC calls in hot loop. */
  fs_status_t (*dmabuf_sync_ioctl)(void* user_data, void* ahb, uint32_t flags);
} fs_ahb_nnapi_ops_t;

typedef struct fs_ahb_nnapi_config {
  uint32_t                    struct_size;
  uint32_t                    slot_count;
  size_t                      input_bytes;
  size_t                      output_bytes;
  uint64_t                    ahb_usage;
  int                         require_device_only;
  int                         allow_serial_fallback;
  fs_nnapi_ffn_conv1x1_spec_t ffn_spec;
  fs_ahb_npu_vendor_t         preferred_vendor;
  fs_ahb_npu_backend_t        preferred_backend;
  fs_nnapi_op_lowering_t      op_lowering;
  const char*                 qnn_htp_lib_path; /* optional caller-bundled public QNN HTP .so */
} fs_ahb_nnapi_config_t;

typedef struct fs_ahb_nnapi_token {
  uint32_t slot_index;
  uint64_t generation;
  uint64_t token_id;
  int      g2n_sync_fd;
  int      n2g_sync_fd;
  int      canceled;
} fs_ahb_nnapi_token_t;

typedef struct fs_ahb_nnapi_stats {
  fs_ahb_nnapi_mode_t    active_mode;
  fs_ahb_npu_vendor_t    active_vendor;
  fs_ahb_npu_backend_t   active_backend;
  fs_nnapi_op_lowering_t active_lowering;
  uint32_t               discovered_device_count;
  int                    npu_accelerator_found;
  int                    sync_fd_async_supported;
  int                    hot_loop_active;
  uint32_t               slot_count;
  uint32_t               idle_slots;
  uint32_t               gpu_inflight_slots;
  uint32_t               npu_inflight_slots;
  uint32_t               canceled_draining_slots;
  uint64_t               upfront_ahb_allocs;
  uint64_t               upfront_ahb_releases;
  uint64_t               hot_loop_ahb_allocs;
  uint64_t               hot_loop_ahb_locks;
  uint64_t               hot_loop_dmabuf_sync_ioctls;
  uint64_t               hot_loop_guard_rejections;
  uint64_t               gpu_submissions;
  uint64_t               npu_submissions;
  uint64_t               completed_frames;
  uint64_t               overlapped_dispatches;
  uint64_t               g2n_handovers;
  uint64_t               g2n_unsignaled_handovers;
  uint64_t               n2g_handovers;
  uint64_t               n2g_unsignaled_handovers;
  uint64_t               serial_fallback_dispatches;
  uint64_t               canceled_pending_drains;
  uint64_t               completed_drains;
  uint64_t               premature_reuse_rejections;
  uint64_t               premature_destroy_rejections;
  uint64_t               stale_completion_rejections;
  uint64_t               sync_fds_imported;
  uint64_t               sync_fds_closed;
  char                   accelerator_name[FS_AHB_ACCEL_NAME_CAP];
} fs_ahb_nnapi_stats_t;

typedef struct fs_ahb_nnapi_pipeline fs_ahb_nnapi_pipeline_t;

/* -------------------------------------------------------------------------
 * Multi-vendor NPU discovery, classification & op-lowering helpers
 * ------------------------------------------------------------------------- */

fs_ahb_npu_vendor_t fs_ahb_classify_npu_device(const char*             device_name,
                                               int*                    out_priority_rank,
                                               fs_nnapi_op_lowering_t* out_preferred_lowering);

fs_status_t fs_ahb_select_npu_device(const fs_ahb_npu_device_info_t* devs,
                                     uint32_t                        count,
                                     fs_ahb_npu_vendor_t             preferred_vendor,
                                     uint32_t*                       out_selected_index);

fs_nnapi_op_lowering_t fs_ahb_resolve_op_lowering(fs_ahb_npu_vendor_t                vendor,
                                                  fs_nnapi_op_lowering_t             requested,
                                                  const fs_nnapi_ffn_conv1x1_spec_t* spec);

fs_status_t fs_ahb_nnapi_discover_devices(const fs_ahb_nnapi_ops_t* ops_or_null,
                                          fs_ahb_npu_device_info_t* out_devs,
                                          uint32_t                  max_devs,
                                          uint32_t*                 out_count);

/* -------------------------------------------------------------------------
 * 1x1 CONV_2D / FULLY_CONNECTED NHWC/OHWI FFN lowering helpers
 * ------------------------------------------------------------------------- */

fs_status_t fs_nnapi_ffn_plan_conv1x1(uint32_t                     seq_len,
                                      uint32_t                     d_in,
                                      uint32_t                     d_mid,
                                      uint32_t                     d_out,
                                      uint32_t                     max_spatial_dim,
                                      fs_nnapi_ffn_conv1x1_spec_t* out_spec);

fs_status_t fs_nnapi_ffn_pack_conv1x1_weights(const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                              const float*                       w1_row_major,
                                              const float*                       b1,
                                              const float*                       w2_row_major,
                                              const float*                       b2,
                                              int                                create_memfd,
                                              fs_nnapi_conv1x1_packed_t*         out_packed);

void fs_nnapi_conv1x1_packed_destroy(fs_nnapi_conv1x1_packed_t* packed);

fs_status_t fs_nnapi_ffn_eval_conv1x1_ref(const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                          const fs_nnapi_conv1x1_packed_t*   packed,
                                          const float*                       nhwc_input,
                                          float*                             nhwc_output);

fs_status_t fs_nnapi_ffn_eval_ref(const fs_nnapi_ffn_conv1x1_spec_t* spec,
                                  const fs_nnapi_conv1x1_packed_t*   packed,
                                  fs_nnapi_op_lowering_t             lowering,
                                  const float*                       input,
                                  float*                             output);

/* -------------------------------------------------------------------------
 * Pre-pinned AHardwareBuffer 2-slot ring & async sync_file orchestrator
 * ------------------------------------------------------------------------- */

fs_ahb_nnapi_config_t fs_ahb_nnapi_config_default(void);

fs_status_t fs_ahb_nnapi_pipeline_create(const fs_ahb_nnapi_config_t*     cfg,
                                         const fs_nnapi_conv1x1_packed_t* packed_weights,
                                         const fs_ahb_nnapi_ops_t*        ops_or_null,
                                         fs_ahb_nnapi_pipeline_t**        out_pipe);

fs_status_t fs_ahb_nnapi_pipeline_destroy(fs_ahb_nnapi_pipeline_t* pipe);

fs_status_t fs_ahb_nnapi_pipeline_enter_hot_loop(fs_ahb_nnapi_pipeline_t* pipe);
fs_status_t fs_ahb_nnapi_pipeline_exit_hot_loop(fs_ahb_nnapi_pipeline_t* pipe);

fs_status_t fs_ahb_nnapi_acquire_slot(fs_ahb_nnapi_pipeline_t* pipe, uint32_t* out_slot_index);

fs_status_t fs_ahb_nnapi_slot_handles(const fs_ahb_nnapi_pipeline_t* pipe,
                                      uint32_t                       slot_index,
                                      void**                         out_in_ahb,
                                      void**                         out_out_ahb);

fs_ahb_nnapi_slot_state_t fs_ahb_nnapi_slot_state(const fs_ahb_nnapi_pipeline_t* pipe,
                                                  uint32_t                       slot_index);

uint64_t fs_ahb_nnapi_slot_generation(const fs_ahb_nnapi_pipeline_t* pipe, uint32_t slot_index);

/*
 * Submits Vulkan GPU producer stage on an IDLE slot.
 * Takes ownership of g2n_sync_fd (>= 0) on FS_OK and closes it once hardware
 * drains (on failure, caller retains ownership of g2n_sync_fd); pass -1 when
 * operating in serial/sync fallback mode.
 */
fs_status_t fs_ahb_nnapi_submit_gpu_stage(fs_ahb_nnapi_pipeline_t* pipe,
                                          uint32_t                 slot_index,
                                          int                      g2n_sync_fd,
                                          fs_ahb_nnapi_token_t*    out_tok);

/*
 * Hands off a GPU_INFLIGHT slot to NNAPI startComputeWithDependencies using the
 * slot's g2n_sync_fd. On success, out_n2g_sync_fd receives the pipeline-owned
 * completion sync_file fd (>= 0 in async mode, -1 in serial mode).
 */
fs_status_t fs_ahb_nnapi_handoff_gpu_to_npu(fs_ahb_nnapi_pipeline_t* pipe,
                                            fs_ahb_nnapi_token_t*    tok,
                                            int*                     out_n2g_sync_fd);

/*
 * Cancels an in-flight slot without premature reuse or unpin: transitions slot
 * to FS_AHB_SLOT_CANCELED_DRAINING until fs_ahb_nnapi_complete_slot() drains
 * the late hardware fence.
 */
fs_status_t fs_ahb_nnapi_cancel_slot(fs_ahb_nnapi_pipeline_t* pipe, fs_ahb_nnapi_token_t* tok);

/*
 * Waits for hardware fence/event drain outside the pipeline mutex, then retires
 * the slot back to IDLE and closes all owned sync_file fds. Never retires on
 * FS_ERR_TIMEOUT.
 */
fs_status_t fs_ahb_nnapi_complete_slot(fs_ahb_nnapi_pipeline_t* pipe,
                                       fs_ahb_nnapi_token_t*    tok,
                                       uint32_t                 timeout_ms,
                                       fs_status_t              completion_status);

/*
 * Explicit guarded CPU lock / DMA-BUF sync entrypoints. Both fail closed when
 * DEVICE_ONLY or hot-loop mode is active, enforcing hot_loop_ahb_locks == 0
 * and hot_loop_dmabuf_sync_ioctls == 0.
 */
fs_status_t fs_ahb_nnapi_guarded_ahb_lock(fs_ahb_nnapi_pipeline_t* pipe,
                                          uint32_t                 slot_index,
                                          int                      is_output,
                                          uint64_t                 usage_flags,
                                          void**                   out_ptr);

fs_status_t fs_ahb_nnapi_guarded_dmabuf_sync(fs_ahb_nnapi_pipeline_t* pipe,
                                             uint32_t                 slot_index,
                                             int                      is_output,
                                             uint32_t                 sync_flags);

fs_status_t fs_ahb_nnapi_pipeline_get_stats(const fs_ahb_nnapi_pipeline_t* pipe,
                                            fs_ahb_nnapi_stats_t*          out_stats);

const char* fs_ahb_nnapi_mode_name(fs_ahb_nnapi_mode_t mode);
const char* fs_ahb_nnapi_slot_state_name(fs_ahb_nnapi_slot_state_t state);
const char* fs_ahb_npu_vendor_name(fs_ahb_npu_vendor_t vendor);
const char* fs_ahb_npu_backend_name(fs_ahb_npu_backend_t backend);
const char* fs_nnapi_op_lowering_name(fs_nnapi_op_lowering_t lowering);

#ifdef __cplusplus
}
#endif

#endif /* FS_ANDROID_AHB_NNAPI_H_ */
