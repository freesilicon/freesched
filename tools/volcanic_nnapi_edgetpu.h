/*
 * volcanic_nnapi_edgetpu - Clean-room NNAPI accelerator stage for the
 * multi-layer GPU<->EdgeTPU token decode loop (tools/volcanic_tpu_token_loop_bench.cpp).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Runtime dlopen(libneuralnetworks.so / libandroid.so / libnativewindow.so)
 * only; nothing vendor-specific is linked or bundled. Per transformer layer it
 * compiles one TENSOR_QUANT8_ASYMM NHWC 1x1 CONV_2D (the same lowering as
 * src/fs_android_ahb_nnapi.cpp) pinned to a single NNAPI ACCELERATOR device
 * (google-edgetpu preferred via fs_ahb_classify_npu_device) and runs it:
 *   - host-staged : ANeuralNetworksExecution_setInput/setOutput host pointers
 *                   + synchronous ANeuralNetworksExecution_compute;
 *   - zero-copy   : ANeuralNetworksMemory over the shared buffer
 *                   (AHardwareBuffer BLOB GPU_DATA_BUFFER, or the DMA-BUF fd)
 *                   + ANeuralNetworksExecution_startComputeWithDependencies,
 *                   with an optional ANeuralNetworksEvent_createFromSyncFenceFd
 *                   dependency and an output sync fence fd
 *                   (ANeuralNetworksEvent_getSyncFenceFd).
 * Off Android every entry point reports unavailable.
 */
#ifndef FREESCHED_VOLCANIC_NNAPI_EDGETPU_H_
#define FREESCHED_VOLCANIC_NNAPI_EDGETPU_H_

#include "fs_android_ahb_nnapi.h"
#include "volcanic_token_loop_util.h"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace fs_tokloop {

/* Outstanding NNAPI objects of one hop; released only after completion is observed. */
struct NnInflight {
  void* execution = nullptr; /* owned only when !reusable */
  void* dep_event = nullptr;
  void* out_event = nullptr;
  double unfenced_wait_us = 0.0; /* ANeuralNetworksEvent_wait inside start() when the driver lacks fenced execution */
  double dep_event_create_us = 0.0; /* ANeuralNetworksEvent_createFromSyncFenceFd, outside the submission timer */
};

/*
 * Fenced DMA-BUF policy. On Tensor G6 the shared google-edgetpu NNAPI HAL
 * crashed (and was restarted by init) on the FIRST
 * ANeuralNetworksExecution_startComputeWithDependencies whose operands were
 * ANeuralNetworksMemory_createFromFd(dmabuf_fd) memories. Retiring pool slots
 * afterwards cannot undo a crash of a system-wide service, so the combination
 * EdgeTPU device x dmabuf_fd memory x fenced execution is refused BEFORE any
 * dispatch, unless the operator explicitly opts into the
 * --allow-edgetpu-dmabuf-fenced-probe debug probe.
 */
inline bool nnapi_device_is_edgetpu(const char* name) {
  if (!name) return false;
  std::string low(name);
  for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return low.find("edgetpu") != std::string::npos;
}

#define FS_NN_FENCED_DMABUF_BLOCKED "nnapi_fenced_dmabuf_unavailable_on_edgetpu"
#define FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW "nnapi_fenced_feature_level_below_30"
#define FS_NN_FENCED_NON_ACCELERATOR "nnapi_fenced_non_accelerator_device"

/*
 * Android NNAPI native fenced execution (IDevice::executeFenced) requires
 * ANEURALNETWORKS_FEATURE_LEVEL_4 (30, Android 11 / NNAPI HAL 1.3+) on a
 * non-CPU accelerator. On devices below feature level 30,
 * ANeuralNetworksExecution_startComputeWithDependencies() falls back to an
 * unbounded synchronous sync_wait() on incoming dependency fences, which would
 * bypass our bounded r_iif timeout. Refuse fenced dispatch whenever feature
 * level is unavailable (< 0) or < 30, or when the device is not an accelerator.
 */
static constexpr int64_t kNnapiFeatureLevel4 = 30;
static constexpr int32_t kNnapiDeviceTypeCpu = 2;
static constexpr int32_t kNnapiDeviceTypeAccelerator = 4;

inline bool nnapi_device_supports_native_fenced(int32_t device_type, int64_t feature_level) {
  return device_type == kNnapiDeviceTypeAccelerator && feature_level >= kNnapiFeatureLevel4;
}

inline const char* nnapi_fenced_feature_level_block_reason(int32_t device_type, int64_t feature_level) {
  if (device_type != kNnapiDeviceTypeAccelerator) return FS_NN_FENCED_NON_ACCELERATOR;
  if (feature_level < kNnapiFeatureLevel4) return FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW;
  return nullptr;
}

/* nullptr when fenced execution may be dispatched; otherwise the stable skip/refusal reason. */
inline const char* nnapi_fenced_dmabuf_block_reason(const char* device, bool dmabuf_mem, bool allow_edgetpu_probe) {
  if (!dmabuf_mem || allow_edgetpu_probe || !nnapi_device_is_edgetpu(device)) return nullptr;
  return FS_NN_FENCED_DMABUF_BLOCKED;
}

/* JSON label of the policy for a (device, memory, flag) combination. */
inline const char* nnapi_fenced_dmabuf_policy(const char* device, bool dmabuf_mem, bool allow_edgetpu_probe) {
  if (!dmabuf_mem) return "not_applicable_ahb";
  if (!nnapi_device_is_edgetpu(device)) return "allowed_non_edgetpu";
  return allow_edgetpu_probe ? "allowed_edgetpu_debug_probe" : "blocked_edgetpu_before_dispatch";
}

class NnEdgeTpu {
 public:
  NnEdgeTpu() = default;
  ~NnEdgeTpu() {
    if (!abandoned_) shutdown();
  }
  NnEdgeTpu(const NnEdgeTpu&) = delete;
  NnEdgeTpu& operator=(const NnEdgeTpu&) = delete;

  /*
   * Marks in-flight NNAPI work as unproven (fence timeout or unreleased queue
   * gate). Preserves every execution, compilation, model, memory, and event
   * through process exit so freeing a compilation cannot race an in-flight
   * reusable execution.
   */
  void abandon_in_flight() { abandoned_ = true; }
  bool abandoned() const { return abandoned_; }

  bool        ready() const { return ready_; }
  const char* device_name() const { return dev_name_.c_str(); }
  int32_t     device_type() const { return dev_type_; }
  int64_t     device_feature_level() const { return dev_feature_level_; }
  bool        reusable() const { return reusable_; }
  bool        fenced_api() const { return fenced_api_; }
  const char* fenced_feature_level_block_reason() const {
    return nnapi_fenced_feature_level_block_reason(dev_type_, dev_feature_level_);
  }
  /*
   * Records the shared-tensor memory kind before any fenced dispatch. With
   * dmabuf_fd memory on an EdgeTPU device, start() refuses every hop before
   * calling into NNAPI unless allow_edgetpu_probe is set.
   */
  void set_fenced_memory(bool dmabuf_mem, bool allow_edgetpu_probe) {
    dmabuf_mem_ = dmabuf_mem;
    allow_edgetpu_dmabuf_probe_ = allow_edgetpu_probe;
  }
  const char* fenced_block_reason() const {
    return nnapi_fenced_dmabuf_block_reason(dev_name_.c_str(), dmabuf_mem_, allow_edgetpu_dmabuf_probe_);
  }
  const char* fenced_policy() const {
    return nnapi_fenced_dmabuf_policy(dev_name_.c_str(), dmabuf_mem_, allow_edgetpu_dmabuf_probe_);
  }
  uint64_t exec_start_calls() const { return exec_start_calls_; }
  uint64_t fenced_refusals() const { return fenced_refusals_; }

  /*
   * Zero-copy fenced start of layer l. dep_fd (borrowed, may be -1) becomes an
   * in-kernel dependency via ANeuralNetworksEvent_createFromSyncFenceFd.
   * *out_done_fd receives an owned completion sync fence fd, or -1 when the
   * driver completed the execution before returning (unfenced fallback).
   * *block_us reports the wall time spent inside the
   * ANeuralNetworksExecution_startComputeWithDependencies call only (identical
   * interval with or without a dependency); dependency-event creation is
   * reported separately in inf->dep_event_create_us.
   */
  bool start(uint32_t l, int dep_fd, int* out_done_fd, NnInflight* inf, double* block_us, bool* unfenced,
             std::string* err) {
    *out_done_fd = -1;
    *unfenced = false;
    *block_us = 0.0;
    *inf = NnInflight{};
    if (abandoned_) {
      *err = "NNAPI abandoned after unproven in-flight work";
      return false;
    }
    /* Refused before ANY NNAPI call (no execution, no event, no dispatch). */
    if (const char* why = fenced_block_reason()) {
      ++fenced_refusals_;
      *err = std::string(why) + ": fenced execution with dmabuf_fd memory on " + dev_name_ +
             " is refused before dispatch (it crashed the shared EdgeTPU HAL); use AHB memory or "
             "--allow-edgetpu-dmabuf-fenced-probe";
      return false;
    }
    if (const char* why = fenced_feature_level_block_reason()) {
      *err = std::string(why) + ": NNAPI device " + dev_name_ + " (type=" + std::to_string(dev_type_) +
             ", feature_level=" + std::to_string(dev_feature_level_) +
             ") lacks native fenced execution (requires ACCELERATOR and feature_level >= 30)";
      return false;
    }
    if (!fenced_api_) {
#if defined(__ANDROID__)
      *err = "NNAPI fenced execution API unavailable";
#else
      *err = "NNAPI requires Android";
#endif
      return false;
    }
    void* ex = nullptr;
    if (!acquire_exec(l, &ex, inf)) {
      *err = "ANeuralNetworksExecution(zero-copy) setup failed";
      return false;
    }
    const void* deps[1] = {nullptr};
    uint32_t nd = 0u;
    if (dep_fd >= 0) {
      const auto td = std::chrono::steady_clock::now();
      const int erc = event_from_fd_(dep_fd, &inf->dep_event);
      const double dep_us = us_between(td, std::chrono::steady_clock::now());
      if (erc != kNoError || !inf->dep_event) {
        *err = "ANeuralNetworksEvent_createFromSyncFenceFd failed";
        release(inf);
        return false;
      }
      inf->dep_event_create_us = dep_us;
      deps[0] = inf->dep_event;
      nd = 1u;
    }
    /* Timer brackets exactly the submission call, so every arm reports the same interval. */
    ++exec_start_calls_;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = exec_start_deps_(ex, nd ? deps : nullptr, nd, 0u, &inf->out_event);
    *block_us = us_between(t0, std::chrono::steady_clock::now());
    if (rc != kNoError || !inf->out_event) {
      *err = "ANeuralNetworksExecution_startComputeWithDependencies failed (rc=" + std::to_string(rc) + ")";
      release(inf);
      return false;
    }
    int fd = -1;
    if (event_get_fd_(inf->out_event, &fd) == kNoError && fd >= 0) {
      *out_done_fd = fd;
    } else {
      /* Driver without fenced execution: the runtime finished the work synchronously. */
      *unfenced = true;
      const auto tw = std::chrono::steady_clock::now();
      const int wrc = event_wait_ ? event_wait_(inf->out_event) : kNoError;
      inf->unfenced_wait_us = us_between(tw, std::chrono::steady_clock::now());
      if (wrc != kNoError) {
        *err = "ANeuralNetworksEvent_wait reported an execution error";
        release(inf);
        return false;
      }
    }
    return true;
  }

  /* Frees hop objects; only call once the hop's completion has been observed. */
  void release(NnInflight* inf) {
    if (abandoned_) {
      *inf = NnInflight{};
      return;
    }
    if (inf->out_event && event_free_) event_free_(inf->out_event);
    if (inf->dep_event && event_free_) event_free_(inf->dep_event);
    if (inf->execution && exec_free_) exec_free_(inf->execution);
    *inf = NnInflight{};
  }

  /* Blocks until a started hop finished (error-path drain before release()). */
  void wait_done(NnInflight* inf) {
    if (inf->out_event && event_wait_) (void)event_wait_(inf->out_event);
  }

  /*
   * Execution status of a hop whose completion fence was already observed. A
   * sync fence can signal while the NNAPI completion callback reports a failed
   * execution; ANeuralNetworksEvent_free() would silently drop that status, so
   * every fenced hop must pass this check before release().
   */
  bool check_done(NnInflight* inf, std::string* err) {
    if (!inf->out_event) return true;
    if (!event_wait_) {
      *err = "ANeuralNetworksEvent_wait unavailable: cannot verify NNAPI execution status";
      return false;
    }
    const int rc = event_wait_(inf->out_event);
    if (rc != kNoError) {
      *err = "ANeuralNetworksEvent_wait reported an execution error (rc=" + std::to_string(rc) + ")";
      return false;
    }
    return true;
  }

  static double us_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count()) / 1e3;
  }


#if defined(__ANDROID__)
  /* want: "auto" (best ACCELERATOR, google-edgetpu first) or a device-name substring. */
  bool init(const char* want, std::string* err) {
    lib_ = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib_) {
      *err = "dlopen(libneuralnetworks.so) failed";
      return false;
    }
#define FS_NN_SYM(field, name) field = reinterpret_cast<decltype(field)>(dlsym(lib_, name))
    FS_NN_SYM(get_device_count_, "ANeuralNetworks_getDeviceCount");
    FS_NN_SYM(get_device_, "ANeuralNetworks_getDevice");
    FS_NN_SYM(device_get_name_, "ANeuralNetworksDevice_getName");
    FS_NN_SYM(device_get_type_, "ANeuralNetworksDevice_getType");
    FS_NN_SYM(device_get_feature_level_, "ANeuralNetworksDevice_getFeatureLevel");
    FS_NN_SYM(mem_from_fd_, "ANeuralNetworksMemory_createFromFd");
    FS_NN_SYM(mem_from_ahb_, "ANeuralNetworksMemory_createFromAHardwareBuffer");
    FS_NN_SYM(mem_free_, "ANeuralNetworksMemory_free");
    FS_NN_SYM(model_create_, "ANeuralNetworksModel_create");
    FS_NN_SYM(model_free_, "ANeuralNetworksModel_free");
    FS_NN_SYM(model_add_operand_, "ANeuralNetworksModel_addOperand");
    FS_NN_SYM(model_set_val_, "ANeuralNetworksModel_setOperandValue");
    FS_NN_SYM(model_add_op_, "ANeuralNetworksModel_addOperation");
    FS_NN_SYM(model_id_io_, "ANeuralNetworksModel_identifyInputsAndOutputs");
    FS_NN_SYM(model_finish_, "ANeuralNetworksModel_finish");
    FS_NN_SYM(comp_create_for_devs_, "ANeuralNetworksCompilation_createForDevices");
    FS_NN_SYM(comp_set_pref_, "ANeuralNetworksCompilation_setPreference");
    FS_NN_SYM(comp_finish_, "ANeuralNetworksCompilation_finish");
    FS_NN_SYM(comp_free_, "ANeuralNetworksCompilation_free");
    FS_NN_SYM(exec_create_, "ANeuralNetworksExecution_create");
    FS_NN_SYM(exec_free_, "ANeuralNetworksExecution_free");
    FS_NN_SYM(exec_set_reusable_, "ANeuralNetworksExecution_setReusable");
    FS_NN_SYM(exec_set_in_, "ANeuralNetworksExecution_setInput");
    FS_NN_SYM(exec_set_out_, "ANeuralNetworksExecution_setOutput");
    FS_NN_SYM(exec_set_in_mem_, "ANeuralNetworksExecution_setInputFromMemory");
    FS_NN_SYM(exec_set_out_mem_, "ANeuralNetworksExecution_setOutputFromMemory");
    FS_NN_SYM(exec_compute_, "ANeuralNetworksExecution_compute");
    FS_NN_SYM(exec_start_deps_, "ANeuralNetworksExecution_startComputeWithDependencies");
    FS_NN_SYM(event_from_fd_, "ANeuralNetworksEvent_createFromSyncFenceFd");
    FS_NN_SYM(event_get_fd_, "ANeuralNetworksEvent_getSyncFenceFd");
    FS_NN_SYM(event_wait_, "ANeuralNetworksEvent_wait");
    FS_NN_SYM(event_free_, "ANeuralNetworksEvent_free");
#undef FS_NN_SYM
    if (!get_device_count_ || !get_device_ || !device_get_name_ || !device_get_type_ || !model_create_ ||
        !model_add_operand_ || !model_set_val_ || !model_add_op_ || !model_id_io_ || !model_finish_ ||
        !comp_create_for_devs_ || !comp_finish_ || !exec_create_ || !exec_set_in_ || !exec_set_out_ ||
        !exec_set_in_mem_ || !exec_set_out_mem_ || !exec_compute_ || !mem_free_) {
      *err = "libneuralnetworks.so lacks required API-29 entry points";
      return false;
    }
    const bool fenced_syms = exec_start_deps_ && event_from_fd_ && event_get_fd_ && event_free_;
    uint32_t n = 0u;
    if (get_device_count_(&n) != kNoError || n == 0u) {
      *err = "NNAPI reports no devices";
      return false;
    }
    int best_rank = -1;
    std::string seen;
    for (uint32_t i = 0u; i < n; ++i) {
      void* dev = nullptr;
      const char* nm = nullptr;
      int32_t type = 0;
      if (get_device_(i, &dev) != kNoError || !dev) continue;
      (void)device_get_name_(dev, &nm);
      (void)device_get_type_(dev, &type);
      const std::string name = nm ? nm : "";
      seen += (seen.empty() ? "" : ",") + name;
      if (type != kDeviceAccelerator) continue;
      int rank = 0;
      fs_nnapi_op_lowering_t low = FS_NNAPI_LOWERING_CONV1X1;
      const fs_ahb_npu_vendor_t v = fs_ahb_classify_npu_device(name.c_str(), &rank, &low);
      if (want && std::strcmp(want, "auto") != 0) {
        if (name.find(want) == std::string::npos) continue;
        rank = 1000;
      } else if (v == FS_AHB_NPU_VENDOR_GOOGLE_EDGETPU) {
        rank += 1000;
      }
      if (rank > best_rank) {
        best_rank = rank;
        dev_ = dev;
        dev_name_ = name;
        dev_type_ = type;
      }
    }
    if (!dev_) {
      *err = "no matching NNAPI ACCELERATOR device (seen: " + seen + ")";
      return false;
    }
    dev_feature_level_ = -1;
    if (device_get_feature_level_) {
      int64_t fl = -1;
      if (device_get_feature_level_(dev_, &fl) == kNoError) dev_feature_level_ = fl;
    }
    fenced_api_ = fenced_syms && nnapi_device_supports_native_fenced(dev_type_, dev_feature_level_);
    ready_ = true;
    return true;
  }

  /*
   * Per-layer QUANT8_ASYMM 1x1 CONV_2D: in [1,1,1,d] (qa), filter [d,1,1,d]
   * uint8 = int8 + 128 (scale 1, zp 128), bias int32 zeros (scale qa.scale),
   * out [1,1,1,d] (qy).
   */
  bool compile_layer(const int8_t* w, uint32_t d, const Quant8& qa, const Quant8& qy, std::string* err) {
    Layer ly;
    ly.d = d;
    ly.wq.resize(static_cast<size_t>(d) * d);
    for (size_t i = 0u; i < ly.wq.size(); ++i) ly.wq[i] = static_cast<uint8_t>(static_cast<int>(w[i]) + 128);
    ly.bias.assign(d, 0);
    if (model_create_(&ly.model) != kNoError) {
      *err = "ANeuralNetworksModel_create failed";
      return false;
    }
    const uint32_t in_dims[4] = {1u, 1u, 1u, d};
    const uint32_t w_dims[4] = {d, 1u, 1u, d};
    const uint32_t b_dims[1] = {d};
    const OperandType ops[7] = {
        {kTensorQuant8Asymm, 4u, in_dims, qa.scale, qa.zero_point},
        {kTensorQuant8Asymm, 4u, w_dims, 1.0f, 128},
        {kTensorInt32, 1u, b_dims, qa.scale * 1.0f, 0},
        {kInt32, 0u, nullptr, 0.0f, 0},
        {kInt32, 0u, nullptr, 0.0f, 0},
        {kInt32, 0u, nullptr, 0.0f, 0},
        {kTensorQuant8Asymm, 4u, in_dims, qy.scale, qy.zero_point},
    };
    bool ok = true;
    for (int i = 0; i < 7 && ok; ++i) ok = model_add_operand_(ly.model, &ops[i]) == kNoError;
    const int32_t pad = kPaddingValid, stride = 1, act = kFusedNone;
    ok = ok && model_set_val_(ly.model, 1, ly.wq.data(), ly.wq.size()) == kNoError &&
         model_set_val_(ly.model, 2, ly.bias.data(), ly.bias.size() * sizeof(int32_t)) == kNoError &&
         model_set_val_(ly.model, 3, &pad, sizeof(pad)) == kNoError &&
         model_set_val_(ly.model, 4, &stride, sizeof(stride)) == kNoError &&
         model_set_val_(ly.model, 5, &act, sizeof(act)) == kNoError;
    const uint32_t conv_in[7] = {0u, 1u, 2u, 3u, 4u, 4u, 5u};
    const uint32_t conv_out[1] = {6u};
    const uint32_t mi[1] = {0u}, mo[1] = {6u};
    ok = ok && model_add_op_(ly.model, kConv2d, 7u, conv_in, 1u, conv_out) == kNoError &&
         model_id_io_(ly.model, 1u, mi, 1u, mo) == kNoError && model_finish_(ly.model) == kNoError;
    if (!ok) {
      free_layer(&ly);
      *err = "NNAPI QUANT8_ASYMM 1x1 CONV_2D model build failed";
      return false;
    }
    const void* devs[1] = {dev_};
    if (comp_create_for_devs_(ly.model, devs, 1u, &ly.comp) != kNoError || !ly.comp) {
      free_layer(&ly);
      *err = "ANeuralNetworksCompilation_createForDevices(" + dev_name_ + ") failed";
      return false;
    }
    if (comp_set_pref_) (void)comp_set_pref_(ly.comp, kPreferSustainedSpeed);
    const int frc = comp_finish_(ly.comp);
    if (frc != kNoError) {
      free_layer(&ly);
      *err = "ANeuralNetworksCompilation_finish on " + dev_name_ + " rejected the QUANT8 1x1 CONV_2D (rc=" +
             std::to_string(frc) + ")";
      return false;
    }
    layers_.push_back(std::move(ly));
    return true;
  }

  /* Wraps a BLOB AHardwareBuffer (borrowed) as NNAPI memory. */
  bool import_ahb(const void* ahb, void** out_mem) {
    *out_mem = nullptr;
    if (!mem_from_ahb_ || !ahb) return false;
    return mem_from_ahb_(ahb, out_mem) == kNoError && *out_mem;
  }
  /* Wraps a DMA-BUF / shareable fd (NNAPI dups it) as NNAPI memory. */
  bool import_fd(int fd, size_t size, void** out_mem) {
    *out_mem = nullptr;
    if (!mem_from_fd_ || fd < 0) return false;
    return mem_from_fd_(size, PROT_READ | PROT_WRITE, fd, 0u, out_mem) == kNoError && *out_mem;
  }
  void free_mem(void* mem) {
    if (abandoned_) return;
    if (mem && mem_free_) mem_free_(mem);
  }

  /*
   * Binds per-layer zero-copy executions (in_mem[l] -> out_mem[l]). Uses
   * reusable executions (API 31+) when available; otherwise executions are
   * created per hop in start().
   */
  bool bind_zero_copy(const std::vector<void*>& in_mem, const std::vector<void*>& out_mem, std::string* err) {
    zc_in_ = in_mem;
    zc_out_ = out_mem;
    reusable_ = exec_set_reusable_ != nullptr;
    for (size_t l = 0u; l < layers_.size() && reusable_; ++l) {
      void* ex = nullptr;
      if (!make_exec(l, true, &ex)) {
        reusable_ = false;
        break;
      }
      layers_[l].zc_exec = ex;
    }
    if (!reusable_) {
      for (Layer& ly : layers_) {
        if (ly.zc_exec) exec_free_(ly.zc_exec);
        ly.zc_exec = nullptr;
      }
      void* probe = nullptr;
      if (!layers_.empty() && !make_exec(0u, false, &probe)) {
        *err = "ANeuralNetworksExecution_setInput/OutputFromMemory rejected the shared buffer";
        return false;
      }
      if (probe) exec_free_(probe);
    }
    return true;
  }

  /* Host-staged synchronous execution of layer l (host pointers). */
  bool compute_host(uint32_t l, const uint8_t* in, uint8_t* out, std::string* err) {
    Layer& ly = layers_[l];
    void* ex = nullptr;
    if (exec_create_(ly.comp, &ex) != kNoError || !ex) {
      *err = "ANeuralNetworksExecution_create failed";
      return false;
    }
    const bool ok = exec_set_in_(ex, 0, nullptr, in, ly.d) == kNoError &&
                    exec_set_out_(ex, 0, nullptr, out, ly.d) == kNoError && exec_compute_(ex) == kNoError;
    exec_free_(ex);
    if (!ok) *err = "ANeuralNetworksExecution_compute(host-staged) failed";
    return ok;
  }

  /* Frees executions/compilations/models (memories must be freed before shutdown()). */
  void free_layers() {
    if (abandoned_) return;
    for (Layer& ly : layers_) free_layer(&ly);
    layers_.clear();
  }

  void shutdown() {
    if (abandoned_) {
      ready_ = false;
      return;
    }
    free_layers();
    /*
     * libneuralnetworks.so is intentionally never dlclose()d: the NNAPI runtime
     * keeps detached worker threads (fenced/async execution callbacks) parked in
     * pthread_cond_clockwait after every object is freed. Unloading the library
     * unmaps their code and they SIGSEGV during process exit (seen live on
     * Tensor G6 with google-edgetpu). The handle is simply dropped.
     */
    lib_ = nullptr;
    ready_ = false;
  }

 private:
  static constexpr int32_t kInt32 = 1;
  static constexpr int32_t kTensorInt32 = 4;
  static constexpr int32_t kTensorQuant8Asymm = 5;
  static constexpr int32_t kConv2d = 3;
  static constexpr int32_t kFusedNone = 0;
  static constexpr int32_t kPaddingValid = 2;
  static constexpr int32_t kPreferSustainedSpeed = 2;
  static constexpr int32_t kDeviceAccelerator = 4;

  struct OperandType {
    int32_t         type;
    uint32_t        dimensionCount;
    const uint32_t* dimensions;
    float           scale;
    int32_t         zeroPoint;
  };
  struct Layer {
    uint32_t             d = 0u;
    std::vector<uint8_t> wq;
    std::vector<int32_t> bias;
    void*                model = nullptr;
    void*                comp = nullptr;
    void*                zc_exec = nullptr;
  };

  /* Zero-copy execution of layer l: the reusable one, or a per-hop execution owned by inf. */
  bool acquire_exec(uint32_t l, void** out, NnInflight* inf) {
    *out = nullptr;
    if (l >= layers_.size()) return false;
    if (layers_[l].zc_exec) {
      *out = layers_[l].zc_exec;
      return true;
    }
    if (!make_exec(l, false, out)) return false;
    inf->execution = *out;
    return true;
  }

  bool make_exec(size_t l, bool reusable, void** out) {
    *out = nullptr;
    Layer& ly = layers_[l];
    if (l >= zc_in_.size() || l >= zc_out_.size()) return false;
    void* ex = nullptr;
    if (exec_create_(ly.comp, &ex) != kNoError || !ex) return false;
    bool ok = true;
    if (reusable) ok = exec_set_reusable_(ex, true) == kNoError;
    ok = ok && exec_set_in_mem_(ex, 0, nullptr, zc_in_[l], 0u, ly.d) == kNoError &&
         exec_set_out_mem_(ex, 0, nullptr, zc_out_[l], 0u, ly.d) == kNoError;
    if (!ok) {
      exec_free_(ex);
      return false;
    }
    *out = ex;
    return true;
  }

  void free_layer(Layer* ly) {
    if (ly->zc_exec && exec_free_) exec_free_(ly->zc_exec);
    if (ly->comp && comp_free_) comp_free_(ly->comp);
    if (ly->model && model_free_) model_free_(ly->model);
    ly->zc_exec = ly->comp = ly->model = nullptr;
  }

  void* lib_ = nullptr;
  void* dev_ = nullptr;
  std::vector<Layer> layers_;
  std::vector<void*> zc_in_, zc_out_;

  int (*get_device_count_)(uint32_t*) = nullptr;
  int (*get_device_)(uint32_t, void**) = nullptr;
  int (*device_get_name_)(const void*, const char**) = nullptr;
  int (*device_get_type_)(const void*, int32_t*) = nullptr;
  int (*device_get_feature_level_)(const void*, int64_t*) = nullptr;
  int (*mem_from_fd_)(size_t, int, int, size_t, void**) = nullptr;
  int (*mem_from_ahb_)(const void*, void**) = nullptr;
  void (*mem_free_)(void*) = nullptr;
  int (*model_create_)(void**) = nullptr;
  void (*model_free_)(void*) = nullptr;
  int (*model_add_operand_)(void*, const OperandType*) = nullptr;
  int (*model_set_val_)(void*, int32_t, const void*, size_t) = nullptr;
  int (*model_add_op_)(void*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
  int (*model_id_io_)(void*, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
  int (*model_finish_)(void*) = nullptr;
  int (*comp_create_for_devs_)(void*, const void* const*, uint32_t, void**) = nullptr;
  int (*comp_set_pref_)(void*, int32_t) = nullptr;
  int (*comp_finish_)(void*) = nullptr;
  void (*comp_free_)(void*) = nullptr;
  int (*exec_create_)(void*, void**) = nullptr;
  int (*exec_set_reusable_)(void*, bool) = nullptr;
  int (*exec_set_in_)(void*, int32_t, const OperandType*, const void*, size_t) = nullptr;
  int (*exec_set_out_)(void*, int32_t, const OperandType*, void*, size_t) = nullptr;
  int (*exec_set_in_mem_)(void*, int32_t, const OperandType*, const void*, size_t, size_t) = nullptr;
  int (*exec_set_out_mem_)(void*, int32_t, const OperandType*, const void*, size_t, size_t) = nullptr;
  int (*exec_compute_)(void*) = nullptr;
#else  /* !__ANDROID__ */
  bool init(const char*, std::string* err) {
    *err = "NNAPI requires Android";
    return false;
  }
  bool compile_layer(const int8_t*, uint32_t, const Quant8&, const Quant8&, std::string* err) {
    *err = "NNAPI requires Android";
    return false;
  }
  bool import_ahb(const void*, void** out_mem) {
    *out_mem = nullptr;
    return false;
  }
  bool import_fd(int, size_t, void** out_mem) {
    *out_mem = nullptr;
    return false;
  }
  void free_mem(void*) {}
  bool bind_zero_copy(const std::vector<void*>&, const std::vector<void*>&, std::string* err) {
    *err = "NNAPI requires Android";
    return false;
  }
  bool compute_host(uint32_t, const uint8_t*, uint8_t*, std::string* err) {
    *err = "NNAPI requires Android";
    return false;
  }
  void free_layers() {}
  void shutdown() {
    if (abandoned_) {
      ready_ = false;
      return;
    }
    ready_ = false;
  }

  /*
   * Host-only test seam: drives the shared start()/check_done()/release() path
   * with mock NNAPI entry points (tests/test_token_loop_riif.cpp). Never
   * compiled into the Android bench.
   */
  struct TestHooks {
    int (*exec_start_deps)(void*, const void* const*, uint32_t, uint64_t, void**) = nullptr;
    int (*event_from_fd)(int, void**) = nullptr;
    int (*event_get_fd)(const void*, int*) = nullptr;
    int (*event_wait)(void*) = nullptr;
    void (*event_free)(void*) = nullptr;
    void (*exec_free)(void*) = nullptr;
    void* exec = nullptr; /* reusable zero-copy execution handle returned for every layer */
    int32_t device_type = kNnapiDeviceTypeAccelerator;
    int64_t feature_level = kNnapiFeatureLevel4;
  };
  void install_test_hooks(const char* device_name, const TestHooks& h) {
    dev_name_ = device_name ? device_name : "";
    dev_type_ = h.device_type;
    dev_feature_level_ = h.feature_level;
    exec_start_deps_ = h.exec_start_deps;
    event_from_fd_ = h.event_from_fd;
    event_get_fd_ = h.event_get_fd;
    event_wait_ = h.event_wait;
    event_free_ = h.event_free;
    exec_free_ = h.exec_free;
    test_exec_ = h.exec;
    const bool fenced_syms = exec_start_deps_ && event_from_fd_ && event_get_fd_ && event_free_;
    fenced_api_ = fenced_syms && nnapi_device_supports_native_fenced(dev_type_, dev_feature_level_);
    reusable_ = true;
    ready_ = true;
  }

 private:
  bool acquire_exec(uint32_t, void** out, NnInflight*) {
    *out = test_exec_;
    return test_exec_ != nullptr;
  }
  void* test_exec_ = nullptr;
#endif

 private:
  static constexpr int32_t kNoError = 0;
  int (*exec_start_deps_)(void*, const void* const*, uint32_t, uint64_t, void**) = nullptr;
  int (*event_from_fd_)(int, void**) = nullptr;
  int (*event_get_fd_)(const void*, int*) = nullptr;
  int (*event_wait_)(void*) = nullptr;
  void (*event_free_)(void*) = nullptr;
  void (*exec_free_)(void*) = nullptr;
  bool        dmabuf_mem_ = false;
  bool        allow_edgetpu_dmabuf_probe_ = false;
  uint64_t    exec_start_calls_ = 0u;
  uint64_t    fenced_refusals_ = 0u;
  int32_t     dev_type_ = 0;
  int64_t     dev_feature_level_ = -1;
  bool        ready_ = false;
  bool        reusable_ = false;
  bool        fenced_api_ = false;
  bool        abandoned_ = false;
  std::string dev_name_;
};

/* =========================================================================
 * AHardwareBuffer BLOB helpers (GPU_DATA_BUFFER shared with NNAPI + Vulkan)
 * ========================================================================= */
struct AhbApi {
  bool ok = false;
  uint64_t allocs = 0u; /* successful AHardwareBuffer_allocate calls */
#if defined(__ANDROID__)
  struct Desc {
    uint32_t width, height, layers, format;
    uint64_t usage;
    uint32_t stride, rfu0;
    uint64_t rfu1;
  };
  struct NativeHandle {
    int version, numFds, numInts;
    int data[1];
  };
  int (*allocate)(const Desc*, void**) = nullptr;
  void (*release)(void*) = nullptr;
  int (*lock)(void*, uint64_t, int32_t, const void*, void**) = nullptr;
  int (*unlock)(void*, int32_t*) = nullptr;
  const NativeHandle* (*native_handle)(const void*) = nullptr;
  void* lib = nullptr;
  void* nw = nullptr;

  bool load() {
    lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    nw = dlopen("libnativewindow.so", RTLD_NOW | RTLD_LOCAL);
    void* srcs[2] = {nw, lib};
    for (void* h : srcs) {
      if (!h) continue;
      if (!allocate) allocate = reinterpret_cast<decltype(allocate)>(dlsym(h, "AHardwareBuffer_allocate"));
      if (!release) release = reinterpret_cast<decltype(release)>(dlsym(h, "AHardwareBuffer_release"));
      if (!lock) lock = reinterpret_cast<decltype(lock)>(dlsym(h, "AHardwareBuffer_lock"));
      if (!unlock) unlock = reinterpret_cast<decltype(unlock)>(dlsym(h, "AHardwareBuffer_unlock"));
      if (!native_handle) {
        native_handle = reinterpret_cast<decltype(native_handle)>(dlsym(h, "AHardwareBuffer_getNativeHandle"));
      }
    }
    ok = allocate && release && lock && unlock && native_handle;
    return ok;
  }
  /* BLOB AHB of `bytes`; returns its first native-handle fd (the DMA-BUF) borrowed. */
  bool alloc_blob(size_t bytes, uint64_t usage, void** out_ahb, int* out_fd) {
    *out_ahb = nullptr;
    *out_fd = -1;
    Desc d{};
    d.width = static_cast<uint32_t>(bytes);
    d.height = 1u;
    d.layers = 1u;
    d.format = 0x21u; /* AHARDWAREBUFFER_FORMAT_BLOB */
    d.usage = usage;
    if (allocate(&d, out_ahb) != 0 || !*out_ahb) return false;
    const NativeHandle* nh = native_handle(*out_ahb);
    if (!nh || nh->numFds < 1 || nh->data[0] < 0) {
      release(*out_ahb);
      *out_ahb = nullptr;
      return false;
    }
    *out_fd = nh->data[0];
    ++allocs;
    return true;
  }
  bool read(void* ahb, void* dst, size_t n) {
    void* p = nullptr;
    if (lock(ahb, FS_AHB_USAGE_CPU_READ_OFTEN, -1, nullptr, &p) != 0 || !p) return false;
    std::memcpy(dst, p, n);
    return unlock(ahb, nullptr) == 0;
  }
  bool write(void* ahb, const void* src, size_t n) {
    void* p = nullptr;
    if (lock(ahb, FS_AHB_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &p) != 0 || !p) return false;
    std::memcpy(p, src, n);
    return unlock(ahb, nullptr) == 0;
  }
#endif
};

}  // namespace fs_tokloop

#endif /* FREESCHED_VOLCANIC_NNAPI_EDGETPU_H_ */
