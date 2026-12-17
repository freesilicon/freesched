/*
 * JNI bridge for the FreeSched Android SDK (arm64-v8a, 16 KiB pages).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Thin, allocation-light binding over fs_android_sdk.h. The Kotlin
 * facade owns the ParcelFileDescriptor; this layer receives only the
 * owned (fd, offset, length) slice, so Scoped Storage path rules
 * never apply. Compiled only into the AAR's libfreesched.so.
 */
#if defined(__ANDROID__)

#include <jni.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "freesched.h"
#include "fs_android_ahb_nnapi.h"
#include "fs_android_sdk.h"

namespace {

class JniUtfString {
 public:
  JniUtfString(JNIEnv* env, jstring jstr) : env_(env), jstr_(jstr), chars_(nullptr) {
    if (env_ && jstr_) {
      chars_ = env_->GetStringUTFChars(jstr_, nullptr);
    }
  }
  ~JniUtfString() {
    if (env_ && jstr_ && chars_) {
      env_->ReleaseStringUTFChars(jstr_, chars_);
    }
  }
  JniUtfString(const JniUtfString&)            = delete;
  JniUtfString& operator=(const JniUtfString&) = delete;

  const char* c_str_or_null() const {
    return (chars_ && chars_[0] != '\0') ? chars_ : nullptr;
  }

 private:
  JNIEnv*     env_;
  jstring     jstr_;
  const char* chars_;
};

struct fs_jni_runtime_adapter {
  fs_context_t* ctx;
  int           tpu_registered;
  int           vk_registered;
  int           allow_mock_fallback;
  int           allow_vulkan_only_degrade;
};

fs_jni_runtime_adapter* from_adapter_handle(jlong handle) {
  return reinterpret_cast<fs_jni_runtime_adapter*>(static_cast<uintptr_t>(handle));
}
jlong to_adapter_handle(fs_jni_runtime_adapter* a) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(a));
}
void set_out_int(JNIEnv* env, jintArray arr, jint val) {
  if (env && arr && env->GetArrayLength(arr) >= 1) {
    env->SetIntArrayRegion(arr, 0, 1, &val);
  }
}

fs_android_session_t* from_handle(jlong handle) {
  return reinterpret_cast<fs_android_session_t*>(static_cast<uintptr_t>(handle));
}
jlong to_handle(fs_android_session_t* s) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(s));
}
fs_ahb_nnapi_pipeline_t* from_pipe_handle(jlong handle) {
  return reinterpret_cast<fs_ahb_nnapi_pipeline_t*>(static_cast<uintptr_t>(handle));
}
jlong to_pipe_handle(fs_ahb_nnapi_pipeline_t* p) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(p));
}

} /* namespace */

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeOpenSlice(
    JNIEnv* env, jclass /*clazz*/, jint fd, jlong offset, jlong length,
    jboolean take_ownership, jint slot_count, jint io_threads, jlong byte_budget,
    jint io_op, jboolean fadvise_dontneed) {
  (void)env;
  if (fd < 0 || offset < 0 || length <= 0) return 0;
  fs_android_slice_t slice;
  slice.fd = fd;
  slice.offset = static_cast<uint64_t>(offset);
  slice.length = static_cast<uint64_t>(length);
  slice.take_ownership = take_ownership ? 1 : 0;
  fs_android_config_t cfg = fs_android_config_default();
  if (slot_count > 0) cfg.slot_count = static_cast<uint32_t>(slot_count);
  if (io_threads > 0) cfg.io_threads = static_cast<uint32_t>(io_threads);
  if (byte_budget > 0) cfg.byte_budget = static_cast<uint64_t>(byte_budget);
  cfg.io_op = io_op == 1 ? FS_ANDROID_IO_PREADV : FS_ANDROID_IO_PREAD;
  cfg.fadvise_dontneed = fadvise_dontneed ? 1 : 0;
  fs_android_session_t* session = nullptr;
  if (fs_android_session_open(&slice, &cfg, &session) != FS_OK) return 0;
  return to_handle(session);
}

JNIEXPORT void JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeClose(JNIEnv* /*env*/,
                                                           jclass /*clazz*/,
                                                           jlong handle) {
  fs_android_session_close(from_handle(handle));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeRead(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jlong rel_offset,
    jobject dst_buffer, jint len) {
  if (!dst_buffer || len < 0 || rel_offset < 0 || handle == 0)
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  void* dst = env->GetDirectBufferAddress(dst_buffer);
  if (!dst) return static_cast<jint>(FS_ERR_INVALID_ARG);
  const jlong cap = env->GetDirectBufferCapacity(dst_buffer);
  if (cap < len) return static_cast<jint>(FS_ERR_INVALID_ARG);
  size_t got = 0;
  const fs_status_t rc = fs_android_session_read(
      from_handle(handle), static_cast<uint64_t>(rel_offset), dst,
      static_cast<size_t>(len), &got);
  return rc == FS_OK ? static_cast<jint>(got) : static_cast<jint>(rc);
}

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAcquireExpert(
    JNIEnv* env, jclass clazz, jlong handle, jint expert_id, jlongArray out_meta) {
  (void)clazz;
  /* Lease storage is heap-boxed so the Kotlin side holds an opaque id;
   * meta = [generation, token_id, byte_size]. Direct expert bytes are
   * consumed natively; this returns the boxed lease pointer. */
  auto* lease = new (std::nothrow) fs_slot_lease_t();
  if (!lease) return 0;
  std::memset(lease, 0, sizeof(*lease));
  const fs_status_t rc = fs_android_session_acquire_expert(
      from_handle(handle), static_cast<uint32_t>(expert_id), lease);
  if (rc != FS_OK) {
    delete lease;
    return 0;
  }
  if (out_meta && env->GetArrayLength(out_meta) >= 3) {
    jlong meta[3] = {static_cast<jlong>(lease->generation),
                     static_cast<jlong>(lease->token_id),
                     static_cast<jlong>(lease->byte_size)};
    env->SetLongArrayRegion(out_meta, 0, 3, meta);
  }
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(lease));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeReleaseExpert(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle, jlong lease_handle) {
  auto* lease = reinterpret_cast<fs_slot_lease_t*>(static_cast<uintptr_t>(lease_handle));
  if (!lease) return static_cast<jint>(FS_ERR_INVALID_ARG);
  const fs_status_t rc = fs_android_session_release_expert(from_handle(handle), lease);
  delete lease;
  return static_cast<jint>(rc);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeCancelPending(JNIEnv* /*env*/,
                                                                     jclass /*clazz*/,
                                                                     jlong handle) {
  return static_cast<jint>(fs_android_session_cancel_pending(from_handle(handle)));
}

JNIEXPORT jlongArray JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeCheckpoint(JNIEnv* env,
                                                                jclass /*clazz*/,
                                                                jlong handle,
                                                                jlong tokens) {
  fs_android_checkpoint_t ckpt;
  if (fs_android_session_checkpoint(from_handle(handle),
                                    static_cast<uint64_t>(tokens), &ckpt) != FS_OK) {
    return nullptr;
  }
  /* Layout: [abi_major, resident_count, tokens, generation, bytes, ops, residents...] */
  const jsize n = static_cast<jsize>(6u + ckpt.resident_count);
  jlongArray arr = env->NewLongArray(n);
  if (!arr) return nullptr;
  jlong buf[6 + FS_ANDROID_CHECKPOINT_MAX_RESIDENT];
  buf[0] = static_cast<jlong>(ckpt.abi_major);
  buf[1] = static_cast<jlong>(ckpt.resident_count);
  buf[2] = static_cast<jlong>(ckpt.tokens_replayed);
  buf[3] = static_cast<jlong>(ckpt.generation_hint);
  buf[4] = static_cast<jlong>(ckpt.bytes_read);
  buf[5] = static_cast<jlong>(ckpt.read_ops);
  for (uint32_t i = 0; i < ckpt.resident_count; ++i) {
    buf[6 + i] = static_cast<jlong>(ckpt.resident_experts[i]);
  }
  env->SetLongArrayRegion(arr, 0, n, buf);
  return arr;
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeResume(JNIEnv* env,
                                                            jclass /*clazz*/,
                                                            jlong handle,
                                                            jlongArray checkpoint) {
  if (!checkpoint || env->GetArrayLength(checkpoint) < 6) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  const jsize n = env->GetArrayLength(checkpoint);
  jlong buf[6 + FS_ANDROID_CHECKPOINT_MAX_RESIDENT];
  std::memset(buf, 0, sizeof(buf));
  const jsize take = n > static_cast<jsize>(6 + FS_ANDROID_CHECKPOINT_MAX_RESIDENT)
                         ? static_cast<jsize>(6 + FS_ANDROID_CHECKPOINT_MAX_RESIDENT)
                         : n;
  env->GetLongArrayRegion(checkpoint, 0, take, buf);
  if (buf[1] < 0 || buf[1] > static_cast<jlong>(FS_ANDROID_CHECKPOINT_MAX_RESIDENT) ||
      static_cast<jsize>(6 + buf[1]) > n) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  if (buf[0] < 0 || buf[0] > static_cast<jlong>(FS_ANDROID_SDK_ABI_MAJOR)) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  fs_android_checkpoint_t ckpt;
  std::memset(&ckpt, 0, sizeof(ckpt));
  ckpt.struct_size = static_cast<uint32_t>(sizeof(ckpt));
  ckpt.abi_major = static_cast<uint32_t>(buf[0]);
  ckpt.resident_count = static_cast<uint32_t>(buf[1]);
  ckpt.tokens_replayed = static_cast<uint64_t>(buf[2]);
  ckpt.generation_hint = static_cast<uint64_t>(buf[3]);
  ckpt.bytes_read = static_cast<uint64_t>(buf[4]);
  ckpt.read_ops = static_cast<uint64_t>(buf[5]);
  if (ckpt.resident_count > FS_ANDROID_CHECKPOINT_MAX_RESIDENT) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  for (uint32_t i = 0; i < ckpt.resident_count; ++i) {
    ckpt.resident_experts[i] = static_cast<uint32_t>(buf[6 + i]);
  }
  return static_cast<jint>(fs_android_session_resume(from_handle(handle), &ckpt));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAbiVersion(JNIEnv* /*env*/,
                                                                jclass /*clazz*/) {
  return static_cast<jint>(fs_android_sdk_abi_version());
}

JNIEXPORT jobjectArray JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiDiscoverDevices(JNIEnv* env,
                                                                             jclass /*clazz*/) {
  fs_ahb_npu_device_info_t devs[FS_AHB_MAX_DISCOVERED_DEVICES];
  std::memset(devs, 0, sizeof(devs));
  uint32_t count = 0u;
  if (fs_ahb_nnapi_discover_devices(nullptr, devs, FS_AHB_MAX_DISCOVERED_DEVICES, &count) !=
      FS_OK) {
    return nullptr;
  }
  const uint32_t n =
      (count > FS_AHB_MAX_DISCOVERED_DEVICES) ? FS_AHB_MAX_DISCOVERED_DEVICES : count;
  jclass str_cls = env->FindClass("java/lang/String");
  if (!str_cls) return nullptr;
  jobjectArray arr = env->NewObjectArray(static_cast<jsize>(n), str_cls, nullptr);
  if (!arr) return nullptr;
  for (uint32_t i = 0u; i < n; ++i) {
    char line[160];
    std::snprintf(line, sizeof(line), "%s|%d|%d|%d|%d|%d", devs[i].name,
                  static_cast<int>(devs[i].nnapi_device_type), static_cast<int>(devs[i].vendor),
                  static_cast<int>(devs[i].preferred_lowering), devs[i].priority_rank,
                  devs[i].supports_sync_fd);
    jstring js = env->NewStringUTF(line);
    if (!js) return nullptr;
    env->SetObjectArrayElement(arr, static_cast<jsize>(i), js);
    env->DeleteLocalRef(js);
  }
  return arr;
}

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiCreateEx(
    JNIEnv* env, jclass /*clazz*/, jint seq_len, jint d_in, jint d_mid, jint d_out,
    jint slot_count, jfloatArray w1_arr, jfloatArray b1_arr, jfloatArray w2_arr,
    jfloatArray b2_arr, jboolean allow_serial_fallback, jint preferred_vendor,
    jint preferred_backend, jint op_lowering, jstring qnn_htp_lib_path) {
  if (seq_len <= 0 || d_in <= 0 || d_mid <= 0 || d_out <= 0 || !w1_arr || !w2_arr) {
    return 0;
  }
  const int64_t expected_w1 = static_cast<int64_t>(d_mid) * static_cast<int64_t>(d_in);
  const int64_t expected_w2 = static_cast<int64_t>(d_out) * static_cast<int64_t>(d_mid);
  if (env->GetArrayLength(w1_arr) != expected_w1 || env->GetArrayLength(w2_arr) != expected_w2) {
    return 0;
  }
  if (b1_arr && env->GetArrayLength(b1_arr) != d_mid) return 0;
  if (b2_arr && env->GetArrayLength(b2_arr) != d_out) return 0;

  fs_ahb_nnapi_config_t cfg = fs_ahb_nnapi_config_default();
  if (slot_count > 0) cfg.slot_count = static_cast<uint32_t>(slot_count);
  cfg.allow_serial_fallback = allow_serial_fallback ? 1 : 0;
  cfg.preferred_vendor      = static_cast<fs_ahb_npu_vendor_t>(preferred_vendor);
  cfg.preferred_backend     = static_cast<fs_ahb_npu_backend_t>(preferred_backend);
  cfg.op_lowering           = static_cast<fs_nnapi_op_lowering_t>(op_lowering);
  if (fs_nnapi_ffn_plan_conv1x1(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(d_in),
                                static_cast<uint32_t>(d_mid), static_cast<uint32_t>(d_out), 0u,
                                &cfg.ffn_spec) != FS_OK) {
    return 0;
  }

  jfloat* w1 = env->GetFloatArrayElements(w1_arr, nullptr);
  jfloat* w2 = env->GetFloatArrayElements(w2_arr, nullptr);
  jfloat* b1 = b1_arr ? env->GetFloatArrayElements(b1_arr, nullptr) : nullptr;
  jfloat* b2 = b2_arr ? env->GetFloatArrayElements(b2_arr, nullptr) : nullptr;

  fs_nnapi_conv1x1_packed_t packed;
  std::memset(&packed, 0, sizeof(packed));
  packed.weight_memfd = -1;

  fs_status_t pst = FS_ERR_NO_MEMORY;
  if (w1 && w2 && (!b1_arr || b1) && (!b2_arr || b2)) {
    pst = fs_nnapi_ffn_pack_conv1x1_weights(&cfg.ffn_spec, w1, b1, w2, b2, 1, &packed);
  }
  if (b2) env->ReleaseFloatArrayElements(b2_arr, b2, JNI_ABORT);
  if (b1) env->ReleaseFloatArrayElements(b1_arr, b1, JNI_ABORT);
  if (w2) env->ReleaseFloatArrayElements(w2_arr, w2, JNI_ABORT);
  if (w1) env->ReleaseFloatArrayElements(w1_arr, w1, JNI_ABORT);

  if (pst != FS_OK) {
    fs_nnapi_conv1x1_packed_destroy(&packed);
    return 0;
  }

  const char* qnn_path = qnn_htp_lib_path ? env->GetStringUTFChars(qnn_htp_lib_path, nullptr)
                                          : nullptr;
  cfg.qnn_htp_lib_path = qnn_path;

  fs_ahb_nnapi_pipeline_t* pipe = nullptr;
  const fs_status_t        cst  = fs_ahb_nnapi_pipeline_create(&cfg, &packed, nullptr, &pipe);
  if (qnn_path) {
    env->ReleaseStringUTFChars(qnn_htp_lib_path, qnn_path);
  }
  fs_nnapi_conv1x1_packed_destroy(&packed);
  if (cst != FS_OK || !pipe) {
    return 0;
  }
  return to_pipe_handle(pipe);
}

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiCreate(
    JNIEnv* env, jclass clazz, jint seq_len, jint d_in, jint d_mid, jint d_out,
    jint slot_count, jfloatArray w1_arr, jfloatArray b1_arr, jfloatArray w2_arr,
    jfloatArray b2_arr, jboolean allow_serial_fallback) {
  return Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiCreateEx(
      env, clazz, seq_len, d_in, d_mid, d_out, slot_count, w1_arr, b1_arr, w2_arr, b2_arr,
      allow_serial_fallback, static_cast<jint>(FS_AHB_NPU_VENDOR_NONE),
      static_cast<jint>(FS_AHB_BACKEND_AUTO), static_cast<jint>(FS_NNAPI_LOWERING_AUTO), nullptr);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiDestroy(JNIEnv* /*env*/,
                                                                     jclass /*clazz*/,
                                                                     jlong handle) {
  return static_cast<jint>(fs_ahb_nnapi_pipeline_destroy(from_pipe_handle(handle)));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiEnterHotLoop(JNIEnv* /*env*/,
                                                                          jclass /*clazz*/,
                                                                          jlong handle) {
  return static_cast<jint>(fs_ahb_nnapi_pipeline_enter_hot_loop(from_pipe_handle(handle)));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiExitHotLoop(JNIEnv* /*env*/,
                                                                         jclass /*clazz*/,
                                                                         jlong handle) {
  return static_cast<jint>(fs_ahb_nnapi_pipeline_exit_hot_loop(from_pipe_handle(handle)));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiAcquireSlot(JNIEnv* /*env*/,
                                                                         jclass /*clazz*/,
                                                                         jlong handle) {
  uint32_t          slot = 0u;
  const fs_status_t rc   = fs_ahb_nnapi_acquire_slot(from_pipe_handle(handle), &slot);
  return (rc == FS_OK) ? static_cast<jint>(slot) : static_cast<jint>(rc);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiSubmitGpuStage(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jint slot_index, jint g2n_sync_fd,
    jlongArray out_token_meta) {
  if (slot_index < 0 || !out_token_meta || env->GetArrayLength(out_token_meta) < 3) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  fs_ahb_nnapi_token_t tok;
  const fs_status_t    rc = fs_ahb_nnapi_submit_gpu_stage(
      from_pipe_handle(handle), static_cast<uint32_t>(slot_index), static_cast<int>(g2n_sync_fd),
      &tok);
  if (rc != FS_OK) return static_cast<jint>(rc);
  jlong meta[3] = {static_cast<jlong>(tok.slot_index), static_cast<jlong>(tok.generation),
                   static_cast<jlong>(tok.token_id)};
  env->SetLongArrayRegion(out_token_meta, 0, 3, meta);
  return static_cast<jint>(FS_OK);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiHandoffGpuToNpu(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jint slot_index, jlong generation, jlong token_id,
    jintArray out_n2g_sync_fd) {
  if (slot_index < 0 || generation <= 0 || token_id <= 0) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  fs_ahb_nnapi_token_t tok;
  std::memset(&tok, 0, sizeof(tok));
  tok.slot_index        = static_cast<uint32_t>(slot_index);
  tok.generation        = static_cast<uint64_t>(generation);
  tok.token_id          = static_cast<uint64_t>(token_id);
  tok.g2n_sync_fd       = -1;
  tok.n2g_sync_fd       = -1;
  int               fd  = -1;
  const fs_status_t rc  = fs_ahb_nnapi_handoff_gpu_to_npu(from_pipe_handle(handle), &tok, &fd);
  if (rc == FS_OK && out_n2g_sync_fd && env->GetArrayLength(out_n2g_sync_fd) >= 1) {
    jint out_fd = static_cast<jint>(fd);
    env->SetIntArrayRegion(out_n2g_sync_fd, 0, 1, &out_fd);
  }
  return static_cast<jint>(rc);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiCancelSlot(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle, jint slot_index, jlong generation,
    jlong token_id) {
  if (slot_index < 0 || generation <= 0 || token_id <= 0) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  fs_ahb_nnapi_token_t tok;
  std::memset(&tok, 0, sizeof(tok));
  tok.slot_index = static_cast<uint32_t>(slot_index);
  tok.generation = static_cast<uint64_t>(generation);
  tok.token_id   = static_cast<uint64_t>(token_id);
  return static_cast<jint>(fs_ahb_nnapi_cancel_slot(from_pipe_handle(handle), &tok));
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiCompleteSlot(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle, jint slot_index, jlong generation,
    jlong token_id, jint timeout_ms, jint completion_status) {
  if (slot_index < 0 || generation <= 0 || token_id <= 0 || timeout_ms < 0) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  fs_ahb_nnapi_token_t tok;
  std::memset(&tok, 0, sizeof(tok));
  tok.slot_index = static_cast<uint32_t>(slot_index);
  tok.generation = static_cast<uint64_t>(generation);
  tok.token_id   = static_cast<uint64_t>(token_id);
  return static_cast<jint>(fs_ahb_nnapi_complete_slot(
      from_pipe_handle(handle), &tok, static_cast<uint32_t>(timeout_ms),
      static_cast<fs_status_t>(completion_status)));
}

JNIEXPORT jlongArray JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAhbNnapiGetStats(JNIEnv* env,
                                                                      jclass /*clazz*/,
                                                                      jlong handle) {
  fs_ahb_nnapi_stats_t st;
  if (fs_ahb_nnapi_pipeline_get_stats(from_pipe_handle(handle), &st) != FS_OK) {
    return nullptr;
  }
  constexpr jsize kStatCount = 20;
  jlongArray      arr        = env->NewLongArray(kStatCount);
  if (!arr) return nullptr;
  jlong vals[kStatCount] = {
      static_cast<jlong>(st.active_mode),
      static_cast<jlong>(st.npu_accelerator_found),
      static_cast<jlong>(st.sync_fd_async_supported),
      static_cast<jlong>(st.slot_count),
      static_cast<jlong>(st.upfront_ahb_allocs),
      static_cast<jlong>(st.hot_loop_ahb_allocs),
      static_cast<jlong>(st.hot_loop_ahb_locks),
      static_cast<jlong>(st.hot_loop_dmabuf_sync_ioctls),
      static_cast<jlong>(st.completed_frames),
      static_cast<jlong>(st.overlapped_dispatches),
      static_cast<jlong>(st.g2n_unsignaled_handovers),
      static_cast<jlong>(st.n2g_unsignaled_handovers),
      static_cast<jlong>(st.serial_fallback_dispatches),
      static_cast<jlong>(st.canceled_pending_drains),
      static_cast<jlong>(st.sync_fds_imported),
      static_cast<jlong>(st.sync_fds_closed),
      static_cast<jlong>(st.active_vendor),
      static_cast<jlong>(st.active_backend),
      static_cast<jlong>(st.active_lowering),
      static_cast<jlong>(st.discovered_device_count),
  };
  env->SetLongArrayRegion(arr, 0, kStatCount, vals);
  return arr;
}

/* Live FreePVR Vulkan + FreeTPU runtime adapter (graceful Vulkan-only degradation). */

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapterCreate(
    JNIEnv* env, jclass /*clazz*/, jint profile_id, jboolean mock_mode,
    jboolean allow_vulkan_only_degrade, jboolean require_dmabuf_ext,
    jstring vk_loader_path, jstring vk_preferred_driver,
    jstring freetpu_lib_path, jintArray out_status) {
  if (profile_id < static_cast<jint>(FS_PROFILE_AUTO) ||
      profile_id > static_cast<jint>(FS_PROFILE_QCOM_IQ9075)) {
    set_out_int(env, out_status, static_cast<jint>(FS_ERR_INVALID_ARG));
    return 0;
  }

  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = mock_mode ? 1 : 0;
  cfg.profile     = static_cast<fs_hw_profile_t>(profile_id);

  fs_context_t* ctx = nullptr;
  const fs_status_t ctx_rc = fs_context_create(&cfg, &ctx);
  if (ctx_rc != FS_OK || !ctx) {
    set_out_int(env, out_status, static_cast<jint>(ctx_rc != FS_OK ? ctx_rc : FS_ERR_NO_BACKEND));
    return 0;
  }

  JniUtfString vk_loader(env, vk_loader_path);
  JniUtfString vk_driver(env, vk_preferred_driver);
  JniUtfString ft_lib(env, freetpu_lib_path);

  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.loader_path               = vk_loader.c_str_or_null();
  vk_cfg.preferred_driver          = vk_driver.c_str_or_null();
  vk_cfg.require_dmabuf_ext        = require_dmabuf_ext ? 1 : 0;
  vk_cfg.allow_mock_fallback       = mock_mode ? 1 : 0;

  const fs_status_t vk_rc = fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg);
  if (vk_rc != FS_OK) {
    fs_context_destroy(ctx);
    set_out_int(env, out_status, static_cast<jint>(vk_rc));
    return 0;
  }

  fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
  ft_cfg.library_path        = ft_lib.c_str_or_null();
  ft_cfg.allow_mock_fallback = mock_mode ? 1 : 0;

  const fs_status_t ft_rc = fs_backend_register_freetpu(ctx, &ft_cfg);
  if (ft_rc != FS_OK) {
    if (!allow_vulkan_only_degrade) {
      fs_context_destroy(ctx);
      set_out_int(env, out_status, static_cast<jint>(ft_rc));
      return 0;
    }
    /* Explicit graceful Vulkan-only degradation when /dev/edgetpu-soc is absent/EACCES. */
    (void)fs_context_set_device_enabled(ctx, FS_DEV_TPU, 0);
  }

  auto* adapter = new (std::nothrow) fs_jni_runtime_adapter();
  if (!adapter) {
    fs_context_destroy(ctx);
    set_out_int(env, out_status, static_cast<jint>(FS_ERR_NO_MEMORY));
    return 0;
  }
  adapter->ctx                       = ctx;
  adapter->vk_registered             = 1;
  adapter->tpu_registered            = (ft_rc == FS_OK) ? 1 : 0;
  adapter->allow_mock_fallback       = mock_mode ? 1 : 0;
  adapter->allow_vulkan_only_degrade = allow_vulkan_only_degrade ? 1 : 0;
  set_out_int(env, out_status, static_cast<jint>(FS_OK));
  return to_adapter_handle(adapter);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapterDestroy(JNIEnv* /*env*/,
                                                                    jclass /*clazz*/,
                                                                    jlong handle) {
  auto* adapter = from_adapter_handle(handle);
  if (!adapter) return static_cast<jint>(FS_ERR_INVALID_ARG);
  if (adapter->ctx) {
    fs_context_destroy(adapter->ctx);
    adapter->ctx = nullptr;
  }
  delete adapter;
  return static_cast<jint>(FS_OK);
}

JNIEXPORT jstring JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapterGetDriverName(JNIEnv* env,
                                                                          jclass /*clazz*/,
                                                                          jlong handle) {
  auto* adapter = from_adapter_handle(handle);
  if (!adapter || !adapter->ctx) {
    return env->NewStringUTF("");
  }
  fs_vulkan_dmabuf_profile_t vk_prof;
  std::memset(&vk_prof, 0, sizeof(vk_prof));
  if (fs_backend_vulkan_dmabuf_get_profile(adapter->ctx, &vk_prof) != FS_OK) {
    return env->NewStringUTF("");
  }
  vk_prof.driver_name[sizeof(vk_prof.driver_name) - 1] = '\0';
  return env->NewStringUTF(vk_prof.driver_name);
}

JNIEXPORT jlongArray JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapterGetMetrics(JNIEnv* env,
                                                                       jclass /*clazz*/,
                                                                       jlong handle) {
  auto* adapter = from_adapter_handle(handle);
  if (!adapter || !adapter->ctx) return nullptr;

  fs_vulkan_dmabuf_profile_t vk_prof;
  fs_freetpu_profile_t       ft_prof;
  fs_telemetry_t             tel;
  std::memset(&vk_prof, 0, sizeof(vk_prof));
  std::memset(&ft_prof, 0, sizeof(ft_prof));
  std::memset(&tel, 0, sizeof(tel));

  (void)fs_backend_vulkan_dmabuf_get_profile(adapter->ctx, &vk_prof);
  if (adapter->tpu_registered) {
    (void)fs_backend_freetpu_get_profile(adapter->ctx, &ft_prof);
  }
  if (fs_context_get_telemetry(adapter->ctx, &tel) != FS_OK) {
    return nullptr;
  }

  const fs_topology_t* topo = fs_context_topology(adapter->ctx);
  const int tpu_avail = (topo && fs_topology_has_device(topo, FS_DEV_TPU)) ? 1 : 0;

  constexpr jsize kMetricCount = 22;
  jlongArray      arr          = env->NewLongArray(kMetricCount);
  if (!arr) return nullptr;

  const jlong vals[kMetricCount] = {
      static_cast<jlong>(vk_prof.device_active),
      static_cast<jlong>(vk_prof.is_freepvr),
      static_cast<jlong>(vk_prof.has_ext_memory_dmabuf),
      static_cast<jlong>(vk_prof.has_ext_semaphore_fd),
      static_cast<jlong>(vk_prof.gpu_dispatches),
      static_cast<jlong>(vk_prof.gpu_timestamp_deltas),
      static_cast<jlong>(vk_prof.gpu_hw_us),
      static_cast<jlong>(vk_prof.gpu_wall_us),
      static_cast<jlong>(vk_prof.staging_copies),
      static_cast<jlong>(vk_prof.mock_fallbacks),
      static_cast<jlong>(tpu_avail),
      static_cast<jlong>(ft_prof.hw_active),
      static_cast<jlong>(ft_prof.calls),
      static_cast<jlong>(ft_prof.dmabuf_w8a16_calls),
      static_cast<jlong>(ft_prof.mock_fallbacks),
      static_cast<jlong>(ft_prof.cpu_fallback_rejections),
      static_cast<jlong>(tel.gpu_ops),
      static_cast<jlong>(tel.tpu_ops),
      static_cast<jlong>(tel.zero_copy_handoffs),
      static_cast<jlong>(tel.fallback_copies),
      static_cast<jlong>(tel.dma_sync_calls),
      static_cast<jlong>(tel.total_wall_us),
  };
  env->SetLongArrayRegion(arr, 0, kMetricCount, vals);
  return arr;
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapterExecuteGemmF32(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jint m, jint k, jint n,
    jfloatArray a, jfloatArray b, jfloatArray out_c, jboolean force_gpu,
    jintArray out_assigned_dev, jintArray out_degraded) {
  auto* adapter = from_adapter_handle(handle);
  if (!adapter || !adapter->ctx || m <= 0 || k <= 0 || n <= 0 || !a || !b || !out_c) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }
  const uint64_t mk64 = static_cast<uint64_t>(m) * static_cast<uint64_t>(k);
  const uint64_t nk64 = static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
  const uint64_t mn64 = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
  const jsize len_a = env->GetArrayLength(a);
  const jsize len_b = env->GetArrayLength(b);
  const jsize len_c = env->GetArrayLength(out_c);
  if (len_a < 0 || len_b < 0 || len_c < 0 ||
      mk64 > static_cast<uint64_t>(len_a) ||
      nk64 > static_cast<uint64_t>(len_b) ||
      mn64 > static_cast<uint64_t>(len_c) ||
      mk64 > (SIZE_MAX / sizeof(float)) || nk64 > (SIZE_MAX / sizeof(float)) ||
      mn64 > (SIZE_MAX / sizeof(float))) {
    return static_cast<jint>(FS_ERR_INVALID_ARG);
  }

  fs_buf_attr_t attrs[2];
  uint32_t      attr_count = 1u;
  attrs[0] = fs_buf_attr_default(FS_DEV_GPU_VK);
  if (adapter->tpu_registered) {
    attrs[1]   = fs_buf_attr_default(FS_DEV_TPU);
    attr_count = 2u;
  }

  fs_dmabuf_t*        buf_a = nullptr;
  fs_dmabuf_t*        buf_b = nullptr;
  fs_dmabuf_t*        buf_c = nullptr;
  fs_buf_reconciled_t rec;
  std::memset(&rec, 0, sizeof(rec));

  fs_status_t rc = fs_buffer_alloc_reconciled(
      adapter->ctx, static_cast<size_t>(mk64) * sizeof(float), attrs, attr_count,
      FS_DEV_CPU_NEON, 0u, &buf_a, &rec);
  if (rc == FS_OK) {
    rc = fs_buffer_alloc_reconciled(
        adapter->ctx, static_cast<size_t>(nk64) * sizeof(float), attrs, attr_count,
        FS_DEV_CPU_NEON, 0u, &buf_b, &rec);
  }
  if (rc == FS_OK) {
    rc = fs_buffer_alloc_reconciled(
        adapter->ctx, static_cast<size_t>(mn64) * sizeof(float), attrs, attr_count,
        FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &buf_c, &rec);
  }
  if (rc != FS_OK) {
    fs_buffer_release(adapter->ctx, buf_a);
    fs_buffer_release(adapter->ctx, buf_b);
    fs_buffer_release(adapter->ctx, buf_c);
    return static_cast<jint>(rc);
  }

  rc = fs_buffer_dma_sync(adapter->ctx, buf_a, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
  if (rc == FS_OK) {
    env->GetFloatArrayRegion(a, 0, static_cast<jsize>(mk64),
                             static_cast<jfloat*>(buf_a->host_ptr));
    rc = fs_buffer_dma_sync(adapter->ctx, buf_a, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
  }
  if (rc == FS_OK) {
    rc = fs_buffer_dma_sync(adapter->ctx, buf_b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
    if (rc == FS_OK) {
      env->GetFloatArrayRegion(b, 0, static_cast<jsize>(nk64),
                               static_cast<jfloat*>(buf_b->host_ptr));
      rc = fs_buffer_dma_sync(adapter->ctx, buf_b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
    }
  }

  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type          = FS_OP_PREFILL_GEMM;
  op.phase         = FS_PHASE_PREFILL;
  op.m_dim         = static_cast<uint32_t>(m);
  op.k_dim         = static_cast<uint32_t>(k);
  op.n_dim         = static_cast<uint32_t>(n);
  op.act_dtype     = FS_DTYPE_F32;
  op.weight_dtype  = FS_DTYPE_F32;
  op.activation    = FS_ACT_NONE;
  op.preferred_dev = FS_DEV_GPU_VK;
  op.route_flags   = force_gpu ? FS_ROUTE_FORCE_DEVICE : FS_ROUTE_AUTO;
  op.input_a       = buf_a;
  op.input_b       = buf_b;
  op.output        = buf_c;

  fs_plan_t* plan = nullptr;
  if (rc == FS_OK) {
    rc = fs_plan_create(adapter->ctx, &op, 1u, &plan);
  }
  if (rc == FS_OK && plan && plan->num_steps >= 1u) {
    set_out_int(env, out_assigned_dev, static_cast<jint>(plan->steps[0].assigned_dev));
    set_out_int(env, out_degraded, static_cast<jint>(plan->steps[0].degraded));
    rc = fs_execute_plan(adapter->ctx, plan, &op, 1u);
  }
  if (rc == FS_OK && buf_c->owner_dev != FS_DEV_CPU_NEON) {
    rc = fs_buffer_handoff(adapter->ctx, buf_c, buf_c->owner_dev, FS_DEV_CPU_NEON, nullptr);
  }
  if (rc == FS_OK) {
    rc = fs_buffer_dma_sync(adapter->ctx, buf_c, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
    if (rc == FS_OK) {
      env->SetFloatArrayRegion(out_c, 0, static_cast<jsize>(mn64),
                               static_cast<const jfloat*>(buf_c->host_ptr));
      rc = fs_buffer_dma_sync(adapter->ctx, buf_c, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
    }
  }

  fs_plan_destroy(plan);
  fs_buffer_release(adapter->ctx, buf_a);
  fs_buffer_release(adapter->ctx, buf_b);
  fs_buffer_release(adapter->ctx, buf_c);
  return static_cast<jint>(rc);
}

} /* extern "C" */

#endif /* __ANDROID__ */
