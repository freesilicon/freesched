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
#include <cstring>
#include <new>

#include "fs_android_sdk.h"

namespace {

fs_android_session_t* from_handle(jlong handle) {
  return reinterpret_cast<fs_android_session_t*>(static_cast<uintptr_t>(handle));
}
jlong to_handle(fs_android_session_t* s) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(s));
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
Java_com_freesilicon_freesched_FreeSchedNative_nativeLoadProfileOrDefault(
    JNIEnv* env, jclass /*clazz*/, jbyteArray envelope, jbyteArray public_key,
    jint key_id, jint dev_mask, jlongArray out_profile) {
  const jsize env_len = envelope ? env->GetArrayLength(envelope) : 0;
  const jsize key_len = public_key ? env->GetArrayLength(public_key) : 0;
  uint8_t env_buf[FS_PROFILE_ENVELOPE_SIZE];
  uint8_t key_buf[FS_ED25519_PUBLIC_KEY_SIZE];
  const uint8_t* env_ptr = nullptr;
  size_t env_n = 0;
  if (envelope && env_len == static_cast<jsize>(FS_PROFILE_ENVELOPE_SIZE)) {
    env->GetByteArrayRegion(envelope, 0, env_len,
                            reinterpret_cast<jbyte*>(env_buf));
    env_ptr = env_buf;
    env_n = FS_PROFILE_ENVELOPE_SIZE;
  }
  const uint8_t* key_ptr = nullptr;
  if (public_key && key_len == static_cast<jsize>(FS_ED25519_PUBLIC_KEY_SIZE)) {
    env->GetByteArrayRegion(public_key, 0, key_len,
                            reinterpret_cast<jbyte*>(key_buf));
    key_ptr = key_buf;
  }
  fs_runtime_profile_t profile;
  fs_profile_result_t result = FS_PROFILE_FALLBACK_MISSING;
  /* Never fails library load: verified profile or CPU/default. */
  (void)fs_profile_load_or_default(env_ptr, env_n, key_ptr,
                                   static_cast<uint32_t>(key_id),
                                   static_cast<uint32_t>(dev_mask), &profile, &result);
  if (out_profile && env->GetArrayLength(out_profile) >= 6) {
    jlong vals[6] = {static_cast<jlong>(profile.target_dev),
                     static_cast<jlong>(profile.slot_count),
                     static_cast<jlong>(profile.io_threads),
                     static_cast<jlong>(profile.byte_budget),
                     static_cast<jlong>(profile.miss_tile_max),
                     static_cast<jlong>(profile.prefill_m_threshold)};
    env->SetLongArrayRegion(out_profile, 0, 6, vals);
  }
  return static_cast<jint>(result);
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_FreeSchedNative_nativeAbiVersion(JNIEnv* /*env*/,
                                                                jclass /*clazz*/) {
  return static_cast<jint>(fs_android_sdk_abi_version());
}

} /* extern "C" */

#endif /* __ANDROID__ */
