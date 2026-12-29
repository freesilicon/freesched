/*
 * Thin JNI adapter over pinned llama.cpp + libfreesched_vk_bridge.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <jni.h>

#include <android/log.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "ggml-backend.h"
#include "gguf.h"
#include "ggml_freesched_sme2.h"
#include "llama.h"
#include "vk_icd_bridge.h"

#define LOG_TAG "FreeSchedLlamaJni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::string g_last_error;
std::string g_cpu_variant = "unknown";
bool g_backend_initialized = false;
bool g_vulkan_enabled = false;
bool g_vulkan_f16_disabled = false;
bool g_sme2_loaded = false;
std::atomic<bool> g_cancel_requested{false};

double read_peak_rss_mib() {
  FILE* fp = std::fopen("/proc/self/status", "r");
  if (!fp) return 0.0;
  char line[256];
  double mib = 0.0;
  while (std::fgets(line, sizeof(line), fp)) {
    unsigned long long kib = 0;
    if (std::sscanf(line, "VmHWM: %llu kB", &kib) == 1) {
      mib = static_cast<double>(kib) / 1024.0;
      break;
    }
  }
  std::fclose(fp);
  return mib;
}

static const char* const kAndroidCpuVariants[] = {
    "libggml-cpu-android_armv9.2_2.so",
    "libggml-cpu-android_armv9.2_1.so",
    "libggml-cpu-android_armv9.0_1.so",
    "libggml-cpu-android_armv8.6_1.so",
    "libggml-cpu-android_armv8.2_2.so",
    "libggml-cpu-android_armv8.2_1.so",
    "libggml-cpu-android_armv8.0_1.so",
    "libggml-cpu.so",
};

void set_error(const std::string& msg) {
  g_last_error = msg;
  LOGE("%s", msg.c_str());
}

struct LoadedModelHandle {
  llama_model* model = nullptr;
  FILE* fp = nullptr;
  int32_t n_ctx = 512;
  int32_t n_threads = 4;
  int32_t n_gpu_layers_requested = 0;
  int32_t n_gpu_layers_offloaded = 0;
  bool mmap_used = false;
  bool use_vulkan = false;
  bool use_sme2 = false;
};

/* Inspect GGUF tensor metadata (no data allocation) to verify the model's matrix weights
 * are actually eligible for FreeSched_SME2 before altering CPU threading or extra bufts. */
bool model_is_sme2_eligible(FILE* fp) {
  if (!fp) return false;
  std::fseek(fp, 0, SEEK_SET);
  ggml_context* meta_ctx = nullptr;
  gguf_init_params gp{};
  gp.no_alloc = true;
  gp.ctx = &meta_ctx;
  gguf_context* gctx = gguf_init_from_file_ptr(fp, gp);
  std::fseek(fp, 0, SEEK_SET);
  if (!gctx || !meta_ctx) {
    if (meta_ctx) ggml_free(meta_ctx);
    if (gctx) gguf_free(gctx);
    return false;
  }
  int64_t total_matrix = 0;
  int64_t eligible_matrix = 0;
  for (ggml_tensor* t = ggml_get_first_tensor(meta_ctx); t != nullptr;
       t = ggml_get_next_tensor(meta_ctx, t)) {
    const char* name = ggml_get_name(t);
    if (name && std::strcmp(name, "token_embd.weight") == 0) {
      continue;
    }
    const int n_dims = ggml_n_dims(t);
    if (n_dims >= 2 && n_dims <= 3 && t->ne[0] > 1 && t->ne[1] > 1) {
      ++total_matrix;
      if (fs_sme2_plugin_supports_weight_tensor(static_cast<int>(t->type), t->ne[0], t->ne[1]) ==
          1) {
        ++eligible_matrix;
      }
    }
  }
  ggml_free(meta_ctx);
  gguf_free(gctx);
  const bool eligible = (eligible_matrix > 0) && (eligible_matrix * 2 >= total_matrix);
  LOGI("SME2 model eligibility: eligible=%d (matrix_tensors=%lld/%lld)",
       eligible ? 1 : 0, static_cast<long long>(eligible_matrix),
       static_cast<long long>(total_matrix));
  return eligible;
}

/* Return length of prefix consisting of complete UTF-8 sequences (plus any invalid bytes
 * that cannot be completed by future tokens), leaving only a valid incomplete trailing sequence. */
size_t utf8_complete_prefix_len(const std::string& s) {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const uint8_t c = static_cast<uint8_t>(s[i]);
    if (c < 0x80u) {
      ++i;
    } else if ((c & 0xE0u) == 0xC0u) {
      if (i + 2u > n) break;
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      i += ((c1 & 0xC0u) == 0x80u) ? 2u : 1u;
    } else if ((c & 0xF0u) == 0xE0u) {
      if (i + 3u > n) break;
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      const uint8_t c2 = static_cast<uint8_t>(s[i + 2u]);
      if ((c1 & 0xC0u) != 0x80u) {
        ++i;
      } else if ((c2 & 0xC0u) != 0x80u) {
        i += 2u;
      } else {
        i += 3u;
      }
    } else if ((c & 0xF8u) == 0xF0u) {
      if (i + 4u > n) break;
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      const uint8_t c2 = static_cast<uint8_t>(s[i + 2u]);
      const uint8_t c3 = static_cast<uint8_t>(s[i + 3u]);
      if ((c1 & 0xC0u) != 0x80u) {
        ++i;
      } else if ((c2 & 0xC0u) != 0x80u) {
        i += 2u;
      } else if ((c3 & 0xC0u) != 0x80u) {
        i += 3u;
      } else {
        i += 4u;
      }
    } else {
      ++i;
    }
  }
  return i;
}

/* Safely decode UTF-8 bytes into UTF-16 jchars for JNI NewString (CheckJNI-safe for
 * 4-byte supplementary codepoints, NUL bytes, and malformed/truncated sequences). */
jstring to_jstring(JNIEnv* env, const std::string& s) {
  std::vector<jchar> utf16;
  utf16.reserve(s.size());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const uint8_t c = static_cast<uint8_t>(s[i]);
    if (c < 0x80u) {
      utf16.push_back(static_cast<jchar>(c));
      ++i;
    } else if ((c & 0xE0u) == 0xC0u && i + 1u < n) {
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      if ((c1 & 0xC0u) == 0x80u) {
        const uint32_t cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
        if (cp >= 0x80u) {
          utf16.push_back(static_cast<jchar>(cp));
          i += 2u;
          continue;
        }
      }
      utf16.push_back(static_cast<jchar>(0xFFFDu));
      ++i;
    } else if ((c & 0xF0u) == 0xE0u && i + 2u < n) {
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      const uint8_t c2 = static_cast<uint8_t>(s[i + 2u]);
      if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
        const uint32_t cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
          utf16.push_back(static_cast<jchar>(cp));
          i += 3u;
          continue;
        }
      }
      utf16.push_back(static_cast<jchar>(0xFFFDu));
      ++i;
    } else if ((c & 0xF8u) == 0xF0u && i + 3u < n) {
      const uint8_t c1 = static_cast<uint8_t>(s[i + 1u]);
      const uint8_t c2 = static_cast<uint8_t>(s[i + 2u]);
      const uint8_t c3 = static_cast<uint8_t>(s[i + 3u]);
      if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
        const uint32_t cp =
            ((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) {
          const uint32_t adj = cp - 0x10000u;
          utf16.push_back(static_cast<jchar>(0xD800u + (adj >> 10)));
          utf16.push_back(static_cast<jchar>(0xDC00u + (adj & 0x3FFu)));
          i += 4u;
          continue;
        }
      }
      utf16.push_back(static_cast<jchar>(0xFFFDu));
      ++i;
    } else {
      utf16.push_back(static_cast<jchar>(0xFFFDu));
      ++i;
    }
  }
  return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

std::string from_jstring(JNIEnv* env, jstring js) {
  if (!js) return "";
  const char* chars = env->GetStringUTFChars(js, nullptr);
  if (!chars) return "";
  std::string out(chars);
  env->ReleaseStringUTFChars(js, chars);
  return out;
}

bool contains_ci(const char* hay, const char* needle) {
  if (!hay || !needle || !needle[0]) return false;
  const size_t nlen = std::strlen(needle);
  for (const char* p = hay; *p; ++p) {
    size_t i = 0;
    while (i < nlen && p[i]) {
      unsigned char a = static_cast<unsigned char>(p[i]);
      unsigned char b = static_cast<unsigned char>(needle[i]);
      if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a + ('a' - 'A'));
      if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b + ('a' - 'A'));
      if (a != b) break;
      ++i;
    }
    if (i == nlen) return true;
  }
  return false;
}

ggml_backend_dev_t find_device_by_type(bool want_gpu) {
  const size_t count = ggml_backend_dev_count();
  for (size_t i = 0; i < count; ++i) {
    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
    if (!dev) continue;
    const auto t = ggml_backend_dev_type(dev);
    if (want_gpu && (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
      return dev;
    }
    if (!want_gpu && t == GGML_BACKEND_DEVICE_TYPE_CPU) {
      return dev;
    }
  }
  return nullptr;
}

void log_callback(enum ggml_log_level level, const char* text, void* /*user_data*/) {
  if (!text) return;
  if (level == GGML_LOG_LEVEL_ERROR) {
    __android_log_print(ANDROID_LOG_ERROR, "llama.cpp", "%s", text);
  } else if (level == GGML_LOG_LEVEL_WARN) {
    __android_log_print(ANDROID_LOG_WARN, "llama.cpp", "%s", text);
  } else if (level == GGML_LOG_LEVEL_INFO) {
    __android_log_print(ANDROID_LOG_INFO, "llama.cpp", "%s", text);
  }
}

std::string u64_str(uint64_t v) { return std::to_string(v); }
std::string u32_str(uint32_t v) { return std::to_string(v); }
std::string i32_str(int32_t v) { return std::to_string(v); }

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeConfigureBridge(
    JNIEnv* env, jclass /*clazz*/, jint mode, jstring explicit_path, jint expected_identity) {
  const std::string path = from_jstring(env, explicit_path);
  const int rc = fs_vk_bridge_configure(
      static_cast<int>(mode), path.empty() ? nullptr : path.c_str(),
      static_cast<int>(expected_identity));
  if (rc != 0) {
    fs_vk_bridge_telemetry_t tel;
    fs_vk_bridge_get_telemetry(&tel);
    set_error(std::string("bridge configure failed: ") + tel.error_detail);
  }
  return static_cast<jint>(rc);
}

JNIEXPORT jobjectArray JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetBridgeTelemetry(
    JNIEnv* env, jclass /*clazz*/) {
  fs_vk_bridge_telemetry_t tel;
  fs_vk_bridge_get_telemetry(&tel);
  const std::string fields[20] = {
      i32_str(tel.configured),
      i32_str(tel.loaded),
      i32_str(tel.identity_verified),
      i32_str(tel.identity_mismatch),
      i32_str(tel.is_freepvr),
      i32_str(tel.has_ext_memory_dmabuf),
      i32_str(tel.has_ext_semaphore_fd),
      u32_str(tel.vendor_id),
      u32_str(tel.device_id),
      u32_str(tel.api_version),
      u32_str(tel.driver_version),
      u32_str(tel.driver_id),
      i32_str(tel.error_code),
      u64_str(tel.cmd_dispatch_count),
      u64_str(tel.queue_submit_count),
      u64_str(tel.mock_fallbacks),
      std::string(tel.driver_name),
      std::string(tel.driver_info),
      std::string(tel.device_name),
      std::string(tel.error_detail),
  };
  jclass str_cls = env->FindClass("java/lang/String");
  if (!str_cls) return nullptr;
  jobjectArray arr = env->NewObjectArray(20, str_cls, nullptr);
  if (!arr) return nullptr;
  for (jsize i = 0; i < 20; ++i) {
    jstring js = to_jstring(env, fields[i]);
    env->SetObjectArrayElement(arr, i, js);
    env->DeleteLocalRef(js);
  }
  return arr;
}

JNIEXPORT void JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeResetBridgeCounters(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  fs_vk_bridge_reset_counters();
}

JNIEXPORT jint JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeInitBackends(
    JNIEnv* env, jclass /*clazz*/, jstring native_lib_dir, jboolean enable_vulkan,
    jboolean disable_vulkan_f16) {
  const bool want_vk = static_cast<bool>(enable_vulkan);
  const bool want_no_f16 = static_cast<bool>(disable_vulkan_f16);
  if (g_backend_initialized) {
    if (g_vulkan_enabled != want_vk || (want_vk && g_vulkan_f16_disabled != want_no_f16)) {
      set_error("backend already initialized with different Vulkan/FP16 mode; restart worker");
      return -1;
    }
    return 0;
  }

  llama_log_set(log_callback, nullptr);
  const std::string dir = from_jstring(env, native_lib_dir);
  if (dir.empty()) {
    set_error("nativeLibDir is empty");
    return -1;
  }

  ggml_backend_reg_t cpu_reg = nullptr;
  for (const char* soname : kAndroidCpuVariants) {
    const std::string candidate = dir + "/" + soname;
    const char* cpu_load = (access(candidate.c_str(), R_OK) == 0) ? candidate.c_str() : soname;
    cpu_reg = ggml_backend_load(cpu_load);
    if (cpu_reg) {
      g_cpu_variant = soname;
      LOGI("loaded CPU backend variant: %s", cpu_load);
      break;
    }
  }
  if (!cpu_reg) {
    set_error("failed to load any ARM64 CPU backend variant");
    return -2;
  }

  if (want_vk) {
    if (want_no_f16) {
      setenv("GGML_VK_DISABLE_F16", "1", 1);
      LOGI("GGML_VK_DISABLE_F16=1 enabled (FP32 verification mode)");
    } else {
      unsetenv("GGML_VK_DISABLE_F16");
    }
    const std::string vk_file = dir + "/libggml-vulkan.so";
    const char* vk_load = (access(vk_file.c_str(), R_OK) == 0) ? vk_file.c_str() : "libggml-vulkan.so";
    ggml_backend_reg_t vk_reg = ggml_backend_load(vk_load);
    if (!vk_reg) {
      fs_vk_bridge_telemetry_t tel;
      fs_vk_bridge_get_telemetry(&tel);
      set_error(std::string("failed to load Vulkan backend: ") + vk_load +
                (tel.error_detail[0] ? std::string(" | ") + tel.error_detail : ""));
      return -3;
    }
    LOGI("loaded Vulkan backend from %s", vk_load);
  } else if (fs_sme2_plugin_probe_available() == 1) {
    const std::string sme2_file = dir + "/libggml-freesched.so";
    const char* sme2_load =
        (access(sme2_file.c_str(), R_OK) == 0) ? sme2_file.c_str() : "libggml-freesched.so";
    ggml_backend_reg_t sme2_reg = ggml_backend_load(sme2_load);
    if (sme2_reg) {
      g_sme2_loaded = true;
      LOGI("loaded FreeSched SME2 ACCEL backend from %s", sme2_load);
    } else {
      LOGI("FreeSched SME2 ACCEL backend load skipped (%s); falling back to NEON", sme2_load);
    }
  }

  llama_backend_init();

  const size_t dev_count = ggml_backend_dev_count();
  LOGI("registered %zu ggml devices (cpu_variant=%s)", dev_count, g_cpu_variant.c_str());
  for (size_t i = 0; i < dev_count; ++i) {
    ggml_backend_dev_t d = ggml_backend_dev_get(i);
    LOGI("  dev[%zu]: name=%s desc=%s type=%d", i,
         ggml_backend_dev_name(d),
         ggml_backend_dev_description(d),
         static_cast<int>(ggml_backend_dev_type(d)));
  }

  if (want_vk) {
    ggml_backend_dev_t gpu = find_device_by_type(true);
    fs_vk_bridge_telemetry_t tel;
    fs_vk_bridge_get_telemetry(&tel);
    if (!gpu || !tel.identity_verified || tel.identity_mismatch) {
      set_error(tel.error_detail[0] ? std::string(tel.error_detail)
                                    : "no verified Vulkan GPU device registered by ggml-vulkan");
      return -4;
    }
  }

  g_backend_initialized = true;
  g_vulkan_enabled = want_vk;
  g_vulkan_f16_disabled = want_no_f16;
  g_last_error.clear();
  return 0;
}

JNIEXPORT jstring JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetCpuVariant(
    JNIEnv* env, jclass /*clazz*/) {
  return to_jstring(env, g_cpu_variant);
}

JNIEXPORT jboolean JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeProbeSme2(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  return fs_sme2_plugin_probe_available() == 1 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlongArray JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetSme2Telemetry(
    JNIEnv* env, jclass /*clazz*/) {
  fs_sme2_plugin_telemetry_t tel{};
  fs_sme2_plugin_get_telemetry(&tel);
  jlong vals[9] = {
      static_cast<jlong>(tel.symbols_resolved),
      static_cast<jlong>(tel.sme2_available),
      static_cast<jlong>(tel.sme2_active),
      static_cast<jlong>(tel.prefill_dispatches),
      static_cast<jlong>(tel.decode_dispatches),
      static_cast<jlong>(tel.direct_fallbacks),
      static_cast<jlong>(tel.packed_tensors),
      static_cast<jlong>(tel.packed_bytes),
      static_cast<jlong>(tel.evicted_bytes),
  };
  jlongArray arr = env->NewLongArray(9);
  if (arr) {
    env->SetLongArrayRegion(arr, 0, 9, vals);
  }
  return arr;
}

JNIEXPORT jdouble JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetPeakRssMib(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  return static_cast<jdouble>(read_peak_rss_mib());
}

JNIEXPORT void JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeRequestCancel(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  g_cancel_requested.store(true, std::memory_order_relaxed);
}

JNIEXPORT void JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeClearCancel(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  g_cancel_requested.store(false, std::memory_order_relaxed);
}

JNIEXPORT jboolean JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeIsCancelRequested(
    JNIEnv* /*env*/, jclass /*clazz*/) {
  return g_cancel_requested.load(std::memory_order_relaxed) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetDeviceSummary(
    JNIEnv* env, jclass /*clazz*/) {
  std::string out;
  const size_t dev_count = ggml_backend_dev_count();
  for (size_t i = 0; i < dev_count; ++i) {
    ggml_backend_dev_t d = ggml_backend_dev_get(i);
    if (!out.empty()) out += "; ";
    out += ggml_backend_dev_name(d);
    out += " (";
    out += ggml_backend_dev_description(d);
    out += ")";
  }
  return to_jstring(env, out);
}

JNIEXPORT jlong JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeLoadModelFromFd(
    JNIEnv* env, jclass /*clazz*/, jint fd, jint n_gpu_layers, jint n_ctx, jint n_threads,
    jboolean use_mmap, jdoubleArray out_meta) {
  if (fd < 0 || n_ctx <= 0 || n_threads <= 0) {
    set_error("invalid model load arguments");
    return 0;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    set_error("model descriptor is not a non-empty seekable regular file");
    return 0;
  }
  if (lseek(fd, 0, SEEK_SET) != 0) {
    set_error("model descriptor is not seekable");
    return 0;
  }

  const bool want_gpu = (n_gpu_layers > 0 && g_vulkan_enabled);
  ggml_backend_dev_t gpu_dev = want_gpu ? find_device_by_type(true) : nullptr;
  ggml_backend_dev_t cpu_dev = find_device_by_type(false);
  if (want_gpu && !gpu_dev) {
    set_error("GPU offload requested but no Vulkan ggml device is available");
    return 0;
  }

  std::vector<ggml_backend_dev_t> devs;
  if (want_gpu && gpu_dev) {
    devs.push_back(gpu_dev);
  }
  if (cpu_dev) {
    devs.push_back(cpu_dev);
  }
  devs.push_back(nullptr);

  const int dup_fd = dup(static_cast<int>(fd));
  if (dup_fd < 0) {
    set_error("dup(model_fd) failed");
    return 0;
  }
  FILE* fp = fdopen(dup_fd, "rb");
  if (!fp) {
    close(dup_fd);
    set_error("fdopen(model_fd) failed");
    return 0;
  }

  const bool model_uses_sme2 = (!want_gpu && g_sme2_loaded && model_is_sme2_eligible(fp));

  const auto t0 = std::chrono::steady_clock::now();
  llama_model* model = nullptr;
  bool mmap_used = static_cast<bool>(use_mmap);

  auto try_load = [&](enum llama_load_mode mode) -> llama_model* {
    std::fseek(fp, 0, SEEK_SET);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = want_gpu ? n_gpu_layers : 0;
    mp.load_mode = mode;
    /* Keep mp.devices null only when this model actually uses FreeSched_SME2 so llama_context
     * orders ACCEL (FreeSched_SME2) before CPU; unsupported models retain standard CPU devs. */
    mp.devices = model_uses_sme2 ? nullptr : devs.data();
    mp.main_gpu = 0;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    if (model_uses_sme2) {
      /* Avoid CPU_REPACK duplicating weights when FreeSched_SME2 owns packed dispatch. */
      mp.use_extra_bufts = false;
    }
    return llama_model_load_from_file_ptr(fp, mp);
  };

  if (use_mmap) {
    model = try_load(LLAMA_LOAD_MODE_MMAP);
    if (!model) {
      LOGI("mmap load failed, retrying with LLAMA_LOAD_MODE_NONE");
      mmap_used = false;
      model = try_load(LLAMA_LOAD_MODE_NONE);
    }
  } else {
    model = try_load(LLAMA_LOAD_MODE_NONE);
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (!model) {
    std::fclose(fp);
    set_error("llama_model_load_from_file_ptr failed on model fd");
    return 0;
  }

  const double load_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const int32_t total_layers = llama_model_n_layer(model);
  const int32_t offloaded = want_gpu
                                ? (n_gpu_layers > total_layers ? total_layers : n_gpu_layers)
                                : 0;

  auto* h = new LoadedModelHandle();
  h->model = model;
  h->fp = fp;
  h->n_ctx = n_ctx;
  h->n_threads = n_threads;
  h->n_gpu_layers_requested = want_gpu ? n_gpu_layers : 0;
  h->n_gpu_layers_offloaded = offloaded;
  h->mmap_used = mmap_used;
  h->use_vulkan = want_gpu;
  h->use_sme2 = model_uses_sme2;

  if (out_meta && env->GetArrayLength(out_meta) >= 4) {
    jdouble meta[4] = {load_ms, static_cast<jdouble>(offloaded), mmap_used ? 1.0 : 0.0,
                       static_cast<jdouble>(total_layers)};
    env->SetDoubleArrayRegion(out_meta, 0, 4, meta);
  }
  LOGI("model loaded ms=%.1f layers=%d offloaded=%d mmap=%d gpu=%d",
       load_ms, total_layers, offloaded, mmap_used ? 1 : 0, want_gpu ? 1 : 0);
  g_last_error.clear();
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(h));
}

JNIEXPORT void JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeUnloadModel(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
  auto* h = reinterpret_cast<LoadedModelHandle*>(static_cast<uintptr_t>(handle));
  if (!h) return;
  fs_sme2_plugin_clear_cache();
  if (h->model) {
    llama_model_free(h->model);
    h->model = nullptr;
  }
  if (h->fp) {
    std::fclose(h->fp);
    h->fp = nullptr;
  }
  delete h;
}

JNIEXPORT jstring JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGenerateGreedy(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jstring jprompt, jint max_tokens, jint /*seed*/,
    jboolean flash_attn_enabled, jdoubleArray out_stats, jintArray out_token_ids, jobject callback) {
  auto* h = reinterpret_cast<LoadedModelHandle*>(static_cast<uintptr_t>(handle));
  if (!h || !h->model || max_tokens <= 0) {
    set_error("invalid generation arguments");
    return nullptr;
  }
  if (g_cancel_requested.load(std::memory_order_relaxed)) {
    if (out_stats && env->GetArrayLength(out_stats) >= 6) {
      jdouble zeros[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      env->SetDoubleArrayRegion(out_stats, 0, 6, zeros);
    }
    return to_jstring(env, "");
  }
  const std::string prompt = from_jstring(env, jprompt);
  const llama_vocab* vocab = llama_model_get_vocab(h->model);
  if (!vocab) {
    set_error("model vocab is null");
    return nullptr;
  }

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(h->n_ctx);
  cp.n_batch = static_cast<uint32_t>(h->n_ctx < 256 ? h->n_ctx : 256);
  cp.n_ubatch = cp.n_batch;
  if (!h->use_vulkan && h->use_sme2) {
    /* Keep ggml-cpu single-threaded (-t 1 -tb 1) so its spinning threadpool does not contend
     * with FreeSched_SME2's 1T F16-FMOPA prefill or multi-thread stateless SMLAL decode pool. */
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    fs_sme2_plugin_set_decode_threads(h->n_threads);
    fs_sme2_plugin_reset_counters();
  } else {
    cp.n_threads = h->n_threads;
    cp.n_threads_batch = h->n_threads;
    if (!h->use_vulkan && g_sme2_loaded) {
      fs_sme2_plugin_reset_counters();
    }
  }
  cp.flash_attn_type =
      flash_attn_enabled ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

  llama_context* ctx = llama_init_from_model(h->model, cp);
  if (!ctx) {
    set_error("llama_init_from_model failed");
    return nullptr;
  }

  std::vector<llama_token> prompt_tokens(prompt.size() + 32);
  int32_t n_prompt = llama_tokenize(
      vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
      prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, true);
  if (n_prompt < 0) {
    prompt_tokens.resize(static_cast<size_t>(-n_prompt) + 4);
    n_prompt = llama_tokenize(
        vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, true);
  }
  if (n_prompt <= 0) {
    llama_free(ctx);
    set_error("prompt tokenization failed");
    return nullptr;
  }
  prompt_tokens.resize(static_cast<size_t>(n_prompt));

  /* Reserve KV headroom for generation and trim oldest tokens when prompt exceeds context budget. */
  const int32_t gen_reserve = (max_tokens < h->n_ctx / 2) ? max_tokens : (h->n_ctx / 2);
  const int32_t max_prompt = (h->n_ctx - gen_reserve > 1) ? (h->n_ctx - gen_reserve) : 1;
  if (n_prompt > max_prompt) {
    const size_t drop = static_cast<size_t>(n_prompt - max_prompt);
    prompt_tokens.erase(prompt_tokens.begin(), prompt_tokens.begin() + static_cast<ptrdiff_t>(drop));
    n_prompt = static_cast<int32_t>(prompt_tokens.size());
  }

  llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
  llama_sampler* smpl = llama_sampler_chain_init(sparams);
  llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

  jmethodID on_token_mid = nullptr;
  if (callback) {
    jclass cb_cls = env->GetObjectClass(callback);
    on_token_mid = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(cb_cls);
  }

  const auto wall_start = std::chrono::steady_clock::now();
  const auto prefill_start = wall_start;
  const int32_t batch_cap = static_cast<int32_t>(cp.n_batch > 0u ? cp.n_batch : 1u);
  bool cancelled_in_prefill = false;
  for (int32_t off = 0; off < n_prompt; off += batch_cap) {
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
      cancelled_in_prefill = true;
      break;
    }
    const int32_t chunk = (n_prompt - off < batch_cap) ? (n_prompt - off) : batch_cap;
    llama_batch batch = llama_batch_get_one(prompt_tokens.data() + off, chunk);
    if (llama_decode(ctx, batch) != 0) {
      llama_sampler_free(smpl);
      llama_free(ctx);
      set_error("prompt prefill llama_decode failed");
      return nullptr;
    }
  }
  const auto prefill_end = std::chrono::steady_clock::now();

  std::string output;
  std::string utf8_pending;
  std::vector<int32_t> generated_ids;
  generated_ids.reserve(static_cast<size_t>(max_tokens));

  double ttft_ms = std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();
  bool got_first_token = false;
  auto decode_start = prefill_end;

  const int32_t max_gen_room = (h->n_ctx - n_prompt > 0) ? (h->n_ctx - n_prompt) : 0;
  const int32_t effective_max_tokens = (max_tokens < max_gen_room) ? max_tokens : max_gen_room;
  for (int i = 0; !cancelled_in_prefill && i < effective_max_tokens; ++i) {
    if (g_cancel_requested.load(std::memory_order_relaxed)) {
      break;
    }
    const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
    if (!got_first_token) {
      const auto first_tok_t = std::chrono::steady_clock::now();
      ttft_ms = std::chrono::duration<double, std::milli>(first_tok_t - prefill_start).count();
      decode_start = first_tok_t;
      got_first_token = true;
    }
    if (llama_vocab_is_eog(vocab, tok)) {
      break;
    }
    generated_ids.push_back(static_cast<int32_t>(tok));

    char buf[256];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n > 0) {
      output.append(buf, static_cast<size_t>(n));
      if (callback && on_token_mid) {
        utf8_pending.append(buf, static_cast<size_t>(n));
        const size_t ready = utf8_complete_prefix_len(utf8_pending);
        if (ready > 0u) {
          std::string chunk = utf8_pending.substr(0, ready);
          utf8_pending.erase(0, ready);
          jstring jp = to_jstring(env, chunk);
          env->CallVoidMethod(callback, on_token_mid, jp);
          env->DeleteLocalRef(jp);
        }
      }
    }

    if (i + 1 >= max_tokens) {
      break;
    }
    llama_token next_tok = tok;
    llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
    if (llama_decode(ctx, next_batch) != 0) {
      set_error("decode step llama_decode failed");
      llama_sampler_free(smpl);
      llama_free(ctx);
      return nullptr;
    }
  }

  if (callback && on_token_mid && !utf8_pending.empty()) {
    jstring jp = to_jstring(env, utf8_pending);
    env->CallVoidMethod(callback, on_token_mid, jp);
    env->DeleteLocalRef(jp);
    utf8_pending.clear();
  }

  const auto wall_end = std::chrono::steady_clock::now();
  const double prefill_ms =
      std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();
  const double decode_ms =
      std::chrono::duration<double, std::milli>(wall_end - decode_start).count();
  const double total_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  const double prefill_tps = prefill_ms > 0.0 ? (n_prompt * 1000.0 / prefill_ms) : 0.0;
  const int32_t n_gen = static_cast<int32_t>(generated_ids.size());
  const double decode_tps =
      (decode_ms > 0.0 && n_gen > 1) ? ((n_gen - 1) * 1000.0 / decode_ms) : 0.0;

  if (out_stats && env->GetArrayLength(out_stats) >= 8) {
    jdouble stats[8] = {
        static_cast<jdouble>(n_prompt),
        static_cast<jdouble>(n_gen),
        ttft_ms,
        prefill_tps,
        decode_tps,
        total_wall_ms,
        prefill_ms,
        decode_ms,
    };
    env->SetDoubleArrayRegion(out_stats, 0, 8, stats);
  }
  if (out_token_ids && !generated_ids.empty()) {
    const jsize cap = env->GetArrayLength(out_token_ids);
    const jsize copy_n = static_cast<jsize>(generated_ids.size()) < cap
                             ? static_cast<jsize>(generated_ids.size())
                             : cap;
    env->SetIntArrayRegion(out_token_ids, 0, copy_n, generated_ids.data());
  }

  llama_sampler_free(smpl);
  llama_free(ctx);
  (void)contains_ci;
  g_last_error.clear();
  return to_jstring(env, output);
}

JNIEXPORT jstring JNICALL
Java_com_freesilicon_freesched_llamacpp_LlamaCppNative_nativeGetLastError(
    JNIEnv* env, jclass /*clazz*/) {
  return to_jstring(env, g_last_error);
}

}  // extern "C"
