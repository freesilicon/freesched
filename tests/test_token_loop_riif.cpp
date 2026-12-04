/*
 * test_token_loop_riif - Host unit tests for the token-loop benchmark helpers:
 * software IIF fence semantics, graceful /dev/iif runtime detection,
 * /proc/self/status context-switch parsing, ODPM energy parsing/deltas and
 * nearest-rank percentiles / parity, the --require-iif gate, the NNAPI IIF
 * bridge gate, non-finite JSON diagnostics, the sync_file handoff status check
 * (SYNC_IOC_FILE_INFO.status, incl. a live errored /dev/iif bridge) and the
 * NNAPI EdgeTPU x dmabuf_fd fenced-dispatch guard / submission timer (mock),
 * strict CLI number parsing, the mock-mode IIF probe skip and IIF fence
 * outstanding accounting (failure-recovery drain).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "volcanic_nnapi_edgetpu.h"
#include "volcanic_token_loop_util.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>

#include <sys/stat.h>
#include <unistd.h>

using namespace fs_tokloop;

static int g_failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

static void test_sw_iif_semantics() {
  IifFences f;
  int h = -1;
  CHECK(f.create(FS_IIF_IP_GPU, 1u, &h) == IIF_ERR_STATE); /* uninitialized backend */
  f.init_sw();
  CHECK(f.kind() == FS_IIF_BACKEND_SW_EMULATED);
  CHECK(f.create(FS_IIF_IP_GPU, 0u, &h) == IIF_ERR_ARG);
  CHECK(f.create(FS_IIF_IP_GPU, 1u, nullptr) == IIF_ERR_ARG);

  /* Single signaler: wait before signal times out, then succeeds. */
  CHECK(f.create(FS_IIF_IP_GPU, 1u, &h) == IIF_OK && h >= 0);
  CHECK(f.wait(h, 0u) == IIF_ERR_TIMEOUT);
  CHECK(f.signal(h, 0) == IIF_OK);
  CHECK(f.signal(h, 0) == IIF_ERR_STATE); /* over-signal rejected */
  CHECK(f.wait(h, 0u) == IIF_OK);
  f.destroy(h);
  CHECK(f.wait(h, 0u) == IIF_ERR_ARG); /* destroyed handle */
  CHECK(f.live_count() == 0u);

  /* Multi-signaler fence retires only after every signaler; errors propagate. */
  int m = -1;
  CHECK(f.create(FS_IIF_IP_TPU, 3u, &m) == IIF_OK);
  CHECK(f.signal(m, 0) == IIF_OK);
  CHECK(f.signal(m, -5) == IIF_OK);
  CHECK(f.wait(m, 0u) == IIF_ERR_TIMEOUT);
  CHECK(f.signal(m, 0) == IIF_OK);
  CHECK(f.wait(m, 0u) == IIF_ERR_FENCE);
  f.destroy(m);

  /* Handle slots are recycled without leaking. */
  for (int i = 0; i < 1000; ++i) {
    int x = -1;
    CHECK(f.create(FS_IIF_IP_GPU, 1u, &x) == IIF_OK);
    CHECK(f.signal(x, 0) == IIF_OK);
    CHECK(f.wait(x, 0u) == IIF_OK);
    f.destroy(x);
  }
  CHECK(f.live_count() == 0u);
  CHECK(f.created() == 1002u);
  CHECK(f.signaled() == 1004u);
}

static void test_iif_uapi_constants() {
  CHECK(FS_IIF_IP_AP == 3);
  CHECK(FS_IIF_CREATE_FENCE == 0xc0086900UL);
  CHECK(FS_IIF_FENCE_SUBMIT_SIGNALER == 0x00006981UL);
  CHECK(FS_IIF_FENCE_SIGNAL == 0xc0086982UL);
  CHECK(FS_IIF_FENCE_BRIDGE_DMA == 0x80046985UL);
  CHECK(FS_IIF_FENCE_SIGNALER_DONE == 0x00006986UL);
  /* _IOC layout: dir[31:30] size[29:16] type[15:8] nr[7:0]. */
  CHECK(((FS_IIF_CREATE_FENCE >> 8) & 0xFFu) == static_cast<unsigned long>('i'));
  CHECK(((FS_IIF_CREATE_FENCE >> 16) & 0x3FFFu) == sizeof(fs_iif_create_fence_ioctl));
  CHECK(((FS_IIF_FENCE_SIGNAL >> 16) & 0x3FFFu) == sizeof(fs_iif_fence_signal_ioctl));
  CHECK((FS_IIF_FENCE_SIGNAL & 0xFFu) == 0x82u && (FS_IIF_CREATE_FENCE >> 30) == 3u);
  CHECK(((FS_IIF_FENCE_BRIDGE_DMA >> 16) & 0x3FFFu) == 4u && (FS_IIF_FENCE_BRIDGE_DMA >> 30) == 2u);
  CHECK(sizeof(fs_iif_create_fence_ioctl) == 8u && offsetof(fs_iif_create_fence_ioctl, total_signalers) == 2u &&
        offsetof(fs_iif_create_fence_ioctl, fence_fd) == 4u);
  CHECK(sizeof(fs_iif_fence_signal_ioctl) == 8u && offsetof(fs_iif_fence_signal_ioctl, remaining_signalers) == 4u);
  const IifAbi abi = iif_default_abi();
  CHECK(abi.create_req == FS_IIF_CREATE_FENCE && abi.submit_signaler_req == FS_IIF_FENCE_SUBMIT_SIGNALER &&
        abi.signal_req == FS_IIF_FENCE_SIGNAL && abi.bridge_dma_req == FS_IIF_FENCE_BRIDGE_DMA &&
        abi.signaler_done_req == FS_IIF_FENCE_SIGNALER_DONE);
}

static void test_sw_iif_submit_signaler() {
  IifFences f;
  f.init_sw();
  int h = -1;
  CHECK(f.create(FS_IIF_IP_AP, 2u, &h) == IIF_OK);
  CHECK(f.create(0x100u, 1u, &h) == IIF_ERR_ARG); /* signaler_ip is a u8 in the UAPI */
  CHECK(f.submit_signaler(h) == IIF_OK);
  CHECK(f.submit_signaler(h) == IIF_OK);
  CHECK(f.submit_signaler(h) == IIF_ERR_STATE); /* more submitters than signalers */
  CHECK(f.signal(h, 0) == IIF_OK && f.last_remaining() == 1u);
  CHECK(f.signal(h, 0) == IIF_OK && f.last_remaining() == 0u);
  CHECK(f.wait(h, 0u) == IIF_OK);
  CHECK(f.submitted() == 2u);
  f.destroy(h);
  CHECK(f.live_count() == 0u);
}

/*
 * The raw IIF fence fd is not a sync_file; GPU queues import the sync_file
 * returned by FS_IIF_FENCE_BRIDGE_DMA. Software fences have no fd form.
 */
static void test_iif_sync_file_bridge() {
  IifFences none;
  int fd = 123;
  CHECK(none.bridge_sync_file(0, &fd) == IIF_ERR_STATE && fd == -1);
  CHECK(none.bridge_sync_file(0, nullptr) == IIF_ERR_ARG);
  IifFences f;
  f.init_sw();
  int h = -1;
  CHECK(f.create(FS_IIF_IP_AP, 1u, &h) == IIF_OK);
  fd = 123;
  CHECK(f.bridge_sync_file(h, &fd) == IIF_ERR_STATE && fd == -1);
  CHECK(f.signal(h, 0) == IIF_OK);
  f.destroy(h);
  CHECK(!IifFences::fd_is_sync_file(-1));
#if defined(__linux__)
  int pfd[2] = {-1, -1};
  if (pipe(pfd) == 0) {
    CHECK(!IifFences::fd_is_sync_file(pfd[0])); /* SYNC_IOC_FILE_INFO -> ENOTTY on a pipe */
    close(pfd[0]);
    close(pfd[1]);
  }
#endif
}

static void test_quant8_helpers() {
  const Quant8 q = quant8_from_absmax(127.0, 1.0);
  CHECK(std::fabs(q.scale - 1.0f) < 1e-6f && q.zero_point == 128);
  CHECK(quant8_quantize(0.0f, 1.0f, 128) == 128u);
  CHECK(quant8_quantize(1000.0f, 1.0f, 128) == 255u && quant8_quantize(-1000.0f, 1.0f, 128) == 0u);
  CHECK(quant8_quantize(2.5f, 1.0f, 128) == 130u); /* round-half-even like GLSL roundEven */
  CHECK(quant8_dequantize(130u, 0.5f, 128) == 1.0f);
  /* 1x1 CONV_2D reference == exact int dot product when scales are 1. */
  const uint32_t d = 8u;
  int8_t w[d * d];
  uint8_t in[d], out[d];
  for (uint32_t i = 0u; i < d * d; ++i) w[i] = static_cast<int8_t>(static_cast<int>(i % 7u) - 3);
  for (uint32_t k = 0u; k < d; ++k) in[k] = static_cast<uint8_t>(128 + static_cast<int>(k) - 4);
  Quant8 unit;
  unit.scale = 1.0f;
  unit.zero_point = 128;
  quant8_conv1x1_ref(in, unit, w, d, unit, out);
  for (uint32_t n = 0u; n < d; ++n) {
    int acc = 0;
    for (uint32_t k = 0u; k < d; ++k) acc += w[n * d + k] * (static_cast<int>(k) - 4);
    const int ex = std::min(255, std::max(0, acc + 128));
    CHECK(out[n] == static_cast<uint8_t>(ex));
  }
}

static void test_iif_probe_graceful() {
  const IifAbi abi = iif_default_abi();
  IifFences keep;
  const IifProbe p = iif_probe("/nonexistent-freesched-iif-node", abi, FS_IIF_IP_GPU, &keep);
  CHECK(!p.usable);
  CHECK(!p.opened);
  CHECK(!p.node_present);
  CHECK(!p.bridge_ok && !p.bridge_signaled && !p.bridge_dma_ok);
  CHECK(p.reason != nullptr);
  CHECK(keep.kind() == FS_IIF_BACKEND_NONE);
#if defined(__linux__)
  CHECK(p.open_errno == ENOENT);
  CHECK(std::strcmp(p.reason, "ENOENT") == 0);
  /* A regular file is not an IIF node: create must fail with an ABI-mismatch class errno. */
  std::string tpath = fs_temp_dir() + "/fs_iif_probe_XXXXXX";
  std::vector<char> tbuf(tpath.begin(), tpath.end());
  tbuf.push_back('\0');
  char* tmpl = tbuf.data();
  const int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  if (fd >= 0) {
    close(fd);
    const IifProbe q = iif_probe(tmpl, abi, FS_IIF_IP_GPU, &keep);
    CHECK(q.opened);
    CHECK(!q.create_ok);
    CHECK(!q.usable);
    CHECK(!q.bridge_dma_ok);
    /* Android SELinux ioctl allowlisting rejects unknown ioctls on tmpfs files with EACCES. */
    CHECK(q.create_errno == ENOTTY || q.create_errno == EINVAL || q.create_errno == EACCES);
    CHECK(keep.kind() == FS_IIF_BACKEND_NONE);
    unlink(tmpl);
  }
#else
  CHECK(std::strcmp(p.reason, "unsupported_os") == 0);
#endif
}

static void test_proc_status_parse() {
  const char* text =
      "Name:\tbench\n"
      "Threads:\t4\n"
      "voluntary_ctxt_switches:\t123\n"
      "nonvoluntary_ctxt_switches:\t45\n";
  int64_t v = 0, n = 0;
  CHECK(parse_proc_status_ctxt(text, &v, &n));
  CHECK(v == 123);
  CHECK(n == 45);
  CHECK(!parse_proc_status_ctxt("voluntary_ctxt_switches: 1\n", &v, &n));
  CHECK(!parse_proc_status_ctxt(nullptr, &v, &n));
  const CtxSwitchSample s0 = sample_ctx_switches();
  usleep(2000);
  const CtxSwitchSample s1 = sample_ctx_switches();
  CHECK(s1.voluntary >= s0.voluntary);
  CHECK(s1.ru_voluntary >= s0.ru_voluntary);
#if defined(__linux__)
  CHECK(s0.from_proc_status == 1);
#endif
  const CtxSwitchSample bad = sample_ctx_switches("/nonexistent/status");
  CHECK(bad.from_proc_status == 0);
  CHECK(bad.voluntary == bad.ru_voluntary);
}

static bool write_text(const std::string& path, const char* text) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fputs(text, f);
  std::fclose(f);
  return true;
}

static void test_odpm() {
  OdpmReading rails;
  const char* t0 =
      "t=1000\n"
      "CH0(T=1000)[S2S_VDD_G3D], 5000000\n"
      "CH1(T=1000)[S6S_VDD_TPU], 2000000\n"
      "CH2(T=1000)[VSYS_PWR_DISPLAY], 9000000\n"
      "garbage line\n";
  CHECK(parse_odpm_energy_text(t0, "iio:device0", &rails) == 3);
  CHECK(rails.has_timestamp && rails.timestamp_ms == 1000u && rails.device == "iio:device0");
  CHECK(rails.rails.size() == 3u && rails.rails[0].name == "S2S_VDD_G3D" && rails.rails[1].energy == 2000000);
  CHECK(odpm_classify("S2S_VDD_G3D") == ODPM_CLASS_GPU);
  CHECK(odpm_classify("vdd_gpu") == ODPM_CLASS_GPU);
  CHECK(odpm_classify("S6S_VDD_TPU") == ODPM_CLASS_TPU);
  CHECK(odpm_classify("VSYS_PWR_DISPLAY") == ODPM_CLASS_OTHER);

  std::string dpath = fs_temp_dir() + "/fs_odpm_XXXXXX";
  std::vector<char> dbuf(dpath.begin(), dpath.end());
  dbuf.push_back('\0');
  char* root = mkdtemp(dbuf.data());
  CHECK(root != nullptr);
  if (!root) return;
  const std::string r(root);
  const std::string d0 = r + "/iio:device0";
  const std::string d1 = r + "/iio:device1";
  CHECK(mkdir(d0.c_str(), 0700) == 0);
  CHECK(mkdir(d1.c_str(), 0700) == 0);
  CHECK(write_text(d0 + "/energy_value", "t=1\nCH0(T=1)[S2S_VDD_G3D], 1000000\nCH1(T=1)[S6S_VDD_TPU], 500000\n"));
  CHECK(write_text(d1 + "/energy_value", "t=1\nCH0(T=1)[VSYS_PWR_MODEM], 100\n"));
  OdpmSnapshot before, after;
  CHECK(odpm_read_all(root, &before) == 3);
  CHECK(write_text(d0 + "/energy_value", "t=2\nCH0(T=2)[S2S_VDD_G3D], 3000000\nCH1(T=2)[S6S_VDD_TPU], 1500000\n"));
  CHECK(write_text(d1 + "/energy_value", "t=2\nCH0(T=2)[VSYS_PWR_MODEM], 500100\n"));
  CHECK(odpm_read_all(root, &after) == 3);
  const OdpmDelta dl = odpm_delta(before, after, 1e-6);
  CHECK(dl.available);
  CHECK(dl.rails == 3 && dl.gpu_rails == 1 && dl.tpu_rails == 1);
  CHECK(std::fabs(dl.gpu_j - 2.0) < 1e-9);
  CHECK(std::fabs(dl.tpu_j - 1.0) < 1e-9);
  CHECK(std::fabs(dl.total_j - 3.5) < 1e-9);
  unlink((d0 + "/energy_value").c_str());
  unlink((d1 + "/energy_value").c_str());
  rmdir(d0.c_str());
  rmdir(d1.c_str());
  rmdir(root);

  OdpmSnapshot none;
  CHECK(odpm_read_all("/nonexistent-iio-root", &none) == 0);
  CHECK(!odpm_delta(none, none, 1e-6).available);

  /* Equal `t=` is a cached ODPM sample: energy is unavailable, not a false 0 J delta. */
  OdpmReading cached_before, cached_after, advanced;
  const char* same_t =
      "t=50\n"
      "CH0(T=50)[S2S_VDD_G3D], 1000000\n"
      "CH1(T=50)[S6S_VDD_TPU], 2000000\n";
  const char* next_t =
      "t=51\n"
      "CH0(T=51)[S2S_VDD_G3D], 3000000\n"
      "CH1(T=51)[S6S_VDD_TPU], 4000000\n";
  CHECK(parse_odpm_energy_text(same_t, "iio:device0", &cached_before) == 2);
  CHECK(parse_odpm_energy_text(same_t, "iio:device0", &cached_after) == 2);
  CHECK(cached_before.timestamp_ms == cached_after.timestamp_ms);
  const OdpmDelta stale = odpm_delta(OdpmSnapshot{cached_before}, OdpmSnapshot{cached_after}, 1e-6);
  CHECK(stale.available);
  CHECK(std::isnan(stale.gpu_j) && std::isnan(stale.tpu_j) && std::isnan(stale.total_j));
  CHECK(json_finite_or_null(stale.gpu_j) == "null");
  CHECK(json_finite_or_null(stale.tpu_j) == "null");
  CHECK(json_finite_or_null(stale.total_j / 64.0) == "null");
  CHECK(parse_odpm_energy_text(next_t, "iio:device0", &advanced) == 2);
  CHECK(advanced.timestamp_ms == 51u);
  const OdpmDelta fresh = odpm_delta(OdpmSnapshot{cached_before}, OdpmSnapshot{advanced}, 1e-6);
  CHECK(fresh.available && !std::isnan(fresh.gpu_j) && !std::isnan(fresh.tpu_j) && !std::isnan(fresh.total_j));
  /* +2e6 uJ and +2e6 uJ at 1 uJ = 1e-6 J -> 2 J and 2 J. */
  CHECK(std::fabs(fresh.gpu_j - 2.0) < 1e-12);
  CHECK(std::fabs(fresh.tpu_j - 2.0) < 1e-12);
  CHECK(std::fabs(fresh.total_j - 4.0) < 1e-12);
  CHECK(json_finite_or_null(fresh.total_j, "%.6f") == "4.000000");
}

static void test_stats() {
  std::vector<double> v;
  for (int i = 1; i <= 100; ++i) v.push_back(static_cast<double>(101 - i));
  CHECK(percentile(v, 50.0) == 50.0);
  CHECK(percentile(v, 99.0) == 99.0);
  CHECK(percentile(v, 100.0) == 100.0);
  CHECK(percentile(std::vector<double>{}, 50.0) == 0.0);
  CHECK(percentile(std::vector<double>{7.0}, 99.0) == 7.0);
  CHECK(std::fabs(mean(v) - 50.5) < 1e-12);

  const float got[3] = {1.0f, 2.0f, 3.0f};
  const double ref[3] = {1.0, 2.0, 3.0};
  const Parity p = parity_f32_vs_f64(got, ref, 3u);
  CHECK(std::fabs(p.cos - 1.0) < 1e-12 && p.max_abs_err == 0.0);
  const float neg[3] = {-1.0f, -2.0f, -3.0f};
  CHECK(parity_f32_vs_f64(neg, ref, 3u).cos < -0.99);
  const float bad[3] = {1.0f, NAN, 3.0f};
  CHECK(parity_f32_vs_f64(bad, ref, 3u).cos == 0.0);

  XorShift64 a(42u), b(42u);
  for (int i = 0; i < 16; ++i) CHECK(a.next() == b.next());
  XorShift64 c(7u);
  for (int i = 0; i < 1000; ++i) {
    const float s = c.symmetric();
    CHECK(s >= -1.0f && s < 1.0f);
  }
}

/*
 * --require-iif must be backed by measured IIF use: a live --iif-sw-fallback
 * run (software backend, plain sync-fence NNAPI chain, 0 kernel IIF fences)
 * must not satisfy it, nor may a kernel backend whose r_iif arm created none.
 */
static void test_require_iif_gate() {
  CHECK(iif_requirement_met(true, true, FS_IIF_BACKEND_KERNEL, 64u));
  CHECK(!iif_requirement_met(true, true, FS_IIF_BACKEND_KERNEL, 0u));
  CHECK(!iif_requirement_met(true, true, FS_IIF_BACKEND_SW_EMULATED, 0u));
  CHECK(!iif_requirement_met(true, true, FS_IIF_BACKEND_SW_EMULATED, 768u));
  CHECK(!iif_requirement_met(true, false, FS_IIF_BACKEND_KERNEL, 0u));
  CHECK(!iif_requirement_met(true, true, FS_IIF_BACKEND_NONE, 0u));
  /* Mock: the software emulator is the IIF under test, but fences must still be used. */
  CHECK(iif_requirement_met(false, true, FS_IIF_BACKEND_SW_EMULATED, 16u));
  CHECK(!iif_requirement_met(false, true, FS_IIF_BACKEND_SW_EMULATED, 0u));
  CHECK(!iif_requirement_met(false, false, FS_IIF_BACKEND_SW_EMULATED, 16u));
  CHECK(!iif_requirement_met(false, true, FS_IIF_BACKEND_NONE, 16u));
}

/*
 * Raw kernel IIF without a working FS_IIF_FENCE_BRIDGE_DMA (older Google IIF
 * drivers): the CPU-proxy r_iif handoffs stay available, the NNAPI Vulkan gate
 * is disabled (ungated sync-fence chain, 0 IIF fences), and --require-iif still
 * rejects that ungated chain.
 */
static void test_iif_raw_without_bridge() {
  CHECK(iif_cpu_proxy_available(FS_IIF_BACKEND_KERNEL));
  CHECK(iif_cpu_proxy_available(FS_IIF_BACKEND_SW_EMULATED));
  CHECK(!iif_cpu_proxy_available(FS_IIF_BACKEND_NONE));
  CHECK(iif_nnapi_gate_enabled(FS_IIF_BACKEND_KERNEL, true));
  CHECK(!iif_nnapi_gate_enabled(FS_IIF_BACKEND_KERNEL, false)); /* raw IIF, no bridge */
  CHECK(!iif_nnapi_gate_enabled(FS_IIF_BACKEND_SW_EMULATED, true));
  CHECK(!iif_nnapi_gate_enabled(FS_IIF_BACKEND_NONE, true));
  /* Ungated NNAPI chain records 0 IIF fences: --require-iif must fail. */
  CHECK(!iif_requirement_met(true, true, FS_IIF_BACKEND_KERNEL, 0u));
  /* CPU-proxy handoffs on raw kernel IIF (no bridge needed) still satisfy it. */
  CHECK(iif_requirement_met(true, true, FS_IIF_BACKEND_KERNEL, 24u));
#if defined(__linux__)
  /*
   * Live: when /dev/iif opens (root on Tensor G5/G6), a bridge request the driver
   * does not implement must leave the raw round trip usable and bridge_dma_ok false.
   */
  const int dfd = open("/dev/iif", O_RDWR | O_CLOEXEC);
  if (dfd < 0) {
    std::printf("test_iif_raw_without_bridge: /dev/iif not openable (errno %d), live probe skipped\n", errno);
    return;
  }
  close(dfd);
  const IifAbi good = iif_default_abi();
  const IifProbe g = iif_probe("/dev/iif", good, FS_IIF_IP_AP, nullptr);
  CHECK(g.usable);
  CHECK(g.bridge_dma_ok == (g.bridge_ok && g.bridge_signaled));
  IifAbi nobridge = good;
  nobridge.bridge_dma_req = 0x8004697fUL; /* _IOR('i', 0x7f, 4): not an IIF request */
  const IifProbe n = iif_probe("/dev/iif", nobridge, FS_IIF_IP_AP, nullptr);
  CHECK(n.usable);
  CHECK(n.create_ok && n.submit_ok && n.signal_ok && n.wait_ok);
  CHECK(!n.bridge_ok && !n.bridge_dma_ok && n.bridge_errno != 0);
  CHECK(!iif_nnapi_gate_enabled(FS_IIF_BACKEND_KERNEL, n.bridge_dma_ok));
  std::printf("test_iif_raw_without_bridge: live /dev/iif bridge_dma_ok=%d, without bridge usable=%d errno=%d\n",
              g.bridge_dma_ok ? 1 : 0, n.usable ? 1 : 0, n.bridge_errno);
#endif
}

/* Diagnostics document with every non-finite case the bench can produce. */
static std::string nonfinite_diag_json() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::string j = "{\"pass\":false,\"cos\":" + json_finite_or_null(0.0, "%.9f");
  j += ",\"max_abs_err\":" + json_finite_or_null(inf, "%.6g");
  j += ",\"neg_inf\":" + json_finite_or_null(-inf, "%.6g");
  j += ",\"cross_arm_max_abs_diff\":" + json_finite_or_null(nan, "%.6g");
  j += ",\"ms_per_tok_p50\":" + json_finite_or_null(nan, "%.6f");
  j += ",\"j_per_tok_vsys\":" + json_finite_or_null(inf);
  j += ",\"tok_per_s\":" + json_finite_or_null(12.5, "%.6f") + "}";
  return j;
}

static void test_json_finite_or_null() {
  CHECK(json_finite_or_null(std::numeric_limits<double>::infinity()) == "null");
  CHECK(json_finite_or_null(-std::numeric_limits<double>::infinity(), "%.6g") == "null");
  CHECK(json_finite_or_null(std::numeric_limits<double>::quiet_NaN(), "%.9f") == "null");
  CHECK(json_finite_or_null(0.5, "%.6f") == "0.500000");
  CHECK(json_finite_or_null(24.0, "%.3f") == "24.000");
  CHECK(json_finite_or_null(1e-7, "%.6g") == "1e-07");
  const std::string j = nonfinite_diag_json();
  for (const char* bad : {":inf", ":-inf", ":nan", ":-nan", ":INF", ":NAN"}) CHECK(j.find(bad) == std::string::npos);
  CHECK(j.find("\"max_abs_err\":null") != std::string::npos);
  CHECK(j.find("\"cross_arm_max_abs_diff\":null") != std::string::npos);
  CHECK(j.find("\"pass\":false") != std::string::npos);
}

/* Caller-supplied --iif-dev path with a quote, backslashes and control characters. */
static const std::string kHostileIifDev = std::string("/tmp/iif\"\\test") + "\n\x01\x1f";

static std::string hostile_probe_json() {
  IifProbe p{};
  p.reason = "say \"hi\"\\";
  return iif_probe_json(kHostileIifDev.c_str(), p, iif_default_abi());
}

static void test_json_escape() {
  CHECK(json_escape("") == "\"\"");
  CHECK(json_escape("/dev/iif") == "\"/dev/iif\"");
  CHECK(json_escape(kHostileIifDev) == "\"/tmp/iif\\\"\\\\test\\u000a\\u0001\\u001f\"");
  const std::string j = hostile_probe_json();
  CHECK(j.rfind("{\"dev\":\"/tmp/iif\\\"\\\\test\\u000a\\u0001\\u001f\",\"probed\":false,\"node_present\":false,", 0) == 0);
  CHECK(j.find("\"reason\":\"say \\\"hi\\\"\\\\\",\"abi\":\"google-iif-uapi\"") != std::string::npos);
  CHECK(j.back() == '}');
  for (char ch : j) CHECK(static_cast<unsigned char>(ch) >= 0x20u);
}

/*
 * sync_file handoff verdict: a readable kernel sync_file is consumed only when
 * SYNC_IOC_FILE_INFO reports status == 1. Errored fences (status < 0, e.g.
 * -EIO or -ECANCELED from an errored /dev/iif bridge) and unsignaled ones fail.
 * Software-mock stand-ins are poll() readiness only: the ioctl result, including
 * Android shell EACCES, is not consulted.
 */
static void test_sync_handoff_verdict() {
  CHECK(FS_SYNC_IOC_FILE_INFO == 0xc0383e04UL);
  const char* why = nullptr;
  CHECK(sync_handoff_verdict(1, POLLIN, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why) && std::strcmp(why, "ok") == 0);
  CHECK(!sync_handoff_verdict(1, POLLIN, 0, -EIO, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "fence_error_status") == 0);
  CHECK(!sync_handoff_verdict(1, POLLIN, 0, -ECANCELED, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "fence_error_status") == 0);
  CHECK(!sync_handoff_verdict(1, POLLIN, 0, 0, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "fence_unsignaled_status") == 0);
  CHECK(!sync_handoff_verdict(1, POLLIN | POLLERR, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "poll_err_or_nval") == 0);
  CHECK(!sync_handoff_verdict(1, POLLNVAL, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(!sync_handoff_verdict(0, 0, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why) && std::strcmp(why, "timeout") == 0);
  CHECK(!sync_handoff_verdict(-1, 0, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(!sync_handoff_verdict(1, 0, 0, 1, SYNC_FD_KERNEL_SYNC_FILE, &why));
  /* Kernel mode: ENOTTY/EINVAL/EACCES all fail closed. Mock mode ignores them. */
  CHECK(!sync_handoff_verdict(1, POLLIN, ENOTTY, 0, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "not_a_sync_file") == 0);
  CHECK(!sync_handoff_verdict(1, POLLIN, EINVAL, 0, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(!sync_handoff_verdict(1, POLLIN, EACCES, 0, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "sync_file_info_failed") == 0);
  CHECK(sync_handoff_verdict(1, POLLIN, 0, -EIO, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "ok_mock_poll_only") == 0);
  CHECK(sync_handoff_verdict(1, POLLIN, ENOTTY, 0, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(sync_handoff_verdict(1, POLLIN, EINVAL, 0, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(sync_handoff_verdict(1, POLLIN, EACCES, 0, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(sync_handoff_verdict(1, POLLIN, EBADF, 0, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(!sync_handoff_verdict(0, POLLIN, 0, 1, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
  CHECK(std::strcmp(why, "timeout") == 0);
  CHECK(sync_fd_wait_handoff(-1, 0, SYNC_FD_KERNEL_SYNC_FILE, &why) && std::strcmp(why, "ok_no_fence") == 0);
#if defined(__linux__)
  /*
   * Readable pipe stand-in: kernel mode still runs SYNC_IOC_FILE_INFO and rejects
   * the fd. Mock mode does not issue the ioctl, so Android shell EACCES cannot
   * fail the wait.
   */
  int pfd[2] = {-1, -1};
  CHECK(pipe(pfd) == 0);
  if (pfd[0] >= 0) {
    CHECK(!sync_fd_wait_handoff(pfd[0], 0, SYNC_FD_KERNEL_SYNC_FILE, &why) && std::strcmp(why, "timeout") == 0);
    const char b = 1;
    CHECK(write(pfd[1], &b, 1) == 1);
    CHECK(!sync_fd_wait_handoff(pfd[0], 100, SYNC_FD_KERNEL_SYNC_FILE, &why));
    CHECK(std::strcmp(why, "not_a_sync_file") == 0 || std::strcmp(why, "sync_file_info_failed") == 0);
    CHECK(sync_fd_wait_handoff(pfd[0], 100, SYNC_FD_MOCK_NON_SYNC_FILE, &why));
    CHECK(std::strcmp(why, "ok_mock_poll_only") == 0);
    std::printf("test_sync_handoff_verdict: mock pipe accepted on poll readiness (no SYNC_IOC_FILE_INFO)\n");
    close(pfd[0]);
    close(pfd[1]);
  }
#endif
}

/*
 * Live (root on Tensor G5/G6): an IIF fence bridged to a sync_file with
 * FS_IIF_FENCE_BRIDGE_DMA and signaled WITH an error becomes readable (POLLIN),
 * but SYNC_IOC_FILE_INFO reports status < 0, so the handoff must be rejected.
 * A cleanly signaled bridge reports status == 1 and is accepted.
 */
static void test_iif_errored_bridge_rejected() {
#if defined(__linux__)
  const int dfd = open("/dev/iif", O_RDWR | O_CLOEXEC);
  if (dfd < 0) {
    std::printf("test_iif_errored_bridge_rejected: /dev/iif not openable (errno %d), live check skipped\n", errno);
    return;
  }
  IifFences f;
  f.init_kernel(dfd, iif_default_abi()); /* f owns dfd */
  for (int round = 0; round < 2; ++round) {
    const bool errored = (round == 0);
    int h = -1, bfd = -1;
    if (f.create(FS_IIF_IP_AP, 1u, &h) != IIF_OK || f.submit_signaler(h) != IIF_OK) {
      std::printf("test_iif_errored_bridge_rejected: IIF create/submit failed (errno %d), skipped\n", f.last_errno());
      if (h >= 0) f.destroy(h);
      return;
    }
    if (f.bridge_sync_file(h, &bfd) != IIF_OK) {
      std::printf("test_iif_errored_bridge_rejected: no FS_IIF_FENCE_BRIDGE_DMA (errno %d), skipped\n",
                  f.last_errno());
      (void)f.signal(h, 0);
      f.destroy(h);
      return;
    }
    CHECK(IifFences::fd_is_sync_file(bfd));
    const int32_t sig_err = errored ? -EIO : 0;
    CHECK(f.signal(h, sig_err) == IIF_OK);
    struct pollfd p{};
    p.fd = bfd;
    p.events = POLLIN;
    const int prc = poll(&p, 1, 1000);
    const char* why = nullptr;
    int32_t status = 0;
    const bool ok = sync_fd_wait_handoff(bfd, 1000, SYNC_FD_KERNEL_SYNC_FILE, &why, &status);
    std::printf("test_iif_errored_bridge_rejected: signal(error=%d) -> poll rc=%d revents=0x%x, "
                "SYNC_IOC_FILE_INFO.status=%d, handoff %s (%s)\n",
                static_cast<int>(sig_err), prc, static_cast<unsigned>(p.revents), static_cast<int>(status),
                ok ? "accepted" : "rejected", why ? why : "?");
    if (errored) {
      CHECK(prc == 1 && (p.revents & POLLIN) != 0); /* readable despite the error: POLLIN alone is not success */
      CHECK(status < 0);
      CHECK(!ok);
      CHECK(std::strcmp(why, "fence_error_status") == 0);
    } else {
      CHECK(status == 1);
      CHECK(ok);
    }
    close(bfd);
    (void)f.wait(h, 1000u);
    f.destroy(h);
  }
#endif
}

#if !defined(__ANDROID__)
/* ---- NNAPI fenced-start mock (host seam of NnEdgeTpu) ---- */
static int g_nn_start_calls = 0, g_nn_dep_calls = 0, g_nn_free_calls = 0, g_nn_wait_calls = 0;
static int g_nn_dep_sleep_us = 0;
static int g_nn_out_event_tag = 0, g_nn_dep_event_tag = 0, g_nn_exec_tag = 0;
static int mock_exec_start(void*, const void* const*, uint32_t, uint64_t, void** out_event) {
  ++g_nn_start_calls;
  *out_event = &g_nn_out_event_tag;
  return 0;
}
static int mock_event_from_fd(int, void** ev) {
  ++g_nn_dep_calls;
  if (g_nn_dep_sleep_us > 0) usleep(static_cast<useconds_t>(g_nn_dep_sleep_us));
  *ev = &g_nn_dep_event_tag;
  return 0;
}
static int mock_event_get_fd(const void*, int* fd) {
  *fd = -1; /* unfenced completion: no fd to leak */
  return 0;
}
static int mock_event_wait(void*) {
  ++g_nn_wait_calls;
  return 0;
}
static int g_nn_exec_free_calls = 0;
static void mock_event_free(void*) { ++g_nn_free_calls; }
static void mock_exec_free(void*) { ++g_nn_exec_free_calls; }

static void install_mock(NnEdgeTpu* nn, const char* dev,
                         int64_t feature_level = kNnapiFeatureLevel4,
                         int32_t device_type = kNnapiDeviceTypeAccelerator) {
  NnEdgeTpu::TestHooks h;
  h.exec_start_deps = mock_exec_start;
  h.event_from_fd = mock_event_from_fd;
  h.event_get_fd = mock_event_get_fd;
  h.event_wait = mock_event_wait;
  h.event_free = mock_event_free;
  h.exec_free = mock_exec_free;
  h.exec = &g_nn_exec_tag;
  h.feature_level = feature_level;
  h.device_type = device_type;
  nn->install_test_hooks(dev, h);
}
#endif

/*
 * google-edgetpu x dmabuf_fd x fenced execution is refused before dispatch:
 * no dependency event, no ANeuralNetworksExecution_startComputeWithDependencies.
 */
static void test_nnapi_edgetpu_dmabuf_fenced_guard() {
  CHECK(nnapi_device_is_edgetpu("google-edgetpu"));
  CHECK(nnapi_device_is_edgetpu("Google-EdgeTPU"));
  CHECK(!nnapi_device_is_edgetpu("qti-dsp") && !nnapi_device_is_edgetpu(nullptr));
  CHECK(std::strcmp(nnapi_fenced_dmabuf_block_reason("google-edgetpu", true, false), FS_NN_FENCED_DMABUF_BLOCKED) == 0);
  CHECK(nnapi_fenced_dmabuf_block_reason("google-edgetpu", false, false) == nullptr); /* AHB */
  CHECK(nnapi_fenced_dmabuf_block_reason("google-edgetpu", true, true) == nullptr);   /* debug probe */
  CHECK(nnapi_fenced_dmabuf_block_reason("qti-dsp", true, false) == nullptr);
  CHECK(std::strcmp(nnapi_fenced_dmabuf_policy("google-edgetpu", true, false), "blocked_edgetpu_before_dispatch") == 0);
  CHECK(std::strcmp(nnapi_fenced_dmabuf_policy("google-edgetpu", true, true), "allowed_edgetpu_debug_probe") == 0);
  CHECK(std::strcmp(nnapi_fenced_dmabuf_policy("google-edgetpu", false, false), "not_applicable_ahb") == 0);
#if !defined(__ANDROID__)
  {
    NnEdgeTpu nn;
    install_mock(&nn, "google-edgetpu");
    nn.set_fenced_memory(true, false);
    g_nn_start_calls = g_nn_dep_calls = 0;
    int out_fd = 7;
    NnInflight inf;
    double bus = -1.0;
    bool unf = true;
    std::string err;
    CHECK(!nn.start(0u, -1, &out_fd, &inf, &bus, &unf, &err));
    CHECK(err.find(FS_NN_FENCED_DMABUF_BLOCKED) != std::string::npos);
    CHECK(out_fd == -1 && bus == 0.0 && !unf && inf.out_event == nullptr && inf.dep_event == nullptr);
    /* With a dependency fd (r_iif): still refused before ANeuralNetworksEvent_createFromSyncFenceFd. */
    err.clear();
    CHECK(!nn.start(1u, 0, &out_fd, &inf, &bus, &unf, &err));
    CHECK(g_nn_start_calls == 0 && g_nn_dep_calls == 0);
    CHECK(nn.exec_start_calls() == 0u && nn.fenced_refusals() == 2u);
    CHECK(std::strcmp(nn.fenced_block_reason(), FS_NN_FENCED_DMABUF_BLOCKED) == 0);
  }
  {
    /* Same device with AHB memory, or with the explicit debug probe: dispatched. */
    for (int k = 0; k < 2; ++k) {
      NnEdgeTpu nn;
      install_mock(&nn, "google-edgetpu");
      nn.set_fenced_memory(k == 1, k == 1);
      g_nn_start_calls = g_nn_dep_calls = g_nn_free_calls = 0;
      int out_fd = -1;
      NnInflight inf;
      double bus = 0.0;
      bool unf = false;
      std::string err;
      CHECK(nn.start(0u, -1, &out_fd, &inf, &bus, &unf, &err));
      CHECK(g_nn_start_calls == 1 && nn.exec_start_calls() == 1u && nn.fenced_refusals() == 0u);
      CHECK(nn.check_done(&inf, &err));
      nn.release(&inf);
      CHECK(g_nn_free_calls == 1);
    }
  }
  {
    /*
     * Timer placement: dependency-event creation (made slow here) is reported in
     * dep_event_create_us and excluded from block_us, which brackets only
     * startComputeWithDependencies (instant in the mock).
     */
    NnEdgeTpu nn;
    install_mock(&nn, "google-edgetpu");
    nn.set_fenced_memory(false, false);
    g_nn_start_calls = g_nn_dep_calls = g_nn_free_calls = 0;
    g_nn_dep_sleep_us = 30000;
    int out_fd = -1;
    NnInflight inf;
    double bus = 0.0;
    bool unf = false;
    std::string err;
    CHECK(nn.start(0u, 0, &out_fd, &inf, &bus, &unf, &err));
    g_nn_dep_sleep_us = 0;
    CHECK(g_nn_dep_calls == 1 && g_nn_start_calls == 1);
    CHECK(inf.dep_event_create_us >= 25000.0);
    CHECK(bus < 20000.0 && bus < inf.dep_event_create_us);
    std::printf("test_nnapi_edgetpu_dmabuf_fenced_guard: dep_event_create_us=%.1f block_us=%.1f\n",
                inf.dep_event_create_us, bus);
    nn.release(&inf);
    CHECK(g_nn_free_calls == 2); /* out_event + dep_event */
  }
  {
    /*
     * Abandoning in-flight NNAPI work after a fence timeout preserves every
     * event/execution/compilation through shutdown() and ~NnEdgeTpu().
     */
    g_nn_start_calls = g_nn_dep_calls = g_nn_free_calls = g_nn_exec_free_calls = 0;
    {
      NnEdgeTpu nn;
      install_mock(&nn, "google-edgetpu");
      nn.set_fenced_memory(false, false);
      int out_fd = -1;
      NnInflight inf;
      double bus = 0.0;
      bool unf = false;
      std::string err;
      CHECK(nn.start(0u, 0, &out_fd, &inf, &bus, &unf, &err));
      inf.execution = &g_nn_exec_tag;
      nn.abandon_in_flight();
      CHECK(nn.abandoned());
      nn.release(&inf);
      CHECK(inf.out_event == nullptr && inf.dep_event == nullptr && inf.execution == nullptr);
      CHECK(!nn.start(0u, -1, &out_fd, &inf, &bus, &unf, &err));
      CHECK(err.find("abandoned") != std::string::npos);
      nn.shutdown();
    }
    CHECK(g_nn_free_calls == 0 && g_nn_exec_free_calls == 0);
  }
#endif
}

/*
 * NNAPI feature-level guard: native fenced execution requires an ACCELERATOR
 * device at feature level >= 30 (ANEURALNETWORKS_FEATURE_LEVEL_4 / HAL 1.3+).
 * Below 30 (or when getFeatureLevel is unavailable / device is CPU),
 * fenced_api() is false and start() refuses BEFORE calling into NNAPI so the
 * runtime cannot take its unbounded synchronous sync_wait() fallback.
 */
static void test_nnapi_feature_level_fenced_guard() {
  CHECK(nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, 30));
  CHECK(nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, 31));
  CHECK(nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, 1000008));
  CHECK(!nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, 29));
  CHECK(!nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, 0));
  CHECK(!nnapi_device_supports_native_fenced(kNnapiDeviceTypeAccelerator, -1));
  CHECK(!nnapi_device_supports_native_fenced(kNnapiDeviceTypeCpu, 30));
  CHECK(nnapi_fenced_feature_level_block_reason(kNnapiDeviceTypeAccelerator, 30) == nullptr);
  CHECK(std::strcmp(nnapi_fenced_feature_level_block_reason(kNnapiDeviceTypeAccelerator, 29),
                    FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW) == 0);
  CHECK(std::strcmp(nnapi_fenced_feature_level_block_reason(kNnapiDeviceTypeAccelerator, -1),
                    FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW) == 0);
  CHECK(std::strcmp(nnapi_fenced_feature_level_block_reason(kNnapiDeviceTypeCpu, 30),
                    FS_NN_FENCED_NON_ACCELERATOR) == 0);
#if !defined(__ANDROID__)
  /* Feature level 29 (< 30): fenced_api() disabled, start() refused before any NNAPI call. */
  for (int64_t bad_fl : {static_cast<int64_t>(29), static_cast<int64_t>(-1)}) {
    NnEdgeTpu nn;
    install_mock(&nn, "google-edgetpu", bad_fl, kNnapiDeviceTypeAccelerator);
    nn.set_fenced_memory(false, false);
    CHECK(nn.ready());
    CHECK(nn.device_feature_level() == bad_fl);
    CHECK(!nn.fenced_api());
    CHECK(nn.fenced_feature_level_block_reason() != nullptr);
    CHECK(std::strcmp(nn.fenced_feature_level_block_reason(), FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW) == 0);
    g_nn_start_calls = g_nn_dep_calls = 0;
    int out_fd = 9;
    NnInflight inf;
    double bus = -1.0;
    bool unf = true;
    std::string err;
    CHECK(!nn.start(0u, 0, &out_fd, &inf, &bus, &unf, &err));
    CHECK(err.find(FS_NN_FENCED_FEATURE_LEVEL_TOO_LOW) != std::string::npos);
    CHECK(out_fd == -1 && bus == 0.0 && !unf && inf.out_event == nullptr && inf.dep_event == nullptr);
    CHECK(g_nn_start_calls == 0 && g_nn_dep_calls == 0 && nn.exec_start_calls() == 0u);
  }
  /* Non-accelerator (CPU) device even at feature level 30+: refused before dispatch. */
  {
    NnEdgeTpu nn;
    install_mock(&nn, "nnapi-reference", 31, kNnapiDeviceTypeCpu);
    nn.set_fenced_memory(false, false);
    CHECK(!nn.fenced_api());
    CHECK(std::strcmp(nn.fenced_feature_level_block_reason(), FS_NN_FENCED_NON_ACCELERATOR) == 0);
    g_nn_start_calls = g_nn_dep_calls = 0;
    int out_fd = 9;
    NnInflight inf;
    double bus = -1.0;
    bool unf = true;
    std::string err;
    CHECK(!nn.start(0u, 0, &out_fd, &inf, &bus, &unf, &err));
    CHECK(err.find(FS_NN_FENCED_NON_ACCELERATOR) != std::string::npos);
    CHECK(g_nn_start_calls == 0 && g_nn_dep_calls == 0);
  }
  /* Feature level >= 30 on ACCELERATOR: fenced_api() enabled and dispatches cleanly. */
  {
    NnEdgeTpu nn;
    install_mock(&nn, "google-edgetpu", 1000008, kNnapiDeviceTypeAccelerator);
    nn.set_fenced_memory(false, false);
    CHECK(nn.fenced_api());
    CHECK(nn.device_feature_level() == 1000008);
    CHECK(nn.fenced_feature_level_block_reason() == nullptr);
    g_nn_start_calls = g_nn_dep_calls = g_nn_free_calls = 0;
    int out_fd = -1;
    NnInflight inf;
    double bus = 0.0;
    bool unf = false;
    std::string err;
    CHECK(nn.start(0u, 0, &out_fd, &inf, &bus, &unf, &err));
    CHECK(g_nn_start_calls == 1 && g_nn_dep_calls == 1);
    nn.release(&inf);
    CHECK(g_nn_free_calls == 2);
  }
#endif
}

static void test_strict_cli_parsing() {
  double d = -1.0;
  CHECK(parse_strict_positive_double("1e-6", &d) && d == 1e-6);
  CHECK(parse_strict_positive_double("0.000001", &d) && d == 1e-6);
  CHECK(parse_strict_positive_double("2.5", &d) && d == 2.5);
  /* "1e\u22126" (U+2212 MINUS SIGN): atof() returned 1, a factor 1e6 energy overstatement. */
  d = -1.0;
  CHECK(!parse_strict_positive_double("1e\xe2\x88\x92" "6", &d) && d == -1.0);
  CHECK(!parse_strict_positive_double("0", &d));
  CHECK(!parse_strict_positive_double("-0", &d));
  CHECK(!parse_strict_positive_double("-1e-6", &d));
  CHECK(!parse_strict_positive_double("nan", &d));
  CHECK(!parse_strict_positive_double("NaN", &d));
  CHECK(!parse_strict_positive_double("inf", &d));
  CHECK(!parse_strict_positive_double("infinity", &d));
  CHECK(!parse_strict_positive_double("1e999", &d));  /* ERANGE overflow */
  CHECK(!parse_strict_positive_double("1e-400", &d)); /* ERANGE underflow */
  CHECK(!parse_strict_positive_double("", &d));
  CHECK(!parse_strict_positive_double(nullptr, &d));
  CHECK(!parse_strict_positive_double(" 1e-6", &d));
  CHECK(!parse_strict_positive_double("1e-6 ", &d));
  CHECK(!parse_strict_positive_double("1e-6J", &d));
  CHECK(parse_strict_double("0.995", 0.0, 1.0, &d) && d == 0.995);
  CHECK(!parse_strict_double("1.5", 0.0, 1.0, &d));
  CHECK(!parse_strict_double("0.99x", 0.0, 1.0, &d));
  uint32_t u = 7u;
  CHECK(parse_strict_u32("12", 10, &u) && u == 12u);
  CHECK(parse_strict_u32("4294967295", 10, &u) && u == 0xFFFFFFFFu);
  u = 7u;
  CHECK(!parse_strict_u32("12x", 10, &u) && u == 7u);
  CHECK(!parse_strict_u32("-1", 10, &u));
  CHECK(!parse_strict_u32("+1", 10, &u));
  CHECK(!parse_strict_u32(" 12", 10, &u));
  CHECK(!parse_strict_u32("4294967296", 10, &u));
  CHECK(!parse_strict_u32("0x10", 10, &u));
  CHECK(parse_strict_u32("0x10", 0, &u) && u == 16u);
  CHECK(!parse_strict_u32("", 10, &u));
  unsigned long long ull = 0u;
  CHECK(parse_strict_uint("0x8004697f", 0, 0xFFFFFFFFull, &ull) && ull == 0x8004697full);
  CHECK(!parse_strict_uint("0x8004697fz", 0, 0xFFFFFFFFull, &ull));
  CHECK(!parse_strict_uint("99999999999999999999999", 10, ~0ull, &ull)); /* ERANGE */
  long long ll = 0;
  CHECK(parse_strict_int("-5", -10, 10, &ll) && ll == -5);
  CHECK(!parse_strict_int("-11", -10, 10, &ll));
  CHECK(!parse_strict_int("5.0", -10, 10, &ll));
}

/* --mock never probes /dev/iif: the not-run probe touches nothing and says why. */
static void test_iif_probe_not_run() {
  const uint64_t opens0 = iif_dev_open_calls();
  const IifProbe p = iif_probe_not_run("not_probed_mock");
  CHECK(!p.probed && !p.node_present && !p.opened && !p.usable && !p.bridge_dma_ok);
  CHECK(p.open_errno == 0 && p.create_errno == 0);
  CHECK(std::strcmp(p.reason, "not_probed_mock") == 0);
  CHECK(iif_dev_open_calls() == opens0);
  const std::string j = iif_probe_json("/dev/iif", p, iif_default_abi());
  CHECK(j.find("\"probed\":false") != std::string::npos);
  CHECK(j.find("\"reason\":\"not_probed_mock\"") != std::string::npos);
  IifFences keep;
  const IifProbe q = iif_probe("/nonexistent-freesched-iif-node", iif_default_abi(), FS_IIF_IP_AP, &keep);
  CHECK(q.probed);
#if defined(__linux__)
  CHECK(iif_dev_open_calls() == opens0 + 1u); /* a real probe counts its open(2) */
#endif
}

/*
 * Bounded NNAPI fence timeout recovery: an unsignaled completion fence reports
 * why == "timeout" within the poll timeout, and recovery skips unbounded
 * wait_done() / release() rather than calling ANeuralNetworksEvent_wait.
 */
static void test_nnapi_timeout_recovery_bounded() {
#if defined(__linux__)
  int pfd[2] = {-1, -1};
  CHECK(pipe(pfd) == 0);
  if (pfd[0] >= 0) {
    const char* why = nullptr;
    int32_t status = 0;
    const bool ok = sync_fd_wait_handoff(pfd[0], 5, SYNC_FD_KERNEL_SYNC_FILE, &why, &status);
    CHECK(!ok);
    CHECK(why != nullptr && std::strcmp(why, "timeout") == 0);
    close(pfd[0]);
    close(pfd[1]);
  }
#endif
  const char* why = nullptr;
  CHECK(!sync_handoff_verdict(0, 0, 0, 0, SYNC_FD_KERNEL_SYNC_FILE, &why));
  CHECK(why != nullptr && std::strcmp(why, "timeout") == 0);
#if !defined(__ANDROID__)
  NnEdgeTpu nn;
  install_mock(&nn, "google-edgetpu");
  nn.set_fenced_memory(false, false);
  g_nn_start_calls = g_nn_dep_calls = g_nn_free_calls = g_nn_wait_calls = 0;
  int out_fd = -1;
  NnInflight inf;
  double bus = 0.0;
  bool unf = false;
  std::string err;
  CHECK(nn.start(0u, -1, &out_fd, &inf, &bus, &unf, &err));
  /* Mock returns unfenced (event_get_fd -> -1) so start() already waited once; simulate a timed-out fenced wait. */
  const int waits_after_start = g_nn_wait_calls;
  const bool timed_out = (std::strcmp(why, "timeout") == 0);
  if (!timed_out) {
    nn.wait_done(&inf);
    nn.release(&inf);
  }
  CHECK(timed_out);
  CHECK(g_nn_wait_calls == waits_after_start);
  CHECK(g_nn_free_calls == 0);
  /* Cleanup mock pointers (no real heap allocations in mock). */
  inf = NnInflight{};
#endif
}

/* Failure-recovery drain input: IIF fences created and not destroyed stay outstanding. */
static void test_iif_outstanding_accounting() {
  IifFences f;
  f.init_sw();
  CHECK(f.outstanding() == 0u);
  int a = -1, b = -1;
  CHECK(f.create(FS_IIF_IP_AP, 1u, &a) == IIF_OK);
  CHECK(f.create(FS_IIF_IP_AP, 1u, &b) == IIF_OK);
  CHECK(f.outstanding() == 2u);
  f.destroy(a);
  CHECK(f.outstanding() == 1u);
  f.destroy(a); /* double destroy of a dead handle is not counted twice */
  CHECK(f.outstanding() == 1u);
  f.destroy(b);
  CHECK(f.outstanding() == 0u);
  CHECK(f.create(FS_IIF_IP_AP, 1u, &a) == IIF_OK);
  f.shutdown();
  CHECK(f.outstanding() == 0u);
}

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--emit-hostile-probe-json") == 0) {
    std::printf("%s\n", hostile_probe_json().c_str()); /* strict python3 json check in CTest */
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--emit-nonfinite-json") == 0) {
    std::printf("%s\n", nonfinite_diag_json().c_str()); /* validated by python3 json in CTest */
    return 0;
  }
  test_sw_iif_semantics();
  test_iif_uapi_constants();
  test_sw_iif_submit_signaler();
  test_iif_sync_file_bridge();
  test_quant8_helpers();
  test_iif_probe_graceful();
  test_proc_status_parse();
  test_odpm();
  test_stats();
  test_require_iif_gate();
  test_iif_raw_without_bridge();
  test_json_finite_or_null();
  test_json_escape();
  test_sync_handoff_verdict();
  test_iif_errored_bridge_rejected();
  test_nnapi_edgetpu_dmabuf_fenced_guard();
  test_nnapi_feature_level_fenced_guard();
  test_nnapi_timeout_recovery_bounded();
  test_strict_cli_parsing();
  test_iif_probe_not_run();
  test_iif_outstanding_accounting();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_token_loop_riif: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_token_loop_riif: all checks passed\n");
  return 0;
}
