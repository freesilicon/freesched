/*
 * test_token_loop_riif - Host unit tests for the token-loop benchmark helpers:
 * software IIF fence semantics, graceful /dev/iif runtime detection,
 * /proc/self/status context-switch parsing, ODPM energy parsing/deltas and
 * nearest-rank percentiles / parity.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "volcanic_token_loop_util.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

static void test_iif_probe_graceful() {
  const IifAbi abi = iif_default_abi();
  IifFences keep;
  const IifProbe p = iif_probe("/nonexistent-freesched-iif-node", abi, FS_IIF_IP_GPU, &keep);
  CHECK(!p.usable);
  CHECK(!p.opened);
  CHECK(!p.node_present);
  CHECK(p.reason != nullptr);
  CHECK(keep.kind() == FS_IIF_BACKEND_NONE);
#if defined(__linux__)
  CHECK(p.open_errno == ENOENT);
  CHECK(std::strcmp(p.reason, "ENOENT") == 0);
  /* A regular file is not an IIF node: create must fail with an ABI-mismatch class errno. */
  char tmpl[] = "/tmp/fs_iif_probe_XXXXXX";
  const int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  if (fd >= 0) {
    close(fd);
    const IifProbe q = iif_probe(tmpl, abi, FS_IIF_IP_GPU, &keep);
    CHECK(q.opened);
    CHECK(!q.create_ok);
    CHECK(!q.usable);
    CHECK(q.create_errno == ENOTTY || q.create_errno == EINVAL);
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
  std::vector<OdpmRail> rails;
  const char* t0 =
      "t=1000\n"
      "CH0(T=1000)[S2S_VDD_G3D], 5000000\n"
      "CH1(T=1000)[S6S_VDD_TPU], 2000000\n"
      "CH2(T=1000)[VSYS_PWR_DISPLAY], 9000000\n"
      "garbage line\n";
  CHECK(parse_odpm_energy_text(t0, "iio:device0", &rails) == 3);
  CHECK(rails.size() == 3u && rails[0].name == "S2S_VDD_G3D" && rails[1].energy == 2000000);
  CHECK(odpm_classify("S2S_VDD_G3D") == ODPM_CLASS_GPU);
  CHECK(odpm_classify("vdd_gpu") == ODPM_CLASS_GPU);
  CHECK(odpm_classify("S6S_VDD_TPU") == ODPM_CLASS_TPU);
  CHECK(odpm_classify("VSYS_PWR_DISPLAY") == ODPM_CLASS_OTHER);

  char dir_tmpl[] = "/tmp/fs_odpm_XXXXXX";
  char* root = mkdtemp(dir_tmpl);
  CHECK(root != nullptr);
  if (!root) return;
  const std::string r(root);
  const std::string d0 = r + "/iio:device0";
  const std::string d1 = r + "/iio:device1";
  CHECK(mkdir(d0.c_str(), 0700) == 0);
  CHECK(mkdir(d1.c_str(), 0700) == 0);
  CHECK(write_text(d0 + "/energy_value", "t=1\nCH0(T=1)[S2S_VDD_G3D], 1000000\nCH1(T=1)[S6S_VDD_TPU], 500000\n"));
  CHECK(write_text(d1 + "/energy_value", "t=1\nCH0(T=1)[VSYS_PWR_MODEM], 100\n"));
  std::vector<OdpmRail> before, after;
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

  std::vector<OdpmRail> none;
  CHECK(odpm_read_all("/nonexistent-iio-root", &none) == 0);
  CHECK(!odpm_delta(none, none, 1e-6).available);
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

int main() {
  test_sw_iif_semantics();
  test_iif_probe_graceful();
  test_proc_status_parse();
  test_odpm();
  test_stats();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_token_loop_riif: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_token_loop_riif: all checks passed\n");
  return 0;
}
