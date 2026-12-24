/*
 * Calibrated schedule table tests: loading, thermal/size buckets, routing,
 * overlapped execution, core tiers, and fail-closed parsing. Host only.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_internal.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

std::string g_table; /* tests/fixtures/malibu_thermal_calendar.json */

bool read_fixture() {
  std::string path = __FILE__;
  path             = path.substr(0, path.find_last_of('/') + 1) + "fixtures/malibu_thermal_calendar.json";
  FILE* f          = std::fopen(path.c_str(), "rb");
  CHECK(f != nullptr);
  char   buf[4096];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) g_table.append(buf, n);
  std::fclose(f);
  return !g_table.empty();
}

struct Calendar {
  fs_thermal_calendar_t* cal = nullptr;
  uint64_t               now = 0u;

  explicit Calendar(const std::string& json = g_table) {
    fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
    cfg.min_state_dwell_ms           = 0u;
    if (fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK &&
        fs_thermal_calendar_load_schedule(cal, json.data(), json.size()) != FS_OK) {
      fs_thermal_calendar_destroy(cal);
      cal = nullptr;
    }
  }
  ~Calendar() { fs_thermal_calendar_destroy(cal); }
  Calendar(const Calendar&)            = delete;
  Calendar& operator=(const Calendar&) = delete;

  bool observe(float headroom, fs_thermal_status_t status, int count = 4) {
    for (int i = 0; i < count; ++i) {
      if (fs_thermal_calendar_observe(cal, headroom, status, now += 1000u, nullptr) != FS_OK) return false;
    }
    return true;
  }
};

struct Context {
  fs_context_t* ctx = nullptr;
  explicit Context(fs_hw_profile_t profile = FS_PROFILE_PIXEL11_MALIBU) {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 1;
    cfg.profile     = profile;
    fs_context_create(&cfg, &ctx);
  }
  ~Context() { fs_context_destroy(ctx); }
  Context(const Context&)            = delete;
  Context& operator=(const Context&) = delete;
};

/* Fused SwiGLU FFN of a 0.5B-class decoder: 0.0131 GMAC per token. */
fs_op_desc_t ffn(uint32_t m, fs_phase_t phase = FS_PHASE_PREFILL, uint32_t flags = 0u) {
  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type         = FS_OP_SWIGLU;
  op.phase        = phase;
  op.m_dim        = m;
  op.k_dim        = 896u;
  op.n_dim        = 896u;
  op.h_dim        = 4864u;
  op.act_dtype    = FS_DTYPE_F16;
  op.weight_dtype = FS_DTYPE_F16;
  op.activation   = FS_ACT_SILU;
  op.route_flags  = flags;
  return op;
}

fs_op_desc_t attention(uint32_t m, fs_phase_t phase = FS_PHASE_PREFILL, uint32_t flags = 0u) {
  fs_op_desc_t op = ffn(m, phase, flags);
  op.type         = FS_OP_ATTN_SOFTMAX;
  op.activation   = FS_ACT_NONE;
  op.n_dim        = m;
  op.h_dim        = 64u;
  op.act_dtype    = FS_DTYPE_F32;
  return op;
}

bool route_is(const Calendar& c, const fs_op_desc_t& op, fs_dev_t ffn_dev, fs_dev_t companion, uint32_t chunk,
              uint32_t threads, fs_core_tier_t tier) {
  fs_dispatch_hint_t h;
  CHECK(fs_thermal_calendar_route(c.cal, &op, &h) == FS_OK);
  CHECK(h.ffn_dev == ffn_dev && h.companion_dev == companion);
  CHECK(h.chunk_tokens == chunk && h.cpu_threads == threads && h.cpu_tier == tier);
  CHECK(h.ffn_dtype == (ffn_dev == FS_DEV_TPU ? FS_DTYPE_F16 : FS_DTYPE_I8));
  return true;
}

constexpr uint32_t kLow = FS_ROUTE_PREFER_LOW_POWER;

bool test_buckets_follow_size_and_heat() {
  Calendar c;
  CHECK(c.cal != nullptr);
  const fs_dev_t tpu = FS_DEV_TPU, sme2 = FS_DEV_CPU_SME2, neon = FS_DEV_CPU_NEON;
  const fs_phase_t dec = FS_PHASE_DECODE, pre = FS_PHASE_PREFILL;

  /* Nominal. The calendar has never been sampled, which counts as nominal. */
  for (uint32_t flags : {0u, kLow}) {
    CHECK(route_is(c, ffn(512, pre, flags), tpu, sme2, 128, 3, FS_CORE_TIER_MID));
    CHECK(route_is(c, ffn(256, pre, flags), tpu, sme2, 128, 3, FS_CORE_TIER_MID));
    CHECK(route_is(c, ffn(255, pre, flags), tpu, sme2, 64, 2, FS_CORE_TIER_MID));
  }
  CHECK(route_is(c, ffn(128), tpu, sme2, 64, 2, FS_CORE_TIER_MID));
  CHECK(route_is(c, ffn(127), sme2, sme2, 0, 1, FS_CORE_TIER_PRIME));
  CHECK(route_is(c, ffn(32, pre, kLow), sme2, sme2, 0, 1, FS_CORE_TIER_MID));
  CHECK(route_is(c, ffn(1, dec), neon, neon, 0, 4, FS_CORE_TIER_ANY));
  CHECK(route_is(c, ffn(1, dec, kLow), sme2, sme2, 0, 1, FS_CORE_TIER_PRIME));

  /* The bucket is GMAC per chunk, not tokens: a narrow FFN stays on SME2. */
  fs_op_desc_t narrow = ffn(512);
  narrow.k_dim = narrow.n_dim = 576u;
  narrow.h_dim                = 1536u;
  CHECK(route_is(c, narrow, sme2, sme2, 0, 1, FS_CORE_TIER_PRIME));

  /* LIGHT (about 39 C skin) comes from the status even with healthy headroom.
   * The third mid core is a nominal-only choice. */
  CHECK(c.observe(0.40f, FS_THERMAL_STATUS_LIGHT, 1));
  CHECK(route_is(c, ffn(512), tpu, sme2, 128, 2, FS_CORE_TIER_MID));
  CHECK(route_is(c, ffn(512, pre, kLow), tpu, sme2, 64, 2, FS_CORE_TIER_MID));
  CHECK(route_is(c, ffn(1, dec), neon, neon, 0, 4, FS_CORE_TIER_ANY));
  CHECK(route_is(c, ffn(1, dec, kLow), sme2, sme2, 0, 1, FS_CORE_TIER_MID));

  CHECK(c.observe(0.60f, FS_THERMAL_STATUS_MODERATE, 1));
  CHECK(route_is(c, ffn(512), tpu, sme2, 64, 2, FS_CORE_TIER_MID));
  CHECK(route_is(c, ffn(1, dec), sme2, sme2, 0, 1, FS_CORE_TIER_MID));

  CHECK(c.observe(1.0f, FS_THERMAL_STATUS_SEVERE, 1));
  CHECK(route_is(c, ffn(512), tpu, sme2, 64, 2, FS_CORE_TIER_LITTLE));
  CHECK(route_is(c, ffn(32), sme2, sme2, 0, 1, FS_CORE_TIER_LITTLE));

  /* Cooling passes through the hysteresis state instead of jumping to nominal. */
  CHECK(c.observe(0.60f, FS_THERMAL_STATUS_NONE, 3));
  CHECK(route_is(c, ffn(512, pre, kLow), tpu, sme2, 64, 2, FS_CORE_TIER_MID));
  CHECK(c.observe(0.20f, FS_THERMAL_STATUS_NONE, 8));
  CHECK(route_is(c, ffn(512, pre, kLow), tpu, sme2, 128, 3, FS_CORE_TIER_MID));

  /* Headroom alone raises the state too. */
  CHECK(c.observe(0.80f, FS_THERMAL_STATUS_NONE, 4));
  CHECK(route_is(c, ffn(1, dec, kLow), sme2, sme2, 0, 1, FS_CORE_TIER_MID));
  CHECK(c.observe(NAN, FS_THERMAL_STATUS_SHUTDOWN, 1));
  CHECK(route_is(c, ffn(512), tpu, sme2, 64, 2, FS_CORE_TIER_LITTLE));
  return true;
}

bool test_threads_respect_the_calendar_budget() {
  fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
  cfg.threads_normal.decode_compute_bound = 2u;
  fs_thermal_calendar_t* cal = nullptr;
  CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
  CHECK(fs_thermal_calendar_load_schedule(cal, g_table.data(), g_table.size()) == FS_OK);
  fs_dispatch_hint_t h;
  const fs_op_desc_t op = ffn(1, FS_PHASE_DECODE);
  const bool ok = fs_thermal_calendar_route(cal, &op, &h) == FS_OK && h.cpu_threads == 2u;
  fs_thermal_calendar_destroy(cal);
  CHECK(ok);
  return true;
}

/* attention(c0) ffn(c0) attention(c1) ffn(c1) ... with one state buffer per chunk. */
struct Pipeline {
  std::vector<fs_dmabuf_t>  bufs;
  std::vector<fs_op_desc_t> ops;
  Pipeline(uint32_t layers, uint32_t chunks, uint32_t m, uint32_t flags = 0u) : bufs(chunks) {
    for (uint32_t c = 0; c < chunks; ++c) {
      std::memset(&bufs[c], 0, sizeof(bufs[c]));
      bufs[c].buf_id    = c + 1u;
      bufs[c].dmabuf_fd = -1;
      bufs[c].owner_dev = FS_DEV_CPU_SME2;
      bufs[c].size      = 4096u;
    }
    for (uint32_t l = 0; l < layers; ++l) {
      for (uint32_t c = 0; c < chunks; ++c) {
        ops.push_back(attention(m, FS_PHASE_PREFILL, flags));
        ops.push_back(ffn(m, FS_PHASE_PREFILL, flags));
        for (size_t i = ops.size() - 2u; i < ops.size(); ++i) ops[i].input_a = ops[i].output = &bufs[c];
      }
    }
  }
};

struct Plan {
  fs_plan_t*  plan = nullptr;
  fs_status_t st;
  Plan(const Context& c, const std::vector<fs_op_desc_t>& ops) {
    st = fs_plan_create(c.ctx, ops.data(), static_cast<uint32_t>(ops.size()), &plan);
  }
  ~Plan() { fs_plan_destroy(plan); }
  Plan(const Plan&)            = delete;
  Plan& operator=(const Plan&) = delete;
  fs_dev_t dev(size_t i) const { return plan->steps[i].assigned_dev; }
  bool     reason(size_t i, const char* want) const { return std::strcmp(plan->steps[i].reason, want) == 0; }
};

bool test_plan_routes_chunked_prefill() {
  Calendar cal;
  Context  c;
  CHECK(cal.cal != nullptr && c.ctx != nullptr);
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  const struct { uint32_t chunks, m; } cases[] = {{4u, 128u}, {2u, 64u}}; /* M=512 and M=128 */
  for (const auto& k : cases) {
    const Pipeline p(2u, k.chunks, k.m);
    const Plan     plan(c, p.ops);
    CHECK(plan.st == FS_OK);
    for (size_t i = 0; i < p.ops.size(); ++i) {
      const bool is_ffn = p.ops[i].type == FS_OP_SWIGLU;
      CHECK(plan.dev(i) == (is_ffn ? FS_DEV_TPU : FS_DEV_CPU_SME2));
      if (is_ffn && plan.plan->steps[i].zero_copy) CHECK(plan.reason(i, "calendar_overlap"));
    }
    /* Attention inherits the split's mid tier, not the small-prefill prime tier. */
    const auto steps = fs_calendar_resolve_internal(c.ctx, cal.cal, c.ctx->topo, p.ops.data(),
                                                    static_cast<uint32_t>(p.ops.size()));
    for (size_t i = 0; i < steps.size(); ++i) {
      CHECK(steps[i].tier == (steps[i].dev == FS_DEV_TPU ? FS_CORE_TIER_ANY : FS_CORE_TIER_MID));
    }
  }
  return true;
}

bool test_plan_never_runs_a_split_back_to_back() {
  Calendar cal;
  Context  c;
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  /* One unchunked layer: the FFN depends on the attention around it. */
  for (uint32_t m : {64u, 128u, 512u}) {
    const Pipeline p(2u, 1u, m);
    const Plan     plan(c, p.ops);
    CHECK(plan.st == FS_OK);
    for (size_t i = 0; i < p.ops.size(); ++i) CHECK(plan.dev(i) == FS_DEV_CPU_SME2);
    CHECK(plan.reason(1, "calendar"));
    CHECK(Plan(c, {ffn(m)}).dev(0) == FS_DEV_CPU_SME2);
  }
  /* The caller still learns from route() that chunking would help. */
  CHECK(route_is(cal, ffn(512), FS_DEV_TPU, FS_DEV_CPU_SME2, 128, 3, FS_CORE_TIER_MID));
  return true;
}

bool test_plan_small_prefill_and_decode() {
  Calendar cal;
  Context  c;
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  CHECK(Plan(c, {ffn(32)}).dev(0) == FS_DEV_CPU_SME2);
  CHECK(Plan(c, {ffn(1, FS_PHASE_DECODE)}).dev(0) == FS_DEV_CPU_NEON);
  CHECK(Plan(c, {ffn(1, FS_PHASE_DECODE, kLow)}).dev(0) == FS_DEV_CPU_SME2);
  CHECK(cal.observe(1.0f, FS_THERMAL_STATUS_SEVERE, 1));
  CHECK(Plan(c, {ffn(1, FS_PHASE_DECODE)}).dev(0) == FS_DEV_CPU_SME2);
  return true;
}

bool test_gpu_exclusion_and_fallbacks() {
  Calendar     cal;
  Context      c;
  fs_op_desc_t gemm = ffn(512);
  gemm.type         = FS_OP_PREFILL_GEMM;
  gemm.activation   = FS_ACT_NONE;
  CHECK(Plan(c, {gemm}).dev(0) == FS_DEV_GPU_VK); /* Built-in heuristic */
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  CHECK(Plan(c, {gemm}).dev(0) == FS_DEV_CPU_SME2);

  /* Without SME2 no row is usable. The cost model runs, minus the GPU. */
  CHECK(fs_context_set_device_enabled(c.ctx, FS_DEV_CPU_SME2, 0) == FS_OK);
  {
    const Plan plan(c, {gemm});
    CHECK(plan.st == FS_OK && plan.dev(0) != FS_DEV_GPU_VK && plan.reason(0, "calendar_fallback"));
  }
  /* Exclusion is a preference: a GPU that is the only device left still runs the op. */
  CHECK(fs_context_set_device_enabled(c.ctx, FS_DEV_CPU_NEON, 0) == FS_OK);
  CHECK(fs_context_set_device_enabled(c.ctx, FS_DEV_TPU, 0) == FS_OK);
  CHECK(Plan(c, {gemm}).dev(0) == FS_DEV_GPU_VK);

  /* Vision is outside the table, and an explicit override always wins. */
  Context      d;
  fs_op_desc_t vision = gemm;
  vision.type         = FS_OP_VISION_CONV;
  vision.phase        = FS_PHASE_VISION;
  CHECK(fs_context_set_thermal_calendar(d.ctx, cal.cal) == FS_OK);
  CHECK(Plan(d, {vision}).dev(0) == FS_DEV_GPU_VK);
  fs_op_desc_t forced  = gemm;
  forced.route_flags   = FS_ROUTE_FORCE_DEVICE;
  forced.preferred_dev = FS_DEV_GPU_VK;
  CHECK(Plan(d, {forced}).dev(0) == FS_DEV_GPU_VK);

  /* TPU offline: a chunked pipeline drops to the single-engine row. */
  CHECK(fs_context_set_device_enabled(d.ctx, FS_DEV_TPU, 0) == FS_OK);
  const Pipeline p(1u, 4u, 128u);
  const Plan     plan(d, p.ops);
  for (size_t i = 0; i < p.ops.size(); ++i) CHECK(plan.dev(i) == FS_DEV_CPU_SME2);
  return true;
}

bool test_other_socs_are_untouched() {
  Calendar     cal;
  Context      laguna(FS_PROFILE_PIXEL10_LAGUNA);
  fs_op_desc_t gemm = ffn(512);
  gemm.type         = FS_OP_PREFILL_GEMM;
  CHECK(fs_context_set_thermal_calendar(laguna.ctx, cal.cal) == FS_ERR_UNSUPPORTED);
  CHECK(Plan(laguna, {gemm}).dev(0) == FS_DEV_GPU_VK);

  /* Bind first, load a foreign table later: it must be ignored. */
  fs_thermal_calendar_t* late = nullptr;
  CHECK(fs_thermal_calendar_create(nullptr, nullptr, &late) == FS_OK);
  CHECK(fs_context_set_thermal_calendar(laguna.ctx, late) == FS_OK);
  CHECK(fs_thermal_calendar_load_schedule(late, g_table.data(), g_table.size()) == FS_OK);
  const bool gpu = Plan(laguna, {gemm}).dev(0) == FS_DEV_GPU_VK;
  CHECK(fs_context_set_thermal_calendar(laguna.ctx, nullptr) == FS_OK);
  fs_thermal_calendar_destroy(late);
  CHECK(gpu);
  return true;
}

bool test_plans_match_without_a_table() {
  /* An attached calendar with no table must not change a single step. */
  const std::vector<fs_op_desc_t> ops = {ffn(512),       ffn(16),           attention(64),
                                         attention(8),   ffn(1, FS_PHASE_DECODE), ffn(1, FS_PHASE_AUTO),
                                         ffn(64, FS_PHASE_AUTO, kLow)};
  for (fs_hw_profile_t profile : {FS_PROFILE_HOST_MOCK, FS_PROFILE_PIXEL10_LAGUNA,
                                  FS_PROFILE_PIXEL11_MALIBU, FS_PROFILE_QCOM_IQ9075}) {
    Calendar cal;
    Context  plain(profile), attached(profile);
    CHECK(fs_thermal_calendar_load_schedule(cal.cal, nullptr, 0u) == FS_OK);
    CHECK(fs_context_set_thermal_calendar(attached.ctx, cal.cal) == FS_OK);
    const Plan a(plain, ops), b(attached, ops);
    CHECK(a.st == FS_OK && b.st == FS_OK);
    CHECK(std::memcmp(a.plan->steps, b.plan->steps, ops.size() * sizeof(fs_plan_step_t)) == 0);
    fs_dispatch_hint_t h;
    CHECK(fs_thermal_calendar_route(cal.cal, &ops[0], &h) == FS_ERR_NOT_FOUND);
  }
  return true;
}

/* ---- Execution ---- */

/* Counts how often two ops were inside a backend at the same time. */
struct Probe {
  std::atomic<int> running{0};
  std::atomic<int> meets{0};
  std::atomic<int> calls{0};
  int              fail_tpu = 0;
  int              linger_ms = 0; /* Keeps the TPU op busy after its partner left */

  /* Holds the op open until a second one joins it, or until a timeout. */
  void rendezvous() {
    const int before = meets;
    calls++;
    if (++running == 2) meets++;
    for (int i = 0; i < 300 && meets == before; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    --running;
  }
};

template <fs_dev_t Dev>
fs_status_t probe_exec(void* user, const fs_op_desc_t*, const fs_fence_t*, fs_fence_t* fence, uint64_t* us) {
  auto* p = static_cast<Probe*>(user);
  p->rendezvous();
  if (Dev == FS_DEV_TPU) std::this_thread::sleep_for(std::chrono::milliseconds(p->linger_ms));
  if (us) *us = 1u;
  if (fence) {
    *fence = fs_fence_init(Dev);
    fs_fence_signal(fence, -1);
  }
  return Dev == FS_DEV_TPU && p->fail_tpu ? FS_ERR_DEVICE : FS_OK;
}

bool install(fs_context_t* ctx, Probe* p) {
  fs_backend_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.struct_size = sizeof(ops);
  ops.user_data   = p;
  ops.dev         = FS_DEV_TPU;
  ops.name        = "probe_tpu";
  ops.execute_op  = probe_exec<FS_DEV_TPU>;
  CHECK(fs_context_register_backend(ctx, &ops) == FS_OK);
  ops.dev        = FS_DEV_CPU_SME2;
  ops.name       = "probe_cpu";
  ops.execute_op = probe_exec<FS_DEV_CPU_SME2>;
  CHECK(fs_context_register_backend(ctx, &ops) == FS_OK);
  return true;
}

/* Real buffers, one per chunk; shapes stay small because nothing is computed. */
struct LivePipeline {
  fs_context_t*             ctx;
  std::vector<fs_dmabuf_t*> bufs;
  std::vector<fs_op_desc_t> ops;
  LivePipeline(fs_context_t* c, uint32_t layers, uint32_t chunks, uint32_t m) : ctx(c), bufs(chunks) {
    for (fs_dmabuf_t*& b : bufs) fs_buffer_alloc(ctx, 65536u, FS_DEV_CPU_SME2, FS_BUF_ZERO_INIT, &b);
    const Pipeline shape(layers, chunks, m);
    ops = shape.ops;
    for (size_t i = 0; i < ops.size(); ++i) ops[i].input_a = ops[i].output = bufs[(i / 2u) % chunks];
  }
  ~LivePipeline() {
    for (fs_dmabuf_t* b : bufs) fs_buffer_release(ctx, b);
  }
  LivePipeline(const LivePipeline&)            = delete;
  LivePipeline& operator=(const LivePipeline&) = delete;
};

bool test_overlap_really_runs_concurrently() {
  Calendar cal;
  Context  c;
  Probe    probe;
  CHECK(install(c.ctx, &probe));
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  {
    LivePipeline p(c.ctx, 3u, 2u, 64u);
    const Plan   plan(c, p.ops);
    CHECK(plan.st == FS_OK && plan.dev(1) == FS_DEV_TPU);
#if defined(__linux__)
    cpu_set_t before, after;
    CHECK(sched_getaffinity(0, sizeof(before), &before) == 0);
#endif
    CHECK(fs_execute_plan(c.ctx, plan.plan, p.ops.data(), static_cast<uint32_t>(p.ops.size())) == FS_OK);
#if defined(__linux__)
    CHECK(sched_getaffinity(0, sizeof(after), &after) == 0);
    CHECK(CPU_EQUAL(&before, &after)); /* Pinning ends with each op */
#endif
  }
  /* Every FFN but the last has a following op to run beside. */
  CHECK(probe.calls == 12 && probe.meets == 5 && probe.running == 0);

  /* Same plan with the calendar detached: strictly one op at a time. */
  Probe        serial;
  CHECK(install(c.ctx, &serial));
  LivePipeline p(c.ctx, 1u, 2u, 64u);
  const Plan   plan(c, p.ops);
  CHECK(fs_context_set_thermal_calendar(c.ctx, nullptr) == FS_OK);
  CHECK(fs_execute_plan(c.ctx, plan.plan, p.ops.data(), static_cast<uint32_t>(p.ops.size())) == FS_OK);
  CHECK(serial.calls == 4 && serial.meets == 0);
  return true;
}

bool test_overlap_joins_before_a_dependent_op() {
  Calendar cal;
  Context  c;
  Probe    probe;
  probe.linger_ms = 50;
  CHECK(install(c.ctx, &probe));
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  LivePipeline p(c.ctx, 1u, 2u, 64u);
  /* ffn(c0) runs beside attention(c1). The next CPU op needs c0, which the TPU still
   * holds, so starting it early is an ownership error. */
  const std::vector<fs_op_desc_t> ops = {p.ops[1], p.ops[2], p.ops[0]};
  const Plan plan(c, ops);
  CHECK(plan.dev(0) == FS_DEV_TPU && plan.dev(1) == FS_DEV_CPU_SME2 && plan.dev(2) == FS_DEV_CPU_SME2);
  CHECK(fs_execute_plan(c.ctx, plan.plan, ops.data(), 3u) == FS_OK);
  CHECK(probe.calls == 3 && probe.meets == 1);
  return true;
}

bool test_overlap_reports_the_accelerator_error() {
  Calendar cal;
  Context  c;
  Probe    probe;
  probe.fail_tpu = 1;
  CHECK(install(c.ctx, &probe));
  CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
  LivePipeline p(c.ctx, 2u, 2u, 64u);
  const Plan   plan(c, p.ops);
  CHECK(fs_execute_plan(c.ctx, plan.plan, p.ops.data(), static_cast<uint32_t>(p.ops.size())) == FS_ERR_DEVICE);
  CHECK(probe.running == 0); /* Joined before returning */
  CHECK(std::strstr(fs_context_last_error(c.ctx), "TPU") != nullptr);
  return true;
}

bool test_overlap_keeps_results_identical() {
  /* Real reference kernels, tiny shapes, and a table with no size floor. */
  std::string json = g_table;
  for (size_t at; (at = json.find("\"min_gmac_per_chunk\": 0.5")) != std::string::npos;) {
    json.replace(at, 25, "\"min_gmac_per_chunk\": 0.0");
  }
  Calendar cal(json);
  CHECK(cal.cal != nullptr);
  constexpr uint32_t kM = 8u, kK = 32u, kH = 64u, kChunks = 4u, kLayers = 3u;
  std::vector<float> result[2];
  for (int with_table = 0; with_table < 2; ++with_table) {
    Context c;
    if (with_table) CHECK(fs_context_set_thermal_calendar(c.ctx, cal.cal) == FS_OK);
    fs_dmabuf_t* w[3] = {};
    for (int i = 0; i < 3; ++i) {
      CHECK(fs_buffer_alloc(c.ctx, kH * kK * 4u, FS_DEV_CPU_SME2, FS_BUF_IMMUTABLE_WEIGHT, &w[i]) == FS_OK);
      auto* v = static_cast<float*>(w[i]->host_ptr);
      for (uint32_t j = 0; j < kH * kK; ++j) v[j] = 0.02f * static_cast<float>(static_cast<int>((j * 7u + 3u * i) % 23u) - 11);
    }
    std::vector<fs_dmabuf_t*> x(kChunks);
    std::vector<fs_op_desc_t> ops;
    for (uint32_t ch = 0; ch < kChunks; ++ch) {
      CHECK(fs_buffer_alloc(c.ctx, kM * kK * 4u, FS_DEV_CPU_SME2, 0u, &x[ch]) == FS_OK);
      auto* v = static_cast<float*>(x[ch]->host_ptr);
      for (uint32_t j = 0; j < kM * kK; ++j) v[j] = 0.1f * static_cast<float>((j * 5u + ch) % 17u) - 0.8f;
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t ch = 0; ch < kChunks; ++ch) {
        fs_op_desc_t norm = attention(kM);
        norm.type         = FS_OP_RMS_NORM;
        norm.n_dim = norm.k_dim = kK;
        norm.input_a = norm.output = x[ch];
        fs_op_desc_t mlp = ffn(kM);
        mlp.k_dim = mlp.n_dim = kK;
        mlp.h_dim             = kH;
        mlp.act_dtype = mlp.weight_dtype = FS_DTYPE_F32;
        mlp.input_a = mlp.output = x[ch];
        mlp.input_b = w[0];
        mlp.input_c = w[1];
        mlp.input_d = w[2];
        ops.push_back(norm);
        ops.push_back(mlp);
      }
    }
    const Plan plan(c, ops);
    CHECK(plan.st == FS_OK);
    CHECK(!with_table || plan.dev(1) == FS_DEV_TPU);
    CHECK(fs_execute_plan(c.ctx, plan.plan, ops.data(), static_cast<uint32_t>(ops.size())) == FS_OK);
    for (fs_dmabuf_t* b : x) {
      const auto* v = static_cast<const float*>(b->host_ptr);
      result[with_table].insert(result[with_table].end(), v, v + kM * kK);
      fs_buffer_release(c.ctx, b);
    }
    for (fs_dmabuf_t* b : w) fs_buffer_release(c.ctx, b);
  }
  fs_parity_t parity;
  CHECK(fs_compute_parity_f32(result[1].data(), result[0].data(), result[0].size(), &parity) == FS_OK);
  CHECK(parity.max_abs_err < 1e-5f);
  return true;
}

bool test_dependency_check() {
  Pipeline     p(1u, 2u, 64u);
  fs_op_desc_t a = p.ops[1], b = p.ops[2];
  CHECK(fs_ops_independent_internal(&a, &b));
  CHECK(!fs_ops_independent_internal(&p.ops[0], &a)); /* Same chunk */
  char mem[8192];
  p.bufs[0].host_ptr = mem;
  p.bufs[1].host_ptr = mem + 4096;
  CHECK(fs_ops_independent_internal(&a, &b)); /* Adjacent, not overlapping */
  p.bufs[1].host_ptr = mem + 4095;
  CHECK(!fs_ops_independent_internal(&a, &b));
  p.bufs[1].host_ptr  = nullptr;
  p.bufs[0].dmabuf_fd = p.bufs[1].dmabuf_fd = 5; /* Two views of one fd */
  CHECK(!fs_ops_independent_internal(&a, &b));
  p.bufs[1].offset = 4096u;
  CHECK(fs_ops_independent_internal(&a, &b));
  fs_dmabuf_t weight = p.bufs[0];
  weight.buf_id      = 99u;
  weight.offset      = 1u << 20;
  weight.host_ptr    = nullptr;
  a.input_b = b.input_b = &weight;
  CHECK(!fs_ops_independent_internal(&a, &b)); /* Shared and mutable */
  weight.flags = FS_BUF_IMMUTABLE_WEIGHT;
  CHECK(fs_ops_independent_internal(&a, &b));
  return true;
}

bool test_core_tier_masks() {
  const uint32_t three[] = {600, 600, 800, 800, 800, 800, 1024};
  CHECK(fs_core_tier_mask_internal(three, 7u, FS_CORE_TIER_LITTLE) == 0x03u);
  CHECK(fs_core_tier_mask_internal(three, 7u, FS_CORE_TIER_MID) == 0x3Cu);
  CHECK(fs_core_tier_mask_internal(three, 7u, FS_CORE_TIER_PRIME) == 0x40u);
  CHECK(fs_core_tier_mask_internal(three, 7u, FS_CORE_TIER_ANY) == 0u);
  const uint32_t two[] = {400, 400, 0, 1024}; /* cpu2 offline */
  CHECK(fs_core_tier_mask_internal(two, 4u, FS_CORE_TIER_MID) == 0x3u);
  CHECK(fs_core_tier_mask_internal(two, 4u, FS_CORE_TIER_PRIME) == 0x8u);
  const uint32_t flat[] = {1024, 1024};
  CHECK(fs_core_tier_mask_internal(flat, 2u, FS_CORE_TIER_LITTLE) == 0u);
  CHECK(fs_core_tier_mask_internal(nullptr, 0u, FS_CORE_TIER_PRIME) == 0u);
  return true;
}

/* ---- Negative controls ---- */

std::string swapped(const std::string& from, const std::string& to) {
  std::string  s  = g_table;
  const size_t at = s.find(from);
  if (at == std::string::npos) return std::string();
  return s.replace(at, from.size(), to);
}

bool test_malformed_tables_fail_closed() {
  Calendar c;
  CHECK(c.cal != nullptr);
  const struct { const char *from, *to; } bad[] = {
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": NaN"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": Infinity"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": -0.5"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": 1e999"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": 1e7"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": .5"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": 0."},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": 00.5"},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": \"0.5\""},
      {"\"min_gmac_per_chunk\": 0.5", "\"min_gmac_per_chunk\": null"},
      {"\"min_tokens\": 256", "\"min_tokens\": 0"},
      {"\"min_tokens\": 256", "\"min_tokens\": 256.5"},
      {"\"min_tokens\": 256", "\"min_tokens\": 4294967552"},
      {"\"chunk_tokens\": 128", "\"chunk_tokens\": 65537"},
      {"\"chunk_tokens\": 128", "\"chunk_tokens\": 0"},   /* Split without a chunk */
      {"\"chunk_tokens\": 0", "\"chunk_tokens\": 64"},    /* Chunk without a split */
      {"\"cpu_threads\": 2", "\"cpu_threads\": 0"},
      {"\"cpu_threads\": 2", "\"cpu_threads\": 1025"},
      {"\"ffn_engine\": \"tpu\"", "\"ffn_engine\": \"npu\""},
      {"\"ffn_engine\": \"tpu\"", "\"ffn_engine\": \"TPU\""},
      {"\"ffn_engine\": \"tpu\"", "\"ffn_engine\": \"gpu_vk\""},     /* Excluded */
      {"\"ffn_engine\": \"tpu\"", "\"ffn_engine\": \"cpu_neon\""},   /* CPU + CPU split */
      {"\"companion_engine\": \"cpu_sme2\"", "\"companion_engine\": \"htp0\""},
      {"\"cpu_tier\": \"mid\"", "\"cpu_tier\": \"big\""},
      {"\"ffn_dtype\": \"f16\"", "\"ffn_dtype\": \"bf16\""},
      {"\"thermal_state\": \"nominal\"", "\"thermal_state\": \"cool\""},
      {"\"phase\": \"prefill\"", "\"phase\": \"train\""},
      {"\"objective\": \"speed\"", "\"objective\": \"sp\\u0065ed\""},
      {"\"phase\": \"prefill\", ", ""},                              /* Missing */
      {"\"phase\": \"prefill\", ", "\"phase\": \"prefill\", \"phase\": \"prefill\", "},
      {"\"phase\": \"prefill\", ", "\"phase\": \"prefill\", \"note\": \"x\", "},
      {"fs_thermal_calendar.v1", "fs_thermal_calendar.v2"},
      {"\"target\": \"malibu\"", "\"target\": \"auto\""},
      {"\"target\": \"malibu\"", "\"target\": \"\""},
      {"\"target\": \"malibu\",", ""},
      {"\"exclude_engines\": [\"gpu_vk\"]", "\"exclude_engines\": [\"tpu\"]"},
      {"\"exclude_engines\": [\"gpu_vk\"]", "\"exclude_engines\": \"gpu_vk\""},
      {"\"entries\": [", "\"entries\": [[], "},
  };
  for (const auto& b : bad) {
    const std::string s = swapped(b.from, b.to);
    CHECK(!s.empty());
    if (fs_thermal_calendar_load_schedule(c.cal, s.data(), s.size()) != FS_ERR_INVALID_ARG) {
      std::fprintf(stderr, "accepted: %s -> %s\n", b.from, b.to);
      return false;
    }
  }
  const char empty_rows[] = "{\"schema\":\"fs_thermal_calendar.v1\",\"target\":\"malibu\",\"exclude_engines\":[],\"entries\":[]}";
  CHECK(fs_thermal_calendar_load_schedule(c.cal, empty_rows, sizeof(empty_rows) - 1u) == FS_ERR_INVALID_ARG);
  const std::string trailing = g_table + "{}";
  CHECK(fs_thermal_calendar_load_schedule(c.cal, trailing.data(), trailing.size()) == FS_ERR_INVALID_ARG);
  const std::string huge(64u * 1024u + 1u, ' ');
  CHECK(fs_thermal_calendar_load_schedule(c.cal, huge.data(), huge.size()) == FS_ERR_INVALID_ARG);

  /* 64 rows load, 65 do not. */
  const size_t open = g_table.find("[\n    {") + 1u;
  const std::string row = g_table.substr(open, g_table.find('}', open) + 1u - open);
  for (int rows : {64, 65}) {
    std::string s = g_table.substr(0, open) + row;
    for (int i = 1; i < rows; ++i) s += "," + row;
    s += "]}";
    CHECK(fs_thermal_calendar_load_schedule(c.cal, s.data(), s.size()) == (rows == 64 ? FS_OK : FS_ERR_INVALID_ARG));
  }

  CHECK(fs_thermal_calendar_load_schedule(nullptr, g_table.data(), g_table.size()) == FS_ERR_INVALID_ARG);
  CHECK(fs_thermal_calendar_load_schedule(c.cal, nullptr, 4u) == FS_ERR_INVALID_ARG);
  CHECK(fs_thermal_calendar_load_schedule(c.cal, "", 0u) == FS_ERR_INVALID_ARG);
  fs_dispatch_hint_t h;
  const fs_op_desc_t op = ffn(512);
  CHECK(fs_thermal_calendar_route(nullptr, &op, &h) == FS_ERR_INVALID_ARG);
  CHECK(fs_thermal_calendar_route(c.cal, nullptr, &h) == FS_ERR_INVALID_ARG);
  CHECK(fs_thermal_calendar_route(c.cal, &op, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_context_set_thermal_calendar(nullptr, c.cal) == FS_ERR_INVALID_ARG);
  return true;
}

bool test_rejected_table_keeps_the_previous_one() {
  Calendar          c;
  const std::string bad = swapped("\"chunk_tokens\": 128", "\"chunk_tokens\": -1");
  CHECK(fs_thermal_calendar_load_schedule(c.cal, bad.data(), bad.size()) == FS_ERR_INVALID_ARG);
  CHECK(route_is(c, ffn(512), FS_DEV_TPU, FS_DEV_CPU_SME2, 128, 3, FS_CORE_TIER_MID));
  fs_thermal_calendar_reset(c.cal);
  CHECK(route_is(c, ffn(512), FS_DEV_TPU, FS_DEV_CPU_SME2, 128, 3, FS_CORE_TIER_MID));
  return true;
}

bool test_fuzzed_tables() {
  Calendar c;
  /* No proper prefix is a table. The buffer is exact-size so ASan sees any overread. */
  size_t body = g_table.size();
  while (g_table[body - 1u] != '}') --body;
  for (size_t n = 1; n < body; ++n) {
    const std::vector<char> cut(g_table.begin(), g_table.begin() + static_cast<long>(n));
    CHECK(fs_thermal_calendar_load_schedule(c.cal, cut.data(), cut.size()) == FS_ERR_INVALID_ARG);
  }
  uint64_t   rng  = 0x5EEDu;
  const auto next = [&rng]() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  int accepted = 0;
  for (int i = 0; i < 20000; ++i) {
    std::vector<char> s(g_table.begin(), g_table.end());
    for (uint64_t k = next() % 3u + 1u; k > 0u; --k) {
      s[next() % s.size()] = static_cast<char>((next() & 1u) != 0u ? next() : "0123456789.eE+-\"{}[],:"[next() % 22u]);
    }
    const fs_status_t st = fs_thermal_calendar_load_schedule(c.cal, s.data(), s.size());
    CHECK(st == FS_OK || st == FS_ERR_INVALID_ARG);
    accepted += st == FS_OK;
    for (uint32_t m : {1u, 64u, 128u, 512u, 0xFFFFFFFFu}) {
      fs_dispatch_hint_t h;
      const fs_op_desc_t op = ffn(m);
      if (fs_thermal_calendar_route(c.cal, &op, &h) != FS_OK) continue;
      CHECK(h.ffn_dev > FS_DEV_NONE && h.ffn_dev < FS_DEV_COUNT);
      CHECK(h.companion_dev > FS_DEV_NONE && h.companion_dev < FS_DEV_COUNT);
      CHECK((h.ffn_dev != h.companion_dev) == (h.chunk_tokens != 0u));
      CHECK(h.chunk_tokens == 0u || h.chunk_tokens <= m / 2u);
      CHECK(h.cpu_threads >= 1u && h.cpu_threads <= 8u); /* Default prefill budget */
    }
  }
  std::printf("  fuzz: %d of 20000 mutants were still valid tables\n", accepted);
  return true;
}

} /* namespace */

int main() {
  if (!read_fixture()) return 1;
  const struct { const char* name; bool (*fn)(); } tests[] = {
      {"buckets_follow_size_and_heat", test_buckets_follow_size_and_heat},
      {"threads_respect_the_calendar_budget", test_threads_respect_the_calendar_budget},
      {"plan_routes_chunked_prefill", test_plan_routes_chunked_prefill},
      {"plan_never_runs_a_split_back_to_back", test_plan_never_runs_a_split_back_to_back},
      {"plan_small_prefill_and_decode", test_plan_small_prefill_and_decode},
      {"gpu_exclusion_and_fallbacks", test_gpu_exclusion_and_fallbacks},
      {"other_socs_are_untouched", test_other_socs_are_untouched},
      {"plans_match_without_a_table", test_plans_match_without_a_table},
      {"overlap_really_runs_concurrently", test_overlap_really_runs_concurrently},
      {"overlap_joins_before_a_dependent_op", test_overlap_joins_before_a_dependent_op},
      {"overlap_reports_the_accelerator_error", test_overlap_reports_the_accelerator_error},
      {"overlap_keeps_results_identical", test_overlap_keeps_results_identical},
      {"dependency_check", test_dependency_check},
      {"core_tier_masks", test_core_tier_masks},
      {"malformed_tables_fail_closed", test_malformed_tables_fail_closed},
      {"rejected_table_keeps_the_previous_one", test_rejected_table_keeps_the_previous_one},
      {"fuzzed_tables", test_fuzzed_tables},
  };
  int failed = 0;
  for (const auto& t : tests) {
    const bool ok = t.fn();
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", t.name);
    failed += !ok;
  }
  std::printf("test_calendar_schedule %s\n", failed == 0 ? "PASSED" : "FAILED");
  return failed == 0 ? 0 : 1;
}
