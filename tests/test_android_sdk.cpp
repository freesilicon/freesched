/*
 * Android SDK + signed profile loader host tests (#19).
 *
 * Covers owned (fd, offset, length) slices, explicit close/cancel and
 * checkpoint-resume over generation-safe retirement (#18), bounded
 * worker-pool byte budget + eviction advice, and signed data-only
 * profile accept/fallback behavior. Host-only: no device required.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_android_sdk.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr uint32_t kNumExperts = 16u;
constexpr size_t kPayloadBytes = 256u;
constexpr uint64_t kPrefixBytes = 8192u; /* embeds the pack at a non-zero offset */

uint8_t pat(uint32_t expert_id, size_t i) {
  return static_cast<uint8_t>((expert_id * 37u + static_cast<uint32_t>(i) * 11u + 5u) & 0xFFu);
}

fs_status_t pack_read_cb(uint32_t expert_idx, uint32_t subtensor_idx, void* dst,
                         size_t byte_size, void* user_data) {
  (void)user_data;
  if (subtensor_idx != 0u || byte_size != kPayloadBytes) return FS_ERR_INVALID_ARG;
  auto* p = static_cast<uint8_t*>(dst);
  for (size_t i = 0; i < byte_size; ++i) p[i] = pat(expert_idx, i);
  return FS_OK;
}

/* Builds a temp file: [8192B prefix][.fspack layer]. Returns pack length. */
bool build_embedded_pack(const std::string& path, uint64_t* out_pack_len) {
  const std::string pack_path = path + ".pack";
  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::memcpy(sub.name, "w", 2);
  sub.role = FS_SUBTENSOR_GATE;
  sub.byte_size = kPayloadBytes;
  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx = 0;
  spec.num_experts = kNumExperts;
  spec.num_subtensors = 1;
  spec.subtensors = &sub;
  fs_fspack_header_t hdr;
  std::memset(&hdr, 0, sizeof(hdr));
  if (fs_fspack_pack_layer(pack_path.c_str(), &spec, pack_read_cb, nullptr, &hdr) != FS_OK) {
    return false;
  }
  const int in_fd = open(pack_path.c_str(), O_RDONLY);
  if (in_fd < 0) return false;
  struct stat st;
  if (fstat(in_fd, &st) != 0) { close(in_fd); return false; }
  std::vector<uint8_t> bytes(static_cast<size_t>(st.st_size));
  size_t done = 0;
  while (done < bytes.size()) {
    const ssize_t rc = read(in_fd, bytes.data() + done, bytes.size() - done);
    if (rc <= 0) { close(in_fd); return false; }
    done += static_cast<size_t>(rc);
  }
  close(in_fd);
  unlink(pack_path.c_str());
  const int out_fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (out_fd < 0) return false;
  std::vector<uint8_t> prefix(kPrefixBytes, 0xA5u);
  if (write(out_fd, prefix.data(), prefix.size()) != static_cast<ssize_t>(prefix.size())) {
    close(out_fd);
    return false;
  }
  if (write(out_fd, bytes.data(), bytes.size()) != static_cast<ssize_t>(bytes.size())) {
    close(out_fd);
    return false;
  }
  close(out_fd);
  *out_pack_len = static_cast<uint64_t>(bytes.size());
  return true;
}

bool open_session(const std::string& path, uint64_t pack_len,
                  const fs_android_config_t* cfg, int take_ownership,
                  fs_android_session_t** out, int* out_fd) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  fs_android_slice_t slice;
  slice.fd = fd;
  slice.offset = kPrefixBytes;
  slice.length = pack_len;
  slice.take_ownership = take_ownership;
  const fs_status_t rc = fs_android_session_open(&slice, cfg, out);
  if (rc != FS_OK) {
    /* Failed open: caller retains the fd in both ownership modes. */
    close(fd);
    return false;
  }
  if (out_fd) *out_fd = fd;
  return true;
}

bool bytes_match(const void* data, size_t n, uint32_t expert_id) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != pat(expert_id, i)) return false;
  }
  return true;
}

bool test_slice_reads(const std::string& path, uint64_t pack_len) {
  fs_android_config_t cfg = fs_android_config_default();
  cfg.io_op = FS_ANDROID_IO_PREADV;
  fs_android_session_t* s = nullptr;
  int caller_fd = -1;
  CHECK(open_session(path, pack_len, &cfg, 0, &s, &caller_fd));
  CHECK(fs_android_session_num_experts(s) == kNumExperts);
  CHECK(fs_android_session_slice_length(s) == pack_len);
  /* Slice-relative read at the pack header (absolute = prefix + 0). */
  uint32_t magic = 0;
  size_t got = 0;
  CHECK(fs_android_session_read(s, 0, &magic, sizeof(magic), &got) == FS_OK);
  CHECK(got == sizeof(magic));
  CHECK(magic == FS_FSPACK_MAGIC);
  /* Non-zero rel offset + bounded clamp past the slice end. */
  std::vector<uint8_t> tail(4096, 0);
  got = 0;
  CHECK(fs_android_session_read(s, pack_len - 16, tail.data(), tail.size(), &got) == FS_OK);
  CHECK(got == 16u);
  fs_android_stats_t stats;
  CHECK(fs_android_session_get_stats(s, &stats) == FS_OK);
  CHECK(stats.clamp_events >= 1u);
  CHECK(stats.bytes_read >= 20u);
  /* Fully out-of-range offset is rejected, not clamped to zero. */
  got = 999;
  CHECK(fs_android_session_read(s, pack_len, tail.data(), 8, &got) == FS_ERR_INVALID_ARG);
  CHECK(got == 0u);
  fs_android_session_close(s);
  /* Dup-mode: caller fd survives session close and stays usable. */
  uint8_t probe = 0;
  CHECK(pread(caller_fd, &probe, 1, 0) == 1);
  CHECK(probe == 0xA5u);
  close(caller_fd);
  fs_android_session_close(nullptr); /* explicit close of NULL is a no-op */
  return true;
}

bool test_budget_and_advice(const std::string& path, uint64_t pack_len) {
  fs_android_config_t cfg = fs_android_config_default();
  cfg.byte_budget = 4096u;
  cfg.fadvise_dontneed = 1;
  fs_android_session_t* s = nullptr;
  CHECK(open_session(path, pack_len, &cfg, 1, &s, nullptr));
  std::vector<uint8_t> big(8192, 0);
  size_t got = 7;
  CHECK(fs_android_session_read(s, 0, big.data(), big.size(), &got) == FS_ERR_OVERFLOW);
  CHECK(got == 0u);
  std::vector<uint8_t> ok(4096, 0);
  CHECK(fs_android_session_read(s, 0, ok.data(), ok.size(), &got) == FS_OK);
  CHECK(got == 4096u);
  /* Eviction advice always succeeds (real on Linux, clean no-op here). */
  CHECK(fs_android_session_advise_dontneed(s, 0, 4096) == FS_OK);
  fs_android_stats_t stats;
  CHECK(fs_android_session_get_stats(s, &stats) == FS_OK);
  CHECK(stats.budget_rejections == 1u);
  CHECK(stats.fadvise_calls >= 1u);
#if defined(__linux__)
  CHECK(stats.fadvise_supported == 1);
#else
  CHECK(stats.fadvise_supported == 0);
#endif
  fs_android_session_close(s);
  return true;
}

bool test_acquire_release(const std::string& path, uint64_t pack_len) {
  fs_android_session_t* s = nullptr;
  CHECK(open_session(path, pack_len, nullptr, 1, &s, nullptr));
  fs_slot_lease_t lease;
  std::memset(&lease, 0, sizeof(lease));
  CHECK(fs_android_session_acquire_expert(s, 3u, &lease) == FS_OK);
  CHECK(lease.token_id != 0u);
  CHECK(lease.generation != 0u);
  CHECK(bytes_match(lease.data_ptr, kPayloadBytes, 3u));
  fs_slot_lease_t stale = lease;
  CHECK(fs_android_session_release_expert(s, &lease) == FS_OK);
  CHECK(lease.token_id == 0u);
  /* Exact single retirement: the stale copy cannot retire again. */
  CHECK(fs_android_session_release_expert(s, &stale) == FS_ERR_OWNERSHIP);
  CHECK(fs_android_session_is_resident(s, 3u) == 1);
  fs_moe_stream_stats_t ss;
  CHECK(fs_android_session_get_stream_stats(s, &ss) == FS_OK);
  CHECK(ss.accel_retirements >= 1u);
  fs_android_session_close(s);
  return true;
}

bool test_cancel_and_stale_complete(const std::string& path, uint64_t pack_len) {
  fs_android_session_t* s = nullptr;
  CHECK(open_session(path, pack_len, nullptr, 1, &s, nullptr));
  CHECK(fs_android_session_cancel_pending(s) == FS_ERR_NOT_FOUND);
  fs_slot_reservation_t res;
  fs_io_token_t tok;
  std::memset(&res, 0, sizeof(res));
  std::memset(&tok, 0, sizeof(tok));
  CHECK(fs_android_session_reserve_expert(s, 5u, &res, &tok) == FS_OK);
  if (tok.token_id != 0) {
    CHECK(fs_android_session_read_reserved(s, &tok) == FS_OK);
  }
  fs_io_token_t stale_tok = tok;
  fs_slot_reservation_t stale_res = res;
  CHECK(fs_android_session_cancel_pending(s) == FS_OK);
  /* Late completion for the cancelled generation publishes nothing. */
  if (stale_tok.token_id != 0) {
    CHECK(fs_android_session_complete_io(s, &stale_tok, FS_OK) == FS_ERR_OWNERSHIP);
  }
  /* The cancelled slot recycles: a fresh acquire re-reads real bytes. */
  fs_slot_lease_t lease;
  std::memset(&lease, 0, sizeof(lease));
  CHECK(fs_android_session_acquire_expert(s, 5u, &lease) == FS_OK);
  CHECK(bytes_match(lease.data_ptr, kPayloadBytes, 5u));
  CHECK(fs_android_session_release_expert(s, &lease) == FS_OK);
  (void)stale_res;
  fs_android_stats_t stats;
  CHECK(fs_android_session_get_stats(s, &stats) == FS_OK);
  CHECK(stats.cancels >= 1u);
  fs_android_session_close(s);
  return true;
}

bool test_reserve_complete_happy(const std::string& path, uint64_t pack_len) {
  fs_android_session_t* s = nullptr;
  CHECK(open_session(path, pack_len, nullptr, 1, &s, nullptr));
  fs_slot_reservation_t res;
  fs_io_token_t tok;
  std::memset(&res, 0, sizeof(res));
  std::memset(&tok, 0, sizeof(tok));
  CHECK(fs_android_session_reserve_expert(s, 9u, &res, &tok) == FS_OK);
  if (tok.token_id != 0) {
    CHECK(fs_android_session_read_reserved(s, &tok) == FS_OK);
    CHECK(fs_android_session_complete_io(s, &tok, FS_OK) == FS_OK);
    CHECK(tok.token_id == 0u);
  }
  fs_slot_lease_t lease;
  std::memset(&lease, 0, sizeof(lease));
  CHECK(fs_android_session_acquire_expert(s, 9u, &lease) == FS_OK);
  CHECK(bytes_match(lease.data_ptr, kPayloadBytes, 9u));
  CHECK(fs_android_session_release_expert(s, &lease) == FS_OK);
  fs_android_session_close(s);
  return true;
}

bool test_checkpoint_resume(const std::string& path, uint64_t pack_len) {
  fs_android_checkpoint_t ckpt;
  {
    fs_android_session_t* s = nullptr;
    CHECK(open_session(path, pack_len, nullptr, 1, &s, nullptr));
    for (uint32_t e : {1u, 4u, 4u, 7u}) {
      fs_slot_lease_t lease;
      std::memset(&lease, 0, sizeof(lease));
      CHECK(fs_android_session_acquire_expert(s, e, &lease) == FS_OK);
      CHECK(fs_android_session_release_expert(s, &lease) == FS_OK);
    }
    CHECK(fs_android_session_checkpoint(s, 42u, &ckpt) == FS_OK);
    CHECK(ckpt.tokens_replayed == 42u);
    CHECK(ckpt.resident_count >= 3u);
    CHECK(ckpt.generation_hint >= 1u);
    fs_android_session_close(s); /* simulate process death */
  }
  fs_android_session_t* s2 = nullptr;
  CHECK(open_session(path, pack_len, nullptr, 1, &s2, nullptr));
  CHECK(fs_android_session_is_resident(s2, 4u) == 0);
  CHECK(fs_android_session_resume(s2, &ckpt) == FS_OK);
  CHECK(fs_android_session_is_resident(s2, 1u) == 1);
  CHECK(fs_android_session_is_resident(s2, 4u) == 1);
  CHECK(fs_android_session_is_resident(s2, 7u) == 1);
  /* Resumed experts carry real bytes on the next acquire (cache hit). */
  fs_slot_lease_t lease;
  std::memset(&lease, 0, sizeof(lease));
  CHECK(fs_android_session_acquire_expert(s2, 4u, &lease) == FS_OK);
  CHECK(bytes_match(lease.data_ptr, kPayloadBytes, 4u));
  CHECK(fs_android_session_release_expert(s2, &lease) == FS_OK);
  /* Bad-ABI checkpoint is rejected, session stays usable. */
  fs_android_checkpoint_t bad = ckpt;
  bad.abi_major = 99u;
  CHECK(fs_android_session_resume(s2, &bad) == FS_ERR_UNSUPPORTED);
  CHECK(fs_android_session_evict_expert(s2, 4u) == FS_OK);
  fs_android_session_close(s2);
  return true;
}

bool test_profile_loader() {
  uint8_t seed[32], other_seed[32];
  for (int i = 0; i < 32; ++i) {
    seed[i] = static_cast<uint8_t>(i + 1);
    other_seed[i] = static_cast<uint8_t>(0xF0u + i);
  }
  uint8_t pub[32], other_pub[32];
  CHECK(fs_ed25519_keypair_from_seed_for_test(seed, pub) == FS_OK);
  CHECK(fs_ed25519_keypair_from_seed_for_test(other_seed, other_pub) == FS_OK);
  const uint32_t all_devs = (1u << FS_DEV_CPU_NEON) | (1u << FS_DEV_TPU);

  fs_runtime_profile_t want = fs_profile_default();
  want.key_id = 7u;
  want.target_dev = static_cast<uint32_t>(FS_DEV_TPU);
  want.slot_count = 32u;
  want.io_threads = 8u;
  std::memset(want.name, 0, sizeof(want.name));
  std::memcpy(want.name, "synthetic-tpu", sizeof("synthetic-tpu"));
  uint8_t env[FS_PROFILE_ENVELOPE_SIZE];
  CHECK(fs_profile_sign_for_test(&want, seed, env) == FS_OK);

  fs_runtime_profile_t out;
  fs_profile_result_t res = FS_PROFILE_FALLBACK_MISSING;
  /* Valid signed profile accepted, tunables applied. */
  CHECK(fs_profile_verify_envelope(env, sizeof(env), pub, 7u, all_devs, &out, &res) == FS_OK);
  CHECK(res == FS_PROFILE_ACCEPTED);
  CHECK(out.slot_count == 32u && out.io_threads == 8u);
  CHECK(fs_profile_load_or_default(env, sizeof(env), pub, 7u, all_devs, &out, &res) == FS_OK);
  CHECK(res == FS_PROFILE_ACCEPTED);

  /* RFC 8032 empty-message vector anchors the clean-room verifier. */
  auto hv = [](char ch) -> int {
    return ch <= '9' ? ch - '0' : (ch <= 'f' ? ch - 'a' + 10 : ch - 'A' + 10);
  };
  auto unhex = [&](const char* hex, uint8_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint8_t>((hv(hex[2 * i]) << 4) | hv(hex[2 * i + 1]));
  };
  uint8_t rfc_pk[32], rfc_sig[64];
  unhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", rfc_pk, 32);
  unhex("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b", rfc_sig, 64);
  CHECK(fs_ed25519_verify(rfc_sig, reinterpret_cast<const uint8_t*>(""), 0, rfc_pk) == 1);
  rfc_sig[10] ^= 0xFFu;
  CHECK(fs_ed25519_verify(rfc_sig, reinterpret_cast<const uint8_t*>(""), 0, rfc_pk) == 0);

  auto expect_fallback = [&](const uint8_t* e, size_t n, const uint8_t* key,
                             uint32_t key_id, uint32_t mask,
                             fs_profile_result_t want_res) -> bool {
    fs_runtime_profile_t o;
    fs_profile_result_t r = FS_PROFILE_ACCEPTED;
    /* Strict verify rejects; load-or-default NEVER fails. */
    if (fs_profile_verify_envelope(e, n, key, key_id, mask, &o, &r) == FS_OK) return false;
    if (r != want_res) return false;
    if (fs_profile_load_or_default(e, n, key, key_id, mask, &o, &r) != FS_OK) return false;
    if (r != want_res) return false;
    const fs_runtime_profile_t dflt = fs_profile_default();
    return o.target_dev == dflt.target_dev && o.slot_count == dflt.slot_count;
  };

  /* Missing profile. */
  CHECK(expect_fallback(nullptr, 0, pub, 7u, all_devs, FS_PROFILE_FALLBACK_MISSING));
  /* Tampered payload (signature no longer matches). */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, env, sizeof(bad));
    bad[16] ^= 0x01u; /* slot_count low byte: still in range, breaks sig */
    CHECK(expect_fallback(bad, sizeof(bad), pub, 7u, all_devs,
                          FS_PROFILE_FALLBACK_BAD_SIGNATURE));
  }
  /* Bad signature bytes. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, env, sizeof(bad));
    bad[FS_PROFILE_CANONICAL_SIZE + 40] ^= 0xFFu;
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    /* May fail scalar range or equation; either way it must not accept
     * and load-or-default must still succeed with CPU defaults. */
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), pub, 7u, all_devs, &o, &r) != FS_OK);
    CHECK(fs_profile_load_or_default(bad, sizeof(bad), pub, 7u, all_devs, &o, &r) == FS_OK);
    CHECK(o.target_dev == static_cast<uint32_t>(FS_DEV_CPU_NEON));
  }
  /* Wrong key: valid envelope signed by an untrusted keypair. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    CHECK(fs_profile_sign_for_test(&want, other_seed, bad) == FS_OK);
    CHECK(expect_fallback(bad, sizeof(bad), pub, 7u, all_devs,
                          FS_PROFILE_FALLBACK_BAD_SIGNATURE));
  }
  /* Wrong expected key id. */
  CHECK(expect_fallback(env, sizeof(env), pub, 8u, all_devs, FS_PROFILE_FALLBACK_WRONG_KEY));
  /* Unknown version (re-signed so only the version gate can reject). */
  {
    fs_runtime_profile_t future = want;
    future.version = 99u;
    /* serialize refuses out-of-range versions, so craft + corrupt after
     * signing the closest valid profile: version gate fires first. */
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, env, sizeof(bad));
    bad[4] = 99u;
    CHECK(expect_fallback(bad, sizeof(bad), pub, 7u, all_devs,
                          FS_PROFILE_FALLBACK_BAD_VERSION));
    (void)future;
  }
  /* Corrupted payload: bad magic and truncated envelope. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, env, sizeof(bad));
    bad[0] ^= 0xFFu;
    CHECK(expect_fallback(bad, sizeof(bad), pub, 7u, all_devs, FS_PROFILE_FALLBACK_CORRUPT));
    CHECK(expect_fallback(env, 32u, pub, 7u, all_devs, FS_PROFILE_FALLBACK_CORRUPT));
  }
  /* Missing accelerator: valid TPU profile, CPU-only device mask. */
  CHECK(expect_fallback(env, sizeof(env), pub, 7u, (1u << FS_DEV_CPU_NEON),
                        FS_PROFILE_FALLBACK_NO_ACCELERATOR));
  /* Out-of-range data-only fields can never be serialized/signed. */
  {
    fs_runtime_profile_t evil = want;
    evil.io_threads = 1000u;
    uint8_t buf[FS_PROFILE_CANONICAL_SIZE];
    CHECK(fs_profile_serialize(&evil, buf) == FS_ERR_INVALID_ARG);
    evil = want;
    evil.flags = 1u;
    CHECK(fs_profile_serialize(&evil, buf) == FS_ERR_INVALID_ARG);
  }
  /* Config bridge from an accepted profile. */
  const fs_android_config_t cfg = fs_android_config_from_profile(&want);
  CHECK(cfg.slot_count == 32u && cfg.io_threads == 8u);
  CHECK(fs_android_sdk_abi_version() == ((1u << 16) | 0u));
  CHECK(std::strcmp(fs_profile_result_name(FS_PROFILE_ACCEPTED), "accepted") == 0);
  return true;
}

bool test_null_args() {
  fs_android_slice_t slice;
  std::memset(&slice, 0, sizeof(slice));
  slice.fd = -1;
  fs_android_session_t* s = nullptr;
  CHECK(fs_android_session_open(nullptr, nullptr, &s) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_read(nullptr, 0, nullptr, 0, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_cancel_pending(nullptr) == FS_ERR_INVALID_ARG);
  fs_runtime_profile_t out;
  CHECK(fs_profile_load_or_default(nullptr, 0, nullptr, 0, 0, nullptr, nullptr) ==
        FS_ERR_INVALID_ARG);
  /* Missing envelope + missing key still yields usable defaults. */
  fs_profile_result_t res;
  CHECK(fs_profile_load_or_default(nullptr, 0, nullptr, 0, 0, &out, &res) == FS_OK);
  CHECK(res == FS_PROFILE_FALLBACK_MISSING);
  return true;
}

} /* namespace */

int main() {
  char tmpl[] = "/tmp/fs_android_sdk_XXXXXX";
  const int tfd = mkstemp(tmpl);
  if (tfd < 0) return 1;
  close(tfd);
  const std::string path = tmpl;
  uint64_t pack_len = 0;
  if (!build_embedded_pack(path, &pack_len)) {
    std::fprintf(stderr, "FAIL build_embedded_pack\n");
    unlink(path.c_str());
    return 1;
  }
  struct Case { const char* name; bool (*fn)(const std::string&, uint64_t); };
  const Case cases[] = {
      {"slice_reads", test_slice_reads},
      {"budget_and_advice", test_budget_and_advice},
      {"acquire_release", test_acquire_release},
      {"cancel_and_stale_complete", test_cancel_and_stale_complete},
      {"reserve_complete_happy", test_reserve_complete_happy},
      {"checkpoint_resume", test_checkpoint_resume},
  };
  int failures = 0;
  for (const Case& c : cases) {
    if (!c.fn(path, pack_len)) {
      std::fprintf(stderr, "FAIL case %s\n", c.name);
      ++failures;
    } else {
      std::printf("[PASS] %s\n", c.name);
    }
  }
  if (!test_profile_loader()) {
    std::fprintf(stderr, "FAIL case profile_loader\n");
    ++failures;
  } else {
    std::printf("[PASS] profile_loader\n");
  }
  if (!test_null_args()) {
    std::fprintf(stderr, "FAIL case null_args\n");
    ++failures;
  } else {
    std::printf("[PASS] null_args\n");
  }
  unlink(path.c_str());
  if (failures != 0) return 1;
  std::printf("[PASS] test_android_sdk: slice, lifecycle, budget, profile fallback.\n");
  return 0;
}
