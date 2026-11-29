/*
 * Adversarial hardening tests for the #19 Android/SDK + signed profile
 * surface. Every case asserts fail-closed behavior: strict verification
 * rejects with the precise fallback reason, load-or-default always yields
 * the CPU/default profile, and invalid slices/configs never crash or read
 * outside their declared bounds. No device or USB access required.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_android_sdk.h"
#include "fs_profile_loader.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

uint32_t lcg(uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  return *state;
}

struct Fixture {
  uint8_t seed[32];
  uint8_t pub[32];
  uint8_t other_pub[32];
  uint8_t env[FS_PROFILE_ENVELOPE_SIZE];
  fs_runtime_profile_t want;
};

bool make_fixture(Fixture& f) {
  for (int i = 0; i < 32; ++i) f.seed[i] = static_cast<uint8_t>(i + 1);
  uint8_t other_seed[32];
  for (int i = 0; i < 32; ++i) other_seed[i] = static_cast<uint8_t>(0xA0u + i);
  if (fs_ed25519_keypair_from_seed_for_test(f.seed, f.pub) != FS_OK) return false;
  if (fs_ed25519_keypair_from_seed_for_test(other_seed, f.other_pub) != FS_OK) return false;
  f.want = fs_profile_default();
  f.want.key_id = 7u;
  f.want.target_dev = static_cast<uint32_t>(FS_DEV_TPU);
  f.want.slot_count = 32u;
  f.want.io_threads = 8u;
  std::memset(f.want.name, 0, sizeof(f.want.name));
  std::memcpy(f.want.name, "adv-target", sizeof("adv-target"));
  return fs_profile_sign_for_test(&f.want, f.seed, f.env) == FS_OK;
}

bool expect_reject(const uint8_t* e, size_t n, const uint8_t* key, uint32_t key_id,
                   uint32_t mask, fs_profile_result_t want_res) {
  fs_runtime_profile_t o;
  fs_profile_result_t r = FS_PROFILE_ACCEPTED;
  if (fs_profile_verify_envelope(e, n, key, key_id, mask, &o, &r) == FS_OK) return false;
  if (r != want_res) return false;
  const fs_runtime_profile_t dflt = fs_profile_default();
  if (o.target_dev != dflt.target_dev || o.slot_count != dflt.slot_count) return false;
  fs_runtime_profile_t o2;
  fs_profile_result_t r2 = FS_PROFILE_ACCEPTED;
  if (fs_profile_load_or_default(e, n, key, key_id, mask, &o2, &r2) != FS_OK) return false;
  if (r2 != want_res) return false;
  if (o2.target_dev != dflt.target_dev || o2.slot_count != dflt.slot_count) return false;
  return true;
}

const uint32_t kAllDevs =
    (1u << FS_DEV_CPU_NEON) | (1u << FS_DEV_TPU) | (1u << FS_DEV_GPU_VK);

bool test_envelope_lengths(const Fixture& f) {
  /* Truncated at every boundary length: all must fail closed as CORRUPT. */
  for (size_t n = 0; n < sizeof(f.env); ++n) {
    if (n == 0) {
      if (!expect_reject(nullptr, 0, f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_MISSING))
        return false;
      continue;
    }
    if (!expect_reject(f.env, n, f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT)) {
      std::fprintf(stderr, "length %zu accepted\n", n);
      return false;
    }
  }
  /* Exact length accepted (control). */
  {
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(f.env, sizeof(f.env), f.pub, 7u, kAllDevs, &o, &r) == FS_OK);
    CHECK(r == FS_PROFILE_ACCEPTED);
  }
  /* Oversized: trailing garbage appended must be rejected, not ignored. */
  std::vector<uint8_t> big(sizeof(f.env) + 4096, 0x5Au);
  std::memcpy(big.data(), f.env, sizeof(f.env));
  CHECK(expect_reject(big.data(), big.size(), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  /* 1 MiB oversized envelope: rejected without overflow or OOM. */
  std::vector<uint8_t> huge(1u << 20, 0u);
  std::memcpy(huge.data(), f.env, sizeof(f.env));
  CHECK(expect_reject(huge.data(), huge.size(), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  /* Empty key / envelope edge combinations. */
  CHECK(expect_reject(f.env, sizeof(f.env), nullptr, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  return true;
}

bool test_sig_malleability(const Fixture& f) {
  /* Zeroed signature. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    std::memset(bad + FS_PROFILE_CANONICAL_SIZE, 0, FS_ED25519_SIGNATURE_SIZE);
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
  }
  /* Zeroed R and S separately. */
  for (int part = 0; part < 2; ++part) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    std::memset(bad + FS_PROFILE_CANONICAL_SIZE + part * 32, 0, 32);
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
  }
  /* S == 0, S == L, S == L-1, S == 2^256-1: all outside or edged scalar range. */
  const uint8_t l_bytes[32] = {0xED, 0xD3, 0xF5, 0x5C, 0x1A, 0x63, 0x12, 0x58, 0xD6, 0x9C,
                               0xF7, 0xA2, 0xDE, 0xF9, 0xDE, 0x14, 0x00, 0x00, 0x00, 0x00,
                               0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                               0x00, 0x10};
  for (int c = 0; c < 4; ++c) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    uint8_t* s = bad + FS_PROFILE_CANONICAL_SIZE + 32;
    if (c == 0) {
      std::memset(s, 0, 32);
    } else if (c == 1) {
      std::memcpy(s, l_bytes, 32);
    } else if (c == 2) {
      std::memcpy(s, l_bytes, 32);
      /* L - 1 */
      for (int i = 0; i < 32; ++i) {
        if (i == 0) {
          s[i] = static_cast<uint8_t>(s[i] - 1u);
          break;
        }
        s[i] = static_cast<uint8_t>(s[i] - 1u);
      }
    } else {
      std::memset(s, 0xFF, 32);
    }
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
  }
  /* S + L (classic malleability): add L to the valid S with carry. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    uint8_t* s = bad + FS_PROFILE_CANONICAL_SIZE + 32;
    uint64_t carry = 0;
    for (int i = 0; i < 32; ++i) {
      const uint64_t cur = static_cast<uint64_t>(s[i]) + l_bytes[i] + carry;
      s[i] = static_cast<uint8_t>(cur);
      carry = cur >> 8;
    }
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
  }
  /* Every single-byte flip inside the signature must be rejected. */
  for (size_t i = 0; i < FS_ED25519_SIGNATURE_SIZE; ++i) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    bad[FS_PROFILE_CANONICAL_SIZE + i] ^= 0xFFu;
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    if (fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) == FS_OK) {
      std::fprintf(stderr, "sig byte %zu flip accepted\n", i);
      return false;
    }
  }
  /* Identity / small-order public key and R must be rejected. */
  {
    uint8_t ident[32] = {0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                         0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                         0x00, 0x00};
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(f.env, sizeof(f.env), ident, 7u, kAllDevs, &o, &r) != FS_OK);
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    std::memcpy(bad + FS_PROFILE_CANONICAL_SIZE, ident, 32);
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
    /* Direct verify with identity key / R. */
    CHECK(fs_ed25519_verify(f.env + FS_PROFILE_CANONICAL_SIZE, f.env,
                            FS_PROFILE_CANONICAL_SIZE, ident) == 0);
  }
  /* Wrong key, wrong key id, unsigned fallback, algorithm confusion. */
  CHECK(expect_reject(f.env, sizeof(f.env), f.other_pub, 7u, kAllDevs,
                      FS_PROFILE_FALLBACK_BAD_SIGNATURE));
  CHECK(expect_reject(f.env, sizeof(f.env), f.pub, 9u, kAllDevs, FS_PROFILE_FALLBACK_WRONG_KEY));
  {
    /* Zero key id confusion: envelope keyed 7 vs expected 0. */
    CHECK(expect_reject(f.env, sizeof(f.env), f.pub, 0u, kAllDevs, FS_PROFILE_FALLBACK_WRONG_KEY));
    /* Unsigned: valid canonical alone without a signature is not an envelope. */
    CHECK(expect_reject(f.env, FS_PROFILE_CANONICAL_SIZE, f.pub, 7u, kAllDevs,
                        FS_PROFILE_FALLBACK_CORRUPT));
  }
  return true;
}

bool test_unknown_and_corrupt_fields(const Fixture& f) {
  /* Reserved-word and reserved-tail writes: corrupt, never accepted. */
  for (size_t i = 44; i < 48; ++i) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    bad[i] = 0x01u;
    CHECK(expect_reject(bad, sizeof(bad), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  }
  for (size_t i = 80; i < FS_PROFILE_CANONICAL_SIZE; ++i) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    bad[i] = 0xFFu;
    CHECK(expect_reject(bad, sizeof(bad), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  }
  /* Out-of-range data-only fields (each, re-signed envelope impossible to mint). */
  for (int c = 0; c < 8; ++c) {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    switch (c) {
      case 0: bad[20] = 0u; bad[21] = 0u; bad[22] = 0u; bad[23] = 0u; break; /* io_threads 0 */
      case 1: bad[16] = 65u; break;                                            /* slot_count 65 */
      case 2: bad[40] = 1u; break;                                             /* flags 1 */
      case 3: bad[12] = 99u; break;                                            /* target_dev 99 */
      case 4: bad[4] = 0u; break;                                              /* version 0 */
      case 5: bad[4] = 2u; break;                                              /* version 2 */
      case 6: bad[24] = 0u; bad[25] = 0u; bad[26] = 0u; bad[27] = 0u;
              bad[28] = 0u; bad[29] = 0u; bad[30] = 0u; bad[31] = 0u; break; /* budget 0 */
      default: bad[48] = 0x01u; break;                                         /* name ctrl byte */
    }
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    CHECK(fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) != FS_OK);
  }
  /* Unterminated 32-byte name blob (no NUL): corrupt even if printable. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    for (size_t i = 0; i < FS_PROFILE_NAME_SIZE; ++i) bad[48 + i] = 'A';
    CHECK(expect_reject(bad, sizeof(bad), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
  }
  /* Bad magic + version gate ordering. */
  {
    uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
    std::memcpy(bad, f.env, sizeof(bad));
    bad[0] ^= 0xFFu;
    CHECK(expect_reject(bad, sizeof(bad), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_CORRUPT));
    std::memcpy(bad, f.env, sizeof(bad));
    bad[4] = 42u;
    CHECK(expect_reject(bad, sizeof(bad), f.pub, 7u, kAllDevs, FS_PROFILE_FALLBACK_BAD_VERSION));
  }
  /* Missing accelerator mask variants. */
  CHECK(expect_reject(f.env, sizeof(f.env), f.pub, 7u, (1u << FS_DEV_CPU_NEON),
                      FS_PROFILE_FALLBACK_NO_ACCELERATOR));
  CHECK(expect_reject(f.env, sizeof(f.env), f.pub, 7u, 0u, FS_PROFILE_FALLBACK_NO_ACCELERATOR));
  return true;
}

bool test_payload_bitflips(const Fixture& f) {
  /* Flip each canonical byte (XOR 0x01 and 0xFF patterns): never accept. */
  const uint8_t masks[2] = {0x01u, 0xFFu};
  for (size_t i = 0; i < FS_PROFILE_CANONICAL_SIZE; ++i) {
    for (int m = 0; m < 2; ++m) {
      uint8_t bad[FS_PROFILE_ENVELOPE_SIZE];
      std::memcpy(bad, f.env, sizeof(bad));
      bad[i] = static_cast<uint8_t>(bad[i] ^ masks[m]);
      fs_runtime_profile_t o;
      fs_profile_result_t r;
      if (fs_profile_verify_envelope(bad, sizeof(bad), f.pub, 7u, kAllDevs, &o, &r) == FS_OK) {
        std::fprintf(stderr, "payload byte %zu mask %02x accepted\n", i, masks[m]);
        return false;
      }
    }
  }
  return true;
}

bool test_fuzz_deterministic(const Fixture& f) {
  uint32_t state = 0x12345678u;
  for (int iter = 0; iter < 5000; ++iter) {
    const size_t n = lcg(&state) % 600u;
    std::vector<uint8_t> buf(n);
    /* Mix of pure random and valid-prefix mutations. */
    if (n >= 4u && (lcg(&state) & 1u)) {
      std::memcpy(buf.data(), f.env, n < sizeof(f.env) ? n : sizeof(f.env));
      for (size_t i = 0; i < n; ++i) {
        if ((lcg(&state) & 7u) == 0u) buf[i] = static_cast<uint8_t>(lcg(&state));
      }
    } else {
      for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint8_t>(lcg(&state));
    }
    fs_runtime_profile_t o;
    fs_profile_result_t r;
    const fs_status_t rc = fs_profile_verify_envelope(
        n ? buf.data() : nullptr, n, f.pub, 7u, kAllDevs, &o, &r);
    if (rc == FS_OK) {
      /* Random input accepted: compare against the minted envelope. */
      if (n != sizeof(f.env) || std::memcmp(buf.data(), f.env, sizeof(f.env)) != 0) {
        std::fprintf(stderr, "fuzz iter %d accepted random input len %zu\n", iter, n);
        return false;
      }
    } else {
      /* Rejection must always leave a usable default profile. */
      const fs_runtime_profile_t dflt = fs_profile_default();
      if (o.target_dev != dflt.target_dev || o.slot_count != dflt.slot_count) return false;
      fs_runtime_profile_t o2;
      fs_profile_result_t r2;
      CHECK(fs_profile_load_or_default(n ? buf.data() : nullptr, n, f.pub, 7u, kAllDevs, &o2,
                                       &r2) == FS_OK);
      if (o2.target_dev != dflt.target_dev) return false;
    }
    /* Direct ed25519 verify on random sig/msg/key: must never crash/accept. */
    uint8_t sig[64];
    for (int i = 0; i < 64; ++i) sig[i] = static_cast<uint8_t>(lcg(&state));
    uint8_t msg[64];
    for (int i = 0; i < 64; ++i) msg[i] = static_cast<uint8_t>(lcg(&state));
    if (fs_ed25519_verify(sig, msg, sizeof(msg), f.pub) == 1) {
      std::fprintf(stderr, "fuzz iter %d random verify accepted\n", iter);
      return false;
    }
    /* Random canonical parse: never crash, never accept garbage semantics. */
    uint8_t canon[FS_PROFILE_CANONICAL_SIZE];
    for (size_t i = 0; i < sizeof(canon); ++i) canon[i] = static_cast<uint8_t>(lcg(&state));
    fs_runtime_profile_t p;
    (void)fs_profile_parse(canon, &p);
  }
  return true;
}

bool test_slice_and_config_hardening() {
  /* Negative / overflowing offsets and zero lengths are rejected. */
  fs_android_slice_t slice;
  std::memset(&slice, 0, sizeof(slice));
  slice.fd = -1;
  fs_android_session_t* s = nullptr;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_INVALID_ARG);
  const int devnull = open("/dev/null", O_RDONLY);
  CHECK(devnull >= 0);
  slice.fd = devnull;
  slice.length = 0;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_INVALID_ARG);
  slice.offset = ~0ull;
  slice.length = 4096u;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_OVERFLOW);
  slice.offset = 0;
  slice.length = ~0ull;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_OVERFLOW);
  close(devnull);
  /* Oversized / undersized configs and thread counts. */
  fs_android_config_t cfg = fs_android_config_default();
  cfg.byte_budget = 1ull << 40;
  int fd = open("/dev/null", O_RDONLY);
  if (fd >= 0) {
    slice.fd = fd;
    slice.offset = 0;
    slice.length = 4096u;
    slice.take_ownership = 0;
    CHECK(fs_android_session_open(&slice, &cfg, &s) == FS_ERR_INVALID_ARG);
    close(fd);
  }
  return true;
}

bool test_checkpoint_boundary() {
  /* NULL session / checkpoint guards: rejected, no crash. */
  fs_android_checkpoint_t ckpt;
  std::memset(&ckpt, 0, sizeof(ckpt));
  ckpt.struct_size = static_cast<uint32_t>(sizeof(ckpt));
  ckpt.abi_major = FS_ANDROID_SDK_ABI_MAJOR;
  ckpt.resident_count = FS_ANDROID_CHECKPOINT_MAX_RESIDENT + 1u;
  CHECK(fs_android_session_resume(nullptr, &ckpt) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_resume(nullptr, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_checkpoint(nullptr, 0u, &ckpt) == FS_ERR_INVALID_ARG);
  /* Oversized budget through config-from-profile is clamped to the default. */
  fs_runtime_profile_t evil = fs_profile_default();
  evil.byte_budget = 1ull << 40;
  const fs_android_config_t cfg = fs_android_config_from_profile(&evil);
  CHECK(cfg.byte_budget == fs_android_config_default().byte_budget);
  return true;
}

} /* namespace */

int main() {
  Fixture f;
  if (!make_fixture(f)) {
    std::fprintf(stderr, "FAIL fixture\n");
    return 1;
  }
  struct Case { const char* name; bool (*fn)(const Fixture&); };
  const Case cases[] = {
      {"envelope_lengths", test_envelope_lengths},
      {"sig_malleability", test_sig_malleability},
      {"unknown_and_corrupt", test_unknown_and_corrupt_fields},
      {"payload_bitflips", test_payload_bitflips},
      {"fuzz_deterministic", test_fuzz_deterministic},
  };
  int failures = 0;
  for (const Case& c : cases) {
    if (!c.fn(f)) {
      std::fprintf(stderr, "FAIL case %s\n", c.name);
      ++failures;
    } else {
      std::printf("[PASS] %s\n", c.name);
    }
  }
  if (!test_slice_and_config_hardening()) {
    std::fprintf(stderr, "FAIL case slice_and_config_hardening\n");
    ++failures;
  } else {
    std::printf("[PASS] slice_and_config_hardening\n");
  }
  if (!test_checkpoint_boundary()) {
    std::fprintf(stderr, "FAIL case checkpoint_boundary\n");
    ++failures;
  } else {
    std::printf("[PASS] checkpoint_boundary\n");
  }
  if (failures) {
    std::fprintf(stderr, "FAIL: %d adversarial case(s)\n", failures);
    return 1;
  }
  std::printf("[PASS] test_adversarial: fail-closed on all attack vectors.\n");
  return 0;
}
