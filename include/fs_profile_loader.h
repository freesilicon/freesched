/*
 * fs_profile_loader - Optional signed data-only runtime profile loader
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI header (zero external dependencies).
 *
 * A profile is a versioned, data-only binary envelope (tunable scalars
 * only: no code, no offsets into executable memory, no vendor secrets)
 * carrying an Ed25519 signature over its canonical serialization. The
 * verifier is a clean-room, self-contained Ed25519 (RFC 8032) +
 * SHA-512 (FIPS 180-4) implementation with zero external crypto
 * dependencies, so a shared library built from this tree keeps no
 * vendor DT_NEEDED entries.
 *
 * Failure contract: a missing file, a missing accelerator, an invalid
 * signature, a corrupted payload, an unknown version, or a rejected
 * profile ALWAYS falls back cleanly to the tested CPU/default profile
 * and NEVER fails library load. fs_profile_load_or_default() therefore
 * always returns FS_OK with a usable profile; the strict entry points
 * report the precise rejection reason for callers that want it.
 */
#ifndef FS_PROFILE_LOADER_H_
#define FS_PROFILE_LOADER_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FS_PROFILE_MAGIC        0x4C505346u /* "FSPL" little-endian */
#define FS_PROFILE_VERSION      1u
#define FS_PROFILE_MAX_VERSION  1u
#define FS_ED25519_PUBLIC_KEY_SIZE  32u
#define FS_ED25519_SECRET_SEED_SIZE 32u
#define FS_ED25519_SIGNATURE_SIZE   64u
#define FS_PROFILE_NAME_SIZE        32u
/* Canonical signed bytes: fixed-size little-endian record (see .cpp). */
#define FS_PROFILE_CANONICAL_SIZE   96u
/* On-disk envelope: canonical bytes followed by the 64-byte signature. */
#define FS_PROFILE_ENVELOPE_SIZE    (FS_PROFILE_CANONICAL_SIZE + FS_ED25519_SIGNATURE_SIZE)

/* Why a profile was accepted or fell back to CPU/default. */
typedef enum fs_profile_result {
  FS_PROFILE_ACCEPTED        = 0, /* Signature valid; tunables applied */
  FS_PROFILE_FALLBACK_MISSING = 1, /* No profile bytes supplied / file absent */
  FS_PROFILE_FALLBACK_BAD_SIGNATURE = 2,
  FS_PROFILE_FALLBACK_CORRUPT = 3, /* Bad magic, truncated, out-of-range fields */
  FS_PROFILE_FALLBACK_BAD_VERSION = 4,
  FS_PROFILE_FALLBACK_NO_ACCELERATOR = 5, /* Target device not available */
  FS_PROFILE_FALLBACK_WRONG_KEY = 6 /* Valid envelope under an untrusted key id */
} fs_profile_result_t;

/* Data-only tunables. Every field is a bounded scalar; clamping a field
 * outside its documented range marks the payload corrupt. */
typedef struct fs_runtime_profile {
  uint32_t struct_size;   /* sizeof(fs_runtime_profile_t) */
  uint32_t version;       /* FS_PROFILE_VERSION */
  uint32_t key_id;        /* Trusted-key identifier the signature must match */
  uint32_t target_dev;    /* fs_dev_t the profile tunes (FS_DEV_CPU_NEON = default) */
  uint32_t slot_count;    /* MoE LFU slots: 1..64 (0 in envelope -> default) */
  uint32_t io_threads;    /* Bounded reader workers: 1..16 */
  uint64_t byte_budget;   /* Reader-pool byte budget: 4096..2 GiB */
  uint32_t miss_tile_max; /* 1..8 */
  uint32_t prefill_m_threshold; /* 1..1024 */
  uint32_t flags;         /* Reserved, must be 0 in version 1 */
  char     name[FS_PROFILE_NAME_SIZE]; /* NUL-terminated ASCII label */
} fs_runtime_profile_t;

/* The tested CPU/default profile used on every fallback path. */
fs_runtime_profile_t fs_profile_default(void);

const char* fs_profile_result_name(fs_profile_result_t result);

/*
 * Serializes `profile` into its canonical signed form (exactly
 * FS_PROFILE_CANONICAL_SIZE bytes, little-endian, no padding).
 * Returns FS_ERR_INVALID_ARG for out-of-range fields.
 */
fs_status_t fs_profile_serialize(const fs_runtime_profile_t* profile,
                                 uint8_t out_canonical[FS_PROFILE_CANONICAL_SIZE]);

/* Parses canonical bytes; range-checks every field (data-only gate). */
fs_status_t fs_profile_parse(const uint8_t canonical[FS_PROFILE_CANONICAL_SIZE],
                             fs_runtime_profile_t* out_profile);

/*
 * Verifies an envelope (canonical || signature) against a trusted
 * Ed25519 public key and an available-device mask ((1u << fs_dev_t)
 * bits). On FS_OK, *out_profile holds the signed tunables and
 * *out_result is FS_PROFILE_ACCEPTED. On any rejection the return is a
 * negative fs_status_t, *out_result names the reason, and *out_profile
 * is the CPU/default profile (when non-NULL).
 */
fs_status_t fs_profile_verify_envelope(const uint8_t* envelope,
                                       size_t envelope_len,
                                       const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE],
                                       uint32_t expected_key_id,
                                       uint32_t available_dev_mask,
                                       fs_runtime_profile_t* out_profile,
                                       fs_profile_result_t* out_result);

/*
 * Fallback-safe loader: NEVER fails. Any missing/invalid/rejected
 * envelope yields the CPU/default profile with *out_result naming the
 * fallback reason. Library initialization must use this entry point.
 */
fs_status_t fs_profile_load_or_default(const uint8_t* envelope,
                                       size_t envelope_len,
                                       const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE],
                                       uint32_t expected_key_id,
                                       uint32_t available_dev_mask,
                                       fs_runtime_profile_t* out_profile,
                                       fs_profile_result_t* out_result);

/* Standalone clean-room Ed25519 verification (RFC 8032). Returns 1/0. */
int fs_ed25519_verify(const uint8_t signature[FS_ED25519_SIGNATURE_SIZE],
                      const uint8_t* message,
                      size_t message_len,
                      const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE]);

/*
 * Test-only synthetic signing helpers. They exist so host unit tests can
 * mint synthetic keypairs/profiles; they are not profile-generation
 * tooling for production secrets and ship no embedded keys.
 */
fs_status_t fs_ed25519_keypair_from_seed_for_test(
    const uint8_t seed[FS_ED25519_SECRET_SEED_SIZE],
    uint8_t out_public_key[FS_ED25519_PUBLIC_KEY_SIZE]);
fs_status_t fs_profile_sign_for_test(
    const fs_runtime_profile_t* profile,
    const uint8_t seed[FS_ED25519_SECRET_SEED_SIZE],
    uint8_t out_envelope[FS_PROFILE_ENVELOPE_SIZE]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_PROFILE_LOADER_H_ */
