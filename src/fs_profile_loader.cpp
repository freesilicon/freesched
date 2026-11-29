/*
 * Signed data-only runtime profile loader + clean-room Ed25519.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Self-contained SHA-512 (FIPS 180-4) and Ed25519 (RFC 8032)
 * verification/signing-for-test with zero external dependencies.
 * Field arithmetic is modulo p = 2^255 - 19 over eight 32-bit limbs;
 * curve constants (d, sqrt(-1), base point) are derived arithmetically
 * at runtime instead of embedding magic tables.
 */
#include "fs_profile_loader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

/* ============================ SHA-512 ============================ */

const uint64_t kSha512K[80] = {
  0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
  0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
  0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
  0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
  0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
  0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
  0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
  0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
  0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
  0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
  0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
  0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
  0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
  0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
  0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
  0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
  0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
  0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
  0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
  0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};

uint64_t rotr64(uint64_t x, unsigned n) { return (x >> n) | (x << (64u - n)); }

struct Sha512 {
  uint64_t h[8];
  uint8_t buf[128];
  size_t buf_len;
  uint64_t total_len;
};

void sha512_block(Sha512* s, const uint8_t* p) {
  uint64_t w[80];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint64_t>(p[i * 8]) << 56) | (static_cast<uint64_t>(p[i * 8 + 1]) << 48) |
           (static_cast<uint64_t>(p[i * 8 + 2]) << 40) | (static_cast<uint64_t>(p[i * 8 + 3]) << 32) |
           (static_cast<uint64_t>(p[i * 8 + 4]) << 24) | (static_cast<uint64_t>(p[i * 8 + 5]) << 16) |
           (static_cast<uint64_t>(p[i * 8 + 6]) << 8) | static_cast<uint64_t>(p[i * 8 + 7]);
  }
  for (int i = 16; i < 80; ++i) {
    const uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
    const uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint64_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
  uint64_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
  for (int i = 0; i < 80; ++i) {
    const uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
    const uint64_t ch = (e & f) ^ ((~e) & g);
    const uint64_t t1 = h + S1 + ch + kSha512K[i] + w[i];
    const uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
    const uint64_t mj = (a & b) ^ (a & c) ^ (b & c);
    const uint64_t t2 = S0 + mj;
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
  s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

void sha512_init(Sha512* s) {
  s->h[0] = 0x6a09e667f3bcc908ULL; s->h[1] = 0xbb67ae8584caa73bULL;
  s->h[2] = 0x3c6ef372fe94f82bULL; s->h[3] = 0xa54ff53a5f1d36f1ULL;
  s->h[4] = 0x510e527fade682d1ULL; s->h[5] = 0x9b05688c2b3e6c1fULL;
  s->h[6] = 0x1f83d9abfb41bd6bULL; s->h[7] = 0x5be0cd19137e2179ULL;
  s->buf_len = 0;
  s->total_len = 0;
}

void sha512_update(Sha512* s, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  s->total_len += len;
  while (len > 0) {
    const size_t take = (128u - s->buf_len < len) ? (128u - s->buf_len) : len;
    std::memcpy(s->buf + s->buf_len, p, take);
    s->buf_len += take;
    p += take;
    len -= take;
    if (s->buf_len == 128u) {
      sha512_block(s, s->buf);
      s->buf_len = 0;
    }
  }
}

void sha512_final(Sha512* s, uint8_t out[64]) {
  const uint64_t bitlen = s->total_len * 8u;
  s->buf[s->buf_len++] = 0x80u;
  if (s->buf_len > 112u) {
    while (s->buf_len < 128u) s->buf[s->buf_len++] = 0;
    sha512_block(s, s->buf);
    s->buf_len = 0;
  }
  while (s->buf_len < 112u) s->buf[s->buf_len++] = 0;
  for (int i = 0; i < 8; ++i) s->buf[112 + i] = 0;
  for (int i = 0; i < 8; ++i) s->buf[120 + i] = static_cast<uint8_t>(bitlen >> (56 - 8 * i));
  sha512_block(s, s->buf);
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) out[i * 8 + j] = static_cast<uint8_t>(s->h[i] >> (56 - 8 * j));
  }
}

void sha512(const void* a, size_t alen, const void* b, size_t blen,
            const void* c, size_t clen, uint8_t out[64]) {
  Sha512 s;
  sha512_init(&s);
  if (a) sha512_update(&s, a, alen);
  if (b) sha512_update(&s, b, blen);
  if (c) sha512_update(&s, c, clen);
  sha512_final(&s, out);
}

/* ================= Field arithmetic mod 2^255-19 ================= */
/* Limbs are little-endian base 2^32; values always fully reduced < p. */

struct Fe { uint32_t v[8]; };

const uint32_t kP[8] = {0xFFFFFFEDu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu};

int big_cmp(const uint32_t* a, const uint32_t* b, int n) {
  for (int i = n - 1; i >= 0; --i) {
    if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
  }
  return 0;
}

/* a -= b (n limbs), assumes a >= b. */
void big_sub(uint32_t* a, const uint32_t* b, int n) {
  uint64_t borrow = 0;
  for (int i = 0; i < n; ++i) {
    const uint64_t cur = static_cast<uint64_t>(a[i]) - b[i] - borrow;
    a[i] = static_cast<uint32_t>(cur);
    borrow = (cur >> 63) & 1u;
  }
}

void fe_zero(Fe* r) { std::memset(r->v, 0, sizeof(r->v)); }
void fe_one(Fe* r) { fe_zero(r); r->v[0] = 1; }
bool fe_is_zero(const Fe* a) {
  uint32_t acc = 0;
  for (int i = 0; i < 8; ++i) acc |= a->v[i];
  return acc == 0;
}
bool fe_equal(const Fe* a, const Fe* b) { return big_cmp(a->v, b->v, 8) == 0; }

void fe_reduce_wide(uint32_t t[16], Fe* r) {
  /* Fold 512-bit t modulo p using 2^255 == 19 (mod p), twice. */
  for (int fold = 0; fold < 2; ++fold) {
    uint32_t hi[9];
    /* hi = t >> 255 (up to 257 bits in fold 0) */
    for (int i = 0; i < 8; ++i) {
      const uint32_t lo_part = (i + 7 < 16) ? (t[i + 7] >> 31) : 0u;
      const uint32_t hi_part = (i + 8 < 16) ? (t[i + 8] << 1) : 0u;
      hi[i] = lo_part | hi_part;
    }
    hi[8] = 0;
    uint32_t lo[8];
    std::memcpy(lo, t, sizeof(lo));
    lo[7] &= 0x7FFFFFFFu;
    /* r = lo + 19*hi into t[0..8], zero the rest. */
    uint64_t carry = 0;
    for (int i = 0; i < 9; ++i) {
      const uint64_t cur = carry + (i < 8 ? lo[i] : 0u) + 19ull * hi[i];
      t[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
    for (int i = 9; i < 16; ++i) t[i] = 0;
    t[9] = static_cast<uint32_t>(carry);
  }
  /* Normalize carry beyond 255 bits once more by the same fold result:
   * after two folds the value is < 2^256; fold the top bit if present. */
  if (t[8] != 0 || (t[7] & 0x80000000u) != 0) {
    const uint64_t hi = (static_cast<uint64_t>(t[8]) << 1) | (t[7] >> 31);
    t[7] &= 0x7FFFFFFFu;
    t[8] = 0;
    uint64_t carry = 19ull * hi;
    for (int i = 0; i < 8 && carry; ++i) {
      const uint64_t cur = static_cast<uint64_t>(t[i]) + carry;
      t[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
  }
  std::memcpy(r->v, t, sizeof(r->v));
  while (big_cmp(r->v, kP, 8) >= 0) big_sub(r->v, kP, 8);
}

void fe_add(const Fe* a, const Fe* b, Fe* r) {
  uint32_t t[16] = {0};
  uint64_t carry = 0;
  for (int i = 0; i < 8; ++i) {
    const uint64_t cur = static_cast<uint64_t>(a->v[i]) + b->v[i] + carry;
    t[i] = static_cast<uint32_t>(cur);
    carry = cur >> 32;
  }
  t[8] = static_cast<uint32_t>(carry);
  fe_reduce_wide(t, r);
}

void fe_sub(const Fe* a, const Fe* b, Fe* r) {
  Fe bb = *b;
  if (big_cmp(a->v, b->v, 8) >= 0) {
    *r = *a;
    big_sub(r->v, bb.v, 8);
  } else {
    /* r = a + p - b */
    uint32_t t[8];
    uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
      const uint64_t cur = static_cast<uint64_t>(a->v[i]) + kP[i] + carry;
      t[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
    std::memcpy(r->v, t, sizeof(t));
    big_sub(r->v, bb.v, 8);
  }
}

void fe_neg(const Fe* a, Fe* r) {
  if (fe_is_zero(a)) { fe_zero(r); return; }
  std::memcpy(r->v, kP, sizeof(r->v));
  big_sub(r->v, a->v, 8);
}

void fe_mul(const Fe* a, const Fe* b, Fe* r) {
  uint32_t t[16] = {0};
  for (int i = 0; i < 8; ++i) {
    __uint128_t carry = 0;
    for (int j = 0; j < 8; ++j) {
      const __uint128_t cur = static_cast<__uint128_t>(t[i + j]) +
                              static_cast<__uint128_t>(a->v[i]) * b->v[j] + carry;
      t[i + j] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
    t[i + 8] = static_cast<uint32_t>(carry);
  }
  fe_reduce_wide(t, r);
}

void fe_small(uint32_t x, Fe* r) { fe_zero(r); r->v[0] = x; }

/* r = a^e where e is 8 limbs little-endian (public exponent, no secrecy need). */
void fe_pow(const Fe* a, const uint32_t* e, Fe* r) {
  fe_one(r);
  for (int bit = 255; bit >= 0; --bit) {
    Fe sq;
    fe_mul(r, r, &sq);
    *r = sq;
    if ((e[bit / 32] >> (bit % 32)) & 1u) {
      Fe m;
      fe_mul(r, a, &m);
      *r = m;
    }
  }
}

void fe_inv(const Fe* a, Fe* r) {
  /* p - 2 */
  uint32_t e[8];
  std::memcpy(e, kP, sizeof(e));
  e[0] -= 2u;
  fe_pow(a, e, r);
}

void fe_from_bytes(const uint8_t in[32], Fe* r) {
  for (int i = 0; i < 8; ++i) {
    r->v[i] = static_cast<uint32_t>(in[i * 4]) |
              (static_cast<uint32_t>(in[i * 4 + 1]) << 8) |
              (static_cast<uint32_t>(in[i * 4 + 2]) << 16) |
              (static_cast<uint32_t>(in[i * 4 + 3]) << 24);
  }
  r->v[7] &= 0x7FFFFFFFu;
  while (big_cmp(r->v, kP, 8) >= 0) big_sub(r->v, kP, 8);
}

void fe_to_bytes(const Fe* a, uint8_t out[32]) {
  for (int i = 0; i < 8; ++i) {
    out[i * 4] = static_cast<uint8_t>(a->v[i]);
    out[i * 4 + 1] = static_cast<uint8_t>(a->v[i] >> 8);
    out[i * 4 + 2] = static_cast<uint8_t>(a->v[i] >> 16);
    out[i * 4 + 3] = static_cast<uint8_t>(a->v[i] >> 24);
  }
}

/* Curve constants derived arithmetically. */
void curve_d(Fe* d) {
  /* d = -121665 / 121666 mod p */
  Fe num, den, inv;
  fe_small(121665u, &num);
  fe_small(121666u, &den);
  fe_inv(&den, &inv);
  Fe prod;
  fe_mul(&num, &inv, &prod);
  fe_neg(&prod, d);
}

void curve_i(Fe* out) {
  /* I = 2^((p-1)/4), a square root of -1. */
  uint32_t e[8];
  std::memcpy(e, kP, sizeof(e));
  e[0] -= 1u; /* p-1 */
  /* divide by 4: shift right by 2 */
  for (int i = 0; i < 8; ++i) {
    const uint32_t hi = (i + 1 < 8) ? (e[i + 1] << 30) : 0u;
    e[i] = (e[i] >> 2) | hi;
  }
  Fe two;
  fe_small(2u, &two);
  fe_pow(&two, e, out);
}

/* x = sqrt((y^2-1)/(d*y^2+1)) with sign bit; returns false if no root. */
bool xrecover(const Fe* y, int sign, Fe* out_x) {
  Fe d, yy, num, den, den_inv, xx;
  curve_d(&d);
  fe_mul(y, y, &yy);
  Fe one;
  fe_one(&one);
  fe_sub(&yy, &one, &num);
  fe_mul(&d, &yy, &den);
  Fe den2;
  fe_add(&den, &one, &den2);
  if (fe_is_zero(&den2)) return false;
  fe_inv(&den2, &den_inv);
  fe_mul(&num, &den_inv, &xx);
  /* x = xx^((p+3)/8) */
  uint32_t e[8];
  std::memcpy(e, kP, sizeof(e));
  e[0] += 3u; /* p+3 (no overflow: low limb 0xFFFFFFED+3 wraps) */
  /* Handle wrap of low limb properly: recompute p+3 with carry. */
  std::memcpy(e, kP, sizeof(e));
  {
    uint64_t carry = 3;
    for (int i = 0; i < 8; ++i) {
      const uint64_t cur = static_cast<uint64_t>(e[i]) + carry;
      e[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
  }
  for (int i = 0; i < 8; ++i) {
    const uint32_t hi = (i + 1 < 8) ? (e[i + 1] << 29) : 0u;
    e[i] = (e[i] >> 3) | hi;
  }
  Fe x;
  fe_pow(&xx, e, &x);
  Fe check;
  fe_mul(&x, &x, &check);
  if (!fe_equal(&check, &xx)) {
    Fe i_const, nx;
    curve_i(&i_const);
    fe_mul(&x, &i_const, &nx);
    x = nx;
    fe_mul(&x, &x, &check);
    if (!fe_equal(&check, &xx)) return false;
  }
  if ((x.v[0] & 1u) != static_cast<uint32_t>(sign)) {
    Fe nx;
    fe_neg(&x, &nx);
    x = nx;
  }
  *out_x = x;
  return true;
}

/* Extended twisted-Edwards point (a = -1). */
struct Pt { Fe x, y, z, t; };

void pt_identity(Pt* p) {
  fe_zero(&p->x);
  fe_one(&p->y);
  fe_one(&p->z);
  fe_zero(&p->t);
}

void pt_add(const Pt* a, const Pt* b, Pt* r) {
  Fe d, A, B, C, D, E, F, G, H, tmp, tmp2;
  curve_d(&d);
  Fe ymx1, ymx2, ypx1, ypx2;
  fe_sub(&a->y, &a->x, &ymx1);
  fe_sub(&b->y, &b->x, &ymx2);
  fe_mul(&ymx1, &ymx2, &A);
  fe_add(&a->y, &a->x, &ypx1);
  fe_add(&b->y, &b->x, &ypx2);
  fe_mul(&ypx1, &ypx2, &B);
  fe_mul(&a->t, &b->t, &tmp);
  fe_mul(&tmp, &d, &tmp2);
  fe_add(&tmp2, &tmp2, &C); /* 2*d*T1*T2 */
  fe_mul(&a->z, &b->z, &tmp);
  fe_add(&tmp, &tmp, &D); /* 2*Z1*Z2 */
  fe_sub(&B, &A, &E);
  fe_sub(&D, &C, &F);
  fe_add(&D, &C, &G);
  fe_add(&B, &A, &H);
  fe_mul(&E, &F, &r->x);
  fe_mul(&G, &H, &r->y);
  fe_mul(&E, &H, &r->t);
  fe_mul(&F, &G, &r->z);
}

void pt_scalarmult(const Pt* p, const uint8_t scalar[32], Pt* r) {
  pt_identity(r);
  Pt cur = *p;
  for (int byte = 0; byte < 32; ++byte) {
    for (int bit = 0; bit < 8; ++bit) {
      if ((scalar[byte] >> bit) & 1u) {
        Pt nr;
        pt_add(r, &cur, &nr);
        *r = nr;
      }
      Pt dbl;
      pt_add(&cur, &cur, &dbl);
      cur = dbl;
    }
  }
}

bool pt_decode(const uint8_t in[32], Pt* p) {
  const int sign = (in[31] >> 7) & 1u;
  Fe y;
  fe_from_bytes(in, &y);
  Fe x;
  if (!xrecover(&y, sign, &x)) return false;
  p->x = x;
  p->y = y;
  fe_one(&p->z);
  fe_mul(&x, &y, &p->t);
  return true;
}

void pt_encode(const Pt* p, uint8_t out[32]) {
  Fe zi, ax, ay;
  fe_inv(&p->z, &zi);
  fe_mul(&p->x, &zi, &ax);
  fe_mul(&p->y, &zi, &ay);
  fe_to_bytes(&ay, out);
  out[31] |= static_cast<uint8_t>((ax.v[0] & 1u) << 7);
}

/* Identity in extended coords: x == 0 and y == z (affine (0,1)). */
bool pt_is_identity(const Pt* p) {
  return fe_is_zero(&p->x) && fe_equal(&p->y, &p->z);
}

/* Small-order points (order dividing 8) are never valid Ed25519 keys/R.
 * Reject if 8P == identity: covers identity and order-2/4/8 torsion that
 * would otherwise let an attacker forge without the secret key. */
bool pt_is_small_order(const Pt* p) {
  Pt p2, p4, p8;
  pt_add(p, p, &p2);
  pt_add(&p2, &p2, &p4);
  pt_add(&p4, &p4, &p8);
  return pt_is_identity(&p8);
}

void base_point(Pt* p) {
  /* By = 4/5, Bx = xrecover(By) with even x. */
  Fe four, five, inv5, by;
  fe_small(4u, &four);
  fe_small(5u, &five);
  fe_inv(&five, &inv5);
  fe_mul(&four, &inv5, &by);
  Fe bx;
  xrecover(&by, 0, &bx);
  p->x = bx;
  p->y = by;
  fe_one(&p->z);
  fe_mul(&bx, &by, &p->t);
}

/* Group order L, little-endian limbs. */
const uint32_t kL[8] = {0x5CF5D3EDu, 0x5812631Au, 0xA2F79CD6u, 0x14DEF9DEu,
                        0u, 0u, 0u, 0x10000000u};

/* Reduce a 64-byte little-endian integer modulo L (bitwise, simple). */
void mod_l_reduce(const uint8_t in[64], uint8_t out[32]) {
  /* rem as 9 limbs to hold shifted value before subtraction. */
  uint32_t rem[9] = {0};
  for (int bit = 511; bit >= 0; --bit) {
    /* rem <<= 1 */
    uint32_t carry = 0;
    for (int i = 0; i < 9; ++i) {
      const uint32_t nc = rem[i] >> 31;
      rem[i] = (rem[i] << 1) | carry;
      carry = nc;
    }
    rem[0] |= static_cast<uint32_t>((in[bit / 8] >> (bit % 8)) & 1u);
    /* if rem >= L then rem -= L */
    bool ge;
    if (rem[8] != 0) {
      ge = true;
    } else {
      ge = big_cmp(rem, kL, 8) >= 0;
    }
    if (ge) {
      uint32_t ext[9] = {0};
      std::memcpy(ext, kL, sizeof(kL));
      big_sub(rem, ext, 9);
    }
  }
  for (int i = 0; i < 8; ++i) {
    out[i * 4] = static_cast<uint8_t>(rem[i]);
    out[i * 4 + 1] = static_cast<uint8_t>(rem[i] >> 8);
    out[i * 4 + 2] = static_cast<uint8_t>(rem[i] >> 16);
    out[i * 4 + 3] = static_cast<uint8_t>(rem[i] >> 24);
  }
}

bool scalar_lt_l(const uint8_t s[32]) {
  uint32_t v[8];
  for (int i = 0; i < 8; ++i) {
    v[i] = static_cast<uint32_t>(s[i * 4]) | (static_cast<uint32_t>(s[i * 4 + 1]) << 8) |
           (static_cast<uint32_t>(s[i * 4 + 2]) << 16) |
           (static_cast<uint32_t>(s[i * 4 + 3]) << 24);
  }
  return big_cmp(v, kL, 8) < 0;
}

int ct_equal(const uint8_t* a, const uint8_t* b, size_t n) {
  uint8_t diff = 0;
  for (size_t i = 0; i < n; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  return diff == 0 ? 1 : 0;
}

/* ========================= Canonical form ========================= */

void put_u32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
  p[2] = static_cast<uint8_t>(v >> 16);
  p[3] = static_cast<uint8_t>(v >> 24);
}
void put_u64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
uint32_t get_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t get_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

bool profile_fields_valid(const fs_runtime_profile_t* pr) {
  if (pr->version == 0 || pr->version > FS_PROFILE_MAX_VERSION) return false;
  if (pr->target_dev >= static_cast<uint32_t>(FS_DEV_COUNT)) return false;
  if (pr->slot_count > 64u) return false;
  if (pr->io_threads == 0 || pr->io_threads > 16u) return false;
  if (pr->byte_budget < 4096ull || pr->byte_budget > (2ull << 30)) return false;
  if (pr->miss_tile_max == 0 || pr->miss_tile_max > 8u) return false;
  if (pr->prefill_m_threshold == 0 || pr->prefill_m_threshold > 1024u) return false;
  if (pr->flags != 0u) return false;
  /* Name is a label only: printable ASCII, NUL-terminated within bounds. */
  bool seen_nul = false;
  for (size_t i = 0; i < FS_PROFILE_NAME_SIZE; ++i) {
    const unsigned char ch = static_cast<unsigned char>(pr->name[i]);
    if (ch == 0) { seen_nul = true; break; }
    if (ch < 0x20u || ch > 0x7Eu) return false;
  }
  return seen_nul;
}

} /* namespace */

extern "C" {

fs_runtime_profile_t fs_profile_default(void) {
  fs_runtime_profile_t pr;
  std::memset(&pr, 0, sizeof(pr));
  pr.struct_size = static_cast<uint32_t>(sizeof(pr));
  pr.version = FS_PROFILE_VERSION;
  pr.key_id = 0;
  pr.target_dev = static_cast<uint32_t>(FS_DEV_CPU_NEON);
  pr.slot_count = 24u;
  pr.io_threads = 4u;
  pr.byte_budget = 64ull * 1024ull * 1024ull;
  pr.miss_tile_max = 8u;
  pr.prefill_m_threshold = 32u;
  pr.flags = 0;
  std::memcpy(pr.name, "cpu-default", sizeof("cpu-default"));
  return pr;
}

const char* fs_profile_result_name(fs_profile_result_t result) {
  switch (result) {
    case FS_PROFILE_ACCEPTED: return "accepted";
    case FS_PROFILE_FALLBACK_MISSING: return "fallback_missing";
    case FS_PROFILE_FALLBACK_BAD_SIGNATURE: return "fallback_bad_signature";
    case FS_PROFILE_FALLBACK_CORRUPT: return "fallback_corrupt";
    case FS_PROFILE_FALLBACK_BAD_VERSION: return "fallback_bad_version";
    case FS_PROFILE_FALLBACK_NO_ACCELERATOR: return "fallback_no_accelerator";
    case FS_PROFILE_FALLBACK_WRONG_KEY: return "fallback_wrong_key";
    default: return "unknown";
  }
}

fs_status_t fs_profile_serialize(const fs_runtime_profile_t* profile,
                                 uint8_t out_canonical[FS_PROFILE_CANONICAL_SIZE]) {
  if (!profile || !out_canonical) return FS_ERR_INVALID_ARG;
  if (!profile_fields_valid(profile)) return FS_ERR_INVALID_ARG;
  std::memset(out_canonical, 0, FS_PROFILE_CANONICAL_SIZE);
  put_u32(out_canonical + 0, FS_PROFILE_MAGIC);
  put_u32(out_canonical + 4, profile->version);
  put_u32(out_canonical + 8, profile->key_id);
  put_u32(out_canonical + 12, profile->target_dev);
  put_u32(out_canonical + 16, profile->slot_count);
  put_u32(out_canonical + 20, profile->io_threads);
  put_u64(out_canonical + 24, profile->byte_budget);
  put_u32(out_canonical + 32, profile->miss_tile_max);
  put_u32(out_canonical + 36, profile->prefill_m_threshold);
  put_u32(out_canonical + 40, profile->flags);
  put_u32(out_canonical + 44, 0u); /* reserved */
  std::memcpy(out_canonical + 48, profile->name, FS_PROFILE_NAME_SIZE);
  /* 48 + 32 = 80; remaining 16 bytes are zero reserved tail. */
  return FS_OK;
}

fs_status_t fs_profile_parse(const uint8_t canonical[FS_PROFILE_CANONICAL_SIZE],
                             fs_runtime_profile_t* out_profile) {
  if (!canonical || !out_profile) return FS_ERR_INVALID_ARG;
  if (get_u32(canonical + 0) != FS_PROFILE_MAGIC) return FS_ERR_INVALID_ARG;
  fs_runtime_profile_t pr;
  std::memset(&pr, 0, sizeof(pr));
  pr.struct_size = static_cast<uint32_t>(sizeof(pr));
  pr.version = get_u32(canonical + 4);
  pr.key_id = get_u32(canonical + 8);
  pr.target_dev = get_u32(canonical + 12);
  pr.slot_count = get_u32(canonical + 16);
  pr.io_threads = get_u32(canonical + 20);
  pr.byte_budget = get_u64(canonical + 24);
  pr.miss_tile_max = get_u32(canonical + 32);
  pr.prefill_m_threshold = get_u32(canonical + 36);
  pr.flags = get_u32(canonical + 40);
  if (get_u32(canonical + 44) != 0u) return FS_ERR_INVALID_ARG;
  for (size_t i = 80; i < FS_PROFILE_CANONICAL_SIZE; ++i) {
    if (canonical[i] != 0u) return FS_ERR_INVALID_ARG;
  }
  /* Fail closed on a name with no NUL in the canonical region. The
   * trailing terminator assignment below must not mask a truncated
   * label into acceptance; the encoding must already be terminated. */
  bool canonical_terminated = false;
  for (size_t i = 0; i < FS_PROFILE_NAME_SIZE; ++i) {
    if (canonical[48 + i] == 0u) { canonical_terminated = true; break; }
  }
  if (!canonical_terminated) return FS_ERR_INVALID_ARG;
  std::memcpy(pr.name, canonical + 48, FS_PROFILE_NAME_SIZE);
  pr.name[FS_PROFILE_NAME_SIZE - 1] = '\0';
  if (!profile_fields_valid(&pr)) return FS_ERR_INVALID_ARG;
  *out_profile = pr;
  return FS_OK;
}

int fs_ed25519_verify(const uint8_t signature[FS_ED25519_SIGNATURE_SIZE],
                      const uint8_t* message, size_t message_len,
                      const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE]) {
  if (!signature || !public_key || (!message && message_len != 0)) return 0;
  const uint8_t* r_enc = signature;
  const uint8_t* s_bytes = signature + 32;
  if (!scalar_lt_l(s_bytes)) return 0;
  Pt a_pt, r_pt;
  if (!pt_decode(public_key, &a_pt)) return 0;
  if (!pt_decode(r_enc, &r_pt)) return 0;
  if (pt_is_small_order(&a_pt)) return 0;
  if (pt_is_small_order(&r_pt)) return 0;
  uint8_t hram[64];
  {
    Sha512 hs;
    sha512_init(&hs);
    sha512_update(&hs, r_enc, 32);
    sha512_update(&hs, public_key, 32);
    if (message_len) sha512_update(&hs, message, message_len);
    sha512_final(&hs, hram);
  }
  uint8_t k_red[32];
  mod_l_reduce(hram, k_red);
  Pt base, sb, ka, rhs;
  base_point(&base);
  pt_scalarmult(&base, s_bytes, &sb);
  pt_scalarmult(&a_pt, k_red, &ka);
  pt_add(&r_pt, &ka, &rhs);
  uint8_t lhs_enc[32], rhs_enc[32];
  pt_encode(&sb, lhs_enc);
  pt_encode(&rhs, rhs_enc);
  return ct_equal(lhs_enc, rhs_enc, 32);
}

fs_status_t fs_profile_verify_envelope(const uint8_t* envelope, size_t envelope_len,
                                       const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE],
                                       uint32_t expected_key_id,
                                       uint32_t available_dev_mask,
                                       fs_runtime_profile_t* out_profile,
                                       fs_profile_result_t* out_result) {
  if (out_profile) *out_profile = fs_profile_default();
  if (!envelope || envelope_len == 0) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_MISSING;
    return FS_ERR_NOT_FOUND;
  }
  if (!public_key) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_CORRUPT;
    return FS_ERR_INVALID_ARG;
  }
  if (envelope_len != FS_PROFILE_ENVELOPE_SIZE) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_CORRUPT;
    return FS_ERR_INVALID_ARG;
  }
  if (get_u32(envelope + 0) != FS_PROFILE_MAGIC) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_CORRUPT;
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t version = get_u32(envelope + 4);
  if (version == 0 || version > FS_PROFILE_MAX_VERSION) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_BAD_VERSION;
    return FS_ERR_UNSUPPORTED;
  }
  fs_runtime_profile_t parsed;
  if (fs_profile_parse(envelope, &parsed) != FS_OK) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_CORRUPT;
    return FS_ERR_INVALID_ARG;
  }
  if (parsed.key_id != expected_key_id) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_WRONG_KEY;
    return FS_ERR_OWNERSHIP;
  }
  const uint8_t* sig = envelope + FS_PROFILE_CANONICAL_SIZE;
  if (!fs_ed25519_verify(sig, envelope, FS_PROFILE_CANONICAL_SIZE, public_key)) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_BAD_SIGNATURE;
    return FS_ERR_OWNERSHIP;
  }
  if (parsed.target_dev >= static_cast<uint32_t>(FS_DEV_COUNT) ||
      parsed.target_dev >= 32u ||
      ((available_dev_mask >> parsed.target_dev) & 1u) == 0u) {
    if (out_result) *out_result = FS_PROFILE_FALLBACK_NO_ACCELERATOR;
    return FS_ERR_NO_BACKEND;
  }
  if (out_profile) *out_profile = parsed;
  if (out_result) *out_result = FS_PROFILE_ACCEPTED;
  return FS_OK;
}

fs_status_t fs_profile_load_or_default(const uint8_t* envelope, size_t envelope_len,
                                       const uint8_t public_key[FS_ED25519_PUBLIC_KEY_SIZE],
                                       uint32_t expected_key_id,
                                       uint32_t available_dev_mask,
                                       fs_runtime_profile_t* out_profile,
                                       fs_profile_result_t* out_result) {
  if (!out_profile) return FS_ERR_INVALID_ARG;
  (void)fs_profile_verify_envelope(envelope, envelope_len, public_key, expected_key_id,
                                   available_dev_mask, out_profile, out_result);
  /* Never fail library load: verified profile or CPU/default. */
  return FS_OK;
}

fs_status_t fs_ed25519_keypair_from_seed_for_test(
    const uint8_t seed[FS_ED25519_SECRET_SEED_SIZE],
    uint8_t out_public_key[FS_ED25519_PUBLIC_KEY_SIZE]) {
  if (!seed || !out_public_key) return FS_ERR_INVALID_ARG;
  uint8_t digest[64];
  sha512(seed, 32, nullptr, 0, nullptr, 0, digest);
  digest[0] &= 248u;
  digest[31] &= 63u;
  digest[31] |= 64u;
  Pt base, pub;
  base_point(&base);
  pt_scalarmult(&base, digest, &pub);
  pt_encode(&pub, out_public_key);
  return FS_OK;
}

fs_status_t fs_profile_sign_for_test(const fs_runtime_profile_t* profile,
                                     const uint8_t seed[FS_ED25519_SECRET_SEED_SIZE],
                                     uint8_t out_envelope[FS_PROFILE_ENVELOPE_SIZE]) {
  if (!profile || !seed || !out_envelope) return FS_ERR_INVALID_ARG;
  uint8_t canonical[FS_PROFILE_CANONICAL_SIZE];
  const fs_status_t rc = fs_profile_serialize(profile, canonical);
  if (rc != FS_OK) return rc;
  uint8_t digest[64];
  sha512(seed, 32, nullptr, 0, nullptr, 0, digest);
  digest[0] &= 248u;
  digest[31] &= 63u;
  digest[31] |= 64u;
  uint8_t pubkey[32];
  Pt base, pub;
  base_point(&base);
  pt_scalarmult(&base, digest, &pub);
  pt_encode(&pub, pubkey);
  uint8_t r_hash[64];
  sha512(digest + 32, 32, canonical, FS_PROFILE_CANONICAL_SIZE, nullptr, 0, r_hash);
  uint8_t r_red[32];
  mod_l_reduce(r_hash, r_red);
  Pt r_pt;
  pt_scalarmult(&base, r_red, &r_pt);
  uint8_t r_enc[32];
  pt_encode(&r_pt, r_enc);
  uint8_t hram[64];
  {
    Sha512 hs;
    sha512_init(&hs);
    sha512_update(&hs, r_enc, 32);
    sha512_update(&hs, pubkey, 32);
    sha512_update(&hs, canonical, FS_PROFILE_CANONICAL_SIZE);
    sha512_final(&hs, hram);
  }
  uint8_t k_red[32];
  mod_l_reduce(hram, k_red);
  /* S = (r + k*a) mod L via 64-byte product + sum then mod-L reduce. */
  uint32_t prod[16] = {0};
  {
    uint32_t ka[8], aa[8];
    for (int i = 0; i < 8; ++i) {
      ka[i] = static_cast<uint32_t>(k_red[i * 4]) | (static_cast<uint32_t>(k_red[i * 4 + 1]) << 8) |
              (static_cast<uint32_t>(k_red[i * 4 + 2]) << 16) |
              (static_cast<uint32_t>(k_red[i * 4 + 3]) << 24);
      aa[i] = static_cast<uint32_t>(digest[i * 4]) |
              (static_cast<uint32_t>(digest[i * 4 + 1]) << 8) |
              (static_cast<uint32_t>(digest[i * 4 + 2]) << 16) |
              (static_cast<uint32_t>(digest[i * 4 + 3]) << 24);
    }
    for (int i = 0; i < 8; ++i) {
      __uint128_t carry = 0;
      for (int j = 0; j < 8; ++j) {
        const __uint128_t cur = static_cast<__uint128_t>(prod[i + j]) +
                                static_cast<__uint128_t>(ka[i]) * aa[j] + carry;
        prod[i + j] = static_cast<uint32_t>(cur);
        carry = cur >> 32;
      }
      prod[i + 8] = static_cast<uint32_t>(carry);
    }
    uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
      const uint32_t rv = static_cast<uint32_t>(r_red[i * 4]) |
                          (static_cast<uint32_t>(r_red[i * 4 + 1]) << 8) |
                          (static_cast<uint32_t>(r_red[i * 4 + 2]) << 16) |
                          (static_cast<uint32_t>(r_red[i * 4 + 3]) << 24);
      const uint64_t cur = static_cast<uint64_t>(prod[i]) + rv + carry;
      prod[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
    for (int i = 8; i < 16 && carry; ++i) {
      const uint64_t cur = static_cast<uint64_t>(prod[i]) + carry;
      prod[i] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
  }
  uint8_t prod_bytes[64];
  for (int i = 0; i < 16; ++i) {
    prod_bytes[i * 4] = static_cast<uint8_t>(prod[i]);
    prod_bytes[i * 4 + 1] = static_cast<uint8_t>(prod[i] >> 8);
    prod_bytes[i * 4 + 2] = static_cast<uint8_t>(prod[i] >> 16);
    prod_bytes[i * 4 + 3] = static_cast<uint8_t>(prod[i] >> 24);
  }
  uint8_t s_bytes[32];
  mod_l_reduce(prod_bytes, s_bytes);
  std::memcpy(out_envelope, canonical, FS_PROFILE_CANONICAL_SIZE);
  std::memcpy(out_envelope + FS_PROFILE_CANONICAL_SIZE, r_enc, 32);
  std::memcpy(out_envelope + FS_PROFILE_CANONICAL_SIZE + 32, s_bytes, 32);
  return FS_OK;
}

} /* extern "C" */
