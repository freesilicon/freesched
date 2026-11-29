/*
 * Unit & concurrency tests for Deliverable 1 (Route Replay Meter & fd-native .fspack).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_moe_stream.h"
#include "fs_route_replay.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

std::string temp_path(const char* name) {
  return std::string("/tmp/fs_rr_test_") + name + "_" + std::to_string(getpid());
}

bool pack_test_fspack(const std::string& path, uint32_t n_experts, uint32_t expert_kib) {
  auto fill_cb = [](uint32_t eid, uint32_t, void* dst, size_t len, void*) -> fs_status_t {
    auto* p = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < len; ++i) {
      p[i] = static_cast<uint8_t>((eid * 37u + i * 13u + 7u) & 0xFFu);
    }
    return FS_OK;
  };

  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::snprintf(sub.name, sizeof(sub.name), "expert_blob");
  sub.role      = FS_SUBTENSOR_GATE_UP;
  sub.byte_size = static_cast<uint64_t>(expert_kib) * 1024ULL;

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = 2u;
  spec.num_experts     = n_experts;
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 1u;
  spec.subtensors      = &sub;

  fs_fspack_header_t hdr;
  return fs_fspack_pack_layer(path.c_str(), &spec, fill_cb, nullptr, &hdr) == FS_OK;
}

/* 1. Built-in FIPS 180-4 SHA-256 known vectors */
bool test_sha256_known_vectors() {
  auto hash_str = [](const char* s, size_t len) -> std::string {
    fs_sha256_ctx_t ctx;
    fs_sha256_init(&ctx);
    fs_sha256_update(&ctx, s, len);
    uint8_t dig[FS_SHA256_DIGEST_SIZE];
    char    hex[FS_SHA256_HEX_SIZE];
    fs_sha256_final(&ctx, dig);
    fs_sha256_hex(dig, hex);
    return std::string(hex);
  };

  CHECK(hash_str("", 0u) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(hash_str("abc", 3u) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const char* v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  CHECK(hash_str(v3, std::strlen(v3)) ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

  /* 1,000,000 'a' characters (chunked update test) */
  fs_sha256_ctx_t ctx;
  fs_sha256_init(&ctx);
  std::string chunk(1000u, 'a');
  for (int i = 0; i < 1000; ++i) {
    fs_sha256_update(&ctx, chunk.data(), chunk.size());
  }
  uint8_t dig[FS_SHA256_DIGEST_SIZE];
  char    hex[FS_SHA256_HEX_SIZE];
  fs_sha256_final(&ctx, dig);
  fs_sha256_hex(dig, hex);
  CHECK(std::string(hex) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

  std::printf("[PASS] test_sha256_known_vectors\n");
  return true;
}

/* 2. fd-native fs_fspack_open_fd with non-zero base_offset + strict bounds rejection */
bool test_fspack_open_fd_offset_and_bounds() {
  const std::string raw_path = temp_path("raw.fspack");
  const std::string cnt_path = temp_path("container.bin");
  CHECK(pack_test_fspack(raw_path, 32u, 16u));

  /* Read standalone .fspack bytes */
  int rfd = open(raw_path.c_str(), O_RDONLY | O_CLOEXEC);
  CHECK(rfd >= 0);
  struct stat st;
  CHECK(fstat(rfd, &st) == 0);
  const uint64_t       pack_len = static_cast<uint64_t>(st.st_size);
  std::vector<uint8_t> pack_bytes(static_cast<size_t>(pack_len));
  CHECK(pread(rfd, pack_bytes.data(), pack_bytes.size(), 0) == static_cast<ssize_t>(pack_len));
  close(rfd);

  char standalone_sha[FS_SHA256_HEX_SIZE];
  CHECK(fs_sha256_file(raw_path.c_str(), standalone_sha) == FS_OK);

  /* Embed .fspack at non-zero base_offset = 8192 with 4096 trailing bytes. */
  const uint64_t       base_off = 8192ULL;
  const uint64_t       tail_len = 4096ULL;
  std::vector<uint8_t> container(static_cast<size_t>(base_off + pack_len + tail_len), 0x5Au);
  std::memcpy(container.data() + base_off, pack_bytes.data(), pack_bytes.size());

  int cfd = open(cnt_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  CHECK(cfd >= 0);
  CHECK(write(cfd, container.data(), container.size()) == static_cast<ssize_t>(container.size()));

  /* Valid non-zero offset open (caller-owned fd, take_ownership=0) */
  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open_fd(cfd, base_off, pack_len, 0, &pack) == FS_OK);
  CHECK(pack != nullptr);
  CHECK(fs_fspack_base_offset(pack) == base_off);
  CHECK(fs_fspack_byte_length(pack) == pack_len);
  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  CHECK(hdr != nullptr && hdr->num_experts == 32u);

  uint64_t off5 = 0u, stride = 0u;
  CHECK(fs_fspack_expert_offset(pack, 5u, &off5, &stride) == FS_OK);
  CHECK(off5 == base_off + hdr->data_offset + 5ULL * hdr->expert_stride);

  /* Verify region hash matches standalone file SHA-256 */
  char region_sha[FS_SHA256_HEX_SIZE];
  CHECK(fs_sha256_fd_region(cfd, base_off, hdr->total_file_bytes, region_sha) == FS_OK);
  CHECK(std::strcmp(standalone_sha, region_sha) == 0);

  /* Also verify fs_moe_streamer works transparently with non-zero base_offset pack! */
  fs_moe_stream_config_t mcfg = fs_moe_stream_config_default();
  mcfg.slot_count             = 8u;
  mcfg.io_threads             = 2u;
  fs_moe_streamer_t* streamer = nullptr;
  CHECK(fs_moe_streamer_create(pack, &mcfg, &streamer) == FS_OK);
  fs_slot_lease_t lease;
  CHECK(fs_moe_streamer_acquire_expert(streamer, 5u, 0, &lease) == FS_OK);
  const auto* loaded = static_cast<const uint8_t*>(lease.data_ptr);
  CHECK(loaded[0] == static_cast<uint8_t>((5u * 37u + 7u) & 0xFFu));
  CHECK(loaded[1] == static_cast<uint8_t>((5u * 37u + 13u + 7u) & 0xFFu));
  CHECK(fs_moe_streamer_release_lease(streamer, &lease, nullptr) == FS_OK);
  fs_moe_streamer_destroy(streamer);

  fs_fspack_close(pack);
  /* Verify cfd is STILL open because take_ownership was 0 */
  CHECK(fcntl(cfd, F_GETFD) != -1);

  /* Rejections: byte_length < total_file_bytes */
  fs_fspack_file_t* bad = nullptr;
  CHECK(fs_fspack_open_fd(cfd, base_off, pack_len - 4096u, 0, &bad) == FS_ERR_INVALID_ARG);
  CHECK(bad == nullptr);

  /* Rejections: base_offset + byte_length > backing file size */
  CHECK(fs_fspack_open_fd(cfd, base_off, pack_len + tail_len + 1u, 0, &bad) == FS_ERR_INVALID_ARG);
  CHECK(bad == nullptr);

  /* Rejections: uint64_t overflow in base_offset + byte_length */
  CHECK(fs_fspack_open_fd(cfd, UINT64_MAX - 16u, 4096u, 0, &bad) == FS_ERR_OVERFLOW);
  CHECK(bad == nullptr);

  /* Rejections: wrong base_offset (magic mismatch) */
  CHECK(fs_fspack_open_fd(cfd, 0u, pack_len, 0, &bad) == FS_ERR_INVALID_ARG);
  CHECK(bad == nullptr);

  /* Rejections: non-seekable pipe fd */
  int pfd[2] = {-1, -1};
  CHECK(pipe(pfd) == 0);
  CHECK(fs_fspack_open_fd(pfd[0], 0u, pack_len, 0, &bad) == FS_ERR_INVALID_ARG);
  close(pfd[0]);
  close(pfd[1]);

  /* take_ownership=1 closes dup'd fd cleanly */
  int dup_fd = dup(cfd);
  CHECK(dup_fd >= 0);
  CHECK(fs_fspack_open_fd(dup_fd, base_off, pack_len, 1, &pack) == FS_OK);
  fs_fspack_close(pack);
  CHECK(fcntl(dup_fd, F_GETFD) == -1);

  close(cfd);
  unlink(raw_path.c_str());
  unlink(cnt_path.c_str());
  std::printf("[PASS] test_fspack_open_fd_offset_and_bounds\n");
  return true;
}

/* 3. Route trace loaders: space-separated, CSV, and JSONL */
bool test_route_trace_formats() {
  const std::string p_txt   = temp_path("trace.txt");
  const std::string p_csv   = temp_path("trace.csv");
  const std::string p_jsonl = temp_path("trace.jsonl");

  auto write_str = [](const std::string& p, const char* s) -> bool {
    FILE* fp = std::fopen(p.c_str(), "wb");
    if (!fp) return false;
    std::fputs(s, fp);
    return std::fclose(fp) == 0;
  };

  CHECK(write_str(p_txt, "# comment\n0 1 2 3\n1 4 5 6\n\n2 1 5 7\n"));
  CHECK(write_str(p_csv, "token,e0,e1,e2\n0,1,2,3\n1,4,5,6\n2,1,5,7\n"));
  CHECK(write_str(p_jsonl,
                  "{\"token\": 0, \"experts\": [1, 2, 3]}\n"
                  "{\"token\": 1, \"experts\": [4, 5, 6]}\n"
                  "[1, 5, 7]\n"));

  fs_route_trace_t t1, t2, t3;
  CHECK(fs_route_trace_load_file(p_txt.c_str(), &t1) == FS_OK);
  CHECK(fs_route_trace_load_file(p_csv.c_str(), &t2) == FS_OK);
  CHECK(fs_route_trace_load_file(p_jsonl.c_str(), &t3) == FS_OK);

  CHECK(t1.num_tokens == 3u && t1.top_k == 3u);
  CHECK(t2.num_tokens == 3u && t2.top_k == 3u);
  CHECK(t3.num_tokens == 3u && t3.top_k == 3u);
  CHECK(std::memcmp(t1.expert_ids, t2.expert_ids, 9u * sizeof(uint32_t)) == 0);
  CHECK(std::memcmp(t1.expert_ids, t3.expert_ids, 9u * sizeof(uint32_t)) == 0);
  CHECK(std::strlen(t1.sha256_hex) == 64u);

  fs_route_trace_free(&t1);
  fs_route_trace_free(&t2);
  fs_route_trace_free(&t3);
  unlink(p_txt.c_str());
  unlink(p_csv.c_str());
  unlink(p_jsonl.c_str());
  std::printf("[PASS] test_route_trace_formats\n");
  return true;
}

/* 4. Deterministic fixture ground truth + pread/preadv/fadvise + concurrent drain-before-reuse */
bool test_fixture_ground_truth_and_concurrency() {
  const std::string dir = temp_path("fixture");
  CHECK(fs_route_replay_generate_fixture(dir.c_str(), 48u, 32u, 64u, 8u, 16u, 0xABCDEF123456ULL) ==
        FS_OK);

  const std::string fspack_p = dir + "/layer0.fspack";
  const std::string trace_p  = dir + "/route_trace.txt";
  const std::string truth_p  = dir + "/expected_ground_truth.json";

  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(fspack_p.c_str(), &pack) == FS_OK);

  fs_route_trace_t trace;
  CHECK(fs_route_trace_load_file(trace_p.c_str(), &trace) == FS_OK);

  /* Run 1: single-threaded pread reference */
  fs_route_replay_config_t cfg1 = fs_route_replay_config_default();
  cfg1.slot_count               = 16u;
  cfg1.io_threads               = 1u;
  cfg1.io_op                    = FS_REPLAY_IO_PREAD;
  cfg1.cache_state              = FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY;

  fs_route_replay_result_t r1;
  CHECK(fs_route_replay_run(pack, &trace, &cfg1, &r1) == FS_OK);
  CHECK(r1.drain_violations == 0u);
  CHECK(r1.io_uring_probed == 0);
  CHECK(r1.tokens_replayed == 64u);
  CHECK(r1.cache_hits + r1.cache_misses == r1.total_expert_requests);
  CHECK(r1.useful_miss_bytes == r1.cache_misses * r1.expert_stride_bytes);
  CHECK(std::fabs(r1.useful_miss_bytes_per_token -
                  (static_cast<double>(r1.useful_miss_bytes) / 64.0)) < 1e-6);

  /* Verify expected_ground_truth.json contains exact matching checksum & useful_miss_bytes */
  FILE* tfp = std::fopen(truth_p.c_str(), "rb");
  CHECK(tfp != nullptr);
  std::string truth_content(4096u, '\0');
  const size_t nread = std::fread(&truth_content[0], 1u, truth_content.size() - 1u, tfp);
  std::fclose(tfp);
  truth_content.resize(nread);
  char cksum_hex[32];
  std::snprintf(cksum_hex, sizeof(cksum_hex), "%016llx",
                static_cast<unsigned long long>(r1.payload_checksum));
  CHECK(truth_content.find(cksum_hex) != std::string::npos);
  CHECK(truth_content.find(r1.fspack_sha256) != std::string::npos);
  CHECK(truth_content.find(r1.trace_sha256) != std::string::npos);

  /* Run 2: 4-thread preadv + fadvise_dontneed -> MUST produce exact identical hits/misses/bytes/checksum */
  fs_route_replay_config_t cfg2 = cfg1;
  cfg2.io_threads               = 4u;
  cfg2.io_op                    = FS_REPLAY_IO_PREADV;
  cfg2.cache_state              = FS_CACHE_FADVISE_DONTNEED;

  fs_route_replay_result_t r2;
  CHECK(fs_route_replay_run(pack, &trace, &cfg2, &r2) == FS_OK);
  CHECK(r2.drain_violations == 0u);
  CHECK(r2.io_uring_probed == 0);
  CHECK(r2.fadvise_requested == 1);
#if !defined(__linux__) || !defined(POSIX_FADV_DONTNEED)
  CHECK(r2.fadvise_applied == 0);
#endif
  CHECK(r2.cache_hits == r1.cache_hits);
  CHECK(r2.cache_misses == r1.cache_misses);
  CHECK(r2.useful_miss_bytes == r1.useful_miss_bytes);
  CHECK(r2.payload_checksum == r1.payload_checksum);
  CHECK(std::strcmp(r2.run_id, r1.run_id) != 0); /* Unique run_id per run */

  /* Run 3: Tight slot pool (slot_count=4 < top_k=8) with 8 threads stressing drain-before-reuse */
  fs_route_replay_config_t cfg3 = cfg1;
  cfg3.slot_count               = 4u;
  cfg3.io_threads               = 8u;
  cfg3.io_op                    = FS_REPLAY_IO_PREADV;
  fs_route_replay_result_t r3;
  CHECK(fs_route_replay_run(pack, &trace, &cfg3, &r3) == FS_OK);
  CHECK(r3.drain_violations == 0u);
  CHECK(r3.io_uring_probed == 0);
  CHECK(r3.payload_checksum == r1.payload_checksum);

  /* Format JSON sanity check */
  char   jbuf[8192];
  size_t jlen = 0u;
  CHECK(fs_route_replay_format_json(&r2, jbuf, sizeof(jbuf), &jlen) == FS_OK);
  CHECK(jlen > 100u);
  CHECK(std::strstr(jbuf, "\"io_uring_probed\": false") != nullptr);
  CHECK(std::strstr(jbuf, "\"drain_violations\": 0") != nullptr);

  fs_route_trace_free(&trace);
  fs_fspack_close(pack);

  unlink(fspack_p.c_str());
  unlink(trace_p.c_str());
  unlink(truth_p.c_str());
  rmdir(dir.c_str());
  std::printf("[PASS] test_fixture_ground_truth_and_concurrency (misses=%llu, bytes/tok=%.0f)\n",
              static_cast<unsigned long long>(r1.cache_misses), r1.useful_miss_bytes_per_token);
  return true;
}

} /* namespace */

int main() {
  if (!test_sha256_known_vectors()) return 1;
  if (!test_fspack_open_fd_offset_and_bounds()) return 1;
  if (!test_route_trace_formats()) return 1;
  if (!test_fixture_ground_truth_and_concurrency()) return 1;
  std::printf("All 4 freesched Route Replay Meter test suites PASSED.\n");
  return 0;
}
