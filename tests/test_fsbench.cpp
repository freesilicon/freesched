/*
 * End-to-end CLI tests for Deliverable 2 (fsbench One-Liner CLI & Result Card).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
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

std::string find_fsbench_bin(const char* argv0) {
  const char* env_bin = std::getenv("FSBENCH_BIN");
  if (env_bin && env_bin[0] != '\0' && access(env_bin, X_OK) == 0) {
    return std::string(env_bin);
  }
  std::string self(argv0 ? argv0 : "");
  size_t      slash = self.find_last_of('/');
  if (slash != std::string::npos) {
    std::string sibling = self.substr(0u, slash + 1u) + "fsbench";
    if (access(sibling.c_str(), X_OK) == 0) {
      return sibling;
    }
  }
  if (access("./build/fsbench", X_OK) == 0) return "./build/fsbench";
  if (access("./fsbench", X_OK) == 0) return "./fsbench";
  return "";
}

int run_cmd_exec(const std::string&              bin,
                 const std::vector<std::string>& args,
                 const std::vector<std::string>& extra_env) {
  std::fflush(nullptr);
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    for (const auto& kv : extra_env) {
      size_t eq = kv.find('=');
      if (eq != std::string::npos) {
        setenv(kv.substr(0u, eq).c_str(), kv.substr(eq + 1u).c_str(), 1);
      }
    }
    std::vector<char*> argv_exec;
    argv_exec.push_back(const_cast<char*>(bin.c_str()));
    for (const auto& a : args) {
      argv_exec.push_back(const_cast<char*>(a.c_str()));
    }
    argv_exec.push_back(nullptr);
    execv(bin.c_str(), argv_exec.data());
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 128 + WTERMSIG(status);
}

std::string read_file_str(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return "";
  std::string out;
  char        buf[4096];
  size_t      n = 0u;
  while ((n = std::fread(buf, 1u, sizeof(buf), fp)) > 0u) {
    out.append(buf, n);
  }
  std::fclose(fp);
  return out;
}

std::string extract_json_string_field(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\": \"";
  size_t            pos    = json.find(needle);
  if (pos == std::string::npos) return "";
  pos += needle.size();
  size_t end = json.find('\"', pos);
  if (end == std::string::npos) return "";
  return json.substr(pos, end - pos);
}

bool test_synthetic_card_and_verify_restart(const std::string& fsbench) {
  const std::string base      = "/tmp/fsbench_t1_" + std::to_string(getpid());
  const std::string json_path = base + ".json";
  const std::string md_path   = base + ".md";

  const int rc = run_cmd_exec(
      fsbench,
      {"--synthetic", "--experts", "32", "--expert-kib", "16", "--top-k", "4",
       "--slots", "12", "--io-threads", "4", "--io-op", "pread",
       "--tokens", "24", "--verify-restart",
       "--out-json", json_path, "--out-md", md_path},
      {});
  CHECK(rc == 0);

  const std::string j = read_file_str(json_path);
  const std::string m = read_file_str(md_path);
  CHECK(!j.empty() && !m.empty());

  CHECK(j.find("\"schema_id\": \"freesched.fsbench_result_card.v1\"") != std::string::npos);
  CHECK(j.find("\"io_uring_probed\": false") != std::string::npos);
  CHECK(j.find("\"drain_violations\": 0") != std::string::npos);
  CHECK(j.find("\"performed\": true") != std::string::npos);
  CHECK(j.find("\"worker_kill_signal\": \"SIGKILL\"") != std::string::npos);
  CHECK(j.find("\"prefix_sha256_match\": true") != std::string::npos);
  CHECK(j.find("\"continuation_sha256_match\": true") != std::string::npos);
  CHECK(j.find("\"passed\": true") != std::string::npos);
  CHECK(j.find("\"controlled_restart_not_lmkd\": true") != std::string::npos);
  CHECK(j.find("\"termux_not_embedding_apk_proof\": true") != std::string::npos);
  CHECK(j.find("\"no_kill_immunity_claimed\": true") != std::string::npos);
  CHECK(j.find("\"android_build_fingerprint\": \"host\"") != std::string::npos);

  CHECK(m.find("# fsbench Result Card") != std::string::npos);
  CHECK(m.find("controlled_restart_not_lmkd: true") != std::string::npos);
  CHECK(m.find("termux_not_embedding_apk_proof: true") != std::string::npos);

  unlink(json_path.c_str());
  unlink(md_path.c_str());
  std::printf("[PASS] test_synthetic_card_and_verify_restart\n");
  return true;
}

bool test_atomic_checkpoint_resume_determinism(const std::string& fsbench) {
  const std::string base      = "/tmp/fsbench_t2_" + std::to_string(getpid());
  const std::string ckpt_path = base + ".ckpt";
  const std::string ref_json  = base + "_ref.json";
  const std::string mid_json  = base + "_mid.json";
  const std::string res_json  = base + "_res.json";

  /* Uninterrupted 32-token reference run */
  CHECK(run_cmd_exec(
            fsbench,
            {"--synthetic", "--experts", "32", "--expert-kib", "16", "--top-k", "4",
             "--slots", "12", "--io-threads", "2", "--io-op", "preadv",
             "--cache-state", "fadvise_dontneed", "--seed", "99887766",
             "--tokens", "32", "--out-json", ref_json},
            {}) == 0);

  /* Split run part 1: tokens 0..15 with atomic checkpoint */
  CHECK(run_cmd_exec(
            fsbench,
            {"--synthetic", "--experts", "32", "--expert-kib", "16", "--top-k", "4",
             "--slots", "12", "--io-threads", "2", "--io-op", "preadv",
             "--cache-state", "fadvise_dontneed", "--seed", "99887766",
             "--tokens", "16", "--checkpoint", ckpt_path, "--out-json", mid_json},
            {}) == 0);

  /* Split run part 2: resume from checkpoint to token 32 (same trace_len=32 via --tokens 32) */
  /* Note: in synthetic mode trace_len depends on --tokens; use fixture/artifact for exact trace_sha256 match! */
  unlink(ckpt_path.c_str());
  unlink(ref_json.c_str());
  unlink(mid_json.c_str());

  /* Test exact manual resume on a deterministic artifact pack + trace */
  const std::string fix_dir = base + "_fix";
  /* Generate fixture via fs_route_replay or pack directly using fsbench --synthetic?
     Wait: if both runs have identical trace_len (e.g. trace file), trace_sha256 is identical! */
  const std::string rr_bin = fsbench.substr(0u, fsbench.find_last_of('/') + 1u) + "fs_route_replay";
  CHECK(access(rr_bin.c_str(), X_OK) == 0);
  CHECK(run_cmd_exec(rr_bin,
                     {"--generate-fixture", fix_dir, "--experts", "32", "--expert-kib", "16",
                      "--tokens", "32", "--top-k", "4", "--slots", "12", "--seed", "424242"},
                     {}) == 0);

  const std::string pack_p  = fix_dir + "/layer0.fspack";
  const std::string trace_p = fix_dir + "/route_trace.txt";
  const std::string truth_p = fix_dir + "/expected_ground_truth.json";

  /* Uninterrupted 32-token artifact run */
  CHECK(run_cmd_exec(
            fsbench,
            {"--fspack", pack_p, "--trace", trace_p, "--slots", "12", "--io-threads", "4",
             "--io-op", "preadv", "--cache-state", "fadvise_dontneed",
             "--tokens", "32", "--out-json", ref_json},
            {}) == 0);

  /* Part 1: 16 tokens -> atomic checkpoint */
  CHECK(run_cmd_exec(
            fsbench,
            {"--fspack", pack_p, "--trace", trace_p, "--slots", "12", "--io-threads", "4",
             "--io-op", "preadv", "--cache-state", "fadvise_dontneed",
             "--tokens", "16", "--checkpoint", ckpt_path, "--out-json", mid_json},
            {}) == 0);

  /* Part 2: resume from checkpoint -> finish to 32 tokens */
  CHECK(run_cmd_exec(
            fsbench,
            {"--fspack", pack_p, "--trace", trace_p, "--slots", "12", "--io-threads", "4",
             "--io-op", "preadv", "--cache-state", "fadvise_dontneed",
             "--tokens", "32", "--checkpoint", ckpt_path, "--resume", "--out-json", res_json},
            {}) == 0);

  const std::string jref = read_file_str(ref_json);
  const std::string jres = read_file_str(res_json);
  CHECK(!jref.empty() && !jres.empty());
  CHECK(jres.find("\"resumed\": true") != std::string::npos);
  CHECK(jres.find("\"terminal_status\": \"resumed_completed\"") != std::string::npos);
  CHECK(jres.find("\"io_op\": \"preadv\"") != std::string::npos);
  CHECK(jres.find("\"cache_state\": \"fadvise_dontneed\"") != std::string::npos);
  CHECK(jres.find("\"fadvise_requested\": true") != std::string::npos);

  const std::string ref_prefix = extract_json_string_field(jref, "token_prefix_sha256");
  const std::string res_prefix = extract_json_string_field(jres, "token_prefix_sha256");
  const std::string ref_cksum  = extract_json_string_field(jref, "payload_checksum_hex");
  const std::string res_cksum  = extract_json_string_field(jres, "payload_checksum_hex");
  CHECK(ref_prefix.size() == 64u && ref_prefix == res_prefix);
  CHECK(ref_cksum.size() == 16u && ref_cksum == res_cksum);

  unlink(ckpt_path.c_str());
  unlink(ref_json.c_str());
  unlink(mid_json.c_str());
  unlink(res_json.c_str());
  unlink(pack_p.c_str());
  unlink(trace_p.c_str());
  unlink(truth_p.c_str());
  rmdir(fix_dir.c_str());
  std::printf("[PASS] test_atomic_checkpoint_resume_determinism (prefix=%.16s...)\n",
              ref_prefix.c_str());
  return true;
}

bool test_lane_anti_mixing_enforcement(const std::string& fsbench) {
  /* Simulating Termux environment while requesting --lane adb_shell MUST fail closed! */
  const int rc = run_cmd_exec(
      fsbench,
      {"--synthetic", "--experts", "16", "--expert-kib", "8", "--top-k", "4",
       "--slots", "8", "--tokens", "4", "--lane", "adb_shell"},
      {"TERMUX_VERSION=0.118.0"});
  CHECK(rc != 0);

  /* Matching Termux environment with --lane auto detects termux_app cleanly. */
  const std::string out_j = "/tmp/fsbench_t3_" + std::to_string(getpid()) + ".json";
  const int rc2 = run_cmd_exec(
      fsbench,
      {"--synthetic", "--experts", "16", "--expert-kib", "8", "--top-k", "4",
       "--slots", "8", "--tokens", "8", "--lane", "auto", "--out-json", out_j},
      {"TERMUX_VERSION=0.118.0"});
  CHECK(rc2 == 0);
  const std::string j = read_file_str(out_j);
  CHECK(j.find("\"lane\": \"termux_app\"") != std::string::npos);
  CHECK(j.find("\"lane_auto_detected\": \"termux_app\"") != std::string::npos);
  unlink(out_j.c_str());

  std::printf("[PASS] test_lane_anti_mixing_enforcement\n");
  return true;
}

} /* namespace */

int main(int argc, char** argv) {
  (void)argc;
  const std::string fsbench = find_fsbench_bin(argv ? argv[0] : nullptr);
  if (fsbench.empty()) {
    std::fprintf(stderr, "ERROR: could not locate fsbench binary\n");
    return 1;
  }
  if (!test_synthetic_card_and_verify_restart(fsbench)) return 1;
  if (!test_atomic_checkpoint_resume_determinism(fsbench)) return 1;
  if (!test_lane_anti_mixing_enforcement(fsbench)) return 1;
  std::printf("All 3 freesched fsbench CLI test suites PASSED.\n");
  return 0;
}
