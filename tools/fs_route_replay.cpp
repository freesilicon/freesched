/*
 * fs_route_replay - CLI Route Replay Meter for the Android Stock Proof Wedge.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Replays a deterministic MoE expert route trace against an .fspack file or
 * seekable (fd, offset, length) region using bounded 64-bit pread/preadv
 * (NEVER probing io_uring) and emits a schema-validated JSON report.
 */
#include "fs_route_replay.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::fprintf(
      stderr,
      "Usage:\n"
      "  %s --generate-fixture <dir> [--experts N] [--expert-kib N] [--tokens N]\n"
      "     [--top-k N] [--slots N] [--seed U64]\n"
      "  %s (--fspack <path> | --fd <num> --offset <u64> --length <u64>) --trace <path>\n"
      "     [--slots N] [--io-threads N] [--io-op pread|preadv]\n"
      "     [--lane adb_shell|termux_app|host_cli]\n"
      "     [--storage-class app_private|saf_fd|host_path]\n"
      "     [--cache-state first_pass_unknown_residency|warm_repeat|fadvise_dontneed]\n"
      "     [--out-json <path>]\n",
      prog, prog);
}

bool parse_u64(const char* s, uint64_t* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno     = 0;
  unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || !end || *end != '\0') return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

bool parse_i32(const char* s, int* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  errno     = 0;
  long v    = std::strtol(s, &end, 10);
  if (errno != 0 || !end || *end != '\0') return false;
  *out = static_cast<int>(v);
  return true;
}

fs_exec_lane_t detect_lane() {
  const char* termux_ver = std::getenv("TERMUX_VERSION");
  const char* prefix     = std::getenv("PREFIX");
  if ((termux_ver && termux_ver[0] != '\0') ||
      (prefix && std::strstr(prefix, "com.termux") != nullptr)) {
    return FS_LANE_TERMUX_APP;
  }
#ifdef __ANDROID__
  if (getuid() == 2000u) {
    return FS_LANE_ADB_SHELL;
  }
  return FS_LANE_TERMUX_APP;
#else
  return FS_LANE_HOST_CLI;
#endif
}

} /* namespace */

int main(int argc, char** argv) {
  std::string        fspack_path;
  std::string        trace_path;
  std::string        fixture_dir;
  std::string        out_json_path;
  int                fd_num            = -1;
  bool               has_fd            = false;
  uint64_t           fd_offset         = 0u;
  uint64_t           fd_length         = 0u;
  bool               has_length        = false;

  uint32_t           fixture_experts   = 64u;
  uint32_t           fixture_kib       = 64u;
  uint32_t           fixture_tokens    = 64u;
  uint32_t           fixture_top_k     = 8u;
  uint64_t           fixture_seed      = 0x20261128F5A0ULL;

  fs_route_replay_config_t cfg = fs_route_replay_config_default();
  bool                     lane_explicit    = false;
  bool                     storage_explicit = false;

  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(arg, "--fspack") == 0 && i + 1 < argc) {
      fspack_path = argv[++i];
    } else if (std::strcmp(arg, "--fd") == 0 && i + 1 < argc) {
      if (!parse_i32(argv[++i], &fd_num) || fd_num < 0) {
        std::fprintf(stderr, "ERROR: invalid --fd value\n");
        return 2;
      }
      has_fd = true;
    } else if (std::strcmp(arg, "--offset") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &fd_offset)) {
        std::fprintf(stderr, "ERROR: invalid --offset value\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--length") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &fd_length) || fd_length == 0u) {
        std::fprintf(stderr, "ERROR: invalid --length value\n");
        return 2;
      }
      has_length = true;
    } else if (std::strcmp(arg, "--trace") == 0 && i + 1 < argc) {
      trace_path = argv[++i];
    } else if (std::strcmp(arg, "--generate-fixture") == 0 && i + 1 < argc) {
      fixture_dir = argv[++i];
    } else if (std::strcmp(arg, "--experts") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > FS_MOE_MAX_EXPERTS) {
        std::fprintf(stderr, "ERROR: invalid --experts value\n");
        return 2;
      }
      fixture_experts = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--expert-kib") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u) {
        std::fprintf(stderr, "ERROR: invalid --expert-kib value\n");
        return 2;
      }
      fixture_kib = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--tokens") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u) {
        std::fprintf(stderr, "ERROR: invalid --tokens value\n");
        return 2;
      }
      fixture_tokens = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--top-k") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > FS_MOE_MAX_TOP_K) {
        std::fprintf(stderr, "ERROR: invalid --top-k value\n");
        return 2;
      }
      fixture_top_k = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--seed") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], &fixture_seed)) {
        std::fprintf(stderr, "ERROR: invalid --seed value\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--slots") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u) {
        std::fprintf(stderr, "ERROR: invalid --slots value\n");
        return 2;
      }
      cfg.slot_count = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--io-threads") == 0 && i + 1 < argc) {
      uint64_t v = 0u;
      if (!parse_u64(argv[++i], &v) || v == 0u || v > 16u) {
        std::fprintf(stderr, "ERROR: invalid --io-threads value (1..16)\n");
        return 2;
      }
      cfg.io_threads = static_cast<uint32_t>(v);
    } else if (std::strcmp(arg, "--io-op") == 0 && i + 1 < argc) {
      if (!fs_replay_io_op_parse(argv[++i], &cfg.io_op)) {
        std::fprintf(stderr, "ERROR: invalid --io-op (expected pread|preadv)\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--lane") == 0 && i + 1 < argc) {
      if (!fs_exec_lane_parse(argv[++i], &cfg.lane)) {
        std::fprintf(stderr, "ERROR: invalid --lane (expected adb_shell|termux_app|host_cli)\n");
        return 2;
      }
      lane_explicit = true;
    } else if (std::strcmp(arg, "--storage-class") == 0 && i + 1 < argc) {
      if (!fs_storage_class_parse(argv[++i], &cfg.storage_class)) {
        std::fprintf(stderr, "ERROR: invalid --storage-class (expected app_private|saf_fd|host_path)\n");
        return 2;
      }
      storage_explicit = true;
    } else if (std::strcmp(arg, "--cache-state") == 0 && i + 1 < argc) {
      if (!fs_cache_state_parse(argv[++i], &cfg.cache_state)) {
        std::fprintf(stderr,
                     "ERROR: invalid --cache-state "
                     "(expected first_pass_unknown_residency|warm_repeat|fadvise_dontneed)\n");
        return 2;
      }
    } else if (std::strcmp(arg, "--out-json") == 0 && i + 1 < argc) {
      out_json_path = argv[++i];
    } else {
      std::fprintf(stderr, "ERROR: unknown or incomplete argument: %s\n", arg);
      print_usage(argv[0]);
      return 2;
    }
  }

  if (!fixture_dir.empty()) {
    const fs_status_t frc = fs_route_replay_generate_fixture(
        fixture_dir.c_str(), fixture_experts, fixture_kib, fixture_tokens,
        fixture_top_k, cfg.slot_count, fixture_seed);
    if (frc != FS_OK) {
      std::fprintf(stderr, "ERROR: fixture generation failed (%s)\n", fs_status_string(frc));
      return 1;
    }
    std::printf("Generated deterministic fixture in %s\n", fixture_dir.c_str());
    return 0;
  }

  if ((fspack_path.empty() && !has_fd) || (!fspack_path.empty() && has_fd)) {
    std::fprintf(stderr, "ERROR: specify exactly one of --fspack <path> or --fd <num>\n");
    print_usage(argv[0]);
    return 2;
  }
  if (has_fd && !has_length) {
    std::fprintf(stderr, "ERROR: --fd requires --length <u64>\n");
    return 2;
  }
  if (trace_path.empty()) {
    std::fprintf(stderr, "ERROR: --trace <path> is required\n");
    return 2;
  }

  const fs_exec_lane_t detected = detect_lane();
  if (!lane_explicit) {
    cfg.lane = detected;
  } else {
    if ((detected == FS_LANE_TERMUX_APP && cfg.lane == FS_LANE_ADB_SHELL) ||
        (detected == FS_LANE_ADB_SHELL && cfg.lane == FS_LANE_TERMUX_APP)) {
      std::fprintf(stderr,
                   "ERROR: lane mismatch: detected=%s requested=%s "
                   "(adb_shell UID 2000 and termux_app Zygote lanes must never be mixed)\n",
                   fs_exec_lane_name(detected), fs_exec_lane_name(cfg.lane));
      return 2;
    }
  }
  if (!storage_explicit) {
    if (has_fd) {
      cfg.storage_class = FS_STORAGE_SAF_FD;
    } else if (cfg.lane == FS_LANE_HOST_CLI) {
      cfg.storage_class = FS_STORAGE_HOST_PATH;
    } else {
      cfg.storage_class = FS_STORAGE_APP_PRIVATE;
    }
  }

  fs_fspack_file_t* pack = nullptr;
  fs_status_t       rc   = FS_OK;
  if (has_fd) {
    rc = fs_fspack_open_fd(fd_num, fd_offset, fd_length, 0, &pack);
  } else {
    rc = fs_fspack_open(fspack_path.c_str(), &pack);
  }
  if (rc != FS_OK) {
    std::fprintf(stderr, "ERROR: failed to open .fspack (%s)\n", fs_status_string(rc));
    return 1;
  }

  fs_route_trace_t trace;
  rc = fs_route_trace_load_file(trace_path.c_str(), &trace);
  if (rc != FS_OK) {
    std::fprintf(stderr, "ERROR: failed to load route trace %s (%s)\n",
                 trace_path.c_str(), fs_status_string(rc));
    fs_fspack_close(pack);
    return 1;
  }

  fs_route_replay_result_t res;
  rc = fs_route_replay_run(pack, &trace, &cfg, &res);
  fs_route_trace_free(&trace);
  fs_fspack_close(pack);
  if (rc != FS_OK) {
    std::fprintf(stderr, "ERROR: route replay failed (%s)\n", fs_status_string(rc));
    return 1;
  }

  std::vector<char> json_buf(8192u, '\0');
  size_t            written = 0u;
  rc = fs_route_replay_format_json(&res, json_buf.data(), json_buf.size(), &written);
  if (rc != FS_OK) {
    std::fprintf(stderr, "ERROR: failed to format JSON result (%s)\n", fs_status_string(rc));
    return 1;
  }

  if (!out_json_path.empty()) {
    FILE* fp = std::fopen(out_json_path.c_str(), "wb");
    if (!fp) {
      std::fprintf(stderr, "ERROR: cannot open %s for writing\n", out_json_path.c_str());
      return 1;
    }
    const size_t nw = std::fwrite(json_buf.data(), 1u, written, fp);
    if (nw != written || std::fclose(fp) != 0) {
      std::fprintf(stderr, "ERROR: failed writing %s\n", out_json_path.c_str());
      return 1;
    }
  } else {
    std::fwrite(json_buf.data(), 1u, written, stdout);
  }

  return (res.drain_violations == 0u) ? 0 : 1;
}
