/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 FreeSilicon Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "freesched/fs_dmabuf.h"
#include "freesched/fs_governor.h"
#include "freesched/fs_mte.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif

namespace {

const char *detect_os_name()
{
#if defined(__ANDROID__)
    return "android";
#elif defined(__linux__)
    return "linux";
#elif defined(__APPLE__)
    return "macos";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

const char *detect_arch_name()
{
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__arm__)
    return "arm";
#else
    return "unknown";
#endif
}

void print_json_escaped(const char *s)
{
    std::putchar('"');
    if (s != nullptr) {
        for (const char *p = s; *p != '\0'; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"') {
                std::fputs("\\\"", stdout);
            } else if (c == '\\') {
                std::fputs("\\\\", stdout);
            } else if (c == '\n') {
                std::fputs("\\n", stdout);
            } else if (c == '\r') {
                std::fputs("\\r", stdout);
            } else if (c == '\t') {
                std::fputs("\\t", stdout);
            } else if (c < 0x20U) {
                std::printf("\\u%04x", static_cast<unsigned int>(c));
            } else {
                std::putchar(static_cast<int>(c));
            }
        }
    }
    std::putchar('"');
}

} // namespace

int main()
{
    fs_mte_info_t mte_info;
    const int mte_rc = fs_mte_probe(nullptr, &mte_info);

    fs_dmabuf_probe_result_t dmabuf_probe;
    const int dma_rc = fs_dmabuf_probe_contpte(nullptr, &dmabuf_probe);

    fs_gov_config_t gov_cfg;
    fs_gov_config_init_default(&gov_cfg);
    fs_gov_isa_caps_t isa_caps;
    fs_gov_probe_isa_caps(&isa_caps);

    char kernel_release[128] = "unknown";
#if defined(__unix__) || defined(__APPLE__)
    struct utsname uts;
    if (uname(&uts) == 0) {
        std::snprintf(kernel_release, sizeof(kernel_release), "%s", uts.release);
    }
#endif

    const char *mte_tcf_str = "none";
    if (mte_info.prctl_supported) {
        if (mte_info.tcf_mode == 1UL) {
            mte_tcf_str = "sync";
        } else if (mte_info.tcf_mode == 2UL) {
            mte_tcf_str = "async";
        } else if (mte_info.tcf_mode == 3UL) {
            mte_tcf_str = "asymm";
        }
    }

    std::printf("{\n");
    std::printf("  \"schema_version\": 1,\n");
    std::printf("  \"os\": ");
    print_json_escaped(detect_os_name());
    std::printf(",\n");
    std::printf("  \"arch\": ");
    print_json_escaped(detect_arch_name());
    std::printf(",\n");
    std::printf("  \"kernel_release\": ");
    print_json_escaped(kernel_release);
    std::printf(",\n");

    std::printf("  \"mte\": {\n");
    std::printf("    \"probe_rc\": %d,\n", mte_rc);
    std::printf("    \"hwcap_mte\": %s,\n", mte_info.hwcap_mte ? "true" : "false");
    std::printf("    \"hwcap_mte3\": %s,\n", mte_info.hwcap_mte3 ? "true" : "false");
    std::printf("    \"prctl_supported\": %s,\n", mte_info.prctl_supported ? "true" : "false");
    std::printf("    \"tagged_addr_enabled\": %s,\n",
                mte_info.tagged_addr_enabled ? "true" : "false");
    std::printf("    \"tagged_addr_ctrl_hex\": \"0x%lx\",\n", mte_info.tagged_addr_ctrl);
    std::printf("    \"tcf_mode\": ");
    print_json_escaped(mte_tcf_str);
    std::printf(",\n");
    std::printf("    \"unsafe_thread_disable_compiled_in\": %s\n",
                (FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE == 1) ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"dmabuf_contpte\": {\n");
    std::printf("    \"probe_rc\": %d,\n", dma_rc);
    std::printf("    \"status\": ");
    print_json_escaped(fs_dmabuf_probe_status_name(dmabuf_probe.status));
    std::printf(",\n");
    std::printf("    \"contpte_page_bytes\": %zu,\n", FS_DMABUF_PAGE_CONTPTE);
    std::printf("    \"heap_device_present\": %s,\n",
                dmabuf_probe.heap_device_present ? "true" : "false");
    std::printf("    \"open_ok\": %s,\n", dmabuf_probe.open_ok ? "true" : "false");
    std::printf("    \"ioctl_ok\": %s,\n", dmabuf_probe.ioctl_ok ? "true" : "false");
    std::printf("    \"mmap_ok\": %s,\n", dmabuf_probe.mmap_ok ? "true" : "false");
    std::printf("    \"uncached_blocked_by_default\": true,\n");
    std::printf("    \"silent_stock_fallback_available\": true\n");
    std::printf("  },\n");

    std::printf("  \"selinux_probe\": {\n");
    std::printf("    \"selinux_blocked\": %s,\n",
                dmabuf_probe.selinux_blocked ? "true" : "false");
    std::printf("    \"probe_errno\": %d,\n", dmabuf_probe.probe_errno);
    std::printf("    \"detail\": ");
    print_json_escaped(dmabuf_probe.detail);
    std::printf("\n  },\n");

    std::printf("  \"governor_experimental\": {\n");
    std::printf("    \"compile_time_enabled\": %s,\n",
                fs_gov_compiled_experimental() ? "true" : "false");
    std::printf("    \"runtime_default_opt_in\": %s,\n",
                gov_cfg.experimental_opt_in ? "true" : "false");
    std::printf("    \"effective_enabled\": %s,\n",
                fs_gov_is_experimental_enabled(&gov_cfg) ? "true" : "false");
    std::printf("    \"isa_caps\": {\n");
    std::printf("      \"neon\": %s,\n", isa_caps.has_neon ? "true" : "false");
    std::printf("      \"aes\": %s,\n", isa_caps.has_aes ? "true" : "false");
    std::printf("      \"pmull\": %s,\n", isa_caps.has_pmull ? "true" : "false");
    std::printf("      \"sve2\": %s,\n", isa_caps.has_sve2 ? "true" : "false");
    std::printf("      \"sve2_aes\": %s,\n", isa_caps.has_sve2_aes ? "true" : "false");
    std::printf("      \"sve2_pmull\": %s\n", isa_caps.has_sve2_pmull ? "true" : "false");
    std::printf("    }\n");
    std::printf("  }\n");
    std::printf("}\n");
    return 0;
}
