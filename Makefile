# SPDX-License-Identifier: Apache-2.0
HOST_CC  ?= clang
HOST_CXX ?= clang++
HOST_AR  ?= ar

THIS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := $(THIS_DIR)/build

INCS := -I$(THIS_DIR)/include -I$(THIS_DIR)/src
CFLAGS   := -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I$(THIS_DIR)/include
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti $(INCS)
LDFLAGS  := -lm -lpthread
STB_POSIX_FLAGS :=
ifeq ($(shell uname -s),Linux)
LDFLAGS  += -ldl
STB_POSIX_FLAGS := -D_POSIX_C_SOURCE=200809L
endif

FREETPU_ROOT   ?=
FREETPU_DIR    ?=
TPU_DIR        := $(or $(FREETPU_ROOT),$(FREETPU_DIR))
ifneq ($(TPU_DIR),)
FREETPU_LIB := $(firstword $(wildcard $(TPU_DIR)/lib/libfreetpu.a $(TPU_DIR)/build/host/libfreetpu.a $(TPU_DIR)/build/linux-arm64/libfreetpu.a $(TPU_DIR)/build/libfreetpu.a $(TPU_DIR)/libfreetpu.a))
ifeq ($(FREETPU_LIB),)
$(error FREETPU_ROOT=$(TPU_DIR) specified but libfreetpu.a not found)
endif
CXXFLAGS += -DFREESCHED_HAVE_LIBFREETPU=1 -I$(TPU_DIR)/include $(if $(wildcard $(TPU_DIR)/libfreetpu/include),-I$(TPU_DIR)/libfreetpu/include)
LDFLAGS  := $(FREETPU_LIB) $(LDFLAGS)
endif

SRCS := \
	$(THIS_DIR)/src/fs_topology.cpp \
	$(THIS_DIR)/src/fs_dmabuf.cpp \
	$(THIS_DIR)/src/fs_router.cpp \
	$(THIS_DIR)/src/fs_cell_router.cpp \
	$(THIS_DIR)/src/fs_executor.cpp \
	$(THIS_DIR)/src/fs_backend_freetpu.cpp \
	$(THIS_DIR)/src/fs_backend_vulkan_dmabuf.cpp \
	$(THIS_DIR)/src/fs_backend_sme2.cpp \
	$(THIS_DIR)/src/fs_sme2_kernels.cpp \
	$(THIS_DIR)/src/ggml_freesilicon.cpp \
	$(THIS_DIR)/src/pc_gguf.cpp \
	$(THIS_DIR)/src/pc_kv_ring.cpp \
	$(THIS_DIR)/src/pc_soa_neon.cpp \
	$(THIS_DIR)/src/pc_dmabuf_graph.cpp \
	$(THIS_DIR)/src/fs_fspack.cpp \
	$(THIS_DIR)/src/fs_moe_stream.cpp \
	$(THIS_DIR)/src/fs_kv_slack_ring.cpp \
	$(THIS_DIR)/src/fs_route_replay.cpp \
	$(THIS_DIR)/src/fs_android_sdk.cpp \
	$(THIS_DIR)/src/fs_android_ahb_nnapi.cpp \
	$(THIS_DIR)/src/fs_thermal_calendar.cpp \
	$(THIS_DIR)/src/fs_iova_pool.cpp \
	$(THIS_DIR)/src/fs_dmabuf_contpte.cpp \
	$(THIS_DIR)/src/fs_governor.cpp

CSRCS := \
	$(THIS_DIR)/src/fs_vk_adreno_caps.c \
	$(THIS_DIR)/src/fs_vk_adreno_spirv_embed.c \
	$(THIS_DIR)/src/fs_vk_volcanic_spirv_embed.c \
	$(THIS_DIR)/src/freehexagon_session.c \
	$(THIS_DIR)/src/freehexagon_vlut.c \
	$(THIS_DIR)/src/freehexagon_fastrpc.c \
	$(THIS_DIR)/src/fs_mte.c

HDRS := \
	$(THIS_DIR)/include/freesched.h \
	$(THIS_DIR)/include/freesched/fs_cell_router.h \
	$(THIS_DIR)/include/freesched/fs_dmabuf.h \
	$(THIS_DIR)/include/freesched/fs_mte.h \
	$(THIS_DIR)/include/freesched/fs_governor.h \
	$(THIS_DIR)/include/fs_vk_adreno.h \
	$(THIS_DIR)/include/ggml_freesilicon.h \
	$(THIS_DIR)/include/pocketcoder_runner.h \
	$(THIS_DIR)/include/fs_moe_stream.h \
	$(THIS_DIR)/include/fs_route_replay.h \
	$(THIS_DIR)/include/fs_android_sdk.h \
	$(THIS_DIR)/include/fs_android_ahb_nnapi.h \
	$(THIS_DIR)/include/fs_thermal_calendar.h \
	$(THIS_DIR)/include/fs_iova_pool.h \
	$(THIS_DIR)/include/fs_vk_adreno_spirv.h \
	$(THIS_DIR)/src/fs_vk_volcanic_spirv_embed.h \
	$(THIS_DIR)/include/freehexagon.h \
	$(THIS_DIR)/include/freehexagon_vlut.h \
	$(THIS_DIR)/include/freehexagon_fastrpc.h \
	$(THIS_DIR)/include/freehexagon_dsp_abi.h \
	$(THIS_DIR)/include/freehexagon_fh4.h \
	$(THIS_DIR)/include/freehexagon_llm_abi.h \
	$(THIS_DIR)/include/freehexagon_hmx_abi.h \
	$(THIS_DIR)/include/freehexagon_v81_hmx_abi.h \
	$(THIS_DIR)/include/freehexagon_v81_tiled_abi.h \
	$(THIS_DIR)/include/freehexagon_vla_abi.h \
	$(THIS_DIR)/src/fs_internal.h \
	$(THIS_DIR)/src/fs_sme2_kernels.h

OBJS := $(patsubst $(THIS_DIR)/src/%.cpp,$(BUILD_DIR)/obj/%.o,$(SRCS)) \
	$(patsubst $(THIS_DIR)/src/%.c,$(BUILD_DIR)/obj/%.o,$(CSRCS))

LIB        := $(BUILD_DIR)/libfreesched.a
TEST_C11   := $(BUILD_DIR)/test_c11_abi
TEST_CXX   := $(BUILD_DIR)/test_freesched
TEST_IQ    := $(BUILD_DIR)/test_adreno663_iq9075
TEST_VKPR  := $(BUILD_DIR)/test_adreno663_probe
TEST_PC    := $(BUILD_DIR)/test_pocketcoder
TEST_MOE   := $(BUILD_DIR)/test_moe_stream
TEST_RETIRE:= $(BUILD_DIR)/test_slot_retirement
TEST_RR    := $(BUILD_DIR)/test_route_replay
TEST_ANDROID := $(BUILD_DIR)/test_android_sdk
TEST_AHB     := $(BUILD_DIR)/test_android_ahb_nnapi
TEST_ADV     := $(BUILD_DIR)/test_adversarial
TEST_TC    := $(BUILD_DIR)/test_thermal_calendar
TEST_CS    := $(BUILD_DIR)/test_calendar_schedule
FUZZ_TC    := $(BUILD_DIR)/fuzz_thermal_calendar
TEST_IOVA  := $(BUILD_DIR)/test_iova_pinning_coherency
TEST_DMAF  := $(BUILD_DIR)/test_dmabuf_fence_faults
TEST_SME2  := $(BUILD_DIR)/test_backend_sme2
TEST_GGML  := $(BUILD_DIR)/test_ggml_zerocopy_hardening
TEST_FSB   := $(BUILD_DIR)/test_fsbench
TEST_FH    := $(BUILD_DIR)/test_freehexagon
TEST_FHFR  := $(BUILD_DIR)/test_freehexagon_fastrpc
TEST_DSP   := $(BUILD_DIR)/test_freehexagon_dsp_skel
DSP_BENCH  := $(BUILD_DIR)/freehexagon_dsp_bench
TEST_LLM   := $(BUILD_DIR)/test_freehexagon_llm
LLM_RUNNER := $(BUILD_DIR)/freehexagon_llm_runner
TEST_HMX   := $(BUILD_DIR)/test_freehexagon_hmx
HMX_BENCH  := $(BUILD_DIR)/freehexagon_hmx_bench
TEST_VLA   := $(BUILD_DIR)/test_freehexagon_vla_abc
VLA_BENCH  := $(BUILD_DIR)/iq9075_vla_abc_killtest
TEST_V81   := $(BUILD_DIR)/test_freehexagon_v81_hmx
V81_VLA    := $(BUILD_DIR)/sm8850_v81_vla_ahb
TEST_V81T  := $(BUILD_DIR)/test_freehexagon_v81_tiled
V81T_VLA   := $(BUILD_DIR)/sm8850_v81_tiled_vla_abc
FH_LIVE    := $(BUILD_DIR)/freehexagon_vlut_live
FH_OBJS    := $(BUILD_DIR)/obj/freehexagon_session.o $(BUILD_DIR)/obj/freehexagon_vlut.o $(BUILD_DIR)/obj/freehexagon_fastrpc.o
BENCH_BIN  := $(BUILD_DIR)/bench_heterogeneous
MOE_BENCH  := $(BUILD_DIR)/freesched_moe_bench
SMOKE_BIN  := $(BUILD_DIR)/freesched_dmabuf_smoke
VKPR_BIN   := $(BUILD_DIR)/adreno663_vk_dmabuf_probe
TEST_SPIRV := $(BUILD_DIR)/test_adreno663_spirv
SPIRV_BENCH:= $(BUILD_DIR)/adreno663_spirv_bench
PC_BIN     := $(BUILD_DIR)/pocketcoder-run
RR_BIN     := $(BUILD_DIR)/fs_route_replay
FSB_BIN    := $(BUILD_DIR)/fsbench
GGML_EX    := $(BUILD_DIR)/ggml_zerocopy_example
SWEEP_BIN  := $(BUILD_DIR)/fs_coherency_sweep
TEST_PATCH := $(BUILD_DIR)/test_freesched_patch
TEST_CELL  := $(BUILD_DIR)/test_cell_router
CELL_BENCH := $(BUILD_DIR)/fs_cell_bench
TEST_LIVE  := $(BUILD_DIR)/test_live_adapter
LIVE_BENCH := $(BUILD_DIR)/fs_live_adapter_bench
EXP_DIR    := $(BUILD_DIR)/exp
EXP_LIB    := $(EXP_DIR)/libfreesched_exp.a
EXP_OBJS   := $(EXP_DIR)/fs_mte.o $(EXP_DIR)/fs_dmabuf_contpte.o $(EXP_DIR)/fs_governor.o
EXP_PATCH  := $(EXP_DIR)/test_freesched_patch_exp
PROBE_BIN  := $(BUILD_DIR)/fs_probe
STB_C_BIN  := $(BUILD_DIR)/test_stb_headers
STB_CPP_SRC:= $(BUILD_DIR)/test_stb_headers_cpp.cpp
STB_CPP_BIN:= $(BUILD_DIR)/test_stb_headers_cpp

ANDROID_API      ?= 29
ANDROID_NDK_ROOT := $(if $(NDK),$(NDK),$(ANDROID_NDK_HOME))
ANDROID_BUILD    := $(BUILD_DIR)/android-arm64
ANDROID_SRCS     := \
	$(THIS_DIR)/src/fs_topology.cpp \
	$(THIS_DIR)/src/fs_sme2_kernels.cpp \
	$(THIS_DIR)/src/fs_fspack.cpp \
	$(THIS_DIR)/src/fs_moe_stream.cpp \
	$(THIS_DIR)/src/fs_route_replay.cpp \
	$(THIS_DIR)/src/fs_android_sdk.cpp \
	$(THIS_DIR)/src/fs_android_ahb_nnapi.cpp \
	$(THIS_DIR)/src/fs_thermal_calendar.cpp \
	$(THIS_DIR)/src/fs_iova_pool.cpp
ANDROID_CSRCS    := $(THIS_DIR)/src/fs_vk_adreno_caps.c
ANDROID_OBJS     := $(patsubst $(THIS_DIR)/src/%.cpp,$(ANDROID_BUILD)/obj/%.o,$(ANDROID_SRCS)) \
	$(patsubst $(THIS_DIR)/src/%.c,$(ANDROID_BUILD)/obj/%.o,$(ANDROID_CSRCS))

.PHONY: all lib test twin-test smoke bench verify-headers audit verify sanitize tsan tla-check tla-conform android-arm64 clean

all: lib $(TEST_C11) $(TEST_CXX) $(TEST_IQ) $(TEST_VKPR) $(TEST_PC) $(TEST_MOE) $(TEST_RETIRE) $(TEST_RR) $(TEST_ANDROID) $(TEST_AHB) $(TEST_ADV) $(TEST_TC) $(TEST_CS) $(FUZZ_TC) $(TEST_IOVA) $(TEST_DMAF) $(TEST_SME2) $(TEST_FSB) $(TEST_GGML) $(TEST_FH) $(TEST_FHFR) $(TEST_DSP) $(DSP_BENCH) $(TEST_LLM) $(LLM_RUNNER) $(TEST_HMX) $(HMX_BENCH) $(TEST_VLA) $(VLA_BENCH) $(TEST_V81) $(V81_VLA) $(TEST_V81T) $(V81T_VLA) $(FH_LIVE) $(BENCH_BIN) $(MOE_BENCH) $(SMOKE_BIN) $(VKPR_BIN) $(TEST_SPIRV) $(SPIRV_BENCH) $(PC_BIN) $(RR_BIN) $(FSB_BIN) $(GGML_EX) $(SWEEP_BIN) $(TEST_PATCH) $(TEST_CELL) $(CELL_BENCH) $(TEST_LIVE) $(LIVE_BENCH) $(EXP_PATCH) $(PROBE_BIN) $(STB_C_BIN) $(STB_CPP_BIN)

lib: $(LIB)

$(BUILD_DIR)/obj/%.o: $(THIS_DIR)/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/obj/%.o: $(THIS_DIR)/src/%.c $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(OBJS)

$(TEST_C11): $(THIS_DIR)/tests/test_c11_abi.c $(LIB) $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/fs_iova_pool.h $(THIS_DIR)/include/ggml_freesilicon.h $(THIS_DIR)/include/pocketcoder_runner.h $(THIS_DIR)/include/fs_moe_stream.h $(THIS_DIR)/include/fs_route_replay.h $(THIS_DIR)/include/fs_android_sdk.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/test_c11_abi.o
	$(HOST_CXX) $(BUILD_DIR)/obj/test_c11_abi.o $(LIB) -o $@ $(LDFLAGS)

$(TEST_FH): $(THIS_DIR)/tests/test_freehexagon.c $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/test_freehexagon.o
	$(HOST_CXX) $(BUILD_DIR)/obj/test_freehexagon.o $(LIB) -o $@ $(LDFLAGS)

$(TEST_FHFR): $(THIS_DIR)/tests/test_freehexagon_fastrpc.c $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/test_freehexagon_fastrpc.o
	$(HOST_CXX) $(BUILD_DIR)/obj/test_freehexagon_fastrpc.o $(LIB) -o $@ $(LDFLAGS)

# Standalone DSP skeleton host test + dual-HTP bench: link the skeleton TU
# directly (never via libfreesched.a) so the host library stays collision-free.
$(TEST_DSP): $(THIS_DIR)/tests/test_freehexagon_dsp_skel.c $(THIS_DIR)/src/freehexagon_vlut_skel.c $(THIS_DIR)/include/freehexagon_dsp_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) $(THIS_DIR)/tests/test_freehexagon_dsp_skel.c $(THIS_DIR)/src/freehexagon_vlut_skel.c -o $@ -lm -lpthread

$(DSP_BENCH): $(THIS_DIR)/tools/freehexagon_dsp_bench.c $(THIS_DIR)/src/freehexagon_vlut_skel.c $(THIS_DIR)/include/freehexagon_dsp_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tools/freehexagon_dsp_bench.c $(THIS_DIR)/src/freehexagon_vlut_skel.c -o $@ -lm -lpthread

$(TEST_LLM): $(THIS_DIR)/tests/test_freehexagon_llm.c $(THIS_DIR)/src/freehexagon_llm_skel.c $(THIS_DIR)/include/freehexagon_fh4.h $(THIS_DIR)/include/freehexagon_llm_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tests/test_freehexagon_llm.c $(THIS_DIR)/src/freehexagon_llm_skel.c -o $@ -lm -lpthread

$(LLM_RUNNER): $(THIS_DIR)/tools/freehexagon_llm_runner.c $(THIS_DIR)/src/freehexagon_llm_skel.c $(THIS_DIR)/include/freehexagon_fh4.h $(THIS_DIR)/include/freehexagon_llm_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tools/freehexagon_llm_runner.c $(THIS_DIR)/src/freehexagon_llm_skel.c -o $@ $(LDFLAGS)

$(TEST_HMX): $(THIS_DIR)/tests/test_freehexagon_hmx.c $(THIS_DIR)/src/freehexagon_hmx_skel.c $(THIS_DIR)/include/freehexagon_hmx_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tests/test_freehexagon_hmx.c $(THIS_DIR)/src/freehexagon_hmx_skel.c -o $@ -lm -lpthread

$(HMX_BENCH): $(THIS_DIR)/tools/freehexagon_hmx_bench.c $(THIS_DIR)/src/freehexagon_hmx_skel.c $(THIS_DIR)/include/freehexagon_hmx_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tools/freehexagon_hmx_bench.c $(THIS_DIR)/src/freehexagon_hmx_skel.c -o $@ $(LDFLAGS)

$(TEST_VLA): $(THIS_DIR)/tests/test_freehexagon_vla_abc.c $(THIS_DIR)/src/freehexagon_vla_skel.c $(THIS_DIR)/include/freehexagon_vla_abi.h $(THIS_DIR)/src/vla_spirv_embed.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(INCS) $(THIS_DIR)/tests/test_freehexagon_vla_abc.c $(THIS_DIR)/src/freehexagon_vla_skel.c -o $@ -lm -lpthread

$(VLA_BENCH): $(THIS_DIR)/tools/iq9075_vla_abc_killtest.c $(THIS_DIR)/src/freehexagon_vla_skel.c $(THIS_DIR)/include/freehexagon_vla_abi.h $(THIS_DIR)/src/vla_spirv_embed.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(INCS) $(THIS_DIR)/tools/iq9075_vla_abc_killtest.c $(THIS_DIR)/src/freehexagon_vla_skel.c -o $@ $(LDFLAGS)

$(TEST_V81): $(THIS_DIR)/tests/test_freehexagon_v81_hmx.c $(THIS_DIR)/src/freehexagon_v81_hmx_skel.c $(THIS_DIR)/include/freehexagon_v81_hmx_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tests/test_freehexagon_v81_hmx.c $(THIS_DIR)/src/freehexagon_v81_hmx_skel.c -o $@ -lm

$(V81_VLA): $(THIS_DIR)/tools/sm8850_v81_vla_ahb.c $(THIS_DIR)/src/freehexagon_v81_hmx_skel.c $(THIS_DIR)/include/freehexagon_v81_hmx_abi.h $(THIS_DIR)/src/vla_stage_c_spirv_embed.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(INCS) $(THIS_DIR)/tools/sm8850_v81_vla_ahb.c $(THIS_DIR)/src/freehexagon_v81_hmx_skel.c -o $@ $(LDFLAGS)

$(TEST_V81T): $(THIS_DIR)/tests/test_freehexagon_v81_tiled.c $(THIS_DIR)/src/freehexagon_v81_tiled_skel.c $(THIS_DIR)/include/freehexagon_v81_tiled_abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/tests/test_freehexagon_v81_tiled.c $(THIS_DIR)/src/freehexagon_v81_tiled_skel.c -o $@ -lm

$(V81T_VLA): $(THIS_DIR)/tools/sm8850_v81_tiled_vla_abc.c $(THIS_DIR)/src/freehexagon_v81_tiled_skel.c $(THIS_DIR)/include/freehexagon_v81_tiled_abi.h $(THIS_DIR)/src/vla_tiled_spirv_embed.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror $(INCS) $(THIS_DIR)/tools/sm8850_v81_tiled_vla_abc.c $(THIS_DIR)/src/freehexagon_v81_tiled_skel.c -o $@ $(LDFLAGS)

# Standalone live-silicon tool: links only the FreeHexagon C11 objects.
$(FH_LIVE): $(THIS_DIR)/tools/freehexagon_vlut_live.c $(FH_OBJS) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/freehexagon_vlut_live.o
	$(HOST_CC) $(BUILD_DIR)/obj/freehexagon_vlut_live.o $(FH_OBJS) -o $@ -lm -lpthread

$(TEST_CXX): $(THIS_DIR)/tests/test_freesched.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_IQ): $(THIS_DIR)/tests/test_adreno663_iq9075.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_VKPR): $(THIS_DIR)/tests/test_adreno663_probe.c $(THIS_DIR)/src/fs_vk_adreno_caps.c $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/fs_vk_adreno.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) $(THIS_DIR)/tests/test_adreno663_probe.c $(THIS_DIR)/src/fs_vk_adreno_caps.c -o $@ $(LDFLAGS)

$(TEST_PC): $(THIS_DIR)/tests/test_pocketcoder.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_MOE): $(THIS_DIR)/tests/test_moe_stream.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_RETIRE): $(THIS_DIR)/tests/test_slot_retirement.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_RR): $(THIS_DIR)/tests/test_route_replay.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_ANDROID): $(THIS_DIR)/tests/test_android_sdk.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_ADV): $(THIS_DIR)/tests/test_adversarial.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_TC): $(THIS_DIR)/tests/test_thermal_calendar.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_CS): $(THIS_DIR)/tests/test_calendar_schedule.cpp $(THIS_DIR)/tests/fixtures/malibu_thermal_calendar.json $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(FUZZ_TC): $(THIS_DIR)/tests/fuzz_thermal_calendar.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_IOVA): $(THIS_DIR)/tests/test_iova_pinning_coherency.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_DMAF): $(THIS_DIR)/tests/test_dmabuf_fence_faults.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_SME2): $(THIS_DIR)/tests/test_backend_sme2.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_AHB): $(THIS_DIR)/tests/test_android_ahb_nnapi.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_GGML): $(THIS_DIR)/tests/test_ggml_zerocopy_hardening.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_FSB): $(THIS_DIR)/tests/test_fsbench.cpp $(FSB_BIN) $(RR_BIN) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BENCH_BIN): $(THIS_DIR)/tests/bench_heterogeneous.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(MOE_BENCH): $(THIS_DIR)/tools/freesched_moe_bench.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(SMOKE_BIN): $(THIS_DIR)/tools/freesched_dmabuf_smoke.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(VKPR_BIN): $(THIS_DIR)/tools/adreno663_vk_dmabuf_probe.c $(THIS_DIR)/src/fs_vk_adreno_caps.c $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/fs_vk_adreno.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) $(THIS_DIR)/tools/adreno663_vk_dmabuf_probe.c $(THIS_DIR)/src/fs_vk_adreno_caps.c -o $@ $(LDFLAGS)

$(TEST_SPIRV): $(THIS_DIR)/tests/test_adreno663_spirv.c $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/test_adreno663_spirv.o
	$(HOST_CXX) $(BUILD_DIR)/obj/test_adreno663_spirv.o $(LIB) -o $@ $(LDFLAGS)

$(SPIRV_BENCH): $(THIS_DIR)/tools/adreno663_spirv_bench.c $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/adreno663_spirv_bench.o
	$(HOST_CXX) $(BUILD_DIR)/obj/adreno663_spirv_bench.o $(LIB) -o $@ $(LDFLAGS)

$(PC_BIN): $(THIS_DIR)/tools/pocketcoder_run.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(RR_BIN): $(THIS_DIR)/tools/fs_route_replay.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(FSB_BIN): $(THIS_DIR)/tools/fsbench.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(GGML_EX): $(THIS_DIR)/tools/ggml_zerocopy_example.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(SWEEP_BIN): $(THIS_DIR)/tools/fs_coherency_sweep.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_PATCH): $(THIS_DIR)/tests/test_freesched_patch.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -Wpedantic $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_CELL): $(THIS_DIR)/tests/test_cell_router.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(CELL_BENCH): $(THIS_DIR)/tools/fs_cell_bench.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(TEST_LIVE): $(THIS_DIR)/tests/test_live_adapter.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(LIVE_BENCH): $(THIS_DIR)/tools/fs_live_adapter_bench.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(EXP_DIR)/fs_mte.o: $(THIS_DIR)/src/fs_mte.c $(THIS_DIR)/include/freesched/fs_mte.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -DFS_GOV_EXPERIMENTAL=1 -c $< -o $@

$(EXP_DIR)/fs_dmabuf_contpte.o: $(THIS_DIR)/src/fs_dmabuf_contpte.cpp $(THIS_DIR)/include/freesched/fs_dmabuf.h
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -Wpedantic -DFS_GOV_EXPERIMENTAL=1 -c $< -o $@

$(EXP_DIR)/fs_governor.o: $(THIS_DIR)/src/fs_governor.cpp $(THIS_DIR)/include/freesched/fs_governor.h
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -Wpedantic -DFS_GOV_EXPERIMENTAL=1 -c $< -o $@

$(EXP_LIB): $(EXP_OBJS)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(EXP_OBJS)

$(EXP_PATCH): $(THIS_DIR)/tests/test_freesched_patch.cpp $(EXP_LIB) $(THIS_DIR)/include/freesched/fs_mte.h $(THIS_DIR)/include/freesched/fs_dmabuf.h $(THIS_DIR)/include/freesched/fs_governor.h
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -Wpedantic -DFS_GOV_EXPERIMENTAL=1 $< $(EXP_LIB) -o $@ $(LDFLAGS)

$(PROBE_BIN): $(THIS_DIR)/tools/fs_probe.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -Wpedantic $< $(LIB) -o $@ $(LDFLAGS)

$(STB_C_BIN): $(THIS_DIR)/tests/test_stb_headers.c $(THIS_DIR)/single_include/fs_mte.h $(THIS_DIR)/single_include/fs_contpte_heap.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic $(STB_POSIX_FLAGS) -I$(THIS_DIR)/single_include $< -o $@ $(LDFLAGS)

$(STB_CPP_SRC): $(THIS_DIR)/single_include/fs_mte.h $(THIS_DIR)/single_include/fs_contpte_heap.h
	@mkdir -p $(dir $@)
	printf '#define FS_MTE_IMPLEMENTATION\n#include "fs_mte.h"\n#define FS_CONTPTE_HEAP_IMPLEMENTATION\n#include "fs_contpte_heap.h"\nint main(void) { return (fs_mte_granule_align_up(1U) == 16U && fs_dmabuf_align_contpte(1U) == FS_DMABUF_PAGE_CONTPTE) ? 0 : 1; }\n' > $@

$(STB_CPP_BIN): $(STB_CPP_SRC) $(THIS_DIR)/single_include/fs_mte.h $(THIS_DIR)/single_include/fs_contpte_heap.h
	@mkdir -p $(dir $@)
	$(HOST_CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Wpedantic -fno-exceptions -fno-rtti -I$(THIS_DIR)/single_include $< -o $@ $(LDFLAGS)

verify-headers: $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/fs_vk_adreno.h $(THIS_DIR)/include/ggml_freesilicon.h $(THIS_DIR)/include/pocketcoder_runner.h $(THIS_DIR)/include/fs_moe_stream.h $(THIS_DIR)/include/fs_route_replay.h $(THIS_DIR)/include/fs_android_sdk.h $(THIS_DIR)/include/fs_android_ahb_nnapi.h $(THIS_DIR)/include/fs_thermal_calendar.h $(THIS_DIR)/include/fs_iova_pool.h $(THIS_DIR)/include/freehexagon_dsp_abi.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_vk_adreno.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_vk_adreno.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/ggml_freesilicon.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/ggml_freesilicon.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/pocketcoder_runner.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/pocketcoder_runner.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_moe_stream.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_moe_stream.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_route_replay.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_route_replay.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_android_sdk.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_android_sdk.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_android_ahb_nnapi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_android_ahb_nnapi.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_thermal_calendar.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_thermal_calendar.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_iova_pool.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_iova_pool.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_vlut.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_vlut.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_fastrpc.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_fastrpc.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_dsp_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_dsp_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_fh4.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_fh4.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_llm_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_llm_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_hmx_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_hmx_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_v81_hmx_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_v81_hmx_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_v81_tiled_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_v81_tiled_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_vla_abi.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freehexagon_vla_abi.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_vk_adreno_spirv.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_vk_adreno_spirv.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_mte.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_mte.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_dmabuf.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_dmabuf.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_governor.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_governor.h
	$(HOST_CC) -x c -std=c11 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_cell_router.h
	$(HOST_CXX) -x c++ -std=c++17 -pedantic -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched/fs_cell_router.h
	$(THIS_DIR)/scripts/audit-no-async-ring.sh

test: $(TEST_C11) $(TEST_CXX) $(TEST_IQ) $(TEST_VKPR) $(TEST_PC) $(TEST_MOE) $(TEST_RETIRE) $(TEST_RR) $(TEST_ANDROID) $(TEST_AHB) $(TEST_ADV) $(TEST_TC) $(TEST_CS) $(FUZZ_TC) $(TEST_IOVA) $(TEST_DMAF) $(TEST_SME2) $(TEST_FSB) $(TEST_GGML) $(TEST_FH) $(TEST_FHFR) $(TEST_DSP) $(DSP_BENCH) $(TEST_LLM) $(LLM_RUNNER) $(TEST_HMX) $(HMX_BENCH) $(TEST_VLA) $(VLA_BENCH) $(TEST_V81) $(V81_VLA) $(TEST_V81T) $(V81T_VLA) $(FH_LIVE) $(BENCH_BIN) $(MOE_BENCH) $(SMOKE_BIN) $(VKPR_BIN) $(TEST_SPIRV) $(SPIRV_BENCH) $(PC_BIN) $(RR_BIN) $(FSB_BIN) $(GGML_EX) $(SWEEP_BIN) $(TEST_PATCH) $(TEST_CELL) $(CELL_BENCH) $(TEST_LIVE) $(LIVE_BENCH) $(EXP_PATCH) $(PROBE_BIN) $(STB_C_BIN) $(STB_CPP_BIN) twin-test
	FREESCHED_MOCK=1 $(TEST_C11)
	FREESCHED_MOCK=1 $(TEST_CXX)
	FREESCHED_MOCK=1 $(TEST_IQ)
	$(TEST_VKPR)
	$(TEST_FH)
	$(TEST_FHFR)
	$(TEST_DSP)
	$(DSP_BENCH) --transport mock --probe-gdsp --iters 2 --json > /dev/null
	$(TEST_LLM)
	$(LLM_RUNNER) --self-test --json > /dev/null
	$(TEST_HMX)
	$(HMX_BENCH) --self-test > /dev/null
	$(TEST_VLA)
	$(VLA_BENCH) --mock --shapes 256 --warmup 0 --iters 1 --json > /dev/null
	$(TEST_V81)
	$(V81_VLA) --mock --shapes 256 --warmup 0 --iters 1 --json > /dev/null
	$(TEST_V81T)
	$(V81T_VLA) --mock --shapes 256 --warmup 0 --iters 1 --json > /dev/null
	$(FH_LIVE) --mock dual --json
	$(FH_LIVE) --mock single
	$(FH_LIVE) --mock signed-pd
	$(FH_LIVE) --mock enotty
	FREESCHED_MOCK=1 $(TEST_PC)
	FREESCHED_MOCK=1 $(TEST_MOE)
	FREESCHED_MOCK=1 $(TEST_RETIRE)
	FREESCHED_MOCK=1 $(TEST_RR)
	FREESCHED_MOCK=1 $(TEST_ANDROID)
	FREESCHED_MOCK=1 $(TEST_AHB)
	FREESCHED_MOCK=1 $(TEST_ADV)
	FREESCHED_MOCK=1 $(TEST_TC)
	FREESCHED_MOCK=1 $(TEST_CS)
	FREESCHED_MOCK=1 $(FUZZ_TC)
	FREESCHED_MOCK=1 $(TEST_IOVA)
	FREESCHED_MOCK=1 $(TEST_DMAF)
	$(TEST_SME2)
	$(SWEEP_BIN) --mock --profile laguna --min-kib 4 --max-kib 1024 --warmup 1 --iters 2 --json > /dev/null
	FREESCHED_MOCK=1 $(TEST_GGML)
	FSBENCH_BIN=$(FSB_BIN) $(TEST_FSB)
	$(PC_BIN) --bench-synthetic --iters 20
	$(SMOKE_BIN) --profile laguna --json
	$(SMOKE_BIN) --profile malibu --mock --json
	$(GGML_EX) --self-test
	$(SMOKE_BIN) --profile iq9075 --mock --json
	$(VKPR_BIN) --mock --json
	$(TEST_SPIRV)
	$(SPIRV_BENCH) --mock --warmup 1 --iters 2 --batch-dispatches 4 --json
	$(TEST_PATCH)
	$(TEST_CELL)
	$(CELL_BENCH) --sessions 8 --turns 3 --time-scale 0.01 --json > /dev/null
	FREESCHED_MOCK=1 $(TEST_LIVE)
	$(LIVE_BENCH) --mode vulkan-only --mock --smoke --requests 4 --warmup 1 --m 16 --k 64 --n 64 --negative-control --json > /dev/null
	$(LIVE_BENCH) --mode coexec --mock --smoke --requests 4 --warmup 1 --m 16 --k 64 --n 64 --negative-control --json > /dev/null
	$(EXP_PATCH)
	$(STB_C_BIN)
	$(STB_CPP_BIN)
	$(PROBE_BIN) > /dev/null

sanitize:
	@mkdir -p $(BUILD_DIR)/san
	$(HOST_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer -I$(THIS_DIR)/include -c $(THIS_DIR)/src/fs_mte.c -o $(BUILD_DIR)/san/fs_mte.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -c $(THIS_DIR)/src/fs_dmabuf_contpte.cpp -o $(BUILD_DIR)/san/fs_dmabuf_contpte.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -c $(THIS_DIR)/src/fs_governor.cpp -o $(BUILD_DIR)/san/fs_governor.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tests/test_freesched_patch.cpp $(BUILD_DIR)/san/fs_mte.o $(BUILD_DIR)/san/fs_dmabuf_contpte.o $(BUILD_DIR)/san/fs_governor.o -o $(BUILD_DIR)/san/test_freesched_patch $(LDFLAGS)
	$(HOST_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer -DFS_GOV_EXPERIMENTAL=1 -I$(THIS_DIR)/include -c $(THIS_DIR)/src/fs_mte.c -o $(BUILD_DIR)/san/fs_mte_exp.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -DFS_GOV_EXPERIMENTAL=1 -c $(THIS_DIR)/src/fs_dmabuf_contpte.cpp -o $(BUILD_DIR)/san/fs_dmabuf_contpte_exp.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -DFS_GOV_EXPERIMENTAL=1 -c $(THIS_DIR)/src/fs_governor.cpp -o $(BUILD_DIR)/san/fs_governor_exp.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -DFS_GOV_EXPERIMENTAL=1 $(THIS_DIR)/tests/test_freesched_patch.cpp $(BUILD_DIR)/san/fs_mte_exp.o $(BUILD_DIR)/san/fs_dmabuf_contpte_exp.o $(BUILD_DIR)/san/fs_governor_exp.o -o $(BUILD_DIR)/san/test_freesched_patch_exp $(LDFLAGS)
	$(HOST_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Wpedantic $(STB_POSIX_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -I$(THIS_DIR)/single_include $(THIS_DIR)/tests/test_stb_headers.c -o $(BUILD_DIR)/san/test_stb_headers $(LDFLAGS)
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tools/fs_probe.cpp $(BUILD_DIR)/san/fs_mte.o $(BUILD_DIR)/san/fs_dmabuf_contpte.o $(BUILD_DIR)/san/fs_governor.o -o $(BUILD_DIR)/san/fs_probe $(LDFLAGS)
	$(BUILD_DIR)/san/test_freesched_patch
	$(BUILD_DIR)/san/test_freesched_patch_exp
	$(BUILD_DIR)/san/test_stb_headers
	$(BUILD_DIR)/san/fs_probe > /dev/null
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -c $(THIS_DIR)/src/fs_cell_router.cpp -o $(BUILD_DIR)/san/fs_cell_router.o
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tests/test_cell_router.cpp $(BUILD_DIR)/san/fs_cell_router.o -o $(BUILD_DIR)/san/test_cell_router $(LDFLAGS)
	$(BUILD_DIR)/san/test_cell_router
	@mkdir -p $(BUILD_DIR)/san/dmabuf
	@for src in $(CSRCS); do \
		base="$$(basename "$$src" .c)"; \
		$(HOST_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -I$(THIS_DIR)/include -c "$$src" -o "$(BUILD_DIR)/san/dmabuf/$$base.o"; \
	done
	@for src in $(SRCS); do \
		base="$$(basename "$$src" .cpp)"; \
		$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -c "$$src" -o "$(BUILD_DIR)/san/dmabuf/$$base.o"; \
	done
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tests/test_dmabuf_fence_faults.cpp $(BUILD_DIR)/san/dmabuf/*.o -o $(BUILD_DIR)/san/test_dmabuf_fence_faults $(LDFLAGS)
	FREESCHED_MOCK=1 $(BUILD_DIR)/san/test_dmabuf_fence_faults
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tests/test_backend_sme2.cpp $(BUILD_DIR)/san/dmabuf/*.o -o $(BUILD_DIR)/san/test_backend_sme2 $(LDFLAGS)
	$(BUILD_DIR)/san/test_backend_sme2
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(THIS_DIR)/tests/test_calendar_schedule.cpp $(BUILD_DIR)/san/dmabuf/*.o -o $(BUILD_DIR)/san/test_calendar_schedule $(LDFLAGS)
	FREESCHED_MOCK=1 $(BUILD_DIR)/san/test_calendar_schedule

tsan:
	@mkdir -p $(BUILD_DIR)/tsan/dmabuf
	@for src in $(CSRCS); do \
		base="$$(basename "$$src" .c)"; \
		$(HOST_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=thread -I$(THIS_DIR)/include -c "$$src" -o "$(BUILD_DIR)/tsan/dmabuf/$$base.o"; \
	done
	@for src in $(SRCS); do \
		base="$$(basename "$$src" .cpp)"; \
		$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=thread -c "$$src" -o "$(BUILD_DIR)/tsan/dmabuf/$$base.o"; \
	done
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=thread $(THIS_DIR)/tests/test_dmabuf_fence_faults.cpp $(BUILD_DIR)/tsan/dmabuf/*.o -o $(BUILD_DIR)/tsan/test_dmabuf_fence_faults $(LDFLAGS)
	FREESCHED_MOCK=1 $(BUILD_DIR)/tsan/test_dmabuf_fence_faults
	$(HOST_CXX) $(CXXFLAGS) -O1 -g -fsanitize=thread $(THIS_DIR)/tests/test_calendar_schedule.cpp $(BUILD_DIR)/tsan/dmabuf/*.o -o $(BUILD_DIR)/tsan/test_calendar_schedule $(LDFLAGS)
	FREESCHED_MOCK=1 $(BUILD_DIR)/tsan/test_calendar_schedule

tla-check:
	$(THIS_DIR)/scripts/verify-tla.sh

tla-conform:
	$(THIS_DIR)/scripts/verify-tla.sh --conform

smoke: $(SMOKE_BIN)
	$(SMOKE_BIN) --profile laguna --json

twin-test: $(BENCH_BIN) $(RR_BIN) $(FSB_BIN)
	FS_BUILD_DIR=$(BUILD_DIR) FS_REQUIRE_BINARIES=1 python3 -m unittest discover -s $(THIS_DIR)/tests -p 'test_*.py' -v

android-arm64:
	@if [ -z "$(ANDROID_NDK_ROOT)" ]; then \
		echo "ERROR: set NDK or ANDROID_NDK_HOME to your Android NDK path" >&2; \
		exit 1; \
	fi
	@set -e; \
	TOOLCHAIN="$$(ls -d "$(ANDROID_NDK_ROOT)"/toolchains/llvm/prebuilt/* 2>/dev/null | head -n 1)"; \
	if [ -z "$$TOOLCHAIN" ] || [ ! -x "$$TOOLCHAIN/bin/aarch64-linux-android$(ANDROID_API)-clang++" ]; then \
		echo "ERROR: Android NDK clang++ not found under $(ANDROID_NDK_ROOT)" >&2; \
		exit 1; \
	fi; \
	CXX="$$TOOLCHAIN/bin/aarch64-linux-android$(ANDROID_API)-clang++"; \
	CC="$$TOOLCHAIN/bin/aarch64-linux-android$(ANDROID_API)-clang"; \
	AR="$$TOOLCHAIN/bin/llvm-ar"; \
	AFLAGS="-std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti $(INCS) -fPIE"; \
	ACFLAGS="$(CFLAGS) -fPIE"; \
	ALDFLAGS="-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384 -pie -static-libstdc++ -lm -ldl"; \
	mkdir -p "$(ANDROID_BUILD)/obj"; \
	for src in $(ANDROID_SRCS); do \
		base="$$(basename "$$src" .cpp)"; \
		echo "  NDK CXX $$base.o"; \
		"$$CXX" $$AFLAGS -c "$$src" -o "$(ANDROID_BUILD)/obj/$$base.o"; \
	done; \
	for src in $(ANDROID_CSRCS); do \
		base="$$(basename "$$src" .c)"; \
		echo "  NDK CC $$base.o"; \
		"$$CC" $$ACFLAGS -c "$$src" -o "$(ANDROID_BUILD)/obj/$$base.o"; \
	done; \
	"$$AR" rcs "$(ANDROID_BUILD)/libfreesched_wedge.a" $(ANDROID_OBJS); \
	echo "  NDK LINK $(ANDROID_BUILD)/fs_route_replay"; \
	"$$CXX" $$AFLAGS "$(THIS_DIR)/tools/fs_route_replay.cpp" "$(ANDROID_BUILD)/libfreesched_wedge.a" -o "$(ANDROID_BUILD)/fs_route_replay" $$ALDFLAGS; \
	echo "  NDK LINK $(ANDROID_BUILD)/fsbench"; \
	"$$CXX" $$AFLAGS "$(THIS_DIR)/tools/fsbench.cpp" "$(ANDROID_BUILD)/libfreesched_wedge.a" -o "$(ANDROID_BUILD)/fsbench" $$ALDFLAGS

bench: $(BENCH_BIN) $(MOE_BENCH)
	FREESCHED_MOCK=1 $(BENCH_BIN)
	$(MOE_BENCH) --experts 80 --expert-kib 256 --steps 120
	$(THIS_DIR)/twin/freesilicon-twin bench --freesched 2000

audit:
	$(THIS_DIR)/scripts/clean-room-audit.sh

verify: verify-headers test bench audit

clean:
	rm -rf $(BUILD_DIR)
