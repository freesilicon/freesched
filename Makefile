HOST_CC  ?= clang
HOST_CXX ?= clang++
HOST_AR  ?= ar

THIS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR := $(THIS_DIR)/build

INCS := -I$(THIS_DIR)/include -I$(THIS_DIR)/src
CFLAGS   := -std=c11 -O2 -Wall -Wextra -Werror -I$(THIS_DIR)/include
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti $(INCS)
LDFLAGS  := -lm -lpthread
ifeq ($(shell uname -s),Linux)
LDFLAGS  += -ldl
endif

OPENBUENOS_DIR ?=
ifneq ($(OPENBUENOS_DIR),)
OB_LIB := $(firstword $(wildcard $(OPENBUENOS_DIR)/build/host/libopenbuenos.a $(OPENBUENOS_DIR)/build/linux-arm64/libopenbuenos.a $(OPENBUENOS_DIR)/build/libopenbuenos.a))
ifeq ($(OB_LIB),)
$(error OPENBUENOS_DIR=$(OPENBUENOS_DIR) specified but libopenbuenos.a not found)
endif
CXXFLAGS += -DFREESCHED_HAVE_LIBOPENBUENOS=1 -I$(OPENBUENOS_DIR)/include
LDFLAGS  := $(OB_LIB) $(LDFLAGS)
endif

SRCS := \
	$(THIS_DIR)/src/fs_topology.cpp \
	$(THIS_DIR)/src/fs_dmabuf.cpp \
	$(THIS_DIR)/src/fs_router.cpp \
	$(THIS_DIR)/src/fs_executor.cpp \
	$(THIS_DIR)/src/fs_backend_openbuenos.cpp \
	$(THIS_DIR)/src/fs_backend_vulkan_dmabuf.cpp \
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
	$(THIS_DIR)/src/fs_profile_loader.cpp

HDRS := \
	$(THIS_DIR)/include/freesched.h \
	$(THIS_DIR)/include/ggml_freesilicon.h \
	$(THIS_DIR)/include/pocketcoder_runner.h \
	$(THIS_DIR)/include/fs_moe_stream.h \
	$(THIS_DIR)/include/fs_route_replay.h \
	$(THIS_DIR)/include/fs_android_sdk.h \
	$(THIS_DIR)/include/fs_profile_loader.h \
	$(THIS_DIR)/src/fs_internal.h

OBJS := $(patsubst $(THIS_DIR)/src/%.cpp,$(BUILD_DIR)/obj/%.o,$(SRCS))

LIB        := $(BUILD_DIR)/libfreesched.a
TEST_C11   := $(BUILD_DIR)/test_c11_abi
TEST_CXX   := $(BUILD_DIR)/test_freesched
TEST_PC    := $(BUILD_DIR)/test_pocketcoder
TEST_MOE   := $(BUILD_DIR)/test_moe_stream
TEST_RETIRE:= $(BUILD_DIR)/test_slot_retirement
TEST_RR    := $(BUILD_DIR)/test_route_replay
TEST_ANDROID := $(BUILD_DIR)/test_android_sdk
TEST_ADV     := $(BUILD_DIR)/test_adversarial
TEST_FSB   := $(BUILD_DIR)/test_fsbench
BENCH_BIN  := $(BUILD_DIR)/bench_heterogeneous
MOE_BENCH  := $(BUILD_DIR)/freesched_moe_bench
SMOKE_BIN  := $(BUILD_DIR)/freesched_dmabuf_smoke
PC_BIN     := $(BUILD_DIR)/pocketcoder-run
RR_BIN     := $(BUILD_DIR)/fs_route_replay
FSB_BIN    := $(BUILD_DIR)/fsbench

ANDROID_API      ?= 29
ANDROID_NDK_ROOT := $(if $(NDK),$(NDK),$(ANDROID_NDK_HOME))
ANDROID_BUILD    := $(BUILD_DIR)/android-arm64
ANDROID_SRCS     := \
	$(THIS_DIR)/src/fs_topology.cpp \
	$(THIS_DIR)/src/fs_fspack.cpp \
	$(THIS_DIR)/src/fs_moe_stream.cpp \
	$(THIS_DIR)/src/fs_route_replay.cpp \
	$(THIS_DIR)/src/fs_android_sdk.cpp \
	$(THIS_DIR)/src/fs_profile_loader.cpp
ANDROID_OBJS     := $(patsubst $(THIS_DIR)/src/%.cpp,$(ANDROID_BUILD)/obj/%.o,$(ANDROID_SRCS))

.PHONY: all lib test twin-test smoke bench verify-headers audit verify android-arm64 clean

all: lib $(TEST_C11) $(TEST_CXX) $(TEST_PC) $(TEST_MOE) $(TEST_RETIRE) $(TEST_RR) $(TEST_ANDROID) $(TEST_ADV) $(TEST_FSB) $(BENCH_BIN) $(MOE_BENCH) $(SMOKE_BIN) $(PC_BIN) $(RR_BIN) $(FSB_BIN)

lib: $(LIB)

$(BUILD_DIR)/obj/%.o: $(THIS_DIR)/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(OBJS)

$(TEST_C11): $(THIS_DIR)/tests/test_c11_abi.c $(LIB) $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/ggml_freesilicon.h $(THIS_DIR)/include/pocketcoder_runner.h $(THIS_DIR)/include/fs_moe_stream.h $(THIS_DIR)/include/fs_route_replay.h $(THIS_DIR)/include/fs_android_sdk.h $(THIS_DIR)/include/fs_profile_loader.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(CFLAGS) -c $< -o $(BUILD_DIR)/obj/test_c11_abi.o
	$(HOST_CXX) $(BUILD_DIR)/obj/test_c11_abi.o $(LIB) -o $@ $(LDFLAGS)

$(TEST_CXX): $(THIS_DIR)/tests/test_freesched.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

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

$(PC_BIN): $(THIS_DIR)/tools/pocketcoder_run.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(RR_BIN): $(THIS_DIR)/tools/fs_route_replay.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

$(FSB_BIN): $(THIS_DIR)/tools/fsbench.cpp $(LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

verify-headers: $(THIS_DIR)/include/freesched.h $(THIS_DIR)/include/ggml_freesilicon.h $(THIS_DIR)/include/pocketcoder_runner.h $(THIS_DIR)/include/fs_moe_stream.h $(THIS_DIR)/include/fs_route_replay.h $(THIS_DIR)/include/fs_android_sdk.h $(THIS_DIR)/include/fs_profile_loader.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/freesched.h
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
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_profile_loader.h
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/include $(THIS_DIR)/include/fs_profile_loader.h
	$(THIS_DIR)/scripts/audit-no-async-ring.sh

test: $(TEST_C11) $(TEST_CXX) $(TEST_PC) $(TEST_MOE) $(TEST_RETIRE) $(TEST_RR) $(TEST_ANDROID) $(TEST_ADV) $(TEST_FSB) $(BENCH_BIN) $(MOE_BENCH) $(SMOKE_BIN) $(PC_BIN) $(RR_BIN) $(FSB_BIN) twin-test
	FREESCHED_MOCK=1 $(TEST_C11)
	FREESCHED_MOCK=1 $(TEST_CXX)
	FREESCHED_MOCK=1 $(TEST_PC)
	FREESCHED_MOCK=1 $(TEST_MOE)
	FREESCHED_MOCK=1 $(TEST_RETIRE)
	FREESCHED_MOCK=1 $(TEST_RR)
	FREESCHED_MOCK=1 $(TEST_ANDROID)
	FREESCHED_MOCK=1 $(TEST_ADV)
	FSBENCH_BIN=$(FSB_BIN) $(TEST_FSB)
	$(PC_BIN) --bench-synthetic --iters 20
	$(SMOKE_BIN) --profile laguna --json
	$(SMOKE_BIN) --profile malibu --mock --json

smoke: $(SMOKE_BIN)
	$(SMOKE_BIN) --profile laguna --json

twin-test: $(BENCH_BIN) $(RR_BIN) $(FSB_BIN)
	FS_BUILD_DIR=$(BUILD_DIR) FS_REQUIRE_BINARIES=1 python3 -m unittest discover -s $(THIS_DIR)/tests -p 'test_*.py' -v

android-arm64:
	@if [ -z "$(ANDROID_NDK_ROOT)" ]; then \
		echo "ERROR: set NDK or ANDROID_NDK_HOME to your Android NDK path" >&2; \
		exit 1; \
	fi
	@TOOLCHAIN="$$(ls -d "$(ANDROID_NDK_ROOT)"/toolchains/llvm/prebuilt/* 2>/dev/null | head -n 1)"; \
	if [ -z "$$TOOLCHAIN" ] || [ ! -x "$$TOOLCHAIN/bin/aarch64-linux-android$(ANDROID_API)-clang++" ]; then \
		echo "ERROR: Android NDK clang++ not found under $(ANDROID_NDK_ROOT)" >&2; \
		exit 1; \
	fi; \
	CXX="$$TOOLCHAIN/bin/aarch64-linux-android$(ANDROID_API)-clang++"; \
	AR="$$TOOLCHAIN/bin/llvm-ar"; \
	AFLAGS="-std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti $(INCS) -fPIE"; \
	ALDFLAGS="-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384 -pie -static-libstdc++ -lm -ldl"; \
	mkdir -p "$(ANDROID_BUILD)/obj"; \
	for src in $(ANDROID_SRCS); do \
		base="$$(basename "$$src" .cpp)"; \
		echo "  NDK CXX $$base.o"; \
		"$$CXX" $$AFLAGS -c "$$src" -o "$(ANDROID_BUILD)/obj/$$base.o"; \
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
