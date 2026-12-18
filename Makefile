# LoomInfer Unified Build, Test, Serve, Package & Pre-Push Makefile
# Works identically on Linux / WSL2 (NVIDIA CUDA SM120 / CPU) and macOS (Apple Silicon Metal 4).

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  BUILD_DIR     ?= build_mac
  CMAKE_FLAGS   ?= -DCMAKE_BUILD_TYPE=Release
  LIB_PATH_VAR  := DYLD_LIBRARY_PATH
  LIB_PATH_VAL  := $(CURDIR)/$(BUILD_DIR)
  CTEST_ENV     := MTL_DEBUG_LAYER=1
  CUBIN_AUDIT   :=
  JOBS          := $(shell sysctl -n hw.ncpu 2>/dev/null || echo 8)
else
  BUILD_DIR     ?= build
  ifneq ($(wildcard /usr/local/cuda/bin/nvcc),)
    export PATH := /usr/local/cuda/bin:$(PATH)
  endif
  HAS_NVCC      := $(shell PATH="$(PATH)" command -v nvcc >/dev/null 2>&1 && echo 1 || echo 0)
  ifeq ($(HAS_NVCC),1)
    CMAKE_FLAGS ?= -DCMAKE_BUILD_TYPE=Release -DLOOM_ENABLE_CUDA=ON
    CUBIN_AUDIT := --cubin-audit $(BUILD_DIR)/libloom_device_ops.so
  else
    CMAKE_FLAGS ?= -DCMAKE_BUILD_TYPE=Release -DLOOM_ENABLE_CUDA=OFF
    CUBIN_AUDIT :=
  endif
  LIB_PATH_VAR  := LD_LIBRARY_PATH
  LIB_PATH_VAL  := $(shell PATH="$(PATH)" LOOM_BUILD_DIR="$(BUILD_DIR)" bash -c 'source ./scripts/_env.sh && loom_discover_lib_paths')
  CTEST_ENV     :=
  JOBS          := $(shell nproc 2>/dev/null || echo 8)
endif
CMAKE_GEN     := $(if $(shell command -v ninja 2>/dev/null),-G Ninja,)

PORT         ?= 8080
CONFIG       ?=
DEVICE       ?=
HOST         ?= 127.0.0.1
DRAFT_K      ?= auto
QUANT        ?=
API_KEY      ?=
VRAM_BUDGET  ?=
RAM_BUDGET   ?=
L3_CACHE_DIR ?=
STEPS        ?= 32
C11_CC       := $(shell command -v clang 2>/dev/null || command -v gcc 2>/dev/null || echo cc)

.PHONY: help doctor configure build build-cpp build-rust test test-cpp test-rust test-scripts smoke-api lint kernel-standalone pre-push package serve serve-dummy bench clean

help:
	@echo "LoomInfer Developer Workflow ($(UNAME_S) -> $(BUILD_DIR)):"
	@echo ""
	@echo "  make doctor                           Check local toolchain, GPU/CUDA/Metal libs & local models"
	@echo "  make build                            Configure + build C++/GPU runtime & Rust loom-server"
	@echo "  make test                             Run all C++ CTest + Rust + script regression tests"
	@echo "  make test-scripts                     Run installer, HTTP/SSE smoke, Quickstart & low-VRAM regression suites"
	@echo "  make smoke-api                        Run live HTTP/SSE protocol smoke test (OpenAI, Pi, Codex, Claude Code)"
	@echo "  make lint                             Run C11 header firewall + perf_lint + cubin-audit + clippy"
	@echo "  make pre-push                         Full contributor gate before git push (lint + build + test + standalone kernels)"
	@echo "  make package                          Build self-contained relocatable binary tarball in dist/"
	@echo "  make serve-dummy [PORT=8080]          Launch <1s synthetic API server (0 model weights needed)"
	@echo "  make serve MODEL=/path/to/hf-model    Launch loom-server (PORT=8080 DRAFT_K=auto [QUANT=fp8] [API_KEY=k] [CONFIG=loom.toml] [DEVICE=0] [VRAM_BUDGET=N] [RAM_BUDGET=N] [L3_CACHE_DIR=dir])"
	@echo "  make bench MODEL=/path/to/hf-model    Run loom-verify throughput & speculative parity check ([STEPS=32] [QUANT=fp8] [VRAM_BUDGET=N] [RAM_BUDGET=N] [L3_CACHE_DIR=dir])"
	@echo "  make clean                            Remove build directories and Rust target/"
	@echo ""
	@echo "Turnkey Scripts: ./scripts/doctor.sh · ./scripts/serve.sh · ./scripts/bench.sh · ./scripts/smoke_api.sh · ./scripts/package_release.sh"

doctor:
	@./scripts/doctor.sh

configure:
	cmake -S . -B $(BUILD_DIR) $(CMAKE_GEN) $(CMAKE_FLAGS)

build-cpp:
	@if [ ! -f "$(BUILD_DIR)/CMakeCache.txt" ]; then $(MAKE) configure; fi
	cmake --build $(BUILD_DIR) -j $(JOBS)

build-rust: build-cpp
	LOOM_BUILD_DIR=$(CURDIR)/$(BUILD_DIR) cargo build --release --locked --manifest-path Cargo.toml

build: build-cpp build-rust

test-cpp:
	@if [ ! -f "$(BUILD_DIR)/CMakeCache.txt" ]; then \
	  cmake -S . -B $(BUILD_DIR) $(CMAKE_GEN) $(CMAKE_FLAGS) -DLOOM_BUILD_TESTS=ON; \
	elif ! grep -q '^LOOM_BUILD_TESTS:BOOL=ON$$' "$(BUILD_DIR)/CMakeCache.txt"; then \
	  cmake -S . -B $(BUILD_DIR) $(CMAKE_FLAGS) -DLOOM_BUILD_TESTS=ON; \
	fi
	cmake --build $(BUILD_DIR) -j $(JOBS)
	$(LIB_PATH_VAR)=$(LIB_PATH_VAL) $(CTEST_ENV) ctest --test-dir $(BUILD_DIR) --output-on-failure --no-tests=error

test-rust: build-cpp
	$(LIB_PATH_VAR)=$(LIB_PATH_VAL) LOOM_BUILD_DIR=$(CURDIR)/$(BUILD_DIR) RUSTFLAGS="-D warnings" cargo test --workspace

test-scripts:
	python3 tests/test_install_script.py
	python3 tests/test_smoke_api.py
	python3 tests/test_readme_quickstart.py
	python3 tests/test_qwen4_low_vram_spec.py

test:
	$(MAKE) test-cpp
	$(MAKE) test-rust
	$(MAKE) test-scripts

smoke-api: build
	LOOM_BUILD_DIR=$(CURDIR)/$(BUILD_DIR) ./scripts/smoke_api.sh --no-auto-build

lint: build-cpp
	for h in runtime/include/loom.h kernels/include/*.h; do $(C11_CC) -x c -std=c11 -Wall -Wextra -Werror -pedantic -Wno-unused-function -fsyntax-only -Iruntime/include -Ikernels/include "$$h" || exit 1; done
	python3 scripts/perf_lint.py --self-test
	python3 scripts/perf_lint.py $(CUBIN_AUDIT)
	LOOM_BUILD_DIR=$(CURDIR)/$(BUILD_DIR) cargo clippy --workspace --all-targets -- -D warnings

kernel-standalone:
	@set -eu; \
	build_dir=$$(mktemp -d "$${TMPDIR:-/tmp}/loom-kbuild.XXXXXXXX"); \
	trap 'rm -rf "$$build_dir"' EXIT; \
	cmake -S kernels -B "$$build_dir" $(CMAKE_GEN) $(CMAKE_FLAGS); \
	cmake --build "$$build_dir" -j $(JOBS)

pre-push: lint test kernel-standalone
	@echo ""
	@echo "[loominfer] pre-push gate PASSED! Review 'git status' before pushing."

package:
	./scripts/package_release.sh

serve-dummy: build
	$(LIB_PATH_VAR)=$(LIB_PATH_VAL) ./target/release/loom-server \
		--dummy-weights --host "$(HOST)" --port "$(PORT)" \
		$(if $(API_KEY),--api-key "$(API_KEY)",) \
		$(if $(CONFIG),--config "$(CONFIG)",) \
		$(if $(DEVICE),--device "$(DEVICE)",)

serve: build
	@if [ -z "$(MODEL)" ]; then \
		echo "Usage: make serve MODEL=/path/to/hf-model [PORT=8080] [DRAFT_K=auto] [QUANT=fp8] [API_KEY=k] [CONFIG=loom.toml] [DEVICE=0] [VRAM_BUDGET=N] [RAM_BUDGET=N] [L3_CACHE_DIR=dir]"; \
		exit 2; \
	fi
	$(if $(filter Darwin,$(UNAME_S)),MTL_DEBUG_LAYER=0,) \
	$(if $(L3_CACHE_DIR),LOOM_L3_CACHE_DIR="$(L3_CACHE_DIR)",) $(LIB_PATH_VAR)=$(LIB_PATH_VAL) \
		./target/release/loom-server "$(MODEL)" \
		--host "$(HOST)" --port "$(PORT)" --draft-k "$(DRAFT_K)" \
		$(if $(QUANT),--quant "$(QUANT)",) \
		$(if $(API_KEY),--api-key "$(API_KEY)",) \
		$(if $(CONFIG),--config "$(CONFIG)",) \
		$(if $(DEVICE),--device "$(DEVICE)",) \
		$(if $(VRAM_BUDGET),--vram-budget "$(VRAM_BUDGET)",) \
		$(if $(RAM_BUDGET),--ram-budget "$(RAM_BUDGET)",)

bench: build-cpp
	@if [ -z "$(MODEL)" ]; then \
		echo "Usage: make bench MODEL=/path/to/hf-model [STEPS=32] [QUANT=fp8] [VRAM_BUDGET=N] [RAM_BUDGET=N] [L3_CACHE_DIR=dir]"; \
		exit 2; \
	fi
	$(if $(filter Darwin,$(UNAME_S)),MTL_DEBUG_LAYER=0,) \
	$(if $(L3_CACHE_DIR),LOOM_L3_CACHE_DIR="$(L3_CACHE_DIR)",) \
		$(if $(QUANT),LOOM_QWEN4_DENSE_QUANT="$(QUANT)",) \
		$(if $(VRAM_BUDGET),LOOM_VRAM_BUDGET_GIB="$(VRAM_BUDGET)",) \
		$(if $(RAM_BUDGET),LOOM_RAM_BUDGET_GIB="$(RAM_BUDGET)",) \
		$(LIB_PATH_VAR)=$(LIB_PATH_VAL) \
		./$(BUILD_DIR)/loom-verify --model-dir "$(MODEL)" --max-layers 0 --gen-steps "$(STEPS)" --verify-spec-exact

clean:
	rm -rf build build_mac build_cpu build_release build_release_mac build_release_cpu build_release_native target
