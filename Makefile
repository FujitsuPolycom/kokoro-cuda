# Makefile for kokoro-cuda
#
# Pure CUDA Driver API (dlopen("libcuda.so.1")) engine for Kokoro-82M.
# Zero libcudart, libcudnn, libcublas, libcufft, or TensorRT link dependencies.
#
# Examples:
#   make                                  # Native multi-arch fatbin (SM80..SM120 + PTX)
#   make ARCH=sm_87                       # Compact single-arch Jetson Orin binary (~266 KiB)
#   make ARCH=sm_87 CXX=aarch64-linux-gnu-g++  # Cross-compile for Jetson Orin on x86_64
#   make ARCHS="80 86 89 90"              # Custom multi-arch set (highest arch adds +PTX)

NVCC     ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX      ?= g++
PYTHON   ?= python3
BUILD    ?= build

# Default multi-arch SM list (Ampere, Orin, Ada, Hopper, Blackwell) + PTX on highest arch
ARCHS    ?= 80 86 87 89 90 120
# Optional single-architecture override (e.g. ARCH=sm_87 for ultra-compact cubin)
ARCH     ?=

NVCC_FLAGS ?= -O3 --use_fast_math
CXXFLAGS   ?= -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter

LIB_OUT    := $(BUILD)/libkokoro_cuda.so
CLI_OUT    := $(BUILD)/kokoro-cli
FATBIN_HDR := $(BUILD)/kokoro_cuda_fatbin.h

ifneq ($(strip $(ARCH)),)
  MODULE_BIN  := $(BUILD)/kokoro_cuda_$(ARCH).cubin
  NVCC_TARGET := -cubin -arch=$(ARCH)
else
  MODULE_BIN  := $(BUILD)/kokoro_cuda.fatbin
  LAST_ARCH   := $(lastword $(ARCHS))
  GENCODE     := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) \
                 -gencode arch=compute_$(LAST_ARCH),code=compute_$(LAST_ARCH)
  NVCC_TARGET := --fatbin $(GENCODE)
endif

.PHONY: all lib cli clean info

all: lib cli

lib: $(LIB_OUT)

cli: $(CLI_OUT)

$(BUILD):
	@mkdir -p $(BUILD)

$(MODULE_BIN): csrc/kokoro_cuda.cu | $(BUILD)
	$(NVCC) $(NVCC_TARGET) $(NVCC_FLAGS) -o $@ $<

# Embed compiled cubin/fatbin as a 16-byte-aligned C array (zero external tools beyond python3)
$(FATBIN_HDR): $(MODULE_BIN)
	$(PYTHON) -c 'import pathlib, sys; \
data = pathlib.Path(sys.argv[1]).read_bytes(); \
lines = ["/* Auto-generated from " + sys.argv[1] + " - do not edit */", \
         "#ifndef KOKORO_CUDA_FATBIN_H", "#define KOKORO_CUDA_FATBIN_H", \
         "#include <stddef.h>", \
         "alignas(16) static const unsigned char kokoro_cuda_module_data[] = {"]; \
lines += ["  " + ", ".join(f"0x{b:02x}" for b in data[i:i+16]) + "," for i in range(0, len(data), 16)]; \
lines += ["};", f"static const size_t kokoro_cuda_module_size = {len(data)}ULL;", "#endif"]; \
pathlib.Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8")' $< $@

$(LIB_OUT): csrc/kokoro_cuda_host.cpp include/kokoro_cuda.h $(FATBIN_HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) -fPIC -shared -Iinclude -I$(BUILD) -o $@ csrc/kokoro_cuda_host.cpp -ldl

$(CLI_OUT): csrc/kokoro_cli.cpp include/kokoro_cuda.h $(LIB_OUT) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -o $@ csrc/kokoro_cli.cpp -L$(BUILD) -lkokoro_cuda -Wl,-rpath,'$$ORIGIN' -ldl

info:
	@echo "NVCC       = $(NVCC)"
	@echo "CXX        = $(CXX)"
	@echo "MODULE_BIN = $(MODULE_BIN)"
	@echo "TARGET     = $(NVCC_TARGET)"
	@echo "LIB_OUT    = $(LIB_OUT)"
	@echo "CLI_OUT    = $(CLI_OUT)"

clean:
	rm -rf $(BUILD)
