# =============================================================================
# Makefile — N-body CUDA reproduction.
# -----------------------------------------------------------------------------
# Targets:
#   make cpu        - host-only single-thread baseline
#   make naive      - GPU V1 (global memory only)
#   make tiled      - GPU V2 (Listings 31-1..31-3, shared-memory tile)
#   make unrolled   - GPU V3 (V2 + #pragma unroll on the inner loop)
#   make all        - all four
#   make clean      - remove all build artifacts
#
# Override at the command line, e.g.:
#   make all ARCH=sm_86          # Ampere   (RTX 3060/3070/3080/3090)
#   make all ARCH=sm_89          # Ada      (RTX 4070/4080/4090)
#   make all ARCH=sm_90          # Hopper   (H100)
#   make all ARCH=sm_75          # Turing   (T4 / RTX 20xx) -- default
# =============================================================================

ARCH      ?= sm_75
NVCC      ?= nvcc
CXX       ?= g++

# -diag-suppress=1556 silences a benign nvcc warning about the
# `extern __shared__ float4 shPosition[]` declaration appearing in two
# device functions of the same TU (kept that way on purpose so the V2
# kernel reads exactly like Listings 31-2 and 31-3 in GPU Gems 3).
NVCCFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -O3 \
             --use_fast_math -lineinfo -diag-suppress=1556
CXXFLAGS   = -O3 -std=c++17 -Wall -Wextra

SRC = src

.PHONY: all cpu naive tiled unrolled clean

all: cpu naive tiled unrolled

cpu: nbody_cpu

nbody_cpu: $(SRC)/nbody_cpu.cpp $(SRC)/common.h
	$(CXX) $(CXXFLAGS) $(SRC)/nbody_cpu.cpp -o nbody_cpu

# -----------------------------------------------------------------------------
# GPU executables. main.cu is compiled THREE times, each with a different
# -DVARIANT_* macro and linked against just the kernel TUs it needs.
# -----------------------------------------------------------------------------
naive: nbody_naive

nbody_naive: $(SRC)/main.cu $(SRC)/nbody_gpu_naive.cu $(SRC)/integrator.cu $(SRC)/common.h
	$(NVCC) $(NVCCFLAGS) -DVARIANT_NAIVE \
	    $(SRC)/main.cu $(SRC)/nbody_gpu_naive.cu $(SRC)/integrator.cu \
	    -o nbody_naive

tiled: nbody_tiled

nbody_tiled: $(SRC)/main.cu $(SRC)/nbody_gpu_tiled.cu $(SRC)/integrator.cu $(SRC)/common.h
	$(NVCC) $(NVCCFLAGS) -DVARIANT_TILED \
	    $(SRC)/main.cu $(SRC)/nbody_gpu_tiled.cu $(SRC)/integrator.cu \
	    -o nbody_tiled

unrolled: nbody_unrolled

nbody_unrolled: $(SRC)/main.cu $(SRC)/nbody_gpu_unrolled.cu $(SRC)/integrator.cu $(SRC)/common.h
	$(NVCC) $(NVCCFLAGS) -DVARIANT_UNROLLED \
	    $(SRC)/main.cu $(SRC)/nbody_gpu_unrolled.cu $(SRC)/integrator.cu \
	    -o nbody_unrolled

clean:
	rm -f nbody_cpu nbody_naive nbody_tiled nbody_unrolled
	rm -f *.o
