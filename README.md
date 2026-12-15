# Fast N-Body Simulation with CUDA

CUDA C++ reproduction of the GPU Gems 3 N-body study: a shared-memory tiled force kernel that sustains **2.36 TFLOPS on an RTX 3050**, **408x** a single-threaded CPU baseline.

---

## What it is

A from-scratch reproduction of Nyland, Harris & Prins, *Fast N-Body Simulation
with CUDA* (**GPU Gems 3, Chapter 31**, NVIDIA, 2007), benchmarked on modern
Ampere hardware. It implements the all-pairs O(N²) gravitational force
evaluation four ways and measures how each optimization moves the bottleneck:

| Variant        | Source                       | Idea                                                                      |
|----------------|------------------------------|---------------------------------------------------------------------------|
| CPU baseline   | `src/nbody_cpu.cpp`          | Single-threaded `g++ -O3` reference.                                      |
| V1 naive       | `src/nbody_gpu_naive.cu`     | One thread per body; every `pos[j]` read goes to global memory.          |
| V2 tiled       | `src/nbody_gpu_tiled.cu`     | Chapter Listings 31-1 to 31-3: p-body tiles staged in shared memory.     |
| V3 unrolled    | `src/nbody_gpu_unrolled.cu`  | V2 plus `#pragma unroll` (default factor 4) on the inner tile loop.       |

All variants share a symplectic **kick-drift-kick leapfrog (Verlet) integrator**
(`src/integrator.cu`), float4 body storage (xyz position + mass in `.w`), and
Plummer softening (eps² = 1e-3) so the self-interaction term needs no branch.

## Results

Measured on an **NVIDIA RTX 3050 8 GB (Ampere, sm_86)**, FP32,
`-O3 --use_fast_math`, 100 timed steps after 10 warm-up steps, timed with CUDA
events. GFLOPS use the GPU Gems convention of 20 FLOPs per pairwise
interaction. Raw data: [`results/results.csv`](results/results.csv).

| Metric                                             | Result                                   |
|----------------------------------------------------|------------------------------------------|
| Peak sustained throughput (V2/V3, N = 32,768, p = 128) | **2.36 TFLOPS** (~26% of 9.1 TFLOPS FP32 peak) |
| GPU vs. single-threaded CPU at N = 8,192           | **408x** (2,230 vs. 5.47 GFLOPS)         |
| Tiled (V2) vs. naive (V1), best block size per N   | **1.23x - 2.25x** across N = 1,024 - 32,768 |
| Unrolled (V3) vs. tiled (V2)                        | **< 0.05%** difference at every (N, p)   |

![GFLOPS vs N](plots/gflops_vs_N.png)

| Speed-up over V1 at N = 16,384 | Block-size sensitivity at N = 16,384 |
|:---:|:---:|
| ![Speed-up bar chart](plots/speedup_bar.png) | ![GFLOPS vs block size](plots/gflops_vs_block.png) |

### What the numbers say

- **Tiling still wins, but by less than in 2007.** The chapter reports roughly
  an order-of-magnitude gap between naive and tiled on the 8800 GTX, which had
  no general-purpose data cache. On Ampere the L1/L2 hierarchy already absorbs
  much of V1's redundant traffic (every thread in a warp reads the same
  j-body in lock-step), so the gap narrows to 1.23x - 2.25x.
- **Explicit unrolling no longer helps.** With `-O3 --use_fast_math`, nvcc
  already schedules the V2 inner loop into FMA-dominated SASS; `#pragma unroll 4`
  reorders the same instructions and changes throughput by under 0.05%.
- **The best block size drifts with N** (p = 128 at small N, 512 at
  N = 8,192 - 16,384, back to 128 at 32,768), so a production kernel would want
  a runtime selector rather than the classic "p = 256 is always best" rule.

### Profiling with Nsight Compute

`bench/run_nsight.sh` writes `results/ncu_{naive,tiled,unrolled}.txt`. Useful
metrics for following the bottleneck from V1 to V2 to V3:

| Metric                                                  | What it shows                 |
|---------------------------------------------------------|-------------------------------|
| `dram__throughput.avg.pct_of_peak_sustained_elapsed`    | DRAM bandwidth utilization    |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`        | Global-memory load traffic    |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`  | Shared-memory load traffic    |
| `smsp__sass_thread_inst_executed_op_fp32_pred_on.sum`   | FP32 instructions executed    |
| `smsp__inst_executed_pipe_fma.sum`                      | FMA pipe utilization          |
| `sm__warps_active.avg.pct_of_peak_sustained_active`     | Achieved occupancy            |

## How shared-memory tiling works

In the naive kernel each of the N threads reads all N bodies from global
memory, so global traffic is **O(N²)**. The tiled kernel splits the j-loop into
tiles of p = `blockDim.x` bodies:

1. Each thread in a block loads **one** body of the current tile into
   `__shared__ float4 shPosition[p]`.
2. `__syncthreads()` makes the whole tile visible.
3. Every thread accumulates its interaction with all p bodies from shared
   memory (low latency, no DRAM traffic).
4. A second `__syncthreads()` keeps the next tile load from overwriting data
   still being read.

Each body fetched from global memory is now reused by p threads, cutting global
reads from **O(N²) to O(N²/p)** and shifting the kernel from memory-bound
toward compute-bound.

## Tech stack

- **CUDA C++** (nvcc, shared memory, CUDA events, Nsight Compute)
- **C++17** (host driver and CPU baseline)
- **Python + Matplotlib** (benchmark plots)
- Bash (benchmark sweep scripts), Make

## Build and run

Requirements: CUDA toolkit (nvcc), g++, and for plots Python 3 with
matplotlib + numpy. Nsight Compute (`ncu`) is optional.

```bash
git clone https://github.com/heth7/n-body-sim.git
cd n-body-sim

# Build all four executables. The Makefile defaults to ARCH=sm_75 (runs on any
# Turing-or-newer GPU via PTX JIT); pass your card's arch for native SASS.
make all ARCH=sm_86          # Ampere (RTX 30xx); sm_89 = Ada, sm_90 = Hopper

# Single run
./nbody_tiled --N 16384 --block 256 --steps 100 --csv results/results.csv
```

Every binary (`nbody_cpu`, `nbody_naive`, `nbody_tiled`, `nbody_unrolled`) takes:

```
--N <int> --block <int> --steps <int> --csv <path>
```

The CPU binary ignores `--block`. Each run prints a summary line and, with
`--csv`, appends one row (`variant,N,block,steps,ms_per_step,interactions_per_sec,gflops`).

### Full benchmark pipeline

```bash
ARCH=sm_86 ./bench/run_on_gpu.sh
```

This runs `make clean && make all`, then:

1. `bench/run_sweep.sh`: sweeps N = 1,024 - 32,768 (CPU up to 8,192) and
   block sizes 64/128/256/512, **overwriting** `results/results.csv`.
2. `bench/run_nsight.sh`: Nsight Compute profiles of V1/V2/V3 at N = 16,384
   into `results/ncu_*.txt` (skipped gracefully if `ncu` is missing).
3. `plots/make_plots.py`: re-renders `plots/*.png` from the CSV.

Note: two force evaluations happen per KDK step; `ms_per_step` covers the full
step, while GFLOPS are computed per force evaluation to match the chapter.

To try the chapter's 8-way unroll:

```bash
make -B unrolled ARCH=sm_86 NVCC="nvcc -DUNROLL_FACTOR=8"
```

## Repository layout

```
.
├── Makefile                  cpu / naive / tiled / unrolled / all / clean
├── LICENSE
├── README.md
├── src/
│   ├── common.h              float4 body layout, constants, init, GFLOPS helpers
│   ├── nbody_cpu.cpp         single-threaded CPU baseline
│   ├── nbody_gpu_naive.cu    V1: global-memory-only kernel
│   ├── nbody_gpu_tiled.cu    V2: shared-memory tiled kernel (Listings 31-1..31-3)
│   ├── nbody_gpu_unrolled.cu V3: V2 + #pragma unroll
│   ├── integrator.cu         kick-drift-kick leapfrog kernels
│   └── main.cu               CLI, CUDA-event timing harness, CSV output
├── bench/
│   ├── run_sweep.sh          N x block-size sweep -> results/results.csv
│   ├── run_nsight.sh         Nsight Compute profiles -> results/ncu_*.txt
│   └── run_on_gpu.sh         build + sweep + profile + plot
├── plots/
│   ├── make_plots.py         renders the figures below from results.csv
│   ├── gflops_vs_N.png
│   ├── gflops_vs_block.png
│   └── speedup_bar.png
└── results/
    └── results.csv           measured RTX 3050 benchmark data
```

## Design notes

- **One body per thread.** The chapter's "multiple bodies per thread"
  extension is not implemented; it is the natural next step for raising
  arithmetic intensity further.
- **Simplified initial conditions.** A uniform shell with Gaussian velocities
  replaces a full Plummer sphere; force-kernel cost is independent of the
  distribution.
- **FP32 throughout.** The RTX 3050's FP64 rate is 1/32 of FP32, so a
  double-precision accumulator would cost substantial throughput.

## Citation

> Lars Nyland, Mark Harris, Jan Prins. *Fast N-Body Simulation with CUDA.*
> In *GPU Gems 3*, Chapter 31, ed. Hubert Nguyen. NVIDIA / Addison-Wesley, 2007.

## License

[MIT](LICENSE) © 2026 Heth Ghetiya
