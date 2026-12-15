// =============================================================================
// main.cu — host driver for the GPU N-body variants.
// -----------------------------------------------------------------------------
// One executable is built per variant (V1 naive, V2 tiled, V3 unrolled). The
// variant is selected at compile time by defining one of:
//   -DVARIANT_NAIVE / -DVARIANT_TILED / -DVARIANT_UNROLLED
//
// CLI:
//   ./nbody_<variant> --N <int> --block <int> --steps <int> --csv <path>
//
// CSV schema (one row appended per run):
//   variant,N,block,steps,ms_per_step,interactions_per_sec,gflops
//
// Timing methodology:
//   - 10 untimed warm-up steps.
//   - Then `steps` timed steps using cudaEvent timers.
//   - We synchronize once before starting the timer and once after the last
//     step, so all kernel launches are amortized cleanly.
// =============================================================================

#include "common.h"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Kernel prototypes — declared extern "C" in their respective .cu files.
// -----------------------------------------------------------------------------
extern "C" __global__ void nbody_naive_kernel(const float4 *pos, float4 *acc, int N);
extern "C" __global__ void nbody_tiled_kernel(void *devX, void *devA, int N);
extern "C" __global__ void nbody_unrolled_kernel(const float4 *devX, float4 *devA, int N);

extern "C" __global__ void integrator_kick_drift(float4 *pos, float4 *vel, const float4 *acc, int N, float dt);
extern "C" __global__ void integrator_kick     (float4 *vel, const float4 *acc, int N, float dt);

// -----------------------------------------------------------------------------
// Variant selection.
// -----------------------------------------------------------------------------
#if defined(VARIANT_NAIVE)
    static const char *VARIANT_NAME = "naive";
#elif defined(VARIANT_TILED)
    static const char *VARIANT_NAME = "tiled";
#elif defined(VARIANT_UNROLLED)
    static const char *VARIANT_NAME = "unrolled";
#else
    #error "Define one of VARIANT_NAIVE / VARIANT_TILED / VARIANT_UNROLLED"
#endif

// -----------------------------------------------------------------------------
// Single force-evaluation kernel launch, dispatching to the chosen variant.
// -----------------------------------------------------------------------------
static inline void launch_force_kernel(const float4 *d_pos,
                                       float4       *d_acc,
                                       int N, int block)
{
    dim3 grid((N + block - 1) / block);
    dim3 blk(block);

#if defined(VARIANT_NAIVE)
    // V1 has no shared memory.
    nbody_naive_kernel<<<grid, blk>>>(d_pos, d_acc, N);
#elif defined(VARIANT_TILED)
    // V2 needs p * sizeof(float4) bytes of dynamic smem per block.
    size_t smem = block * sizeof(float4);
    nbody_tiled_kernel<<<grid, blk, smem>>>((void*)d_pos, (void*)d_acc, N);
#elif defined(VARIANT_UNROLLED)
    size_t smem = block * sizeof(float4);
    nbody_unrolled_kernel<<<grid, blk, smem>>>(d_pos, d_acc, N);
#endif
}

int main(int argc, char **argv)
{
    int  N     = 4096;
    int  block = 256;
    int  steps = 100;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--N"     && i + 1 < argc) N     = std::atoi(argv[++i]);
        else if (a == "--block" && i + 1 < argc) block = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--csv"   && i + 1 < argc) csv_path = argv[++i];
    }

    // For convenience, round N up to a multiple of `block`. Keeps every
    // kernel's grid evenly tiled and the comparison fair across variants.
    if (N % block != 0) {
        N = ((N + block - 1) / block) * block;
        std::fprintf(stderr,
                     "[main] padding N up to %d (multiple of block=%d)\n",
                     N, block);
    }

    // Host-side init.
    std::vector<float4> h_pos(N), h_vel(N);
    init_bodies(h_pos.data(), h_vel.data(), N);

    // Device buffers.
    float4 *d_pos = nullptr, *d_vel = nullptr, *d_acc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_vel, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_acc, N * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vel, h_vel.data(), N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_acc, 0, N * sizeof(float4)));

    dim3 grid_int((N + block - 1) / block);
    dim3 blk_int(block);

    // -----------------------------------------------------------------------
    // Warm-up: 10 untimed steps.
    // -----------------------------------------------------------------------
    const int warmup = 10;
    for (int s = 0; s < warmup; ++s) {
        launch_force_kernel(d_pos, d_acc, N, block);
        integrator_kick_drift<<<grid_int, blk_int>>>(d_pos, d_vel, d_acc, N, DT);
        launch_force_kernel(d_pos, d_acc, N, block);
        integrator_kick     <<<grid_int, blk_int>>>(d_vel, d_acc, N, DT);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // -----------------------------------------------------------------------
    // Timed loop using CUDA events.
    // -----------------------------------------------------------------------
    cudaEvent_t e_start, e_stop;
    CUDA_CHECK(cudaEventCreate(&e_start));
    CUDA_CHECK(cudaEventCreate(&e_stop));
    CUDA_CHECK(cudaEventRecord(e_start));

    for (int s = 0; s < steps; ++s) {
        launch_force_kernel(d_pos, d_acc, N, block);
        integrator_kick_drift<<<grid_int, blk_int>>>(d_pos, d_vel, d_acc, N, DT);
        // Re-evaluate forces at the new positions before the second half-kick,
        // matching standard KDK leapfrog.
        launch_force_kernel(d_pos, d_acc, N, block);
        integrator_kick     <<<grid_int, blk_int>>>(d_vel, d_acc, N, DT);
    }

    CUDA_CHECK(cudaEventRecord(e_stop));
    CUDA_CHECK(cudaEventSynchronize(e_stop));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, e_start, e_stop));

    // We do TWO force evaluations per "step" (KDK), so per-force-eval cost is
    // ms_total / (2*steps). Report per-step at user-facing level for clarity,
    // but compute GFLOPS against per-force cost since that's what the chapter
    // benchmarks against.
    double ms_per_step      = ms_total / static_cast<double>(steps);
    double sec_per_force    = (ms_total / 1000.0) / (2.0 * steps);
    double ips              = interactions_per_sec(N, sec_per_force);
    double gf               = gflops(N, sec_per_force);

    std::printf("%s  N=%d block=%d steps=%d  ms/step=%.3f  Ginteractions/s=%.3f  GFLOPS=%.3f\n",
                VARIANT_NAME, N, block, steps, ms_per_step, ips / 1.0e9, gf);

    if (!csv_path.empty()) {
        std::ofstream out(csv_path, std::ios::app);
        out << VARIANT_NAME << "," << N << "," << block << "," << steps << ","
            << ms_per_step << "," << ips << "," << gf << "\n";
    }

    cudaFree(d_pos);
    cudaFree(d_vel);
    cudaFree(d_acc);
    return 0;
}
