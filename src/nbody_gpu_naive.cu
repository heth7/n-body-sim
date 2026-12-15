// =============================================================================
// nbody_gpu_naive.cu — V1: global-memory-only kernel.
// -----------------------------------------------------------------------------
// Each thread owns one body i and loops over j = 0..N-1, reading position j
// from *global* memory every iteration. There is no tile, no shared memory,
// no cooperation between threads. As a result every body is loaded N times
// (one per thread) — total DRAM traffic is O(N^2 * sizeof(float4)). The kernel
// is therefore strongly memory-bandwidth bound; it exists in this project to
// make the value of tiling (V2) impossible to argue with.
//
// Reference for the math: Nyland, Harris, Prins, GPU Gems 3, Ch. 31, §31.1.
// =============================================================================

#include "common.h"
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// One pair-wise interaction (Plummer-softened gravity). Identical math to
// Listing 31-1 — kept here so the naive kernel does not depend on the tiled
// translation unit.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float3
bodyBodyInteractionNaive(float4 bi, float4 bj, float3 ai)
{
    float3 r;
    r.x = bj.x - bi.x;
    r.y = bj.y - bi.y;
    r.z = bj.z - bi.z;
    float distSqr     = r.x * r.x + r.y * r.y + r.z * r.z + EPS2;
    float distSixth   = distSqr * distSqr * distSqr;
    float invDistCube = rsqrtf(distSixth);   // 1/sqrt — fast, hardware
    float s = bj.w * invDistCube;
    ai.x += r.x * s;
    ai.y += r.y * s;
    ai.z += r.z * s;
    return ai;
}

// -----------------------------------------------------------------------------
// V1 kernel: one thread per body, j-loop reads straight from global memory.
// No __syncthreads, no smem. This is the worst-case schoolbook GPU
// implementation — exactly the strawman §31.2 critiques.
// -----------------------------------------------------------------------------
extern "C"
__global__ void nbody_naive_kernel(const float4 * __restrict__ pos,
                                   float4       * __restrict__ acc,
                                   int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float4 bi  = pos[i];
    float3 a   = make_float3(0.0f, 0.0f, 0.0f);

    // Each j is loaded from DRAM by every thread → N global reads per thread.
    for (int j = 0; j < N; ++j) {
        a = bodyBodyInteractionNaive(bi, pos[j], a);
    }
    acc[i] = make_float4(a.x, a.y, a.z, 0.0f);
}
