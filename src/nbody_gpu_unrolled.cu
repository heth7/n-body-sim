// =============================================================================
// nbody_gpu_unrolled.cu — V3: tiled kernel + #pragma unroll on the inner loop.
// -----------------------------------------------------------------------------
// Same tile pattern as V2 (Listings 31-1..31-3 from Nyland, Harris, Prins).
// The only change is `#pragma unroll N` on the per-tile interaction loop, so
// nvcc emits a long straight-line stream of MAD-heavy SASS instead of a
// counted loop. This reproduces the speed-up reported in §31.4.1 / Figure 31-5,
// where the bottleneck shifts from instruction issue toward FP throughput.
//
// Two unroll factors are tried: UNROLL_FACTOR (default 4, for blockDim.x ≥ 4
// this divides cleanly for blockDim.x ∈ {64,128,256,512}). Re-compile with
//   -DUNROLL_FACTOR=8
// to test 8-way unrolling per the chapter's experiment.
// =============================================================================

#include "common.h"
#include <cuda_runtime.h>

#ifndef UNROLL_FACTOR
#define UNROLL_FACTOR 4
#endif

// nvcc's `#pragma unroll N` parses N before macro expansion, so a bare
// `#pragma unroll UNROLL_FACTOR` errors out with "identifier UNROLL_FACTOR is
// undefined". The canonical workaround is the C99 _Pragma operator with two
// levels of macro indirection so the inner argument is fully expanded before
// stringification. Result: `UNROLL_PRAGMA(UNROLL_FACTOR)` becomes
// `_Pragma("unroll 4")` (or 8 if you compile with -DUNROLL_FACTOR=8).
#define DO_PRAGMA(x)        _Pragma(#x)
#define UNROLL_PRAGMA(n)    DO_PRAGMA(unroll n)

// Inline copy of Listing 31-1 so this TU does not depend on the tiled one.
__device__ __forceinline__ float3
bodyBodyInteractionU(float4 bi, float4 bj, float3 ai)
{
    float3 r;
    r.x = bj.x - bi.x;
    r.y = bj.y - bi.y;
    r.z = bj.z - bi.z;
    float distSqr     = r.x * r.x + r.y * r.y + r.z * r.z + EPS2;
    float distSixth   = distSqr * distSqr * distSqr;
    float invDistCube = rsqrtf(distSixth);
    float s = bj.w * invDistCube;
    ai.x += r.x * s;
    ai.y += r.y * s;
    ai.z += r.z * s;
    return ai;
}

// Tile reducer with explicit unroll. We rely on blockDim.x being a multiple
// of UNROLL_FACTOR (true for {64,128,256,512} & UF ∈ {4,8}).
__device__ __forceinline__ float3
tile_calculation_unrolled(float4 myPosition, float3 accel)
{
    extern __shared__ float4 shPosition[];
    UNROLL_PRAGMA(UNROLL_FACTOR)
    for (int i = 0; i < blockDim.x; ++i) {
        accel = bodyBodyInteractionU(myPosition, shPosition[i], accel);
    }
    return accel;
}

extern "C"
__global__ void nbody_unrolled_kernel(const float4 * __restrict__ devX,
                                      float4       * __restrict__ devA,
                                      int N)
{
    extern __shared__ float4 shPosition[];

    int    gtid = blockIdx.x * blockDim.x + threadIdx.x;
    float4 myPosition = devX[gtid];
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);

    for (int i = 0, tile = 0; i < N; i += blockDim.x, tile++) {
        int idx = tile * blockDim.x + threadIdx.x;

        shPosition[threadIdx.x] = devX[idx];
        __syncthreads();

        acc = tile_calculation_unrolled(myPosition, acc);

        __syncthreads();
    }

    devA[gtid] = make_float4(acc.x, acc.y, acc.z, 0.0f);
}
