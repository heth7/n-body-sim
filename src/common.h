// =============================================================================
// common.h
// -----------------------------------------------------------------------------
// Shared types, constants, and helpers for every variant of the N-body
// simulation (CPU baseline, GPU naive, GPU tiled, GPU unrolled).
//
// Reproduction of the GPU Gems 3 N-body study.
// Source paper: Nyland, Harris, Prins, "Fast N-Body Simulation with CUDA",
// GPU Gems 3, Chapter 31 (NVIDIA / UNC, 2007).
// =============================================================================

#ifndef NBODY_COMMON_H
#define NBODY_COMMON_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <vector_types.h>
#endif

// -----------------------------------------------------------------------------
// Plummer softening squared. Kept tiny so it doesn't perturb the dynamics, but
// large enough that the j == i term in the inner sum is finite and equals zero
// in practice (Nyland et al. 2007, §31.1).
// -----------------------------------------------------------------------------
#ifndef EPS2
#define EPS2 1.0e-3f
#endif

// Gravitational constant in our internal (dimensionless) units.
#ifndef GRAV_G
#define GRAV_G 1.0f
#endif

// Leapfrog step size.
#ifndef DT
#define DT 0.005f
#endif

// FLOPs per pair-wise interaction. Nyland et al. count 20: 3 subs + 6 muls +
// 4 adds (distSqr/Sixth) + 2 ops (rsqrt) + 1 mul (s) + 6 (acc update). We use
// the same convention so our GFLOPS numbers are comparable to theirs.
#ifndef FLOPS_PER_INTERACTION
#define FLOPS_PER_INTERACTION 20
#endif

// -----------------------------------------------------------------------------
// CPU-only fallback definition of float4/float3 so nbody_cpu.cpp doesn't pull
// in the CUDA toolchain. Layout matches CUDA's own; sizeof(float4) == 16 B.
// -----------------------------------------------------------------------------
#ifndef __CUDACC__
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; }; // .w stores mass
#endif

// -----------------------------------------------------------------------------
// Initialization: a simple uniform-shell + Gaussian-velocity distribution.
// Not a true Plummer model, but adequate for benchmarking; the dynamics aren't
// the point, the pair-wise interaction kernel is. Seeded RNG for repeatability.
// -----------------------------------------------------------------------------
inline void init_bodies(float4 *pos, float4 *vel, int N, unsigned seed = 1234u)
{
    // xorshift32 — small, deterministic, no <random> dependency surprises.
    auto rng = [s = seed]() mutable -> float {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (s & 0xFFFFFF) / static_cast<float>(0x1000000); // [0,1)
    };

    for (int i = 0; i < N; ++i) {
        // Position: point in a unit ball.
        float u  = rng();
        float v  = rng();
        float w  = rng();
        float r  = std::cbrt(rng());           // uniform in volume
        float th = 2.0f * 3.14159265f * u;
        float ph = std::acos(2.0f * v - 1.0f);
        pos[i].x = r * std::sin(ph) * std::cos(th);
        pos[i].y = r * std::sin(ph) * std::sin(th);
        pos[i].z = r * std::cos(ph);
        pos[i].w = 1.0f / N;                   // equal mass, total mass = 1
        (void)w;

        // Velocity: small isotropic Gaussian via Box–Muller.
        float u1 = std::max(rng(), 1.0e-7f);
        float u2 = rng();
        float g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265f * u2);
        vel[i].x = 0.05f * g;
        u1 = std::max(rng(), 1.0e-7f);
        u2 = rng();
        g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265f * u2);
        vel[i].y = 0.05f * g;
        u1 = std::max(rng(), 1.0e-7f);
        u2 = rng();
        g  = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265f * u2);
        vel[i].z = 0.05f * g;
        vel[i].w = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// CUDA error check. No-op outside nvcc.
// -----------------------------------------------------------------------------
#ifdef __CUDACC__
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorString(_err), __FILE__, __LINE__,         \
                         #call);                                               \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)
#endif

// -----------------------------------------------------------------------------
// Performance accounting.
// -----------------------------------------------------------------------------
inline double interactions_per_sec(long long N, double seconds_per_step)
{
    return static_cast<double>(N) * static_cast<double>(N) / seconds_per_step;
}

inline double gflops(long long N, double seconds_per_step)
{
    return FLOPS_PER_INTERACTION * static_cast<double>(N) *
           static_cast<double>(N) / seconds_per_step / 1.0e9;
}

#endif // NBODY_COMMON_H
