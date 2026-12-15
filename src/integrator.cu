// =============================================================================
// integrator.cu — leapfrog-Verlet drift / kick used by every GPU variant.
// -----------------------------------------------------------------------------
// Standard "kick-drift-kick" (KDK) leapfrog:
//   v_{n+1/2} = v_n     + (dt/2) * a_n
//   x_{n+1}   = x_n     +  dt    * v_{n+1/2}
//   v_{n+1}   = v_{n+1/2} + (dt/2) * a_{n+1}
//
// We split this across two kernel invocations bracketing the force kernel:
//   integrator_kick_drift  → v += a*dt/2 ; x += v*dt
//   integrator_kick        → v += a*dt/2
//
// Both are O(N) and trivially parallel; one thread per body.
// =============================================================================

#include "common.h"
#include <cuda_runtime.h>

extern "C"
__global__ void integrator_kick_drift(float4 * __restrict__ pos,
                                      float4 * __restrict__ vel,
                                      const float4 * __restrict__ acc,
                                      int N, float dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float4 v = vel[i];
    float4 a = acc[i];
    v.x += 0.5f * dt * a.x;
    v.y += 0.5f * dt * a.y;
    v.z += 0.5f * dt * a.z;

    float4 p = pos[i];
    p.x += dt * v.x;
    p.y += dt * v.y;
    p.z += dt * v.z;

    pos[i] = p;
    vel[i] = v;
}

extern "C"
__global__ void integrator_kick(float4 * __restrict__ vel,
                                const float4 * __restrict__ acc,
                                int N, float dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float4 v = vel[i];
    float4 a = acc[i];
    v.x += 0.5f * dt * a.x;
    v.y += 0.5f * dt * a.y;
    v.z += 0.5f * dt * a.z;
    vel[i] = v;
}
