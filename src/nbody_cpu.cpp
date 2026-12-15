// =============================================================================
// nbody_cpu.cpp
// -----------------------------------------------------------------------------
// Single-threaded O(N^2) CPU baseline. Compiled with -O3; intended only as a
// reference data point so the GPU speed-ups are meaningful.
//
// Build (driven by Makefile):
//   g++ -O3 -std=c++17 src/nbody_cpu.cpp -o nbody_cpu
// =============================================================================

#include "common.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Compute accelerations a[i] = sum_j m_j * r_ij / (|r_ij|^2 + eps^2)^(3/2).
// Same Plummer-softened gravity as the GPU kernels so results are comparable.
// -----------------------------------------------------------------------------
static void cpu_step(const float4 *pos, float4 *acc, int N)
{
    for (int i = 0; i < N; ++i) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        const float4 bi = pos[i];
        for (int j = 0; j < N; ++j) {
            const float4 bj = pos[j];
            float rx = bj.x - bi.x;
            float ry = bj.y - bi.y;
            float rz = bj.z - bi.z;
            float distSqr   = rx * rx + ry * ry + rz * rz + EPS2;
            float distSixth = distSqr * distSqr * distSqr;
            float invDistCube = 1.0f / std::sqrt(distSixth);
            float s = bj.w * invDistCube;
            ax += rx * s;
            ay += ry * s;
            az += rz * s;
        }
        acc[i].x = ax;
        acc[i].y = ay;
        acc[i].z = az;
        acc[i].w = 0.0f;
    }
}

// Plain leapfrog-Verlet half-step + drift + half-step.
static void cpu_integrate(float4 *pos, float4 *vel, const float4 *acc, int N)
{
    for (int i = 0; i < N; ++i) {
        vel[i].x += 0.5f * DT * acc[i].x;
        vel[i].y += 0.5f * DT * acc[i].y;
        vel[i].z += 0.5f * DT * acc[i].z;

        pos[i].x += DT * vel[i].x;
        pos[i].y += DT * vel[i].y;
        pos[i].z += DT * vel[i].z;

        vel[i].x += 0.5f * DT * acc[i].x;
        vel[i].y += 0.5f * DT * acc[i].y;
        vel[i].z += 0.5f * DT * acc[i].z;
    }
}

int main(int argc, char **argv)
{
    int  N     = 1024;
    int  steps = 100;
    int  block = 0;          // unused on CPU; kept for CSV uniformity
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--N"     && i + 1 < argc) N     = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--block" && i + 1 < argc) block = std::atoi(argv[++i]);
        else if (a == "--csv"   && i + 1 < argc) csv_path = argv[++i];
    }

    std::vector<float4> pos(N), vel(N), acc(N);
    init_bodies(pos.data(), vel.data(), N);

    // 10 warm-up steps (not timed), then `steps` timed steps.
    const int warmup = std::min(10, steps);
    for (int s = 0; s < warmup; ++s) {
        cpu_step(pos.data(), acc.data(), N);
        cpu_integrate(pos.data(), vel.data(), acc.data(), N);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < steps; ++s) {
        cpu_step(pos.data(), acc.data(), N);
        cpu_integrate(pos.data(), vel.data(), acc.data(), N);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double seconds = std::chrono::duration<double>(t1 - t0).count();
    double ms_per  = 1000.0 * seconds / steps;
    double ips     = interactions_per_sec(N, seconds / steps);
    double gf      = gflops(N, seconds / steps);

    std::printf("CPU  N=%d steps=%d  ms/step=%.3f  Ginteractions/s=%.3f  GFLOPS=%.3f\n",
                N, steps, ms_per, ips / 1.0e9, gf);

    if (!csv_path.empty()) {
        std::ofstream out(csv_path, std::ios::app);
        out << "cpu," << N << "," << block << "," << steps << ","
            << ms_per << "," << ips << "," << gf << "\n";
    }
    return 0;
}
