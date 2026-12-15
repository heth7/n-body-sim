#!/usr/bin/env bash
# =============================================================================
# run_sweep.sh — sweep N and block size, write results/results.csv.
# -----------------------------------------------------------------------------
# Run from the project root, AFTER `make all`. Produces a clean CSV with the
# header line followed by one row per (variant, N, block) configuration. The
# CPU baseline is run only for the smaller N values; it is too slow above
# ~8192.
# =============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)"
cd "$ROOT"

OUT="results/results.csv"
mkdir -p results
# Fresh CSV with header.
echo "variant,N,block,steps,ms_per_step,interactions_per_sec,gflops" > "$OUT"

STEPS=100

NS_GPU=(1024 2048 4096 8192 16384 32768)
NS_CPU=(1024 2048 4096 8192)             # CPU only up to here; bigger is silly
BLOCKS=(64 128 256 512)

# ---- CPU baseline -----------------------------------------------------------
if [[ -x ./nbody_cpu ]]; then
    for N in "${NS_CPU[@]}"; do
        ./nbody_cpu --N "$N" --steps "$STEPS" --csv "$OUT"
    done
else
    echo "[run_sweep] WARNING: ./nbody_cpu not found, skipping CPU rows."
fi

# ---- GPU V1 (naive) ---------------------------------------------------------
# Block size only matters for V2/V3, but we still record block=256 for V1
# so the CSV schema stays uniform.
if [[ -x ./nbody_naive ]]; then
    for N in "${NS_GPU[@]}"; do
        ./nbody_naive --N "$N" --block 256 --steps "$STEPS" --csv "$OUT"
    done
else
    echo "[run_sweep] WARNING: ./nbody_naive not found, skipping V1 rows."
fi

# ---- GPU V2 (tiled) ---------------------------------------------------------
if [[ -x ./nbody_tiled ]]; then
    for N in "${NS_GPU[@]}"; do
        for B in "${BLOCKS[@]}"; do
            ./nbody_tiled --N "$N" --block "$B" --steps "$STEPS" --csv "$OUT"
        done
    done
else
    echo "[run_sweep] WARNING: ./nbody_tiled not found, skipping V2 rows."
fi

# ---- GPU V3 (unrolled) ------------------------------------------------------
if [[ -x ./nbody_unrolled ]]; then
    for N in "${NS_GPU[@]}"; do
        for B in "${BLOCKS[@]}"; do
            ./nbody_unrolled --N "$N" --block "$B" --steps "$STEPS" --csv "$OUT"
        done
    done
else
    echo "[run_sweep] WARNING: ./nbody_unrolled not found, skipping V3 rows."
fi

echo
echo "Wrote $(wc -l < "$OUT") rows (incl. header) to $OUT"
