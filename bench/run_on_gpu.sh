#!/usr/bin/env bash
# =============================================================================
# run_on_gpu.sh — convenience wrapper for re-running everything on a real GPU.
# -----------------------------------------------------------------------------
# Usage on a CUDA-capable machine (Linux, with the toolkit + ncu installed):
#   chmod +x bench/*.sh
#   ARCH=sm_89 ./bench/run_on_gpu.sh           # Ada Lovelace
#   ARCH=sm_86 ./bench/run_on_gpu.sh           # Ampere
#
# Steps:
#   1) Build all four executables for $ARCH (default sm_75).
#   2) Run the full N x block sweep -> results/results.csv.
#   3) Run Nsight Compute on the three GPU variants -> results/ncu_*.txt.
#   4) Re-render the plots -> plots/*.png.
# =============================================================================

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)"
cd "$ROOT"

: "${ARCH:=sm_75}"

echo "[run_on_gpu] Building for ARCH=$ARCH ..."
make clean
make all ARCH="$ARCH"

echo "[run_on_gpu] Sweeping N x block ..."
bash bench/run_sweep.sh

echo "[run_on_gpu] Nsight Compute profiles ..."
bash bench/run_nsight.sh || echo "[run_on_gpu] (ncu step failed; see logs)"

echo "[run_on_gpu] Re-rendering plots ..."
python3 plots/make_plots.py

echo "[run_on_gpu] All done. Real numbers now live in results/results.csv."
