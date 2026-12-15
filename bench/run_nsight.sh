#!/usr/bin/env bash
# =============================================================================
# run_nsight.sh — Nsight Compute profiles for the three GPU variants.
# -----------------------------------------------------------------------------
# Captures the Nsight Compute sections discussed in the README:
#   - MemoryWorkloadAnalysis     (DRAM utilization, L1/L2 hit rate)
#   - ComputeWorkloadAnalysis    (FP32 throughput, instruction mix)
#   - Occupancy                  (warps active vs. theoretical max)
#   - SchedulerStats             (warp issue stats, eligible warps)
#
# Output text files go into results/ (results/ncu_*.txt).
# =============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)"
cd "$ROOT"
mkdir -p results

N=16384
BLOCK=256
STEPS=5             # Nsight is slow — small N of timed steps is fine

NCU=ncu
NCU_FLAGS=(--set full
           --section MemoryWorkloadAnalysis
           --section ComputeWorkloadAnalysis
           --section Occupancy
           --section SchedulerStats)

if ! command -v "$NCU" >/dev/null 2>&1; then
    echo "[run_nsight] ERROR: ncu (Nsight Compute CLI) not on PATH."
    echo "             Install Nsight Compute from the CUDA toolkit and re-run."
    exit 2
fi

run_one() {
    local exe=$1 out=$2
    if [[ ! -x "$exe" ]]; then
        echo "[run_nsight] WARNING: $exe missing, skipping."
        return
    fi
    echo "[run_nsight] Profiling $exe -> $out"
    "$NCU" "${NCU_FLAGS[@]}" \
        "$exe" --N $N --block $BLOCK --steps $STEPS \
        > "$out" 2>&1 || echo "[run_nsight]   (ncu exited non-zero, check $out)"
}

run_one ./nbody_naive    results/ncu_naive.txt
run_one ./nbody_tiled    results/ncu_tiled.txt
run_one ./nbody_unrolled results/ncu_unrolled.txt

echo
echo "Done. Look for these metric names in the output files:"
echo "  dram__throughput.avg.pct_of_peak_sustained_elapsed"
echo "  smsp__sass_thread_inst_executed_op_fp32_pred_on.sum"
echo "  sm__warps_active.avg.pct_of_peak_sustained_active"
echo "  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
echo "  l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
echo "  smsp__inst_executed_pipe_fma.sum"
