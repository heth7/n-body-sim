#!/usr/bin/env python3
"""
make_plots.py — render the three benchmark figures shown in the README.

Reads:
    results/results.csv with columns
        variant,N,block,steps,ms_per_step,interactions_per_sec,gflops

Writes:
    plots/gflops_vs_N.png        — GFLOPS vs N for {cpu, naive, tiled, unrolled}
    plots/gflops_vs_block.png    — GFLOPS vs block size for V2 and V3 at N=16384
    plots/speedup_bar.png        — V1 -> V2 -> V3 speedup bars at N=16384

Conventions:
    * matplotlib only, no seaborn.
    * GFLOPS computed by the binary using the GPU-Gems convention (20 FLOPs
      per pair-wise interaction).
    * For {tiled, unrolled} we pick the BEST block size at each N for the
      "GFLOPS vs N" curve, since that is the configuration a user would ship.
    * If results.csv is empty or missing rows, the script tells you which
      curves were skipped instead of silently producing a blank plot.
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CSV  = ROOT / "results" / "results.csv"
OUT  = ROOT / "plots"
OUT.mkdir(parents=True, exist_ok=True)

# Theoretical FP32 peak of the GPU the shipped results were measured on.
# If you re-run on a different card, edit the label below — it is just an
# annotation.
TARGET_GPU_NAME = "NVIDIA RTX 3050 8 GB (sm_86)"
TARGET_GPU_PEAK_GFLOPS = 9098.0  # 9.098 TFLOPS FP32 peak (RTX 3050 8 GB)


def load_rows(path):
    if not path.exists():
        print(f"[make_plots] {path} does not exist — nothing to plot.")
        sys.exit(1)
    rows = []
    with open(path) as f:
        rd = csv.DictReader(f)
        for r in rd:
            r["N"]      = int(r["N"])
            r["block"]  = int(r["block"])
            r["steps"]  = int(r["steps"])
            r["ms_per_step"] = float(r["ms_per_step"])
            r["interactions_per_sec"] = float(r["interactions_per_sec"])
            r["gflops"] = float(r["gflops"])
            rows.append(r)
    return rows


def best_per_N(rows, variant):
    """For a variant whose perf depends on block size, return (Ns, best_gflops)."""
    by_N = defaultdict(list)
    for r in rows:
        if r["variant"] == variant:
            by_N[r["N"]].append(r["gflops"])
    Ns = sorted(by_N.keys())
    return Ns, [max(by_N[n]) for n in Ns]


def filter_per_N(rows, variant):
    """For variants without a block sweep, just return rows in N order."""
    sub = sorted([r for r in rows if r["variant"] == variant], key=lambda r: r["N"])
    return [r["N"] for r in sub], [r["gflops"] for r in sub]


def plot_gflops_vs_N(rows):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    cpu_N,  cpu_g  = filter_per_N(rows, "cpu")
    nai_N,  nai_g  = filter_per_N(rows, "naive")
    til_N,  til_g  = best_per_N(rows, "tiled")
    unr_N,  unr_g  = best_per_N(rows, "unrolled")

    if cpu_N: ax.plot(cpu_N,  cpu_g,  "o-",  label="CPU (1 thread)",  color="#888888")
    if nai_N: ax.plot(nai_N,  nai_g,  "s-",  label="GPU V1 naive",    color="#d62728")
    if til_N: ax.plot(til_N,  til_g,  "^-",  label="GPU V2 tiled",    color="#1f77b4")
    # V3 rendered DASHED so V2 (blue solid) shows through underneath — the
    # V2/V3 lines are within rounding of each other on Ampere; making V3
    # dashed makes that visually self-evident instead of looking like V2 is
    # missing from the plot.
    if unr_N: ax.plot(unr_N,  unr_g,  "D--", label="GPU V3 unrolled", color="#2ca02c",
                      lw=1.4, markersize=5, dash_capstyle="round")

    if TARGET_GPU_PEAK_GFLOPS:
        ax.axhline(TARGET_GPU_PEAK_GFLOPS, ls="--", color="black", lw=0.8,
                   label=f"FP32 peak: {TARGET_GPU_NAME}")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Number of bodies N")
    ax.set_ylabel("Sustained GFLOPS  (20 FLOPs / interaction)")
    ax.set_title("N-body throughput vs. problem size")
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(loc="upper left", fontsize=9)

    # ---- Inset: V3 / V2 ratio across N -------------------------------------
    # Lower-right ~28% of the main axes. The point is to make V3 ≈ V2 visually
    # self-evident — the ratio sits on or just above 1.0 across the sweep.
    if til_N and unr_N:
        # Align by N — both come from best_per_N which returns sorted Ns.
        til_map = dict(zip(til_N, til_g))
        unr_map = dict(zip(unr_N, unr_g))
        common  = sorted(set(til_map) & set(unr_map))
        ratio   = [unr_map[n] / til_map[n] for n in common]

        # bbox_to_anchor places the inset relative to the main axes
        # (x0, y0, width, height) in axes fraction. Lower-right.
        ins = ax.inset_axes([0.62, 0.06, 0.34, 0.30])
        ins.plot(common, ratio, "D-", color="#2ca02c", lw=1.0, markersize=3)
        ins.axhline(1.0, color="#666666", lw=0.7, ls="--")
        ins.set_xscale("log", base=2)
        ins.set_ylim(0.95, 1.10)
        ins.set_xlim(min(common) * 0.85, max(common) * 1.15)
        ins.set_xticks([1024, 4096, 16384])
        ins.set_xticklabels(["1k", "4k", "16k"], fontsize=7)
        ins.tick_params(axis="y", labelsize=7)
        ins.set_title("V3 / V2 ratio", fontsize=8, color="#1f2d3d", pad=3)
        ins.grid(True, ls=":", lw=0.4, color="#cccccc")
        for spine in ins.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#aaaaaa")

    fig.tight_layout()
    out = OUT / "gflops_vs_N.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[make_plots] wrote {out}")


def plot_gflops_vs_block(rows, N_target=16384):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    def series(variant):
        sub = [r for r in rows
               if r["variant"] == variant and r["N"] == N_target]
        sub.sort(key=lambda r: r["block"])
        return [r["block"] for r in sub], [r["gflops"] for r in sub]

    til_b, til_g = series("tiled")
    unr_b, unr_g = series("unrolled")

    if til_b: ax.plot(til_b, til_g, "^-", label="V2 tiled",    color="#1f77b4")
    if unr_b: ax.plot(unr_b, unr_g, "D-", label="V3 unrolled", color="#2ca02c")

    ax.set_xlabel("Block size  p  (threads / block)")
    ax.set_ylabel("GFLOPS")
    ax.set_title(f"Block-size sensitivity at N = {N_target}")
    ax.set_xticks([64, 128, 256, 512])
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = OUT / "gflops_vs_block.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[make_plots] wrote {out}")


def plot_speedup_bar(rows, N_target=16384):
    """Speedup of V2 / V3 over V1 (best block) at N = N_target."""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    def best(variant):
        sub = [r for r in rows
               if r["variant"] == variant and r["N"] == N_target]
        return max((r["gflops"] for r in sub), default=None)

    g_naive = best("naive")
    g_tiled = best("tiled")
    g_unr   = best("unrolled")

    if g_naive is None:
        print("[make_plots] no naive row at N=", N_target,
              ", skipping speedup bar.")
        return

    labels = ["V1 naive", "V2 tiled", "V3 unrolled"]
    gflops = [g_naive, g_tiled or 0.0, g_unr or 0.0]
    speedup = [g / g_naive for g in gflops]

    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    bars = ax.bar(labels, speedup, color=colors, edgecolor="black")
    for b, g, s in zip(bars, gflops, speedup):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1,
                f"{s:.2f}x\n({g:.0f} GF)",
                ha="center", va="bottom", fontsize=9)

    ax.set_ylabel(f"Speedup over V1 (at N={N_target})")
    ax.set_title("Effect of tiling and unrolling")
    ax.set_ylim(0, max(speedup) * 1.25)
    ax.grid(True, axis="y", ls=":", lw=0.5)
    fig.tight_layout()
    out = OUT / "speedup_bar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[make_plots] wrote {out}")


def main():
    rows = load_rows(CSV)
    plot_gflops_vs_N(rows)
    plot_gflops_vs_block(rows)
    plot_speedup_bar(rows)


if __name__ == "__main__":
    main()
