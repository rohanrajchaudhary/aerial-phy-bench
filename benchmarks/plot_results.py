#!/usr/bin/env python3
"""
Generate publication-grade plots from aerial-phy-bench CSV results:
  1. latency_vs_budget.png : p50/p95/p99 latency (us) vs 500 us 5G NR slot budget
  2. roofline.png          : Log-log Roofline chart with GPU peak BW & FP32 ridges
  3. speedup_summary.png   : Speedup vs PyTorch eager baseline per PHY block

Usage:
  python3 benchmarks/plot_results.py \
      --inputs results/cuda_sub6_100mhz.csv results/pytorch_sub6_100mhz.csv \
      --gpu rtx2050 \
      --out-dir results/plots
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

GPU_SPECS = {
    "rtx2050": {"name": "RTX 2050 (sm_86)", "peak_bw_gbs": 112.0, "peak_fp32_gflops": 4300.0},
    "t4": {"name": "Tesla T4 (sm_75)", "peak_bw_gbs": 320.0, "peak_fp32_gflops": 8100.0},
    "a100": {"name": "A100 40GB (sm_80)", "peak_bw_gbs": 1555.0, "peak_fp32_gflops": 19500.0},
}


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "preset": r["preset"],
                    "block": r["block"],
                    "kernel": r["kernel"],
                    "p50_us": float(r["p50_us"]),
                    "p95_us": float(r["p95_us"]),
                    "p99_us": float(r["p99_us"]),
                    "gflops": float(r["gflops"]),
                    "gbs": float(r["gbs"]),
                    "ai": float(r["arith_intensity"]),
                    "evm_pct": float(r["evm_pct"]),
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--gpu", choices=list(GPU_SPECS.keys()), default="t4")
    parser.add_argument("--slot-budget-us", type=float, default=500.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install matplotlib and numpy: pip install matplotlib numpy") from exc

    rows = load_rows(args.inputs)
    if not rows:
        raise SystemExit("No benchmark rows found in input CSVs.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = GPU_SPECS[args.gpu]

    # --- Plot 1: Latency (p50 / p95 / p99) vs 5G NR Slot Budget ---
    labels = [r["kernel"] for r in rows]
    p50 = np.array([r["p50_us"] for r in rows])
    p95 = np.array([r["p95_us"] for r in rows])
    p99 = np.array([r["p99_us"] for r in rows])
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.52 * len(labels))))
    ax.barh(y, p50, height=0.55, color="#76b900", label="p50 latency")
    ax.errorbar(p50, y, xerr=[np.zeros_like(p50), p99 - p50],
                fmt="none", ecolor="#222222", capsize=4, label="p50 -> p99 tail")
    ax.axvline(args.slot_budget_us, color="#d62728", linestyle="--", linewidth=1.8,
               label=f"3GPP slot budget ({args.slot_budget_us:.0f} us)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Kernel Latency (microseconds, lower is better)")
    ax.set_title(f"5G NR PHY Kernel Latency vs Slot Budget — {spec['name']}")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "latency_vs_budget.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Log-Log Roofline ---
    ai_line = np.logspace(-1, 3, 200)
    mem_roof = spec["peak_bw_gbs"] * ai_line
    comp_roof = np.full_like(ai_line, spec["peak_fp32_gflops"])
    roof = np.minimum(mem_roof, comp_roof)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ai_line, roof, color="#111111", linewidth=2.2, label=f"{spec['name']} Roofline")
    ax.loglog(ai_line, comp_roof, color="#888888", linestyle=":", linewidth=1.0)
    colors = {"ofdm_demod": "#1f77b4", "chest_eq": "#ff7f0e", "mimo_lmmse": "#2ca02c"}
    for r in rows:
        ax.scatter(r["ai"], r["gflops"], s=90, color=colors.get(r["block"], "#9467bd"),
                   edgecolors="black", zorder=5)
        ax.annotate(r["kernel"], (r["ai"], r["gflops"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=7.5)
    ridge = spec["peak_fp32_gflops"] / spec["peak_bw_gbs"]
    ax.axvline(ridge, color="#d62728", linestyle="--", alpha=0.5,
               label=f"Ridge point ({ridge:.1f} FLOP/B)")
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
    ax.set_ylabel("Achieved Performance (GFLOPS)")
    ax.set_title(f"Roofline Analysis — 5G/6G PHY Kernels on {spec['name']}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "roofline.png", dpi=160)
    plt.close(fig)

    print(f"Saved plots to {args.out_dir}/")


if __name__ == "__main__":
    main()
