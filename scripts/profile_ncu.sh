#!/usr/bin/env bash
set -euo pipefail

# Nsight Compute (ncu) profiling script for aerial-phy-bench.
# Collects Roofline FLOPs, DRAM bandwidth, L2 hit rate, occupancy, and stall reasons.
# Note: Run on Linux/WSL with CUDA + Nsight Compute installed (sudo may be needed on bare-metal Linux).

PRESET="${1:-sub6_100mhz}"
BIN="${2:-./build/aerial_phy_bench}"
OUT_DIR="${3:-results/ncu}"

mkdir -p "$OUT_DIR"

if ! command -v ncu >/dev/null 2>&1; then
    echo "ERROR: ncu (Nsight Compute CLI) not found on PATH." >&2
    exit 1
fi

METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes.sum,\
lts__t_sector_hit_rate.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct"

echo "==> Capturing full Nsight Compute report (.ncu-rep) for preset=$PRESET ..."
ncu --set full \
    --target-processes all \
    -f \
    -o "$OUT_DIR/phy_bench_${PRESET}" \
    "$BIN" --preset "$PRESET" --warmup 0 --iters 1

echo "==> Exporting Roofline & stall metrics CSV ..."
ncu --metrics "$METRICS" \
    --csv \
    "$BIN" --preset "$PRESET" --warmup 0 --iters 1 \
    > "$OUT_DIR/metrics_${PRESET}.csv"

echo "Done! Inspect GUI report: ncu-ui $OUT_DIR/phy_bench_${PRESET}.ncu-rep"
