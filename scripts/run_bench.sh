#!/usr/bin/env bash
set -euo pipefail

PRESET="${1:-sub6_100mhz}"
GPU_KEY="${2:-rtx2050}"
BUILD_DIR="build"
OUT_DIR="results"

mkdir -p "$OUT_DIR"

echo "==> 1. Configuring & building aerial-phy-bench..."
cmake -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j

echo "==> 2. Running CPU reference unit tests..."
"./$BUILD_DIR/phy_ref_test"

if [[ -x "./$BUILD_DIR/aerial_phy_bench" ]]; then
    echo "==> 3. Running CUDA/cuFFT/cuBLAS benchmark ($PRESET)..."
    "./$BUILD_DIR/aerial_phy_bench" \
        --preset "$PRESET" \
        --warmup 50 \
        --iters 200 \
        --csv "$OUT_DIR/cuda_${PRESET}.csv"
else
    echo "NOTE: GPU binary not built (no nvcc detected). Skipping CUDA run."
fi

echo "==> 4. Running PyTorch / Sionna baseline (if PyTorch installed)..."
if python3 -c "import torch" >/dev/null 2>&1; then
    python3 benchmarks/sionna_baseline.py \
        --preset "$PRESET" \
        --csv "$OUT_DIR/pytorch_${PRESET}.csv"
fi

echo "==> 5. Generating Roofline & latency plots..."
INPUTS=()
[[ -f "$OUT_DIR/cuda_${PRESET}.csv" ]] && INPUTS+=("$OUT_DIR/cuda_${PRESET}.csv")
[[ -f "$OUT_DIR/pytorch_${PRESET}.csv" ]] && INPUTS+=("$OUT_DIR/pytorch_${PRESET}.csv")
if [[ ${#INPUTS[@]} -gt 0 ]] && python3 -c "import matplotlib, numpy" >/dev/null 2>&1; then
    python3 benchmarks/plot_results.py --inputs "${INPUTS[@]}" --gpu "$GPU_KEY" --out-dir "$OUT_DIR/plots"
fi

echo "Done! Results in ./$OUT_DIR/"
