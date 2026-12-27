# ⚡ `aerial-phy-bench`

**Microsecond-Level 5G/6G OFDM PHY Kernel Benchmark & Nsight Compute Roofline Suite**  
*(CUDA C++ / cuFFT / cuBLAS vs. PyTorch Operator Baseline)*

Built as part of the **NVIDIA 6G Developer Program** to measure real 3GPP TS 38.211 PHY workloads against the **500 µs slot budget** (30 kHz SCS, extended CP on symbol 0), with vendor-library baselines (`cuFFT`, `cuBLAS`), **p50/p95/p99 tail latency**, **GPUDirect vs. pinned PCIe H2D** modes, **EVM/NMSE accuracy checks**, and **Nsight Compute Roofline profiling**.

> **Validation Status:** Pure-C++ CPU reference tests pass in both Debug and Release builds (`g++ 13.3.0`). **CUDA compilation, GPU kernel execution, PyTorch/Sionna 2.2.1 execution, Windows MSVC build, and `ncu` profiling have NOT yet been executed** because `nvcc`, `ncu`, `torch`, and `sionna` are unavailable in the authoring VM.

---

## Architecture

```text
3GPP NR Slot Input (sub6_20mhz / sub6_40mhz / sub6_100mhz, TS 38.211 normal CP)
   │
   ├── 1. Batched OFDM Demod (variable CP removal + FFT + FFT-shift + 1/sqrt(N))
   │      ├── ofdm_unfused_fp32        (CP-strip kernel -> cuFFT -> shift/scale kernel)
   │      ├── ofdm_strided_cufft_fp32  (zero-copy strided cuFFT: sym 0 batched across RX, syms 1..13 per RX)
   │      └── ofdm_cufftxt_fp16        (half-precision cuFFTXt + EVM check)
   │
   ├── 2. DMRS LS Channel Est + Tail-Clamped Linear Interp + 1-Tap MMSE Equalization
   │      ├── chest_eq_unfused_fp32    (3 separate kernels, DRAM round-trips)
   │      ├── chest_eq_fused_smem_fp32 (1 fused block/RX kernel, SMEM + register reuse)
   │      └── chest_eq_fused_fp16io    (half2 I/O + FP32 compute -> halves DRAM bytes)
   │
   └── 3. Batched MU-MIMO LMMSE: x_hat = (H^H H + σ² I)^(-1) H^H y
          ├── mimo_lmmse_naive_fp32    (1 thread/subcarrier)
          ├── mimo_lmmse_smem_fp32     (block/subcarrier SMEM Gram + Cholesky + symbol solve)
          └── mimo_lmmse_cublas_fp32   (cuBLAS CgemmStridedBatched + Cgetrf/CgetrsBatched)
```

Also includes **`benchmarks/sionna_baseline.py`**, which currently runs **PyTorch operators directly** (`torch.fft`, tail-clamped piecewise linear interpolation matching C++/CUDA, and `torch.linalg.solve`) with optional `sionna` (`2.2.1`) version detection — it does not yet instantiate `sionna.phy` layer objects. It outputs the **exact same CSV schema** as the CUDA binary.

---

## 3GPP Slot Presets (30 kHz SCS, Normal CP → 500 µs Slot Budget)

| Preset | `N_FFT` | `CP0 / CP` | Samples / RX | Active `N_SC` (PRBs) | `N_SYM` | `N_RX × N_TX` |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 256 | 22 / 18 | 3,840 | 144 (12 PRBs) | 14 | 4 × 2 |
| `sub6_20mhz` | 1024 | 88 / 72 | 15,360 | 612 (51 PRBs) | 14 | 8 × 4 |
| `sub6_40mhz` | 2048 | 176 / 144 | 30,720 | 1272 (106 PRBs) | 14 | 8 × 4 |
| `sub6_100mhz` | 4096 | 352 / 288 | 61,440 | 3276 (273 PRBs) | 14 | 8 × 4 |

---

## Quick Start

### Option A: Local GPU (Linux / WSL — pending hardware validation)
```bash
chmod +x scripts/run_bench.sh scripts/profile_ncu.sh
./scripts/run_bench.sh sub6_100mhz rtx2050
```

Manual CMake build:
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build -j
./build/phy_ref_test
./build/aerial_phy_bench --preset sub6_100mhz --warmup 50 --iters 200 --csv results/cuda_sub6_100mhz.csv
```

> **Windows (MSVC + CUDA Toolkit):** `CMakeLists.txt` guards `/W4` vs. `-Wall -Wextra` flags for MSVC compatibility, **but MSVC compilation has not been tested yet**. Pass `-DCMAKE_CUDA_ARCHITECTURES="86"` and build with `cmake --build build --config Release`.

### Option B: Google Colab (Tesla T4 `sm_75` — pending repo push & GPU run)
After pushing this repository to GitHub, upload or open [`notebooks/colab_t4_benchmark.ipynb`](notebooks/colab_t4_benchmark.ipynb) on a **T4 GPU** runtime. The notebook clones the repo (update URL if using a fork), pins `sionna==2.2.1`, builds for `sm_75`, runs CUDA + PyTorch baselines, and plots results.

### CPU-Only Verification (Verified on Linux `g++ 13.3.0`)
```bash
cmake -B build -DENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/phy_ref_test
```

---

## Measured Benchmark Results (`sub6_100mhz`)

> *Populate from `results/cuda_sub6_100mhz.csv` and `results/pytorch_sub6_100mhz.csv` after running on hardware. Never commit estimated numbers.*

| Kernel | Device | p50 (µs) | p95 (µs) | p99 (µs) | % of 500 µs Slot | GFLOPS | GB/s | NMSE (dB) | EVM (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ofdm_unfused_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `ofdm_strided_cufft_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `ofdm_cufftxt_fp16` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `chest_eq_unfused_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `chest_eq_fused_smem_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `chest_eq_fused_fp16io` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `mimo_lmmse_naive_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `mimo_lmmse_smem_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `mimo_lmmse_cublas_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` |
| `pytorch_ofdm_eager_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | 0.00 | 0.00 |
| `pytorch_chest_eq_eager_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | 0.00 | 0.00 |
| `pytorch_mimo_lmmse_eager_fp32` | TBD | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | `[run]` | 0.00 | 0.00 |

**Measurement Methodology Notes:**
- `mimo_lmmse_cublas_fp32` runs **both** layout packing (`pack_row_to_col_*`) **and** unpacking (`unpack_col_to_row_X_kernel`) outside the timed loop (assuming upstream/downstream column-major subcarrier tensors).
- Passing `--include-h2d` transfers from **pinned host memory** (`cudaMallocHost`) into the actual buffer consumed by each variant (`d_time`, `d_y`/`d_y16`, `d_Y`/`d_Ycol`).
- `ofdm_cufftxt_fp16` accounts for its mixed-precision wrapper traffic (FP32 input read, FP16 FFT read/write, FP32 active-SC write).

---

## Docs
- [`docs/NSIGHT_ROOFLINE_GUIDE.md`](docs/NSIGHT_ROOFLINE_GUIDE.md) — Running `ncu`, reading Roofline bottlenecks, and NVIDIA interview prep.
- [`docs/FORUM_AND_RESUME_DRAFT.md`](docs/FORUM_AND_RESUME_DRAFT.md) — Copy-paste drafts for the Aerial Forum Spotlight, LinkedIn, Resume, and Referral DMs.
