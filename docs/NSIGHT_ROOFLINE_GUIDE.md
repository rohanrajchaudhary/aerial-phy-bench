# Nsight Compute & Roofline Profiling Guide (`aerial-phy-bench`)

NVIDIA DevTech, Systems Software, and AI-RAN interviewers don't just want "it ran faster" — they want to know **why** it was slow and **how close it is to the hardware limit**.

## 1. Run Profiling on RTX 2050 (`sm_86`) or Linux GPU

```bash
chmod +x scripts/profile_ncu.sh
./scripts/profile_ncu.sh sub6_100mhz ./build/aerial_phy_bench results/ncu
```

> On bare-metal Linux, if you see `ERR_NVGPUCTRPERM`, run with `sudo` or enable profiling counters in the NVIDIA driver. On Windows PowerShell, open `Nsight Compute` GUI (`ncu-ui`) and launch `build\Release\aerial_phy_bench.exe --preset sub6_100mhz --warmup 5 --iters 5`.

## 2. How to Read Every Metric for Each PHY Kernel

| Kernel | Expected Regime | What to Check in `ncu-ui` | Next Optimization Hypothesis |
|---|---|---|---|
| `ofdm_strided_cufft_fp32` | Memory-bound | `gpu__dram_throughput` %, `cufft` radix decomposition | Strided zero-copy skips CP strip; FP16 `cufftXt` halves DRAM traffic |
| `chest_eq_unfused_fp32` | Memory-bound + launch overhead | 3 kernel launches, L2 hit rate | Fuse LS + linear interp + 1-tap MMSE into 1 pass |
| `chest_eq_fused_smem_fp32` | Memory-bound | `dram__bytes.sum` drop vs unfused | Compare against FP16 I/O (`half2` cuts DRAM bytes ~2x) |
| `mimo_lmmse_naive_fp32` | Latency/Memory-bound | `long_scoreboard` stalls, uncoalesced H/Y loads | Block-per-subcarrier SMEM + register reuse |
| `mimo_lmmse_smem_fp32` | Small-matrix launch/compute | `barrier` stalls, `warps_active` occupancy | Warp-shuffle Cholesky or persistent multi-subcarrier blocks |
| `mimo_lmmse_cublas_fp32` | Library overhead vs compute | Launch gap across 4 batched calls | Compare fusing Gram+Cholesky+Solve vs 4 cuBLAS calls! |

## 3. Interview Questions You Can Now Answer Confidently

1. **Why compare against `cuBLAS`/`cuFFT` instead of a naive CPU loop?**
   A naive single-threaded CPU loop wastes SIMD/cache and exaggerates speedups by 1000x. Real engineering compares against vendor-tuned libraries (`cuFFT`, `cuBLAS`), PyTorch/Sionna eager & compiled, and theoretical **Roofline peak bandwidth / peak FLOPS**.
2. **Why measure `p50 / p95 / p99` µs instead of mean?**
   In 3GPP 5G NR (`30 kHz SCS`), the slot budget is **500 µs**. A base station misses a slot deadline on tail latency (`p99`), not on average latency.
3. **Why toggle `--include-h2d` vs GPUDirect mode?**
   PCIe `H2D` copies often dominate tiny microsecond kernels. Real **NVIDIA Aerial** systems bypass host DRAM using **GPUDirect RDMA** (DOCA/ConnectX NIC straight to GPU VRAM).
4. **Why test FP16 with EVM/NMSE?**
   Precision reduction (`FP32 -> FP16`) doubles effective bandwidth on memory-bound PHY blocks, but only if **EVM % / NMSE (dB)** stays within 3GPP modulation requirements (e.g., 256-QAM needs low EVM).
