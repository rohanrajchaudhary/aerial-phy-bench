#!/usr/bin/env python3
"""
PyTorch 5G NR PHY baseline benchmark for aerial-phy-bench (with optional
NVIDIA Sionna 2.2.1 version detection).

Note: Benchmark operators currently use PyTorch directly (`torch.fft`,
piecewise linear interpolation matching C++/CUDA, and `torch.linalg.solve`),
NOT `sionna.phy` layer objects.

Outputs the EXACT same CSV schema as the CUDA C++ binary so plots and
comparisons stay apples-to-apples on identical 5G NR slot shapes.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List


@dataclass(frozen=True)
class SlotConfig:
    preset: str
    n_fft: int
    cp_len: int
    cp_len_0: int
    n_sym: int
    n_sc: int
    n_rx: int
    n_tx: int
    pilot_stride: int
    dmrs_sym: int
    scs_khz: float = 30.0
    noise_var: float = 0.05

    @property
    def slot_budget_us(self) -> float:
        return 1000.0 * (15.0 / self.scs_khz)

    @property
    def rx_time_samples(self) -> int:
        return self.n_sym * self.n_fft + self.cp_len_0 + (self.n_sym - 1) * self.cp_len

    @property
    def total_time_samples(self) -> int:
        return self.n_rx * self.rx_time_samples

    @property
    def batch_ofdm(self) -> int:
        return self.n_rx * self.n_sym

    @property
    def n_pilots(self) -> int:
        return (self.n_sc + self.pilot_stride - 1) // self.pilot_stride


PRESETS = {
    "tiny": SlotConfig("tiny", 256, 18, 22, 14, 144, 4, 2, 4, 2),
    "sub6_20mhz": SlotConfig("sub6_20mhz", 1024, 72, 88, 14, 612, 8, 4, 2, 2),
    "sub6_40mhz": SlotConfig("sub6_40mhz", 2048, 144, 176, 14, 1272, 8, 4, 2, 2),
    "sub6_100mhz": SlotConfig("sub6_100mhz", 4096, 288, 352, 14, 3276, 8, 4, 2, 2),
}


def roofline_ofdm(cfg: SlotConfig) -> tuple[float, float]:
    flops = cfg.batch_ofdm * (5.0 * cfg.n_fft * math.log2(cfg.n_fft) + 2.0 * cfg.n_sc)
    bytes_ = (cfg.total_time_samples + cfg.batch_ofdm * cfg.n_sc) * 8.0
    return flops, bytes_


def roofline_chest_eq(cfg: SlotConfig) -> tuple[float, float]:
    ls_flops = cfg.n_rx * cfg.n_pilots * 8.0
    interp_flops = cfg.n_rx * cfg.n_sc * 6.0
    eq_flops = cfg.n_rx * cfg.n_sym * cfg.n_sc * 12.0
    bytes_ = (cfg.n_rx * cfg.n_sym * cfg.n_sc * 2.0 + cfg.n_rx * cfg.n_sc + cfg.n_pilots) * 8.0
    return ls_flops + interp_flops + eq_flops, bytes_


def roofline_mimo(cfg: SlotConfig) -> tuple[float, float]:
    tx, rx, sym, sc = cfg.n_tx, cfg.n_rx, cfg.n_sym, cfg.n_sc
    flops = sc * (8.0 * tx * tx * rx + (8.0 / 3.0) * tx**3 + sym * (8.0 * tx * rx + 8.0 * tx * tx))
    bytes_ = sc * (rx * tx + sym * rx + sym * tx) * 8.0
    return flops, bytes_


def percentile(sorted_vals: List[float], p: float) -> float:
    idx = p * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def measure_torch(fn: Callable[[], object], device, warmup: int, iters: int) -> dict:
    import torch

    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        samples = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(device)
            samples.append(s.elapsed_time(e) * 1000.0)  # us
    else:
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1000.0)

    samples.sort()
    return {
        "mean_us": sum(samples) / len(samples),
        "p50_us": percentile(samples, 0.50),
        "p95_us": percentile(samples, 0.95),
        "p99_us": percentile(samples, 0.99),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sionna 2.2 / PyTorch 5G NR PHY baseline")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="sub6_100mhz")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--compile", action="store_true", help="Also benchmark torch.compile variants")
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required to run sionna_baseline.py. "
            "Install with: pip install torch sionna"
        ) from exc

    sionna_ver = "not-installed"
    try:
        import sionna  # noqa: F401
        sionna_ver = getattr(sionna, "__version__", "unknown")
    except ImportError:
        pass

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda:0" if use_cuda else "cpu")
    cfg = PRESETS[args.preset]

    print("=" * 96)
    dev_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    print(f"Device       : {dev_name} | PyTorch={torch.__version__} | Sionna={sionna_ver}")
    print(f"Preset       : {cfg.preset} (N_FFT={cfg.n_fft}, CP0/CP={cfg.cp_len_0}/{cfg.cp_len}, N_SC={cfg.n_sc}, "
          f"N_SYM={cfg.n_sym}, N_RX={cfg.n_rx}, N_TX={cfg.n_tx})")
    print(f"Slot Budget  : {cfg.slot_budget_us:.1f} us | Warmup={args.warmup} | Iters={args.iters}")
    print("=" * 96)
    print(f"{'Kernel':<30} | {'p50 us':>7} | {'p95 us':>7} | {'p99 us':>7} | {'% Slot':>6} | {'GFLOPS':>7} | {'GB/s':>6}")
    print("-" * 96)

    rows = []

    def log_row(block: str, name: str, st: dict, rf: tuple[float, float]) -> None:
        flops, bytes_ = rf
        gflops = (flops / 1e9) / (st["p50_us"] / 1e6)
        gbs = (bytes_ / 1e9) / (st["p50_us"] / 1e6)
        pct = 100.0 * st["p50_us"] / cfg.slot_budget_us
        print(f"{name:<30} | {st['p50_us']:7.2f} | {st['p95_us']:7.2f} | {st['p99_us']:7.2f} | "
              f"{pct:5.1f}% | {gflops:7.1f} | {gbs:6.1f}")
        rows.append({
            "preset": cfg.preset,
            "block": block,
            "kernel": name,
            "include_h2d": 0,
            "mean_us": f"{st['mean_us']:.4f}",
            "p50_us": f"{st['p50_us']:.4f}",
            "p95_us": f"{st['p95_us']:.4f}",
            "p99_us": f"{st['p99_us']:.4f}",
            "gflops": f"{gflops:.3f}",
            "gbs": f"{gbs:.3f}",
            "arith_intensity": f"{flops / bytes_:.4f}",
            "nmse_db": "0.000000",
            "evm_pct": "0.000000",
        })

    torch.manual_seed(2026)

    # 1. Batched OFDM Demodulation with exact 3GPP TS 38.211 normal CP (extended CP on symbol 0)
    t_in = torch.randn(cfg.n_rx, cfg.rx_time_samples, dtype=torch.complex64, device=device)
    sym0_len = cfg.n_fft + cfg.cp_len_0
    scale = 1.0 / math.sqrt(cfg.n_fft)
    start_sc = (cfg.n_fft - cfg.n_sc) // 2

    def ofdm_eager():
        s0 = t_in[:, cfg.cp_len_0:sym0_len].unsqueeze(1)
        if cfg.n_sym > 1:
            rest = t_in[:, sym0_len:].view(cfg.n_rx, cfg.n_sym - 1, cfg.n_fft + cfg.cp_len)[:, :, cfg.cp_len:]
            x = torch.cat((s0, rest), dim=1)
        else:
            x = s0
        y = torch.fft.fftshift(torch.fft.fft(x, dim=-1), dim=-1)
        return y[:, :, start_sc:start_sc + cfg.n_sc] * scale

    log_row("ofdm_demod", "pytorch_ofdm_eager_fp32",
            measure_torch(ofdm_eager, device, args.warmup, args.iters), roofline_ofdm(cfg))

    # 2. LS Channel Est + Tail-Clamped Linear Interp + 1-Tap MMSE Equalization
    # Precompute interpolation indices & weights matching cpu_chest_eq / CUDA kernels exactly
    y_grid = torch.randn(cfg.n_rx, cfg.n_sym, cfg.n_sc, dtype=torch.complex64, device=device)
    pilots = torch.sign(torch.randn(cfg.n_pilots, device=device)) + 1j * torch.sign(torch.randn(cfg.n_pilots, device=device))
    pilots = (pilots * (1.0 / math.sqrt(2.0))).to(torch.complex64)
    pilot_idx = torch.arange(0, cfg.n_sc, cfg.pilot_stride, device=device)
    k_idx = torch.arange(cfg.n_sc, device=device)
    if cfg.n_pilots > 1:
        p0_idx = torch.clamp(k_idx // cfg.pilot_stride, max=cfg.n_pilots - 2)
        p1_idx = p0_idx + 1
        interp_t = torch.clamp((k_idx - p0_idx * cfg.pilot_stride).to(torch.float32) / cfg.pilot_stride, 0.0, 1.0)
    else:
        p0_idx = torch.zeros(cfg.n_sc, dtype=torch.long, device=device)
        p1_idx = p0_idx
        interp_t = torch.zeros(cfg.n_sc, dtype=torch.float32, device=device)

    def chest_eq_eager():
        hp = y_grid[:, cfg.dmrs_sym, pilot_idx] / pilots.unsqueeze(0)
        h_est = (1.0 - interp_t) * hp[:, p0_idx] + interp_t * hp[:, p1_idx]
        denom = (h_est.abs() ** 2 + cfg.noise_var).unsqueeze(1)
        return (h_est.conj().unsqueeze(1) * y_grid) / denom

    log_row("chest_eq", "pytorch_chest_eq_eager_fp32",
            measure_torch(chest_eq_eager, device, args.warmup, args.iters), roofline_chest_eq(cfg))

    # 3. Batched MU-MIMO LMMSE Equalization (H^H H + sigma^2 I)^{-1} H^H Y
    H = torch.randn(cfg.n_sc, cfg.n_rx, cfg.n_tx, dtype=torch.complex64, device=device)
    Y = torch.randn(cfg.n_sc, cfg.n_rx, cfg.n_sym, dtype=torch.complex64, device=device)
    eye = torch.eye(cfg.n_tx, dtype=torch.complex64, device=device).unsqueeze(0) * cfg.noise_var

    def mimo_eager():
        Hh = H.conj().transpose(-2, -1)
        G = torch.matmul(Hh, H) + eye
        rhs = torch.matmul(Hh, Y)
        return torch.linalg.solve(G, rhs)

    log_row("mimo_lmmse", "pytorch_mimo_lmmse_eager_fp32",
            measure_torch(mimo_eager, device, args.warmup, args.iters), roofline_mimo(cfg))

    # Optional torch.compile check (only on CUDA or when explicitly requested)
    if args.compile and hasattr(torch, "compile"):
        for blk, name, fn, rf in [
            ("ofdm_demod", "pytorch_ofdm_compiled_fp32", ofdm_eager, roofline_ofdm(cfg)),
            ("chest_eq", "pytorch_chest_eq_compiled_fp32", chest_eq_eager, roofline_chest_eq(cfg)),
            ("mimo_lmmse", "pytorch_mimo_lmmse_compiled_fp32", mimo_eager, roofline_mimo(cfg)),
        ]:
            try:
                cfn = torch.compile(fn)
                log_row(blk, name, measure_torch(cfn, device, args.warmup, args.iters), rf)
            except Exception as exc:
                print(f"{name:<30} | SKIPPED ({exc})")

    print("-" * 96)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved CSV -> {args.csv}")


if __name__ == "__main__":
    main()
