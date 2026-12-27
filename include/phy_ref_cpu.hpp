#pragma once

#include "phy_types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <random>
#include <vector>

namespace apb {

inline LatencyStats compute_stats(std::vector<double> samples_us) {
    LatencyStats s;
    if (samples_us.empty()) return s;
    std::sort(samples_us.begin(), samples_us.end());
    const size_t n = samples_us.size();
    s.min_us = samples_us.front();
    s.max_us = samples_us.back();
    const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    s.mean_us = sum / static_cast<double>(n);
    double sq = 0.0;
    for (double v : samples_us) {
        const double d = v - s.mean_us;
        sq += d * d;
    }
    s.std_us = std::sqrt(sq / static_cast<double>(n));
    auto pct = [&](double p) -> double {
        const double idx = p * static_cast<double>(n - 1);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(lo + 1, n - 1);
        const double frac = idx - static_cast<double>(lo);
        return samples_us[lo] * (1.0 - frac) + samples_us[hi] * frac;
    };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    return s;
}

inline ErrorMetrics compute_error(const std::vector<ComplexF32>& ref,
                                  const std::vector<ComplexF32>& got) {
    ErrorMetrics m;
    double err_pow = 0.0;
    double ref_pow = 0.0;
    const size_t n = std::min(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        const double dr = static_cast<double>(got[i].re) - static_cast<double>(ref[i].re);
        const double di = static_cast<double>(got[i].im) - static_cast<double>(ref[i].im);
        const double e2 = dr * dr + di * di;
        const double e = std::sqrt(e2);
        if (e > m.max_abs_err) m.max_abs_err = e;
        err_pow += e2;
        ref_pow += static_cast<double>(ref[i].re) * ref[i].re +
                   static_cast<double>(ref[i].im) * ref[i].im;
    }
    const double nmse = ref_pow > 0.0 ? err_pow / ref_pow : err_pow;
    m.nmse_db = (nmse > 1e-20) ? 10.0 * std::log10(nmse) : -200.0;
    m.evm_pct = 100.0 * std::sqrt(std::max(0.0, nmse));
    return m;
}

// Deterministic iterative Cooley-Tukey radix-2 FFT (requires power-of-2 n).
inline void cpu_fft_radix2(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    constexpr double kPi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// Kernel 1 CPU reference: CP removal + FFT + FFT-shift + extract active n_sc bins + 1/sqrt(N)
// Output layout: [rx][sym][sc]
inline void cpu_ofdm_demod(const SlotConfig& cfg,
                           const std::vector<ComplexF32>& time_in,
                           std::vector<ComplexF32>& freq_out) {
    const int rx_stride_t = cfg.rx_time_samples();
    const int batch = cfg.batch_ofdm();
    const double scale = 1.0 / std::sqrt(static_cast<double>(cfg.n_fft));
    const int half_sc = cfg.n_sc / 2;
    freq_out.assign(static_cast<size_t>(batch) * cfg.n_sc, {});

    std::vector<std::complex<double>> buf(cfg.n_fft);
    for (int rx = 0; rx < cfg.n_rx; ++rx) {
        const size_t rx_base_t = static_cast<size_t>(rx) * rx_stride_t;
        for (int s = 0; s < cfg.n_sym; ++s) {
            const size_t base_t = rx_base_t + cfg.sym_time_offset(s) + cfg.sym_cp_len(s);
            for (int k = 0; k < cfg.n_fft; ++k) {
                const ComplexF32 sample = time_in[base_t + k];
                buf[k] = {static_cast<double>(sample.re), static_cast<double>(sample.im)};
            }
            cpu_fft_radix2(buf);
            // FFT-shifted centered extraction matching 3GPP resource grid (even n_fft/n_sc)
            const size_t base_f = static_cast<size_t>(rx * cfg.n_sym + s) * cfg.n_sc;
            for (int i = 0; i < cfg.n_sc; ++i) {
                const int shifted = i - half_sc;
                const int bin = (shifted >= 0) ? shifted : (cfg.n_fft + shifted);
                freq_out[base_f + i] = ComplexF32(
                    static_cast<float>(buf[bin].real() * scale),
                    static_cast<float>(buf[bin].imag() * scale));
            }
        }
    }
}

// Kernel 2 CPU reference: DMRS LS Channel Est + Linear Interp + 1-Tap MMSE Equalization
// y_grid layout: [rx][sym][sc], pilot_tx layout: [n_pilots]
inline void cpu_chest_eq(const SlotConfig& cfg,
                         const std::vector<ComplexF32>& y_grid,
                         const std::vector<ComplexF32>& pilot_tx,
                         std::vector<ComplexF32>& h_est_out,
                         std::vector<ComplexF32>& x_eq_out) {
    const int n_sc = cfg.n_sc;
    const int stride = cfg.pilot_stride;
    const int n_pilots = (n_sc + stride - 1) / stride;
    h_est_out.assign(static_cast<size_t>(cfg.n_rx) * n_sc, {});
    x_eq_out.assign(static_cast<size_t>(cfg.n_rx) * cfg.n_sym * n_sc, {});

    for (int rx = 0; rx < cfg.n_rx; ++rx) {
        const size_t dmrs_base = (static_cast<size_t>(rx) * cfg.n_sym + cfg.dmrs_sym) * n_sc;
        std::vector<std::complex<double>> hp(n_pilots);
        for (int p = 0; p < n_pilots; ++p) {
            const int k = p * stride;
            const std::complex<double> y(y_grid[dmrs_base + k].re, y_grid[dmrs_base + k].im);
            const std::complex<double> x(pilot_tx[p].re, pilot_tx[p].im);
            hp[p] = y / x;
        }
        // Linear interpolation across subcarriers (edge clamping)
        for (int k = 0; k < n_sc; ++k) {
            int p0 = k / stride;
            if (p0 >= n_pilots - 1) {
                const auto v = hp[n_pilots - 1];
                h_est_out[static_cast<size_t>(rx) * n_sc + k] =
                    ComplexF32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
            } else {
                const int k0 = p0 * stride;
                const double t = static_cast<double>(k - k0) / static_cast<double>(stride);
                const auto v = (1.0 - t) * hp[p0] + t * hp[p0 + 1];
                h_est_out[static_cast<size_t>(rx) * n_sc + k] =
                    ComplexF32(static_cast<float>(v.real()), static_cast<float>(v.imag()));
            }
        }
        // 1-tap MMSE equalization across all symbols in the slot
        for (int sym = 0; sym < cfg.n_sym; ++sym) {
            const size_t base = (static_cast<size_t>(rx) * cfg.n_sym + sym) * n_sc;
            for (int k = 0; k < n_sc; ++k) {
                const ComplexF32 hf = h_est_out[static_cast<size_t>(rx) * n_sc + k];
                const std::complex<double> h(hf.re, hf.im);
                const std::complex<double> y(y_grid[base + k].re, y_grid[base + k].im);
                const double denom = std::norm(h) + static_cast<double>(cfg.noise_var);
                const std::complex<double> xhat = (std::conj(h) * y) / denom;
                x_eq_out[base + k] = ComplexF32(
                    static_cast<float>(xhat.real()), static_cast<float>(xhat.imag()));
            }
        }
    }
}

// Kernel 3 CPU reference: Per-subcarrier MU-MIMO LMMSE Equalization via Hermitian Cholesky
// Layout: H[sc][rx][tx], Y[sc][sym][rx], X_hat[sc][sym][tx]
inline bool cpu_mimo_lmmse(const SlotConfig& cfg,
                           const std::vector<ComplexF32>& H,
                           const std::vector<ComplexF32>& Y,
                           std::vector<ComplexF32>& X_hat) {
    const int sc = cfg.n_sc;
    const int rx = cfg.n_rx;
    const int tx = cfg.n_tx;
    const int sym = cfg.n_sym;
    X_hat.assign(static_cast<size_t>(sc) * sym * tx, {});

    std::vector<std::complex<double>> G(tx * tx);
    std::vector<std::complex<double>> L(tx * tx);
    std::vector<std::complex<double>> rhs(tx);
    std::vector<std::complex<double>> z(tx);
    std::vector<std::complex<double>> x(tx);

    for (int k = 0; k < sc; ++k) {
        const size_t h_base = static_cast<size_t>(k) * rx * tx;
        // G = H^H * H + noise_var * I
        for (int i = 0; i < tx; ++i) {
            for (int j = 0; j < tx; ++j) {
                std::complex<double> sum(0.0, 0.0);
                for (int r = 0; r < rx; ++r) {
                    const ComplexF32 a = H[h_base + r * tx + i];
                    const ComplexF32 b = H[h_base + r * tx + j];
                    sum += std::conj(std::complex<double>(a.re, a.im)) *
                           std::complex<double>(b.re, b.im);
                }
                if (i == j) sum += static_cast<double>(cfg.noise_var);
                G[i * tx + j] = sum;
            }
        }

        // Cholesky factorization G = L * L^H
        std::fill(L.begin(), L.end(), std::complex<double>(0.0, 0.0));
        for (int i = 0; i < tx; ++i) {
            for (int j = 0; j <= i; ++j) {
                std::complex<double> sum = G[i * tx + j];
                for (int m = 0; m < j; ++m) {
                    sum -= L[i * tx + m] * std::conj(L[j * tx + m]);
                }
                if (i == j) {
                    if (sum.real() <= 0.0) return false;
                    L[i * tx + i] = std::complex<double>(std::sqrt(sum.real()), 0.0);
                } else {
                    L[i * tx + j] = sum / L[j * tx + j].real();
                }
            }
        }

        // Solve for each OFDM symbol in the slot
        for (int s = 0; s < sym; ++s) {
            const size_t y_base = (static_cast<size_t>(k) * sym + s) * rx;
            for (int i = 0; i < tx; ++i) {
                std::complex<double> sum(0.0, 0.0);
                for (int r = 0; r < rx; ++r) {
                    const ComplexF32 a = H[h_base + r * tx + i];
                    const ComplexF32 yv = Y[y_base + r];
                    sum += std::conj(std::complex<double>(a.re, a.im)) *
                           std::complex<double>(yv.re, yv.im);
                }
                rhs[i] = sum;
            }
            // Forward substitution: L z = rhs
            for (int i = 0; i < tx; ++i) {
                std::complex<double> sum = rhs[i];
                for (int m = 0; m < i; ++m) sum -= L[i * tx + m] * z[m];
                z[i] = sum / L[i * tx + i].real();
            }
            // Backward substitution: L^H x = z
            for (int i = tx - 1; i >= 0; --i) {
                std::complex<double> sum = z[i];
                for (int m = i + 1; m < tx; ++m) sum -= std::conj(L[m * tx + i]) * x[m];
                x[i] = sum / L[i * tx + i].real();
            }
            const size_t x_base = (static_cast<size_t>(k) * sym + s) * tx;
            for (int i = 0; i < tx; ++i) {
                X_hat[x_base + i] = ComplexF32(
                    static_cast<float>(x[i].real()), static_cast<float>(x[i].imag()));
            }
        }
    }
    return true;
}

// Deterministic QPSK/Gaussian input generator for reproducible benchmarks
inline void fill_complex_normal(std::vector<ComplexF32>& buf, uint32_t seed, float stddev = 0.70710678f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    for (auto& v : buf) {
        v.re = dist(rng);
        v.im = dist(rng);
    }
}

inline void fill_qpsk_pilots(std::vector<ComplexF32>& buf, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bit(0, 1);
    constexpr float kInvSqrt2 = 0.70710678f;
    for (auto& v : buf) {
        v.re = bit(rng) ? kInvSqrt2 : -kInvSqrt2;
        v.im = bit(rng) ? kInvSqrt2 : -kInvSqrt2;
    }
}

} // namespace apb
