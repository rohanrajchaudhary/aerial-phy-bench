#include "phy_ref_cpu.hpp"
#include "phy_types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace apb;

static int g_failures = 0;

static void check_cond(bool cond, const char* name, const char* detail) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %-30s %s\n", name, detail);
        ++g_failures;
    }
}

static void test_ofdm_parseval_and_tone() {
    SlotConfig cfg = make_preset("tiny");
    const size_t n_time = cfg.total_time_samples();
    std::vector<ComplexF32> x(n_time);
    fill_complex_normal(x, 123u);

    // Check energy preservation (Parseval) on symbol 0 (cp_len_0) and symbol 1 (cp_len)
    SlotConfig full = cfg;
    full.n_sc = full.n_fft;
    std::vector<ComplexF32> X;
    cpu_ofdm_demod(full, x, X);

    double max_rel_err = 0.0;
    for (int s : {0, 1}) {
        const size_t base_t = full.sym_time_offset(s) + full.sym_cp_len(s);
        const size_t base_f = static_cast<size_t>(s) * full.n_sc;
        double e_time = 0.0, e_freq = 0.0;
        for (int k = 0; k < full.n_fft; ++k) {
            const auto st = x[base_t + k];
            e_time += static_cast<double>(st.re) * st.re + static_cast<double>(st.im) * st.im;
            const auto f = X[base_f + k];
            e_freq += static_cast<double>(f.re) * f.re + static_cast<double>(f.im) * f.im;
        }
        const double rel_err = std::abs(e_time - e_freq) / std::max(e_time, 1e-9);
        max_rel_err = std::max(max_rel_err, rel_err);
    }
    const bool ok = max_rel_err < 1e-5;
    check_cond(ok, "test_ofdm_parseval_and_tone", "rel_energy_err >= 1e-5");
    if (ok) {
        std::printf("[PASS] test_ofdm_parseval_and_tone    max_rel_err=%.3e\n", max_rel_err);
    }
}

static void test_ofdm_3gpp_normal_cp_lengths() {
    struct Expected { const char* name; int rx_samples; int cp0; int cp; };
    const Expected cases[] = {
        {"tiny", 3840, 22, 18},
        {"sub6_20mhz", 15360, 88, 72},
        {"sub6_40mhz", 30720, 176, 144},
        {"sub6_100mhz", 61440, 352, 288},
    };
    bool all_ok = true;
    for (const auto& c : cases) {
        const SlotConfig cfg = make_preset(c.name);
        const bool ok = (cfg.cp_len_0 == c.cp0) &&
                        (cfg.cp_len == c.cp) &&
                        (cfg.rx_time_samples() == c.rx_samples) &&
                        (cfg.sym_time_offset(cfg.n_sym - 1) + cfg.sym_cp_len(cfg.n_sym - 1) + cfg.n_fft == c.rx_samples);
        all_ok = all_ok && ok;
        check_cond(ok, "test_ofdm_3gpp_normal_cp", c.name);
    }
    if (all_ok) {
        std::printf("[PASS] test_ofdm_3gpp_normal_cp       all 4 presets match TS 38.211 normal CP\n");
    }
}

static void test_chest_eq_flat_channel() {
    SlotConfig cfg = make_preset("tiny");
    cfg.noise_var = 1e-6f; // near-noiseless recovery test
    const int n_pilots = (cfg.n_sc + cfg.pilot_stride - 1) / cfg.pilot_stride;
    std::vector<ComplexF32> pilots(n_pilots);
    fill_qpsk_pilots(pilots, 7u);

    // Known flat channel h = 0.8 - 0.6j (|h|=1) and known data grid
    const std::complex<float> h_true(0.8f, -0.6f);
    std::vector<ComplexF32> x_true(cfg.total_re_rx());
    fill_complex_normal(x_true, 11u);
    std::vector<ComplexF32> y_grid(cfg.total_re_rx());

    for (int rx = 0; rx < cfg.n_rx; ++rx) {
        for (int sym = 0; sym < cfg.n_sym; ++sym) {
            for (int k = 0; k < cfg.n_sc; ++k) {
                const size_t idx = (static_cast<size_t>(rx) * cfg.n_sym + sym) * cfg.n_sc + k;
                std::complex<float> s(x_true[idx].re, x_true[idx].im);
                if (sym == cfg.dmrs_sym && (k % cfg.pilot_stride == 0)) {
                    const int p = k / cfg.pilot_stride;
                    s = {pilots[p].re, pilots[p].im};
                    x_true[idx] = pilots[p];
                }
                const auto y = h_true * s;
                y_grid[idx] = ComplexF32(y.real(), y.imag());
            }
        }
    }

    std::vector<ComplexF32> h_est, x_eq;
    cpu_chest_eq(cfg, y_grid, pilots, h_est, x_eq);
    const ErrorMetrics err = compute_error(x_true, x_eq);
    const bool ok = err.max_abs_err < 1e-4;
    check_cond(ok, "test_chest_eq_flat_channel", "max_err >= 1e-4");
    if (ok) {
        std::printf("[PASS] test_chest_eq_flat_channel     max_err=%.3e nmse=%.2f dB evm=%.4f%%\n",
                    err.max_abs_err, err.nmse_db, err.evm_pct);
    }
}

static void test_chest_eq_freq_selective_and_clamping() {
    // Linear frequency-selective channel: h(k) = (1 + 0.01*k) + j*(-0.5 + 0.02*k)
    // Piecewise linear interpolation MUST recover interior subcarriers EXACTLY,
    // and tail subcarriers beyond the last pilot (141..143 for n_sc=144, stride=4)
    // MUST clamp to h(140) (NOT stretch h(140) onto k=143).
    SlotConfig cfg = make_preset("tiny");
    cfg.noise_var = 1e-6f;
    const int n_pilots = (cfg.n_sc + cfg.pilot_stride - 1) / cfg.pilot_stride;
    std::vector<ComplexF32> pilots(n_pilots);
    fill_qpsk_pilots(pilots, 55u);

    auto h_lin = [](int k) -> std::complex<double> {
        return {1.0 + 0.01 * k, -0.5 + 0.02 * k};
    };

    std::vector<ComplexF32> y_grid(cfg.total_re_rx(), ComplexF32(0.0f, 0.0f));
    for (int rx = 0; rx < cfg.n_rx; ++rx) {
        const size_t dmrs_base = (static_cast<size_t>(rx) * cfg.n_sym + cfg.dmrs_sym) * cfg.n_sc;
        for (int p = 0; p < n_pilots; ++p) {
            const int k = p * cfg.pilot_stride;
            const auto y = h_lin(k) * std::complex<double>(pilots[p].re, pilots[p].im);
            y_grid[dmrs_base + k] = ComplexF32(static_cast<float>(y.real()), static_cast<float>(y.imag()));
        }
    }

    std::vector<ComplexF32> h_est, x_eq;
    cpu_chest_eq(cfg, y_grid, pilots, h_est, x_eq);

    const int last_pilot_k = (n_pilots - 1) * cfg.pilot_stride;
    double max_err = 0.0;
    for (int k = 0; k < cfg.n_sc; ++k) {
        const auto exp_h = (k <= last_pilot_k) ? h_lin(k) : h_lin(last_pilot_k);
        const auto got_h = h_est[k];
        const double err = std::abs(std::complex<double>(got_h.re, got_h.im) - exp_h);
        max_err = std::max(max_err, err);
    }
    const bool ok = max_err < 1e-4;
    check_cond(ok, "test_chest_eq_freq_selective", "linear interp or tail clamping mismatch");
    if (ok) {
        std::printf("[PASS] test_chest_eq_freq_selective   max_h_err=%.3e (last_pilot=%d, tail clamped)\n",
                    max_err, last_pilot_k);
    }
}

static void test_mimo_lmmse_normal_equations() {
    SlotConfig cfg = make_preset("sub6_20mhz");
    const size_t n_h = static_cast<size_t>(cfg.n_sc) * cfg.n_rx * cfg.n_tx;
    const size_t n_y = static_cast<size_t>(cfg.n_sc) * cfg.n_sym * cfg.n_rx;
    std::vector<ComplexF32> H(n_h), Y(n_y), X_hat;
    fill_complex_normal(H, 2026u);
    fill_complex_normal(Y, 2027u);

    const bool chol_ok = cpu_mimo_lmmse(cfg, H, Y, X_hat);
    check_cond(chol_ok, "test_mimo_lmmse_normal_eq", "Cholesky factorization failed");
    if (!chol_ok) return;

    // Verify normal equations: (H^H H + sigma^2 I) x_hat == H^H y for every SC/symbol
    double max_res = 0.0;
    for (int k = 0; k < cfg.n_sc; ++k) {
        const size_t hb = static_cast<size_t>(k) * cfg.n_rx * cfg.n_tx;
        for (int s = 0; s < cfg.n_sym; ++s) {
            const size_t yb = (static_cast<size_t>(k) * cfg.n_sym + s) * cfg.n_rx;
            const size_t xb = (static_cast<size_t>(k) * cfg.n_sym + s) * cfg.n_tx;
            std::vector<std::complex<double>> e(cfg.n_rx);
            for (int r = 0; r < cfg.n_rx; ++r) {
                std::complex<double> hx(0.0, 0.0);
                for (int t = 0; t < cfg.n_tx; ++t) {
                    const auto hv = H[hb + r * cfg.n_tx + t];
                    const auto xv = X_hat[xb + t];
                    hx += std::complex<double>(hv.re, hv.im) * std::complex<double>(xv.re, xv.im);
                }
                const auto yv = Y[yb + r];
                e[r] = hx - std::complex<double>(yv.re, yv.im);
            }
            for (int t = 0; t < cfg.n_tx; ++t) {
                std::complex<double> res(0.0, 0.0);
                for (int r = 0; r < cfg.n_rx; ++r) {
                    const auto hv = H[hb + r * cfg.n_tx + t];
                    res += std::conj(std::complex<double>(hv.re, hv.im)) * e[r];
                }
                const auto xv = X_hat[xb + t];
                res += static_cast<double>(cfg.noise_var) * std::complex<double>(xv.re, xv.im);
                max_res = std::max(max_res, std::abs(res));
            }
        }
    }
    const bool ok = max_res < 1e-4;
    check_cond(ok, "test_mimo_lmmse_normal_eq", "max_residual >= 1e-4");
    if (ok) {
        std::printf("[PASS] test_mimo_lmmse_normal_eq      max_residual=%.3e\n", max_res);
    }
}

static void test_mimo_lmmse_singular_rejected() {
    SlotConfig cfg = make_preset("tiny");
    cfg.n_sc = 1;
    cfg.noise_var = 0.0f;
    std::vector<ComplexF32> H(cfg.n_rx * cfg.n_tx, ComplexF32(0.0f, 0.0f));
    std::vector<ComplexF32> Y(cfg.n_sym * cfg.n_rx, ComplexF32(1.0f, 0.0f));
    std::vector<ComplexF32> X_hat;
    const bool ok = !cpu_mimo_lmmse(cfg, H, Y, X_hat);
    check_cond(ok, "test_mimo_lmmse_singular", "expected false on singular Gram matrix");
    if (ok) {
        std::printf("[PASS] test_mimo_lmmse_singular       cleanly rejected rank-deficient matrix\n");
    }
}

static void print_roofline_summary() {
    std::printf("\n--- Analytical 5G NR Slot Roofline Estimates (30 kHz SCS = 500 us budget) ---\n");
    for (const char* name : {"sub6_20mhz", "sub6_40mhz", "sub6_100mhz"}) {
        const SlotConfig cfg = make_preset(name);
        const auto r1 = estimate_ofdm_demod(cfg);
        const auto r2 = estimate_chest_eq(cfg);
        const auto r3 = estimate_mimo_lmmse(cfg);
        std::printf(
            "%-12s | OFDM: %.2f MFLOPs, %.2f MB (AI=%.2f) | "
            "ChEst+Eq: %.2f MFLOPs, %.2f MB (AI=%.2f) | "
            "MIMO LMMSE: %.2f MFLOPs, %.2f MB (AI=%.2f)\n",
            name,
            r1.flops / 1e6, r1.bytes / 1e6, r1.arithmetic_intensity(),
            r2.flops / 1e6, r2.bytes / 1e6, r2.arithmetic_intensity(),
            r3.flops / 1e6, r3.bytes / 1e6, r3.arithmetic_intensity());
    }
}

int main() {
    test_ofdm_parseval_and_tone();
    test_ofdm_3gpp_normal_cp_lengths();
    test_chest_eq_flat_channel();
    test_chest_eq_freq_selective_and_clamping();
    test_mimo_lmmse_normal_equations();
    test_mimo_lmmse_singular_rejected();
    print_roofline_summary();
    if (g_failures > 0) {
        std::fprintf(stderr, "\n%d CPU PHY reference test(s) FAILED.\n", g_failures);
        return 1;
    }
    std::printf("\nAll CPU PHY reference tests PASSED.\n");
    return 0;
}
