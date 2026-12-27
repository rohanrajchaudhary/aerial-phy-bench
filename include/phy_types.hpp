#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace apb {

struct ComplexF32 {
    float re;
    float im;

    ComplexF32() : re(0.0f), im(0.0f) {}
    ComplexF32(float r, float i) : re(r), im(i) {}
};

// 3GPP TS 38.211 slot configuration for OFDM PHY microbenchmarks.
struct SlotConfig {
    std::string preset;
    int n_fft;            // FFT size (e.g., 1024, 2048, 4096)
    int cp_len;           // Normal CP length for symbols 1..n_sym-1 (samples)
    int cp_len_0;         // Extended CP length for symbol 0 per 3GPP TS 38.211 (0.5 ms boundary)
    int n_sym;            // OFDM symbols per slot (14 for normal CP)
    int n_sc;             // Active subcarriers (e.g., 612, 1272, 3276)
    int n_rx;             // Receive antennas (gNB)
    int n_tx;             // Transmit layers (UE MU-MIMO)
    int pilot_stride;     // DMRS pilot spacing in subcarriers (e.g., 2 or 4)
    int dmrs_sym;         // DMRS symbol index (e.g., 2)
    float scs_khz;        // Subcarrier spacing in kHz (30 kHz -> 500 us slot)
    float noise_var;      // Noise variance sigma^2 (linear)

    double slot_budget_us() const {
        // 14 symbols with normal CP occupies 1 ms / 2^mu -> 500 us at 30 kHz SCS.
        return 1000.0 * (15.0 / static_cast<double>(scs_khz));
    }

    int sym_cp_len(int sym) const { return (sym == 0) ? cp_len_0 : cp_len; }
    int rx_time_samples() const { return n_sym * n_fft + cp_len_0 + (n_sym - 1) * cp_len; }
    int sym_time_offset(int sym) const {
        return (sym == 0) ? 0 : (n_fft + cp_len_0) + (sym - 1) * (n_fft + cp_len);
    }
    size_t total_time_samples() const {
        return static_cast<size_t>(n_rx) * static_cast<size_t>(rx_time_samples());
    }
    int batch_ofdm() const { return n_rx * n_sym; }
    int total_re_rx() const { return n_rx * n_sym * n_sc; }
    int total_re_tx() const { return n_tx * n_sym * n_sc; }
};

inline SlotConfig make_preset(const std::string& name) {
    // 3GPP TS 38.211 normal CP at mu=1 (30 kHz SCS):
    //   cp_len_0 = cp_len + n_fft / 64  (symbol 0 at 0.5 ms boundary)
    //   total per slot/rx = 15 * n_fft  (e.g., 61440 samples = 0.5 ms @ 122.88 MHz)
    if (name == "tiny") {
        // Fast debug / CPU verification preset (3840 samples/rx)
        return {"tiny", 256, 18, 22, 14, 144, 4, 2, 4, 2, 30.0f, 0.05f};
    }
    if (name == "sub6_20mhz") {
        // 20 MHz NR, 30 kHz SCS, 51 PRBs (612 active SC, 15360 samples/rx)
        return {"sub6_20mhz", 1024, 72, 88, 14, 612, 8, 4, 2, 2, 30.0f, 0.05f};
    }
    if (name == "sub6_40mhz") {
        // 40 MHz NR, 30 kHz SCS, 106 PRBs (1272 active SC, 30720 samples/rx)
        return {"sub6_40mhz", 2048, 144, 176, 14, 1272, 8, 4, 2, 2, 30.0f, 0.05f};
    }
    if (name == "sub6_100mhz") {
        // 100 MHz NR, 30 kHz SCS, 273 PRBs (3276 active SC, 61440 samples/rx)
        return {"sub6_100mhz", 4096, 288, 352, 14, 3276, 8, 4, 2, 2, 30.0f, 0.05f};
    }
    // Default: 100 MHz fits comfortably inside RTX 2050 4 GB VRAM
    return {"sub6_100mhz", 4096, 288, 352, 14, 3276, 8, 4, 2, 2, 30.0f, 0.05f};
}

// Analytical Roofline FLOPs and minimum DRAM bytes (complex FP32 = 8 bytes)
struct RooflineEstimate {
    double flops;
    double bytes;
    double arithmetic_intensity() const { return bytes > 0.0 ? flops / bytes : 0.0; }
};

inline RooflineEstimate estimate_ofdm_demod(const SlotConfig& cfg) {
    // Batched radix-2 FFT: 5 * N * log2(N) FLOPs per FFT + 1 scale per output bin
    const double n = static_cast<double>(cfg.n_fft);
    const double batch = static_cast<double>(cfg.batch_ofdm());
    const double flops = batch * (5.0 * n * std::log2(n) + 2.0 * cfg.n_sc);
    // Minimum read: exact 3GPP time-domain samples incl variable CP; write: active SC bins
    const double bytes = (static_cast<double>(cfg.total_time_samples()) +
                          batch * static_cast<double>(cfg.n_sc)) * sizeof(ComplexF32);
    return {flops, bytes};
}

inline RooflineEstimate estimate_chest_eq(const SlotConfig& cfg) {
    // Per RX antenna, per symbol, per subcarrier:
    //   LS at pilot SC: complex div (~8 FLOPs) + linear interp (~6 FLOPs/SC)
    //   1-tap MMSE eq: H^* * y / (|H|^2 + sigma^2) (~12 FLOPs/SC)
    const double n_pilots = static_cast<double>((cfg.n_sc + cfg.pilot_stride - 1) / cfg.pilot_stride);
    const double ls_flops = static_cast<double>(cfg.n_rx) * n_pilots * 8.0;
    const double interp_flops = static_cast<double>(cfg.n_rx) * cfg.n_sc * 6.0;
    const double eq_flops = static_cast<double>(cfg.total_re_rx()) * 12.0;
    // Minimum traffic: read Y grid (n_rx * n_sym * n_sc) + known pilots + write X_hat & H_hat
    const double bytes = (static_cast<double>(cfg.total_re_rx()) * 2.0 +
                          static_cast<double>(cfg.n_rx * cfg.n_sc) +
                          n_pilots) * sizeof(ComplexF32);
    return {ls_flops + interp_flops + eq_flops, bytes};
}

inline RooflineEstimate estimate_mimo_lmmse(const SlotConfig& cfg) {
    // Per subcarrier (n_sc independent problems):
    //   G = H^H * H + sigma^2 I : n_tx * n_tx * n_rx complex MACs (8 FLOPs each)
    //   Solve G * z = H^H * y   : roughly (4/3) * n_tx^3 + 8 * n_rx * n_tx per symbol
    //   Cholesky factor G once per subcarrier, solve n_sym RHS vectors
    const double tx = static_cast<double>(cfg.n_tx);
    const double rx = static_cast<double>(cfg.n_rx);
    const double sym = static_cast<double>(cfg.n_sym);
    const double sc = static_cast<double>(cfg.n_sc);
    const double gram_flops = 8.0 * tx * tx * rx;
    const double chol_flops = (4.0 / 3.0) * tx * tx * tx * 2.0;
    const double rhs_flops = sym * (8.0 * tx * rx + 8.0 * tx * tx);
    const double flops = sc * (gram_flops + chol_flops + rhs_flops);

    // Minimum traffic: read H (sc * rx * tx), read Y (sc * sym * rx), write X_hat (sc * sym * tx)
    const double elems = sc * (rx * tx + sym * rx + sym * tx);
    return {flops, elems * sizeof(ComplexF32)};
}

struct LatencyStats {
    double mean_us = 0.0;
    double std_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
};

struct ErrorMetrics {
    double max_abs_err = 0.0;
    double nmse_db = -200.0;
    double evm_pct = 0.0;
};

} // namespace apb
