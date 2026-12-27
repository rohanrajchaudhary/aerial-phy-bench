#include "cuda_utils.hpp"
#include "phy_ref_cpu.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace apb {
namespace {

__device__ __forceinline__ float2 c_div(float2 a, float2 b) {
    const float denom = b.x * b.x + b.y * b.y;
    if (denom <= 0.0f) return make_float2(0.0f, 0.0f);
    return make_float2((a.x * b.x + a.y * b.y) / denom,
                       (a.y * b.x - a.x * b.y) / denom);
}

// --- Unfused baseline (3 separate kernels -> global DRAM round-trips) ---
__global__ void ls_pilot_kernel(const float2* __restrict__ y_grid,
                                const float2* __restrict__ pilots,
                                float2* __restrict__ h_pilots,
                                int n_rx,
                                int n_sym,
                                int n_sc,
                                int stride,
                                int n_pilots,
                                int dmrs_sym) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rx * n_pilots;
    if (idx >= total) return;
    const int rx = idx / n_pilots;
    const int p = idx - rx * n_pilots;
    const int k = p * stride;
    const size_t y_idx = (static_cast<size_t>(rx) * n_sym + dmrs_sym) * n_sc + k;
    h_pilots[idx] = c_div(__ldg(&y_grid[y_idx]), __ldg(&pilots[p]));
}

__global__ void interp_linear_kernel(const float2* __restrict__ h_pilots,
                                     float2* __restrict__ h_est,
                                     int n_rx,
                                     int n_sc,
                                     int stride,
                                     int n_pilots) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rx * n_sc;
    if (idx >= total) return;
    const int rx = idx / n_sc;
    const int k = idx - rx * n_sc;
    int p0 = k / stride;
    const int base_p = rx * n_pilots;
    if (p0 >= n_pilots - 1) {
        h_est[idx] = __ldg(&h_pilots[base_p + n_pilots - 1]);
    } else {
        const float2 a = __ldg(&h_pilots[base_p + p0]);
        const float2 b = __ldg(&h_pilots[base_p + p0 + 1]);
        const float t = static_cast<float>(k - p0 * stride) / static_cast<float>(stride);
        h_est[idx] = make_float2(fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y));
    }
}

__global__ void eq_1tap_mmse_kernel(const float2* __restrict__ y_grid,
                                    const float2* __restrict__ h_est,
                                    float2* __restrict__ x_eq,
                                    int n_rx,
                                    int n_sym,
                                    int n_sc,
                                    float noise_var) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rx * n_sym * n_sc;
    if (idx >= total) return;
    const int rx = idx / (n_sym * n_sc);
    const int k = idx % n_sc;
    const float2 h = __ldg(&h_est[rx * n_sc + k]);
    const float2 y = __ldg(&y_grid[idx]);
    const float inv_denom = 1.0f / (h.x * h.x + h.y * h.y + noise_var);
    x_eq[idx] = make_float2((h.x * y.x + h.y * y.y) * inv_denom,
                            (h.x * y.y - h.y * y.x) * inv_denom);
}

// --- Fused kernel: 1 block per RX antenna handles LS + linear interp + 1-tap MMSE eq ---
// Keeps H_est in registers across all n_sym symbols -> eliminates intermediate DRAM writes!
__global__ void chest_eq_fused_fp32_kernel(const float2* __restrict__ y_grid,
                                           const float2* __restrict__ pilots,
                                           float2* __restrict__ h_est_out,
                                           float2* __restrict__ x_eq_out,
                                           int n_sym,
                                           int n_sc,
                                           int stride,
                                           int n_pilots,
                                           int dmrs_sym,
                                           float noise_var) {
    const int rx = blockIdx.x;
    extern __shared__ float2 s_hp[];

    // Stage 1: Coalesced LS estimate at pilot positions into shared memory
    const size_t dmrs_base = (static_cast<size_t>(rx) * n_sym + dmrs_sym) * n_sc;
    for (int p = threadIdx.x; p < n_pilots; p += blockDim.x) {
        const int k = p * stride;
        s_hp[p] = c_div(__ldg(&y_grid[dmrs_base + k]), __ldg(&pilots[p]));
    }
    __syncthreads();

    // Stage 2: Interpolate H(k) into registers, write H_est once, and equalize all symbols
    const float inv_stride = 1.0f / static_cast<float>(stride);
    const size_t rx_base = static_cast<size_t>(rx) * n_sym * n_sc;
    const size_t h_base = static_cast<size_t>(rx) * n_sc;

    for (int k = threadIdx.x; k < n_sc; k += blockDim.x) {
        const int p0 = k / stride;
        float2 h;
        if (p0 >= n_pilots - 1) {
            h = s_hp[n_pilots - 1];
        } else {
            const float2 a = s_hp[p0];
            const float2 b = s_hp[p0 + 1];
            const float t = static_cast<float>(k - p0 * stride) * inv_stride;
            h = make_float2(fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y));
        }
        h_est_out[h_base + k] = h;

        const float inv_denom = 1.0f / (h.x * h.x + h.y * h.y + noise_var);
        const float hr = h.x * inv_denom;
        const float hi = h.y * inv_denom;

        #pragma unroll 4
        for (int s = 0; s < n_sym; ++s) {
            const size_t idx = rx_base + static_cast<size_t>(s) * n_sc + k;
            const float2 y = __ldg(&y_grid[idx]);
            x_eq_out[idx] = make_float2(hr * y.x + hi * y.y, hr * y.y - hi * y.x);
        }
    }
}

// --- Fused FP16-storage / FP32-compute kernel (cuts DRAM traffic in half!) ---
__global__ void chest_eq_fused_fp16io_kernel(const half2* __restrict__ y_grid,
                                             const half2* __restrict__ pilots,
                                             half2* __restrict__ h_est_out,
                                             half2* __restrict__ x_eq_out,
                                             int n_sym,
                                             int n_sc,
                                             int stride,
                                             int n_pilots,
                                             int dmrs_sym,
                                             float noise_var) {
    const int rx = blockIdx.x;
    extern __shared__ float2 s_hp[];

    const size_t dmrs_base = (static_cast<size_t>(rx) * n_sym + dmrs_sym) * n_sc;
    for (int p = threadIdx.x; p < n_pilots; p += blockDim.x) {
        const int k = p * stride;
        const float2 y = __half22float2(__ldg(&y_grid[dmrs_base + k]));
        const float2 x = __half22float2(__ldg(&pilots[p]));
        s_hp[p] = c_div(y, x);
    }
    __syncthreads();

    const float inv_stride = 1.0f / static_cast<float>(stride);
    const size_t rx_base = static_cast<size_t>(rx) * n_sym * n_sc;
    const size_t h_base = static_cast<size_t>(rx) * n_sc;

    for (int k = threadIdx.x; k < n_sc; k += blockDim.x) {
        const int p0 = k / stride;
        float2 h;
        if (p0 >= n_pilots - 1) {
            h = s_hp[n_pilots - 1];
        } else {
            const float2 a = s_hp[p0];
            const float2 b = s_hp[p0 + 1];
            const float t = static_cast<float>(k - p0 * stride) * inv_stride;
            h = make_float2(fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y));
        }
        h_est_out[h_base + k] = __float22half2_rn(h);

        const float inv_denom = 1.0f / (h.x * h.x + h.y * h.y + noise_var);
        const float hr = h.x * inv_denom;
        const float hi = h.y * inv_denom;

        #pragma unroll 4
        for (int s = 0; s < n_sym; ++s) {
            const size_t idx = rx_base + static_cast<size_t>(s) * n_sc + k;
            const float2 y = __half22float2(__ldg(&y_grid[idx]));
            const float2 eq = make_float2(hr * y.x + hi * y.y, hr * y.y - hi * y.x);
            x_eq_out[idx] = __float22half2_rn(eq);
        }
    }
}

void report_row(FILE* csv_out,
                const SlotConfig& cfg,
                const char* kernel_name,
                const LatencyStats& st,
                const RooflineEstimate& rf,
                const ErrorMetrics& err,
                bool include_h2d) {
    const double budget = cfg.slot_budget_us();
    const double gflops = (rf.flops / 1e9) / (st.p50_us / 1e6);
    const double gbs = (rf.bytes / 1e9) / (st.p50_us / 1e6);
    const double pct_slot = 100.0 * st.p50_us / budget;
    std::printf("%-28s | %7.2f | %7.2f | %7.2f | %5.1f%% | %7.1f | %6.1f | %7.2f | %.3f\n",
                kernel_name, st.p50_us, st.p95_us, st.p99_us,
                pct_slot, gflops, gbs, err.nmse_db, err.evm_pct);
    if (csv_out) {
        std::fprintf(csv_out, "%s,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.6f,%.6f\n",
                     cfg.preset.c_str(), "chest_eq", kernel_name, include_h2d ? 1 : 0,
                     st.mean_us, st.p50_us, st.p95_us, st.p99_us,
                     gflops, gbs, rf.arithmetic_intensity(), err.nmse_db, err.evm_pct);
    }
}

} // namespace

void run_chest_eq_benchmarks(const SlotConfig& cfg,
                             int warmup_iters,
                             int bench_iters,
                             bool include_h2d,
                             FILE* csv_out) {
    if (cfg.pilot_stride <= 0 || cfg.dmrs_sym < 0 || cfg.dmrs_sym >= cfg.n_sym || cfg.n_sc <= 0) {
        std::fprintf(stderr, "Invalid SlotConfig for chest_eq (pilot_stride=%d, dmrs_sym=%d, n_sym=%d, n_sc=%d)\n",
                     cfg.pilot_stride, cfg.dmrs_sym, cfg.n_sym, cfg.n_sc);
        std::exit(1);
    }
    const int n_pilots = (cfg.n_sc + cfg.pilot_stride - 1) / cfg.pilot_stride;
    const size_t n_y = static_cast<size_t>(cfg.total_re_rx());
    const size_t n_h = static_cast<size_t>(cfg.n_rx) * cfg.n_sc;
    const size_t n_hp = static_cast<size_t>(cfg.n_rx) * n_pilots;
    const RooflineEstimate rf = estimate_chest_eq(cfg);

    std::vector<ComplexF32> h_y(n_y), h_pilots(n_pilots);
    fill_complex_normal(h_y, 42u);
    fill_qpsk_pilots(h_pilots, 99u);

    std::vector<ComplexF32> h_ref_h, h_ref_x;
    cpu_chest_eq(cfg, h_y, h_pilots, h_ref_h, h_ref_x);

    float2 *d_y = nullptr, *d_pilots = nullptr, *d_hp = nullptr, *d_h = nullptr, *d_x = nullptr;
    APB_CUDA_CHECK(cudaMalloc(&d_y, n_y * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_pilots, n_pilots * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_hp, n_hp * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_h, n_h * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_x, n_y * sizeof(float2)));

    float2* h_y_pinned = nullptr;
    if (include_h2d) {
        APB_CUDA_CHECK(cudaMallocHost(&h_y_pinned, n_y * sizeof(float2)));
        std::memcpy(h_y_pinned, h_y.data(), n_y * sizeof(float2));
    }
    APB_CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), n_y * sizeof(float2), cudaMemcpyHostToDevice));
    APB_CUDA_CHECK(cudaMemcpy(d_pilots, h_pilots.data(), n_pilots * sizeof(float2), cudaMemcpyHostToDevice));

    std::vector<ComplexF32> h_got_x(n_y);
    cudaEvent_t ev_start, ev_stop;
    APB_CUDA_CHECK(cudaEventCreate(&ev_start));
    APB_CUDA_CHECK(cudaEventCreate(&ev_stop));

    auto measure = [&](auto&& h2d_fn, auto&& fn) -> LatencyStats {
        for (int i = 0; i < warmup_iters; ++i) fn();
        APB_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> samples;
        samples.reserve(bench_iters);
        for (int i = 0; i < bench_iters; ++i) {
            APB_CUDA_CHECK(cudaEventRecord(ev_start));
            if (include_h2d) h2d_fn();
            fn();
            APB_CUDA_CHECK(cudaEventRecord(ev_stop));
            APB_CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            APB_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        return compute_stats(std::move(samples));
    };

    auto h2d_y_fp32 = [&]() {
        APB_CUDA_CHECK(cudaMemcpyAsync(d_y, h_y_pinned, n_y * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    };

    const int threads = 256;

    // --- Variant 1: Unfused 3-kernel baseline ---
    {
        const int b_hp = static_cast<int>((n_hp + threads - 1) / threads);
        const int b_h = static_cast<int>((n_h + threads - 1) / threads);
        const int b_y = static_cast<int>((n_y + threads - 1) / threads);
        auto st = measure(h2d_y_fp32, [&]() {
            ls_pilot_kernel<<<b_hp, threads>>>(d_y, d_pilots, d_hp, cfg.n_rx, cfg.n_sym,
                                               cfg.n_sc, cfg.pilot_stride, n_pilots, cfg.dmrs_sym);
            interp_linear_kernel<<<b_h, threads>>>(d_hp, d_h, cfg.n_rx, cfg.n_sc,
                                                   cfg.pilot_stride, n_pilots);
            eq_1tap_mmse_kernel<<<b_y, threads>>>(d_y, d_h, d_x, cfg.n_rx, cfg.n_sym,
                                                  cfg.n_sc, cfg.noise_var);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got_x.data(), d_x, n_y * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "chest_eq_unfused_fp32", st, rf, compute_error(h_ref_x, h_got_x), include_h2d);
    }

    // --- Variant 2: Fused shared-memory + register-reuse FP32 kernel ---
    {
        const size_t smem_bytes = static_cast<size_t>(n_pilots) * sizeof(float2);
        auto st = measure(h2d_y_fp32, [&]() {
            chest_eq_fused_fp32_kernel<<<cfg.n_rx, threads, smem_bytes>>>(
                d_y, d_pilots, d_h, d_x, cfg.n_sym, cfg.n_sc,
                cfg.pilot_stride, n_pilots, cfg.dmrs_sym, cfg.noise_var);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got_x.data(), d_x, n_y * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "chest_eq_fused_smem_fp32", st, rf, compute_error(h_ref_x, h_got_x), include_h2d);
    }

    // --- Variant 3: Fused FP16 I/O + FP32 compute (halves memory traffic) ---
    {
        std::vector<half2> hy16(n_y), hp16(n_pilots), hx16(n_y);
        for (size_t i = 0; i < n_y; ++i) hy16[i] = __floats2half2_rn(h_y[i].re, h_y[i].im);
        for (int i = 0; i < n_pilots; ++i) hp16[i] = __floats2half2_rn(h_pilots[i].re, h_pilots[i].im);

        half2* h_y16_pinned = nullptr;
        if (include_h2d) {
            APB_CUDA_CHECK(cudaMallocHost(&h_y16_pinned, n_y * sizeof(half2)));
            std::memcpy(h_y16_pinned, hy16.data(), n_y * sizeof(half2));
        }

        half2 *d_y16 = nullptr, *d_p16 = nullptr, *d_h16 = nullptr, *d_x16 = nullptr;
        APB_CUDA_CHECK(cudaMalloc(&d_y16, n_y * sizeof(half2)));
        APB_CUDA_CHECK(cudaMalloc(&d_p16, n_pilots * sizeof(half2)));
        APB_CUDA_CHECK(cudaMalloc(&d_h16, n_h * sizeof(half2)));
        APB_CUDA_CHECK(cudaMalloc(&d_x16, n_y * sizeof(half2)));
        APB_CUDA_CHECK(cudaMemcpy(d_y16, hy16.data(), n_y * sizeof(half2), cudaMemcpyHostToDevice));
        APB_CUDA_CHECK(cudaMemcpy(d_p16, hp16.data(), n_pilots * sizeof(half2), cudaMemcpyHostToDevice));

        auto h2d_y_fp16 = [&]() {
            APB_CUDA_CHECK(cudaMemcpyAsync(d_y16, h_y16_pinned, n_y * sizeof(half2),
                                           cudaMemcpyHostToDevice));
        };

        const size_t smem_bytes = static_cast<size_t>(n_pilots) * sizeof(float2);
        auto st = measure(h2d_y_fp16, [&]() {
            chest_eq_fused_fp16io_kernel<<<cfg.n_rx, threads, smem_bytes>>>(
                d_y16, d_p16, d_h16, d_x16, cfg.n_sym, cfg.n_sc,
                cfg.pilot_stride, n_pilots, cfg.dmrs_sym, cfg.noise_var);
        });
        APB_CUDA_CHECK(cudaMemcpy(hx16.data(), d_x16, n_y * sizeof(half2), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n_y; ++i) {
            const float2 v = __half22float2(hx16[i]);
            h_got_x[i] = ComplexF32(v.x, v.y);
        }
        // Effective Roofline bytes for FP16 storage is ~0.5x FP32
        RooflineEstimate rf16{rf.flops, rf.bytes * 0.5};
        report_row(csv_out, cfg, "chest_eq_fused_fp16io", st, rf16, compute_error(h_ref_x, h_got_x), include_h2d);

        if (h_y16_pinned) APB_CUDA_CHECK(cudaFreeHost(h_y16_pinned));
        APB_CUDA_CHECK(cudaFree(d_y16));
        APB_CUDA_CHECK(cudaFree(d_p16));
        APB_CUDA_CHECK(cudaFree(d_h16));
        APB_CUDA_CHECK(cudaFree(d_x16));
    }

    APB_CUDA_CHECK(cudaEventDestroy(ev_start));
    APB_CUDA_CHECK(cudaEventDestroy(ev_stop));
    if (h_y_pinned) APB_CUDA_CHECK(cudaFreeHost(h_y_pinned));
    APB_CUDA_CHECK(cudaFree(d_y));
    APB_CUDA_CHECK(cudaFree(d_pilots));
    APB_CUDA_CHECK(cudaFree(d_hp));
    APB_CUDA_CHECK(cudaFree(d_h));
    APB_CUDA_CHECK(cudaFree(d_x));
}

} // namespace apb
