#include "cuda_utils.hpp"
#include "phy_ref_cpu.hpp"

#include <cuda_fp16.h>
#include <cufftXt.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace apb {
namespace {

__global__ void strip_cp_kernel(const float2* __restrict__ time_in,
                                float2* __restrict__ no_cp_out,
                                int n_rx,
                                int n_sym,
                                int n_fft,
                                int cp_len,
                                int cp_len_0,
                                int rx_stride_t) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rx * n_sym * n_fft;
    if (idx >= total) return;
    const int b = idx / n_fft;
    const int k = idx - b * n_fft;
    const int rx = b / n_sym;
    const int s = b - rx * n_sym;
    const int sym_off = (s == 0) ? 0 : (n_fft + cp_len_0) + (s - 1) * (n_fft + cp_len);
    const int cp = (s == 0) ? cp_len_0 : cp_len;
    no_cp_out[idx] = time_in[static_cast<size_t>(rx) * rx_stride_t + sym_off + cp + k];
}

__global__ void fft_shift_scale_extract_kernel(const float2* __restrict__ fft_in,
                                               float2* __restrict__ sc_out,
                                               int batch,
                                               int n_fft,
                                               int n_sc,
                                               float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * n_sc;
    if (idx >= total) return;
    const int b = idx / n_sc;
    const int i = idx - b * n_sc;
    const int half_sc = n_sc >> 1;
    const int shifted = i - half_sc;
    const int bin = (shifted >= 0) ? shifted : (n_fft + shifted);
    const float2 v = __ldg(&fft_in[static_cast<size_t>(b) * n_fft + bin]);
    sc_out[idx] = make_float2(v.x * scale, v.y * scale);
}

__global__ void fp32_to_half2_cp_kernel(const float2* __restrict__ in,
                                        half2* __restrict__ out,
                                        int n_rx,
                                        int n_sym,
                                        int n_fft,
                                        int cp_len,
                                        int cp_len_0,
                                        int rx_stride_t) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rx * n_sym * n_fft;
    if (idx >= total) return;
    const int b = idx / n_fft;
    const int k = idx - b * n_fft;
    const int rx = b / n_sym;
    const int s = b - rx * n_sym;
    const int sym_off = (s == 0) ? 0 : (n_fft + cp_len_0) + (s - 1) * (n_fft + cp_len);
    const int cp = (s == 0) ? cp_len_0 : cp_len;
    const float2 v = __ldg(&in[static_cast<size_t>(rx) * rx_stride_t + sym_off + cp + k]);
    out[idx] = __float22half2_rn(v);
}

__global__ void half2_shift_scale_extract_kernel(const half2* __restrict__ fft_in,
                                                 float2* __restrict__ sc_out,
                                                 int batch,
                                                 int n_fft,
                                                 int n_sc,
                                                 float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * n_sc;
    if (idx >= total) return;
    const int b = idx / n_sc;
    const int i = idx - b * n_sc;
    const int half_sc = n_sc >> 1;
    const int shifted = i - half_sc;
    const int bin = (shifted >= 0) ? shifted : (n_fft + shifted);
    const float2 v = __half22float2(__ldg(&fft_in[static_cast<size_t>(b) * n_fft + bin]));
    sc_out[idx] = make_float2(v.x * scale, v.y * scale);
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
                     cfg.preset.c_str(), "ofdm_demod", kernel_name, include_h2d ? 1 : 0,
                     st.mean_us, st.p50_us, st.p95_us, st.p99_us,
                     gflops, gbs, rf.arithmetic_intensity(), err.nmse_db, err.evm_pct);
    }
}

} // namespace

void run_ofdm_benchmarks(const SlotConfig& cfg,
                         int warmup_iters,
                         int bench_iters,
                         bool include_h2d,
                         FILE* csv_out) {
    const int batch = cfg.batch_ofdm();
    const int rx_stride_t = cfg.rx_time_samples();
    const int stride_t = cfg.n_fft + cfg.cp_len;
    const size_t n_time = cfg.total_time_samples();
    const size_t n_fft_tot = static_cast<size_t>(batch) * cfg.n_fft;
    const size_t n_sc_tot = static_cast<size_t>(batch) * cfg.n_sc;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.n_fft));
    const RooflineEstimate rf = estimate_ofdm_demod(cfg);

    std::vector<ComplexF32> h_time(n_time);
    fill_complex_normal(h_time, 1337u);

    // Reference computed via CPU FFT (fast even for 4096 x 112)
    std::vector<ComplexF32> h_ref;
    cpu_ofdm_demod(cfg, h_time, h_ref);

    float2 *d_time = nullptr, *d_nocp = nullptr, *d_fft = nullptr, *d_out = nullptr;
    APB_CUDA_CHECK(cudaMalloc(&d_time, n_time * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_nocp, n_fft_tot * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_fft, n_fft_tot * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_out, n_sc_tot * sizeof(float2)));

    float2* h_time_pinned = nullptr;
    if (include_h2d) {
        APB_CUDA_CHECK(cudaMallocHost(&h_time_pinned, n_time * sizeof(float2)));
        std::memcpy(h_time_pinned, h_time.data(), n_time * sizeof(float2));
    }
    APB_CUDA_CHECK(cudaMemcpy(d_time, h_time.data(), n_time * sizeof(float2), cudaMemcpyHostToDevice));

    std::vector<ComplexF32> h_got(n_sc_tot);
    cudaEvent_t ev_start, ev_stop;
    APB_CUDA_CHECK(cudaEventCreate(&ev_start));
    APB_CUDA_CHECK(cudaEventCreate(&ev_stop));

    const int threads = 256;
    const int blocks_fft = static_cast<int>((n_fft_tot + threads - 1) / threads);
    const int blocks_sc = static_cast<int>((n_sc_tot + threads - 1) / threads);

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

    auto h2d_time_fp32 = [&]() {
        APB_CUDA_CHECK(cudaMemcpyAsync(d_time, h_time_pinned,
                                       n_time * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    };

    // --- Variant 1: Unfused CP-strip + contiguous cuFFT + shift/scale ---
    {
        cufftHandle plan;
        int n[1] = {cfg.n_fft};
        APB_CUFFT_CHECK(cufftPlanMany(&plan, 1, n, nullptr, 1, cfg.n_fft,
                                      nullptr, 1, cfg.n_fft, CUFFT_C2C, batch));
        auto st = measure(h2d_time_fp32, [&]() {
            strip_cp_kernel<<<blocks_fft, threads>>>(
                d_time, d_nocp, cfg.n_rx, cfg.n_sym, cfg.n_fft,
                cfg.cp_len, cfg.cp_len_0, rx_stride_t);
            APB_CUFFT_CHECK(cufftExecC2C(plan,
                                         reinterpret_cast<cufftComplex*>(d_nocp),
                                         reinterpret_cast<cufftComplex*>(d_fft),
                                         CUFFT_FORWARD));
            fft_shift_scale_extract_kernel<<<blocks_sc, threads>>>(
                d_fft, d_out, batch, cfg.n_fft, cfg.n_sc, scale);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, n_sc_tot * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "ofdm_unfused_fp32", st, rf, compute_error(h_ref, h_got), include_h2d);
        APB_CUFFT_CHECK(cufftDestroy(plan));
    }

    // --- Variant 2: Zero-copy strided cuFFT for exact 3GPP normal CP ---
    // Symbol 0 (extended CP cp_len_0) batched across n_rx;
    // Symbols 1..n_sym-1 (uniform CP cp_len) batched per RX antenna.
    {
        cufftHandle plan_sym0, plan_rest;
        int n[1] = {cfg.n_fft};
        int inembed0[1] = {rx_stride_t};
        int onembed0[1] = {cfg.n_sym * cfg.n_fft};
        APB_CUFFT_CHECK(cufftPlanMany(&plan_sym0, 1, n,
                                      inembed0, 1, rx_stride_t,
                                      onembed0, 1, cfg.n_sym * cfg.n_fft,
                                      CUFFT_C2C, cfg.n_rx));
        int inembed_r[1] = {stride_t};
        int onembed_r[1] = {cfg.n_fft};
        APB_CUFFT_CHECK(cufftPlanMany(&plan_rest, 1, n,
                                      inembed_r, 1, stride_t,
                                      onembed_r, 1, cfg.n_fft,
                                      CUFFT_C2C, cfg.n_sym - 1));
        const int sym1_off = cfg.sym_time_offset(1) + cfg.cp_len;
        auto st = measure(h2d_time_fp32, [&]() {
            const cufftComplex* in0 =
                reinterpret_cast<const cufftComplex*>(d_time + cfg.cp_len_0);
            APB_CUFFT_CHECK(cufftExecC2C(plan_sym0,
                                         const_cast<cufftComplex*>(in0),
                                         reinterpret_cast<cufftComplex*>(d_fft),
                                         CUFFT_FORWARD));
            if (cfg.n_sym > 1) {
                for (int rx = 0; rx < cfg.n_rx; ++rx) {
                    const cufftComplex* in_r = reinterpret_cast<const cufftComplex*>(
                        d_time + static_cast<size_t>(rx) * rx_stride_t + sym1_off);
                    cufftComplex* out_r = reinterpret_cast<cufftComplex*>(
                        d_fft + static_cast<size_t>(rx * cfg.n_sym + 1) * cfg.n_fft);
                    APB_CUFFT_CHECK(cufftExecC2C(plan_rest,
                                                 const_cast<cufftComplex*>(in_r),
                                                 out_r,
                                                 CUFFT_FORWARD));
                }
            }
            fft_shift_scale_extract_kernel<<<blocks_sc, threads>>>(
                d_fft, d_out, batch, cfg.n_fft, cfg.n_sc, scale);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, n_sc_tot * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "ofdm_strided_cufft_fp32", st, rf, compute_error(h_ref, h_got), include_h2d);
        APB_CUFFT_CHECK(cufftDestroy(plan_sym0));
        APB_CUFFT_CHECK(cufftDestroy(plan_rest));
    }

    // --- Variant 3: FP16 cuFFTXt (half-precision FFT, checks EVM impact) ---
    {
        const bool pow2 = (cfg.n_fft & (cfg.n_fft - 1)) == 0;
        if (pow2) {
            half2* d_h2_in = nullptr;
            half2* d_h2_out = nullptr;
            APB_CUDA_CHECK(cudaMalloc(&d_h2_in, n_fft_tot * sizeof(half2)));
            APB_CUDA_CHECK(cudaMalloc(&d_h2_out, n_fft_tot * sizeof(half2)));

            cufftHandle plan16;
            size_t ws = 0;
            long long n64[1] = {cfg.n_fft};
            APB_CUFFT_CHECK(cufftCreate(&plan16));
            cufftResult init_res = cufftXtMakePlanMany(
                plan16, 1, n64,
                nullptr, 1, cfg.n_fft, CUDA_C_16F,
                nullptr, 1, cfg.n_fft, CUDA_C_16F,
                batch, &ws, CUDA_C_16F);
            if (init_res == CUFFT_SUCCESS) {
                auto st = measure(h2d_time_fp32, [&]() {
                    fp32_to_half2_cp_kernel<<<blocks_fft, threads>>>(
                        d_time, d_h2_in, cfg.n_rx, cfg.n_sym, cfg.n_fft,
                        cfg.cp_len, cfg.cp_len_0, rx_stride_t);
                    APB_CUFFT_CHECK(cufftXtExec(plan16, d_h2_in, d_h2_out, CUFFT_FORWARD));
                    half2_shift_scale_extract_kernel<<<blocks_sc, threads>>>(
                        d_h2_out, d_out, batch, cfg.n_fft, cfg.n_sc, scale);
                });
                APB_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, n_sc_tot * sizeof(float2), cudaMemcpyDeviceToHost));
                // Account for actual mixed-precision wrapper traffic:
                // read FP32 time + write/read FP16 FFT buffers (2x read/write) + write FP32 active SC
                const double bytes_fp16_pipe =
                    static_cast<double>(n_time) * sizeof(float2) +
                    static_cast<double>(n_fft_tot) * sizeof(half2) * 4.0 +
                    static_cast<double>(n_sc_tot) * sizeof(float2);
                RooflineEstimate rf16{rf.flops, bytes_fp16_pipe};
                report_row(csv_out, cfg, "ofdm_cufftxt_fp16", st, rf16, compute_error(h_ref, h_got), include_h2d);
            } else {
                std::printf("%-28s | SKIPPED (cufftXt FP16 unavailable, code %d)\n",
                            "ofdm_cufftxt_fp16", static_cast<int>(init_res));
            }
            APB_CUFFT_CHECK(cufftDestroy(plan16));
            APB_CUDA_CHECK(cudaFree(d_h2_in));
            APB_CUDA_CHECK(cudaFree(d_h2_out));
        }
    }

    APB_CUDA_CHECK(cudaEventDestroy(ev_start));
    APB_CUDA_CHECK(cudaEventDestroy(ev_stop));
    if (h_time_pinned) APB_CUDA_CHECK(cudaFreeHost(h_time_pinned));
    APB_CUDA_CHECK(cudaFree(d_time));
    APB_CUDA_CHECK(cudaFree(d_nocp));
    APB_CUDA_CHECK(cudaFree(d_fft));
    APB_CUDA_CHECK(cudaFree(d_out));
}

} // namespace apb
