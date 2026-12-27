#include "cuda_utils.hpp"
#include "phy_ref_cpu.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace apb {
namespace {

constexpr int kMaxTx = 8;

__device__ __forceinline__ float2 c_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
__device__ __forceinline__ float2 c_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ float2 c_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ float2 c_conj_mul(float2 a, float2 b) {
    // conj(a) * b
    return make_float2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}

// --- Variant 1: Naive 1-thread-per-subcarrier LMMSE via Hermitian Cholesky ---
// Layout: H[sc][rx][tx], Y[sc][sym][rx], X_hat[sc][sym][tx]
__global__ void mimo_lmmse_naive_kernel(const float2* __restrict__ H,
                                        const float2* __restrict__ Y,
                                        float2* __restrict__ X_hat,
                                        int n_sc,
                                        int n_rx,
                                        int n_tx,
                                        int n_sym,
                                        float noise_var) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sc) return;

    float2 G[kMaxTx * kMaxTx];
    float2 L[kMaxTx * kMaxTx];
    float2 rhs[kMaxTx];
    float2 z[kMaxTx];
    float2 x[kMaxTx];

    const size_t h_base = static_cast<size_t>(k) * n_rx * n_tx;

    // G = H^H * H + noise_var * I
    for (int i = 0; i < n_tx; ++i) {
        for (int j = 0; j < n_tx; ++j) {
            float2 sum = make_float2(0.0f, 0.0f);
            for (int r = 0; r < n_rx; ++r) {
                sum = c_add(sum, c_conj_mul(H[h_base + r * n_tx + i],
                                            H[h_base + r * n_tx + j]));
            }
            if (i == j) sum.x += noise_var;
            G[i * n_tx + j] = sum;
        }
    }

    // Cholesky G = L * L^H
    for (int i = 0; i < n_tx; ++i) {
        for (int j = 0; j <= i; ++j) {
            float2 sum = G[i * n_tx + j];
            for (int m = 0; m < j; ++m) {
                sum = c_sub(sum, c_mul(L[i * n_tx + m],
                                       make_float2(L[j * n_tx + m].x, -L[j * n_tx + m].y)));
            }
            if (i == j) {
                L[i * n_tx + i] = make_float2(sqrtf(fmaxf(sum.x, 1e-12f)), 0.0f);
            } else {
                const float inv_d = 1.0f / L[j * n_tx + j].x;
                L[i * n_tx + j] = make_float2(sum.x * inv_d, sum.y * inv_d);
            }
        }
    }

    // Solve for all OFDM symbols
    for (int s = 0; s < n_sym; ++s) {
        const size_t y_base = (static_cast<size_t>(k) * n_sym + s) * n_rx;
        for (int i = 0; i < n_tx; ++i) {
            float2 sum = make_float2(0.0f, 0.0f);
            for (int r = 0; r < n_rx; ++r) {
                sum = c_add(sum, c_conj_mul(H[h_base + r * n_tx + i], Y[y_base + r]));
            }
            rhs[i] = sum;
        }
        for (int i = 0; i < n_tx; ++i) {
            float2 sum = rhs[i];
            for (int m = 0; m < i; ++m) sum = c_sub(sum, c_mul(L[i * n_tx + m], z[m]));
            const float inv_d = 1.0f / L[i * n_tx + i].x;
            z[i] = make_float2(sum.x * inv_d, sum.y * inv_d);
        }
        for (int i = n_tx - 1; i >= 0; --i) {
            float2 sum = z[i];
            for (int m = i + 1; m < n_tx; ++m) {
                const float2 l = L[m * n_tx + i];
                sum = c_sub(sum, c_conj_mul(l, x[m]));
            }
            const float inv_d = 1.0f / L[i * n_tx + i].x;
            x[i] = make_float2(sum.x * inv_d, sum.y * inv_d);
        }
        const size_t x_base = (static_cast<size_t>(k) * n_sym + s) * n_tx;
        for (int i = 0; i < n_tx; ++i) X_hat[x_base + i] = x[i];
    }
}

// --- Variant 2: Block-per-subcarrier shared-memory MIMO LMMSE ---
// Keeps H and Cholesky factor L in shared memory; threads parallelize Gram & all 14 symbols!
__global__ void mimo_lmmse_smem_kernel(const float2* __restrict__ H,
                                       const float2* __restrict__ Y,
                                       float2* __restrict__ X_hat,
                                       int n_rx,
                                       int n_tx,
                                       int n_sym,
                                       float noise_var) {
    const int k = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float2 smem[];
    float2* s_H = smem;                               // [n_rx * n_tx]
    float2* s_L = s_H + n_rx * n_tx;                  // [n_tx * n_tx]
    float*  s_inv_d = reinterpret_cast<float*>(s_L + n_tx * n_tx);

    // Stage 1: Coalesced load of H[k] into shared memory
    const size_t h_base = static_cast<size_t>(k) * n_rx * n_tx;
    const int h_elems = n_rx * n_tx;
    for (int i = tid; i < h_elems; i += blockDim.x) {
        s_H[i] = __ldg(&H[h_base + i]);
    }
    __syncthreads();

    // Stage 2: Parallel Gram matrix G = H^H * H + noise_var * I (written into s_L)
    const int g_elems = n_tx * n_tx;
    for (int idx = tid; idx < g_elems; idx += blockDim.x) {
        const int i = idx / n_tx;
        const int j = idx - i * n_tx;
        if (j <= i) {
            float2 sum = make_float2(0.0f, 0.0f);
            for (int r = 0; r < n_rx; ++r) {
                sum = c_add(sum, c_conj_mul(s_H[r * n_tx + i], s_H[r * n_tx + j]));
            }
            if (i == j) sum.x += noise_var;
            s_L[idx] = sum;
        }
    }
    __syncthreads();

    // Stage 3: Single-thread Hermitian Cholesky for small n_tx (<= 8 -> tiny serial work)
    if (tid == 0) {
        for (int i = 0; i < n_tx; ++i) {
            for (int j = 0; j <= i; ++j) {
                float2 sum = s_L[i * n_tx + j];
                for (int m = 0; m < j; ++m) {
                    const float2 lm = s_L[j * n_tx + m];
                    sum = c_sub(sum, c_mul(s_L[i * n_tx + m], make_float2(lm.x, -lm.y)));
                }
                if (i == j) {
                    const float diag = sqrtf(fmaxf(sum.x, 1e-12f));
                    s_L[i * n_tx + i] = make_float2(diag, 0.0f);
                    s_inv_d[i] = 1.0f / diag;
                } else {
                    const float id = s_inv_d[j];
                    s_L[i * n_tx + j] = make_float2(sum.x * id, sum.y * id);
                }
            }
        }
    }
    __syncthreads();

    // Stage 4: Each thread solves one OFDM symbol independently using shared H & L
    if (tid < n_sym) {
        const size_t y_base = (static_cast<size_t>(k) * n_sym + tid) * n_rx;
        float2 z[kMaxTx];
        float2 x[kMaxTx];

        for (int i = 0; i < n_tx; ++i) {
            float2 sum = make_float2(0.0f, 0.0f);
            for (int r = 0; r < n_rx; ++r) {
                sum = c_add(sum, c_conj_mul(s_H[r * n_tx + i], __ldg(&Y[y_base + r])));
            }
            for (int m = 0; m < i; ++m) sum = c_sub(sum, c_mul(s_L[i * n_tx + m], z[m]));
            const float id = s_inv_d[i];
            z[i] = make_float2(sum.x * id, sum.y * id);
        }
        for (int i = n_tx - 1; i >= 0; --i) {
            float2 sum = z[i];
            for (int m = i + 1; m < n_tx; ++m) {
                sum = c_sub(sum, c_conj_mul(s_L[m * n_tx + i], x[m]));
            }
            const float id = s_inv_d[i];
            x[i] = make_float2(sum.x * id, sum.y * id);
        }
        const size_t x_base = (static_cast<size_t>(k) * n_sym + tid) * n_tx;
        for (int i = 0; i < n_tx; ++i) X_hat[x_base + i] = x[i];
    }
}

__global__ void add_diag_reg_kernel(cuComplex* G_col, int n_sc, int n_tx, float noise_var) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_sc * n_tx;
    if (idx >= total) return;
    const int k = idx / n_tx;
    const int i = idx - k * n_tx;
    G_col[static_cast<size_t>(k) * n_tx * n_tx + i * n_tx + i].x += noise_var;
}

__global__ void build_ptr_array_kernel(cuComplex* base,
                                       cuComplex** ptrs,
                                       int count,
                                       size_t stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ptrs[i] = base + static_cast<size_t>(i) * stride;
}

__global__ void pack_row_to_col_H_kernel(const float2* __restrict__ H_row,
                                         cuComplex* __restrict__ H_col,
                                         int n_sc,
                                         int n_rx,
                                         int n_tx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_sc * n_rx * n_tx;
    if (idx >= total) return;
    const int k = idx / (n_rx * n_tx);
    const int rem = idx - k * (n_rx * n_tx);
    const int r = rem / n_tx;
    const int t = rem - r * n_tx;
    // Column-major matrix of shape (n_rx x n_tx)
    H_col[static_cast<size_t>(k) * n_rx * n_tx + t * n_rx + r] = H_row[idx];
}

__global__ void pack_row_to_col_Y_kernel(const float2* __restrict__ Y_row,
                                         cuComplex* __restrict__ Y_col,
                                         int n_sc,
                                         int n_sym,
                                         int n_rx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_sc * n_sym * n_rx;
    if (idx >= total) return;
    const int k = idx / (n_sym * n_rx);
    const int rem = idx - k * (n_sym * n_rx);
    const int s = rem / n_rx;
    const int r = rem - s * n_rx;
    // Column-major (n_rx x n_sym)
    Y_col[static_cast<size_t>(k) * n_rx * n_sym + s * n_rx + r] = Y_row[idx];
}

__global__ void unpack_col_to_row_X_kernel(const cuComplex* __restrict__ X_col,
                                           float2* __restrict__ X_row,
                                           int n_sc,
                                           int n_sym,
                                           int n_tx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_sc * n_sym * n_tx;
    if (idx >= total) return;
    const int k = idx / (n_sym * n_tx);
    const int rem = idx - k * (n_sym * n_tx);
    const int s = rem / n_tx;
    const int t = rem - s * n_tx;
    X_row[idx] = X_col[static_cast<size_t>(k) * n_tx * n_sym + s * n_tx + t];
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
                     cfg.preset.c_str(), "mimo_lmmse", kernel_name, include_h2d ? 1 : 0,
                     st.mean_us, st.p50_us, st.p95_us, st.p99_us,
                     gflops, gbs, rf.arithmetic_intensity(), err.nmse_db, err.evm_pct);
    }
}

} // namespace

void run_mimo_lmmse_benchmarks(const SlotConfig& cfg,
                               int warmup_iters,
                               int bench_iters,
                               bool include_h2d,
                               FILE* csv_out) {
    if (cfg.n_tx > kMaxTx) {
        std::printf("%-28s | SKIPPED (n_tx=%d > %d)\n", "mimo_lmmse", cfg.n_tx, kMaxTx);
        return;
    }

    if (cfg.n_sym <= 0 || cfg.n_sym > 1024) {
        std::fprintf(stderr, "Invalid n_sym=%d for mimo_lmmse (expected 1..1024)\n", cfg.n_sym);
        std::exit(1);
    }

    const size_t n_h = static_cast<size_t>(cfg.n_sc) * cfg.n_rx * cfg.n_tx;
    const size_t n_y = static_cast<size_t>(cfg.n_sc) * cfg.n_sym * cfg.n_rx;
    const size_t n_x = static_cast<size_t>(cfg.n_sc) * cfg.n_sym * cfg.n_tx;
    const RooflineEstimate rf = estimate_mimo_lmmse(cfg);

    std::vector<ComplexF32> h_H(n_h), h_Y(n_y), h_ref_X, h_got_X(n_x);
    fill_complex_normal(h_H, 2026u);
    fill_complex_normal(h_Y, 2027u);
    if (!cpu_mimo_lmmse(cfg, h_H, h_Y, h_ref_X)) {
        std::fprintf(stderr, "CPU MIMO LMMSE Cholesky failed!\n");
        std::exit(1);
    }

    float2 *d_H = nullptr, *d_Y = nullptr, *d_X = nullptr;
    APB_CUDA_CHECK(cudaMalloc(&d_H, n_h * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_Y, n_y * sizeof(float2)));
    APB_CUDA_CHECK(cudaMalloc(&d_X, n_x * sizeof(float2)));

    float2* h_Y_pinned = nullptr;
    if (include_h2d) {
        APB_CUDA_CHECK(cudaMallocHost(&h_Y_pinned, n_y * sizeof(float2)));
        std::memcpy(h_Y_pinned, h_Y.data(), n_y * sizeof(float2));
    }
    APB_CUDA_CHECK(cudaMemcpy(d_H, h_H.data(), n_h * sizeof(float2), cudaMemcpyHostToDevice));
    APB_CUDA_CHECK(cudaMemcpy(d_Y, h_Y.data(), n_y * sizeof(float2), cudaMemcpyHostToDevice));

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

    auto h2d_Y_row = [&]() {
        APB_CUDA_CHECK(cudaMemcpyAsync(d_Y, h_Y_pinned, n_y * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    };

    // --- Variant 1: Naive 1-thread-per-subcarrier ---
    {
        const int threads = 128;
        const int blocks = (cfg.n_sc + threads - 1) / threads;
        auto st = measure(h2d_Y_row, [&]() {
            mimo_lmmse_naive_kernel<<<blocks, threads>>>(
                d_H, d_Y, d_X, cfg.n_sc, cfg.n_rx, cfg.n_tx, cfg.n_sym, cfg.noise_var);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got_X.data(), d_X, n_x * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "mimo_lmmse_naive_fp32", st, rf, compute_error(h_ref_X, h_got_X), include_h2d);
    }

    // --- Variant 2: Shared-memory block-per-subcarrier ---
    {
        // Round up to warp multiple so tid < n_sym covers every symbol safely
        const int threads = ((cfg.n_sym + 31) / 32) * 32;
        const size_t smem_bytes =
            static_cast<size_t>(cfg.n_rx * cfg.n_tx + cfg.n_tx * cfg.n_tx) * sizeof(float2) +
            static_cast<size_t>(cfg.n_tx) * sizeof(float);
        auto st = measure(h2d_Y_row, [&]() {
            mimo_lmmse_smem_kernel<<<cfg.n_sc, threads, smem_bytes>>>(
                d_H, d_Y, d_X, cfg.n_rx, cfg.n_tx, cfg.n_sym, cfg.noise_var);
        });
        APB_CUDA_CHECK(cudaMemcpy(h_got_X.data(), d_X, n_x * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "mimo_lmmse_smem_fp32", st, rf, compute_error(h_ref_X, h_got_X), include_h2d);
    }

    // --- Variant 3: cuBLAS Batched (Industry library baseline!) ---
    {
        cublasHandle_t handle;
        APB_CUBLAS_CHECK(cublasCreate(&handle));

        const size_t n_g = static_cast<size_t>(cfg.n_sc) * cfg.n_tx * cfg.n_tx;
        cuComplex *d_Hcol = nullptr, *d_Ycol = nullptr, *d_G = nullptr, *d_RHS = nullptr;
        cuComplex **d_Gptrs = nullptr, **d_RHSptrs = nullptr;
        int *d_piv = nullptr, *d_info = nullptr;
        APB_CUDA_CHECK(cudaMalloc(&d_Hcol, n_h * sizeof(cuComplex)));
        APB_CUDA_CHECK(cudaMalloc(&d_Ycol, n_y * sizeof(cuComplex)));
        APB_CUDA_CHECK(cudaMalloc(&d_G, n_g * sizeof(cuComplex)));
        APB_CUDA_CHECK(cudaMalloc(&d_RHS, n_x * sizeof(cuComplex)));
        APB_CUDA_CHECK(cudaMalloc(&d_Gptrs, cfg.n_sc * sizeof(cuComplex*)));
        APB_CUDA_CHECK(cudaMalloc(&d_RHSptrs, cfg.n_sc * sizeof(cuComplex*)));
        APB_CUDA_CHECK(cudaMalloc(&d_piv, static_cast<size_t>(cfg.n_sc) * cfg.n_tx * sizeof(int)));
        APB_CUDA_CHECK(cudaMalloc(&d_info, cfg.n_sc * sizeof(int)));

        // Pre-pack layouts & pointer arrays (column-major native layout for cuBLAS)
        pack_row_to_col_H_kernel<<<(n_h + 255) / 256, 256>>>(d_H, d_Hcol, cfg.n_sc, cfg.n_rx, cfg.n_tx);
        pack_row_to_col_Y_kernel<<<(n_y + 255) / 256, 256>>>(d_Y, d_Ycol, cfg.n_sc, cfg.n_sym, cfg.n_rx);
        build_ptr_array_kernel<<<(cfg.n_sc + 255) / 256, 256>>>(d_G, d_Gptrs, cfg.n_sc, cfg.n_tx * cfg.n_tx);
        build_ptr_array_kernel<<<(cfg.n_sc + 255) / 256, 256>>>(d_RHS, d_RHSptrs, cfg.n_sc, cfg.n_tx * cfg.n_sym);
        APB_CUDA_CHECK(cudaDeviceSynchronize());

        cuComplex* h_Ycol_pinned = nullptr;
        if (include_h2d) {
            APB_CUDA_CHECK(cudaMallocHost(&h_Ycol_pinned, n_y * sizeof(cuComplex)));
            APB_CUDA_CHECK(cudaMemcpy(h_Ycol_pinned, d_Ycol, n_y * sizeof(cuComplex),
                                      cudaMemcpyDeviceToHost));
        }
        auto h2d_Y_col = [&]() {
            APB_CUDA_CHECK(cudaMemcpyAsync(d_Ycol, h_Ycol_pinned, n_y * sizeof(cuComplex),
                                           cudaMemcpyHostToDevice));
        };

        const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
        const cuComplex beta = make_cuComplex(0.0f, 0.0f);
        const int tx = cfg.n_tx, rx = cfg.n_rx, sym = cfg.n_sym, sc = cfg.n_sc;
        int info_host = 0;

        auto st = measure(h2d_Y_col, [&]() {
            // G = H^H * H
            APB_CUBLAS_CHECK(cublasCgemmStridedBatched(
                handle, CUBLAS_OP_C, CUBLAS_OP_N,
                tx, tx, rx,
                &alpha,
                d_Hcol, rx, rx * tx,
                d_Hcol, rx, rx * tx,
                &beta,
                d_G, tx, tx * tx,
                sc));
            add_diag_reg_kernel<<<(sc * tx + 255) / 256, 256>>>(d_G, sc, tx, cfg.noise_var);
            // RHS = H^H * Y
            APB_CUBLAS_CHECK(cublasCgemmStridedBatched(
                handle, CUBLAS_OP_C, CUBLAS_OP_N,
                tx, sym, rx,
                &alpha,
                d_Hcol, rx, rx * tx,
                d_Ycol, rx, rx * sym,
                &beta,
                d_RHS, tx, tx * sym,
                sc));
            // LU factor + batched triangular solve (overwrites d_RHS with X)
            APB_CUBLAS_CHECK(cublasCgetrfBatched(handle, tx, d_Gptrs, tx, d_piv, d_info, sc));
            APB_CUBLAS_CHECK(cublasCgetrsBatched(handle, CUBLAS_OP_N, tx, sym,
                                                 const_cast<const cuComplex* const*>(d_Gptrs), tx,
                                                 d_piv, d_RHSptrs, tx, &info_host, sc));
        });

        // Validate batched LU factorization & solve status after timing loop
        std::vector<int> h_info(sc, 0);
        APB_CUDA_CHECK(cudaMemcpy(h_info.data(), d_info, sc * sizeof(int), cudaMemcpyDeviceToHost));
        if (info_host != 0) {
            std::fprintf(stderr, "cublasCgetrsBatched failed: info=%d\n", info_host);
            std::exit(1);
        }
        for (int k = 0; k < sc; ++k) {
            if (h_info[k] != 0) {
                std::fprintf(stderr, "cublasCgetrfBatched singular/failed at sc=%d: info=%d\n", k, h_info[k]);
                std::exit(1);
            }
        }

        unpack_col_to_row_X_kernel<<<(n_x + 255) / 256, 256>>>(d_RHS, d_X, sc, sym, tx);
        APB_CUDA_CHECK(cudaMemcpy(h_got_X.data(), d_X, n_x * sizeof(float2), cudaMemcpyDeviceToHost));
        report_row(csv_out, cfg, "mimo_lmmse_cublas_fp32", st, rf, compute_error(h_ref_X, h_got_X), include_h2d);

        if (h_Ycol_pinned) APB_CUDA_CHECK(cudaFreeHost(h_Ycol_pinned));
        APB_CUDA_CHECK(cudaFree(d_Hcol));
        APB_CUDA_CHECK(cudaFree(d_Ycol));
        APB_CUDA_CHECK(cudaFree(d_G));
        APB_CUDA_CHECK(cudaFree(d_RHS));
        APB_CUDA_CHECK(cudaFree(d_Gptrs));
        APB_CUDA_CHECK(cudaFree(d_RHSptrs));
        APB_CUDA_CHECK(cudaFree(d_piv));
        APB_CUDA_CHECK(cudaFree(d_info));
        APB_CUBLAS_CHECK(cublasDestroy(handle));
    }

    APB_CUDA_CHECK(cudaEventDestroy(ev_start));
    APB_CUDA_CHECK(cudaEventDestroy(ev_stop));
    if (h_Y_pinned) APB_CUDA_CHECK(cudaFreeHost(h_Y_pinned));
    APB_CUDA_CHECK(cudaFree(d_H));
    APB_CUDA_CHECK(cudaFree(d_Y));
    APB_CUDA_CHECK(cudaFree(d_X));
}

} // namespace apb
