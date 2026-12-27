#pragma once

#include "phy_types.hpp"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cufft.h>

#define APB_CUDA_CHECK(expr)                                                     \
    do {                                                                         \
        cudaError_t _err = (expr);                                               \
        if (_err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err), (int)_err);         \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define APB_CUFFT_CHECK(expr)                                                    \
    do {                                                                         \
        cufftResult _err = (expr);                                               \
        if (_err != CUFFT_SUCCESS) {                                             \
            std::fprintf(stderr, "cuFFT error %s:%d: code %d\n", __FILE__,       \
                         __LINE__, (int)_err);                                   \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define APB_CUBLAS_CHECK(expr)                                                   \
    do {                                                                         \
        cublasStatus_t _err = (expr);                                            \
        if (_err != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: code %d\n", __FILE__,      \
                         __LINE__, (int)_err);                                   \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace apb {

// GPU benchmark entry points implemented across src/kernels_*.cu
void run_ofdm_benchmarks(const SlotConfig& cfg,
                         int warmup_iters,
                         int bench_iters,
                         bool include_h2d,
                         FILE* csv_out);

void run_chest_eq_benchmarks(const SlotConfig& cfg,
                             int warmup_iters,
                             int bench_iters,
                             bool include_h2d,
                             FILE* csv_out);

void run_mimo_lmmse_benchmarks(const SlotConfig& cfg,
                               int warmup_iters,
                               int bench_iters,
                               bool include_h2d,
                               FILE* csv_out);

} // namespace apb
