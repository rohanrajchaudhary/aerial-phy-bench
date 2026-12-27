#include "cuda_utils.hpp"
#include "phy_types.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --preset <name>    tiny | sub6_20mhz | sub6_40mhz | sub6_100mhz (default: sub6_100mhz)\n"
        "  --warmup <N>       Warmup iterations (default: 50)\n"
        "  --iters <N>        Timed iterations (default: 200)\n"
        "  --include-h2d      Include host->device copy inside timed region\n"
        "  --csv <path>       Write results CSV to path\n"
        "  --kernel <name>    all | ofdm | chest | mimo (default: all)\n",
        prog);
}

void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop{};
    APB_CUDA_CHECK(cudaGetDevice(&dev));
    APB_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int mem_clock_khz = 0;
    int mem_bus_bits = 0;
    APB_CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    APB_CUDA_CHECK(cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    // DDR memory transfers 2x per clock cycle
    const double peak_bw_gbs =
        2.0 * static_cast<double>(mem_clock_khz) * 1000.0 * (static_cast<double>(mem_bus_bits) / 8.0) / 1e9;

    std::printf("====================================================================================================\n");
    std::printf("Device       : %s (sm_%d%d, %d SMs, %.2f GB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Peak DRAM BW : %.1f GB/s (computed via cudaDevAttrMemoryClockRate/BusWidth)\n", peak_bw_gbs);
    std::printf("====================================================================================================\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string preset = "sub6_100mhz";
    std::string kernel_sel = "all";
    std::string csv_path;
    int warmup = 50;
    int iters = 200;
    bool include_h2d = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            preset = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--include-h2d") == 0) {
            include_h2d = true;
        } else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (std::strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
            kernel_sel = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    const apb::SlotConfig cfg = apb::make_preset(preset);
    print_gpu_info();
    std::printf("Preset       : %s (N_FFT=%d, CP0/CP=%d/%d, N_SC=%d, N_SYM=%d, N_RX=%d, N_TX=%d, SCS=%.0f kHz)\n",
                cfg.preset.c_str(), cfg.n_fft, cfg.cp_len_0, cfg.cp_len, cfg.n_sc,
                cfg.n_sym, cfg.n_rx, cfg.n_tx, cfg.scs_khz);
    std::printf("Slot Budget  : %.1f us | Warmup=%d | Iters=%d | H2D=%s\n\n",
                cfg.slot_budget_us(), warmup, iters, include_h2d ? "included" : "excluded (GPUDirect mode)");

    FILE* csv = nullptr;
    if (!csv_path.empty()) {
        csv = std::fopen(csv_path.c_str(), "w");
        if (!csv) {
            std::fprintf(stderr, "Failed to open CSV output: %s\n", csv_path.c_str());
            return 1;
        }
        std::fprintf(csv, "preset,block,kernel,include_h2d,mean_us,p50_us,p95_us,p99_us,gflops,gbs,arith_intensity,nmse_db,evm_pct\n");
    }

    std::printf("%-28s | %7s | %7s | %7s | %6s | %7s | %6s | %7s | %s\n",
                "Kernel", "p50 us", "p95 us", "p99 us", "% Slot", "GFLOPS", "GB/s", "NMSE dB", "EVM %");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    if (kernel_sel == "all" || kernel_sel == "ofdm") {
        apb::run_ofdm_benchmarks(cfg, warmup, iters, include_h2d, csv);
    }
    if (kernel_sel == "all" || kernel_sel == "chest") {
        apb::run_chest_eq_benchmarks(cfg, warmup, iters, include_h2d, csv);
    }
    if (kernel_sel == "all" || kernel_sel == "mimo") {
        apb::run_mimo_lmmse_benchmarks(cfg, warmup, iters, include_h2d, csv);
    }

    std::printf("----------------------------------------------------------------------------------------------------\n");
    if (csv) {
        std::fclose(csv);
        std::printf("Saved CSV -> %s\n", csv_path.c_str());
    }
    return 0;
}
