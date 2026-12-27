cmake_minimum_required(VERSION 3.18)
project(aerial_phy_bench LANGUAGES CXX)

option(ENABLE_CUDA "Build CUDA/cuFFT/cuBLAS GPU benchmark binary" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Always build pure-C++ reference unit test binary (works without GPU / nvcc)
add_executable(phy_ref_test
    tests/test_phy_ref.cpp
)
target_include_directories(phy_ref_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
    target_compile_options(phy_ref_test PRIVATE /W4)
else()
    target_compile_options(phy_ref_test PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        find_package(CUDAToolkit REQUIRED)

        # Default targets cover Colab T4 (75) and RTX 2050 (86).
        # Override at configure time with -DCMAKE_CUDA_ARCHITECTURES="86" or "75"
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "75;86")
        endif()

        add_executable(aerial_phy_bench
            src/main.cu
            src/kernels_ofdm.cu
            src/kernels_chest_eq.cu
            src/kernels_mimo_lmmse.cu
        )
        target_include_directories(aerial_phy_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(MSVC)
            target_compile_options(aerial_phy_bench PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=/W4>
                $<$<COMPILE_LANGUAGE:CXX>:/W4>
            )
        else()
            target_compile_options(aerial_phy_bench PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=-Wall,-Wextra>
                $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
            )
        endif()
        target_link_libraries(aerial_phy_bench PRIVATE
            CUDA::cudart
            CUDA::cufft
            CUDA::cublas
        )
        message(STATUS "CUDA enabled (archs: ${CMAKE_CUDA_ARCHITECTURES}) -> building aerial_phy_bench")
    else()
        message(WARNING "nvcc not found; skipping aerial_phy_bench GPU binary. Building phy_ref_test only.")
    endif()
endif()
