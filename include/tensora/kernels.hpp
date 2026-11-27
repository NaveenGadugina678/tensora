#pragma once

#include "tensora/device.hpp"

#include <cstddef>

namespace tensora::kernels {

// Baseline O(M*N*K) i-j-k matrix multiplication (for benchmarking).
void matmul_naive(const Scalar* A, const Scalar* B, Scalar* C,
                  std::size_t M, std::size_t K, std::size_t N);

// Cache-blocked (tiled) i-k-j matrix multiplication with SIMD inner loop (single-threaded).
void matmul_tiled(const Scalar* A, const Scalar* B, Scalar* C,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t block_size = 64);

// Cache-blocked (tiled) + OpenMP multithreaded matrix multiplication.
void matmul_tiled_omp(const Scalar* A, const Scalar* B, Scalar* C,
                      std::size_t M, std::size_t K, std::size_t N,
                      std::size_t block_size = 64);

}  // namespace tensora::kernels
