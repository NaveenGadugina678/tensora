#include "tensora/kernels.hpp"

#include <algorithm>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tensora::kernels {

void matmul_naive(const Scalar* A, const Scalar* B, Scalar* C,
                  std::size_t M, std::size_t K, std::size_t N) {
    std::memset(C, 0, M * N * sizeof(Scalar));
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            Scalar acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

void matmul_tiled(const Scalar* A, const Scalar* B, Scalar* C,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t block_size) {
    std::memset(C, 0, M * N * sizeof(Scalar));

    for (std::size_t ii = 0; ii < M; ii += block_size) {
        const std::size_t i_max = std::min(ii + block_size, M);
        for (std::size_t kk = 0; kk < K; kk += block_size) {
            const std::size_t k_max = std::min(kk + block_size, K);
            for (std::size_t jj = 0; jj < N; jj += block_size) {
                const std::size_t j_max = std::min(jj + block_size, N);
                for (std::size_t i = ii; i < i_max; ++i) {
                    Scalar* c_row = C + i * N;
                    const Scalar* a_row = A + i * K;
                    for (std::size_t k = kk; k < k_max; ++k) {
                        const Scalar a_ik = a_row[k];
                        const Scalar* b_row = B + k * N;
                        #pragma omp simd
                        for (std::size_t j = jj; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

void matmul_tiled_omp(const Scalar* A, const Scalar* B, Scalar* C,
                      std::size_t M, std::size_t K, std::size_t N,
                      std::size_t block_size) {
    std::memset(C, 0, M * N * sizeof(Scalar));

    const std::size_t m_blocks = (M + block_size - 1) / block_size;
    const std::size_t n_blocks = (N + block_size - 1) / block_size;

    // Parallelize across independent (ii, jj) output tiles to avoid write contention.
    #pragma omp parallel for collapse(2) schedule(static) if (M * N * K >= 32768)
    for (std::size_t mb = 0; mb < m_blocks; ++mb) {
        for (std::size_t nb = 0; nb < n_blocks; ++nb) {
            const std::size_t ii = mb * block_size;
            const std::size_t jj = nb * block_size;
            const std::size_t i_max = std::min(ii + block_size, M);
            const std::size_t j_max = std::min(jj + block_size, N);

            for (std::size_t kk = 0; kk < K; kk += block_size) {
                const std::size_t k_max = std::min(kk + block_size, K);
                for (std::size_t i = ii; i < i_max; ++i) {
                    Scalar* c_row = C + i * N;
                    const Scalar* a_row = A + i * K;
                    for (std::size_t k = kk; k < k_max; ++k) {
                        const Scalar a_ik = a_row[k];
                        const Scalar* b_row = B + k * N;
                        #pragma omp simd
                        for (std::size_t j = jj; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace tensora::kernels
