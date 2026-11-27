#include "tensora/kernels.hpp"
#include "tensora/nn.hpp"
#include "tensora/tensor.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace tensora;

namespace {

template <typename Fn>
double measure_ms(Fn fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;
    return elapsed.count() / static_cast<double>(iters);
}

}  // namespace

int main() {
    std::cout << "=== Tensora Matrix Multiplication Benchmark (float32) ===\n";
    std::cout << std::left << std::setw(8) << "Size"
              << std::setw(14) << "Naive (ms)"
              << std::setw(14) << "Tiled (ms)"
              << std::setw(16) << "Tiled+OMP (ms)"
              << std::setw(14) << "GFLOP/s"
              << std::setw(12) << "Speedup" << "\n";

    std::vector<std::size_t> sizes = {128, 256, 512};
    for (std::size_t N : sizes) {
        Tensor A = Tensor::randn({N, N}, 0.0f, 1.0f, 11);
        Tensor B = Tensor::randn({N, N}, 0.0f, 1.0f, 22);
        std::vector<Scalar> C(N * N);

        int iters = (N <= 256) ? 5 : 2;
        double naive_ms = measure_ms([&]() {
            kernels::matmul_naive(A.raw_data(), B.raw_data(), C.data(), N, N, N);
        }, 1, iters);

        double tiled_ms = measure_ms([&]() {
            kernels::matmul_tiled(A.raw_data(), B.raw_data(), C.data(), N, N, N, 64);
        }, 1, iters);

        double omp_ms = measure_ms([&]() {
            kernels::matmul_tiled_omp(A.raw_data(), B.raw_data(), C.data(), N, N, N, 64);
        }, 1, iters);

        double gflops = (2.0 * static_cast<double>(N) * N * N) / (omp_ms * 1e6);
        double speedup = naive_ms / omp_ms;

        std::cout << std::left << std::setw(8) << (std::to_string(N) + "x" + std::to_string(N))
                  << std::fixed << std::setprecision(2)
                  << std::setw(14) << naive_ms
                  << std::setw(14) << tiled_ms
                  << std::setw(16) << omp_ms
                  << std::setw(14) << gflops
                  << std::setw(12) << (std::to_string(speedup).substr(0, 5) + "x") << "\n";
    }

    // End-to-end Autograd + Adam training throughput benchmark (MLP 64 -> 128 -> 128 -> 10, batch 64)
    const std::size_t batch = 64;
    Tensor X = Tensor::randn({batch, 64}, 0.0f, 1.0f, 7);
    std::vector<std::size_t> targets(batch);
    for (std::size_t i = 0; i < batch; ++i) targets[i] = i % 10;

    nn::MLP mlp({64, 128, 128, 10}, 99);
    nn::Adam opt(mlp.parameters(), 1e-3f);

    double step_ms = measure_ms([&]() {
        opt.zero_grad();
        Tensor logits = mlp.forward(X);
        Tensor loss = Tensor::cross_entropy_loss(logits, targets);
        loss.backward();
        opt.step();
    }, 3, 20);

    double samples_per_sec = (static_cast<double>(batch) / step_ms) * 1000.0;
    std::cout << "\n=== Autograd MLP Training Step (64->128->128->10, batch=64) ===\n";
    std::cout << "Avg step time: " << std::fixed << std::setprecision(2) << step_ms
              << " ms (" << std::setprecision(0) << samples_per_sec << " samples/sec)\n";

    return 0;
}
