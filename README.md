# Tensora — C++20 Strided Tensor & Reverse-Mode Autograd Engine

A lightweight, dependency-free C++20 deep learning engine built from scratch to mirror core PyTorch internals: reference-counted `Storage`, zero-copy strided `Tensor` views, NumPy-style broadcasting with automatic gradient `unbroadcast`, a dynamic reverse-mode autograd DAG, and cache-tiled + OpenMP matrix multiplication kernels.

## Architecture

```
Tensor (handle) ──► TensorImpl (shape, strides, offset, autograd DAG)
                        │
                        ├──► Storage (std::shared_ptr<Storage>, contiguous float32 buffer, Device)
                        ├──► parents + backward_fn (reverse-topological VJP execution)
                        └──► kernels::matmul_tiled_omp (64x64 cache blocking + SIMD + OpenMP)
```

### Core Features
- **Zero-Copy Strided Views:** `transpose()`, `T()`, `reshape()`, and `broadcast_to()` manipulate shapes and strides (including stride-0 broadcasting) without duplicating underlying storage.
- **Dynamic Reverse-Mode Autograd:** Builds a per-pass computation graph, accumulates gradients across shared/diamond nodes, and reduces broadcasted gradients via `unbroadcast()`. Includes `NoGradGuard` for inference and optimizer updates.
- **High-Performance CPU Kernels:** Includes `matmul_naive` (baseline), `matmul_tiled` (64x64 cache-blocked `i-k-j` with `#pragma omp simd`), and `matmul_tiled_omp` (parallelized across independent output tiles).
- **Neural Network Primitives (`tensora::nn`):** `Linear` (He initialization), `MLP`, numerically stable `cross_entropy_loss` (log-sum-exp), `mse_loss`, `SGD` (with momentum), and `Adam`.
- **Optional Python Bindings:** Ready-to-compile `pybind11` module in `bindings/pybind_module.cpp`.

## Verified Benchmarks

Measured on a 2-vCPU x86_64 Linux environment (`g++ 12.2.0`, `-std=c++20 -O3 -march=native -fopenmp`, `float32`):

### Matrix Multiplication (`A @ B`)

| Matrix Size | Naive (ms) | Cache-Tiled (ms) | Tiled + OpenMP (ms) | Tensora GFLOP/s | Speedup vs. Naive | NumPy/BLAS Ref (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `128 x 128` | 1.52 | 0.21 | **0.11** | 39.46 | **14.34x** | 0.06 |
| `256 x 256` | 12.95 | 2.32 | **1.25** | 26.94 | **10.39x** | 0.19 |
| `512 x 512` | 103.03 | 19.60 | **9.73** | 27.58 | **10.58x** | 1.33 |

### End-to-End Autograd Training Throughput
- **Model:** 3-layer MLP (`64 -> 128 -> 128 -> 10`), Cross-Entropy Loss, Adam optimizer, `batch_size = 64`
- **Throughput:** **1.70 ms / step** (**37,616 samples/sec** including forward pass, reverse-mode autograd, and Adam parameter updates)

## Quick Start

### Build & Test (Make)
```bash
make all
make test
make bench
```

### Build & Test (CMake)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/bench_matmul
```

### Optional: Build `pybind11` Python Module
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTENSORA_BUILD_PYTHON=ON
cmake --build build --parallel
```

### Compare Against NumPy
```bash
python3 benchmarks/bench_compare_numpy.py
```

## Verification Suite (`tests/test_tensora.cpp`)
All 7 test suites pass with zero compiler warnings (`-Wall -Wextra -Wpedantic`):
1. `strided_views_and_zero_copy` — Verifies shared storage on `transpose()` and materialization via `contiguous()`.
2. `broadcasting_and_unbroadcast` — Verifies stride-0 broadcasting and gradient reduction to original shapes.
3. `diamond_dag_accumulation` — Verifies multi-path gradient accumulation ($f(x) = x^2 + 3x$).
4. `gradcheck_ops` — Central finite-difference gradient checks on `matmul`, `tanh`, `sigmoid`, `exp`, `log`, `div`, `relu`, and axis reductions.
5. `gradcheck_cross_entropy` — Finite-difference check on numerically stable log-softmax cross-entropy.
6. `matmul_kernel_equivalence` — Verifies numerical agreement across `naive`, `tiled`, and `tiled_omp` on non-tile-aligned shapes (`73 x 65 x 91`).
7. `mlp_xor_convergence` — Trains a 2-layer MLP with Adam to `< 0.05` loss and 100% accuracy on XOR.

## Roadmap
- Micro-kernel register blocking and B-panel packing to close the remaining gap to OpenBLAS.
- CUDA backend implementation behind the existing `Device` abstraction.
