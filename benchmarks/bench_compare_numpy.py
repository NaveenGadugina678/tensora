#!/usr/bin/env python3
"""Compare Tensora C++ matmul timings against NumPy float32 matmul on the same CPU."""

import subprocess
import time
import numpy as np


def bench_numpy(sizes=(128, 256, 512)):
    print("=== NumPy Reference MatMul Benchmark (float32) ===")
    print(f"{'Size':<8}{'NumPy (ms)':<14}{'GFLOP/s':<12}")
    rng = np.random.default_rng(42)
    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        # Warmup
        _ = a @ b
        iters = 10 if n <= 256 else 5
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
        gflops = (2.0 * n * n * n) / (elapsed_ms * 1e6)
        print(f"{f'{n}x{n}':<8}{elapsed_ms:<14.2f}{gflops:<12.2f}")


if __name__ == "__main__":
    subprocess.run(["./build/bench_matmul"], check=True)
    print()
    bench_numpy()
