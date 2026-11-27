CXX ?= g++
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Wpedantic -Iinclude
SRCS := src/storage.cpp src/kernels.cpp src/tensor.cpp src/nn.cpp

.PHONY: all test bench clean

all: build/test_tensora build/bench_matmul

build:
	mkdir -p build

build/test_tensora: $(SRCS) tests/test_tensora.cpp | build
	$(CXX) $(CXXFLAGS) $(SRCS) tests/test_tensora.cpp -o build/test_tensora

build/bench_matmul: $(SRCS) benchmarks/bench_matmul.cpp | build
	$(CXX) $(CXXFLAGS) $(SRCS) benchmarks/bench_matmul.cpp -o build/bench_matmul

test: build/test_tensora
	./build/test_tensora

bench: build/bench_matmul
	./build/bench_matmul

clean:
	rm -rf build
