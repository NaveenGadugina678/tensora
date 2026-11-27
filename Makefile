UNAME_S := $(shell uname -s)
CXX := c++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS :=

ifeq ($(UNAME_S),Darwin)
    LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
    ifneq ($(LIBOMP_PREFIX),)
        CXXFLAGS += -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
        LDFLAGS += -L$(LIBOMP_PREFIX)/lib -lomp
    endif
else
    CXXFLAGS += -march=native -fopenmp
endif

SRCS := src/storage.cpp src/kernels.cpp src/tensor.cpp src/nn.cpp

.PHONY: all test bench clean

all: build/test_tensora build/bench_matmul

build:
	mkdir -p build

build/test_tensora: $(SRCS) tests/test_tensora.cpp | build
	$(CXX) $(CXXFLAGS) $(SRCS) tests/test_tensora.cpp $(LDFLAGS) -o build/test_tensora

build/bench_matmul: $(SRCS) benchmarks/bench_matmul.cpp | build
	$(CXX) $(CXXFLAGS) $(SRCS) benchmarks/bench_matmul.cpp $(LDFLAGS) -o build/bench_matmul

test: build/test_tensora
	./build/test_tensora

bench: build/bench_matmul
	./build/bench_matmul

clean:
	rm -rf build
