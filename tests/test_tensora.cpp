#include "tensora/kernels.hpp"
#include "tensora/nn.hpp"
#include "tensora/tensor.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tensora;

namespace {

int g_passed = 0;
int g_failed = 0;

void expect_near(Scalar actual, Scalar expected, Scalar tol, const std::string& msg) {
    if (std::fabs(actual - expected) > tol) {
        throw std::runtime_error(msg + " (got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void expect_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void run_test(const std::string& name, const std::function<void()>& fn) {
    try {
        fn();
        std::cout << "[PASS] " << name << "\n";
        ++g_passed;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << name << ": " << e.what() << "\n";
        ++g_failed;
    }
}

// Numerical gradient check via central finite differences: (f(x+eps) - f(x-eps)) / (2*eps)
void check_grad(const std::string& label, Tensor& x, const std::function<Tensor(const Tensor&)>& fn,
                Scalar eps = 1e-3f, Scalar tol = 2e-2f) {
    x.zero_grad();
    Tensor y = fn(x);
    y.backward();
    auto analytic = x.grad().to_vector();

    std::size_t n = x.numel();
    Scalar* data = x.raw_data();

    for (std::size_t i = 0; i < n; ++i) {
        Scalar orig = data[i];
        data[i] = orig + eps;
        Scalar fp = fn(x).item();
        data[i] = orig - eps;
        Scalar fm = fn(x).item();
        data[i] = orig;

        Scalar numeric = (fp - fm) / (2.0f * eps);
        expect_near(analytic[i], numeric, tol, label + " grad[" + std::to_string(i) + "]");
    }
}

void test_strided_views_and_zero_copy() {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    expect_true(a.is_contiguous(), "initial tensor should be contiguous");

    Tensor t = a.T();
    expect_true(!t.is_contiguous(), "transposed 2x3 tensor should be non-contiguous");
    expect_true(t.shape() == std::vector<std::size_t>({3, 2}), "transpose shape");
    expect_near(t.at({2, 1}), 6.0f, 1e-6f, "transpose element [2,1]");

    // Verify shared storage (zero-copy view)
    a.at({0, 2}) = 99.0f;
    expect_near(t.at({2, 0}), 99.0f, 1e-6f, "transpose shares underlying storage");

    Tensor c = t.contiguous();
    expect_true(c.is_contiguous(), "contiguous() must produce contiguous tensor");
    expect_near(c.at({2, 0}), 99.0f, 1e-6f, "contiguous() preserves values");
}

void test_broadcasting_and_unbroadcast() {
    Tensor A = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3}, true);
    Tensor b = Tensor::from_vector({10, 20, 30}, {1, 3}, true);

    Tensor out = (A + b).sum();
    out.backward();

    auto gb = b.grad().to_vector();
    expect_true(b.grad().shape() == std::vector<std::size_t>({1, 3}), "unbroadcasted grad shape");
    for (Scalar v : gb) {
        expect_near(v, 2.0f, 1e-5f, "broadcasted bias grad should equal batch size 2");
    }
}

void test_diamond_dag_accumulation() {
    // f(x) = x * x + 3 * x => df/dx = 2x + 3
    Tensor x = Tensor::from_vector({2.0f, -1.5f, 4.0f}, {3}, true);
    Tensor y = (x * x + x * 3.0f).sum();
    y.backward();

    auto gx = x.grad().to_vector();
    expect_near(gx[0], 7.0f, 1e-5f, "df/dx at 2.0");
    expect_near(gx[1], 0.0f, 1e-5f, "df/dx at -1.5");
    expect_near(gx[2], 11.0f, 1e-5f, "df/dx at 4.0");
}

void test_gradcheck_ops() {
    Tensor x = Tensor::from_vector({0.5f, -0.3f, 1.2f, 0.8f, -1.1f, 0.4f}, {2, 3}, true);
    Tensor w = Tensor::from_vector({0.3f, -0.7f, 0.5f, 0.2f, -0.4f, 0.9f}, {3, 2}, true);

    check_grad("matmul+tanh", x, [&](const Tensor& t) { return t.matmul(w).tanh().sum(); });
    check_grad("matmul+sigmoid", w, [&](const Tensor& t) { return x.matmul(t).sigmoid().mean(); });
    check_grad("exp+sum_axis", x, [&](const Tensor& t) { return t.exp().sum(1, false).mean(); });
    check_grad("relu", x, [&](const Tensor& t) { return (t * t).relu().sum(); });

    Tensor pos = Tensor::from_vector({0.5f, 1.5f, 2.0f, 0.8f}, {2, 2}, true);
    check_grad("log+div", pos, [&](const Tensor& t) { return (t.log() / (t + 1.0f)).sum(); });
}

void test_gradcheck_cross_entropy() {
    Tensor logits = Tensor::from_vector({1.2f, -0.5f, 0.3f, -0.2f, 0.8f, 1.5f}, {2, 3}, true);
    std::vector<std::size_t> targets = {0, 2};
    check_grad("cross_entropy", logits, [&](const Tensor& l) {
        return Tensor::cross_entropy_loss(l, targets);
    });
}

void test_matmul_kernel_equivalence() {
    const std::size_t M = 73, K = 65, N = 91;  // Non-multiples of tile size 64
    Tensor A = Tensor::randn({M, K}, 0.0f, 1.0f, 123);
    Tensor B = Tensor::randn({K, N}, 0.0f, 1.0f, 456);

    std::vector<Scalar> c_naive(M * N);
    std::vector<Scalar> c_tiled(M * N);
    std::vector<Scalar> c_omp(M * N);

    kernels::matmul_naive(A.raw_data(), B.raw_data(), c_naive.data(), M, K, N);
    kernels::matmul_tiled(A.raw_data(), B.raw_data(), c_tiled.data(), M, K, N);
    kernels::matmul_tiled_omp(A.raw_data(), B.raw_data(), c_omp.data(), M, K, N);

    for (std::size_t i = 0; i < M * N; ++i) {
        expect_near(c_tiled[i], c_naive[i], 1e-3f, "tiled vs naive mismatch");
        expect_near(c_omp[i], c_naive[i], 1e-3f, "omp vs naive mismatch");
    }
}

void test_mlp_xor_convergence() {
    // 4 XOR samples -> 2-class classification with 2-layer MLP + Adam.
    Tensor X = Tensor::from_vector({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2}, false);
    std::vector<std::size_t> y = {0, 1, 1, 0};

    nn::MLP model({2, 16, 2}, 7);
    nn::Adam opt(model.parameters(), 0.05f);

    Scalar final_loss = 0.0f;
    for (int step = 0; step < 250; ++step) {
        opt.zero_grad();
        Tensor logits = model.forward(X);
        Tensor loss = Tensor::cross_entropy_loss(logits, y);
        final_loss = loss.item();
        loss.backward();
        opt.step();
    }

    expect_true(final_loss < 0.05f, "MLP should converge to < 0.05 loss on XOR (got " +
                                    std::to_string(final_loss) + ")");

    // Verify 100% classification accuracy
    NoGradGuard guard;
    Tensor logits = model.forward(X);
    for (std::size_t i = 0; i < 4; ++i) {
        std::size_t pred = logits.at({i, 1}) > logits.at({i, 0}) ? 1 : 0;
        expect_true(pred == y[i], "XOR prediction mismatch at sample " + std::to_string(i));
    }
}

}  // namespace

int main() {
    run_test("strided_views_and_zero_copy", test_strided_views_and_zero_copy);
    run_test("broadcasting_and_unbroadcast", test_broadcasting_and_unbroadcast);
    run_test("diamond_dag_accumulation", test_diamond_dag_accumulation);
    run_test("gradcheck_ops", test_gradcheck_ops);
    run_test("gradcheck_cross_entropy", test_gradcheck_cross_entropy);
    run_test("matmul_kernel_equivalence", test_matmul_kernel_equivalence);
    run_test("mlp_xor_convergence", test_mlp_xor_convergence);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
