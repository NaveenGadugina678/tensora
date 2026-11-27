#include "tensora/nn.hpp"

#include <cmath>
#include <stdexcept>

namespace tensora::nn {

Linear::Linear(std::size_t in_features, std::size_t out_features, std::uint64_t seed) {
    // Kaiming/He normal initialization for ReLU networks.
    Scalar stddev = std::sqrt(2.0f / static_cast<Scalar>(in_features));
    weight = Tensor::randn({in_features, out_features}, 0.0f, stddev, seed, true);
    bias = Tensor::zeros({1, out_features}, true);
}

Tensor Linear::forward(const Tensor& x) const {
    return x.matmul(weight) + bias;
}

std::vector<Tensor> Linear::parameters() {
    return {weight, bias};
}

MLP::MLP(const std::vector<std::size_t>& layer_sizes, std::uint64_t seed) {
    if (layer_sizes.size() < 2) {
        throw std::invalid_argument("MLP requires at least 2 layer sizes (input and output)");
    }
    for (std::size_t i = 0; i + 1 < layer_sizes.size(); ++i) {
        layers_.emplace_back(layer_sizes[i], layer_sizes[i + 1], seed + i * 101);
    }
}

Tensor MLP::forward(const Tensor& x) const {
    Tensor h = x;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        h = layers_[i].forward(h);
        if (i + 1 < layers_.size()) {
            h = h.relu();
        }
    }
    return h;
}

std::vector<Tensor> MLP::parameters() {
    std::vector<Tensor> all;
    for (auto& layer : layers_) {
        auto p = layer.parameters();
        all.insert(all.end(), p.begin(), p.end());
    }
    return all;
}

SGD::SGD(std::vector<Tensor> params, Scalar lr, Scalar momentum)
    : params_(std::move(params)), lr_(lr), momentum_(momentum) {
    velocities_.reserve(params_.size());
    for (const auto& p : params_) {
        velocities_.emplace_back(p.numel(), 0.0f);
    }
}

void SGD::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

void SGD::step() {
    NoGradGuard guard;
    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        auto& p = params_[idx];
        if (!p.has_grad()) continue;
        Scalar* w = p.raw_data();
        const Scalar* g = p.grad().raw_data();
        auto& v = velocities_[idx];
        std::size_t n = p.numel();
        for (std::size_t i = 0; i < n; ++i) {
            if (momentum_ > 0.0f) {
                v[i] = momentum_ * v[i] + g[i];
                w[i] -= lr_ * v[i];
            } else {
                w[i] -= lr_ * g[i];
            }
        }
    }
}

Adam::Adam(std::vector<Tensor> params, Scalar lr, Scalar beta1, Scalar beta2, Scalar eps)
    : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps) {
    m_.reserve(params_.size());
    v_.reserve(params_.size());
    for (const auto& p : params_) {
        m_.emplace_back(p.numel(), 0.0f);
        v_.emplace_back(p.numel(), 0.0f);
    }
}

void Adam::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

void Adam::step() {
    NoGradGuard guard;
    ++t_;
    Scalar bias_corr1 = 1.0f - std::pow(beta1_, static_cast<Scalar>(t_));
    Scalar bias_corr2 = 1.0f - std::pow(beta2_, static_cast<Scalar>(t_));

    for (std::size_t idx = 0; idx < params_.size(); ++idx) {
        auto& p = params_[idx];
        if (!p.has_grad()) continue;
        Scalar* w = p.raw_data();
        const Scalar* g = p.grad().raw_data();
        auto& m = m_[idx];
        auto& v = v_[idx];
        std::size_t n = p.numel();
        for (std::size_t i = 0; i < n; ++i) {
            m[i] = beta1_ * m[i] + (1.0f - beta1_) * g[i];
            v[i] = beta2_ * v[i] + (1.0f - beta2_) * g[i] * g[i];
            Scalar m_hat = m[i] / bias_corr1;
            Scalar v_hat = v[i] / bias_corr2;
            w[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
    }
}

}  // namespace tensora::nn
