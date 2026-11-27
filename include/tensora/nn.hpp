#pragma once

#include "tensora/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tensora::nn {

class Linear {
public:
    Linear(std::size_t in_features, std::size_t out_features, std::uint64_t seed = 42);

    Tensor forward(const Tensor& x) const;
    std::vector<Tensor> parameters();

    Tensor weight;  // [in_features, out_features]
    Tensor bias;    // [1, out_features]
};

class MLP {
public:
    MLP(const std::vector<std::size_t>& layer_sizes, std::uint64_t seed = 42);

    Tensor forward(const Tensor& x) const;
    std::vector<Tensor> parameters();

private:
    std::vector<Linear> layers_;
};

class SGD {
public:
    SGD(std::vector<Tensor> params, Scalar lr = 0.01f, Scalar momentum = 0.0f);

    void zero_grad();
    void step();

private:
    std::vector<Tensor> params_;
    Scalar lr_;
    Scalar momentum_;
    std::vector<std::vector<Scalar>> velocities_;
};

class Adam {
public:
    Adam(std::vector<Tensor> params, Scalar lr = 1e-3f, Scalar beta1 = 0.9f,
         Scalar beta2 = 0.999f, Scalar eps = 1e-8f);

    void zero_grad();
    void step();

private:
    std::vector<Tensor> params_;
    Scalar lr_;
    Scalar beta1_;
    Scalar beta2_;
    Scalar eps_;
    std::size_t t_ = 0;
    std::vector<std::vector<Scalar>> m_;
    std::vector<std::vector<Scalar>> v_;
};

}  // namespace tensora::nn
