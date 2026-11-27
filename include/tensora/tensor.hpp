#pragma once

#include "tensora/device.hpp"
#include "tensora/storage.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace tensora {

struct TensorImpl;

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

    // Factory constructors
    static Tensor from_vector(std::vector<Scalar> data, std::vector<std::size_t> shape,
                              bool requires_grad = false, Device device = Device::cpu());
    static Tensor zeros(std::vector<std::size_t> shape, bool requires_grad = false,
                        Device device = Device::cpu());
    static Tensor ones(std::vector<std::size_t> shape, bool requires_grad = false,
                       Device device = Device::cpu());
    static Tensor full(std::vector<std::size_t> shape, Scalar value, bool requires_grad = false,
                       Device device = Device::cpu());
    static Tensor randn(std::vector<std::size_t> shape, Scalar mean = 0.0f, Scalar stddev = 1.0f,
                        std::uint64_t seed = 42, bool requires_grad = false,
                        Device device = Device::cpu());

    // Metadata
    bool defined() const { return impl_ != nullptr; }
    const std::vector<std::size_t>& shape() const;
    const std::vector<std::int64_t>& strides() const;
    std::size_t offset() const;
    std::size_t ndim() const;
    std::size_t numel() const;
    const Device& device() const;
    bool is_contiguous() const;

    // Element access
    Scalar& at(const std::vector<std::size_t>& indices);
    Scalar at(const std::vector<std::size_t>& indices) const;
    Scalar item() const;
    std::vector<Scalar> to_vector() const;
    Scalar* raw_data();
    const Scalar* raw_data() const;

    // Autograd API
    bool requires_grad() const;
    void set_requires_grad(bool req);
    Tensor grad() const;
    bool has_grad() const;
    void zero_grad();
    Tensor detach() const;
    void backward();

    // Strided views (zero-copy when possible)
    Tensor contiguous() const;
    Tensor reshape(std::vector<std::size_t> new_shape) const;
    Tensor transpose(std::size_t dim0, std::size_t dim1) const;
    Tensor T() const;
    Tensor broadcast_to(const std::vector<std::size_t>& target_shape) const;

    // Element-wise binary ops (with NumPy-style broadcasting)
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator/(const Tensor& other) const;
    Tensor operator-() const;

    // Scalar ops
    Tensor operator+(Scalar s) const;
    Tensor operator-(Scalar s) const;
    Tensor operator*(Scalar s) const;
    Tensor operator/(Scalar s) const;

    // Unary ops & activations
    Tensor exp() const;
    Tensor log() const;
    Tensor relu() const;
    Tensor tanh() const;
    Tensor sigmoid() const;

    // Reductions
    Tensor sum() const;
    Tensor sum(std::size_t axis, bool keepdim = false) const;
    Tensor mean() const;
    Tensor mean(std::size_t axis, bool keepdim = false) const;

    // Linear algebra
    Tensor matmul(const Tensor& other) const;

    // Loss helpers
    static Tensor mse_loss(const Tensor& pred, const Tensor& target);
    static Tensor cross_entropy_loss(const Tensor& logits, const std::vector<std::size_t>& targets);

    // Internal accessors
    std::shared_ptr<TensorImpl> impl() const { return impl_; }

    // Shape helpers
    static std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a,
                                                     const std::vector<std::size_t>& b);
    static std::vector<std::int64_t> compute_contiguous_strides(const std::vector<std::size_t>& shape);
    static std::size_t compute_numel(const std::vector<std::size_t>& shape);

private:
    std::shared_ptr<TensorImpl> impl_;
};

// Free helper for reducing a broadcasted gradient back to target_shape.
Tensor unbroadcast(const Tensor& grad, const std::vector<std::size_t>& target_shape);

// Scoped guard disabling autograd graph construction (equivalent to torch.no_grad()).
class NoGradGuard {
public:
    NoGradGuard();
    ~NoGradGuard();
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;

private:
    bool prev_state_;
};

bool is_grad_enabled();

}  // namespace tensora
