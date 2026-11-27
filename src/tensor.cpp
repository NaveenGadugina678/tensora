#include "tensora/tensor.hpp"
#include "tensora/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace tensora {

namespace {
thread_local bool g_grad_enabled = true;
}  // namespace

NoGradGuard::NoGradGuard() : prev_state_(g_grad_enabled) {
    g_grad_enabled = false;
}

NoGradGuard::~NoGradGuard() {
    g_grad_enabled = prev_state_;
}

bool is_grad_enabled() {
    return g_grad_enabled;
}

struct TensorImpl {
    std::shared_ptr<Storage> storage;
    std::vector<std::size_t> shape;
    std::vector<std::int64_t> strides;
    std::size_t offset = 0;

    // Autograd state
    bool requires_grad = false;
    std::shared_ptr<TensorImpl> grad;
    std::vector<std::shared_ptr<TensorImpl>> parents;
    std::function<void()> backward_fn;
};

namespace {

std::size_t flat_to_storage_offset(std::size_t flat_idx,
                                   const std::vector<std::size_t>& shape,
                                   const std::vector<std::int64_t>& strides,
                                   std::size_t base_offset) {
    std::int64_t pos = static_cast<std::int64_t>(base_offset);
    for (std::size_t d = shape.size(); d-- > 0;) {
        std::size_t coord = flat_idx % shape[d];
        flat_idx /= shape[d];
        pos += static_cast<std::int64_t>(coord) * strides[d];
    }
    return static_cast<std::size_t>(pos);
}

void accumulate_grad(const std::shared_ptr<TensorImpl>& target, const Tensor& g) {
    if (!target || !target->requires_grad) return;
    NoGradGuard guard;
    Tensor g_contig = g.contiguous();
    if (g_contig.shape() != target->shape) {
        g_contig = unbroadcast(g_contig, target->shape).contiguous();
    }
    if (!target->grad) {
        target->grad = g_contig.impl();
    } else {
        // In-place accumulation into existing gradient buffer
        std::size_t n = Tensor::compute_numel(target->shape);
        Scalar* dst = target->grad->storage->data() + target->grad->offset;
        const Scalar* src = g_contig.raw_data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] += src[i];
        }
    }
}

std::shared_ptr<TensorImpl> make_impl(std::shared_ptr<Storage> storage,
                                      std::vector<std::size_t> shape,
                                      std::vector<std::int64_t> strides,
                                      std::size_t offset,
                                      bool requires_grad) {
    auto impl = std::make_shared<TensorImpl>();
    impl->storage = std::move(storage);
    impl->shape = std::move(shape);
    impl->strides = std::move(strides);
    impl->offset = offset;
    impl->requires_grad = requires_grad && g_grad_enabled;
    return impl;
}

template <typename Fn>
Tensor binary_op_impl(const Tensor& a, const Tensor& b, Fn fn) {
    auto out_shape = Tensor::broadcast_shapes(a.shape(), b.shape());
    Tensor a_b = a.broadcast_to(out_shape);
    Tensor b_b = b.broadcast_to(out_shape);
    std::size_t n = Tensor::compute_numel(out_shape);

    std::vector<Scalar> out_data(n);
    const Scalar* a_ptr = a_b.impl()->storage->data();
    const Scalar* b_ptr = b_b.impl()->storage->data();
    const auto& a_strides = a_b.strides();
    const auto& b_strides = b_b.strides();
    const std::size_t a_off = a_b.offset();
    const std::size_t b_off = b_b.offset();

    if (a_b.is_contiguous() && b_b.is_contiguous()) {
        const Scalar* ap = a_ptr + a_off;
        const Scalar* bp = b_ptr + b_off;
        for (std::size_t i = 0; i < n; ++i) {
            out_data[i] = fn(ap[i], bp[i]);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t ai = flat_to_storage_offset(i, out_shape, a_strides, a_off);
            std::size_t bi = flat_to_storage_offset(i, out_shape, b_strides, b_off);
            out_data[i] = fn(a_ptr[ai], b_ptr[bi]);
        }
    }

    bool req = (a.requires_grad() || b.requires_grad()) && g_grad_enabled;
    return Tensor::from_vector(std::move(out_data), out_shape, req, a.device());
}

template <typename Fn>
Tensor unary_op_impl(const Tensor& x, Fn fn) {
    std::size_t n = x.numel();
    std::vector<Scalar> out_data(n);
    const Scalar* x_ptr = x.impl()->storage->data();

    if (x.is_contiguous()) {
        const Scalar* xp = x_ptr + x.offset();
        for (std::size_t i = 0; i < n; ++i) {
            out_data[i] = fn(xp[i]);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t xi = flat_to_storage_offset(i, x.shape(), x.strides(), x.offset());
            out_data[i] = fn(x_ptr[xi]);
        }
    }

    bool req = x.requires_grad() && g_grad_enabled;
    return Tensor::from_vector(std::move(out_data), x.shape(), req, x.device());
}

}  // namespace

// ---- Shape Helpers ----

std::size_t Tensor::compute_numel(const std::vector<std::size_t>& shape) {
    if (shape.empty()) return 1;  // 0-D scalar tensor
    std::size_t total = 1;
    for (std::size_t d : shape) total *= d;
    return total;
}

std::vector<std::int64_t> Tensor::compute_contiguous_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::int64_t> strides(shape.size(), 1);
    std::int64_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= static_cast<std::int64_t>(shape[i]);
    }
    return strides;
}

std::vector<std::size_t> Tensor::broadcast_shapes(const std::vector<std::size_t>& a,
                                                  const std::vector<std::size_t>& b) {
    const std::size_t ndim = std::max(a.size(), b.size());
    std::vector<std::size_t> result(ndim, 1);
    for (std::size_t i = 0; i < ndim; ++i) {
        std::size_t da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
        std::size_t db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("Incompatible shapes for broadcasting");
        }
        result[ndim - 1 - i] = std::max(da, db);
    }
    return result;
}

// ---- Factory Constructors ----

Tensor Tensor::from_vector(std::vector<Scalar> data, std::vector<std::size_t> shape,
                           bool requires_grad, Device device) {
    std::size_t expected = compute_numel(shape);
    if (data.size() != expected) {
        throw std::invalid_argument("Data size does not match tensor shape");
    }
    auto storage = std::make_shared<Storage>(std::move(data), device);
    auto strides = compute_contiguous_strides(shape);
    return Tensor(make_impl(std::move(storage), std::move(shape), std::move(strides), 0, requires_grad));
}

Tensor Tensor::zeros(std::vector<std::size_t> shape, bool requires_grad, Device device) {
    return full(std::move(shape), 0.0f, requires_grad, device);
}

Tensor Tensor::ones(std::vector<std::size_t> shape, bool requires_grad, Device device) {
    return full(std::move(shape), 1.0f, requires_grad, device);
}

Tensor Tensor::full(std::vector<std::size_t> shape, Scalar value, bool requires_grad, Device device) {
    std::size_t n = compute_numel(shape);
    auto storage = std::make_shared<Storage>(n, value, device);
    auto strides = compute_contiguous_strides(shape);
    return Tensor(make_impl(std::move(storage), std::move(shape), std::move(strides), 0, requires_grad));
}

Tensor Tensor::randn(std::vector<std::size_t> shape, Scalar mean, Scalar stddev,
                     std::uint64_t seed, bool requires_grad, Device device) {
    std::size_t n = compute_numel(shape);
    std::mt19937_64 rng(seed);
    std::normal_distribution<Scalar> dist(mean, stddev);
    std::vector<Scalar> data(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = dist(rng);
    return from_vector(std::move(data), std::move(shape), requires_grad, device);
}

// ---- Metadata ----

const std::vector<std::size_t>& Tensor::shape() const { return impl_->shape; }
const std::vector<std::int64_t>& Tensor::strides() const { return impl_->strides; }
std::size_t Tensor::offset() const { return impl_->offset; }
std::size_t Tensor::ndim() const { return impl_->shape.size(); }
std::size_t Tensor::numel() const { return compute_numel(impl_->shape); }
const Device& Tensor::device() const { return impl_->storage->device(); }

bool Tensor::is_contiguous() const {
    std::int64_t expected = 1;
    for (std::size_t i = impl_->shape.size(); i-- > 0;) {
        if (impl_->shape[i] == 1) continue;
        if (impl_->strides[i] != expected) return false;
        expected *= static_cast<std::int64_t>(impl_->shape[i]);
    }
    return true;
}

// ---- Element Access ----

Scalar& Tensor::at(const std::vector<std::size_t>& indices) {
    if (indices.size() != impl_->shape.size()) {
        throw std::out_of_range("Index rank mismatch");
    }
    std::int64_t pos = static_cast<std::int64_t>(impl_->offset);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= impl_->shape[i]) throw std::out_of_range("Index out of bounds");
        pos += static_cast<std::int64_t>(indices[i]) * impl_->strides[i];
    }
    return (*impl_->storage)[static_cast<std::size_t>(pos)];
}

Scalar Tensor::at(const std::vector<std::size_t>& indices) const {
    if (indices.size() != impl_->shape.size()) {
        throw std::out_of_range("Index rank mismatch");
    }
    std::int64_t pos = static_cast<std::int64_t>(impl_->offset);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= impl_->shape[i]) throw std::out_of_range("Index out of bounds");
        pos += static_cast<std::int64_t>(indices[i]) * impl_->strides[i];
    }
    return (*impl_->storage)[static_cast<std::size_t>(pos)];
}

Scalar Tensor::item() const {
    if (numel() != 1) throw std::invalid_argument("item() requires a 1-element tensor");
    return (*impl_->storage)[impl_->offset];
}

std::vector<Scalar> Tensor::to_vector() const {
    std::size_t n = numel();
    std::vector<Scalar> out(n);
    const Scalar* ptr = impl_->storage->data();
    if (is_contiguous()) {
        std::copy(ptr + impl_->offset, ptr + impl_->offset + n, out.begin());
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = ptr[flat_to_storage_offset(i, impl_->shape, impl_->strides, impl_->offset)];
        }
    }
    return out;
}

Scalar* Tensor::raw_data() {
    if (!is_contiguous()) throw std::runtime_error("raw_data() requires a contiguous tensor");
    return impl_->storage->data() + impl_->offset;
}

const Scalar* Tensor::raw_data() const {
    if (!is_contiguous()) throw std::runtime_error("raw_data() requires a contiguous tensor");
    return impl_->storage->data() + impl_->offset;
}

// ---- Autograd API ----

bool Tensor::requires_grad() const { return impl_->requires_grad; }
void Tensor::set_requires_grad(bool req) { impl_->requires_grad = req; }
Tensor Tensor::grad() const { return Tensor(impl_->grad); }
bool Tensor::has_grad() const { return impl_->grad != nullptr; }
void Tensor::zero_grad() { impl_->grad.reset(); }

Tensor Tensor::detach() const {
    auto out = make_impl(impl_->storage, impl_->shape, impl_->strides, impl_->offset, false);
    return Tensor(std::move(out));
}

void Tensor::backward() {
    if (!impl_->requires_grad) {
        throw std::runtime_error("Cannot call backward() on a tensor with requires_grad=false");
    }
    if (numel() != 1) {
        throw std::runtime_error("backward() can only be called on scalar (1-element) tensors");
    }

    // Build reverse topological ordering via DFS post-order.
    std::vector<std::shared_ptr<TensorImpl>> topo;
    std::unordered_set<TensorImpl*> visited;

    std::function<void(const std::shared_ptr<TensorImpl>&)> dfs =
        [&](const std::shared_ptr<TensorImpl>& node) {
            if (!node || visited.count(node.get())) return;
            visited.insert(node.get());
            for (const auto& parent : node->parents) {
                dfs(parent);
            }
            topo.push_back(node);
        };

    dfs(impl_);

    {
        NoGradGuard guard;
        impl_->grad = Tensor::ones(impl_->shape, false, device()).impl();
    }

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        if ((*it)->backward_fn) {
            (*it)->backward_fn();
        }
    }
}

// ---- Strided Views ----

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    auto data = to_vector();
    Tensor out = from_vector(std::move(data), impl_->shape, impl_->requires_grad, device());
    if (out.requires_grad()) {
        auto self_impl = impl_;
        auto out_impl = out.impl_;
        out_impl->parents = {self_impl};
        out_impl->backward_fn = [self_impl, out_impl]() {
            if (out_impl->grad) accumulate_grad(self_impl, Tensor(out_impl->grad));
        };
    }
    return out;
}

Tensor Tensor::reshape(std::vector<std::size_t> new_shape) const {
    if (compute_numel(new_shape) != numel()) {
        throw std::invalid_argument("reshape(): total number of elements must match");
    }
    Tensor base = is_contiguous() ? *this : contiguous();
    auto new_strides = compute_contiguous_strides(new_shape);
    auto out_impl = make_impl(base.impl_->storage, std::move(new_shape), std::move(new_strides),
                              base.impl_->offset, base.requires_grad());
    if (out_impl->requires_grad) {
        auto base_impl = base.impl_;
        out_impl->parents = {base_impl};
        out_impl->backward_fn = [base_impl, out_impl]() {
            if (!out_impl->grad) return;
            NoGradGuard guard;
            Tensor g = Tensor(out_impl->grad).reshape(base_impl->shape);
            accumulate_grad(base_impl, g);
        };
    }
    return Tensor(std::move(out_impl));
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
    if (dim0 >= ndim() || dim1 >= ndim()) {
        throw std::out_of_range("transpose(): dimension out of range");
    }
    auto new_shape = impl_->shape;
    auto new_strides = impl_->strides;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);

    // Zero-copy strided view sharing underlying Storage.
    auto out_impl = make_impl(impl_->storage, std::move(new_shape), std::move(new_strides),
                              impl_->offset, impl_->requires_grad);
    if (out_impl->requires_grad) {
        auto self_impl = impl_;
        out_impl->parents = {self_impl};
        out_impl->backward_fn = [self_impl, out_impl, dim0, dim1]() {
            if (!out_impl->grad) return;
            NoGradGuard guard;
            Tensor g = Tensor(out_impl->grad).transpose(dim0, dim1);
            accumulate_grad(self_impl, g);
        };
    }
    return Tensor(std::move(out_impl));
}

Tensor Tensor::T() const {
    if (ndim() != 2) throw std::invalid_argument("T() requires a 2D tensor");
    return transpose(0, 1);
}

Tensor Tensor::broadcast_to(const std::vector<std::size_t>& target_shape) const {
    if (target_shape.size() < ndim()) {
        throw std::invalid_argument("broadcast_to(): target rank is smaller than tensor rank");
    }
    std::size_t pad = target_shape.size() - ndim();
    std::vector<std::int64_t> new_strides(target_shape.size(), 0);

    for (std::size_t i = 0; i < ndim(); ++i) {
        std::size_t src_dim = impl_->shape[i];
        std::size_t dst_dim = target_shape[pad + i];
        if (src_dim == dst_dim) {
            new_strides[pad + i] = impl_->strides[i];
        } else if (src_dim == 1) {
            new_strides[pad + i] = 0;  // Zero-copy broadcast stride
        } else {
            throw std::invalid_argument("broadcast_to(): incompatible dimension");
        }
    }

    auto out_impl = make_impl(impl_->storage, target_shape, std::move(new_strides),
                              impl_->offset, impl_->requires_grad);
    if (out_impl->requires_grad) {
        auto self_impl = impl_;
        out_impl->parents = {self_impl};
        out_impl->backward_fn = [self_impl, out_impl]() {
            if (!out_impl->grad) return;
            NoGradGuard guard;
            Tensor g = unbroadcast(Tensor(out_impl->grad), self_impl->shape);
            accumulate_grad(self_impl, g);
        };
    }
    return Tensor(std::move(out_impl));
}

Tensor unbroadcast(const Tensor& grad, const std::vector<std::size_t>& target_shape) {
    NoGradGuard guard;
    Tensor g = grad;
    // Sum out leading dimensions added during broadcasting.
    while (g.ndim() > target_shape.size()) {
        g = g.sum(0, false);
    }
    // Sum along dimensions where target_shape[i] == 1 while preserving rank.
    for (std::size_t i = 0; i < target_shape.size(); ++i) {
        if (target_shape[i] == 1 && g.shape()[i] > 1) {
            g = g.sum(i, true);
        }
    }
    return g;
}

// ---- Element-wise Binary Ops ----

Tensor Tensor::operator+(const Tensor& other) const {
    Tensor out = binary_op_impl(*this, other, [](Scalar x, Scalar y) { return x + y; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto b = other.impl_;
        auto o = out.impl_;
        o->parents = {a, b};
        o->backward_fn = [a, b, o]() {
            if (!o->grad) return;
            Tensor g(o->grad);
            accumulate_grad(a, g);
            accumulate_grad(b, g);
        };
    }
    return out;
}

Tensor Tensor::operator-(const Tensor& other) const {
    Tensor out = binary_op_impl(*this, other, [](Scalar x, Scalar y) { return x - y; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto b = other.impl_;
        auto o = out.impl_;
        o->parents = {a, b};
        o->backward_fn = [a, b, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor g(o->grad);
            accumulate_grad(a, g);
            accumulate_grad(b, -g);
        };
    }
    return out;
}

Tensor Tensor::operator*(const Tensor& other) const {
    Tensor out = binary_op_impl(*this, other, [](Scalar x, Scalar y) { return x * y; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto b = other.impl_;
        auto o = out.impl_;
        o->parents = {a, b};
        o->backward_fn = [a, b, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor g(o->grad);
            if (a->requires_grad) accumulate_grad(a, g * Tensor(b));
            if (b->requires_grad) accumulate_grad(b, g * Tensor(a));
        };
    }
    return out;
}

Tensor Tensor::operator/(const Tensor& other) const {
    Tensor out = binary_op_impl(*this, other, [](Scalar x, Scalar y) { return x / y; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto b = other.impl_;
        auto o = out.impl_;
        o->parents = {a, b};
        o->backward_fn = [a, b, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor g(o->grad);
            Tensor tb(b);
            if (a->requires_grad) accumulate_grad(a, g / tb);
            if (b->requires_grad) {
                Tensor ta(a);
                accumulate_grad(b, -(g * ta) / (tb * tb));
            }
        };
    }
    return out;
}

Tensor Tensor::operator-() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return -x; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            accumulate_grad(a, -Tensor(o->grad));
        };
    }
    return out;
}

// ---- Scalar Ops ----

Tensor Tensor::operator+(Scalar s) const {
    return *this + Tensor::full({1}, s, false, device());
}

Tensor Tensor::operator-(Scalar s) const {
    return *this - Tensor::full({1}, s, false, device());
}

Tensor Tensor::operator*(Scalar s) const {
    return *this * Tensor::full({1}, s, false, device());
}

Tensor Tensor::operator/(Scalar s) const {
    return *this / Tensor::full({1}, s, false, device());
}

// ---- Unary Ops & Activations ----

Tensor Tensor::exp() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return std::exp(x); });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            accumulate_grad(a, Tensor(o->grad) * Tensor(o));
        };
    }
    return out;
}

Tensor Tensor::log() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return std::log(x); });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            accumulate_grad(a, Tensor(o->grad) / Tensor(a));
        };
    }
    return out;
}

Tensor Tensor::relu() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return x > 0.0f ? x : 0.0f; });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor mask = unary_op_impl(Tensor(a), [](Scalar x) { return x > 0.0f ? 1.0f : 0.0f; });
            accumulate_grad(a, Tensor(o->grad) * mask);
        };
    }
    return out;
}

Tensor Tensor::tanh() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return std::tanh(x); });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor y(o);
            Tensor ones = Tensor::ones(y.shape(), false, y.device());
            accumulate_grad(a, Tensor(o->grad) * (ones - y * y));
        };
    }
    return out;
}

Tensor Tensor::sigmoid() const {
    Tensor out = unary_op_impl(*this, [](Scalar x) { return 1.0f / (1.0f + std::exp(-x)); });
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor y(o);
            Tensor ones = Tensor::ones(y.shape(), false, y.device());
            accumulate_grad(a, Tensor(o->grad) * y * (ones - y));
        };
    }
    return out;
}

// ---- Reductions ----

Tensor Tensor::sum() const {
    auto vals = to_vector();
    Scalar total = std::accumulate(vals.begin(), vals.end(), 0.0f);
    bool req = requires_grad() && g_grad_enabled;
    Tensor out = from_vector({total}, {1}, req, device());
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Scalar g_val = Tensor(o->grad).item();
            accumulate_grad(a, Tensor::full(a->shape, g_val, false, a->storage->device()));
        };
    }
    return out;
}

Tensor Tensor::sum(std::size_t axis, bool keepdim) const {
    if (axis >= ndim()) throw std::out_of_range("sum(): axis out of range");

    std::vector<std::size_t> out_shape;
    for (std::size_t i = 0; i < ndim(); ++i) {
        if (i == axis) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(impl_->shape[i]);
        }
    }
    if (out_shape.empty()) out_shape.push_back(1);

    std::size_t out_n = compute_numel(out_shape);
    std::vector<Scalar> out_data(out_n, 0.0f);

    std::size_t outer = 1;
    for (std::size_t i = 0; i < axis; ++i) outer *= impl_->shape[i];
    std::size_t axis_len = impl_->shape[axis];
    std::size_t inner = 1;
    for (std::size_t i = axis + 1; i < ndim(); ++i) inner *= impl_->shape[i];

    auto src = to_vector();
    for (std::size_t o_idx = 0; o_idx < outer; ++o_idx) {
        for (std::size_t k = 0; k < axis_len; ++k) {
            for (std::size_t i_idx = 0; i_idx < inner; ++i_idx) {
                out_data[o_idx * inner + i_idx] += src[(o_idx * axis_len + k) * inner + i_idx];
            }
        }
    }

    bool req = requires_grad() && g_grad_enabled;
    Tensor out = from_vector(std::move(out_data), out_shape, req, device());
    if (out.requires_grad()) {
        auto a = impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o, axis, keepdim]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor g(o->grad);
            if (!keepdim) {
                auto expanded_shape = a->shape;
                expanded_shape[axis] = 1;
                g = g.reshape(expanded_shape);
            }
            accumulate_grad(a, g.broadcast_to(a->shape));
        };
    }
    return out;
}

Tensor Tensor::mean() const {
    return sum() / static_cast<Scalar>(numel());
}

Tensor Tensor::mean(std::size_t axis, bool keepdim) const {
    if (axis >= ndim()) throw std::out_of_range("mean(): axis out of range");
    return sum(axis, keepdim) / static_cast<Scalar>(impl_->shape[axis]);
}

// ---- Matrix Multiplication ----

Tensor Tensor::matmul(const Tensor& other) const {
    if (ndim() != 2 || other.ndim() != 2) {
        throw std::invalid_argument("matmul() currently supports 2D tensors");
    }
    std::size_t M = impl_->shape[0];
    std::size_t K = impl_->shape[1];
    std::size_t K2 = other.impl_->shape[0];
    std::size_t N = other.impl_->shape[1];
    if (K != K2) {
        throw std::invalid_argument("matmul(): inner dimensions must match");
    }

    Tensor a_c = contiguous();
    Tensor b_c = other.contiguous();
    std::vector<Scalar> out_data(M * N, 0.0f);
    kernels::matmul_tiled_omp(a_c.raw_data(), b_c.raw_data(), out_data.data(), M, K, N);

    bool req = (requires_grad() || other.requires_grad()) && g_grad_enabled;
    Tensor out = from_vector(std::move(out_data), {M, N}, req, device());
    if (out.requires_grad()) {
        auto a = impl_;
        auto b = other.impl_;
        auto o = out.impl_;
        o->parents = {a, b};
        o->backward_fn = [a, b, o]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Tensor g(o->grad);
            if (a->requires_grad) accumulate_grad(a, g.matmul(Tensor(b).T()));
            if (b->requires_grad) accumulate_grad(b, Tensor(a).T().matmul(g));
        };
    }
    return out;
}

// ---- Loss Functions ----

Tensor Tensor::mse_loss(const Tensor& pred, const Tensor& target) {
    Tensor diff = pred - target;
    return (diff * diff).mean();
}

Tensor Tensor::cross_entropy_loss(const Tensor& logits, const std::vector<std::size_t>& targets) {
    if (logits.ndim() != 2) {
        throw std::invalid_argument("cross_entropy_loss(): logits must be 2D [batch, classes]");
    }
    std::size_t B = logits.shape()[0];
    std::size_t C = logits.shape()[1];
    if (targets.size() != B) {
        throw std::invalid_argument("cross_entropy_loss(): targets size must match batch size");
    }

    Tensor x = logits.contiguous();
    const Scalar* x_ptr = x.raw_data();

    // Numerically stable log-softmax + NLL loss.
    std::vector<Scalar> probs(B * C);
    Scalar total_loss = 0.0f;

    for (std::size_t b = 0; b < B; ++b) {
        if (targets[b] >= C) throw std::out_of_range("cross_entropy_loss(): target class out of range");
        const Scalar* row = x_ptr + b * C;
        Scalar max_val = row[0];
        for (std::size_t c = 1; c < C; ++c) max_val = std::max(max_val, row[c]);

        Scalar sum_exp = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            Scalar e = std::exp(row[c] - max_val);
            probs[b * C + c] = e;
            sum_exp += e;
        }
        for (std::size_t c = 0; c < C; ++c) {
            probs[b * C + c] /= sum_exp;
        }
        Scalar log_prob = (row[targets[b]] - max_val) - std::log(sum_exp);
        total_loss -= log_prob;
    }

    Scalar mean_loss = total_loss / static_cast<Scalar>(B);
    bool req = logits.requires_grad() && g_grad_enabled;
    Tensor out = from_vector({mean_loss}, {1}, req, logits.device());

    if (out.requires_grad()) {
        auto a = logits.impl_;
        auto o = out.impl_;
        o->parents = {a};
        o->backward_fn = [a, o, probs = std::move(probs), targets, B, C]() {
            if (!o->grad) return;
            NoGradGuard guard;
            Scalar upstream = Tensor(o->grad).item() / static_cast<Scalar>(B);
            std::vector<Scalar> dlogits(B * C);
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t c = 0; c < C; ++c) {
                    Scalar indicator = (c == targets[b]) ? 1.0f : 0.0f;
                    dlogits[b * C + c] = (probs[b * C + c] - indicator) * upstream;
                }
            }
            accumulate_grad(a, Tensor::from_vector(std::move(dlogits), {B, C}, false, a->storage->device()));
        };
    }
    return out;
}

}  // namespace tensora
