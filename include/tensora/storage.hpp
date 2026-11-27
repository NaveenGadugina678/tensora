#pragma once

#include "tensora/device.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace tensora {

// Reference-counted contiguous buffer backing one or more strided Tensor views.
class Storage {
public:
    explicit Storage(std::size_t size, Scalar fill_value = 0.0f, Device device = Device::cpu());
    explicit Storage(std::vector<Scalar> data, Device device = Device::cpu());

    Scalar* data() { return data_.data(); }
    const Scalar* data() const { return data_.data(); }

    std::size_t size() const { return data_.size(); }
    const Device& device() const { return device_; }

    Scalar& operator[](std::size_t idx) { return data_[idx]; }
    const Scalar& operator[](std::size_t idx) const { return data_[idx]; }

    std::shared_ptr<Storage> clone() const;

private:
    std::vector<Scalar> data_;
    Device device_;
};

}  // namespace tensora
