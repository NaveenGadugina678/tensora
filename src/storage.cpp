#include "tensora/storage.hpp"

namespace tensora {

Storage::Storage(std::size_t size, Scalar fill_value, Device device)
    : data_(size, fill_value), device_(device) {
    check_cpu(device_, "Storage");
}

Storage::Storage(std::vector<Scalar> data, Device device)
    : data_(std::move(data)), device_(device) {
    check_cpu(device_, "Storage");
}

std::shared_ptr<Storage> Storage::clone() const {
    return std::make_shared<Storage>(data_, device_);
}

}  // namespace tensora
