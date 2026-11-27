#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace tensora {

using Scalar = float;

enum class DeviceType {
    CPU,
    CUDA  // Reserved for future GPU backend extension
};

struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;

    static Device cpu() { return Device{DeviceType::CPU, 0}; }

    bool is_cpu() const { return type == DeviceType::CPU; }

    std::string str() const {
        if (type == DeviceType::CPU) return "cpu";
        return "cuda:" + std::to_string(index);
    }

    bool operator==(const Device& other) const {
        return type == other.type && index == other.index;
    }

    bool operator!=(const Device& other) const { return !(*this == other); }
};

inline void check_cpu(const Device& dev, const std::string& op_name) {
    if (!dev.is_cpu()) {
        throw std::runtime_error(op_name + ": only CPU device is currently implemented (got " + dev.str() + ")");
    }
}

}  // namespace tensora
