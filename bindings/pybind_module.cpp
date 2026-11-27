#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "tensora/nn.hpp"
#include "tensora/tensor.hpp"

namespace py = pybind11;
using namespace tensora;

PYBIND11_MODULE(_tensora, m) {
    m.doc() = "Tensora: C++20 strided Tensor and reverse-mode Autograd engine";

    py::class_<Tensor>(m, "Tensor")
        .def_static("from_list", &Tensor::from_vector,
                    py::arg("data"), py::arg("shape"), py::arg("requires_grad") = false,
                    py::arg("device") = Device::cpu())
        .def_static("zeros", &Tensor::zeros,
                    py::arg("shape"), py::arg("requires_grad") = false,
                    py::arg("device") = Device::cpu())
        .def_static("ones", &Tensor::ones,
                    py::arg("shape"), py::arg("requires_grad") = false,
                    py::arg("device") = Device::cpu())
        .def_static("randn", &Tensor::randn,
                    py::arg("shape"), py::arg("mean") = 0.0f, py::arg("stddev") = 1.0f,
                    py::arg("seed") = 42, py::arg("requires_grad") = false,
                    py::arg("device") = Device::cpu())
        .def_property_readonly("shape", &Tensor::shape)
        .def_property_readonly("strides", &Tensor::strides)
        .def_property_readonly("ndim", &Tensor::ndim)
        .def_property_readonly("numel", &Tensor::numel)
        .def_property_readonly("is_contiguous", &Tensor::is_contiguous)
        .def_property("requires_grad", &Tensor::requires_grad, &Tensor::set_requires_grad)
        .def("grad", &Tensor::grad)
        .def("zero_grad", &Tensor::zero_grad)
        .def("backward", &Tensor::backward)
        .def("item", &Tensor::item)
        .def("to_list", &Tensor::to_vector)
        .def("contiguous", &Tensor::contiguous)
        .def("reshape", &Tensor::reshape)
        .def("transpose", &Tensor::transpose)
        .def("T", &Tensor::T)
        .def("broadcast_to", &Tensor::broadcast_to)
        .def("matmul", &Tensor::matmul)
        .def("exp", &Tensor::exp)
        .def("log", &Tensor::log)
        .def("relu", &Tensor::relu)
        .def("tanh", &Tensor::tanh)
        .def("sigmoid", &Tensor::sigmoid)
        .def("sum", static_cast<Tensor (Tensor::*)() const>(&Tensor::sum))
        .def("mean", static_cast<Tensor (Tensor::*)() const>(&Tensor::mean))
        .def("__add__", static_cast<Tensor (Tensor::*)(const Tensor&) const>(&Tensor::operator+))
        .def("__sub__", static_cast<Tensor (Tensor::*)(const Tensor&) const>(&Tensor::operator-))
        .def("__mul__", static_cast<Tensor (Tensor::*)(const Tensor&) const>(&Tensor::operator*))
        .def("__truediv__", static_cast<Tensor (Tensor::*)(const Tensor&) const>(&Tensor::operator/))
        .def("__neg__", &Tensor::operator-);

    py::class_<nn::MLP>(m, "MLP")
        .def(py::init<const std::vector<std::size_t>&, std::uint64_t>(),
             py::arg("layer_sizes"), py::arg("seed") = 42)
        .def("forward", &nn::MLP::forward)
        .def("parameters", &nn::MLP::parameters);

    py::class_<nn::Adam>(m, "Adam")
        .def(py::init<std::vector<Tensor>, Scalar, Scalar, Scalar, Scalar>(),
             py::arg("params"), py::arg("lr") = 1e-3f, py::arg("beta1") = 0.9f,
             py::arg("beta2") = 0.999f, py::arg("eps") = 1e-8f)
        .def("zero_grad", &nn::Adam::zero_grad)
        .def("step", &nn::Adam::step);
}
