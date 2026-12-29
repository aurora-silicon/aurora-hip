#pragma once

#include <pybind11/pybind11.h>

namespace ta {
void register_jit_module(pybind11::module_& m);
}
