#pragma once

#include <functional>

namespace rocprim {
template <class T = void> struct plus : std::plus<T> {};
} // namespace rocprim
