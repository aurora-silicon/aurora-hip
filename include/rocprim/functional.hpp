#pragma once

#include <functional>

namespace rocprim {
template <class T = void> struct plus : std::plus<T> {};
template <class T = void> struct equal_to : std::equal_to<T> {};

template <class T = void> struct minimum {
    constexpr T operator()(const T& a, const T& b) const { return a < b ? a : b; }
};
template <> struct minimum<void> {
    template <class T> constexpr T operator()(const T& a, const T& b) const {
        return a < b ? a : b;
    }
};

template <class T = void> struct maximum {
    constexpr T operator()(const T& a, const T& b) const { return a < b ? b : a; }
};
template <> struct maximum<void> {
    template <class T> constexpr T operator()(const T& a, const T& b) const {
        return a < b ? b : a;
    }
};
} // namespace rocprim
