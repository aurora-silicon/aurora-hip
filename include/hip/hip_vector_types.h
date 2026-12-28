#pragma once

#include <cstddef>
#include <type_traits>
#include <utility>

// Match the std430 element layout used by our Vulkan storage buffers, and
// ROCm's device definitions under Clang. Three-component vectors stay packed.
// `data` aliases the named components for runtime indexing. Only the named
// components are readable in constant expressions.
namespace aurora::vec {
template <class T, unsigned N> struct storage;

template <class T> struct storage<T, 1> {
    union {
        struct { T x; };
        T data[1];
    };
    storage() = default;
    constexpr explicit storage(T x) : x(x) {}
    template <class F> constexpr void zip(const storage& v, F f) { f(x, v.x); }
};
template <class T> struct alignas(2 * sizeof(T)) storage<T, 2> {
    union {
        struct { T x, y; };
        T data[2];
    };
    storage() = default;
    constexpr explicit storage(T x, T y = T()) : x(x), y(y) {}
    template <class F> constexpr void zip(const storage& v, F f) {
        f(x, v.x);
        f(y, v.y);
    }
};
template <class T> struct storage<T, 3> {
    union {
        struct { T x, y, z; };
        T data[3];
    };
    storage() = default;
    constexpr explicit storage(T x, T y = T(), T z = T()) : x(x), y(y), z(z) {}
    template <class F> constexpr void zip(const storage& v, F f) {
        f(x, v.x);
        f(y, v.y);
        f(z, v.z);
    }
};
template <class T> struct alignas(4 * sizeof(T)) storage<T, 4> {
    union {
        struct { T x, y, z, w; };
        T data[4];
    };
    storage() = default;
    constexpr explicit storage(T x, T y = T(), T z = T(), T w = T()) : x(x), y(y), z(z), w(w) {}
    template <class F> constexpr void zip(const storage& v, F f) {
        f(x, v.x);
        f(y, v.y);
        f(z, v.z);
        f(w, v.w);
    }
};

template <class T, class U>
using scalar = std::enable_if_t<std::is_convertible_v<U, T>, int>;
template <class T> using integral = std::enable_if_t<std::is_integral_v<T>, int>;
} // namespace aurora::vec

template <typename T, unsigned int rank> struct HIP_vector_type : aurora::vec::storage<T, rank> {
    using base = aurora::vec::storage<T, rank>;
    using value_type = T;
#ifdef __HIP_DEVICE_COMPILE__
    using Native_vec_ = T __attribute__((ext_vector_type(rank)));
#endif

    HIP_vector_type() = default;
    // One value sets x and clears the rest. Keep it explicit so a scalar never
    // selects a vector overload, but accept partial initializer lists.
    template <class U, aurora::vec::scalar<T, U> = 0>
    constexpr explicit HIP_vector_type(U x) : base(static_cast<T>(x)) {}
    template <class U, class V, class... W,
              std::enable_if_t<sizeof...(W) + 2 <= rank && std::is_convertible_v<U, T> &&
                                   std::is_convertible_v<V, T> &&
                                   (std::is_convertible_v<W, T> && ...), int> = 0>
    constexpr HIP_vector_type(U x, V y, W... rest)
        : base(static_cast<T>(x), static_cast<T>(y), static_cast<T>(rest)...) {}

    static constexpr HIP_vector_type splat(T value) {
        HIP_vector_type v{};
        v.zip(v, [value](T& a, T) { a = value; });
        return v;
    }

    T& operator[](std::size_t i) { return this->data[i]; }
    const T& operator[](std::size_t i) const { return this->data[i]; }

    // Structured bindings. The language's own decomposition does not see
    // through the union that provides `data`.
    template <std::size_t I> constexpr T& get() { return component<I>(*this); }
    template <std::size_t I> constexpr const T& get() const { return component<I>(*this); }

    constexpr HIP_vector_type& operator++() { return *this += splat(T(1)); }
    constexpr HIP_vector_type& operator--() { return *this -= splat(T(1)); }
    constexpr HIP_vector_type operator++(int) {
        HIP_vector_type old = *this;
        ++*this;
        return old;
    }
    constexpr HIP_vector_type operator--(int) {
        HIP_vector_type old = *this;
        --*this;
        return old;
    }
    template <class U = T, std::enable_if_t<std::is_signed_v<U>, int> = 0>
    constexpr HIP_vector_type operator-() const {
        HIP_vector_type v = *this;
        v.zip(v, [](T& a, T b) { a = static_cast<T>(-b); });
        return v;
    }
    template <class U = T, aurora::vec::integral<U> = 0>
    constexpr HIP_vector_type operator~() const {
        HIP_vector_type v = *this;
        v.zip(v, [](T& a, T b) { a = static_cast<T>(~b); });
        return v;
    }

#define AURORA_VECTOR_ASSIGN(op, ...) \
    template <class S = T __VA_ARGS__> \
    constexpr HIP_vector_type& operator op##=(const HIP_vector_type& v) { \
        this->zip(v, [](T& a, T b) { a = static_cast<T>(a op b); }); \
        return *this; \
    } \
    template <class U, class S = T, aurora::vec::scalar<T, U> = 0 __VA_ARGS__> \
    constexpr HIP_vector_type& operator op##=(U value) { \
        return *this op##= splat(static_cast<T>(value)); \
    }
#define AURORA_VECTOR_INTEGRAL , aurora::vec::integral<S> = 0
    AURORA_VECTOR_ASSIGN(+)
    AURORA_VECTOR_ASSIGN(-)
    AURORA_VECTOR_ASSIGN(*)
    AURORA_VECTOR_ASSIGN(/)
    AURORA_VECTOR_ASSIGN(%, AURORA_VECTOR_INTEGRAL)
    AURORA_VECTOR_ASSIGN(&, AURORA_VECTOR_INTEGRAL)
    AURORA_VECTOR_ASSIGN(|, AURORA_VECTOR_INTEGRAL)
    AURORA_VECTOR_ASSIGN(^, AURORA_VECTOR_INTEGRAL)
    AURORA_VECTOR_ASSIGN(<<, AURORA_VECTOR_INTEGRAL)
    AURORA_VECTOR_ASSIGN(>>, AURORA_VECTOR_INTEGRAL)
#undef AURORA_VECTOR_ASSIGN

  private:
    template <std::size_t I, class V> static constexpr auto& component(V& v) {
        static_assert(I < rank);
        if constexpr (I == 0) return v.x;
        else if constexpr (I == 1) return v.y;
        else if constexpr (I == 2) return v.z;
        else return v.w;
    }
};

template <class T, unsigned N>
struct std::tuple_size<HIP_vector_type<T, N>> : std::integral_constant<std::size_t, N> {};
template <std::size_t I, class T, unsigned N> struct std::tuple_element<I, HIP_vector_type<T, N>> {
    using type = T;
};

// Namespace-scope templates leave precedence to a program's own operators on
// float2, float3 etc.
#define AURORA_VECTOR_BINARY(op, ...) \
    template <class T, unsigned N __VA_ARGS__> \
    constexpr HIP_vector_type<T, N> operator op(const HIP_vector_type<T, N>& a, \
                                                const HIP_vector_type<T, N>& b) { \
        HIP_vector_type<T, N> v = a; \
        return v op##= b; \
    } \
    template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0 __VA_ARGS__> \
    constexpr HIP_vector_type<T, N> operator op(const HIP_vector_type<T, N>& a, U b) { \
        HIP_vector_type<T, N> v = a; \
        return v op##= b; \
    } \
    template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0 __VA_ARGS__> \
    constexpr HIP_vector_type<T, N> operator op(U a, const HIP_vector_type<T, N>& b) { \
        auto v = HIP_vector_type<T, N>::splat(static_cast<T>(a)); \
        return v op##= b; \
    }
#undef AURORA_VECTOR_INTEGRAL
#define AURORA_VECTOR_INTEGRAL , aurora::vec::integral<T> = 0
AURORA_VECTOR_BINARY(+)
AURORA_VECTOR_BINARY(-)
AURORA_VECTOR_BINARY(*)
AURORA_VECTOR_BINARY(/)
AURORA_VECTOR_BINARY(%, AURORA_VECTOR_INTEGRAL)
AURORA_VECTOR_BINARY(&, AURORA_VECTOR_INTEGRAL)
AURORA_VECTOR_BINARY(|, AURORA_VECTOR_INTEGRAL)
AURORA_VECTOR_BINARY(^, AURORA_VECTOR_INTEGRAL)
AURORA_VECTOR_BINARY(<<, AURORA_VECTOR_INTEGRAL)
AURORA_VECTOR_BINARY(>>, AURORA_VECTOR_INTEGRAL)
#undef AURORA_VECTOR_BINARY
#undef AURORA_VECTOR_INTEGRAL

template <class T, unsigned N>
constexpr bool operator==(const HIP_vector_type<T, N>& a, const HIP_vector_type<T, N>& b) {
    bool equal = true;
    HIP_vector_type<T, N> v = a;
    v.zip(b, [&equal](T& x, T y) { equal &= x == y; });
    return equal;
}
template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0>
constexpr bool operator==(const HIP_vector_type<T, N>& a, U b) {
    return a == HIP_vector_type<T, N>::splat(static_cast<T>(b));
}
template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0>
constexpr bool operator==(U a, const HIP_vector_type<T, N>& b) {
    return HIP_vector_type<T, N>::splat(static_cast<T>(a)) == b;
}
template <class T, unsigned N>
constexpr bool operator!=(const HIP_vector_type<T, N>& a, const HIP_vector_type<T, N>& b) {
    return !(a == b);
}
template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0>
constexpr bool operator!=(const HIP_vector_type<T, N>& a, U b) { return !(a == b); }
template <class T, unsigned N, class U, aurora::vec::scalar<T, U> = 0>
constexpr bool operator!=(U a, const HIP_vector_type<T, N>& b) { return !(a == b); }

#define AURORA_VECTOR_TYPES(name, T) \
    using name##1 = HIP_vector_type<T, 1>; \
    using name##2 = HIP_vector_type<T, 2>; \
    using name##3 = HIP_vector_type<T, 3>; \
    using name##4 = HIP_vector_type<T, 4>; \
    constexpr name##1 make_##name##1(T x) { return name##1(x); } \
    constexpr name##2 make_##name##2(T x, T y) { return {x, y}; } \
    constexpr name##3 make_##name##3(T x, T y, T z) { return {x, y, z}; } \
    constexpr name##4 make_##name##4(T x, T y, T z, T w) { return {x, y, z, w}; } \
    static_assert(std::is_trivial_v<name##4> && std::is_standard_layout_v<name##4>); \
    static_assert(sizeof(name##1) == sizeof(T) && sizeof(name##2) == 2 * sizeof(T)); \
    static_assert(sizeof(name##3) == 3 * sizeof(T) && sizeof(name##4) == 4 * sizeof(T));
AURORA_VECTOR_TYPES(char, signed char)
AURORA_VECTOR_TYPES(uchar, unsigned char)
AURORA_VECTOR_TYPES(short, short)
AURORA_VECTOR_TYPES(ushort, unsigned short)
AURORA_VECTOR_TYPES(int, int)
AURORA_VECTOR_TYPES(uint, unsigned)
AURORA_VECTOR_TYPES(long, long)
AURORA_VECTOR_TYPES(ulong, unsigned long)
AURORA_VECTOR_TYPES(longlong, long long)
AURORA_VECTOR_TYPES(ulonglong, unsigned long long)
AURORA_VECTOR_TYPES(float, float)
AURORA_VECTOR_TYPES(double, double)
#undef AURORA_VECTOR_TYPES
