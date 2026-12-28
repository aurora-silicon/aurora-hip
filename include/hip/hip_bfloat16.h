#pragma once

#include <cstdint>
#include <type_traits>

struct __hip_bfloat16_raw {
    unsigned short x;
};

// BF16 has the exponent width of float and seven explicit fraction bits.
// Keep its raw bits in a two-byte object on hosts without native BF16.
struct hip_bfloat16 {
    std::uint16_t data;
    hip_bfloat16() = default;
    constexpr hip_bfloat16(float value) : data(round(__builtin_bit_cast(std::uint32_t, value))) {}
    constexpr hip_bfloat16(const __hip_bfloat16_raw& raw) : data(raw.x) {}
    // Narrow through float with a sticky low bit. A plain conversion would
    // round twice and could move a value just off a BF16 tie onto it.
    template <class T,
              std::enable_if_t<std::is_arithmetic_v<T> && !std::is_same_v<T, float>, int> = 0>
    constexpr hip_bfloat16(T value) : data(0) {
        const long double wide = value;
        const float nearest = static_cast<float>(wide);
        std::uint32_t bits = __builtin_bit_cast(std::uint32_t, nearest);
        if (wide == wide && nearest != wide) {
            if (wide < 0 ? nearest < wide : nearest > wide) --bits;
            bits |= 1;
        }
        data = round(bits);
    }
    static constexpr hip_bfloat16 round_to_bfloat16(float value) { return value; }

    constexpr operator float() const { return __builtin_bit_cast(float, std::uint32_t(data) << 16); }
    constexpr operator __hip_bfloat16_raw() const { return {data}; }

    constexpr hip_bfloat16& operator+=(hip_bfloat16 x) { return *this = float(*this) + float(x); }
    constexpr hip_bfloat16& operator-=(hip_bfloat16 x) { return *this = float(*this) - float(x); }
    constexpr hip_bfloat16& operator*=(hip_bfloat16 x) { return *this = float(*this) * float(x); }
    constexpr hip_bfloat16& operator/=(hip_bfloat16 x) { return *this = float(*this) / float(x); }
    constexpr hip_bfloat16& operator++() { return *this = float(*this) + 1.0f; }
    constexpr hip_bfloat16& operator--() { return *this = float(*this) - 1.0f; }
    constexpr hip_bfloat16 operator++(int) {
        hip_bfloat16 old = *this;
        ++*this;
        return old;
    }
    constexpr hip_bfloat16 operator--(int) {
        hip_bfloat16 old = *this;
        --*this;
        return old;
    }
    constexpr hip_bfloat16 operator+() const { return *this; }
    constexpr hip_bfloat16 operator-() const {
        return __hip_bfloat16_raw{static_cast<unsigned short>(data ^ 0x8000u)};
    }

    // Two BF16 operands round to BF16. Mixed operands use the conversion to
    // float and built-in arithmetic. Templates let a program's own operators
    // take precedence.
#define AURORA_BF16_OP(op, type) \
    template <class T, std::enable_if_t<std::is_same_v<T, hip_bfloat16>, int> = 0> \
    friend constexpr type operator op(T a, T b) { return float(a) op float(b); }
    AURORA_BF16_OP(+, hip_bfloat16)
    AURORA_BF16_OP(-, hip_bfloat16)
    AURORA_BF16_OP(*, hip_bfloat16)
    AURORA_BF16_OP(/, hip_bfloat16)
    AURORA_BF16_OP(==, bool)
    AURORA_BF16_OP(!=, bool)
    AURORA_BF16_OP(<, bool)
    AURORA_BF16_OP(<=, bool)
    AURORA_BF16_OP(>, bool)
    AURORA_BF16_OP(>=, bool)
#undef AURORA_BF16_OP

  private:
    static constexpr std::uint16_t round(std::uint32_t bits) {
        // Keep NaNs quiet even when only discarded payload bits were set.
        if ((bits & 0x7fffffffu) > 0x7f800000u)
            return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
        return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
};
static_assert(sizeof(hip_bfloat16) == 2 && alignof(hip_bfloat16) == 2);
static_assert(std::is_trivially_copyable_v<hip_bfloat16> && std::is_trivial_v<hip_bfloat16>);
