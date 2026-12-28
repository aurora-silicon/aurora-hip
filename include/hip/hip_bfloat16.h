#pragma once

#include <cstdint>
#include <cstring>

// BF16 has the exponent width of float and seven explicit fraction bits.
// Keep its raw bits in a two-byte object on hosts without native BF16.
struct hip_bfloat16 {
    std::uint16_t data;
    hip_bfloat16() = default;
    explicit hip_bfloat16(float value) {
        std::uint32_t bits;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
            // Keep NaNs quiet even when only discarded payload bits were set.
            data = static_cast<std::uint16_t>((bits >> 16) | 0x40u);
        } else {
            data = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
    }
    operator float() const {
        std::uint32_t bits = std::uint32_t(data) << 16;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
};
static_assert(sizeof(hip_bfloat16) == 2 && alignof(hip_bfloat16) == 2);
