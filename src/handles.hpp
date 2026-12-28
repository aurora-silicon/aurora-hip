#pragma once

#include <atomic>
#include <cstdint>
#include <new>
#include <type_traits>

namespace aurora {
// Opaque handles are registry keys, never addresses to dereference. Use
// one sequence across types and leave low values free for special handles.
// On exhaustion, preserve the zero sentinel rather than reusing a stale ID.
inline std::atomic<uintptr_t> nextHandle{0x10000};

template <class T> T newHandle() {
    static_assert(std::is_pointer_v<T>);
    auto id = nextHandle.load(std::memory_order_relaxed);
    while (id) {
        if (nextHandle.compare_exchange_weak(id, id + 1, std::memory_order_relaxed))
            return reinterpret_cast<T>(id);
    }
    throw std::bad_alloc{};
}
} // namespace aurora
