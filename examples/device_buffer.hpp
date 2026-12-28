#pragma once

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

template<class T> struct Buffer {
    T* ptr{};
    explicit Buffer(size_t n) { if (n) CHECK(hipMalloc(&ptr, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& x) : Buffer(x.size()) {
        CHECK(hipMemcpy(ptr, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) CHECK(hipFree(ptr)); }
};
