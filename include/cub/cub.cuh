// SPDX-License-Identifier: MIT
#pragma once

// Header-only, BDA-native CUDA CUB compatibility layer for Aurora HIP.
// Implements DeviceScan, DeviceRadixSort, DeviceReduce, BlockReduce and
// BlockScan in namespace cub without external library dependencies so CUDA
// translation units including <cub/cub.cuh> compile and link cleanly under
// hipcc --clang-spv.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cub {

struct Sum {
    template <class T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return a + b;
    }
};

struct Min {
    template <class T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return b < a ? b : a;
    }
};

struct Max {
    template <class T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return a < b ? b : a;
    }
};

enum BlockReduceAlgorithm {
    BLOCK_REDUCE_RAKING = 0,
    BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY = 1,
    BLOCK_REDUCE_WARP_REDUCTIONS = 2,
};

enum BlockScanAlgorithm {
    BLOCK_SCAN_RAKING = 0,
    BLOCK_SCAN_RAKING_MEMOIZE = 1,
    BLOCK_SCAN_WARP_SCANS = 2,
};

namespace detail {

inline constexpr uint32_t kScanBlock = 256u;
inline constexpr uint32_t kReduceBlock = 256u;
inline constexpr uint32_t kRadixBlock = 256u;
inline constexpr size_t kMinTempBytes = 16u;

inline constexpr size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

inline constexpr uint32_t prevPow2(uint32_t n) {
    uint32_t p = 1u;
    while ((p << 1u) <= n) p <<= 1u;
    return p;
}

inline dim3 grid2d(uint64_t blocks) {
    if (blocks <= 65535ull) return dim3(static_cast<unsigned>(blocks), 1u, 1u);
    uint64_t rows = (blocks + 65534ull) / 65535ull;
    uint64_t cols = (blocks + rows - 1ull) / rows;
    return dim3(static_cast<unsigned>(cols), static_cast<unsigned>(rows), 1u);
}

inline size_t scanTempBytes(uint64_t count, size_t elemSize) {
    size_t total = 0;
    uint64_t blocks = (count + kScanBlock - 1ull) / kScanBlock;
    while (blocks > 1ull) {
        size_t levelBytes = alignUp(static_cast<size_t>(blocks) * elemSize, 16u);
        total += 2u * levelBytes;
        blocks = (blocks + kScanBlock - 1ull) / kScanBlock;
    }
    return total > kMinTempBytes ? total : kMinTempBytes;
}

inline size_t reduceTempBytes(uint64_t count, size_t elemSize) {
    size_t total = 0;
    uint64_t blocks = (count + (2ull * kReduceBlock) - 1ull) / (2ull * kReduceBlock);
    while (blocks > 1ull) {
        total += alignUp(static_cast<size_t>(blocks) * elemSize, 16u);
        blocks = (blocks + (2ull * kReduceBlock) - 1ull) / (2ull * kReduceBlock);
    }
    return total > kMinTempBytes ? total : kMinTempBytes;
}

// ---- DeviceScan kernels ----
// Hillis-Steele inclusive scan preserves strict left-to-right operand order
// `op(left, right)` so non-commutative monoids (such as DFA composition) and
// non-identity initial values are handled accurately, including in-place
// (`d_in == d_out`).

template <class InIter, class OutIter, class T, class ScanOp>
__global__ void k_scan_single_exclusive(InIter d_in, OutIter d_out, ScanOp op, T init,
                                        uint32_t count) {
    __shared__ T s[kScanBlock];
    uint32_t tid = threadIdx.x;
    if (tid < count) s[tid] = static_cast<T>(d_in[tid]);
    __syncthreads();
    for (uint32_t stride = 1u; stride < kScanBlock; stride <<= 1u) {
        T val{};
        if (tid >= stride && tid < count) {
            val = op(s[tid - stride], s[tid]);
        }
        __syncthreads();
        if (tid >= stride && tid < count) {
            s[tid] = val;
        }
        __syncthreads();
    }
    if (tid == 0u && count > 0u) {
        d_out[0] = init;
    } else if (tid < count) {
        d_out[tid] = op(init, s[tid - 1u]);
    }
}

template <class InIter, class OutIter, class T, class ScanOp>
__global__ void k_scan_single_inclusive(InIter d_in, OutIter d_out, ScanOp op, uint32_t count) {
    __shared__ T s[kScanBlock];
    uint32_t tid = threadIdx.x;
    if (tid < count) s[tid] = static_cast<T>(d_in[tid]);
    __syncthreads();
    for (uint32_t stride = 1u; stride < kScanBlock; stride <<= 1u) {
        T val{};
        if (tid >= stride && tid < count) {
            val = op(s[tid - stride], s[tid]);
        }
        __syncthreads();
        if (tid >= stride && tid < count) {
            s[tid] = val;
        }
        __syncthreads();
    }
    if (tid < count) {
        d_out[tid] = s[tid];
    }
}

template <class InIter, class OutIter, class T, class ScanOp>
__global__ void k_scan_pass1(InIter d_in, OutIter d_out, T* d_block_totals, ScanOp op,
                             uint64_t count, uint64_t num_blocks, uint32_t exclusive) {
    __shared__ T s[kScanBlock];
    uint64_t bid = static_cast<uint64_t>(blockIdx.x) +
                   static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockIdx.y);
    if (bid >= num_blocks) return;
    uint64_t base = bid * kScanBlock;
    uint32_t tile_len = (count - base < kScanBlock)
                            ? static_cast<uint32_t>(count - base)
                            : kScanBlock;
    uint32_t tid = threadIdx.x;
    if (tid < tile_len) s[tid] = static_cast<T>(d_in[base + tid]);
    __syncthreads();
    for (uint32_t stride = 1u; stride < kScanBlock; stride <<= 1u) {
        T val{};
        if (tid >= stride && tid < tile_len) {
            val = op(s[tid - stride], s[tid]);
        }
        __syncthreads();
        if (tid >= stride && tid < tile_len) {
            s[tid] = val;
        }
        __syncthreads();
    }
    if (tid == tile_len - 1u) {
        d_block_totals[bid] = s[tid];
    }
    if (exclusive) {
        if (tid > 0u && tid < tile_len) {
            d_out[base + tid] = s[tid - 1u];
        }
    } else {
        if (tid < tile_len) {
            d_out[base + tid] = s[tid];
        }
    }
}

template <class OutIter, class T, class ScanOp>
__global__ void k_scan_pass3(OutIter d_out, const T* d_block_prefixes, ScanOp op,
                             uint64_t count, uint64_t num_blocks, uint32_t exclusive) {
    uint64_t bid = static_cast<uint64_t>(blockIdx.x) +
                   static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockIdx.y);
    if (bid >= num_blocks) return;
    uint64_t base = bid * kScanBlock;
    uint32_t tile_len = (count - base < kScanBlock)
                            ? static_cast<uint32_t>(count - base)
                            : kScanBlock;
    uint32_t tid = threadIdx.x;
    if (tid >= tile_len) return;
    if (exclusive) {
        T prefix = d_block_prefixes[bid];
        if (tid == 0u) {
            d_out[base] = prefix;
        } else {
            d_out[base + tid] = op(prefix, static_cast<T>(d_out[base + tid]));
        }
    } else {
        if (bid > 0ull) {
            T prefix = d_block_prefixes[bid - 1ull];
            d_out[base + tid] = op(prefix, static_cast<T>(d_out[base + tid]));
        }
    }
}

template <class InIter, class OutIter, class T, class ScanOp>
inline hipError_t launchExclusiveScan(void* d_temp, size_t temp_bytes, InIter d_in, OutIter d_out,
                                      ScanOp op, T init, uint64_t count, hipStream_t stream) {
    if (count == 0ull) return hipSuccess;
    uint64_t num_blocks = (count + kScanBlock - 1ull) / kScanBlock;
    if (num_blocks == 1ull) {
        k_scan_single_exclusive<InIter, OutIter, T, ScanOp>
            <<<dim3(1u, 1u, 1u), dim3(kScanBlock, 1u, 1u), 0, stream>>>(
                d_in, d_out, op, init, static_cast<uint32_t>(count));
        return hipGetLastError();
    }
    size_t levelBytes = alignUp(static_cast<size_t>(num_blocks) * sizeof(T), 16u);
    if (temp_bytes < 2u * levelBytes) return hipErrorInvalidValue;
    auto* bytes = static_cast<uint8_t*>(d_temp);
    auto* d_totals = reinterpret_cast<T*>(bytes);
    auto* d_prefixes = reinterpret_cast<T*>(bytes + levelBytes);
    void* next_temp = bytes + 2u * levelBytes;
    size_t next_bytes = temp_bytes - 2u * levelBytes;

    dim3 grid = grid2d(num_blocks);
    k_scan_pass1<InIter, OutIter, T, ScanOp><<<grid, dim3(kScanBlock, 1u, 1u), 0, stream>>>(
        d_in, d_out, d_totals, op, count, num_blocks, 1u);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    err = launchExclusiveScan<const T*, T*, T, ScanOp>(
        next_temp, next_bytes, d_totals, d_prefixes, op, init, num_blocks, stream);
    if (err != hipSuccess) return err;

    k_scan_pass3<OutIter, T, ScanOp><<<grid, dim3(kScanBlock, 1u, 1u), 0, stream>>>(
        d_out, d_prefixes, op, count, num_blocks, 1u);
    return hipGetLastError();
}

template <class InIter, class OutIter, class T, class ScanOp>
inline hipError_t launchInclusiveScan(void* d_temp, size_t temp_bytes, InIter d_in, OutIter d_out,
                                      ScanOp op, uint64_t count, hipStream_t stream) {
    if (count == 0ull) return hipSuccess;
    uint64_t num_blocks = (count + kScanBlock - 1ull) / kScanBlock;
    if (num_blocks == 1ull) {
        k_scan_single_inclusive<InIter, OutIter, T, ScanOp>
            <<<dim3(1u, 1u, 1u), dim3(kScanBlock, 1u, 1u), 0, stream>>>(
                d_in, d_out, op, static_cast<uint32_t>(count));
        return hipGetLastError();
    }
    size_t levelBytes = alignUp(static_cast<size_t>(num_blocks) * sizeof(T), 16u);
    if (temp_bytes < 2u * levelBytes) return hipErrorInvalidValue;
    auto* bytes = static_cast<uint8_t*>(d_temp);
    auto* d_totals = reinterpret_cast<T*>(bytes);
    auto* d_prefixes = reinterpret_cast<T*>(bytes + levelBytes);
    void* next_temp = bytes + 2u * levelBytes;
    size_t next_bytes = temp_bytes - 2u * levelBytes;

    dim3 grid = grid2d(num_blocks);
    k_scan_pass1<InIter, OutIter, T, ScanOp><<<grid, dim3(kScanBlock, 1u, 1u), 0, stream>>>(
        d_in, d_out, d_totals, op, count, num_blocks, 0u);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    err = launchInclusiveScan<const T*, T*, T, ScanOp>(
        next_temp, next_bytes, d_totals, d_prefixes, op, num_blocks, stream);
    if (err != hipSuccess) return err;

    k_scan_pass3<OutIter, T, ScanOp><<<grid, dim3(kScanBlock, 1u, 1u), 0, stream>>>(
        d_out, d_prefixes, op, count, num_blocks, 0u);
    return hipGetLastError();
}

// ---- DeviceReduce kernels ----

template <class OutIter, class T>
__global__ void k_reduce_empty(OutIter d_out, T init) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        d_out[0] = init;
    }
}

template <class InIter, class OutIter, class T, class ReductionOp>
__global__ void k_reduce_level(InIter d_in, OutIter d_out, ReductionOp op, T init,
                               uint64_t count, uint64_t num_blocks, uint32_t apply_init) {
    __shared__ T s[kReduceBlock];
    uint64_t bid = static_cast<uint64_t>(blockIdx.x) +
                   static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockIdx.y);
    if (bid >= num_blocks) return;
    uint64_t base = bid * (2ull * kReduceBlock);
    uint32_t tid = threadIdx.x;
    uint64_t i0 = base + tid;
    uint64_t i1 = i0 + kReduceBlock;
    T acc{};
    if (i0 < count) {
        acc = static_cast<T>(d_in[i0]);
        if (i1 < count) {
            acc = op(acc, static_cast<T>(d_in[i1]));
        }
    }
    s[tid] = acc;
    __syncthreads();
    for (uint32_t step = kReduceBlock >> 1u; step > 0u; step >>= 1u) {
        if (tid < step && (base + tid + step) < count) {
            s[tid] = op(s[tid], s[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        T res = s[0];
        if (apply_init) res = op(init, res);
        d_out[bid] = res;
    }
}

template <class InIter, class OutIter, class T, class ReductionOp>
inline hipError_t launchReduce(void* d_temp, size_t temp_bytes, InIter d_in, OutIter d_out,
                               uint64_t count, ReductionOp op, T init, bool apply_init,
                               hipStream_t stream) {
    if (count == 0ull) {
        k_reduce_empty<OutIter, T><<<dim3(1u, 1u, 1u), dim3(1u, 1u, 1u), 0, stream>>>(d_out, init);
        return hipGetLastError();
    }
    uint64_t num_blocks = (count + (2ull * kReduceBlock) - 1ull) / (2ull * kReduceBlock);
    if (num_blocks == 1ull) {
        k_reduce_level<InIter, OutIter, T, ReductionOp>
            <<<dim3(1u, 1u, 1u), dim3(kReduceBlock, 1u, 1u), 0, stream>>>(
                d_in, d_out, op, init, count, 1ull, apply_init ? 1u : 0u);
        return hipGetLastError();
    }
    size_t levelBytes = alignUp(static_cast<size_t>(num_blocks) * sizeof(T), 16u);
    if (temp_bytes < levelBytes) return hipErrorInvalidValue;
    auto* bytes = static_cast<uint8_t*>(d_temp);
    auto* d_partial = reinterpret_cast<T*>(bytes);
    void* next_temp = bytes + levelBytes;
    size_t next_bytes = temp_bytes - levelBytes;

    k_reduce_level<InIter, T*, T, ReductionOp>
        <<<grid2d(num_blocks), dim3(kReduceBlock, 1u, 1u), 0, stream>>>(
            d_in, d_partial, op, init, count, num_blocks, 0u);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    return launchReduce<const T*, OutIter, T, ReductionOp>(
        next_temp, next_bytes, d_partial, d_out, num_blocks, op, init, apply_init, stream);
}

// ---- DeviceRadixSort kernels ----
// Stable 4-bit (16-bin) LSD radix sort over arbitrary integer and IEEE-754
// floating-point keys (8/16/32/64-bit) and arbitrary value types. Uses pure
// shared-memory bitmasks + __popc + __syncthreads() so it is 100% independent
// of subgroup/wave size (wave32 on Apple Silicon / RDNA3 or wave64 on RDNA).

template <class KeyT>
struct RadixKeyTraits {
    static_assert(std::is_integral_v<KeyT> || std::is_same_v<KeyT, float> ||
                      std::is_same_v<KeyT, double>,
                  "cub::DeviceRadixSort supports integral, float, and double keys");
};

template <class KeyT>
__device__ __forceinline__ auto radixKeyBits(KeyT key) {
    if constexpr (std::is_same_v<KeyT, float>) {
        uint32_t u = __builtin_bit_cast(uint32_t, key);
        uint32_t flip = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return u ^ flip;
    } else if constexpr (std::is_same_v<KeyT, double>) {
        uint64_t u = __builtin_bit_cast(uint64_t, key);
        uint64_t flip = (u & 0x8000000000000000ull) ? 0xFFFFFFFFFFFFFFFFull : 0x8000000000000000ull;
        return u ^ flip;
    } else if constexpr (std::is_signed_v<KeyT>) {
        using U = std::make_unsigned_t<KeyT>;
        constexpr U kSignBit = U(1) << (sizeof(KeyT) * 8u - 1u);
        return static_cast<U>(key) ^ kSignBit;
    } else {
        using U = std::make_unsigned_t<KeyT>;
        return static_cast<U>(key);
    }
}

template <class KeyT>
__device__ __forceinline__ uint32_t radixDigit(KeyT key, uint32_t bit, uint32_t mask,
                                               uint32_t descending) {
    auto u = radixKeyBits(key);
    uint32_t d = static_cast<uint32_t>((u >> bit) & mask);
    return descending ? (mask - d) : d;
}

template <class KeyT>
__global__ void k_radix_hist(const KeyT* d_keys, uint32_t* d_counts, uint64_t count,
                             uint64_t num_blocks, uint32_t bit, uint32_t mask,
                             uint32_t descending) {
    __shared__ uint32_t s_bins[16][16];
    uint64_t bid = static_cast<uint64_t>(blockIdx.x) +
                   static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockIdx.y);
    if (bid >= num_blocks) return;
    uint32_t tid = threadIdx.x;
    s_bins[tid >> 4u][tid & 15u] = 0u;
    __syncthreads();

    uint64_t idx = bid * kRadixBlock + tid;
    if (idx < count) {
        uint32_t d = radixDigit(d_keys[idx], bit, mask, descending);
        atomicAdd(&s_bins[d][tid & 15u], 1u);
    }
    __syncthreads();

    if (tid < 16u) {
        uint32_t sum = 0u;
        for (uint32_t s = 0u; s < 16u; ++s) sum += s_bins[tid][s];
        d_counts[static_cast<uint64_t>(tid) * num_blocks + bid] = sum;
    }
}

template <class KeyT, class ValueT, bool HasValues>
__global__ void k_radix_scatter(const KeyT* d_keys_in, const ValueT* d_vals_in,
                                const uint32_t* d_offsets, KeyT* d_keys_out, ValueT* d_vals_out,
                                uint64_t count, uint64_t num_blocks, uint32_t bit, uint32_t mask,
                                uint32_t descending) {
    __shared__ uint32_t s_mask[16][8];
    __shared__ uint32_t s_wcnt[16][8];
    __shared__ uint32_t s_wbase[16][8];
    uint64_t bid = static_cast<uint64_t>(blockIdx.x) +
                   static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockIdx.y);
    if (bid >= num_blocks) return;
    uint32_t tid = threadIdx.x;
    if (tid < 128u) {
        s_mask[tid >> 3u][tid & 7u] = 0u;
    }
    __syncthreads();

    uint64_t idx = bid * kRadixBlock + tid;
    KeyT key{};
    ValueT val{};
    uint32_t d = 0u;
    uint32_t word = tid >> 5u;
    uint32_t lane = tid & 31u;
    if (idx < count) {
        key = d_keys_in[idx];
        if constexpr (HasValues) val = d_vals_in[idx];
        d = radixDigit(key, bit, mask, descending);
        atomicOr(&s_mask[d][word], 1u << lane);
    }
    __syncthreads();

    if (tid < 128u) {
        uint32_t bin = tid >> 3u;
        uint32_t w = tid & 7u;
        s_wcnt[bin][w] = __popc(s_mask[bin][w]);
    }
    __syncthreads();

    if (tid < 16u) {
        uint32_t acc = d_offsets[static_cast<uint64_t>(tid) * num_blocks + bid];
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t c = s_wcnt[tid][w];
            s_wbase[tid][w] = acc;
            acc += c;
        }
    }
    __syncthreads();

    if (idx < count) {
        uint32_t lane_mask = (1u << lane) - 1u;
        uint32_t rank = __popc(s_mask[d][word] & lane_mask);
        uint32_t dst = s_wbase[d][word] + rank;
        d_keys_out[dst] = key;
        if constexpr (HasValues) d_vals_out[dst] = val;
    }
}

template <class KeyT, class ValueT, bool HasValues>
inline hipError_t launchRadixSort(void* d_temp, size_t& temp_bytes, const KeyT* d_keys_in,
                                  KeyT* d_keys_out, const ValueT* d_vals_in, ValueT* d_vals_out,
                                  uint64_t count, int begin_bit, int end_bit, bool descending,
                                  hipStream_t stream) {
    (void)RadixKeyTraits<KeyT>{};
    constexpr int kKeyBits = static_cast<int>(sizeof(KeyT) * 8u);
    if (begin_bit < 0 || end_bit < begin_bit || end_bit > kKeyBits) {
        return hipErrorInvalidValue;
    }
    if (count > 0xFFFFFFFFull) {
        return hipErrorInvalidValue;
    }

    uint32_t bit_span = static_cast<uint32_t>(end_bit - begin_bit);
    uint32_t num_passes = (bit_span + 3u) / 4u;
    uint64_t num_blocks = (count + kRadixBlock - 1ull) / kRadixBlock;
    uint64_t bins = 16ull * num_blocks;

    size_t histBytes = (count > 1ull && num_passes > 0u)
                           ? alignUp(static_cast<size_t>(bins) * sizeof(uint32_t), 16u)
                           : 0u;
    size_t scanBytes = (count > 1ull && num_passes > 0u)
                           ? alignUp(scanTempBytes(bins, sizeof(uint32_t)), 16u)
                           : 0u;
    size_t tmpKeysBytes = (count > 1ull && num_passes > 1u)
                              ? alignUp(static_cast<size_t>(count) * sizeof(KeyT), 16u)
                              : 0u;
    size_t tmpValsBytes = (HasValues && count > 1ull && num_passes > 1u)
                              ? alignUp(static_cast<size_t>(count) * sizeof(ValueT), 16u)
                              : 0u;
    size_t needed = histBytes + scanBytes + tmpKeysBytes + tmpValsBytes;
    if (needed < kMinTempBytes) needed = kMinTempBytes;

    if (!d_temp) {
        temp_bytes = needed;
        return hipSuccess;
    }
    if (temp_bytes < needed) {
        return hipErrorInvalidValue;
    }
    if (count == 0ull) {
        return hipSuccess;
    }
    if (count == 1ull || num_passes == 0u) {
        if (d_keys_in != d_keys_out) {
            hipError_t err = hipMemcpyAsync(d_keys_out, d_keys_in,
                                            static_cast<size_t>(count) * sizeof(KeyT),
                                            hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) return err;
        }
        if constexpr (HasValues) {
            if (d_vals_in != d_vals_out) {
                hipError_t err = hipMemcpyAsync(d_vals_out, d_vals_in,
                                                static_cast<size_t>(count) * sizeof(ValueT),
                                                hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) return err;
            }
        }
        return hipSuccess;
    }

    auto* base = static_cast<uint8_t*>(d_temp);
    auto* d_counts = reinterpret_cast<uint32_t*>(base);
    void* d_scan_tmp = base + histBytes;
    auto* d_tmp_keys = reinterpret_cast<KeyT*>(base + histBytes + scanBytes);
    auto* d_tmp_vals = reinterpret_cast<ValueT*>(base + histBytes + scanBytes + tmpKeysBytes);

    dim3 grid = grid2d(num_blocks);
    const KeyT* src_keys = d_keys_in;
    const ValueT* src_vals = d_vals_in;
    uint32_t desc_flag = descending ? 1u : 0u;

    for (uint32_t p = 0u; p < num_passes; ++p) {
        uint32_t bit = static_cast<uint32_t>(begin_bit) + p * 4u;
        uint32_t rem = static_cast<uint32_t>(end_bit) - bit;
        uint32_t mask = rem >= 4u ? 15u : ((1u << rem) - 1u);
        uint32_t passes_left = num_passes - p;
        bool write_out = (passes_left & 1u) != 0u;
        KeyT* dst_keys = write_out ? d_keys_out : d_tmp_keys;
        ValueT* dst_vals = nullptr;
        if constexpr (HasValues) {
            dst_vals = write_out ? d_vals_out : d_tmp_vals;
        }

        k_radix_hist<KeyT><<<grid, dim3(kRadixBlock, 1u, 1u), 0, stream>>>(
            src_keys, d_counts, count, num_blocks, bit, mask, desc_flag);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;

        err = launchExclusiveScan<const uint32_t*, uint32_t*, uint32_t, Sum>(
            d_scan_tmp, scanBytes, d_counts, d_counts, Sum{}, 0u, bins, stream);
        if (err != hipSuccess) return err;

        k_radix_scatter<KeyT, ValueT, HasValues><<<grid, dim3(kRadixBlock, 1u, 1u), 0, stream>>>(
            src_keys, src_vals, d_counts, dst_keys, dst_vals, count, num_blocks, bit, mask,
            desc_flag);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        src_keys = dst_keys;
        if constexpr (HasValues) src_vals = dst_vals;
    }
    return hipSuccess;
}

} // namespace detail

struct DeviceScan {
    template <class InputIteratorT, class OutputIteratorT, class ScanOp, class InitValueT,
              class NumItemsT>
    static hipError_t ExclusiveScan(void* d_temp_storage, size_t& temp_storage_bytes,
                                    InputIteratorT d_in, OutputIteratorT d_out, ScanOp scan_op,
                                    InitValueT init_value, NumItemsT num_items,
                                    hipStream_t stream = nullptr,
                                    bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        uint64_t count = static_cast<uint64_t>(num_items);
        size_t needed = detail::scanTempBytes(count, sizeof(OutT));
        if (!d_temp_storage) {
            temp_storage_bytes = needed;
            return hipSuccess;
        }
        if (temp_storage_bytes < needed) return hipErrorInvalidValue;
        hipError_t err = detail::launchExclusiveScan<InputIteratorT, OutputIteratorT, OutT, ScanOp>(
            d_temp_storage, temp_storage_bytes, d_in, d_out, scan_op,
            static_cast<OutT>(init_value), count, stream);
        if (debug_synchronous && err == hipSuccess) err = hipStreamSynchronize(stream);
        return err;
    }

    template <class InputIteratorT, class OutputIteratorT, class ScanOp, class NumItemsT>
    static hipError_t InclusiveScan(void* d_temp_storage, size_t& temp_storage_bytes,
                                    InputIteratorT d_in, OutputIteratorT d_out, ScanOp scan_op,
                                    NumItemsT num_items, hipStream_t stream = nullptr,
                                    bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        uint64_t count = static_cast<uint64_t>(num_items);
        size_t needed = detail::scanTempBytes(count, sizeof(OutT));
        if (!d_temp_storage) {
            temp_storage_bytes = needed;
            return hipSuccess;
        }
        if (temp_storage_bytes < needed) return hipErrorInvalidValue;
        hipError_t err = detail::launchInclusiveScan<InputIteratorT, OutputIteratorT, OutT, ScanOp>(
            d_temp_storage, temp_storage_bytes, d_in, d_out, scan_op, count, stream);
        if (debug_synchronous && err == hipSuccess) err = hipStreamSynchronize(stream);
        return err;
    }

    template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
    static hipError_t ExclusiveSum(void* d_temp_storage, size_t& temp_storage_bytes,
                                   InputIteratorT d_in, OutputIteratorT d_out,
                                   NumItemsT num_items, hipStream_t stream = nullptr,
                                   bool debug_synchronous = false) {
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        return ExclusiveScan(d_temp_storage, temp_storage_bytes, d_in, d_out, cub::Sum{}, OutT{0},
                             num_items, stream, debug_synchronous);
    }

    template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
    static hipError_t InclusiveSum(void* d_temp_storage, size_t& temp_storage_bytes,
                                   InputIteratorT d_in, OutputIteratorT d_out,
                                   NumItemsT num_items, hipStream_t stream = nullptr,
                                   bool debug_synchronous = false) {
        return InclusiveScan(d_temp_storage, temp_storage_bytes, d_in, d_out, cub::Sum{}, num_items,
                             stream, debug_synchronous);
    }
};

struct DeviceReduce {
    template <class InputIteratorT, class OutputIteratorT, class NumItemsT, class ReductionOp,
              class InitT>
    static hipError_t Reduce(void* d_temp_storage, size_t& temp_storage_bytes, InputIteratorT d_in,
                             OutputIteratorT d_out, NumItemsT num_items, ReductionOp reduction_op,
                             InitT init, hipStream_t stream = nullptr,
                             bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        uint64_t count = static_cast<uint64_t>(num_items);
        size_t needed = detail::reduceTempBytes(count, sizeof(OutT));
        if (!d_temp_storage) {
            temp_storage_bytes = needed;
            return hipSuccess;
        }
        if (temp_storage_bytes < needed) return hipErrorInvalidValue;
        hipError_t err = detail::launchReduce<InputIteratorT, OutputIteratorT, OutT, ReductionOp>(
            d_temp_storage, temp_storage_bytes, d_in, d_out, count, reduction_op,
            static_cast<OutT>(init), true, stream);
        if (debug_synchronous && err == hipSuccess) err = hipStreamSynchronize(stream);
        return err;
    }

    template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
    static hipError_t Sum(void* d_temp_storage, size_t& temp_storage_bytes, InputIteratorT d_in,
                          OutputIteratorT d_out, NumItemsT num_items,
                          hipStream_t stream = nullptr, bool debug_synchronous = false) {
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        return Reduce(d_temp_storage, temp_storage_bytes, d_in, d_out, num_items, cub::Sum{},
                      OutT{0}, stream, debug_synchronous);
    }

    template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
    static hipError_t Min(void* d_temp_storage, size_t& temp_storage_bytes, InputIteratorT d_in,
                          OutputIteratorT d_out, NumItemsT num_items,
                          hipStream_t stream = nullptr, bool debug_synchronous = false) {
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        return Reduce(d_temp_storage, temp_storage_bytes, d_in, d_out, num_items, cub::Min{},
                      std::numeric_limits<OutT>::max(), stream, debug_synchronous);
    }

    template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
    static hipError_t Max(void* d_temp_storage, size_t& temp_storage_bytes, InputIteratorT d_in,
                          OutputIteratorT d_out, NumItemsT num_items,
                          hipStream_t stream = nullptr, bool debug_synchronous = false) {
        using OutT = std::remove_cv_t<std::remove_reference_t<decltype(*d_out)>>;
        return Reduce(d_temp_storage, temp_storage_bytes, d_in, d_out, num_items, cub::Max{},
                      std::numeric_limits<OutT>::lowest(), stream, debug_synchronous);
    }
};

struct DeviceRadixSort {
    template <class KeyT, class NumItemsT>
    static hipError_t SortKeys(void* d_temp_storage, size_t& temp_storage_bytes,
                               const KeyT* d_keys_in, KeyT* d_keys_out, NumItemsT num_items,
                               int begin_bit = 0, int end_bit = static_cast<int>(sizeof(KeyT) * 8),
                               hipStream_t stream = nullptr, bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        hipError_t err = detail::launchRadixSort<KeyT, uint32_t, false>(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, nullptr, nullptr,
            static_cast<uint64_t>(num_items), begin_bit, end_bit, false, stream);
        if (debug_synchronous && d_temp_storage && err == hipSuccess)
            err = hipStreamSynchronize(stream);
        return err;
    }

    template <class KeyT, class NumItemsT>
    static hipError_t SortKeysDescending(void* d_temp_storage, size_t& temp_storage_bytes,
                                         const KeyT* d_keys_in, KeyT* d_keys_out,
                                         NumItemsT num_items, int begin_bit = 0,
                                         int end_bit = static_cast<int>(sizeof(KeyT) * 8),
                                         hipStream_t stream = nullptr,
                                         bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        hipError_t err = detail::launchRadixSort<KeyT, uint32_t, false>(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, nullptr, nullptr,
            static_cast<uint64_t>(num_items), begin_bit, end_bit, true, stream);
        if (debug_synchronous && d_temp_storage && err == hipSuccess)
            err = hipStreamSynchronize(stream);
        return err;
    }

    template <class KeyT, class ValueT, class NumItemsT>
    static hipError_t SortPairs(void* d_temp_storage, size_t& temp_storage_bytes,
                                const KeyT* d_keys_in, KeyT* d_keys_out, const ValueT* d_values_in,
                                ValueT* d_values_out, NumItemsT num_items, int begin_bit = 0,
                                int end_bit = static_cast<int>(sizeof(KeyT) * 8),
                                hipStream_t stream = nullptr, bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        hipError_t err = detail::launchRadixSort<KeyT, ValueT, true>(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_values_in, d_values_out,
            static_cast<uint64_t>(num_items), begin_bit, end_bit, false, stream);
        if (debug_synchronous && d_temp_storage && err == hipSuccess)
            err = hipStreamSynchronize(stream);
        return err;
    }

    template <class KeyT, class ValueT, class NumItemsT>
    static hipError_t SortPairsDescending(void* d_temp_storage, size_t& temp_storage_bytes,
                                          const KeyT* d_keys_in, KeyT* d_keys_out,
                                          const ValueT* d_values_in, ValueT* d_values_out,
                                          NumItemsT num_items, int begin_bit = 0,
                                          int end_bit = static_cast<int>(sizeof(KeyT) * 8),
                                          hipStream_t stream = nullptr,
                                          bool debug_synchronous = false) {
        if constexpr (std::is_signed_v<NumItemsT>) {
            if (num_items < 0) return hipErrorInvalidValue;
        }
        hipError_t err = detail::launchRadixSort<KeyT, ValueT, true>(
            d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_values_in, d_values_out,
            static_cast<uint64_t>(num_items), begin_bit, end_bit, true, stream);
        if (debug_synchronous && d_temp_storage && err == hipSuccess)
            err = hipStreamSynchronize(stream);
        return err;
    }
};

template <class T, int BLOCK_DIM_X,
          BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1>
class BlockReduce {
    static constexpr uint32_t kThreads =
        static_cast<uint32_t>(BLOCK_DIM_X) * static_cast<uint32_t>(BLOCK_DIM_Y) *
        static_cast<uint32_t>(BLOCK_DIM_Z);
    static constexpr uint32_t kPow2 = detail::prevPow2(kThreads);

public:
    // Trivially constructible / POD so TempStorage is valid inside __shared__ union.
    struct TempStorage {
        T data[kThreads];
    };

    __device__ __forceinline__ explicit BlockReduce(TempStorage& storage) : storage_(storage) {}

    template <class ReductionOp>
    __device__ __forceinline__ T Reduce(T input, ReductionOp reduction_op) {
        uint32_t tid = linearTid();
        storage_.data[tid] = input;
        __syncthreads();
        if constexpr (kPow2 < kThreads) {
            if (tid < kThreads - kPow2) {
                storage_.data[tid] = reduction_op(storage_.data[tid], storage_.data[tid + kPow2]);
            }
            __syncthreads();
        }
        for (uint32_t s = kPow2 >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                storage_.data[tid] = reduction_op(storage_.data[tid], storage_.data[tid + s]);
            }
            __syncthreads();
        }
        return storage_.data[0];
    }

    template <class ReductionOp>
    __device__ __forceinline__ T Reduce(T input, ReductionOp reduction_op, int num_valid) {
        uint32_t tid = linearTid();
        uint32_t valid = num_valid > 0 ? static_cast<uint32_t>(num_valid) : 0u;
        if (valid > kThreads) valid = kThreads;
        if (tid < valid) storage_.data[tid] = input;
        __syncthreads();
        if constexpr (kPow2 < kThreads) {
            if (tid < kThreads - kPow2 && tid + kPow2 < valid) {
                storage_.data[tid] = reduction_op(storage_.data[tid], storage_.data[tid + kPow2]);
            }
            __syncthreads();
        }
        for (uint32_t s = kPow2 >> 1u; s > 0u; s >>= 1u) {
            if (tid < s && tid + s < valid) {
                storage_.data[tid] = reduction_op(storage_.data[tid], storage_.data[tid + s]);
            }
            __syncthreads();
        }
        return valid > 0u ? storage_.data[0] : T{};
    }

    __device__ __forceinline__ T Sum(T input) { return Reduce(input, cub::Sum{}); }

    __device__ __forceinline__ T Sum(T input, int num_valid) {
        return Reduce(input, cub::Sum{}, num_valid);
    }

private:
    __device__ __forceinline__ static uint32_t linearTid() {
        uint32_t tid = threadIdx.x;
        if constexpr (BLOCK_DIM_Y > 1) tid += threadIdx.y * static_cast<uint32_t>(BLOCK_DIM_X);
        if constexpr (BLOCK_DIM_Z > 1)
            tid += threadIdx.z * static_cast<uint32_t>(BLOCK_DIM_X * BLOCK_DIM_Y);
        return tid;
    }

    TempStorage& storage_;
};

template <class T, int BLOCK_DIM_X,
          BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1>
class BlockScan {
    static constexpr uint32_t kThreads =
        static_cast<uint32_t>(BLOCK_DIM_X) * static_cast<uint32_t>(BLOCK_DIM_Y) *
        static_cast<uint32_t>(BLOCK_DIM_Z);

public:
    // Trivially constructible / POD so TempStorage is valid inside __shared__ union.
    struct TempStorage {
        T data[kThreads];
    };

    __device__ __forceinline__ explicit BlockScan(TempStorage& storage) : storage_(storage) {}

    template <class ScanOp>
    __device__ __forceinline__ void InclusiveScan(T input, T& output, ScanOp scan_op,
                                                  T& block_aggregate) {
        uint32_t tid = linearTid();
        storage_.data[tid] = input;
        __syncthreads();
        for (uint32_t stride = 1u; stride < kThreads; stride <<= 1u) {
            T val{};
            if (tid >= stride) {
                val = scan_op(storage_.data[tid - stride], storage_.data[tid]);
            }
            __syncthreads();
            if (tid >= stride) {
                storage_.data[tid] = val;
            }
            __syncthreads();
        }
        output = storage_.data[tid];
        block_aggregate = storage_.data[kThreads - 1u];
    }

    template <class ScanOp>
    __device__ __forceinline__ void InclusiveScan(T input, T& output, ScanOp scan_op) {
        T aggregate{};
        InclusiveScan(input, output, scan_op, aggregate);
    }

    template <class ScanOp>
    __device__ __forceinline__ void ExclusiveScan(T input, T& output, T init, ScanOp scan_op,
                                                  T& block_aggregate) {
        uint32_t tid = linearTid();
        storage_.data[tid] = input;
        __syncthreads();
        for (uint32_t stride = 1u; stride < kThreads; stride <<= 1u) {
            T val{};
            if (tid >= stride) {
                val = scan_op(storage_.data[tid - stride], storage_.data[tid]);
            }
            __syncthreads();
            if (tid >= stride) {
                storage_.data[tid] = val;
            }
            __syncthreads();
        }
        block_aggregate = storage_.data[kThreads - 1u];
        output = (tid == 0u) ? init : scan_op(init, storage_.data[tid - 1u]);
    }

    template <class ScanOp>
    __device__ __forceinline__ void ExclusiveScan(T input, T& output, T init, ScanOp scan_op) {
        T aggregate{};
        ExclusiveScan(input, output, init, scan_op, aggregate);
    }

    __device__ __forceinline__ void InclusiveSum(T input, T& output) {
        InclusiveScan(input, output, cub::Sum{});
    }

    __device__ __forceinline__ void InclusiveSum(T input, T& output, T& block_aggregate) {
        InclusiveScan(input, output, cub::Sum{}, block_aggregate);
    }

    __device__ __forceinline__ void ExclusiveSum(T input, T& output) {
        T aggregate{};
        ExclusiveSum(input, output, aggregate);
    }

    __device__ __forceinline__ void ExclusiveSum(T input, T& output, T& block_aggregate) {
        uint32_t tid = linearTid();
        storage_.data[tid] = input;
        __syncthreads();
        for (uint32_t stride = 1u; stride < kThreads; stride <<= 1u) {
            T val{};
            if (tid >= stride) {
                val = storage_.data[tid - stride] + storage_.data[tid];
            }
            __syncthreads();
            if (tid >= stride) {
                storage_.data[tid] = val;
            }
            __syncthreads();
        }
        block_aggregate = storage_.data[kThreads - 1u];
        output = (tid == 0u) ? T{0} : storage_.data[tid - 1u];
    }

private:
    __device__ __forceinline__ static uint32_t linearTid() {
        uint32_t tid = threadIdx.x;
        if constexpr (BLOCK_DIM_Y > 1) tid += threadIdx.y * static_cast<uint32_t>(BLOCK_DIM_X);
        if constexpr (BLOCK_DIM_Z > 1)
            tid += threadIdx.z * static_cast<uint32_t>(BLOCK_DIM_X * BLOCK_DIM_Y);
        return tid;
    }

    TempStorage& storage_;
};

} // namespace cub
