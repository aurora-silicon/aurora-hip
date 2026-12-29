// Standalone verification test for CUB compatibility, CUDA runtime aliases,
// and CUDA device intrinsics under Aurora HIP (hipcc --clang-spv).

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

#define CUDA_OK(call)                                                                          \
    do {                                                                                       \
        cudaError_t err_ = (call);                                                             \
        if (err_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d: %s)\n", __FILE__, __LINE__,     \
                         #call, int(err_), cudaGetErrorString(err_));                          \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================
// 1. Non-commutative 2x2 matrix / 9-state DFA monoid for DeviceScan::ExclusiveScan
// ============================================================

// 9-state finite-automaton transition table packed into 36 bits (identical to gpucc's DfaComposeOp).
// Deliberately __device__-only operator() to verify cub.cuh never invokes ScanOp on host.
static constexpr uint64_t kDfaIdentity =
    (0ULL << 0) | (1ULL << 4) | (2ULL << 8) | (3ULL << 12) | (4ULL << 16) |
    (5ULL << 20) | (6ULL << 24) | (7ULL << 28) | (8ULL << 32);

struct DfaComposeOp {
    __device__ __forceinline__ uint64_t operator()(const uint64_t& f, const uint64_t& g) const {
        uint64_t r = 0;
        #pragma unroll
        for (int s = 0; s < 9; s++) {
            uint32_t mid = static_cast<uint32_t>((f >> (s * 4)) & 0xFULL);
            uint64_t dst = (g >> (mid * 4)) & 0xFULL;
            r |= (dst << (s * 4));
        }
        return r;
    }
};

static uint64_t host_dfa_compose(uint64_t f, uint64_t g) {
    uint64_t r = 0;
    for (int s = 0; s < 9; s++) {
        uint32_t mid = static_cast<uint32_t>((f >> (s * 4)) & 0xFULL);
        uint64_t dst = (g >> (mid * 4)) & 0xFULL;
        r |= (dst << (s * 4));
    }
    return r;
}

static uint64_t make_dfa_elem(uint32_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    uint64_t r = 0;
    for (int s = 0; s < 9; s++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t dst = (x * 0x2545F4914F6CDD1DULL) % 9ULL;
        r |= (dst << (s * 4));
    }
    return r;
}

// Non-commutative 2x2 matrix mod 65521 packed into uint64_t (16 bits per entry).
// Also tests non-identity init_value!
struct Mat2x2Op {
    __host__ __device__ __forceinline__ uint64_t operator()(const uint64_t& a,
                                                            const uint64_t& b) const {
        constexpr uint32_t P = 65521u;
        uint32_t a00 = uint32_t(a & 0xFFFFu);
        uint32_t a01 = uint32_t((a >> 16) & 0xFFFFu);
        uint32_t a10 = uint32_t((a >> 32) & 0xFFFFu);
        uint32_t a11 = uint32_t((a >> 48) & 0xFFFFu);
        uint32_t b00 = uint32_t(b & 0xFFFFu);
        uint32_t b01 = uint32_t((b >> 16) & 0xFFFFu);
        uint32_t b10 = uint32_t((b >> 32) & 0xFFFFu);
        uint32_t b11 = uint32_t((b >> 48) & 0xFFFFu);
        uint64_t c00 = (uint64_t(a00) * b00 + uint64_t(a01) * b10) % P;
        uint64_t c01 = (uint64_t(a00) * b01 + uint64_t(a01) * b11) % P;
        uint64_t c10 = (uint64_t(a10) * b00 + uint64_t(a11) * b10) % P;
        uint64_t c11 = (uint64_t(a10) * b01 + uint64_t(a11) * b11) % P;
        return c00 | (c01 << 16) | (c10 << 32) | (c11 << 48);
    }
};

static uint64_t pack_mat(uint32_t a00, uint32_t a01, uint32_t a10, uint32_t a11) {
    return uint64_t(a00) | (uint64_t(a01) << 16) | (uint64_t(a10) << 32) | (uint64_t(a11) << 48);
}

static void test_exclusive_scan_noncommutative() {
    const size_t sizes[] = {0, 1, 17, 256, 257, 65536, 100000};
    DfaComposeOp dfa_op;
    Mat2x2Op mat_op;
    const uint64_t mat_non_id_init = pack_mat(3, 5, 7, 11);

    for (size_t n : sizes) {
        std::vector<uint64_t> h_in(n), h_ref(n), h_out(n);
        uint64_t acc = kDfaIdentity;
        for (size_t i = 0; i < n; i++) {
            h_in[i] = make_dfa_elem(uint32_t(i + 1));
            h_ref[i] = acc;
            acc = host_dfa_compose(acc, h_in[i]);
        }

        uint64_t *d_in = nullptr, *d_out = nullptr;
        size_t alloc_n = n ? n : 1;
        CUDA_OK(cudaMalloc(&d_in, alloc_n * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_out, alloc_n * sizeof(uint64_t)));
        if (n) CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));

        size_t tb = 0;
        CUDA_OK(cub::DeviceScan::ExclusiveScan(nullptr, tb, d_in, d_out, dfa_op, kDfaIdentity, n));
        CHECK(tb >= 16);
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));

        // Out-of-place DFA monoid scan
        CUDA_OK(cub::DeviceScan::ExclusiveScan(d_tmp, tb, d_in, d_out, dfa_op, kDfaIdentity, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) {
                if (h_out[i] != h_ref[i]) {
                    std::fprintf(stderr, "DFA out-of-place mismatch n=%zu i=%zu got=%llx exp=%llx\n",
                                 n, i, (unsigned long long)h_out[i], (unsigned long long)h_ref[i]);
                    std::exit(1);
                }
            }
        }

        // In-place DFA monoid scan (d_in == d_out)
        CUDA_OK(cub::DeviceScan::ExclusiveScan(d_tmp, tb, d_in, d_in, dfa_op, kDfaIdentity, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_in, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) {
                if (h_out[i] != h_ref[i]) {
                    std::fprintf(stderr, "DFA in-place mismatch n=%zu i=%zu got=%llx exp=%llx\n",
                                 n, i, (unsigned long long)h_out[i], (unsigned long long)h_ref[i]);
                    std::exit(1);
                }
            }
        }

        // Non-commutative 2x2 matrix scan with NON-IDENTITY init_value
        acc = mat_non_id_init;
        for (size_t i = 0; i < n; i++) {
            uint32_t s = uint32_t(i * 2654435761u + 17u);
            h_in[i] = pack_mat((s % 97u) + 1u, ((s >> 7) % 89u) + 2u,
                               ((s >> 14) % 83u) + 3u, ((s >> 21) % 79u) + 1u);
            h_ref[i] = acc;
            acc = mat_op(acc, h_in[i]);
        }
        if (n) CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cub::DeviceScan::ExclusiveScan(d_tmp, tb, d_in, d_out, mat_op, mat_non_id_init, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) {
                CHECK(h_out[i] == h_ref[i]);
            }
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_in));
        CUDA_OK(cudaFree(d_out));
    }
    std::printf("[PASS] DeviceScan::ExclusiveScan (non-commutative DFA & Mat2x2, out-of-place & in-place)\n");
}

template <class T>
static void test_exclusive_and_inclusive_sum(const char* label) {
    const size_t sizes[] = {0, 1, 17, 256, 257, 65536, 100000};
    for (size_t n : sizes) {
        std::vector<T> h_in(n), h_excl_ref(n), h_incl_ref(n), h_out(n);
        T acc = 0;
        for (size_t i = 0; i < n; i++) {
            T v = static_cast<T>(std::is_signed_v<T> ? (int((i * 37u) % 21u) - 10)
                                                     : ((i * 37u) % 19u + 1u));
            h_in[i] = v;
            h_excl_ref[i] = acc;
            acc = static_cast<T>(acc + v);
            h_incl_ref[i] = acc;
        }
        size_t alloc_n = n ? n : 1;
        T *d_in = nullptr, *d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_in, alloc_n * sizeof(T)));
        CUDA_OK(cudaMalloc(&d_out, alloc_n * sizeof(T)));
        if (n) CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        size_t tb1 = 0, tb2 = 0;
        CUDA_OK(cub::DeviceScan::ExclusiveSum(nullptr, tb1, d_in, d_out, n));
        CUDA_OK(cub::DeviceScan::InclusiveSum(nullptr, tb2, d_in, d_out, n));
        size_t tb = tb1 > tb2 ? tb1 : tb2;
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));

        CUDA_OK(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) CHECK(h_out[i] == h_excl_ref[i]);
        }

        CUDA_OK(cub::DeviceScan::InclusiveSum(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) CHECK(h_out[i] == h_incl_ref[i]);
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_in));
        CUDA_OK(cudaFree(d_out));
    }
    std::printf("[PASS] DeviceScan::ExclusiveSum & InclusiveSum (%s)\n", label);
}

// ============================================================
// 2. DeviceRadixSort: SortKeys, SortPairs, SortPairsDescending
//    (uint32_t, int32_t, uint64_t, custom begin_bit/end_bit)
// ============================================================

static void test_radix_sort() {
    // 2a. SortKeys uint32_t across sizes
    const size_t sizes[] = {0, 1, 2, 17, 256, 257, 4097, 65536, 100000};
    for (size_t n : sizes) {
        std::vector<uint32_t> h_in(n), h_ref(n), h_out(n);
        uint32_t rng = 0x12345678u + uint32_t(n);
        for (size_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            h_in[i] = rng;
        }
        h_ref = h_in;
        std::sort(h_ref.begin(), h_ref.end());

        size_t alloc_n = n ? n : 1;
        uint32_t *d_in = nullptr, *d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_in, alloc_n * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_out, alloc_n * sizeof(uint32_t)));
        if (n) CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

        size_t tb = 0;
        CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr, tb, d_in, d_out, n));
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));
        CUDA_OK(cub::DeviceRadixSort::SortKeys(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) CHECK(h_out[i] == h_ref[i]);
        }

        // Also SortKeysDescending
        std::reverse(h_ref.begin(), h_ref.end());
        CUDA_OK(cub::DeviceRadixSort::SortKeysDescending(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        if (n) {
            CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++) CHECK(h_out[i] == h_ref[i]);
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_in));
        CUDA_OK(cudaFree(d_out));
    }

    // 2b. SortPairs uint32_t keys + uint32_t vals with custom begin_bit/end_bit (stability check!)
    {
        const size_t n = 50000;
        std::vector<uint32_t> h_kin(n), h_vin(n), h_kout(n), h_vout(n);
        std::vector<std::pair<uint32_t, uint32_t>> ref(n);
        uint32_t rng = 0xCAFEBABEu;
        const int begin_bit = 4;
        const int end_bit = 21; // 17 bits -> 5 passes (non-multiple of 4, odd count!)
        const uint32_t slice_mask = ((1u << (end_bit - begin_bit)) - 1u) << begin_bit;
        for (size_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            // Include colliding keys and noisy bits outside [begin_bit, end_bit)
            h_kin[i] = (rng & 0xFFE0000Fu) | ((rng & 0x3FFu) << begin_bit);
            h_vin[i] = uint32_t(i);
            ref[i] = {h_kin[i], h_vin[i]};
        }
        std::stable_sort(ref.begin(), ref.end(), [slice_mask](const auto& a, const auto& b) {
            return (a.first & slice_mask) < (b.first & slice_mask);
        });

        uint32_t *d_kin, *d_kout, *d_vin, *d_vout;
        CUDA_OK(cudaMalloc(&d_kin, n * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_kout, n * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_vin, n * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_vout, n * sizeof(uint32_t)));
        CUDA_OK(cudaMemcpy(d_kin, h_kin.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_vin, h_vin.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

        size_t tb = 0;
        CUDA_OK(cub::DeviceRadixSort::SortPairs(nullptr, tb, d_kin, d_kout, d_vin, d_vout, n,
                                                begin_bit, end_bit));
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));
        CUDA_OK(cub::DeviceRadixSort::SortPairs(d_tmp, tb, d_kin, d_kout, d_vin, d_vout, n,
                                                begin_bit, end_bit));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_kout.data(), d_kout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_vout.data(), d_vout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            CHECK(h_kout[i] == ref[i].first);
            CHECK(h_vout[i] == ref[i].second);
        }

        // Also SortPairsDescending with custom bit range (stability check!)
        for (size_t i = 0; i < n; i++) ref[i] = {h_kin[i], h_vin[i]};
        std::stable_sort(ref.begin(), ref.end(), [slice_mask](const auto& a, const auto& b) {
            return (a.first & slice_mask) > (b.first & slice_mask);
        });
        CUDA_OK(cub::DeviceRadixSort::SortPairsDescending(d_tmp, tb, d_kin, d_kout, d_vin, d_vout,
                                                          n, begin_bit, end_bit));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_kout.data(), d_kout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_vout.data(), d_vout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            CHECK(h_kout[i] == ref[i].first);
            CHECK(h_vout[i] == ref[i].second);
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_kin));
        CUDA_OK(cudaFree(d_kout));
        CUDA_OK(cudaFree(d_vin));
        CUDA_OK(cudaFree(d_vout));
    }

    // 2c. SortPairs uint64_t keys + uint32_t vals (matches gpu_struct_index.cuh!)
    {
        const size_t n = 40000;
        std::vector<uint64_t> h_kin(n), h_kout(n);
        std::vector<uint32_t> h_vin(n), h_vout(n);
        std::vector<std::pair<uint64_t, uint32_t>> ref(n);
        uint64_t rng = 0xDEADBEEFCAFEBABEULL;
        for (size_t i = 0; i < n; i++) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            uint64_t k = rng * 0x2545F4914F6CDD1DULL;
            if ((i & 15u) == 0u) k &= 0xFFFF00000000FFFFULL; // force high/low duplicates
            h_kin[i] = k;
            h_vin[i] = uint32_t(i);
            ref[i] = {k, uint32_t(i)};
        }
        std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        uint64_t *d_kin, *d_kout;
        uint32_t *d_vin, *d_vout;
        CUDA_OK(cudaMalloc(&d_kin, n * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_kout, n * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_vin, n * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_vout, n * sizeof(uint32_t)));
        CUDA_OK(cudaMemcpy(d_kin, h_kin.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_vin, h_vin.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

        size_t tb = 0;
        CUDA_OK(cub::DeviceRadixSort::SortPairs(nullptr, tb, d_kin, d_kout, d_vin, d_vout, n));
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));
        CUDA_OK(cub::DeviceRadixSort::SortPairs(d_tmp, tb, d_kin, d_kout, d_vin, d_vout, n));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_kout.data(), d_kout, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_vout.data(), d_vout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            CHECK(h_kout[i] == ref[i].first);
            CHECK(h_vout[i] == ref[i].second);
        }

        // Also SortPairsDescending on uint64_t keys
        for (size_t i = 0; i < n; i++) ref[i] = {h_kin[i], h_vin[i]};
        std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        CUDA_OK(cub::DeviceRadixSort::SortPairsDescending(d_tmp, tb, d_kin, d_kout, d_vin, d_vout,
                                                          n));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_kout.data(), d_kout, n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_vout.data(), d_vout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            CHECK(h_kout[i] == ref[i].first);
            CHECK(h_vout[i] == ref[i].second);
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_kin));
        CUDA_OK(cudaFree(d_kout));
        CUDA_OK(cudaFree(d_vin));
        CUDA_OK(cudaFree(d_vout));
    }

    // 2d. Signed int32_t keys
    {
        const size_t n = 10000;
        std::vector<int32_t> h_in(n), h_ref(n), h_out(n);
        uint32_t rng = 0x55AA55AAu;
        for (size_t i = 0; i < n; i++) {
            rng = rng * 1664525u + 1013904223u;
            h_in[i] = static_cast<int32_t>(rng);
        }
        h_in[0] = INT32_MIN;
        h_in[1] = INT32_MAX;
        h_in[2] = -1;
        h_in[3] = 0;
        h_ref = h_in;
        std::sort(h_ref.begin(), h_ref.end());

        int32_t *d_in, *d_out;
        CUDA_OK(cudaMalloc(&d_in, n * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_out, n * sizeof(int32_t)));
        CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        size_t tb = 0;
        CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr, tb, d_in, d_out, n));
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));
        CUDA_OK(cub::DeviceRadixSort::SortKeys(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) CHECK(h_out[i] == h_ref[i]);
        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_in));
        CUDA_OK(cudaFree(d_out));
    }

    std::printf("[PASS] DeviceRadixSort (SortKeys/SortPairs/Descending, u32/i32/u64, bit slices)\n");
}

// ============================================================
// 3. DeviceReduce::Sum (uint32_t, int32_t, uint64_t) + Min/Max
// ============================================================

template <class T>
static void test_device_reduce(const char* label) {
    const size_t sizes[] = {0, 1, 17, 256, 513, 65536, 100000};
    for (size_t n : sizes) {
        std::vector<T> h_in(n);
        T sum_ref = 0;
        for (size_t i = 0; i < n; i++) {
            T v = static_cast<T>(std::is_signed_v<T> ? (int((i * 13u) % 23u) - 11)
                                                     : ((i * 13u) % 29u + 1u));
            h_in[i] = v;
            sum_ref = static_cast<T>(sum_ref + v);
        }
        size_t alloc_n = n ? n : 1;
        T *d_in = nullptr, *d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_in, alloc_n * sizeof(T)));
        CUDA_OK(cudaMalloc(&d_out, sizeof(T)));
        if (n) CUDA_OK(cudaMemcpy(d_in, h_in.data(), n * sizeof(T), cudaMemcpyHostToDevice));

        size_t tb = 0;
        CUDA_OK(cub::DeviceReduce::Sum(nullptr, tb, d_in, d_out, n));
        void* d_tmp = nullptr;
        CUDA_OK(cudaMalloc(&d_tmp, tb));
        CUDA_OK(cub::DeviceReduce::Sum(d_tmp, tb, d_in, d_out, n));
        CUDA_OK(cudaDeviceSynchronize());
        T got = 0;
        CUDA_OK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
        CHECK(got == sum_ref);

        if (n > 0) {
            T min_ref = *std::min_element(h_in.begin(), h_in.end());
            T max_ref = *std::max_element(h_in.begin(), h_in.end());
            CUDA_OK(cub::DeviceReduce::Min(d_tmp, tb, d_in, d_out, n));
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
            CHECK(got == min_ref);
            CUDA_OK(cub::DeviceReduce::Max(d_tmp, tb, d_in, d_out, n));
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
            CHECK(got == max_ref);
        }

        CUDA_OK(cudaFree(d_tmp));
        CUDA_OK(cudaFree(d_in));
        CUDA_OK(cudaFree(d_out));
    }
    std::printf("[PASS] DeviceReduce::Sum/Min/Max (%s)\n", label);
}

// ============================================================
// 4. BlockReduce & BlockScan inside __shared__ union (matching gpu_struct_index.cuh!)
// ============================================================

static constexpr int kIdxThreads = 256;

__global__ void k_test_block_primitives(const int32_t* d_in_i, const uint32_t* d_in_u,
                                        int32_t* d_red_i, uint32_t* d_red_u,
                                        int32_t* d_scan_excl_i, uint32_t* d_scan_excl_u,
                                        uint32_t* d_scan_incl_u, uint32_t* d_agg_u) {
    using BlockReduceI = cub::BlockReduce<int32_t, kIdxThreads>;
    using BlockReduceU = cub::BlockReduce<uint32_t, kIdxThreads>;
    using BlockScanI = cub::BlockScan<int32_t, kIdxThreads>;
    using BlockScanU = cub::BlockScan<uint32_t, kIdxThreads>;

    __shared__ union {
        typename BlockReduceI::TempStorage ri;
        typename BlockReduceU::TempStorage ru;
        typename BlockScanI::TempStorage si;
        typename BlockScanU::TempStorage su;
    } s_tmp;

    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * kIdxThreads + tid;
    int32_t vi = d_in_i[idx];
    uint32_t vu = d_in_u[idx];

    int32_t sum_i = BlockReduceI(s_tmp.ri).Sum(vi);
    __syncthreads();
    uint32_t sum_u = BlockReduceU(s_tmp.ru).Sum(vu);
    __syncthreads();

    if (tid == 0) {
        d_red_i[blockIdx.x] = sum_i;
        d_red_u[blockIdx.x] = sum_u;
    }

    int32_t excl_i = 0;
    BlockScanI(s_tmp.si).ExclusiveSum(vi, excl_i);
    __syncthreads();

    uint32_t excl_u = 0, agg_u = 0;
    BlockScanU(s_tmp.su).ExclusiveSum(vu, excl_u, agg_u);
    __syncthreads();

    uint32_t incl_u = 0;
    BlockScanU(s_tmp.su).InclusiveSum(vu, incl_u);

    d_scan_excl_i[idx] = excl_i;
    d_scan_excl_u[idx] = excl_u;
    d_scan_incl_u[idx] = incl_u;
    if (tid == 0) d_agg_u[blockIdx.x] = agg_u;
}

static void test_block_primitives() {
    const int blocks = 4;
    const int n = blocks * kIdxThreads;
    std::vector<int32_t> h_i(n), h_excl_i(n), h_red_i(blocks);
    std::vector<uint32_t> h_u(n), h_excl_u(n), h_incl_u(n), h_red_u(blocks), h_agg_u(blocks);
    for (int i = 0; i < n; i++) {
        h_i[i] = (i % 11) - 5;
        h_u[i] = uint32_t((i * 7) % 13 + 1);
    }

    int32_t *d_in_i, *d_red_i, *d_scan_excl_i;
    uint32_t *d_in_u, *d_red_u, *d_scan_excl_u, *d_scan_incl_u, *d_agg_u;
    CUDA_OK(cudaMalloc(&d_in_i, n * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_in_u, n * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_red_i, blocks * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_red_u, blocks * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_scan_excl_i, n * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_scan_excl_u, n * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_scan_incl_u, n * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_agg_u, blocks * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_in_i, h_i.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_in_u, h_u.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    k_test_block_primitives<<<blocks, kIdxThreads>>>(d_in_i, d_in_u, d_red_i, d_red_u,
                                                     d_scan_excl_i, d_scan_excl_u, d_scan_incl_u,
                                                     d_agg_u);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaMemcpy(h_red_i.data(), d_red_i, blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_red_u.data(), d_red_u, blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_excl_i.data(), d_scan_excl_i, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_excl_u.data(), d_scan_excl_u, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_incl_u.data(), d_scan_incl_u, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_agg_u.data(), d_agg_u, blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (int b = 0; b < blocks; b++) {
        int32_t acc_i = 0;
        uint32_t acc_u = 0;
        for (int t = 0; t < kIdxThreads; t++) {
            int idx = b * kIdxThreads + t;
            CHECK(h_excl_i[idx] == acc_i);
            CHECK(h_excl_u[idx] == acc_u);
            acc_i += h_i[idx];
            acc_u += h_u[idx];
            CHECK(h_incl_u[idx] == acc_u);
        }
        CHECK(h_red_i[b] == acc_i);
        CHECK(h_red_u[b] == acc_u);
        CHECK(h_agg_u[b] == acc_u);
    }

    CUDA_OK(cudaFree(d_in_i));
    CUDA_OK(cudaFree(d_in_u));
    CUDA_OK(cudaFree(d_red_i));
    CUDA_OK(cudaFree(d_red_u));
    CUDA_OK(cudaFree(d_scan_excl_i));
    CUDA_OK(cudaFree(d_scan_excl_u));
    CUDA_OK(cudaFree(d_scan_incl_u));
    CUDA_OK(cudaFree(d_agg_u));
    std::printf("[PASS] BlockReduce & BlockScan inside __shared__ union\n");
}

// ============================================================
// 5. Device intrinsics: __clz, __clzll, __ffs, __ffsll, __popc, __popcll,
//    __brev, __brevll, __funnelshift_r, __syncwarp, __nanosleep,
//    __match_any_sync (32-bit & 64-bit), __ldg, 32/64-bit global & shared atomics
// ============================================================

struct BitResults {
    int32_t clz32;
    int32_t clz64;
    int32_t ffs32;
    int32_t ffs64;
    uint32_t popc32;
    uint32_t popc64;
    uint32_t brev32;
    uint64_t brev64;
    uint32_t fshr;
};

__global__ void k_test_bit_intrinsics(const uint32_t* d_u32, const uint64_t* d_u64,
                                      BitResults* d_out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = __ldg(d_u32 + i);
    uint64_t b = __ldg(d_u64 + i);
    BitResults r{};
    r.clz32 = __clz(static_cast<int>(a));
    r.clz64 = __clzll(static_cast<long long>(b));
    r.ffs32 = __ffs(static_cast<int>(a));
    r.ffs64 = __ffsll(static_cast<long long>(b));
    r.popc32 = __popc(a);
    r.popc64 = __popcll(static_cast<unsigned long long>(b));
    r.brev32 = __brev(a);
    r.brev64 = __brevll(static_cast<unsigned long long>(b));
    r.fshr = __funnelshift_r(a, static_cast<uint32_t>(b), (i * 7u) & 31u);
    d_out[i] = r;
}

__global__ void k_test_warp_and_atomics(const uint32_t* d_k32, const uint64_t* d_k64,
                                        uint32_t* d_m32, uint32_t* d_m64,
                                        uint32_t* d_sync_out, uint32_t* d_g32, uint64_t* d_g64) {
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_atom32;
    __shared__ uint64_t s_atom64;

    uint32_t lane = threadIdx.x;
    if (lane == 0u) {
        s_slot = 0x13579BDFu;
        s_atom32 = 0u;
        s_atom64 = 0ULL;
    }
    __syncwarp();
    uint32_t seen = s_slot;
    __nanosleep(64u);
    d_sync_out[lane] = seen;

    uint32_t k32 = d_k32[lane];
    uint64_t k64 = d_k64[lane];
    d_m32[lane] = static_cast<uint32_t>(__match_any_sync(0xFFFFFFFFu, k32));
    d_m64[lane] = static_cast<uint32_t>(__match_any_sync(0xFFFFFFFFu, k64));

    atomicAdd(&s_atom32, lane + 1u);
    atomicAdd(&s_atom64, uint64_t(lane + 1u) * 0x100000001ULL);
    atomicAdd(d_g32, lane + 1u);
    atomicAdd(d_g64, uint64_t(lane + 1u) * 0x100000001ULL);
    __syncthreads();
    if (lane == 0u) {
        d_g32[1] = s_atom32;
        d_g64[1] = s_atom64;
    }
}

static uint32_t host_brev32(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 32; i++) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

static uint64_t host_brev64(uint64_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 64; i++) r = (r << 1) | ((x >> i) & 1ULL);
    return r;
}

static void test_intrinsics() {
    const uint32_t h_u32[] = {0u, 1u, 2u, 0x80000000u, 0xFFFFFFFFu, 0x00F0A510u, 0x12345678u, 0x00010000u};
    const uint64_t h_u64[] = {
        0ULL,
        1ULL,
        1ULL << 31,
        1ULL << 32,
        1ULL << 63,
        0xFFFFFFFFFFFFFFFFULL,
        0x0000F00000000000ULL,
        0x0123456789ABCDEFULL,
    };
    constexpr uint32_t N = 8;

    uint32_t* d_u32;
    uint64_t* d_u64;
    BitResults* d_res;
    CUDA_OK(cudaMalloc(&d_u32, N * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_u64, N * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_res, N * sizeof(BitResults)));
    CUDA_OK(cudaMemcpy(d_u32, h_u32, N * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u64, h_u64, N * sizeof(uint64_t), cudaMemcpyHostToDevice));

    k_test_bit_intrinsics<<<1, 32>>>(d_u32, d_u64, d_res, N);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    BitResults h_res[N];
    CUDA_OK(cudaMemcpy(h_res, d_res, N * sizeof(BitResults), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < N; i++) {
        uint32_t a = h_u32[i];
        uint64_t b = h_u64[i];
        int32_t exp_clz32 = a ? __builtin_clz(a) : 32;
        int32_t exp_clz64 = b ? __builtin_clzll(b) : 64;
        int32_t exp_ffs32 = a ? (__builtin_ctz(a) + 1) : 0;
        int32_t exp_ffs64 = b ? (__builtin_ctzll(b) + 1) : 0;
        uint32_t exp_popc32 = static_cast<uint32_t>(__builtin_popcount(a));
        uint32_t exp_popc64 = static_cast<uint32_t>(__builtin_popcountll(b));
        uint32_t exp_brev32 = host_brev32(a);
        uint64_t exp_brev64 = host_brev64(b);
        uint32_t sh = (i * 7u) & 31u;
        uint32_t exp_fshr = sh ? ((a >> sh) | (static_cast<uint32_t>(b) << (32u - sh))) : a;

        CHECK(h_res[i].clz32 == exp_clz32);
        CHECK(h_res[i].clz64 == exp_clz64);
        CHECK(h_res[i].ffs32 == exp_ffs32);
        CHECK(h_res[i].ffs64 == exp_ffs64);
        CHECK(h_res[i].popc32 == exp_popc32);
        CHECK(h_res[i].popc64 == exp_popc64);
        CHECK(h_res[i].brev32 == exp_brev32);
        CHECK(h_res[i].brev64 == exp_brev64);
        CHECK(h_res[i].fshr == exp_fshr);
    }
    CUDA_OK(cudaFree(d_u32));
    CUDA_OK(cudaFree(d_u64));
    CUDA_OK(cudaFree(d_res));

    // Warp intrinsics + __syncwarp + __nanosleep + __match_any_sync (32-bit & 64-bit) + 32/64 atomics
    uint32_t h_k32[32], h_m32[32], h_m64[32], h_sync[32], h_g32[2] = {0, 0};
    uint64_t h_k64[32], h_g64[2] = {0, 0};
    for (uint32_t i = 0; i < 32; i++) {
        // Mix colliding values and unique values across 32 lanes
        h_k32[i] = (i < 16) ? (i % 4u) : (100u + i);
        // Same low 32 bits, different high 32 bits to verify full 64-bit match!
        h_k64[i] = (i < 16) ? ((uint64_t(i % 3u) << 40) | 0xDEADBEEFULL)
                            : ((uint64_t(i) << 33) | 0x12345678ULL);
    }
    uint32_t *d_k32, *d_m32, *d_m64, *d_sync, *d_g32;
    uint64_t *d_k64, *d_g64;
    CUDA_OK(cudaMalloc(&d_k32, 32 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_k64, 32 * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_m32, 32 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_m64, 32 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_sync, 32 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_g32, 2 * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_g64, 2 * sizeof(uint64_t)));
    CUDA_OK(cudaMemcpy(d_k32, h_k32, 32 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_k64, h_k64, 32 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_g32, 0, 2 * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_g64, 0, 2 * sizeof(uint64_t)));

    k_test_warp_and_atomics<<<1, 32>>>(d_k32, d_k64, d_m32, d_m64, d_sync, d_g32, d_g64);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaMemcpy(h_m32, d_m32, 32 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_m64, d_m64, 32 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_sync, d_sync, 32 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_g32, d_g32, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_g64, d_g64, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    for (uint32_t i = 0; i < 32; i++) {
        CHECK(h_sync[i] == 0x13579BDFu);
        uint32_t exp32 = 0, exp64 = 0;
        for (uint32_t j = 0; j < 32; j++) {
            if (h_k32[j] == h_k32[i]) exp32 |= (1u << j);
            if (h_k64[j] == h_k64[i]) exp64 |= (1u << j);
        }
        CHECK(h_m32[i] == exp32);
        CHECK(h_m64[i] == exp64);
    }
    const uint32_t expected_sum32 = (32u * 33u) / 2u;
    const uint64_t expected_sum64 = uint64_t(expected_sum32) * 0x100000001ULL;
    CHECK(h_g32[0] == expected_sum32);
    CHECK(h_g32[1] == expected_sum32);
    CHECK(h_g64[0] == expected_sum64);
    CHECK(h_g64[1] == expected_sum64);

    CUDA_OK(cudaFree(d_k32));
    CUDA_OK(cudaFree(d_k64));
    CUDA_OK(cudaFree(d_m32));
    CUDA_OK(cudaFree(d_m64));
    CUDA_OK(cudaFree(d_sync));
    CUDA_OK(cudaFree(d_g32));
    CUDA_OK(cudaFree(d_g64));
    std::printf("[PASS] Device intrinsics (__clz/ll, __ffs/ll, __popc/ll, __brev/ll, __funnelshift_r, __syncwarp, __nanosleep, __match_any_sync 32/64, atomics 32/64)\n");
}

// ============================================================
// 6. CUDA runtime API aliases
// ============================================================

__global__ void k_dummy_attr(uint32_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 42u;
}

static void test_cuda_runtime_apis() {
    // cudaDeviceSetLimit / cudaDeviceGetLimit
    CUDA_OK(cudaDeviceSetLimit(cudaLimitStackSize, 49152));
    size_t stack_lim = 0;
    CUDA_OK(cudaDeviceGetLimit(&stack_lim, cudaLimitStackSize));
    CHECK(stack_lim == 49152);
    CUDA_OK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1u << 20));
    CUDA_OK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 8u << 20));

    // cudaHostRegister / cudaHostUnregister
    std::vector<uint32_t> host_buf(1024, 0xA5A55A5Au);
    CUDA_OK(cudaHostRegister(host_buf.data(), host_buf.size() * sizeof(uint32_t),
                             cudaHostRegisterDefault));
    uint32_t* d_buf = nullptr;
    CUDA_OK(cudaMalloc(&d_buf, host_buf.size() * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_buf, host_buf.data(), host_buf.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));
    std::fill(host_buf.begin(), host_buf.end(), 0u);
    CUDA_OK(cudaMemcpy(host_buf.data(), d_buf, host_buf.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));
    for (uint32_t v : host_buf) CHECK(v == 0xA5A55A5Au);
    CUDA_OK(cudaFree(d_buf));
    CUDA_OK(cudaHostUnregister(host_buf.data()));

    // cudaFuncSetAttribute (both function pointer and const void* overload!)
    CUDA_OK(cudaFuncSetAttribute(k_dummy_attr, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxL1));
    CUDA_OK(cudaFuncSetAttribute(reinterpret_cast<const void*>(k_dummy_attr),
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared));
    CUDA_OK(cudaFuncSetAttribute(k_dummy_attr, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutDefault));
    CUDA_OK(cudaFuncSetAttribute(k_dummy_attr, cudaFuncAttributeMaxDynamicSharedMemorySize, 0));

    // cudaOccupancy*
    int active_blocks = 0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, k_dummy_attr, 128, 0));
    CHECK(active_blocks > 0);
    int active_blocks2 = 0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &active_blocks2, reinterpret_cast<const void*>(k_dummy_attr), 128, 0, cudaOccupancyDefault));
    CHECK(active_blocks2 > 0);
    int min_grid = 0, block_size = 0;
    CUDA_OK(cudaOccupancyMaxPotentialBlockSize(&min_grid, &block_size, k_dummy_attr, 0, 0));
    CHECK(min_grid > 0 && block_size > 0);

    // Verify k_dummy_attr still launches cleanly
    uint32_t* d_out = nullptr;
    CUDA_OK(cudaMalloc(&d_out, sizeof(uint32_t)));
    k_dummy_attr<<<1, 32>>>(d_out);
    CUDA_OK(cudaDeviceSynchronize());
    uint32_t val = 0;
    CUDA_OK(cudaMemcpy(&val, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(val == 42u);
    CUDA_OK(cudaFree(d_out));

    std::printf("[PASS] CUDA runtime aliases (HostRegister, DeviceLimit, FuncAttribute, Occupancy)\n");
}

int main() {
    test_cuda_runtime_apis();
    test_intrinsics();
    test_block_primitives();
    test_exclusive_scan_noncommutative();
    test_exclusive_and_inclusive_sum<uint32_t>("uint32_t");
    test_exclusive_and_inclusive_sum<int32_t>("int32_t");
    test_exclusive_and_inclusive_sum<uint64_t>("uint64_t");
    test_device_reduce<uint32_t>("uint32_t");
    test_device_reduce<int32_t>("int32_t");
    test_device_reduce<uint64_t>("uint64_t");
    test_radix_sort();
    std::printf("ALL CUB COMPATIBILITY TESTS PASSED!\n");
    return 0;
}
