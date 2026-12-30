// Operations LLVM forms while optimizing ordinary HIP source. Each kernel
// has a host reference, or runs on both sides as a __host__ __device__ helper.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define OK(x) CHECK((x) == hipSuccess)

constexpr int N = 64;

// Pointers whose allocation depends on data.
__shared__ int scratch[N];
__global__ void choose(const int* a, int* b, int* out, int limit) {
    int i = threadIdx.x;
    scratch[i] = 1000 + i;
    __syncthreads();
    const int* p = i % 3 == 0 ? a : i % 3 == 1 ? b : scratch;
    out[i] = p[i];
    // A loop which moves to another allocation after its first iteration.
    const int* q = a;
    int total = 0;
    for (int j = 0; j < limit; ++j) {
        total += q[(i + j) % limit];
        q = (i + j) % 2 ? b : scratch;
    }
    out[N + i] = total;
    int local[2] = {i, -i};
    int* store = i & 1 ? &out[2 * N + i] : &local[i >> 1 & 1];
    *store = 5;
    if (!(i & 1)) out[2 * N + i] = local[0] * 1000 + local[1];
}
__global__ void optional(int* a, int* out, int use) {
    int* p = nullptr;
    if (use > int(threadIdx.x)) p = a;
    out[threadIdx.x] = p ? atomicAdd(p + 1, 1) >= 0 : -1;
}
__global__ void replaceNull(const int* a, int* out) {
    __shared__ int fallback[N];
    fallback[threadIdx.x] = 7 * threadIdx.x;
    __syncthreads();
    if (!a) a = fallback;
    out[threadIdx.x] = a[N - 1 - threadIdx.x];
}
__global__ void chooseAtomic(int* a, int* b) {
    int* p = threadIdx.x & 1 ? a : b;
    atomicAdd(p, int(threadIdx.x));
}

// Elements of a vector selected at run time, and values in private memory.
__global__ void vectors(float4* data, float2* out, int n) {
    int i = threadIdx.x;
    float4 v = data[i];
    float2 pair = i & 1 ? make_float2(v.x, v.w) : make_float2(v.z, v.y);
    for (int j = 0; j < n; ++j) pair = make_float2(pair.y + 1, pair.x * 2);
    out[i] = pair;
}
struct Packed { unsigned char a, b, c; };
__global__ void records(Packed* data, const char* bytes, int* out, long long* unaligned) {
    int i = threadIdx.x;
    Packed p = data[i];
    p.b += 1;
    data[i] = p;
    int word;
    memcpy(&word, bytes + 1 + i, sizeof(word));
    out[i] = word;
    long long wide;
    memcpy(&wide, bytes + 3 + i, sizeof(wide));
    memcpy(reinterpret_cast<char*>(unaligned) + 9 * i + 1, &wide, sizeof(wide));
}
__global__ void copies(unsigned char* dst, const unsigned char* src, size_t n, int value) {
    memcpy(dst + 1, src + 2, n);
    memset(dst + 100, value, n);
    int local[12] = {};
    local[threadIdx.x + 3] = value;
    int sum = 0;
    for (int i = 0; i < int(n) && i < 12; ++i) sum += local[i];
    dst[0] = sum;
}

// Integer operations on odd and extended widths.
struct Integers {
    unsigned long long mulhi;
    long long smulhi;
    unsigned uadd, usub;
    int sadd, ssub;
    unsigned long long uadd64, usub64, shifted, swapped;
    long long sadd64, ssub64, abs64;
    unsigned short narrow;
    signed char small;
    int wrapped;
};
template<class T> __host__ __device__ T limit(bool low) {
    if (T(-1) > T(0)) return low ? T(0) : T(-1);
    T min = T(1ull << (8 * sizeof(T) - 1));
    return low ? min : T(~min);
}
template<class T> __host__ __device__ T addSat(T a, T b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_elementwise_add_sat(a, b);
#else
    T r;
    return __builtin_add_overflow(a, b, &r) ? limit<T>(T(-1) < T(0) && a < 0) : r;
#endif
}
template<class T> __host__ __device__ T subSat(T a, T b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_elementwise_sub_sat(a, b);
#else
    T r;
    return __builtin_sub_overflow(a, b, &r) ? limit<T>(T(-1) > T(0) || a < 0) : r;
#endif
}
// Every signed and unsigned width reports a wrapped result.
template<class T> __host__ __device__ int overflows(T a, T b) {
    T r;
    return __builtin_add_overflow(a, b, &r) | __builtin_sub_overflow(a, b, &r) << 1
         | __builtin_mul_overflow(a, b, &r) << 2;
}
__host__ __device__ Integers integers(unsigned long long a, unsigned long long b) {
    Integers r{};
    r.mulhi = (unsigned long long)((unsigned __int128)a * b >> 64);
    r.smulhi = (long long)((__int128)(long long)a * (long long)b >> 64);
    r.uadd = addSat(unsigned(a), unsigned(b));
    r.usub = subSat(unsigned(a), unsigned(b));
    r.sadd = addSat(int(a), int(b));
    r.ssub = subSat(int(a), int(b));
    r.uadd64 = addSat(a, b);
    r.usub64 = subSat(a, b);
    r.sadd64 = addSat((long long)a, (long long)b);
    r.ssub64 = subSat((long long)a, (long long)b);
    unsigned __int128 x = (unsigned __int128)a << 64 | b;
    r.shifted = (unsigned long long)((x + ((unsigned __int128)b << 32 | a)) >> (b & 63));
    r.shifted ^= (unsigned long long)((__int128)x >> 77) - (x < ((unsigned __int128)b << 64 | a));
    r.swapped = __builtin_bswap64(a) ^ __builtin_bswap32(unsigned(b));
    r.abs64 = (long long)a < 0 ? (long long)(0 - a) : (long long)a;
    r.narrow = addSat((unsigned short)a, (unsigned short)b) ^ __builtin_bswap16((unsigned short)b);
    r.wrapped = overflows(int(a), int(b)) | overflows(unsigned(a), unsigned(b)) << 3
              | overflows((long long)a, (long long)b) << 6 | overflows(a, b) << 9;
    r.small = subSat((signed char)a, (signed char)b);
    return r;
}
__global__ void integerKernel(const unsigned long long* a, const unsigned long long* b, Integers* out) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    out[i] = integers(a[i], b[i]);
}

// Atomics narrower than a word must not disturb their neighbors.
__global__ void narrowAtomics(unsigned short* x, _Float16* h, unsigned short* claimed) {
    int i = threadIdx.x & 3;
    __atomic_fetch_add(&x[i], (unsigned short)1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&h[i], (_Float16)(0.5f * (i + 1)), __ATOMIC_RELAXED);
    unsigned short expected = 0;
    if (__atomic_compare_exchange_n(&claimed[i], &expected, (unsigned short)(threadIdx.x + 1), false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
        __atomic_fetch_add(&claimed[4 + i], (unsigned short)1, __ATOMIC_RELAXED);
}

// Vector constants whose elements are all equal.
__global__ void splats(const __half2* h, const char4* c, float* out, int* sums, short2* store) {
    out[0] = __ockl_fdot2(h[0], __float2half2_rn(3), 0.5f, false);
    char4 three = make_char4(3, 3, 3, 3);
    sums[0] = amd_mixed_dot(c[0], three, 10, false);
    store[0] = make_short2(-7, -7);
}

__global__ void fences(int* data, int* out) {
    int i = threadIdx.x;
    data[i] = i;
    __threadfence_block();
    __threadfence();
    __threadfence_system();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("" ::: "memory");
    asm volatile("v_nop" ::: "memory");
    out[i] = data[i] + 1;
}

// Regression: cross-workgroup BDA publication with pre-warmed L0/L1 cache lines.
// Without Vulkan memory model MakeAvailable/MakeVisible barriers on __threadfence(),
// consumers on other CUs can read stale zero-initialized lines cached before publication.
struct PublishRec {
    unsigned kind;
    unsigned base;
    unsigned size;
    unsigned pad;
};

__global__ void bdaFencePublish(PublishRec* recs, unsigned* heads, unsigned* cnt, unsigned* bad) {
    if (threadIdx.x != 0u) return;
    unsigned sum = 0u;
    for (unsigned i = 1u; i < 64u; ++i) sum += recs[i].pad;
    if (sum == 0xdeadbeefu) *bad = 999u;
    for (unsigned iter = 0u; iter < 32u; ++iter) {
        unsigned cached = __atomic_load_n(&heads[iter], __ATOMIC_RELAXED);
        if (cached != 0xffffffffu) {
            __threadfence();
            if (recs[cached].kind != 13u || recs[cached].base != iter || recs[cached].size != 8u)
                atomicAdd(bad, 1u);
            continue;
        }
        unsigned id = atomicAdd(cnt, 1u);
        recs[id].kind = 13u;
        recs[id].base = iter;
        recs[id].size = 8u;
        __threadfence();
        unsigned prev = atomicCAS(&heads[iter], 0xffffffffu, id);
        if (prev != 0xffffffffu) {
            __threadfence();
            if (recs[prev].kind != 13u || recs[prev].base != iter || recs[prev].size != 8u)
                atomicAdd(bad, 1u);
        }
    }
}
__global__ void lanes(unsigned* lo, unsigned* hi, unsigned* lane) {
    int i = threadIdx.x;
    lo[i] = __mbcnt_lo(0xffffffffu, 0);
    hi[i] = __mbcnt_hi(0xffffffffu, 0);
    lane[i] = __mbcnt_hi(0xf0f0f0f0u, __mbcnt_lo(0x0f0f0f0fu, 3));
}

// The parameters of a template inside a macro have no source text.
#define SCALE_KERNEL(name)                                                                         \
    template <typename T, int Factor = 3> __global__ void name##Kernel(T* out, T x) {              \
        out[0] = x * Factor;                                                                       \
    }
SCALE_KERNEL(scale)

// A delay loop has no other effect, but must still take time.
__global__ void delay(unsigned long long ticks) {
    unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
}

int main() {
    int *a, *b, *out;
    OK(hipMallocManaged(&a, 4 * N));
    OK(hipMallocManaged(&b, 4 * N));
    OK(hipMallocManaged(&out, 12 * N));
    for (int i = 0; i < N; ++i) { a[i] = i; b[i] = 100 + i; }
    choose<<<1, N>>>(a, b, out, N);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) {
        CHECK(out[i] == (i % 3 == 0 ? i : i % 3 == 1 ? 100 + i : 1000 + i));
        int total = 0, base = 0;
        for (int j = 0; j < N; ++j) {
            total += base + (i + j) % N;
            base = (i + j) % 2 ? 100 : 1000;
        }
        CHECK(out[N + i] == total);
        int local[2] = {i, -i};
        local[i >> 1 & 1] = 5;
        CHECK(out[2 * N + i] == (i & 1 ? 5 : local[0] * 1000 + local[1]));
    }
    a[1] = 0;
    optional<<<1, N>>>(a, out, 10);
    OK(hipDeviceSynchronize());
    CHECK(a[1] == 10);
    for (int i = 0; i < N; ++i) CHECK(out[i] == (i < 10 ? 1 : -1));
    for (const int* p : {static_cast<const int*>(nullptr), static_cast<const int*>(b)}) {
        replaceNull<<<1, N>>>(p, out);
        OK(hipDeviceSynchronize());
        for (int i = 0; i < N; ++i) CHECK(out[i] == (p ? 100 + N - 1 - i : 7 * (N - 1 - i)));
        void* args[] = {&p, &out};
        OK(hipMemset(out, 0, 4 * N));
        OK(hipLaunchKernel(reinterpret_cast<const void*>(replaceNull), dim3(1), dim3(N), args, 0, nullptr));
        OK(hipDeviceSynchronize());
        CHECK(out[1] == (p ? 100 + N - 2 : 7 * (N - 2)));
    }
    a[0] = b[0] = 0;
    chooseAtomic<<<1, N>>>(a, b);
    OK(hipDeviceSynchronize());
    CHECK(a[0] == 1024 && b[0] == 992);

    float4* v;
    float2* pairs;
    OK(hipMallocManaged(&v, sizeof(*v) * N));
    OK(hipMallocManaged(&pairs, sizeof(*pairs) * N));
    for (int i = 0; i < N; ++i) v[i] = make_float4(i, i + 1, i + 2, i + 3);
    vectors<<<1, N>>>(v, pairs, 3);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) {
        float x = i & 1 ? v[i].x : v[i].z, y = i & 1 ? v[i].w : v[i].y;
        for (int j = 0; j < 3; ++j) { float t = x; x = y + 1; y = t * 2; }
        CHECK(pairs[i].x == x && pairs[i].y == y);
    }

    Packed* packed;
    char* bytes;
    long long* unaligned;
    OK(hipMallocManaged(&packed, sizeof(*packed) * N));
    OK(hipMallocManaged(&bytes, 256));
    OK(hipMallocManaged(&unaligned, 16 * N));
    std::memset(unaligned, 0x5a, 16 * N);
    for (int i = 0; i < N; ++i) packed[i] = {(unsigned char)i, 255, (unsigned char)(2 * i)};
    for (int i = 0; i < 256; ++i) bytes[i] = char(i * 37 + 11);
    records<<<1, N>>>(packed, bytes, out, unaligned);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) {
        CHECK(packed[i].a == i && packed[i].b == 0 && packed[i].c == 2 * i);
        CHECK(!std::memcmp(&out[i], bytes + 1 + i, 4));
        auto* p = reinterpret_cast<char*>(unaligned) + 9 * i;
        CHECK(p[0] == 0x5a && !std::memcmp(p + 1, bytes + 3 + i, 8));
    }
    unsigned char* dst;
    OK(hipMallocManaged(&dst, 256));
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(64), size_t(93)}) {
        std::memset(dst, 0xee, 256);
        copies<<<1, 1>>>(dst, reinterpret_cast<unsigned char*>(bytes), n, 9);
        OK(hipDeviceSynchronize());
        CHECK(!std::memcmp(dst + 1, bytes + 2, n) && dst[1 + n] == 0xee);
        for (size_t i = 0; i < 156; ++i) CHECK(dst[100 + i] == (i < n ? 9 : 0xee));
        CHECK(dst[0] == (n > 3 ? 9 : 0));
    }

    const unsigned long long edge[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff,
        0x80000000, 0xffffffff, 0x100000000, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff,
        0x123456789abcdef0, 0xfedcba9876543210};
    constexpr int E = sizeof(edge) / sizeof(*edge);
    unsigned long long *x, *y;
    Integers* results;
    OK(hipMallocManaged(&x, 8 * E * E));
    OK(hipMallocManaged(&y, 8 * E * E));
    OK(hipMallocManaged(&results, sizeof(Integers) * E * E));
    for (int i = 0; i < E * E; ++i) { x[i] = edge[i / E]; y[i] = edge[i % E]; }
    integerKernel<<<E, E>>>(x, y, results);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < E * E; ++i) {
        Integers want = integers(x[i], y[i]);
        const Integers& got = results[i];
#define SAME(f) do { if (got.f != want.f) { std::printf("%s(%llx, %llx): %llx, expected %llx\n", #f, \
        x[i], y[i], (unsigned long long)got.f, (unsigned long long)want.f); return 1; } } while (0)
        SAME(mulhi); SAME(smulhi); SAME(uadd); SAME(usub); SAME(sadd); SAME(ssub);
        SAME(uadd64); SAME(usub64); SAME(sadd64); SAME(ssub64); SAME(shifted); SAME(swapped);
        SAME(abs64); SAME(narrow); SAME(small); SAME(wrapped);
    }

    unsigned short *counts, *claimed;
    _Float16* halves;
    OK(hipMallocManaged(&counts, 16));
    OK(hipMallocManaged(&claimed, 16));
    OK(hipMallocManaged(&halves, 16));
    std::memset(claimed, 0, 16);
    std::memset(halves, 0, 16);
    for (int i = 0; i < 8; ++i) counts[i] = i == 1 ? 65535 : 0;
    narrowAtomics<<<4, N>>>(counts, halves, claimed);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 4; ++i) {
        CHECK(counts[i] == (i == 1 ? 63 : 64) && counts[4 + i] == 0);
        CHECK(float(halves[i]) == 32.f * (i + 1));
        CHECK(claimed[i] && (claimed[i] - 1) % 4 == i && claimed[4 + i] == 1);
    }
    halves[0] = 1; halves[1] = 2;
    splats<<<1, 1>>>(reinterpret_cast<__half2*>(halves), reinterpret_cast<char4*>(bytes), &v[0].x, out,
                     reinterpret_cast<short2*>(counts));
    OK(hipDeviceSynchronize());
    CHECK(v[0].x == 9.5f && out[0] == 10 + 3 * (bytes[0] + bytes[1] + bytes[2] + bytes[3]));
    CHECK(counts[0] == 65529 && counts[1] == 65529);
    fences<<<1, N>>>(a, out);
    unsigned *lo, *hi, *lane;
    OK(hipMallocManaged(&lo, 8 * N));
    OK(hipMallocManaged(&hi, 8 * N));
    OK(hipMallocManaged(&lane, 8 * N));
    lanes<<<1, 2 * N>>>(lo, hi, lane);
    OK(hipDeviceSynchronize());
    for (int i = 0; i < N; ++i) CHECK(out[i] == i + 1);
    hipDeviceProp_t props;
    OK(hipGetDeviceProperties(&props, 0));
    for (int i = 0; i < 2 * N; ++i) {
        unsigned n = i % props.warpSize;
        unsigned long long below = n ? ~0ull >> (64 - n) : 0;
        CHECK(lo[i] == unsigned(__builtin_popcountll(below & 0xffffffffull)));
        CHECK(hi[i] == unsigned(__builtin_popcountll(below >> 32)));
        CHECK(lane[i] == 3u + unsigned(__builtin_popcountll(below & 0xf0f0f0f00f0f0f0full)));
    }
    scaleKernel<int><<<1, 1>>>(out, 7);
    scaleKernel<int, 4><<<1, 1>>>(out + 1, 7);
    OK(hipDeviceSynchronize());
    CHECK(out[0] == 21 && out[1] == 28);
    delay<<<1, 1>>>(1);
    OK(hipDeviceSynchronize());
    auto begin = std::chrono::steady_clock::now();
    delay<<<1, 1>>>(100000000);
    OK(hipDeviceSynchronize());
    CHECK(std::chrono::steady_clock::now() - begin > std::chrono::milliseconds(1));
    PublishRec* recs;
    unsigned *pubHeads, *pubCnt, *pubBad;
    constexpr size_t pubCap = 4112;
    OK(hipMallocManaged(&recs, pubCap * sizeof(PublishRec)));
    OK(hipMallocManaged(&pubHeads, 32 * sizeof(unsigned)));
    OK(hipMallocManaged(&pubCnt, sizeof(unsigned)));
    OK(hipMallocManaged(&pubBad, sizeof(unsigned)));
    for (int pass = 0; pass < 8; ++pass) {
        std::memset(recs, 0, pubCap * sizeof(PublishRec));
        for (int i = 0; i < 32; ++i) pubHeads[i] = 0xffffffffu;
        *pubCnt = 1u;
        *pubBad = 0u;
        bdaFencePublish<<<128, 32>>>(recs, pubHeads, pubCnt, pubBad);
        OK(hipDeviceSynchronize());
        CHECK(*pubBad == 0u);
    }
    OK(hipFree(pubBad));
    OK(hipFree(pubCnt));
    OK(hipFree(pubHeads));
    OK(hipFree(recs));
    std::puts("lowering: ok");
    return 0;
}
