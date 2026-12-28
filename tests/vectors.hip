// Use nonzero starts for both vector widths. A single element offset uses
// different byte counts in an array of pairs and an array of four-vectors.
#include <cstdio>
#include <hip/hip_runtime.h>

static_assert(alignof(float2) == 8 && alignof(int2) == 8 && alignof(uint2) == 8);
static_assert(alignof(float4) == 16 && alignof(int4) == 16 && alignof(uint4) == 16);

__global__ void rearrange(float2* pairs, float gain, float4* quads, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float2 v = pairs[i];
        float2 scaled = make_float2(v.y, v.x) * gain;
        float4 q = make_float4(scaled.x, scaled.y, v.x, v.y);
        q = make_float4(q.y, q.x, q.z, q.w);
        quads[i] = q;
        pairs[i] = make_float2(q.w, q.z);
    }
}

__global__ void integers(const int2* signed_in, uint4* unsigned_out, unsigned n, int4* signed_out,
                         uint2* unsigned_in) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int2 p = make_int2(signed_in[i].y, signed_in[i].x);
        int4 q = make_int4(p.x, p.y, -p.x, -p.y);
        signed_out[i] = make_int4(q.z, q.w, q.x, q.y);
        uint2 u = make_uint2(unsigned_in[i].x, unsigned_in[i].y);
        uint4 expanded = make_uint4(u.x, u.y, u.x ^ u.y, u.x + u.y);
        unsigned_out[i] = expanded;
        unsigned_in[i] = make_uint2(expanded.w, expanded.z);
    }
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 67;
    float2* pairs;
    float4* quads;
    int2* si;
    int4* so;
    uint2* ui;
    uint4* uo;
    CHECK(hipMallocManaged(&pairs, (n + 2) * sizeof(float2)) == hipSuccess);
    CHECK(hipMallocManaged(&quads, (n + 2) * sizeof(float4)) == hipSuccess);
    CHECK(hipMallocManaged(&si, (n + 2) * sizeof(int2)) == hipSuccess);
    CHECK(hipMallocManaged(&so, (n + 2) * sizeof(int4)) == hipSuccess);
    CHECK(hipMallocManaged(&ui, (n + 2) * sizeof(uint2)) == hipSuccess);
    CHECK(hipMallocManaged(&uo, (n + 2) * sizeof(uint4)) == hipSuccess);

    for (unsigned i = 0; i < n + 2; ++i) {
        pairs[i] = make_float2(float(i), -float(i) - 0.5f);
        quads[i] = make_float4(42, 42, 42, 42);
        si[i] = make_int2(int(i), -int(i) - 3);
        so[i] = make_int4(42, 42, 42, 42);
        ui[i] = make_uint2(i, 0x80000000u + i);
        uo[i] = make_uint4(42, 42, 42, 42);
    }
    // Misaligned vector rejection is specific to Aurora's module runtime
    // and is exercised by rtc.cpp. This client also runs under AMD HIP.
    rearrange<<<3, 32>>>(pairs + 1, 2.0f, quads + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    integers<<<3, 32>>>(si + 1, uo + 1, n, so + 1, ui + 1);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n + 2; ++i) {
        if (i == 0 || i == n + 1) {
            CHECK(pairs[i].x == float(i) && quads[i].w == 42);
            CHECK(so[i].x == 42 && ui[i].x == i && uo[i].x == 42);
            continue;
        }
        const float x = float(i), y = -x - 0.5f;
        CHECK(pairs[i].x == y && pairs[i].y == x);
        CHECK(quads[i].x == 2 * x && quads[i].y == 2 * y && quads[i].z == x && quads[i].w == y);
        CHECK(so[i].x == int(i) + 3 && so[i].y == -int(i) && so[i].z == -int(i) - 3 &&
              so[i].w == int(i));
        CHECK(uo[i].x == i && uo[i].y == 0x80000000u + i);
        CHECK(uo[i].z == 0x80000000u && uo[i].w == 0x80000000u + 2 * i);
        CHECK(ui[i].x == uo[i].w && ui[i].y == uo[i].z);
    }
    CHECK(hipFree(pairs) == hipSuccess);
    CHECK(hipFree(quads) == hipSuccess);
    CHECK(hipFree(si) == hipSuccess);
    CHECK(hipFree(so) == hipSuccess);
    CHECK(hipFree(ui) == hipSuccess);
    CHECK(hipFree(uo) == hipSuccess);
    std::puts("Vector layout, constructors, components and aligned subviews passed");
}
