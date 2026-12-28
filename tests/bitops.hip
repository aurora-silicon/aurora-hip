// Cover every five-bit offset and width, including nonzero upper control
// bits. The CPU builds each expected value one bit at a time.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void fields(const unsigned* words, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 1024u) return;
    unsigned source = words[i / 1024u];
    unsigned insert = words[(i / 1024u + 1u) % n];
    unsigned offset = (i & 31u) | 0x80000020u;
    unsigned width = ((i >> 5u) & 31u) | 0xffffffe0u;
    // The native SDK's extraction expression requires a field that fits.
    unsigned extract = 0u;
    if ((offset & 31u) + (width & 31u) <= 32u)
        extract = __bitextract_u32(source, offset, width);
    out[2u * i] = extract;
    out[2u * i + 1u] = __bitinsert_u32(source, insert, offset, width);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned words[] = {0u, 0xffffffffu, 0x01234567u, 0x89abcdefu,
                                  0x55555555u, 0xaaaaaaaau, 0x80000000u, 1u};
    constexpr unsigned n = sizeof(words) / sizeof(words[0]);
    constexpr unsigned cases = n * 1024;
    std::vector<unsigned> host(2 * cases);
    unsigned *input{}, *output{};
    CHECK(hipMalloc(&input, sizeof(words)) == hipSuccess);
    CHECK(hipMalloc(&output, host.size() * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMemcpy(input, words, sizeof(words), hipMemcpyHostToDevice) == hipSuccess);
    fields<<<cases / 64, 64>>>(input, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), output, host.size() * sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    for (unsigned i = 0; i < cases; ++i) {
        unsigned source = words[i / 1024], insert = words[(i / 1024 + 1) % n];
        unsigned offset = i % 32, width = i / 32 % 32;
        unsigned extracted = 0, inserted = source;
        for (unsigned bit = 0; bit < width && bit + offset < 32; ++bit) {
            unsigned mask = 1u << (bit + offset);
            if (source & mask) extracted |= 1u << bit;
            if (insert & (1u << bit)) inserted |= mask;
            else inserted &= ~mask;
        }
        if (offset + width > 32) extracted = 0;
        if (host[2 * i] != extracted || host[2 * i + 1] != inserted) {
            std::fprintf(stderr, "words %08x/%08x offset %u width %u got %08x/%08x expected %08x/%08x\n",
                         source, insert, offset, width, host[2 * i], host[2 * i + 1], extracted, inserted);
            return 1;
        }
    }
    std::puts("HIP unsigned bitfield extraction and insertion passed");
}
