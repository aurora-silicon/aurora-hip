#include <curand.h>
#include <cstdio>
int main() {
    curandGenerator_t generator;
    unsigned* data;
    if (cudaMallocManaged(&data, 4 * sizeof(unsigned)) ||
        curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_PHILOX4_32_10) ||
        curandSetPseudoRandomGeneratorSeed(generator, 0) || curandGenerate(generator, data, 4) ||
        curandDestroyGenerator(generator) || cudaDeviceSynchronize())
        return 1;
    const unsigned reference[] = {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8};
    for (int i = 0; i < 4; ++i)
        if (data[i] != reference[i])
            return 1;
    std::puts("Philox zero vector verified via CUDA source API");
    return cudaFree(data);
}
