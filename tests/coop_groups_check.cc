// SPDX-License-Identifier: MIT
// tools/hipcc --clang-spv -x hip tests/coop_groups_check.cc -o test_coop_groups
#include <cstdio>
#include <hip/cooperative_groups/hip_reduce.h>
#include <hip/device_functions.h>
#include <hip/hip_cooperative_groups.h>

namespace cg = cooperative_groups;

__global__ void geometry(unsigned* out) {
    auto block = cg::this_thread_block();
    auto grid = cg::this_grid();
    auto multi = cg::this_multi_grid();
    cg::thread_group base = block;
    unsigned tid = threadIdx.x + 5 * (threadIdx.y + 3 * threadIdx.z);
    unsigned bid = blockIdx.x + 2 * (blockIdx.y + 3 * blockIdx.z);
    auto tile = cg::tiled_partition(base, 8);
    __shared__ unsigned scratch[30];
    scratch[tid] = tid;
    cg::sync(base);
    out[30 * bid + tid] = scratch[29 - tid] == 29 - tid && cg::group_size(base) == 30 &&
                          cg::thread_rank(base) == tid && block.group_index().y == blockIdx.y &&
                          block.thread_index().x == threadIdx.x && block.dim_threads().z == 2 &&
                          tile.size() == (tid < 24 ? 8 : 6) && tile.thread_rank() == tid % 8 &&
                          grid.thread_rank() == 30 * bid + tid && grid.num_threads() == 360 &&
                          grid.block_rank() == bid && grid.num_blocks() == 12 && !grid.is_valid() &&
                          multi.num_grids() == 1 && multi.grid_rank() == 0 &&
                          multi.thread_rank() == grid.thread_rank();
}

template <unsigned N> __global__ void tiles(unsigned* out) {
    auto block = cg::this_thread_block();
    cg::thread_block_tile<N> tile = cg::tiled_partition<N>(block);
    auto pair = cg::tiled_partition<1>(tile);
    unsigned i = threadIdx.x, rank = i % N, base = i - rank;
    unsigned a = tile.shfl(i, 0);
    unsigned b = tile.shfl_down(i, 1);
    unsigned c = tile.shfl_up(i, 1);
    unsigned d = tile.shfl_xor(i, N - 1);
    auto mask = tile.ballot(rank == N - 1);
    int any = tile.any(rank == 0), all = tile.all(rank < N);
    tile.sync();
    out[i] = tile.thread_rank() == rank && tile.meta_group_rank() == i / N &&
             tile.meta_group_size() == 64 / N && pair.meta_group_rank() == rank &&
             pair.meta_group_size() == N && pair.thread_rank() == 0 && a == base &&
             b == (rank == N - 1 ? i : i + 1) && c == (rank ? i - 1 : i) && d == (i ^ (N - 1)) &&
             mask == (1ull << (N - 1)) && any && all;
}

__global__ void sparse(unsigned* out) {
    unsigned i = threadIdx.x;
    auto active = cg::coalesced_threads();
    auto parity = cg::binary_partition(active, i % 2);
    auto part = cg::tiled_partition(parity, 4);
    auto labels = cg::labeled_partition(active, i % 4);
    auto bits = parity.ballot((i & 3) < 2);
    unsigned next = part.shfl_down(i, 1);
    unsigned first = labels.shfl(i, 0);
    int same;
    auto matches = part.match_all(i % 2, same);
    auto sum = cg::reduce(part, i, cg::plus<unsigned>{});
    bool divergent = true;
    if (i % 2) {
        auto odd = cg::coalesced_threads();
        unsigned previous = odd.shfl_up(i, 1);
        divergent =
            odd.size() == 8 && odd.thread_rank() == i / 2 && previous == (i == 1 ? i : i - 2);
    }
    auto grid = cg::this_grid();
    grid.sync();
    out[i] = divergent && active.size() == 16 && parity.thread_rank() == i / 2 &&
             parity.size() == 8 && bits == 0x55 && part.size() == 4 &&
             part.meta_group_rank() == i / 8 && part.meta_group_size() == 2 &&
             next == (i % 8 >= 6 ? i : i + 2) && first == i % 4 && labels.size() == 4 &&
             labels.meta_group_size() == 4 && labels.meta_group_rank() == i % 4 && same &&
             matches == 15 && grid.is_valid() && sum == 4 * (i / 8 * 8 + i % 2) + 12;
}

static bool check(unsigned* out, unsigned n, const char* name) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess)
        err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s failed with %s\n", name, hipGetErrorString(err));
        return false;
    }
    for (unsigned i = 0; i < n; ++i) {
        if (out[i] != 1) {
            std::fprintf(stderr, "%s failed at %u\n", name, i);
            return false;
        }
        out[i] = 0;
    }
    return true;
}

int main() {
    hipDeviceProp_t props{};
    unsigned* out;
    if (hipGetDeviceProperties(&props, 0) != hipSuccess ||
        hipMallocManaged(&out, 360 * sizeof(unsigned)) != hipSuccess)
        return 1;
    std::printf("%s, warp size %d\n", props.name, props.warpSize);
    geometry<<<dim3(2, 3, 2), dim3(5, 3, 2)>>>(out);
    if (!check(out, 360, "geometry"))
        return 1;
#define CHECK_TILE(N)                                                                              \
    tiles<N><<<1, 64>>>(out);                                                                      \
    if (!check(out, 64, "tiles<" #N ">"))                                                          \
    return 1
    CHECK_TILE(1);
    CHECK_TILE(2);
    CHECK_TILE(4);
    CHECK_TILE(8);
    CHECK_TILE(16);
    CHECK_TILE(32);
    CHECK_TILE(64);
#undef CHECK_TILE
    sparse<<<1, 16>>>(out);
    if (!check(out, 16, "sparse"))
        return 1;
    if (hipFree(out) != hipSuccess)
        return 1;
    std::puts("test_coop_groups passed");
}
