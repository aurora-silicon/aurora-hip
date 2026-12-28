// Personalized PageRank on a directed graph. Reuse one pivoted LU
// factorization for four restart distributions and check by power iteration.
#include <hipsolver/hipsolver.h>
#include "device_buffer.hpp"
#include <algorithm>
#include <cmath>

int main() {
    constexpr int n = 83, queries = 4;
    constexpr double damping = .85;
    std::vector<double> p(n * n);
    std::vector<float> system(n * n), scores(n * queries);
    for (int j = 0; j < n; ++j) {
        // Dangling nodes jump uniformly. Other nodes have two weighted edges.
        if (j % 13 == 0) {
            for (int i = 0; i < n; ++i) p[i + j * n] = 1. / n;
        } else {
            p[(j + 1) % n + j * n] += .4;
            p[(7 * j + 3) % n + j * n] += .6;
        }
    }
    // Permute the equations to force row interchanges, keeping the solution.
    for (int i = 0; i < n; ++i) {
        int row = (i + 31) % n;
        for (int j = 0; j < n; ++j)
            system[row + j * n] = float((i == j ? 1. : 0.) - damping * p[i + j * n]);
        for (int k = 0; k < queries; ++k)
            scores[row + k * n] = i == 17 * k ? float(1 - damping) : 0;
    }
    hipsolverHandle_t h;
    CHECK(hipsolverCreate(&h));
    Buffer<float> a(system), b(scores);
    Buffer<int> piv(n), info(1);
    int luSize, solveSize;
    CHECK(hipsolverSgetrf_bufferSize(h, n, n, a.ptr, n, &luSize));
    CHECK(hipsolverSgetrs_bufferSize(h, HIPSOLVER_OP_N, n, queries, a.ptr, n, piv.ptr,
                                    b.ptr, n, &solveSize));
    Buffer<float> workspace(std::max(luSize, solveSize));
    auto verify = [&] {
        int code;
        CHECK(hipMemcpy(&code, info.ptr, sizeof(code), hipMemcpyDeviceToHost));
        if (code) { std::fprintf(stderr, "LU info %d\n", code); std::exit(1); }
    };
    CHECK(hipsolverSgetrf(h, n, n, a.ptr, n, workspace.ptr, luSize, piv.ptr, info.ptr));
    verify();
    CHECK(hipsolverSgetrs(h, HIPSOLVER_OP_N, n, queries, a.ptr, n, piv.ptr, b.ptr, n,
                         workspace.ptr, solveSize, info.ptr));
    verify();
    CHECK(hipMemcpy(scores.data(), b.ptr, scores.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipsolverDestroy(h));

    double worst = 0;
    for (int k = 0; k < queries; ++k) {
        std::vector<double> rank(n, 1. / n), next(n);
        for (int step = 0; step < 200; ++step) {
            std::fill(next.begin(), next.end(), 0.);
            next[17 * k] = 1 - damping;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) next[i] += damping * rank[j] * p[i + j * n];
            rank.swap(next);
        }
        double l1 = 0;
        for (int i = 0; i < n; ++i) l1 += std::abs(rank[i] - scores[i + k * n]);
        if (!std::isfinite(l1)) return 1;
        worst = std::max(worst, l1);
    }
    std::printf("PageRank, %d nodes and %d queries, maximum L1 error %.3g\n", n, queries, worst);
    return worst > 3.e-6;
}
