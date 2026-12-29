// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)

__device__ __attribute__((noinline)) int fib(int n) {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

__device__ int factorial(int n) {
    return n < 2 ? 1 : n * factorial(n - 1);
}

// Each frame passes a distinct address into the next invocation and reads
// its own value on return. Neither tail-call elimination nor an accumulator
// can replace the call stack.
__device__ __attribute__((noinline)) int deep(int n, int* out) {
    int local = n;
    int result = n ? deep(n - 1, &local) : 1;
    *out += 1;
    return result + local;
}

struct Cursor { const char* p; };
__device__ bool eval_expr(Cursor&, int64_t*);

__device__ bool eval_primary(Cursor& c, int64_t* value) {
    if (*c.p == '(') {
        ++c.p;
        return eval_expr(c, value) && *c.p++ == ')';
    }
    *value = *c.p++ - '0';
    return *value >= 0 && *value <= 9;
}

__device__ bool eval_term(Cursor& c, int64_t* value) {
    if (!eval_primary(c, value)) return false;
    while (*c.p == '*') {
        ++c.p;
        int64_t rhs;
        if (!eval_primary(c, &rhs)) return false;
        *value *= rhs;
    }
    return true;
}

__device__ bool eval_expr(Cursor& c, int64_t* value) {
    if (!eval_term(c, value)) return false;
    while (*c.p == '+') {
        ++c.p;
        int64_t rhs;
        if (!eval_term(c, &rhs)) return false;
        *value += rhs;
    }
    return true;
}

__global__ void recursion(int* out, const char* text) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    Cursor c{text};
    int64_t value;
    int flag = 0;
    int result = deep(200 + (i % 57), &flag);
    bool ok = eval_expr(c, &value) && *c.p == 0;
    out[4*i] = fib(i % 11);
    out[4*i+1] = factorial(i % 10);
    out[4*i+2] = flag == 1 ? result : -1;
    out[4*i+3] = ok ? int(value) : -1;
}

// Pass the aggregate by value. The caller must still see its own copy
// after the nested call has updated its argument and returned a pair.
struct Payload { int64_t values[16]; };
struct Result { int64_t sum; float weight; };

__device__ __attribute__((noinline)) Result aggregate(int depth, Payload p) {
    if (!depth) return {p.values[0], 0.25f};
    ++p.values[0];
    Result child = aggregate(depth - 1, p);
    return {child.sum + p.values[0], child.weight + 0.5f};
}

// Only lane zero enters the recursive dispatcher. All lanes must meet
// again before they can consume its return value and its shared write.
__global__ void cooperative(int* out) {
    __shared__ int flag;
    unsigned lane = threadIdx.x;
    int val = 0;
    if (lane == 0) {
        int local = 0;
        val = deep(10 + blockIdx.x, &local);
        flag = local;
    }
    __syncwarp();
    val = __shfl_sync(0xFFFFFFFFu, val, 0);
    unsigned mask = __ballot_sync(0xFFFFFFFFu, val > 0 && flag == 1);
    __syncthreads();
    out[blockIdx.x * 32 + lane] = mask == 0xFFFFFFFFu ? val : -1;
}

__global__ void records(int* out) {
    Payload p{};
    p.values[0] = threadIdx.x;
    Result r = aggregate(3, p);
    out[threadIdx.x] = r.weight == 1.75f ? int(r.sum) : -1;
}

// Recursive callee with non-call loops, switches, and branches to exercise
// region-preserving state splitting (native loops & switches inside states).
__device__ __attribute__((noinline)) int scan_and_recurse(const char* s, int depth) {
    int acc = 0;
    for (int i = 0; s[i] != 0; ++i) {
        switch (s[i]) {
            case 'a': acc += 3; break;
            case 'b': acc += 7; break;
            case 'c': acc += 11; break;
            default:  acc += 1; break;
        }
    }
    if (depth <= 0) return acc;
    int left = scan_and_recurse(s + 1, depth - 1);
    int right = fib(depth + 2);
    return acc + left + right;
}

// Warp-cooperative kernel with multiple recursive calls inside a single
// barrier-free multi-exit region (SEME outlining: collapses calls into 1
// trampoline call while keeping __syncwarp/__shfl_sync/__syncthreads in main).
__global__ void cooperative_multi(int* out, const char* text) {
    __shared__ int s_cmd;
    __shared__ int s_acc;
    unsigned lane = threadIdx.x;
    int total = 0;
    if (lane == 0) {
        s_cmd = 0;
        s_acc = 0;
    }
    __syncwarp();
    for (int step = 0; step < 3; ++step) {
        if (lane == 0) {
            if (step == 2 && blockIdx.x == 1) {
                s_cmd = 99;
                goto done_step;
            }
            int local = 0;
            int a = deep(5 + step + blockIdx.x, &local);
            int b = fib(4 + step);
            int c = scan_and_recurse(text, 2);
            s_acc += a + b + c + local;
            s_cmd = step + 1;
        }
done_step:
        __syncwarp();
        int cmd = __shfl_sync(0xFFFFFFFFu, s_cmd, 0);
        int cur = __shfl_sync(0xFFFFFFFFu, s_acc, 0);
        if (cmd == 99) break;
        if (cmd > 0) total += cur;
        __syncthreads();
    }
    __syncwarp();
    int final_acc = __shfl_sync(0xFFFFFFFFu, s_acc, 0);
    int final_cmd = __shfl_sync(0xFFFFFFFFu, s_cmd, 0);
    out[blockIdx.x * 32 + lane] = final_acc + final_cmd * 1000 + total;
}

__global__ void ptx(unsigned* data) {
    unsigned smid, v;
    unsigned* p = data + blockIdx.x;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(smid));
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    p[gridDim.x] = v + 1;
}

int main() {
    CHECK(hipDeviceSetLimit(hipLimitStackSize, 49152) == hipSuccess);
    size_t limit;
    CHECK(hipDeviceGetLimit(&limit, hipLimitStackSize) == hipSuccess && limit == 49152);
    const char text[] = "2*(3+(4*5+6))+7";
    char* expr;
    int* out;
    constexpr int count = 3 * 2 * 64;
    std::vector<int> host(count * 4);
    CHECK(hipMalloc(&expr, sizeof(text)) == hipSuccess);
    CHECK(hipMemcpy(expr, text, sizeof(text), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMalloc(&out, host.size() * sizeof(int)) == hipSuccess);
    recursion<<<dim3(3, 2), 64>>>(out, expr);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, host.size() * sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    for (int i = 0; i < count; ++i) {
        int a = 0, b = 1, fact = 1;
        for (int j = 0; j < i % 11; ++j) { int t = a + b; a = b; b = t; }
        for (int j = 2; j <= i % 10; ++j) fact *= j;
        int n = 200 + i % 57;
        CHECK(host[4*i] == a && host[4*i+1] == fact);
        CHECK(host[4*i+2] == 1 + n * (n + 1) / 2 + n);
        CHECK(host[4*i+3] == 65);
    }
    cooperative<<<2, 32>>>(out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, 64 * sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    for (int i = 0; i < 64; ++i) CHECK(host[i] == (i < 32 ? 66 : 78));
    records<<<1, 32>>>(out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, 32 * sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    for (int i = 0; i < 32; ++i) CHECK(host[i] == 4*i + 9);
    const char scan_str[] = "abcx";
    char* d_scan;
    CHECK(hipMalloc(&d_scan, sizeof(scan_str)) == hipSuccess);
    CHECK(hipMemcpy(d_scan, scan_str, sizeof(scan_str), hipMemcpyHostToDevice) == hipSuccess);
    cooperative_multi<<<2, 32>>>(out, d_scan);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, 64 * sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    auto cpu_scan = [](const char* s, int depth, auto&& self) -> int {
        int acc = 0;
        for (int i = 0; s[i] != 0; ++i) {
            switch (s[i]) {
                case 'a': acc += 3; break;
                case 'b': acc += 7; break;
                case 'c': acc += 11; break;
                default:  acc += 1; break;
            }
        }
        if (depth <= 0) return acc;
        int f0 = 0, f1 = 1;
        for (int k = 0; k < depth + 2; ++k) { int t = f0 + f1; f0 = f1; f1 = t; }
        return acc + self(s + 1, depth - 1, self) + f0;
    };
    int scan_val = cpu_scan(scan_str, 2, cpu_scan);
    for (int blk = 0; blk < 2; ++blk) {
        int s_acc = 0, s_cmd = 0, total = 0;
        for (int step = 0; step < 3; ++step) {
            if (step == 2 && blk == 1) { s_cmd = 99; break; }
            int n = 5 + step + blk;
            int a = 1 + n * (n + 1) / 2 + n;
            int f0 = 0, f1 = 1;
            for (int k = 0; k < 4 + step; ++k) { int t = f0 + f1; f0 = f1; f1 = t; }
            s_acc += a + f0 + scan_val + 1;
            s_cmd = step + 1;
            total += s_acc;
        }
        int expected = s_acc + s_cmd * 1000 + total;
        for (int lane = 0; lane < 32; ++lane) {
            CHECK(host[blk * 32 + lane] == expected);
        }
    }
    CHECK(hipFree(d_scan) == hipSuccess);
    ptx<<<160, 1>>>(reinterpret_cast<unsigned*>(out));
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, 320 * sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    for (int i = 0; i < 160; ++i) CHECK(host[i] == (i & 127) && host[i+160] == (i & 127) + 1);
    CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(expr) == hipSuccess);
}
