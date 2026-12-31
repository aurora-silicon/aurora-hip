// Comprehensive verification of live eager command-buffer DAG barrier elision:
//   - RAR barrier elision for SPIR-V NonWritable descriptor shaders and transfers
//   - RAW / WAR / WAW barrier enforcement (including cross-wave pendingWrites flush)
//   - Partial sub-buffer overlap vs disjoint sub-buffers
//   - Aliased external BOs (DMA-BUF export+reimport and imported host memory)
//   - Opaque BDA barrier safety and ScopedBdaAccessHint (one-shot, error clear, fallback)
//   - Timestamp ordering (hipEventRecord)
//   - AURORA_HIP_EAGER_DAG_BARRIERS=0 override
//   - Span-table overflow (>64 tracked spans) conservative fallback
//   - Graph capture & CompiledGraph non-interference

#include "../src/internal.hpp"
#include <aurora/dispatch_hints.h>
#include <hip/hip_ext.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "dispatch_barriers:%d failed: %s\n", __LINE__, #expr);     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)
#define OK(expr) CHECK((expr) == hipSuccess)

namespace {

// Compiled with: glslc -fshader-stage=compute --target-env=vulkan1.1 -O
//
// #version 450
// layout(local_size_x_id = 0) in;
// layout(std430, set = 0, binding = 0) readonly buffer A { uint a[]; };
// layout(std430, set = 0, binding = 1) writeonly buffer Out { uint outBuf[]; };
// layout(push_constant) uniform PC { uint n; uint addend; } pc;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i < pc.n) outBuf[i] = a[i] + pc.addend;
// }
static const uint32_t kDescAddShader[] = {
    0x07230203u, 0x00010300u, 0x000d000bu, 0x00000032u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00040047u, 0x0000001du, 0x00000006u,
    0x00000004u, 0x00030047u, 0x0000001eu, 0x00000002u, 0x00040048u, 0x0000001eu, 0x00000000u, 0x00000019u,
    0x00050048u, 0x0000001eu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000020u, 0x00000019u,
    0x00040047u, 0x00000020u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000020u, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000022u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000023u, 0x00000002u, 0x00040048u,
    0x00000023u, 0x00000000u, 0x00000018u, 0x00050048u, 0x00000023u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x00000025u, 0x00000018u, 0x00040047u, 0x00000025u, 0x00000021u, 0x00000000u, 0x00040047u,
    0x00000025u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000002fu, 0x00000001u, 0x00000000u, 0x00040047u,
    0x00000031u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u,
    0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u,
    0x0004001eu, 0x00000011u, 0x00000006u, 0x00000006u, 0x00040020u, 0x00000012u, 0x00000009u, 0x00000011u,
    0x0004003bu, 0x00000012u, 0x00000013u, 0x00000009u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u, 0x00040020u, 0x00000016u, 0x00000009u, 0x00000006u,
    0x00020014u, 0x00000019u, 0x0003001du, 0x0000001du, 0x00000006u, 0x0003001eu, 0x0000001eu, 0x0000001du,
    0x00040020u, 0x0000001fu, 0x0000000cu, 0x0000001eu, 0x0004003bu, 0x0000001fu, 0x00000020u, 0x0000000cu,
    0x0003001du, 0x00000022u, 0x00000006u, 0x0003001eu, 0x00000023u, 0x00000022u, 0x00040020u, 0x00000024u,
    0x0000000cu, 0x00000023u, 0x0004003bu, 0x00000024u, 0x00000025u, 0x0000000cu, 0x00040020u, 0x00000027u,
    0x0000000cu, 0x00000006u, 0x0004002bu, 0x00000014u, 0x0000002au, 0x00000001u, 0x00040032u, 0x00000006u,
    0x0000002fu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000030u, 0x00000001u, 0x00060033u, 0x00000009u,
    0x00000031u, 0x0000002fu, 0x00000030u, 0x00000030u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu,
    0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x00000016u, 0x00000017u, 0x00000013u,
    0x00000015u, 0x0004003du, 0x00000006u, 0x00000018u, 0x00000017u, 0x000500b0u, 0x00000019u, 0x0000001au,
    0x0000000fu, 0x00000018u, 0x000300f7u, 0x0000001cu, 0x00000000u, 0x000400fau, 0x0000001au, 0x0000001bu,
    0x0000001cu, 0x000200f8u, 0x0000001bu, 0x00060041u, 0x00000027u, 0x00000028u, 0x00000025u, 0x00000015u,
    0x0000000fu, 0x0004003du, 0x00000006u, 0x00000029u, 0x00000028u, 0x00050041u, 0x00000016u, 0x0000002bu,
    0x00000013u, 0x0000002au, 0x0004003du, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00050080u, 0x00000006u,
    0x0000002du, 0x00000029u, 0x0000002cu, 0x00060041u, 0x00000027u, 0x0000002eu, 0x00000020u, 0x00000015u,
    0x0000000fu, 0x0003003eu, 0x0000002eu, 0x0000002du, 0x000200f9u, 0x0000001cu, 0x000200f8u, 0x0000001cu,
    0x000100fdu, 0x00010038u,
};

// Compiled with: glslc -fshader-stage=compute --target-env=vulkan1.1 -O
//
// #version 450
// layout(local_size_x_id = 0) in;
// layout(std430, set = 0, binding = 0) buffer Data { uint d[]; };
// layout(push_constant) uniform PC { uint n; uint addend; } pc;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i < pc.n) d[i] += pc.addend;
// }
static const uint32_t kDescInplaceShader[] = {
    0x07230203u, 0x00010300u, 0x000d000bu, 0x0000002du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00040047u, 0x0000001du, 0x00000006u,
    0x00000004u, 0x00030047u, 0x0000001eu, 0x00000002u, 0x00050048u, 0x0000001eu, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00040047u, 0x00000020u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000020u, 0x00000022u,
    0x00000000u, 0x00040047u, 0x0000002au, 0x00000001u, 0x00000000u, 0x00040047u, 0x0000002cu, 0x0000000bu,
    0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
    0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au,
    0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u,
    0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0004001eu, 0x00000011u,
    0x00000006u, 0x00000006u, 0x00040020u, 0x00000012u, 0x00000009u, 0x00000011u, 0x0004003bu, 0x00000012u,
    0x00000013u, 0x00000009u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u,
    0x00000015u, 0x00000000u, 0x00040020u, 0x00000016u, 0x00000009u, 0x00000006u, 0x00020014u, 0x00000019u,
    0x0003001du, 0x0000001du, 0x00000006u, 0x0003001eu, 0x0000001eu, 0x0000001du, 0x00040020u, 0x0000001fu,
    0x0000000cu, 0x0000001eu, 0x0004003bu, 0x0000001fu, 0x00000020u, 0x0000000cu, 0x0004002bu, 0x00000014u,
    0x00000022u, 0x00000001u, 0x00040020u, 0x00000025u, 0x0000000cu, 0x00000006u, 0x00040032u, 0x00000006u,
    0x0000002au, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000002bu, 0x00000001u, 0x00060033u, 0x00000009u,
    0x0000002cu, 0x0000002au, 0x0000002bu, 0x0000002bu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu,
    0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x00000016u, 0x00000017u, 0x00000013u,
    0x00000015u, 0x0004003du, 0x00000006u, 0x00000018u, 0x00000017u, 0x000500b0u, 0x00000019u, 0x0000001au,
    0x0000000fu, 0x00000018u, 0x000300f7u, 0x0000001cu, 0x00000000u, 0x000400fau, 0x0000001au, 0x0000001bu,
    0x0000001cu, 0x000200f8u, 0x0000001bu, 0x00050041u, 0x00000016u, 0x00000023u, 0x00000013u, 0x00000022u,
    0x0004003du, 0x00000006u, 0x00000024u, 0x00000023u, 0x00060041u, 0x00000025u, 0x00000026u, 0x00000020u,
    0x00000015u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x00000027u, 0x00000026u, 0x00050080u, 0x00000006u,
    0x00000028u, 0x00000027u, 0x00000024u, 0x0003003eu, 0x00000026u, 0x00000028u, 0x000200f9u, 0x0000001cu,
    0x000200f8u, 0x0000001cu, 0x000100fdu, 0x00010038u,
};

// Compiled with: glslc -fshader-stage=compute --target-env=vulkan1.1 -O
//
// #version 450
// layout(local_size_x_id = 0) in;
// layout(std430, set = 0, binding = 0) readonly buffer A { uint a[]; };
// layout(std430, set = 0, binding = 1) writeonly buffer Out1 { uint out1[]; };
// layout(std430, set = 0, binding = 2) writeonly buffer Out2 { uint out2[]; };
// layout(push_constant) uniform PC { uint n; uint add1; uint add2; } pc;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i < pc.n) {
//         uint v = a[i];
//         out1[i] = v + pc.add1;
//         out2[i] = v + pc.add2;
//     }
// }
static const uint32_t kDescDualWriteShader[] = {
    0x07230203u, 0x00010300u, 0x000d000bu, 0x0000003fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00050048u, 0x00000011u, 0x00000002u,
    0x00000023u, 0x00000008u, 0x00040047u, 0x0000001eu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000001fu,
    0x00000002u, 0x00040048u, 0x0000001fu, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000001fu, 0x00000000u,
    0x00000023u, 0x00000000u, 0x00030047u, 0x00000021u, 0x00000018u, 0x00040047u, 0x00000021u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000021u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000026u, 0x00000006u,
    0x00000004u, 0x00030047u, 0x00000027u, 0x00000002u, 0x00040048u, 0x00000027u, 0x00000000u, 0x00000019u,
    0x00050048u, 0x00000027u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000029u, 0x00000019u,
    0x00040047u, 0x00000029u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000029u, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000031u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000032u, 0x00000002u, 0x00040048u,
    0x00000032u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000032u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x00000034u, 0x00000019u, 0x00040047u, 0x00000034u, 0x00000021u, 0x00000002u, 0x00040047u,
    0x00000034u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000003cu, 0x00000001u, 0x00000000u, 0x00040047u,
    0x0000003eu, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u,
    0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u,
    0x0005001eu, 0x00000011u, 0x00000006u, 0x00000006u, 0x00000006u, 0x00040020u, 0x00000012u, 0x00000009u,
    0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000009u, 0x00040015u, 0x00000014u, 0x00000020u,
    0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u, 0x00040020u, 0x00000016u, 0x00000009u,
    0x00000006u, 0x00020014u, 0x00000019u, 0x0003001du, 0x0000001eu, 0x00000006u, 0x0003001eu, 0x0000001fu,
    0x0000001eu, 0x00040020u, 0x00000020u, 0x0000000cu, 0x0000001fu, 0x0004003bu, 0x00000020u, 0x00000021u,
    0x0000000cu, 0x00040020u, 0x00000023u, 0x0000000cu, 0x00000006u, 0x0003001du, 0x00000026u, 0x00000006u,
    0x0003001eu, 0x00000027u, 0x00000026u, 0x00040020u, 0x00000028u, 0x0000000cu, 0x00000027u, 0x0004003bu,
    0x00000028u, 0x00000029u, 0x0000000cu, 0x0004002bu, 0x00000014u, 0x0000002cu, 0x00000001u, 0x0003001du,
    0x00000031u, 0x00000006u, 0x0003001eu, 0x00000032u, 0x00000031u, 0x00040020u, 0x00000033u, 0x0000000cu,
    0x00000032u, 0x0004003bu, 0x00000033u, 0x00000034u, 0x0000000cu, 0x0004002bu, 0x00000014u, 0x00000037u,
    0x00000002u, 0x00040032u, 0x00000006u, 0x0000003cu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000003du,
    0x00000001u, 0x00060033u, 0x00000009u, 0x0000003eu, 0x0000003cu, 0x0000003du, 0x0000003du, 0x00050036u,
    0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du,
    0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u,
    0x00000016u, 0x00000017u, 0x00000013u, 0x00000015u, 0x0004003du, 0x00000006u, 0x00000018u, 0x00000017u,
    0x000500b0u, 0x00000019u, 0x0000001au, 0x0000000fu, 0x00000018u, 0x000300f7u, 0x0000001cu, 0x00000000u,
    0x000400fau, 0x0000001au, 0x0000001bu, 0x0000001cu, 0x000200f8u, 0x0000001bu, 0x00060041u, 0x00000023u,
    0x00000024u, 0x00000021u, 0x00000015u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x00000025u, 0x00000024u,
    0x00050041u, 0x00000016u, 0x0000002du, 0x00000013u, 0x0000002cu, 0x0004003du, 0x00000006u, 0x0000002eu,
    0x0000002du, 0x00050080u, 0x00000006u, 0x0000002fu, 0x00000025u, 0x0000002eu, 0x00060041u, 0x00000023u,
    0x00000030u, 0x00000029u, 0x00000015u, 0x0000000fu, 0x0003003eu, 0x00000030u, 0x0000002fu, 0x00050041u,
    0x00000016u, 0x00000038u, 0x00000013u, 0x00000037u, 0x0004003du, 0x00000006u, 0x00000039u, 0x00000038u,
    0x00050080u, 0x00000006u, 0x0000003au, 0x00000025u, 0x00000039u, 0x00060041u, 0x00000023u, 0x0000003bu,
    0x00000034u, 0x00000015u, 0x0000000fu, 0x0003003eu, 0x0000003bu, 0x0000003au, 0x000200f9u, 0x0000001cu,
    0x000200f8u, 0x0000001cu, 0x000100fdu, 0x00010038u,
};

// Compiled with: glslc -fshader-stage=compute --target-env=vulkan1.1 -O
//
// #version 450
// layout(local_size_x_id = 0) in;
// layout(std430, set = 0, binding = 0) readonly buffer A { uint a[]; };
// layout(std430, set = 0, binding = 1) writeonly buffer OptOut { uint optOut[]; };
// layout(std430, set = 0, binding = 2) writeonly buffer Out { uint outBuf[]; };
// layout(push_constant) uniform PC { uint n; uint addend; uint hasOpt; uint p0; uint p1; uint p2; } pc;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i < pc.n) {
//         uint v = a[pc.p0 + i] + pc.addend;
//         outBuf[pc.p2 + i] = v;
//         if (pc.hasOpt != 0u) optOut[pc.p1 + i] = v;
//     }
// }
static const uint32_t kDescAddNullOptShader[] = {
    0x07230203u, 0x00010300u, 0x000d000bu, 0x0000004du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00050048u, 0x00000011u, 0x00000002u,
    0x00000023u, 0x00000008u, 0x00050048u, 0x00000011u, 0x00000003u, 0x00000023u, 0x0000000cu, 0x00050048u,
    0x00000011u, 0x00000004u, 0x00000023u, 0x00000010u, 0x00050048u, 0x00000011u, 0x00000005u, 0x00000023u,
    0x00000014u, 0x00040047u, 0x0000001eu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000001fu, 0x00000002u,
    0x00040048u, 0x0000001fu, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000001fu, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00030047u, 0x00000021u, 0x00000018u, 0x00040047u, 0x00000021u, 0x00000021u, 0x00000000u,
    0x00040047u, 0x00000021u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000002eu, 0x00000006u, 0x00000004u,
    0x00030047u, 0x0000002fu, 0x00000002u, 0x00040048u, 0x0000002fu, 0x00000000u, 0x00000019u, 0x00050048u,
    0x0000002fu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000031u, 0x00000019u, 0x00040047u,
    0x00000031u, 0x00000021u, 0x00000002u, 0x00040047u, 0x00000031u, 0x00000022u, 0x00000000u, 0x00040047u,
    0x0000003fu, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000040u, 0x00000002u, 0x00040048u, 0x00000040u,
    0x00000000u, 0x00000019u, 0x00050048u, 0x00000040u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u,
    0x00000042u, 0x00000019u, 0x00040047u, 0x00000042u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000042u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x0000004au, 0x00000001u, 0x00000000u, 0x00040047u, 0x0000004cu,
    0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
    0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u,
    0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0008001eu,
    0x00000011u, 0x00000006u, 0x00000006u, 0x00000006u, 0x00000006u, 0x00000006u, 0x00000006u, 0x00040020u,
    0x00000012u, 0x00000009u, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000009u, 0x00040015u,
    0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u, 0x00040020u,
    0x00000016u, 0x00000009u, 0x00000006u, 0x00020014u, 0x00000019u, 0x0003001du, 0x0000001eu, 0x00000006u,
    0x0003001eu, 0x0000001fu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x0000000cu, 0x0000001fu, 0x0004003bu,
    0x00000020u, 0x00000021u, 0x0000000cu, 0x0004002bu, 0x00000014u, 0x00000022u, 0x00000003u, 0x00040020u,
    0x00000027u, 0x0000000cu, 0x00000006u, 0x0004002bu, 0x00000014u, 0x0000002au, 0x00000001u, 0x0003001du,
    0x0000002eu, 0x00000006u, 0x0003001eu, 0x0000002fu, 0x0000002eu, 0x00040020u, 0x00000030u, 0x0000000cu,
    0x0000002fu, 0x0004003bu, 0x00000030u, 0x00000031u, 0x0000000cu, 0x0004002bu, 0x00000014u, 0x00000032u,
    0x00000005u, 0x0004002bu, 0x00000014u, 0x00000039u, 0x00000002u, 0x0003001du, 0x0000003fu, 0x00000006u,
    0x0003001eu, 0x00000040u, 0x0000003fu, 0x00040020u, 0x00000041u, 0x0000000cu, 0x00000040u, 0x0004003bu,
    0x00000041u, 0x00000042u, 0x0000000cu, 0x0004002bu, 0x00000014u, 0x00000043u, 0x00000004u, 0x00040032u,
    0x00000006u, 0x0000004au, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000004bu, 0x00000001u, 0x00060033u,
    0x00000009u, 0x0000004cu, 0x0000004au, 0x0000004bu, 0x0000004bu, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu,
    0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050041u, 0x00000016u, 0x00000017u,
    0x00000013u, 0x00000015u, 0x0004003du, 0x00000006u, 0x00000018u, 0x00000017u, 0x000500b0u, 0x00000019u,
    0x0000001au, 0x0000000fu, 0x00000018u, 0x000300f7u, 0x0000001cu, 0x00000000u, 0x000400fau, 0x0000001au,
    0x0000001bu, 0x0000001cu, 0x000200f8u, 0x0000001bu, 0x00050041u, 0x00000016u, 0x00000023u, 0x00000013u,
    0x00000022u, 0x0004003du, 0x00000006u, 0x00000024u, 0x00000023u, 0x00050080u, 0x00000006u, 0x00000026u,
    0x00000024u, 0x0000000fu, 0x00060041u, 0x00000027u, 0x00000028u, 0x00000021u, 0x00000015u, 0x00000026u,
    0x0004003du, 0x00000006u, 0x00000029u, 0x00000028u, 0x00050041u, 0x00000016u, 0x0000002bu, 0x00000013u,
    0x0000002au, 0x0004003du, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00050080u, 0x00000006u, 0x0000002du,
    0x00000029u, 0x0000002cu, 0x00050041u, 0x00000016u, 0x00000033u, 0x00000013u, 0x00000032u, 0x0004003du,
    0x00000006u, 0x00000034u, 0x00000033u, 0x00050080u, 0x00000006u, 0x00000036u, 0x00000034u, 0x0000000fu,
    0x00060041u, 0x00000027u, 0x00000038u, 0x00000031u, 0x00000015u, 0x00000036u, 0x0003003eu, 0x00000038u,
    0x0000002du, 0x00050041u, 0x00000016u, 0x0000003au, 0x00000013u, 0x00000039u, 0x0004003du, 0x00000006u,
    0x0000003bu, 0x0000003au, 0x000500abu, 0x00000019u, 0x0000003cu, 0x0000003bu, 0x0000000cu, 0x000300f7u,
    0x0000003eu, 0x00000000u, 0x000400fau, 0x0000003cu, 0x0000003du, 0x0000003eu, 0x000200f8u, 0x0000003du,
    0x00050041u, 0x00000016u, 0x00000044u, 0x00000013u, 0x00000043u, 0x0004003du, 0x00000006u, 0x00000045u,
    0x00000044u, 0x00050080u, 0x00000006u, 0x00000047u, 0x00000045u, 0x0000000fu, 0x00060041u, 0x00000027u,
    0x00000049u, 0x00000042u, 0x00000015u, 0x00000047u, 0x0003003eu, 0x00000049u, 0x0000002du, 0x000200f9u,
    0x0000003eu, 0x000200f8u, 0x0000003eu, 0x000200f9u, 0x0000001cu, 0x000200f8u, 0x0000001cu, 0x000100fdu,
    0x00010038u,
};

// Compiled with: glslc -fshader-stage=compute --target-env=vulkan1.2 -O
//
// #version 450
// #extension GL_EXT_buffer_reference : require
// #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// layout(local_size_x_id = 0) in;
// layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer InBuf { uint v[]; };
// layout(buffer_reference, std430, buffer_reference_align = 4) buffer OutBuf { uint v[]; };
// layout(push_constant, std430) uniform PC { uint64_t src; uint64_t dst; uint n; uint addend; } pc;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i < pc.n) OutBuf(pc.dst).v[i] = InBuf(pc.src).v[i] + pc.addend;
// }
static const uint32_t kBdaAddShader[] = {
    0x07230203u, 0x00010500u, 0x000d000bu, 0x0000003au, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x0000000bu, 0x00020011u, 0x000014e3u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x000014e4u, 0x00000001u, 0x0007000fu, 0x00000005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x0000000bu, 0x00000014u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00030047u, 0x00000012u, 0x00000002u,
    0x00050048u, 0x00000012u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000012u, 0x00000001u,
    0x00000023u, 0x00000008u, 0x00050048u, 0x00000012u, 0x00000002u, 0x00000023u, 0x00000010u, 0x00050048u,
    0x00000012u, 0x00000003u, 0x00000023u, 0x00000014u, 0x00040047u, 0x00000023u, 0x00000006u, 0x00000004u,
    0x00030047u, 0x00000024u, 0x00000002u, 0x00050048u, 0x00000024u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00040047u, 0x0000002bu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000002cu, 0x00000002u, 0x00040048u,
    0x0000002cu, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000002cu, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00040047u, 0x00000037u, 0x00000001u, 0x00000000u, 0x00040047u, 0x00000039u, 0x0000000bu, 0x00000019u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u,
    0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u,
    0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu,
    0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x00040015u, 0x00000011u, 0x00000040u,
    0x00000000u, 0x0006001eu, 0x00000012u, 0x00000011u, 0x00000011u, 0x00000006u, 0x00000006u, 0x00040020u,
    0x00000013u, 0x00000009u, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000009u, 0x00040015u,
    0x00000015u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000015u, 0x00000016u, 0x00000002u, 0x00040020u,
    0x00000017u, 0x00000009u, 0x00000006u, 0x00020014u, 0x0000001au, 0x0004002bu, 0x00000015u, 0x0000001eu,
    0x00000001u, 0x00040020u, 0x0000001fu, 0x00000009u, 0x00000011u, 0x00030027u, 0x00000022u, 0x000014e5u,
    0x0003001du, 0x00000023u, 0x00000006u, 0x0003001eu, 0x00000024u, 0x00000023u, 0x00040020u, 0x00000022u,
    0x000014e5u, 0x00000024u, 0x0004002bu, 0x00000015u, 0x00000026u, 0x00000000u, 0x00030027u, 0x0000002au,
    0x000014e5u, 0x0003001du, 0x0000002bu, 0x00000006u, 0x0003001eu, 0x0000002cu, 0x0000002bu, 0x00040020u,
    0x0000002au, 0x000014e5u, 0x0000002cu, 0x00040020u, 0x0000002fu, 0x000014e5u, 0x00000006u, 0x0004002bu,
    0x00000015u, 0x00000032u, 0x00000003u, 0x00040032u, 0x00000006u, 0x00000037u, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x00000038u, 0x00000001u, 0x00060033u, 0x00000009u, 0x00000039u, 0x00000037u, 0x00000038u,
    0x00000038u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu,
    0x0000000eu, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000014u, 0x00000016u, 0x0004003du, 0x00000006u,
    0x00000019u, 0x00000018u, 0x000500b0u, 0x0000001au, 0x0000001bu, 0x0000000fu, 0x00000019u, 0x000300f7u,
    0x0000001du, 0x00000000u, 0x000400fau, 0x0000001bu, 0x0000001cu, 0x0000001du, 0x000200f8u, 0x0000001cu,
    0x00050041u, 0x0000001fu, 0x00000020u, 0x00000014u, 0x0000001eu, 0x0004003du, 0x00000011u, 0x00000021u,
    0x00000020u, 0x00040078u, 0x00000022u, 0x00000025u, 0x00000021u, 0x00050041u, 0x0000001fu, 0x00000028u,
    0x00000014u, 0x00000026u, 0x0004003du, 0x00000011u, 0x00000029u, 0x00000028u, 0x00040078u, 0x0000002au,
    0x0000002du, 0x00000029u, 0x00060041u, 0x0000002fu, 0x00000030u, 0x0000002du, 0x00000026u, 0x0000000fu,
    0x0006003du, 0x00000006u, 0x00000031u, 0x00000030u, 0x00000002u, 0x00000004u, 0x00050041u, 0x00000017u,
    0x00000033u, 0x00000014u, 0x00000032u, 0x0004003du, 0x00000006u, 0x00000034u, 0x00000033u, 0x00050080u,
    0x00000006u, 0x00000035u, 0x00000031u, 0x00000034u, 0x00060041u, 0x0000002fu, 0x00000036u, 0x00000025u,
    0x00000026u, 0x0000000fu, 0x0005003eu, 0x00000036u, 0x00000035u, 0x00000002u, 0x00000004u, 0x000200f9u,
    0x0000001du, 0x000200f8u, 0x0000001du, 0x000100fdu, 0x00010038u,
};

struct BdaAddArgs {
    uint64_t src;
    uint64_t dst;
    uint32_t n;
    uint32_t addend;
};
static_assert(sizeof(BdaAddArgs) == 24);

constexpr uint32_t kN = 1024;
constexpr size_t kBytes = kN * sizeof(uint32_t);
constexpr uint32_t kBlock = 64;
constexpr uint32_t kGrid = (kN + kBlock - 1) / kBlock;

hipError_t launchDescAdd(hipStream_t stream, const void* inPtr, void* outPtr,
                         uint32_t n, uint32_t addend) {
    return aurora::launch(dim3(kGrid), dim3(kBlock), 0, stream, kDescAddShader,
                          sizeof(kDescAddShader), {inPtr, outPtr}, {n, addend}, 0, false, false,
                          0, false, 0, 0);
}

hipError_t launchDescInplace(hipStream_t stream, void* ptr, uint32_t n, uint32_t addend) {
    return aurora::launch(dim3(kGrid), dim3(kBlock), 0, stream, kDescInplaceShader,
                          sizeof(kDescInplaceShader), {ptr}, {n, addend}, 0, false, false, 0,
                          false, 0, 0);
}

hipError_t launchDescDualWrite(hipStream_t stream, const void* inPtr, void* out1Ptr, void* out2Ptr,
                               uint32_t n, uint32_t add1, uint32_t add2) {
    return aurora::launch(dim3(kGrid), dim3(kBlock), 0, stream, kDescDualWriteShader,
                          sizeof(kDescDualWriteShader), {inPtr, out1Ptr, out2Ptr}, {n, add1, add2},
                          0, false, false, 0, false, 0, 0);
}

hipError_t launchDescAddNullOpt(hipStream_t stream, const void* inPtr, void* optOutPtr,
                                void* outPtr, uint32_t n, uint32_t addend) {
    return aurora::launch(dim3(kGrid), dim3(kBlock), 0, stream, kDescAddNullOptShader,
                          sizeof(kDescAddNullOptShader), {inPtr, optOutPtr, outPtr},
                          {n, addend, optOutPtr ? 1u : 0u}, 0, false, /*subviews=*/true, 0, false,
                          0, 0, 0, 0, nullptr, nullptr, /*nullMask=*/(1u << 1));
}

hipError_t launchBdaAdd(hipStream_t stream, const void* inPtr, void* outPtr,
                        uint32_t n, uint32_t addend, dim3 grid = dim3(kGrid)) {
    BdaAddArgs args{aurora::deviceAddress(inPtr), aurora::deviceAddress(outPtr), n, addend};
    const void* refs[] = {inPtr, outPtr};
    return aurora::launchBda(grid, dim3(kBlock), 0, stream, kBdaAddShader, sizeof(kBdaAddShader),
                             &args, sizeof(args), refs, 2, 0, false, false, false, false, false,
                             0, 0);
}

void verifyFill(const uint32_t* dev, uint32_t n, uint32_t expectedBase, uint32_t step) {
    std::vector<uint32_t> host(n);
    OK(hipMemcpy(host.data(), dev, n * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < n; ++i)
        CHECK(host[i] == expectedBase + i * step);
}

void verifyConst(const uint32_t* dev, uint32_t n, uint32_t expected) {
    std::vector<uint32_t> host(n);
    OK(hipMemcpy(host.data(), dev, n * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < n; ++i)
        CHECK(host[i] == expected);
}

void testDescriptorRarAndHazards(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{}, *y3{}, *z1{}, *z2{}, *z3{}, *t{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMalloc(&y3, kBytes));
    OK(hipMalloc(&z1, kBytes));
    OK(hipMalloc(&z2, kBytes));
    OK(hipMalloc(&z3, kBytes));
    OK(hipMalloc(&t, kBytes));

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 100;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    // 1. RAR elision: Q/K/V-style fan-out reading shared X into disjoint Y1, Y2, Y3.
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(launchDescAdd(stream, x, y2, kN, 2));
    OK(launchDescAdd(stream, x, y3, kN, 3));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 2);
    CHECK(auroraEmittedEagerBarriers() == 0);
    CHECK(auroraElidedEagerBarriers() == 2);
    verifyFill(y1, kN, 101, 1);
    verifyFill(y2, kN, 102, 1);
    verifyFill(y3, kN, 103, 1);

    // 2. Disjoint RW inplace dispatches elide; same-buffer RW enforces WAW/RAW.
    aurora::resetEagerBarrierStats();
    OK(launchDescInplace(stream, y1, kN, 10));
    OK(launchDescInplace(stream, y2, kN, 20));
    OK(launchDescInplace(stream, y3, kN, 30));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 2);
    verifyFill(y1, kN, 111, 1);
    verifyFill(y2, kN, 122, 1);
    verifyFill(y3, kN, 133, 1);

    aurora::resetEagerBarrierStats();
    OK(launchDescInplace(stream, y1, kN, 5));
    OK(launchDescInplace(stream, y1, kN, 7));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 123, 1);

    // 3. RAW enforcement: X -> Y1, then Y1 -> Z1.
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 11));
    OK(launchDescAdd(stream, y1, z1, kN, 22));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(z1, kN, 133, 1);

    // 4. WAR enforcement: read X -> Y1, then overwrite X from Z1.
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 4));
    OK(launchDescAdd(stream, z1, x, kN, 5));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 104, 1);
    verifyFill(x, kN, 138, 1);

    // 5. WAW enforcement: two writers targeting Y1; second writer must win.
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, z1, y1, kN, 1000));
    OK(launchDescAdd(stream, x, y1, kN, 2));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 140, 1);

    // 6. Cross-wave pendingWrites preservation (compute + transfer in wave 1,
    //    single barrier at wave 2 start flushes both compute and transfer writes).
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(launchDescAdd(stream, x, y2, kN, 2));
    OK(hipMemsetAsync(t, 0x05, kBytes, stream));
    // Wave 2: Y1 triggers RAW barrier flushing Y1, Y2, AND T!
    OK(launchDescAdd(stream, y1, z1, kN, 10));
    OK(launchDescAdd(stream, y2, z2, kN, 20));
    OK(hipMemcpyAsync(z3, t, kBytes, hipMemcpyDeviceToDevice, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 4);
    verifyFill(z1, kN, 149, 1);
    verifyFill(z2, kN, 160, 1);
    verifyConst(z3, kN, 0x05050505u);

    OK(hipFree(t));
    OK(hipFree(z3));
    OK(hipFree(z2));
    OK(hipFree(z1));
    OK(hipFree(y3));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] descriptor RAR elision + RAW/WAR/WAW + cross-wave flush");
}

void testSubBufferTransfers(hipStream_t stream) {
    constexpr size_t kSlabWords = 16384;
    constexpr size_t kChunkWords = 1024;
    constexpr size_t kChunkBytes = kChunkWords * sizeof(uint32_t);
    uint32_t *slab{}, *dst1{}, *dst2{};
    OK(hipMalloc(&slab, kSlabWords * sizeof(uint32_t)));
    OK(hipMalloc(&dst1, 2 * kChunkBytes));
    OK(hipMalloc(&dst2, 2 * kChunkBytes));
    OK(hipDeviceSynchronize());

    // Disjoint sub-buffer fills within a single VkBuffer -> elided!
    aurora::resetEagerBarrierStats();
    OK(hipMemsetAsync(slab, 0x11, kChunkBytes, stream));
    OK(hipMemsetAsync(slab + kChunkWords, 0x22, kChunkBytes, stream));
    OK(hipMemsetAsync(slab + 2 * kChunkWords, 0x33, kChunkBytes, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 2);
    verifyConst(slab, kChunkWords, 0x11111111u);
    verifyConst(slab + kChunkWords, kChunkWords, 0x22222222u);
    verifyConst(slab + 2 * kChunkWords, kChunkWords, 0x33333333u);

    // Transfer RAR on identical source sub-buffer into disjoint destinations -> elided!
    aurora::resetEagerBarrierStats();
    OK(hipMemcpyAsync(dst1, slab, kChunkBytes, hipMemcpyDeviceToDevice, stream));
    OK(hipMemcpyAsync(dst2, slab, kChunkBytes, hipMemcpyDeviceToDevice, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 1);
    verifyConst(dst1, kChunkWords, 0x11111111u);
    verifyConst(dst2, kChunkWords, 0x11111111u);

    // Partial sub-buffer overlap RAW: fill [0, 2*chunk), copy [chunk, 2*chunk) -> barrier!
    aurora::resetEagerBarrierStats();
    OK(hipMemsetAsync(slab, 0x44, 2 * kChunkBytes, stream));
    OK(hipMemcpyAsync(dst1, slab + kChunkWords, kChunkBytes, hipMemcpyDeviceToDevice, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyConst(dst1, kChunkWords, 0x44444444u);

    // Partial sub-buffer overlap WAR: copy [0, 2*chunk) -> dst1, fill [chunk, 3*chunk) -> barrier!
    aurora::resetEagerBarrierStats();
    OK(hipMemcpyAsync(dst1, slab, 2 * kChunkBytes, hipMemcpyDeviceToDevice, stream));
    OK(hipMemsetAsync(slab + kChunkWords, 0x55, 2 * kChunkBytes, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyConst(dst1, 2 * kChunkWords, 0x44444444u);
    verifyConst(slab + kChunkWords, 2 * kChunkWords, 0x55555555u);

    // Partial sub-buffer overlap WAW: fill [0, 2*chunk) with 0x66, then [chunk, 3*chunk) with 0x77.
    aurora::resetEagerBarrierStats();
    OK(hipMemsetAsync(slab, 0x66, 2 * kChunkBytes, stream));
    OK(hipMemsetAsync(slab + kChunkWords, 0x77, 2 * kChunkBytes, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyConst(slab, kChunkWords, 0x66666666u);
    verifyConst(slab + kChunkWords, 2 * kChunkWords, 0x77777777u);

    // Span-table overflow (>64 tracked spans): first 64 fit & elide; overflow falls back safely.
    constexpr size_t kOverflowCount = 80;
    constexpr size_t kSmallWords = 16;
    constexpr size_t kSmallBytes = kSmallWords * sizeof(uint32_t);
    aurora::resetEagerBarrierStats();
    for (size_t i = 0; i < kOverflowCount; ++i) {
        OK(hipMemsetAsync(slab + i * kSmallWords, static_cast<int>(0x10 + (i & 0x7f)),
                          kSmallBytes, stream));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::elidedEagerBarriers() >= aurora::kMaxTrackedSpans - 1);
    CHECK(aurora::emittedEagerBarriers() > 0);
    std::vector<uint32_t> host(kOverflowCount * kSmallWords);
    OK(hipMemcpy(host.data(), slab, host.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kOverflowCount; ++i) {
        const uint32_t byteVal = static_cast<uint32_t>(0x10 + (i & 0x7f));
        const uint32_t wordVal = byteVal * 0x01010101u;
        for (size_t j = 0; j < kSmallWords; ++j)
            CHECK(host[i * kSmallWords + j] == wordVal);
    }

    OK(hipFree(dst2));
    OK(hipFree(dst1));
    OK(hipFree(slab));
    std::puts("  [PASS] sub-buffer disjoint/overlap transfers + >64 span overflow");
}

void testAliasedExternalBos(hipStream_t stream) {
    AuroraExternalInteropCaps caps{};
    OK(auroraGetExternalInteropCaps(&caps));

    uint32_t *x{}, *y{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y, kBytes));
    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 500;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    bool testedAny = false;
    if (caps.hasDmaBuf) {
        void *extA{}, *extB{};
        int fd = -1;
        if (auroraExportDmaBuf(kBytes, &extA, &fd) == hipSuccess) {
            int dupFd = ::dup(fd);
            CHECK(dupFd >= 0);
            if (auroraImportDmaBuf(dupFd, kBytes, 0, &extB) == hipSuccess) {
                testedAny = true;
                // extA and extB are distinct VkBuffers aliasing the SAME DMA-BUF BO!
                // Writing extA then reading extB MUST emit a barrier.
                aurora::resetEagerBarrierStats();
                OK(launchDescAdd(stream, x, extA, kN, 7));
                OK(launchDescAdd(stream, extB, y, kN, 3));
                OK(hipDeviceSynchronize());
                CHECK(aurora::emittedEagerBarriers() >= 1);
                CHECK(aurora::elidedEagerBarriers() == 0);
                verifyFill(y, kN, 510, 1);

                // Transfer aliasing: fill extA, copy from extB -> MUST emit barrier.
                aurora::resetEagerBarrierStats();
                OK(hipMemsetAsync(extA, 0x2a, kBytes, stream));
                OK(hipMemcpyAsync(y, extB, kBytes, hipMemcpyDeviceToDevice, stream));
                OK(hipDeviceSynchronize());
                CHECK(aurora::emittedEagerBarriers() >= 1);
                CHECK(aurora::elidedEagerBarriers() == 0);
                verifyConst(y, kN, 0x2a2a2a2au);

                OK(auroraFreeExternalBuffer(extB));
            } else {
                ::close(dupFd);
            }
            ::close(fd);
            OK(auroraFreeExternalBuffer(extA));
        }
    }

    if (caps.hasExternalMemoryHost) {
        const size_t align = std::max<size_t>(4096, caps.minImportedHostPointerAlignment);
        const size_t allocBytes = ((kBytes + align - 1) / align) * align;
        void* raw = nullptr;
        if (::posix_memalign(&raw, align, allocBytes) == 0 && raw) {
            std::memset(raw, 0, allocBytes);
            void *hostA{}, *hostB{};
            if (auroraImportHostMemory(raw, allocBytes, 0, &hostA) == hipSuccess) {
                if (auroraImportHostMemory(raw, allocBytes, 0, &hostB) == hipSuccess) {
                    testedAny = true;
                    aurora::resetEagerBarrierStats();
                    OK(launchDescAdd(stream, x, hostA, kN, 13));
                    OK(launchDescAdd(stream, hostB, y, kN, 17));
                    OK(hipDeviceSynchronize());
                    CHECK(aurora::emittedEagerBarriers() >= 1);
                    CHECK(aurora::elidedEagerBarriers() == 0);
                    verifyFill(y, kN, 530, 1);
                    OK(auroraFreeHostMemory(hostB));
                }
                OK(auroraFreeHostMemory(hostA));
            }
            std::free(raw);
        }
    }

    OK(hipFree(y));
    OK(hipFree(x));
    if (testedAny)
        std::puts("  [PASS] aliased external BOs conservatively enforce barriers");
    else
        std::puts("  [SKIP] aliased external BOs (device has no DMA-BUF or host-memory interop)");
}

void testBdaAndHints(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{}, *slab{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMalloc(&slab, 2 * kBytes));

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 200;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    // Probe BDA availability.
    const hipError_t probeRc = launchBdaAdd(stream, x, y1, kN, 1);
    if (probeRc == hipErrorNotSupported) {
        OK(hipFree(slab));
        OK(hipFree(y2));
        OK(hipFree(y1));
        OK(hipFree(x));
        std::puts("  [SKIP] BDA tests (BDA not supported on this device)");
        return;
    }
    OK(probeRc);
    OK(hipDeviceSynchronize());
    verifyFill(y1, kN, 201, 1);

    // 1. Unhinted BDA launches are ALWAYS opaque (even for disjoint buffers).
    aurora::resetEagerBarrierStats();
    OK(launchBdaAdd(stream, x, y1, kN, 5));
    OK(launchBdaAdd(stream, x, y2, kN, 6));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 205, 1);
    verifyFill(y2, kN, 206, 1);

    // 2. ScopedBdaAccessHint enables RAR elision on disjoint BDA outputs.
    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
        OK(launchBdaAdd(stream, x, y1, kN, 15));
    }
    {
        aurora::ScopedBdaAccessHint h2({{x, kBytes, false}, {y2, kBytes, true}});
        OK(launchBdaAdd(stream, x, y2, kN, 16));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 1);
    verifyFill(y1, kN, 215, 1);
    verifyFill(y2, kN, 216, 1);

    // 3. Sub-buffer disjoint vs overlapping BDA hints within a single slab.
    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {slab, kBytes, true}});
        OK(launchBdaAdd(stream, x, slab, kN, 1));
    }
    {
        aurora::ScopedBdaAccessHint h2({{x, kBytes, false}, {slab + kN, kBytes, true}});
        OK(launchBdaAdd(stream, x, slab + kN, kN, 2));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 1);
    verifyFill(slab, kN, 201, 1);
    verifyFill(slab + kN, kN, 202, 1);

    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {slab, kBytes, true}});
        OK(launchBdaAdd(stream, x, slab, kN, 3));
    }
    {
        // Overlaps [kN/2, kN) of the previous write -> MUST emit barrier!
        aurora::ScopedBdaAccessHint h2({{slab + kN / 2, kBytes, false}, {y1, kBytes, true}});
        OK(launchBdaAdd(stream, slab + kN / 2, y1, kN / 2, 10));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN / 2, 200 + kN / 2 + 13, 1);

    // 4. One-shot consumption: a single scope's hint applies ONLY to the first launch.
    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h({{x, kBytes, false}, {y1, kBytes, true}});
        OK(launchBdaAdd(stream, x, y1, kN, 21));
        // Second launch in the same scope has no active hint -> conservatively opaque!
        OK(launchBdaAdd(stream, x, y2, kN, 22));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 221, 1);
    verifyFill(y2, kN, 222, 1);

    // 5. Invalid hint (null pointer or unmapped host stack pointer) falls back to opaque.
    uint32_t stackLocal = 0;
    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
        OK(launchBdaAdd(stream, x, y1, kN, 31));
    }
    {
        aurora::ScopedBdaAccessHint hBad({{nullptr, kBytes, false}, {y2, kBytes, true}});
        OK(launchBdaAdd(stream, x, y2, kN, 32));
    }
    {
        aurora::ScopedBdaAccessHint hUnmapped({{&stackLocal, sizeof(stackLocal), false},
                                               {y1, kBytes, true}});
        OK(launchBdaAdd(stream, x, y1, kN, 33));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 2);
    CHECK(aurora::elidedEagerBarriers() == 0);

    // 6. Hint is cleared even when a BDA launch fails with an error.
    aurora::resetEagerBarrierStats();
    {
        aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
        OK(launchBdaAdd(stream, x, y1, kN, 41));
    }
    {
        aurora::ScopedBdaAccessHint hErr({{x, kBytes, false}, {y2, kBytes, true}});
        // Invalid grid (0, 0, 0) fails and must consume/clear hErr.
        CHECK(launchBdaAdd(stream, x, y2, kN, 42, dim3(0, 0, 0)) == hipErrorInvalidConfiguration);
        // Subsequent valid launch inside the same scope must see NO hint (opaque -> barrier).
        OK(launchBdaAdd(stream, x, y2, kN, 43));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y2, kN, 243, 1);

    // 7. Module / ext / non-BDA launch hint semantics:
    //    - Valid BDA module launch consumes ScopedBdaAccessHint and elides RAR barrier.
    //    - Failed module/ext launches clear ScopedBdaAccessHint on early validation errors.
    //    - Non-BDA module launch and non-BDA hipLaunchKernel (launchAddress) clear armed hints.
    auto wordsToHex = [](const uint32_t* words, size_t count) {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (size_t i = 0; i < count; ++i) oss << std::setw(8) << words[i];
        return oss.str();
    };
    const std::string descImg =
        "AURORA_HIP_2\ndesc_add ppss 0 0 " +
        wordsToHex(kDescAddShader, sizeof(kDescAddShader) / sizeof(uint32_t)) + "\n";
    const std::string bdaImg =
        "AURORA_HIP_9\nbda_add - 0 0 0 0 0 0 0 0 0 - 1 0 24 0 0 0:8:1,8:8:1,16:4:0,20:4:0 - - " +
        wordsToHex(kBdaAddShader, sizeof(kBdaAddShader) / sizeof(uint32_t)) + "\n";

    hipModule_t descMod{}, bdaMod{};
    hipFunction_t descFn{}, bdaFn{};
    OK(hipModuleLoadData(&descMod, descImg.c_str()));
    OK(hipModuleGetFunction(&descFn, descMod, "desc_add"));
    OK(hipModuleLoadData(&bdaMod, bdaImg.c_str()));
    OK(hipModuleGetFunction(&bdaFn, bdaMod, "bda_add"));

    uint32_t* y3{};
    OK(hipMalloc(&y3, kBytes));

    // 7a. Positive check: valid BDA module launch still consumes ScopedBdaAccessHint.
    {
        uint32_t nArg = kN, add1 = 51, add2 = 52;
        void* bdaArgs1[] = {&x, &y1, &nArg, &add1};
        void* bdaArgs2[] = {&x, &y2, &nArg, &add2};
        aurora::resetEagerBarrierStats();
        {
            aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
            OK(hipModuleLaunchKernel(bdaFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, bdaArgs1, nullptr));
        }
        {
            aurora::ScopedBdaAccessHint h2({{x, kBytes, false}, {y2, kBytes, true}});
            OK(hipModuleLaunchKernel(bdaFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, bdaArgs2, nullptr));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(y1, kN, 251, 1);
        verifyFill(y2, kN, 252, 1);
    }

    // 7b. Failed hipModuleLaunchKernel (null handle & zero grid), hipExtModuleLaunchKernel,
    //     and hipExtLaunchKernel must all clear armed hints before returning.
    {
        uint32_t nArg = kN, addArg = 60;
        void* bdaArgs[] = {&x, &y2, &nArg, &addArg};
        auto checkClearedAfterFailure = [&](auto failCall, uint32_t followAdd) {
            aurora::resetEagerBarrierStats();
            {
                aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
                OK(launchBdaAdd(stream, x, y1, kN, 61));
            }
            {
                aurora::ScopedBdaAccessHint hFail({{x, kBytes, false}, {y2, kBytes, true}});
                CHECK(failCall() != hipSuccess);
                // Subsequent valid BDA launch in same scope must see NO hint -> barrier!
                OK(launchBdaAdd(stream, x, y2, kN, followAdd));
            }
            OK(hipDeviceSynchronize());
            CHECK(aurora::emittedEagerBarriers() == 1);
            CHECK(aurora::elidedEagerBarriers() == 0);
            verifyFill(y2, kN, 200 + followAdd, 1);
        };

        checkClearedAfterFailure(
            [&] {
                return hipModuleLaunchKernel(nullptr, kGrid, 1, 1, kBlock, 1, 1, 0, stream, bdaArgs,
                                             nullptr);
            },
            62);
        checkClearedAfterFailure(
            [&] {
                return hipModuleLaunchKernel(bdaFn, 0, 1, 1, kBlock, 1, 1, 0, stream, bdaArgs,
                                             nullptr);
            },
            63);
        checkClearedAfterFailure(
            [&] {
                return hipExtModuleLaunchKernel(bdaFn, 0, 1, 1, kBlock, 1, 1, 0, stream, bdaArgs,
                                                nullptr, nullptr, nullptr, 0);
            },
            64);
        checkClearedAfterFailure(
            [&] {
                return hipExtLaunchKernel(nullptr, dim3(kGrid), dim3(kBlock), bdaArgs, 0, stream,
                                          nullptr, nullptr, 0);
            },
            65);
    }

    // 7c. Non-BDA hipModuleLaunchKernel clears armed BDA hint so subsequent BDA launch is opaque.
    {
        uint32_t nArg = kN, addDesc = 70;
        void* descArgs[] = {&x, &y3, &nArg, &addDesc};
        aurora::resetEagerBarrierStats();
        {
            aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
            OK(launchBdaAdd(stream, x, y1, kN, 71));
        }
        {
            aurora::ScopedBdaAccessHint hStale({{x, kBytes, false}, {y2, kBytes, true}});
            // Non-BDA module launch reads x -> writes y3 (disjoint from y1: elides its own
            // barrier against y1) AND must clear hStale.
            OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, descArgs,
                                     nullptr));
            // Subsequent BDA launch in the same scope must see NO hint -> emit barrier!
            OK(launchBdaAdd(stream, x, y2, kN, 72));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(y3, kN, 270, 1);
        verifyFill(y2, kN, 272, 1);
    }

    // 7d. Non-BDA hipLaunchKernel (launchAddress !k.bda branch) clears armed BDA hint.
    {
        static int kNonBdaRegKey = 0;
        aurora::KernelInfo nonBdaInfo{
            kDescAddShader, sizeof(kDescAddShader), "ppss", 0, false, false, 0, 0, 0, 0, 0, 0,
            "reg_desc_add"};
        aurora::KernelRegistration nonBdaReg(&kNonBdaRegKey, nonBdaInfo);

        uint32_t nArg = kN, addDesc = 80;
        void* descArgs[] = {&x, &y3, &nArg, &addDesc};
        aurora::resetEagerBarrierStats();
        {
            aurora::ScopedBdaAccessHint h1({{x, kBytes, false}, {y1, kBytes, true}});
            OK(launchBdaAdd(stream, x, y1, kN, 81));
        }
        {
            aurora::ScopedBdaAccessHint hStale({{x, kBytes, false}, {y2, kBytes, true}});
            OK(hipLaunchKernel(&kNonBdaRegKey, dim3(kGrid), dim3(kBlock), descArgs, 0, stream));
            OK(launchBdaAdd(stream, x, y2, kN, 82));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(y3, kN, 280, 1);
        verifyFill(y2, kN, 282, 1);
    }

    OK(hipFree(y3));
    OK(hipModuleUnload(bdaMod));
    OK(hipModuleUnload(descMod));

    OK(hipFree(slab));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] opaque BDA safety + ScopedBdaAccessHint semantics");
}

void testTimestamps(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMemset(x, 0, kBytes));
    OK(hipDeviceSynchronize());

    hipEvent_t ev1{}, ev2{};
    OK(hipEventCreate(&ev1));
    OK(hipEventCreate(&ev2));

    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(hipEventRecord(ev1, stream));
    OK(launchDescAdd(stream, x, y2, kN, 2));
    OK(hipEventRecord(ev2, stream));
    OK(hipDeviceSynchronize());

    // Timestamps must force barriers before and after even for disjoint ops.
    CHECK(aurora::elidedEagerBarriers() == 0);
    CHECK(aurora::emittedEagerBarriers() >= 2);
    float ms = -1.0f;
    const hipError_t elapsedRc = hipEventElapsedTime(&ms, ev1, ev2);
    CHECK(elapsedRc == hipSuccess || elapsedRc == hipErrorNotSupported);
    if (elapsedRc == hipSuccess)
        CHECK(ms >= 0.0f);

    OK(hipEventDestroy(ev2));
    OK(hipEventDestroy(ev1));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] timestamp barriers preserved");
}

void testEnvOverride(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{}, *y3{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMalloc(&y3, kBytes));
    OK(hipMemset(x, 0, kBytes));
    OK(hipDeviceSynchronize());

    constexpr const char* kEnv = "AURORA_HIP_EAGER_DAG_BARRIERS";
    const char* prev = std::getenv(kEnv);
    const std::string saved = prev ? prev : "";

    CHECK(::setenv(kEnv, "0", 1) == 0);
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(launchDescAdd(stream, x, y2, kN, 2));
    OK(launchDescAdd(stream, x, y3, kN, 3));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 2);
    CHECK(aurora::elidedEagerBarriers() == 0);

    CHECK(::setenv(kEnv, "1", 1) == 0);
    aurora::resetEagerBarrierStats();
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(launchDescAdd(stream, x, y2, kN, 2));
    OK(launchDescAdd(stream, x, y3, kN, 3));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 2);

    if (prev)
        CHECK(::setenv(kEnv, saved.c_str(), 1) == 0);
    else
        CHECK(::unsetenv(kEnv) == 0);

    OK(hipFree(y3));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] AURORA_HIP_EAGER_DAG_BARRIERS=0 override");
}

void testGraphCaptureNonInterference(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{}, *z{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMalloc(&z, kBytes));

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 10;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    hipStream_t branch{};
    hipEvent_t fork{}, join{};
    OK(hipStreamCreate(&branch));
    OK(hipEventCreate(&fork));
    OK(hipEventCreate(&join));

    hipGraph_t graph{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipEventRecord(fork, stream));
    OK(hipStreamWaitEvent(branch, fork, 0));
    OK(launchDescAdd(stream, x, y1, kN, 1));
    OK(launchDescAdd(branch, x, y2, kN, 2));
    OK(hipEventRecord(join, branch));
    OK(hipStreamWaitEvent(stream, join, 0));
    OK(launchDescAdd(stream, y1, z, kN, 3));
    OK(hipStreamEndCapture(stream, &graph));

    hipGraphExec_t exec{};
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    aurora::resetEagerBarrierStats();
    const uint64_t graphBarriersBefore = aurora::recordedGraphBarriers();
    for (int i = 0; i < 4; ++i)
        OK(hipGraphLaunch(exec, stream));
    OK(hipDeviceSynchronize());

    // CompiledGraph uses its own wavefront barrier path and must not perturb eager counters.
    CHECK(aurora::recordedGraphBarriers() - graphBarriersBefore == 1);
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 0);
    verifyFill(y1, kN, 11, 1);
    verifyFill(y2, kN, 12, 1);
    verifyFill(z, kN, 14, 1);

    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipEventDestroy(join));
    OK(hipEventDestroy(fork));
    OK(hipStreamDestroy(branch));
    OK(hipFree(z));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] graph capture & CompiledGraph non-interference");
}

void testCApiLaunchAccessHints(hipStream_t stream) {
    uint32_t *x{}, *y1{}, *y2{}, *y3{};
    OK(hipMalloc(&x, kBytes));
    OK(hipMalloc(&y1, kBytes));
    OK(hipMalloc(&y2, kBytes));
    OK(hipMalloc(&y3, kBytes));

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 300;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    const hipError_t probeRc = launchBdaAdd(stream, x, y1, kN, 1);
    const bool hasBda = (probeRc != hipErrorNotSupported);
    if (hasBda) {
        OK(probeRc);
        OK(hipDeviceSynchronize());
    }

    // 1. Descriptor SPIR-V safety invariants with C ABI hints:
    //    - Wrong write=0 on a writable binding MUST still enforce RAW barrier.
    //    - Incomplete hint missing a descriptor binding falls back to full descriptors.
    {
        aurora::resetEagerBarrierStats();
        AuroraAccessHint wrongReadOnly[2] = {{x, kBytes, 0}, {y1, kBytes, 0}};
        auroraSetNextLaunchAccessHints(wrongReadOnly, 2);
        OK(launchDescAdd(stream, x, y1, kN, 5));
        OK(launchDescAdd(stream, y1, y2, kN, 7));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y1, kN, 305, 1);
        verifyFill(y2, kN, 312, 1);

        // Incomplete hint (omits y1) falls back conservatively to full descriptors.
        aurora::resetEagerBarrierStats();
        AuroraAccessHint incomplete[1] = {{x, kBytes, 0}};
        auroraSetNextLaunchAccessHints(incomplete, 1);
        OK(launchDescAdd(stream, x, y1, kN, 9));
        OK(launchDescAdd(stream, y1, y2, kN, 11));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y1, kN, 309, 1);
        verifyFill(y2, kN, 320, 1);
    }

    // 2. count > 16 and nullptr/0 conservative opaque fallback on descriptor launch.
    {
        AuroraAccessHint tooMany[17];
        for (size_t i = 0; i < 17; ++i)
            tooMany[i] = {x, kBytes, 0};
        aurora::resetEagerBarrierStats();
        OK(launchDescAdd(stream, x, y1, kN, 1));
        auroraSetNextLaunchAccessHints(tooMany, 17);
        OK(launchDescAdd(stream, x, y2, kN, 2));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);

        // Arm valid hints, then overwrite with nullptr/0 -> must NOT inherit stale hints.
        aurora::resetEagerBarrierStats();
        OK(launchDescAdd(stream, x, y1, kN, 3));
        AuroraAccessHint valid[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
        auroraSetNextLaunchAccessHints(valid, 2);
        auroraSetNextLaunchAccessHints(nullptr, 2);
        OK(launchDescAdd(stream, x, y2, kN, 4));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);

        // Failed descriptor launch consumes & clears armed hints.
        aurora::resetEagerBarrierStats();
        OK(launchDescAdd(stream, x, y1, kN, 5));
        auroraSetNextLaunchAccessHints(tooMany, 17); // arms opaque
        CHECK(aurora::launch(dim3(0, 0, 0), dim3(kBlock), 0, stream, kDescAddShader,
                             sizeof(kDescAddShader), {x, y3}, {kN, 6u}, 0, false, false, 0, false,
                             0, 0) == hipErrorInvalidConfiguration);
        // Subsequent valid disjoint descriptor launch must see cleared state and elide!
        OK(launchDescAdd(stream, x, y2, kN, 7));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);
    }

    if (hasBda) {
        // 3. Stack array copy safety: arm from a stack array, clobber it, then launch.
        aurora::resetEagerBarrierStats();
        {
            AuroraAccessHint stackHints[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
            auroraSetNextLaunchAccessHints(stackHints, 2);
            std::memset(stackHints, 0xAA, sizeof(stackHints));
        }
        OK(launchBdaAdd(stream, x, y1, kN, 10));
        {
            AuroraAccessHint stackHints[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
            auroraSetNextLaunchAccessHints(stackHints, 2);
            std::memset(stackHints, 0x55, sizeof(stackHints));
        }
        OK(launchBdaAdd(stream, x, y2, kN, 20));
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(y1, kN, 310, 1);
        verifyFill(y2, kN, 320, 1);

        // 4. auroraClearNextLaunchAccessHints clears armed hints -> BDA falls back to opaque.
        aurora::resetEagerBarrierStats();
        {
            AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
            auroraSetNextLaunchAccessHints(h1, 2);
            OK(launchBdaAdd(stream, x, y1, kN, 11));
        }
        {
            AuroraAccessHint h2[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
            auroraSetNextLaunchAccessHints(h2, 2);
            auroraClearNextLaunchAccessHints();
            OK(launchBdaAdd(stream, x, y2, kN, 21));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);

        // 5. count > 16 on BDA -> conservative opaque barrier.
        aurora::resetEagerBarrierStats();
        {
            AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
            auroraSetNextLaunchAccessHints(h1, 2);
            OK(launchBdaAdd(stream, x, y1, kN, 12));
        }
        {
            AuroraAccessHint over[17];
            for (size_t i = 0; i < 17; ++i) over[i] = {x, kBytes, 0};
            over[1] = {y2, kBytes, 1};
            auroraSetNextLaunchAccessHints(over, 17);
            OK(launchBdaAdd(stream, x, y2, kN, 22));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);

        // 6. Failed BDA launch consumes & clears C ABI hints.
        aurora::resetEagerBarrierStats();
        {
            AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
            auroraSetNextLaunchAccessHints(h1, 2);
            OK(launchBdaAdd(stream, x, y1, kN, 13));
        }
        {
            AuroraAccessHint hErr[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
            auroraSetNextLaunchAccessHints(hErr, 2);
            CHECK(launchBdaAdd(stream, x, y2, kN, 23, dim3(0, 0, 0)) ==
                  hipErrorInvalidConfiguration);
            OK(launchBdaAdd(stream, x, y2, kN, 24));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y2, kN, 324, 1);
    }

    OK(hipFree(y3));
    OK(hipFree(y2));
    OK(hipFree(y1));
    OK(hipFree(x));
    std::puts("  [PASS] C ABI launch access hints (copy safety, >16 opaque, failure clear, SPIR-V check)");
}

void testSubSlabNonAliasing(hipStream_t stream) {
    // Allocate ONE 2 MiB buffer and slice disjoint regions inside it.
    constexpr size_t kSlabBytes = 2u << 20;
    void* slabRaw{};
    OK(hipMalloc(&slabRaw, kSlabBytes));
    auto* slabU32 = static_cast<uint32_t*>(slabRaw);

    // 1. Sub-slab hinted BDA launches inside the 2 MiB buffer.
    {
        uint32_t* x = slabU32 + 0;
        uint32_t* y1 = slabU32 + 16384;
        uint32_t* y2 = slabU32 + 32768;
        uint32_t* y3 = slabU32 + 49152;
        std::vector<uint32_t> init(kN);
        for (uint32_t i = 0; i < kN; ++i) init[i] = i + 400;
        OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
        OK(hipDeviceSynchronize());

        const hipError_t probeRc = launchBdaAdd(stream, x, y1, kN, 1);
        if (probeRc != hipErrorNotSupported) {
            OK(probeRc);
            OK(hipDeviceSynchronize());

            aurora::resetEagerBarrierStats();
            {
                const AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
                aurora::ScopedLaunchAccessHints s1(h1, 2);
                OK(launchBdaAdd(stream, x, y1, kN, 10));
            }
            {
                const AuroraAccessHint h2[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
                aurora::ScopedLaunchAccessHints s2(h2, 2);
                OK(launchBdaAdd(stream, x, y2, kN, 20));
            }
            {
                const AuroraAccessHint h3[2] = {{x, kBytes, 0}, {y3, kBytes, 1}};
                aurora::ScopedLaunchAccessHints s3(h3, 2);
                OK(launchBdaAdd(stream, x, y3, kN, 30));
            }
            OK(hipDeviceSynchronize());
            CHECK(aurora::emittedEagerBarriers() == 0);
            CHECK(aurora::elidedEagerBarriers() == 2);
            verifyFill(y1, kN, 410, 1);
            verifyFill(y2, kN, 420, 1);
            verifyFill(y3, kN, 430, 1);

            // Overlapping sub-slice RAW inside the same 2 MiB buffer -> barrier emitted!
            aurora::resetEagerBarrierStats();
            {
                const AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
                aurora::ScopedLaunchAccessHints s1(h1, 2);
                OK(launchBdaAdd(stream, x, y1, kN, 5));
            }
            {
                const AuroraAccessHint h2[2] = {{y1 + kN / 2, kBytes / 2, 0},
                                                {y2, kBytes / 2, 1}};
                aurora::ScopedLaunchAccessHints s2(h2, 2);
                OK(launchBdaAdd(stream, y1 + kN / 2, y2, kN / 2, 7));
            }
            OK(hipDeviceSynchronize());
            CHECK(aurora::emittedEagerBarriers() == 1);
            CHECK(aurora::elidedEagerBarriers() == 0);
            verifyFill(y2, kN / 2, 400 + kN / 2 + 12, 1);
        }
    }

    // 2. Sub-slab GEMM launches on disjoint vs overlapping sub-slices of the SAME 2 MiB slab.
    hipblasHandle_t handle{};
    CHECK(hipblasCreate(&handle) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSetStream(handle, stream) == HIPBLAS_STATUS_SUCCESS);

    auto runSubSlabGemmCheck = [&](int dim, size_t strideFloats) {
        auto* slabF = static_cast<float*>(slabRaw);
        const size_t elems = size_t(dim) * size_t(dim);
        float* a = slabF + 0 * strideFloats;
        float* b1 = slabF + 1 * strideFloats;
        float* b2 = slabF + 2 * strideFloats;
        float* c1 = slabF + 3 * strideFloats;
        float* c2 = slabF + 4 * strideFloats;
        float* c3 = slabF + 5 * strideFloats;

        std::vector<float> hA(elems), hB1(elems), hB2(elems);
        for (int col = 0; col < dim; ++col) {
            for (int row = 0; row < dim; ++row) {
                hA[col * dim + row] = (row == col) ? 2.0f : 0.0f;
                hB1[col * dim + row] = float((row + col) % 7 + 1);
                hB2[col * dim + row] = float((row * 2 + col) % 5 + 1);
            }
        }
        OK(hipMemcpy(a, hA.data(), elems * sizeof(float), hipMemcpyHostToDevice));
        OK(hipMemcpy(b1, hB1.data(), elems * sizeof(float), hipMemcpyHostToDevice));
        OK(hipMemcpy(b2, hB2.data(), elems * sizeof(float), hipMemcpyHostToDevice));
        OK(hipMemset(c1, 0, elems * sizeof(float)));
        OK(hipMemset(c2, 0, elems * sizeof(float)));
        OK(hipMemset(c3, 0, elems * sizeof(float)));
        OK(hipDeviceSynchronize());

        const float alpha = 1.0f, beta = 0.0f;

        // Two disjoint GEMMs sharing read-only A into disjoint C1, C2 inside ONE 2 MiB buffer.
        aurora::resetEagerBarrierStats();
        CHECK(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, dim, dim,
                           &alpha, a, dim, b1, dim, &beta, c1, dim) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, dim, dim,
                           &alpha, a, dim, b2, dim, &beta, c2, dim) == HIPBLAS_STATUS_SUCCESS);
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);

        std::vector<float> hC1(elems), hC2(elems), hC3(elems);
        OK(hipMemcpy(hC1.data(), c1, elems * sizeof(float), hipMemcpyDeviceToHost));
        OK(hipMemcpy(hC2.data(), c2, elems * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < elems; ++i) {
            CHECK(std::fabs(hC1[i] - 2.0f * hB1[i]) < 1e-3f);
            CHECK(std::fabs(hC2[i] - 2.0f * hB2[i]) < 1e-3f);
        }

        // Dependent GEMM pair: A * B1 -> C1, then C1 * A -> C3 (RAW on C1 inside same slab!).
        aurora::resetEagerBarrierStats();
        CHECK(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, dim, dim,
                           &alpha, a, dim, b1, dim, &beta, c1, dim) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, dim, dim,
                           &alpha, c1, dim, a, dim, &beta, c3, dim) == HIPBLAS_STATUS_SUCCESS);
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);

        OK(hipMemcpy(hC3.data(), c3, elems * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < elems; ++i) {
            CHECK(std::fabs(hC3[i] - 4.0f * hB1[i]) < 1e-3f);
        }
    };

    // 64x64 matrices at 16 KiB offsets inside the 2 MiB slab.
    runSubSlabGemmCheck(64, 4096);
    // 16x16 matrices packed inside the same 4 KiB window (shared descriptor base, non-zero offA/B/C).
    runSubSlabGemmCheck(16, 256);

    CHECK(hipblasDestroy(handle) == HIPBLAS_STATUS_SUCCESS);
    OK(hipFree(slabRaw));
    std::puts("  [PASS] sub-slab non-aliasing (2 MiB slab BDA + GEMM elision & overlap enforcement)");
}

void testSingleStreamGraphDagBarriers(hipStream_t stream) {
    constexpr size_t kSlabBytes = 2u << 20;
    void* slabRaw{};
    OK(hipMalloc(&slabRaw, kSlabBytes));
    auto* slab = static_cast<uint32_t*>(slabRaw);

    uint32_t* x = slab + 0;
    uint32_t* y1 = slab + 16384;
    uint32_t* y2 = slab + 32768;
    uint32_t* y3 = slab + 49152;
    uint32_t* y4 = slab + 65536;
    uint32_t* z = slab + 81920;

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 50;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    // Capture 4 independent launches on ONE stream + 1 dependent consumer (y1 -> z),
    // all residing inside ONE 2 MiB slab (using C ABI sub-slab hints so sub-slices do not alias).
    auto captureGraph = [&](bool useBda, hipGraph_t* outGraph) {
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        auto step = [&](const uint32_t* src, uint32_t* dst, uint32_t addend) {
            const AuroraAccessHint hints[2] = {{src, kBytes, 0}, {dst, kBytes, 1}};
            aurora::ScopedLaunchAccessHints scope(hints, 2);
            if (useBda)
                OK(launchBdaAdd(stream, src, dst, kN, addend));
            else
                OK(launchDescAdd(stream, src, dst, kN, addend));
        };
        step(x, y1, 1);
        step(x, y2, 2);
        step(x, y3, 3);
        step(x, y4, 4);
        step(y1, z, 10);
        OK(hipStreamEndCapture(stream, outGraph));
    };

    constexpr const char* kGraphDagEnv = "AURORA_HIP_GRAPH_DAG_BARRIERS";
    const char* prevEnv = std::getenv(kGraphDagEnv);
    const std::string savedEnv = prevEnv ? prevEnv : "";

    auto runCase = [&](bool useBda) {
        hipGraph_t graph{};
        captureGraph(useBda, &graph);

        // Default (DAG barriers enabled): 4 independent launches elide 3 barriers,
        // dependent consumer emits 1 barrier.
        CHECK(::unsetenv(kGraphDagEnv) == 0);
        hipGraphExec_t execDag{};
        OK(hipGraphInstantiate(&execDag, graph, nullptr, nullptr, 0));
        auroraResetGraphBarrierStats();
        aurora::resetEagerBarrierStats();
        for (int i = 0; i < 3; ++i)
            OK(hipGraphLaunch(execDag, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() >= 3);
        CHECK(aurora::elidedGraphBarriers() == auroraElidedGraphBarriers());
        CHECK(auroraEmittedGraphBarriers() == 1);
        CHECK(aurora::emittedGraphBarriers() == auroraEmittedGraphBarriers());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y1, kN, 51, 1);
        verifyFill(y2, kN, 52, 1);
        verifyFill(y3, kN, 53, 1);
        verifyFill(y4, kN, 54, 1);
        verifyFill(z, kN, 61, 1);
        OK(hipGraphExecDestroy(execDag));

        // AURORA_HIP_GRAPH_DAG_BARRIERS=0: 0 elisions, 4 emitted barriers (1 per level step).
        CHECK(::setenv(kGraphDagEnv, "0", 1) == 0);
        hipGraphExec_t execOff{};
        OK(hipGraphInstantiate(&execOff, graph, nullptr, nullptr, 0));
        OK(hipMemset(y1, 0, kBytes));
        OK(hipMemset(z, 0, kBytes));
        OK(hipDeviceSynchronize());
        auroraResetGraphBarrierStats();
        OK(hipGraphLaunch(execOff, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 0);
        CHECK(auroraEmittedGraphBarriers() == 4);
        verifyFill(y1, kN, 51, 1);
        verifyFill(y2, kN, 52, 1);
        verifyFill(y3, kN, 53, 1);
        verifyFill(y4, kN, 54, 1);
        verifyFill(z, kN, 61, 1);
        OK(hipGraphExecDestroy(execOff));

        OK(hipGraphDestroy(graph));
    };

    runCase(false);
    if (launchBdaAdd(stream, x, y1, kN, 1) != hipErrorNotSupported) {
        OK(hipDeviceSynchronize());
        runCase(true);
    }

    if (prevEnv)
        CHECK(::setenv(kGraphDagEnv, savedEnv.c_str(), 1) == 0);
    else
        CHECK(::unsetenv(kGraphDagEnv) == 0);

    // AURORA_HIP_GRAPH_WAVEFRONT_BARRIERS=0 keeps dagBarriers off even when
    // AURORA_HIP_GRAPH_DAG_BARRIERS is unset.
    {
        constexpr const char* kWavefrontEnv = "AURORA_HIP_GRAPH_WAVEFRONT_BARRIERS";
        const char* prevWf = std::getenv(kWavefrontEnv);
        const std::string savedWf = prevWf ? prevWf : "";

        hipGraph_t graph{};
        captureGraph(false, &graph);

        CHECK(::unsetenv(kGraphDagEnv) == 0);
        CHECK(::setenv(kWavefrontEnv, "0", 1) == 0);
        hipGraphExec_t execWfOff{};
        OK(hipGraphInstantiate(&execWfOff, graph, nullptr, nullptr, 0));
        OK(hipMemset(y1, 0, kBytes));
        OK(hipMemset(z, 0, kBytes));
        OK(hipDeviceSynchronize());
        auroraResetGraphBarrierStats();
        OK(hipGraphLaunch(execWfOff, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 0);
        CHECK(auroraEmittedGraphBarriers() == 4);
        verifyFill(y1, kN, 51, 1);
        verifyFill(z, kN, 61, 1);
        OK(hipGraphExecDestroy(execWfOff));
        OK(hipGraphDestroy(graph));

        if (prevWf)
            CHECK(::setenv(kWavefrontEnv, savedWf.c_str(), 1) == 0);
        else
            CHECK(::unsetenv(kWavefrontEnv) == 0);
        if (prevEnv)
            CHECK(::setenv(kGraphDagEnv, savedEnv.c_str(), 1) == 0);
        else
            CHECK(::unsetenv(kGraphDagEnv) == 0);
    }

    OK(hipFree(slabRaw));
    std::puts("  [PASS] single-stream captured HIP graph DAG barrier elision + env overrides");
}

void testSharedSlabMultiWriteAndNullMaskHints(hipStream_t stream) {
    constexpr size_t kSlabBytes = 2u << 20;
    void* slabRaw{};
    OK(hipMalloc(&slabRaw, kSlabBytes));
    auto* slab = static_cast<uint32_t*>(slabRaw);

    uint32_t* x = slab + 0;
    uint32_t* out1 = slab + 16384;
    uint32_t* out2 = slab + 32768;
    uint32_t* y = slab + 49152;

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 700;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    // 1. Buggy hint marks out1 read-only while out2 (at a higher offset inside out1's
    //    Vulkan descriptor range!) is marked write=1 -> must NOT reuse out2's write span
    //    for out1; must fall back to fullDescriptorAccess() and emit RAW barrier!
    {
        aurora::resetEagerBarrierStats();
        const AuroraAccessHint buggy1[3] = {
            {x, kBytes, 0},
            {out1, kBytes, 0}, // BUG: out1 is writable!
            {out2, kBytes, 1},
        };
        {
            aurora::ScopedLaunchAccessHints s(buggy1, 3);
            OK(launchDescDualWrite(stream, x, out1, out2, kN, 11, 22));
        }
        {
            const AuroraAccessHint hRead[2] = {{out1, kBytes, 0}, {y, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(hRead, 2);
            OK(launchDescAdd(stream, out1, y, kN, 3));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y, kN, 714, 1);
    }

    // 2. Buggy hint marks out2 read-only while out1 is write=1 -> must enforce barrier on out2!
    {
        aurora::resetEagerBarrierStats();
        const AuroraAccessHint buggy2[3] = {
            {x, kBytes, 0},
            {out1, kBytes, 1},
            {out2, kBytes, 0}, // BUG: out2 is writable!
        };
        {
            aurora::ScopedLaunchAccessHints s(buggy2, 3);
            OK(launchDescDualWrite(stream, x, out1, out2, kN, 15, 25));
        }
        {
            const AuroraAccessHint hRead[2] = {{out2, kBytes, 0}, {y, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(hRead, 2);
            OK(launchDescAdd(stream, out2, y, kN, 5));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y, kN, 730, 1);
    }

    // 3. Buggy hint omits out1 completely, leaving only out2 (write=1) whose span sits inside
    //    BOTH out1's and out2's Vulkan descriptors -> must fall back and emit RAW barrier!
    {
        aurora::resetEagerBarrierStats();
        const AuroraAccessHint omitted[2] = {
            {x, kBytes, 0},
            {out2, kBytes, 1},
        };
        {
            aurora::ScopedLaunchAccessHints s(omitted, 2);
            OK(launchDescDualWrite(stream, x, out1, out2, kN, 31, 41));
        }
        {
            const AuroraAccessHint hRead[2] = {{out1, kBytes, 0}, {y, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(hRead, 2);
            OK(launchDescAdd(stream, out1, y, kN, 9));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y, kN, 740, 1);
    }

    // 4. Two writable bindings with identical (buffer, offset, range) and only 1 write hint
    //    must still fall back to fullDescriptorAccess() (blocking disjoint sub-slab elision).
    {
        aurora::resetEagerBarrierStats();
        const AuroraAccessHint singleWrite[2] = {
            {x, kBytes, 0},
            {out1, kBytes, 1},
        };
        {
            aurora::ScopedLaunchAccessHints s(singleWrite, 2);
            OK(launchDescDualWrite(stream, x, out1, out1, kN, 5, 5));
        }
        {
            // Disjoint slice at y: if fallback occurred, out1's full descriptor covers [out1, slabEnd)
            // which overlaps y -> barrier emitted!
            const AuroraAccessHint hDisjoint[2] = {{x, kBytes, 0}, {y, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(hDisjoint, 2);
            OK(launchDescAdd(stream, x, y, kN, 6));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 1);
        CHECK(aurora::elidedEagerBarriers() == 0);
        verifyFill(y, kN, 706, 1);
    }

    // 5. Valid reversed-order hints ({out2, out1, x}) must succeed via exact bipartite matching:
    //    disjoint follow-up elides barrier, dependent follow-up enforces barrier.
    {
        aurora::resetEagerBarrierStats();
        const AuroraAccessHint reversed[3] = {
            {out2, kBytes, 1},
            {out1, kBytes, 1},
            {x, kBytes, 0},
        };
        {
            aurora::ScopedLaunchAccessHints s(reversed, 3);
            OK(launchDescDualWrite(stream, x, out1, out2, kN, 17, 27));
        }
        {
            const AuroraAccessHint hDisjoint[2] = {{x, kBytes, 0}, {y, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(hDisjoint, 2);
            OK(launchDescAdd(stream, x, y, kN, 37));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(out1, kN, 717, 1);
        verifyFill(out2, kN, 727, 1);
        verifyFill(y, kN, 737, 1);
    }

    // 6. nullMask-substituted dummy binding (r.nullStorage) must NOT break sub-slab narrowing
    //    of the real bindings on a shared 2 MiB slab.
    {
        aurora::resetEagerBarrierStats();
        {
            const AuroraAccessHint h1[2] = {{x, kBytes, 0}, {out1, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(h1, 2);
            OK(launchDescAddNullOpt(stream, x, nullptr, out1, kN, 41));
        }
        {
            const AuroraAccessHint h2[2] = {{x, kBytes, 0}, {out2, kBytes, 1}};
            aurora::ScopedLaunchAccessHints s(h2, 2);
            OK(launchDescAddNullOpt(stream, x, nullptr, out2, kN, 42));
        }
        OK(hipDeviceSynchronize());
        CHECK(aurora::emittedEagerBarriers() == 0);
        CHECK(aurora::elidedEagerBarriers() == 1);
        verifyFill(out1, kN, 741, 1);
        verifyFill(out2, kN, 742, 1);
    }

    OK(hipFree(slabRaw));
    std::puts("  [PASS] shared-slab multi-write matching without replacement + nullMask narrowing");
}

void testNonBdaModuleLaunchHints(hipStream_t stream) {
    constexpr size_t kSlabBytes = 2u << 20;
    void* slabRaw{};
    OK(hipMalloc(&slabRaw, kSlabBytes));
    auto* slab = static_cast<uint32_t*>(slabRaw);

    uint32_t* x = slab + 0;
    uint32_t* y1 = slab + 16384;
    uint32_t* y2 = slab + 32768;

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 800;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    auto wordsToHex = [](const uint32_t* words, size_t count) {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (size_t i = 0; i < count; ++i) oss << std::setw(8) << words[i];
        return oss.str();
    };
    const std::string descImg =
        "AURORA_HIP_2\ndesc_add ppss 0 0 " +
        wordsToHex(kDescAddShader, sizeof(kDescAddShader) / sizeof(uint32_t)) + "\n";

    hipModule_t descMod{};
    hipFunction_t descFn{};
    OK(hipModuleLoadData(&descMod, descImg.c_str()));
    OK(hipModuleGetFunction(&descFn, descMod, "desc_add"));

    uint32_t nArg = kN, add1 = 10, add2 = 20;
    void* args1[] = {&x, &y1, &nArg, &add1};
    void* args2[] = {&x, &y2, &nArg, &add2};

    // 1. Valid sub-slab C ABI hints forwarded through non-BDA hipModuleLaunchKernel elide barrier!
    aurora::resetEagerBarrierStats();
    {
        const AuroraAccessHint h1[2] = {{x, kBytes, 0}, {y1, kBytes, 1}};
        aurora::ScopedLaunchAccessHints s(h1, 2);
        OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, args1, nullptr));
    }
    {
        const AuroraAccessHint h2[2] = {{x, kBytes, 0}, {y2, kBytes, 1}};
        aurora::ScopedLaunchAccessHints s(h2, 2);
        OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, args2, nullptr));
    }
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 1);
    verifyFill(y1, kN, 810, 1);
    verifyFill(y2, kN, 820, 1);

    // 2. count > 16 and nullptr/0 C ABI hints on non-BDA hipModuleLaunchKernel fall back to opaque!
    uint32_t *sepX{}, *sepY1{}, *sepY2{};
    OK(hipMalloc(&sepX, kBytes));
    OK(hipMalloc(&sepY1, kBytes));
    OK(hipMalloc(&sepY2, kBytes));
    OK(hipMemcpy(sepX, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    void* sepArgs1[] = {&sepX, &sepY1, &nArg, &add1};
    void* sepArgs2[] = {&sepX, &sepY2, &nArg, &add2};

    AuroraAccessHint tooMany[17];
    for (size_t i = 0; i < 17; ++i) tooMany[i] = {sepX, kBytes, 0};

    aurora::resetEagerBarrierStats();
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs1, nullptr));
    auroraSetNextLaunchAccessHints(tooMany, 17);
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs2, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);

    aurora::resetEagerBarrierStats();
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs1, nullptr));
    auroraSetNextLaunchAccessHints(nullptr, 2);
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs2, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 1);
    CHECK(aurora::elidedEagerBarriers() == 0);

    // 3. decodeArguments error clears armed opaque hint so subsequent disjoint launch still elides.
    aurora::resetEagerBarrierStats();
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs1, nullptr));
    auroraSetNextLaunchAccessHints(tooMany, 17);
    CHECK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, nullptr, nullptr) ==
          hipErrorInvalidValue);
    OK(hipModuleLaunchKernel(descFn, kGrid, 1, 1, kBlock, 1, 1, 0, stream, sepArgs2, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(aurora::emittedEagerBarriers() == 0);
    CHECK(aurora::elidedEagerBarriers() == 1);

    OK(hipFree(sepY2));
    OK(hipFree(sepY1));
    OK(hipFree(sepX));
    OK(hipModuleUnload(descMod));
    OK(hipFree(slabRaw));
    std::puts("  [PASS] non-BDA hipModuleLaunchKernel C ABI hint forwarding & opaque fallback");
}

void testCompiledGraphDagAccuracyAndTransfers(hipStream_t stream) {
    constexpr size_t kSlabBytes = 2u << 20;
    void* slabRaw{};
    OK(hipMalloc(&slabRaw, kSlabBytes));
    auto* slab = static_cast<uint32_t*>(slabRaw);

    uint32_t* x = slab + 0;
    uint32_t* y1 = slab + 16384;
    uint32_t* y2 = slab + 32768;
    uint32_t* s1 = slab + 49152;
    uint32_t* s2 = slab + 65536;
    uint32_t* z1 = slab + 81920;
    uint32_t* z2 = slab + 98304;
    uint32_t* z3 = slab + 114688;

    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 900;
    OK(hipMemcpy(x, init.data(), kBytes, hipMemcpyHostToDevice));
    OK(hipDeviceSynchronize());

    auto stepAdd = [&](hipStream_t s, const uint32_t* src, uint32_t* dst, uint32_t addend) {
        const AuroraAccessHint hints[2] = {{src, kBytes, 0}, {dst, kBytes, 1}};
        aurora::ScopedLaunchAccessHints scope(hints, 2);
        OK(launchDescAdd(s, src, dst, kN, addend));
    };

    // 1. 3-level CompiledGraph with disjoint middle level:
    //    L0: x -> y1, L1: x -> y2 (disjoint), L2: y1 -> z1 (reads L0 output).
    //    priorTracker stays accumulated across L0+L1 -> L0->L1 elided (1), L0->L2 enforced (1).
    {
        hipGraph_t graph{};
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        stepAdd(stream, x, y1, 1);
        stepAdd(stream, x, y2, 2);
        stepAdd(stream, y1, z1, 10);
        OK(hipStreamEndCapture(stream, &graph));

        hipGraphExec_t exec{};
        auroraResetGraphBarrierStats();
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphLaunch(exec, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 1);
        CHECK(auroraEmittedGraphBarriers() == 1);
        verifyFill(y1, kN, 901, 1);
        verifyFill(y2, kN, 902, 1);
        verifyFill(z1, kN, 911, 1);

        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));
    }

    // 2. Multi-node level telemetry accuracy:
    //    L0 writes y1; L1 has TWO parallel nodes: branch1 writes disjoint y2, branch2 reads y1 -> z1.
    //    Must emit 1 barrier and credit 0 elisions (never credit elision on the first disjoint op!).
    {
        hipStream_t branch{};
        hipEvent_t fork{}, join{};
        OK(hipStreamCreate(&branch));
        OK(hipEventCreate(&fork));
        OK(hipEventCreate(&join));

        hipGraph_t graph{};
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        stepAdd(stream, x, y1, 3);
        OK(hipEventRecord(fork, stream));
        OK(hipStreamWaitEvent(branch, fork, 0));
        // L1 op 1 (disjoint from y1):
        stepAdd(stream, x, y2, 4);
        // L1 op 2 (RAW hazard on y1 from L0):
        stepAdd(branch, y1, z1, 20);
        OK(hipEventRecord(join, branch));
        OK(hipStreamWaitEvent(stream, join, 0));
        OK(hipStreamEndCapture(stream, &graph));

        hipGraphExec_t exec{};
        auroraResetGraphBarrierStats();
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphLaunch(exec, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 0);
        CHECK(auroraEmittedGraphBarriers() == 1);
        verifyFill(y1, kN, 903, 1);
        verifyFill(y2, kN, 904, 1);
        verifyFill(z1, kN, 923, 1);

        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));
        OK(hipEventDestroy(join));
        OK(hipEventDestroy(fork));
        OK(hipStreamDestroy(branch));
    }

    // 3. Fully disjoint 2-level CompiledGraph credits elision on endCompiledGraph.
    {
        hipGraph_t graph{};
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        stepAdd(stream, x, y1, 5);
        stepAdd(stream, x, y2, 6);
        OK(hipStreamEndCapture(stream, &graph));

        hipGraphExec_t exec{};
        auroraResetGraphBarrierStats();
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphLaunch(exec, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 1);
        CHECK(auroraEmittedGraphBarriers() == 0);
        verifyFill(y1, kN, 905, 1);
        verifyFill(y2, kN, 906, 1);

        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));
    }

    // 4. CompiledGraph transfer (hipMemsetAsync/hipMemcpyAsync) + compute DAG elision & hazards:
    //    L0: memset(s1, 0x11)
    //    L1: memset(s2, 0x22)           -> elide (1)
    //    L2: compute(x -> y1)           -> elide (2)
    //    L3: memcpy(z1 <- s1)           -> RAW hazard with L0 -> emit (1)
    //    L4: compute(y1 -> z2)          -> y1 already flushed by L3's barrier, disjoint from L3 -> elide (3)
    //    L5: memcpy(z3 <- z2)           -> RAW hazard with L4 -> emit (2)
    {
        hipGraph_t graph{};
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        OK(hipMemsetAsync(s1, 0x11, kBytes, stream));
        OK(hipMemsetAsync(s2, 0x22, kBytes, stream));
        stepAdd(stream, x, y1, 7);
        OK(hipMemcpyAsync(z1, s1, kBytes, hipMemcpyDeviceToDevice, stream));
        stepAdd(stream, y1, z2, 8);
        OK(hipMemcpyAsync(z3, z2, kBytes, hipMemcpyDeviceToDevice, stream));
        OK(hipStreamEndCapture(stream, &graph));

        hipGraphExec_t exec{};
        auroraResetGraphBarrierStats();
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphLaunch(exec, stream));
        OK(hipDeviceSynchronize());
        CHECK(auroraElidedGraphBarriers() == 3);
        CHECK(auroraEmittedGraphBarriers() == 2);
        verifyConst(s1, kN, 0x11111111u);
        verifyConst(s2, kN, 0x22222222u);
        verifyFill(y1, kN, 907, 1);
        verifyConst(z1, kN, 0x11111111u);
        verifyFill(z2, kN, 915, 1);
        verifyFill(z3, kN, 915, 1);

        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));
    }

    OK(hipFree(slabRaw));
    std::puts("  [PASS] CompiledGraph 3-level DAG, multi-node telemetry accuracy, and transfer+compute DAG");
}

} // namespace

int main() {
    std::puts("Running eager DAG barrier elision tests...");
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));

    testDescriptorRarAndHazards(stream);
    testSubBufferTransfers(stream);
    testAliasedExternalBos(stream);
    testBdaAndHints(stream);
    testTimestamps(stream);
    testEnvOverride(stream);
    testGraphCaptureNonInterference(stream);
    testCApiLaunchAccessHints(stream);
    testSubSlabNonAliasing(stream);
    testSingleStreamGraphDagBarriers(stream);
    testSharedSlabMultiWriteAndNullMaskHints(stream);
    testNonBdaModuleLaunchHints(stream);
    testCompiledGraphDagAccuracyAndTransfers(stream);

    OK(hipStreamDestroy(stream));
    std::puts("All eager DAG barrier elision tests passed!");
    return 0;
}
