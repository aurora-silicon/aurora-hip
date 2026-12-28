// Compile this section with glslc for Vulkan 1.2 (SPIR-V 1.5).
#ifdef BDA_SHADER
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x_id = 0) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float v[]; };
#ifdef BDA_DIRECT
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Table { uint64_t p[]; };
layout(push_constant, std430) uniform Args {
    uint64_t dst;
    uint n;
    uint64_t a;
    uint64_t b;
    uint64_t table;
    uint64_t byteOffset;
} pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    uint64_t a = pc.a, b = pc.b;
    if (pc.table != 0ul) {
        a = Table(pc.table).p[0];
        b = Table(pc.table).p[1];
    }
    Floats(pc.dst + pc.byteOffset).v[i] = Floats(a).v[i] + Floats(b).v[i];
}
#else
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Args {
    uint64_t dst;
    uint index;
    layout(offset = 8188) float value;
};
layout(push_constant) uniform Address { Args args; } pc;
void main() {
    Floats(pc.args.dst).v[pc.args.index] = pc.args.value;
}
#endif
#else
#include <hip/hip_runtime.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <vector>

static const uint32_t direct[] =
#include "bda_DIRECT.inc"
;
static const uint32_t indirect[] =
#include "bda_INDIRECT.inc"
;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

struct View { float* data; uint32_t n; };
struct Params { View view; float* a; float* b; float** table; uint64_t byteOffset; };
struct Large { uint64_t dst; uint32_t index; char padding[8176]; float value; };
static_assert(sizeof(Params) == 48 && sizeof(Large) == 8192);

static void add() {}
static const aurora::KernelArgSpec specs[] = {{0,16,0}, {16,8,1}, {24,8,1}, {32,8,1}, {40,8,0}};
static const aurora::KernelPtrPatch patches[] = {{0}};
static aurora::KernelRegistration registration(reinterpret_cast<void*>(add),
    {direct, sizeof(direct), "-", 0, false, false, 0, 0, 0, 0, 0, 0, "add", nullptr, 0, 0,
     true, false, sizeof(Params), specs, 5, patches, 1});

static int largeBuffer(const hipDeviceProp_t& props, Params p, const void* const* tracked) {
    constexpr uint64_t high = 1ull << 32;
    if (props.totalGlobalMem < 2 * high) return 0;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    uint32_t version{};
    CHECK(!vkEnumerateInstanceVersion(&version));
    app.apiVersion = std::min(version, VK_API_VERSION_1_3);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance{};
    CHECK(!vkCreateInstance(&ci, nullptr, &instance));
    uint32_t count{};
    CHECK(!vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    CHECK(!vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    VkDeviceSize limit = 0;
    for (auto gpu : devices) {
        VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &m4};
        VkPhysicalDeviceProperties2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(gpu, &info);
        if (!std::memcmp(id.deviceUUID, props.uuid.bytes, VK_UUID_SIZE)) limit = m4.maxBufferSize;
    }
    vkDestroyInstance(instance, nullptr);
    if (limit <= high) {
        std::printf("Skipping >4 GiB allocation (maxBufferSize=%llu)\n", (unsigned long long)limit);
        return 0;
    }
    CHECK(!hipMalloc(&p.view.data, high + sizeof(float)));
    p.view.n = 1;
    p.byteOffset = high;
    const void* refs[] = {p.view.data, tracked[1], tracked[2], nullptr};
    CHECK(!aurora::launchBda(1, 1, 0, nullptr, direct, sizeof(direct), &p, sizeof(p), refs, 4,
                             0, false, false, false, false, false, 0, 0));
    float value = 0;
    CHECK(!hipMemcpy(&value, p.view.data + high / sizeof(float), sizeof(value), hipMemcpyDeviceToHost));
    CHECK(value == 7);
    CHECK(!hipFree(p.view.data));
    return 0;
}

int main() {
    constexpr unsigned n = 96;
    constexpr size_t bytes = sizeof(float) * n;
    hipDeviceProp_t props{};
    CHECK(!hipGetDeviceProperties(&props, 0));
    CHECK(direct[1] == 0x10500 && indirect[1] == 0x10500);
    float *a, *b, *dst;
    CHECK(!hipMalloc(&a, bytes) && !hipMallocManaged(&b, bytes) && !hipMallocManaged(&dst, bytes));
    float h[n];
    for (unsigned i = 0; i < n; ++i) h[i] = i + 4, b[i] = 3, dst[i] = -1;
    CHECK(!hipMemcpy(a, h, bytes, hipMemcpyHostToDevice));
    CHECK(!aurora::deviceAddress(nullptr));
    CHECK(aurora::deviceAddress(a + 1) == uintptr_t(a) + 4);
    CHECK(aurora::deviceAddress(b + 1) == aurora::deviceAddress(b) + 4);
    auto gpu = [](float* ptr) { return reinterpret_cast<float*>(aurora::deviceAddress(ptr)); };
    Params packed{{gpu(dst), n}, a, gpu(b), nullptr, 0};
    const void* refs[] = {dst, a, b, nullptr};
    auto launch = [&](hipStream_t stream) {
        return aurora::launchBda(3, 32, 0, stream, direct, sizeof(direct), &packed, sizeof(packed),
                                 refs, 4, 0, false, false, false, false, false, 0, 0);
    };
    auto result = launch(nullptr);
    if (std::getenv("AURORA_HIP_DISABLE_BDA")) {
        CHECK(result == hipErrorNotSupported);
        CHECK(!hipFree(a) && !hipFree(b) && !hipFree(dst));
        return 0;
    }
    CHECK(!result && !hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) CHECK(dst[i] == i + 7);

    // A raw host array of device pointers needs no fixup after the copy.
    float** table;
    float* hostTable[] = {a, a};
    CHECK(!hipMalloc(&table, sizeof(hostTable)));
    CHECK(!hipMemcpy(table, hostTable, sizeof(hostTable), hipMemcpyHostToDevice));
    packed.table = table;
    refs[3] = table;
    CHECK(!launch(nullptr) && !hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) CHECK(dst[i] == 2 * h[i]);
    packed.table = nullptr;
    refs[3] = nullptr;
    CHECK(!hipFree(table));

    // A synthetic base makes truncation observable even on a 4 GiB device.
    packed.byteOffset = (1ull << 32) + 4;
    packed.view.data = reinterpret_cast<float*>(uintptr_t(gpu(dst)) - packed.byteOffset);
    CHECK(!launch(nullptr) && !hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) CHECK(dst[i] == i + 7);
    packed.byteOffset = 0;
    packed.view.data = gpu(dst);
    CHECK(!largeBuffer(props, packed, refs));

    // Three ringfuls, all with distinct arguments. Reusing a slot too soon
    // would write the last value several times and leave earlier slots stale.
    Large big{aurora::deviceAddress(dst)};
    for (unsigned i = 0; i < n; ++i) {
        big.index = i;
        big.value = i + 91;
        CHECK(!aurora::launchBda(1, 1, 0, nullptr, indirect, sizeof(indirect), &big, sizeof(big),
                                 refs, 1, 0, false, true, false, false, false, 0, 0));
    }
    CHECK(!hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) CHECK(dst[i] == i + 91);

    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(!hipStreamCreate(&stream));
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!launch(stream));
    CHECK(!hipStreamEndCapture(stream, &graph));
    packed.view.n = 0;
    CHECK(!hipGraphInstantiate(&exec, graph));
    for (unsigned j = 0; j < 2; ++j) {
        b[0] = 10 + j;
        CHECK(!hipGraphLaunch(exec, stream) && !hipStreamSynchronize(stream));
        CHECK(dst[0] == 14 + j);
    }
    CHECK(!hipGraphExecDestroy(exec) && !hipGraphDestroy(graph));

    // The registered function takes View by value. Both the getter and
    // subsequent parameter updates use original host pointer values.
    View view{dst, n};
    uint64_t offset = 0;
    table = nullptr;
    void* args[] = {&view, &a, &b, &table, &offset};
    auto key = reinterpret_cast<void*>(add);
    CHECK(!hipLaunchKernel(key, 3, 32, args, 0, stream) && !hipStreamSynchronize(stream));
    CHECK(dst[0] == 15);
    hipKernelNodeParams nodeParams{32, nullptr, key, 3, args, 0};
    hipGraphNode_t node;
    CHECK(!hipGraphCreate(&graph, 0));
    CHECK(!hipGraphAddKernelNode(&node, graph, nullptr, 0, &nodeParams));
    CHECK(!hipGraphKernelNodeGetParams(node, &nodeParams));
    CHECK(static_cast<View*>(nodeParams.kernelParams[0])->data == dst);
    CHECK(*static_cast<float**>(nodeParams.kernelParams[2]) == b);
    CHECK(!hipGraphInstantiate(&exec, graph));
    b[0] = 23;
    CHECK(!hipGraphLaunch(exec, stream) && !hipStreamSynchronize(stream) && dst[0] == 27);
    // Update the executable from packed host arguments. The registered
    // output must be staged both ways, including its interior pointer.
    float registered[n + 1]{};
    CHECK(!hipHostRegister(registered, sizeof(registered), hipHostRegisterMapped));
    Params input{{registered + 1, n}, a, b, nullptr, 0};
    size_t size = sizeof(input);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &input, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                     HIP_LAUNCH_PARAM_END};
    nodeParams.kernelParams = nullptr;
    nodeParams.extra = extra;
    CHECK(!hipGraphExecKernelNodeSetParams(exec, node, &nodeParams));
    input.view = view;
    CHECK(!hipGraphLaunch(exec, stream) && !hipStreamSynchronize(stream));
    CHECK(registered[0] == 0 && registered[1] == 27 && registered[n] == n + 6);
    CHECK(!hipGraphExecDestroy(exec) && !hipGraphDestroy(graph));
    CHECK(!hipHostUnregister(registered));
    CHECK(!hipStreamDestroy(stream));

    // The same v9 metadata also describes packed driver launches.
    std::ostringstream image;
    image << "AURORA_HIP_9\nadd - 0 0 0 0 0 0 0 0 0 - 1 0 48 0 0 0:16:0,16:8:1,24:8:1,32:8:1,40:8:0 0 - "
          << std::hex << std::setfill('0');
    for (auto w : direct) image << std::setw(8) << w;
    hipModule_t module;
    hipFunction_t fn;
    CHECK(!hipModuleLoadData(&module, image.str().c_str()));
    CHECK(!hipModuleGetFunction(&fn, module, "add"));
    --size;
    CHECK(hipModuleLaunchKernel(fn, 3, 1, 1, 32, 1, 1, 0, nullptr, nullptr, extra) == hipErrorInvalidValue);
    ++size;
    b[0] = 5;
    CHECK(!hipModuleLaunchKernel(fn, 3, 1, 1, 32, 1, 1, 0, nullptr, nullptr, extra));
    CHECK(!hipDeviceSynchronize() && dst[0] == 9);
    CHECK(!hipModuleUnload(module));
    CHECK(!hipFree(dst) && !hipFree(b) && !hipFree(a));
    std::puts("BDA direct, indirect, pointer arrays, graphs and v9 module passed");
}
#endif
