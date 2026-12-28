#include <cstdio>
#include <hip/hip_vmm_arrays.h>
#include <hip/hiprtc.h>
#include <unistd.h>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int sharing(size_t g, hipMemAllocationProp prop) {
    constexpr auto posix = hipMemHandleTypePosixFileDescriptor;
    hipMemGenericAllocationHandle_t a{}, b{};
    int fd = -1;
    CHECK(!hipMemCreate(&a, g, &prop, 0));
    CHECK(hipMemExportToShareableHandle(&fd, a, posix, 0) == hipErrorInvalidValue);
    CHECK(!hipMemRelease(a));
    prop.requestedHandleTypes = posix;
    CHECK(!hipMemCreate(&a, g, &prop, 0));
    CHECK(hipMemExportToShareableHandle(&fd, a, posix, 1) == hipErrorInvalidValue);
    CHECK(hipMemExportToShareableHandle(&fd, a, hipMemHandleTypeWin32, 0) == hipErrorInvalidValue);
    CHECK(!hipMemExportToShareableHandle(&fd, a, posix, 0) && fd >= 0);
    auto osHandle = reinterpret_cast<void*>(uintptr_t(fd));
    CHECK(!hipMemImportFromShareableHandle(&b, osHandle, posix));
    CHECK(!close(fd));
    hipMemAllocationProp info{};
    CHECK(!hipMemGetAllocationPropertiesFromHandle(&info, b));
    CHECK(info.type == prop.type && info.requestedHandleTypes == posix &&
          info.location.type == prop.location.type);
    void *first{}, *second{};
    hipMemAccessDesc rw{prop.location, hipMemAccessFlagsProtReadWrite};
    CHECK(!hipMemAddressReserve(&first, g, 0, nullptr, 0));
    CHECK(!hipMemAddressReserve(&second, g, 0, nullptr, 0));
    CHECK(!hipMemMap(first, g, 0, a, 0));
    CHECK(!hipMemMap(second, g, 0, b, 0));
    hipMemAccessDesc host{{hipMemLocationTypeHost, 0}, hipMemAccessFlagsProtReadWrite};
    CHECK(hipMemSetAccess(first, g, &host, 1) == hipErrorNotSupported);
    CHECK(!hipMemSetAccess(first, g, &rw, 1));
    CHECK(!hipMemSetAccess(second, g, &rw, 1));
    CHECK(!hipMemRelease(a));
    int written = 42, read = 0;
    CHECK(!hipMemcpy(first, &written, sizeof(int), hipMemcpyHostToDevice));
    CHECK(!hipMemcpy(&read, second, sizeof(int), hipMemcpyDeviceToHost) && read == written);
    CHECK(!hipMemUnmap(first, g));
    CHECK(!hipMemAddressFree(first, g));
    CHECK(!hipMemUnmap(second, g));
    CHECK(!hipMemAddressFree(second, g));
    CHECK(!hipMemExportToShareableHandle(&fd, b, posix, 0));
    CHECK(!hipMemRelease(b));
    CHECK(!hipMemImportFromShareableHandle(&a, reinterpret_cast<void*>(uintptr_t(fd)), posix));
    CHECK(!close(fd));
    CHECK(!hipMemRelease(a));
    int pipeFds[2];
    CHECK(!pipe(pipeFds));
    CHECK(hipMemImportFromShareableHandle(&a, reinterpret_cast<void*>(uintptr_t(pipeFds[0])),
                                          posix) == hipErrorInvalidValue);
    CHECK(!close(pipeFds[0]) && !close(pipeFds[1]));
    return 0;
}

static int remap(size_t g, hipMemAllocationProp prop) {
    hipMemGenericAllocationHandle_t a{}, b{};
    hipMemAccessDesc rw{prop.location, hipMemAccessFlagsProtReadWrite};
    CHECK(!hipMemCreate(&a, g, &prop, 0));
    CHECK(!hipMemCreate(&b, g, &prop, 0));
    void* ptr{};
    CHECK(!hipMemAddressReserve(&ptr, g, 0, nullptr, 0));
    int fd;
    CHECK(hipMemGetHandleForAddressRange(&fd, ptr, g, hipMemRangeHandleTypeDmaBufFd, 0) ==
          hipErrorInvalidValue);
    for (auto h : {a, b}) {
        CHECK(!hipMemMap(ptr, g, 0, h, 0));
        CHECK(!hipMemSetAccess(ptr, g, &rw, 1));
        CHECK(!hipMemset(ptr, h == a ? 1 : 2, g));
        CHECK(!hipMemUnmap(ptr, g));
    }
    CHECK(!hipMemAddressFree(ptr, g));
    CHECK(!hipMemAddressReserve(&ptr, g, 0, nullptr, 0));
    for (auto h : {b, a}) {
        CHECK(!hipMemMap(ptr, g, 0, h, 0));
        CHECK(!hipMemSetAccess(ptr, g, &rw, 1));
        unsigned char value{};
        CHECK(!hipMemcpy(&value, ptr, 1, hipMemcpyDeviceToHost));
        CHECK(value == (h == a ? 1 : 2));
        CHECK(!hipMemUnmap(ptr, g));
        CHECK(!hipMemRelease(h));
    }
    CHECK(!hipMemAddressFree(ptr, g));
    return 0;
}

int main() {
    hipDeviceProp_t device{};
    CHECK(!hipGetDeviceProperties(&device, 0));
    std::printf("VMM on %s\n", device.name);
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location = {hipMemLocationTypeDevice, 0};
    size_t g = 0, recommended = 0;
    CHECK(!hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityMinimum));
    CHECK(
        !hipMemGetAllocationGranularity(&recommended, &p, hipMemAllocationGranularityRecommended));
    CHECK(g >= 1024 && recommended >= g);
    CHECK(!sharing(g, p));
    CHECK(!remap(g, p));
    CHECK(hipMemGetAllocationGranularity(nullptr, &p, hipMemAllocationGranularityMinimum) ==
          hipErrorInvalidValue);
    CHECK(hipMemGetAllocationGranularity(&g, nullptr, hipMemAllocationGranularityMinimum) ==
          hipErrorInvalidValue);
    hipMemGenericAllocationHandle_t a{}, b{}, retained{};
    auto bad = p;
    bad.location.id = 1;
    CHECK(hipMemGetAllocationGranularity(&g, &bad, hipMemAllocationGranularityMinimum) ==
          hipErrorInvalidValue);
    CHECK(hipMemCreate(&a, g, &bad, 0) == hipErrorInvalidDevice);
    bad.location = {hipMemLocationTypeInvalid, 0};
    CHECK(hipMemCreate(&a, g, &bad, 0) == hipErrorInvalidValue);
    CHECK(hipMemCreate(nullptr, g, &p, 0) == hipErrorInvalidValue);
    CHECK(hipMemCreate(&a, g - 1, &p, 0) == hipErrorInvalidValue);
    CHECK(hipMemCreate(&a, g, &p, 1) == hipErrorInvalidValue);
    CHECK(hipMemRelease(nullptr) == hipErrorInvalidValue);
    CHECK(!hipMemCreate(&a, g, &p, 0));
    p.type = hipMemAllocationTypeUncached;
    CHECK(!hipMemCreate(&b, g, &p, 0));
    hipMemAllocationProp info{};
    CHECK(!hipMemGetAllocationPropertiesFromHandle(&info, b));
    CHECK(info.type == p.type && info.location.id == 0 && info.location.type == p.location.type);
    CHECK(hipMemGetAllocationPropertiesFromHandle(nullptr, a) == hipErrorInvalidValue);
    void* base{};
    CHECK(hipMemAddressReserve(nullptr, g, 0, nullptr, 0) == hipErrorInvalidValue);
    CHECK(hipMemAddressReserve(&base, g - 1, 0, nullptr, 0) == hipErrorInvalidValue);
    CHECK(hipMemAddressReserve(&base, g, 3, nullptr, 0) == hipErrorInvalidValue);
    CHECK(hipMemAddressReserve(&base, g, 0, nullptr, 1) == hipErrorInvalidValue);
    CHECK(hipMemAddressReserve(&base, g, 0, reinterpret_cast<void*>(UINTPTR_MAX - g + 1), 0) ==
          hipErrorInvalidValue);
    CHECK(!hipMemAddressReserve(&base, 2 * g, 4 * g, nullptr, 0));
    CHECK(uintptr_t(base) % (4 * g) == 0);
    auto* second = static_cast<char*>(base) + g;
    void* raw{};
    size_t bytes{};
    CHECK(!hipMemGetAddressRange(&raw, &bytes, second));
    CHECK(uintptr_t(raw) <= uintptr_t(base) && bytes >= uintptr_t(base) - uintptr_t(raw) + 2 * g);
    hipMemAccessDesc rw{p.location, hipMemAccessFlagsProtReadWrite};
    hipMemAccessDesc ro{p.location, hipMemAccessFlagsProtRead};
    unsigned long long access{};
    CHECK(hipMemSetAccess(base, g, &rw, 1) == hipErrorInvalidValue);
    CHECK(hipMemRetainAllocationHandle(&retained, base) == hipErrorInvalidValue);
    CHECK(hipMemUnmap(base, g) == hipErrorInvalidValue);
    CHECK(hipMemMap(base, g, 0, nullptr, 0) == hipErrorInvalidValue);
    CHECK(hipMemMap(base, g, g, a, 0) == hipErrorInvalidValue);
    CHECK(hipMemMap(base, g, 0, a, 1) == hipErrorInvalidValue);
    CHECK(hipMemMap(second - 1, g, 0, a, 0) == hipErrorInvalidValue);
    CHECK(hipMemMap(base, g - 1, 0, a, 0) == hipErrorInvalidValue);
    CHECK(!hipMemMap(base, g, 0, a, 0));
    CHECK(hipMemMap(base, g, 0, b, 0) == hipErrorInvalidValue);
    CHECK(hipMemAddressFree(base, 2 * g) == hipErrorInvalidValue);
    CHECK(hipMemSetAccess(base, 2 * g, &rw, 1) == hipErrorInvalidValue);
    CHECK(!hipMemGetAccess(&access, &p.location, base) && access == hipMemAccessFlagsProtNone);
    CHECK(hipMemset(base, 1, 1) == hipErrorInvalidValue);
    CHECK(!hipMemMap(second, g, 0, b, 0));
    CHECK(!hipMemRelease(b));
    CHECK(hipMemRelease(b) == hipErrorInvalidValue);
    CHECK(!hipMemRetainAllocationHandle(&retained, second + 3) && retained == b);
    CHECK(hipMemSetAccess(base, g, nullptr, 1) == hipErrorInvalidValue);
    CHECK(hipMemSetAccess(base, g, &rw, 0) == hipErrorInvalidValue);
    auto invalid = rw;
    invalid.location.id = -1;
    CHECK(hipMemSetAccess(base, g, &invalid, 1) == hipErrorInvalidValue);
    invalid = {p.location, static_cast<hipMemAccessFlags>(2)};
    CHECK(hipMemSetAccess(base, g, &invalid, 1) == hipErrorInvalidValue);
    hipMemAccessDesc accessList[] = {rw,
                                     {{hipMemLocationTypeHost, 0}, hipMemAccessFlagsProtReadWrite}};
    CHECK(!hipMemSetAccess(base, 2 * g, accessList, 2));
    CHECK(!hipMemGetAccess(&access, &accessList[1].location, base) &&
          access == hipMemAccessFlagsProtReadWrite);
    *static_cast<unsigned*>(base) = 42;
    unsigned hostValue{};
    CHECK(!hipMemcpy(&hostValue, base, sizeof(hostValue), hipMemcpyDeviceToHost) &&
          hostValue == 42);
    CHECK(!hipMemSetAccess(second, g, &ro, 1));
    CHECK(!hipMemGetAccess(&access, &p.location, second + 5) &&
          access == hipMemAccessFlagsProtRead);
    CHECK(hipMemset(base, 1, 2 * g) == hipErrorInvalidValue);
    CHECK(!hipMemSetAccess(second, g, &rw, 1));

    // A single dispatch walks through two independently mapped handles.
    const char* source = "__global__ void increment(unsigned* x) {"
                         "unsigned i = blockIdx.x * blockDim.x + threadIdx.x; x[i] = x[i] + 7u; }";
    hiprtcProgram program{};
    CHECK(!hiprtcCreateProgram(&program, source, "vmm.hip", 0, nullptr, nullptr));
    CHECK(!hiprtcCompileProgram(program, 0, nullptr));
    size_t codeSize{};
    CHECK(!hiprtcGetCodeSize(program, &codeSize));
    std::vector<char> code(codeSize);
    CHECK(!hiprtcGetCode(program, code.data()));
    CHECK(!hiprtcDestroyProgram(&program));
    hipModule_t module{};
    hipFunction_t increment{};
    CHECK(!hipModuleLoadData(&module, code.data()));
    CHECK(!hipModuleGetFunction(&increment, module, "increment"));
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    const size_t n = g / sizeof(unsigned);
    std::vector<unsigned> src(n), out(2 * n);
    for (size_t i = 0; i < n; ++i)
        src[i] = i * 3;
    CHECK(!hipMemset(base, 0, 2 * g));
    CHECK(!hipMemcpyAsync(base, src.data(), g, hipMemcpyHostToDevice, stream));
    CHECK(!hipMemsetAsync(second, 1, g, stream));
    void* args[] = {&base};
    CHECK(!hipModuleLaunchKernel(increment, 2 * n / 64, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
    CHECK(!hipMemcpyAsync(out.data(), base, 2 * g, hipMemcpyDeviceToHost, stream));
    CHECK(!hipStreamSynchronize(stream));
    for (size_t i = 0; i < n; ++i)
        CHECK(out[i] == src[i] + 7 && out[i + n] == 0x01010108u);
    CHECK(hipMemUnmap(base, g - 1) == hipErrorInvalidValue);
    CHECK(!hipMemUnmap(base, 2 * g));
    CHECK(hipMemUnmap(base, g) == hipErrorInvalidValue);
    CHECK(hipMemGetAccess(&access, &p.location, base) == hipErrorInvalidValue);
    CHECK(hipMemRetainAllocationHandle(&retained, second) == hipErrorInvalidValue);
    CHECK(!hipMemMap(second, g, 0, a, 0));
    CHECK(!hipMemMap(base, g, 0, retained, 0));
    CHECK(!hipMemSetAccess(base, 2 * g, &rw, 1));
    CHECK(!hipMemcpy(out.data(), base, 2 * g, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
        CHECK(out[i + n] == src[i] + 7 && out[i] == 0x01010108u);

    void* alias{};
    CHECK(!hipMemAddressReserve(&alias, g, 2, nullptr, 0));
    CHECK(!hipMemMap(alias, g, 0, a, 0));
    CHECK(!hipMemSetAccess(alias, g, &rw, 1));
    CHECK(!hipMemcpy(out.data(), alias, g, hipMemcpyDeviceToHost));
    CHECK(out[n - 1] == src[n - 1] + 7);
    void* aliasArgs[] = {&alias};
    CHECK(!hipModuleLaunchKernel(increment, n / 64, 1, 1, 64, 1, 1, 0, stream, aliasArgs, nullptr));
    CHECK(!hipMemUnmap(second, g));
    CHECK(!hipMemcpy(out.data(), alias, g, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
        CHECK(out[i] == src[i] + 14);
    CHECK(!hipMemRelease(a));
    CHECK(!hipMemUnmap(alias, g));
    CHECK(!hipMemAddressFree(alias, g));
    CHECK(!hipMemUnmap(base, g));
    CHECK(!hipMemRelease(retained));
    CHECK(hipMemAddressFree(base, g) == hipErrorInvalidValue);
    CHECK(!hipMemAddressFree(base, 2 * g));
    CHECK(hipMemAddressFree(base, 2 * g) == hipErrorInvalidValue);
    CHECK(!hipStreamDestroy(stream));
    CHECK(!hipModuleUnload(module));
    return 0;
}
