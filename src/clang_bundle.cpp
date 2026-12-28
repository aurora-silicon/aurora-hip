// SPDX-License-Identifier: MIT
// Clang's HIP host stubs pass a per-translation-unit image to the loader.
// Only the small indexing tables are allocated here. Shader bytes remain
// in the read-only image, and registration does not initialize Vulkan.
#include "internal.hpp"
#include <atomic>
#include <map>
#include <memory>
#include <string_view>

namespace {
struct Wrapper {
    uint32_t magic, version;
    const uint32_t* data;
    const void* reserved;
};

struct Entry {
    aurora::KernelInfo info{};
    std::vector<aurora::KernelArgSpec> args;
    std::vector<aurora::KernelPtrPatch> patches;
    std::unique_ptr<aurora::KernelRegistration> registration;
};

std::atomic<unsigned> bundles{0};
using Bundle = std::map<std::string_view, Entry>;
} // namespace

bool aurora::hasClangBundles() { return bundles.load() != 0; }

extern "C" void* __hipRegisterFatBinary(const Wrapper* wrapper) {
    if (!wrapper || !wrapper->data || std::memcmp(wrapper->data, "AUR1", 4)) return nullptr;
    auto bundle = std::make_unique<Bundle>();
    const auto count = wrapper->data[1];
    const auto* p = wrapper->data + 2;
    for (uint32_t i = 0; i < count; ++i) {
        // Record format is emitted by native_kernel in hip_clang_spv.py.
        const auto* fields = p;
        p += 14;
        const auto* name = reinterpret_cast<const char*>(p + fields[12] * 3 + fields[13]);
        auto& entry = (*bundle)[name];
        for (uint32_t j = 0; j < fields[12]; ++j, p += 3)
            entry.args.push_back({p[0], p[1], uint8_t(p[2])});
        for (uint32_t j = 0; j < fields[13]; ++j)
            entry.patches.push_back({*p++});
        p += fields[0] / 4;
        entry.info = {p, fields[1] * sizeof(uint32_t), "-", fields[2], bool(fields[3]),
                      bool(fields[4]), fields[5], 0, fields[6], fields[7], 0, 0, name,
                      nullptr, 0, 0, true, bool(fields[8]), fields[9], entry.args.data(),
                      fields[12], entry.patches.data(), fields[13], nullptr,
                      bool(fields[10]), bool(fields[11])};
        p += fields[1];
    }
    ++bundles;
    return bundle.release();
}

extern "C" int __hipRegisterFunction(Bundle* bundle, const void* address, const char* name,
                                      const char*, int, void*, void*, void*, void*, void*) {
    if (!bundle) return hipErrorInvalidImage;
    auto it = bundle->find(name);
    if (it == bundle->end()) return hipErrorInvalidDeviceFunction;
    auto& entry = it->second;
    entry.registration = std::make_unique<aurora::KernelRegistration>(address, entry.info);
    return hipSuccess;
}

extern "C" void __hipUnregisterFatBinary(Bundle* bundle) {
    if (bundle) --bundles;
    delete bundle;
}
