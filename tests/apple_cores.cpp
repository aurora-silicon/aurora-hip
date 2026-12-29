#include "../src/internal.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const char* base = std::getenv("TMPDIR");
        std::string dirBase = (base && base[0]) ? base : "/tmp";
        while (dirBase.size() > 1 && dirBase.back() == '/') dirBase.pop_back();
        std::string tmpl = dirBase + "/aurora-hip-dt-XXXXXX";
        char* dir = ::mkdtemp(tmpl.data());
        CHECK(dir != nullptr);
        path = dir;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    void writeBytes(const std::string& rel, const std::vector<uint8_t>& bytes) const {
        auto full = path / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream out(full, std::ios::binary | std::ios::trunc);
        CHECK(out.is_open());
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        CHECK(out.good());
    }

    void writeString(const std::string& rel, const std::string& s, bool nul = true) const {
        std::vector<uint8_t> bytes(s.begin(), s.end());
        if (nul) bytes.push_back(0);
        writeBytes(rel, bytes);
    }

    void writeBe32(const std::string& rel, const std::vector<uint32_t>& words) const {
        std::vector<uint8_t> bytes;
        bytes.reserve(words.size() * 4);
        for (uint32_t w : words) {
            bytes.push_back(static_cast<uint8_t>((w >> 24) & 0xff));
            bytes.push_back(static_cast<uint8_t>((w >> 16) & 0xff));
            bytes.push_back(static_cast<uint8_t>((w >> 8) & 0xff));
            bytes.push_back(static_cast<uint8_t>(w & 0xff));
        }
        writeBytes(rel, bytes);
    }

    void writeBe64(const std::string& rel, uint64_t val) const {
        writeBe32(rel, {static_cast<uint32_t>(val >> 32), static_cast<uint32_t>(val & 0xffffffff)});
    }
};

void checkRootGpuNodes() {
    // T6041 (M4 Max J616C) places gpu@288000000 directly under DT root.
    // Binned 32-core mask 0xf6fdbf6fdb = 4 x 8 enabled cores (0x3db per 10-bit cluster).
    {
        TempDir dt;
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Per-cluster 4-cell representation of the same 4 x 8 = 32 cores.
    {
        TempDir dt;
        dt.writeBe32("gpu@288000000/apple,core-mask", {0x3db, 0x3db, 0x3db, 0x3db});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Full 40-core M4 Max mask (4 x 10 cores = 0xffffffffff).
    {
        TempDir dt;
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000ffffffffffULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 40);
    }

    // Unprefixed core-mask at root gpu@*.
    {
        TempDir dt;
        dt.writeBe64("gpu@288000000/core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Core mask takes precedence over nominal num-cores on binned parts.
    {
        TempDir dt;
        dt.writeBe32("gpu@288000000/num-cores", {40});
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Big-endian num-cores cell decoding when no core-mask is present.
    {
        TempDir dt;
        dt.writeBe32("gpu@288000000/num-cores", {32});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Trailing slash on root path works cleanly.
    {
        TempDir dt;
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        std::string withSlash = dt.path.string() + "/";
        CHECK(aurora::appleTreeCores(withSlash.c_str()) == 32);
    }
}

void checkSocGpuNodesAndStatus() {
    // Classic /soc/gpu@* with 32-bit binned T6040-style 2x8 mask (16 cores).
    {
        TempDir dt;
        dt.writeBe32("soc/gpu@406400000/apple,core-mask", {0x000f6fdbu});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 16);
    }

    // /soc@*/gpu@* with 80-core multi-cell Ultra mask (8 clusters x 10 cores).
    {
        TempDir dt;
        dt.writeBe32("soc@2300000000/gpu@2302600000/apple,core-mask",
                     {0x3ff, 0x3ff, 0x3ff, 0x3ff, 0x3ff, 0x3ff, 0x3ff, 0x3ff});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 80);
    }

    // /soc/gpu@* with apple,num-cores.
    {
        TempDir dt;
        dt.writeBe32("soc/gpu@206400000/apple,num-cores", {8});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 8);
    }

    // Disabled GPU node is skipped in favor of an enabled node.
    {
        TempDir dt;
        dt.writeString("gpu@288000000/status", "disabled");
        dt.writeBe32("gpu@288000000/apple,num-cores", {40});
        dt.writeString("soc@2300000000/gpu@2302600000/status", "okay");
        dt.writeBe64("soc@2300000000/gpu@2302600000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Status "ok" is also treated as enabled.
    {
        TempDir dt;
        dt.writeString("gpu@288000000/status", "ok");
        dt.writeBe32("gpu@288000000/apple,core-mask", {0x000fffffu});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 20);
    }
}

void checkAliasesAndMalformedInputs() {
    // /aliases/gpu selects the referenced node directly (even on non-soc bus).
    {
        TempDir dt;
        dt.writeString("aliases/gpu", "/arm-io/gpu@288000000");
        dt.writeBe64("arm-io/gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        dt.writeBe32("soc/gpu@406400000/num-cores", {40});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Path traversal or malformed /aliases/gpu values are rejected and fall through to glob.
    for (const char* bad :
         {"/../escape", "/soc/./gpu@0", "//gpu@288000000", "/gpu@288000000/", "gpu@288000000"}) {
        TempDir dt;
        dt.writeString("aliases/gpu", bad);
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Alias pointing to a nonexistent or disabled node falls through to enabled glob nodes.
    {
        TempDir dt;
        dt.writeString("aliases/gpu", "/soc/nonexistent");
        dt.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }
    {
        TempDir dt;
        dt.writeString("aliases/gpu", "/gpu@288000000");
        dt.writeString("gpu@288000000/status", "fail");
        dt.writeBe32("gpu@288000000/apple,num-cores", {40});
        dt.writeBe64("soc/gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }

    // Zero core-mask falls through to valid num-cores; malformed sizes are ignored.
    {
        TempDir dt;
        dt.writeBe32("gpu@288000000/apple,core-mask", {0});
        dt.writeBytes("gpu@288000000/core-mask", {0xff, 0xff, 0xff, 0xff, 0xff}); // 5 bytes
        dt.writeBe32("gpu@288000000/apple,num-cores", {0x80000000u});           // > INT32_MAX
        dt.writeBe32("gpu@288000000/num-cores", {16});
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 16);
    }

    // Exact 32-byte mask (max accepted) succeeds; 33-byte and 36-byte masks are rejected.
    {
        TempDir dt;
        dt.writeBytes("gpu@288000000/apple,core-mask", std::vector<uint8_t>(32, 0x01));
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 32);
    }
    {
        TempDir dt;
        dt.writeBytes("gpu@288000000/apple,core-mask", std::vector<uint8_t>(33, 0xff));
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 0);
    }
    {
        TempDir dt;
        dt.writeBytes("gpu@288000000/apple,core-mask", std::vector<uint8_t>(36, 0xff));
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 0);
    }

    // Empty or nonexistent DT root returns 0.
    {
        TempDir dt;
        CHECK(aurora::appleTreeCores(dt.path.c_str()) == 0);
        CHECK(aurora::appleTreeCores("") == 0);
        CHECK(aurora::appleTreeCores("/nonexistent/aurora-hip-dt-root") == 0);
    }
}

void checkFallbackStringParser() {
    CHECK(aurora::appleGpuCores("Apple A18 Pro (G17P B0)") == 6);
    CHECK(aurora::appleGpuCores("Apple G17P (B0)") == 6);
    CHECK(aurora::appleGpuCores("Apple G17P") == 6);
    CHECK(aurora::appleGpuCores("Apple A18 Pro (G17P)") == 6);

    CHECK(aurora::appleGpuCores("Apple G17G (B0)") == 10);
    CHECK(aurora::appleGpuCores("Apple M5 Pro (G17S B1)") == 20);
    CHECK(aurora::appleGpuCores("Apple G17C (B1)") == 40);
    CHECK(aurora::appleGpuCores("Apple M5 Max (G17C B1)") == 40);
    CHECK(aurora::appleGpuCores("Apple G17D (B1)") == 80);

    CHECK(aurora::appleGpuCores("Apple G16P (A0)") == 6);
    CHECK(aurora::appleGpuCores("Apple G16G (A0)") == 10);
    CHECK(aurora::appleGpuCores("Apple M4 (G16G B0)") == 10);
    CHECK(aurora::appleGpuCores("Apple M4 Pro (G16S B1)") == 20);
    CHECK(aurora::appleGpuCores("Apple M4 Max (G16C B0)") == 40);
    CHECK(aurora::appleGpuCores("Apple G16D") == 64);

    CHECK(aurora::appleGpuCores("Apple M6 (G18G A0)") == 12);
    CHECK(aurora::appleGpuCores("Apple G15P") == 5);
    CHECK(aurora::appleGpuCores("Apple G15S") == 18);
    CHECK(aurora::appleGpuCores("Apple G15D") == 80);
    CHECK(aurora::appleGpuCores("Apple G14P") == 5);
    CHECK(aurora::appleGpuCores("Apple G14D") == 76);
    CHECK(aurora::appleGpuCores("Apple G13P") == 4);
    CHECK(aurora::appleGpuCores("Apple G13G") == 8);

    // Non-token or zero-entry G1 prefix does not block a later valid token.
    CHECK(aurora::appleGpuCores("Model-G1 (G16S B1)") == 20);
    CHECK(aurora::appleGpuCores("Apple G18C (G18G A0)") == 12);

    // Invalid / unrecognized names return 0.
    CHECK(aurora::appleGpuCores(nullptr) == 0);
    CHECK(aurora::appleGpuCores("") == 0);
    CHECK(aurora::appleGpuCores("unknown") == 0);
    CHECK(aurora::appleGpuCores("G1") == 0);
    CHECK(aurora::appleGpuCores("G17") == 0);
    CHECK(aurora::appleGpuCores("Apple G17DX") == 0);
    CHECK(aurora::appleGpuCores("Apple G17PX") == 0);
    CHECK(aurora::appleGpuCores("FooG17C") == 0);
    CHECK(aurora::appleGpuCores("Apple G18C") == 0);
    CHECK(aurora::appleGpuCores("Apple G19G") == 0);
}

void checkPrecedence() {
    constexpr uint32_t kAppleVendor = 0x106b;
    constexpr uint32_t kNvidiaVendor = 0x10de;

    TempDir dtBinned;
    dtBinned.writeBe64("gpu@288000000/apple,core-mask", 0x000000f6fdbf6fdbULL);

    TempDir dtEmpty;

    // 1. Vulkan AMD shader core count always wins.
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 32, 40, "Apple M4 Max (G16C B0)",
                                      dtBinned.path.c_str()) == 32);

    // 2. Vulkan NV shader SM count beats DT and static string fallback.
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 32, "Apple M4 Max (G16C B0)",
                                      dtEmpty.path.c_str()) == 32);
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 28, "Apple M4 Max (G16C B0)",
                                      dtBinned.path.c_str()) == 28);

    // 3. DT core-mask beats full-die string fallback (32-core binned J616C, never 40).
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 0, "Apple M4 Max (G16C B0)",
                                      dtBinned.path.c_str()) == 32);
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 0, "Apple G17P (B0)",
                                      dtBinned.path.c_str()) == 32);

    // 4. Name fallback is used only when Vulkan properties and DT are unavailable.
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 0, "Apple A18 Pro (G17P B0)",
                                      dtEmpty.path.c_str()) == 6);
    CHECK(aurora::resolveComputeUnits(kAppleVendor, 0, 0, "Apple M4 Max (G16C B0)",
                                      dtEmpty.path.c_str()) == 40);

    // 5. Non-Apple vendors never consult Apple DT or name table.
    CHECK(aurora::resolveComputeUnits(kNvidiaVendor, 0, 0, "Apple M4 Max (G16C B0)",
                                      dtBinned.path.c_str()) == 0);
    CHECK(aurora::resolveComputeUnits(kNvidiaVendor, 0, 64, "NVIDIA GPU",
                                      dtBinned.path.c_str()) == 64);
}

} // namespace

int main() {
    checkRootGpuNodes();
    checkSocGpuNodesAndStatus();
    checkAliasesAndMalformedInputs();
    checkFallbackStringParser();
    checkPrecedence();
    std::printf("All Apple GPU core detection tests passed\n");
    return 0;
}
