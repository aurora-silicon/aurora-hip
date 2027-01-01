#include "handles.hpp"
#include "internal.hpp"
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <glob.h>
#include <locale>
#include <iterator>
#include <string>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <pthread.h>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <unistd.h>

// Prefer a CPU-cached local mapping when the same heap serves both processors.
// On discrete GPUs preserve the VRAM (device) and cached GTT (host) preferences.
uint32_t aurora::bufferMemoryType(const VkPhysicalDeviceMemoryProperties& memory, uint32_t allowed,
                                  hipMemoryType type, unsigned allocationFlags) {
    constexpr VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const auto preferred = type == hipMemoryTypeDevice ? local : cached;
    const char* legacy = std::getenv("AURORA_HIP_UMA_UNCACHED");
    const bool preferBoth = !(allocationFlags & (hipHostMallocWriteCombined | hipHostMallocUncached)) &&
                            !(legacy && !std::strcmp(legacy, "1"));
    for (auto extra : {local | cached, preferred, 0u}) {
        if (!preferBoth && extra == (local | cached)) continue;
        const auto wanted = coherent | extra;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((allowed & (1u << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted)
                return i;
    }
    return UINT32_MAX;
}

struct ihipCtx_t {};
static ihipCtx_t primaryContext;
struct ihipStream_t {
    std::vector<uint32_t> mask;
    unsigned flags{};
    int priority{};
    hipSynchronizationPolicy policy = hipSyncPolicyAuto;
    uint64_t tail{};
};
struct ihipEvent_t {
    uint64_t marker{};
    bool timed{}, interprocess{};
    std::shared_ptr<aurora::Timestamp> timestamp;
};
namespace {
thread_local hipError_t last;
hipError_t record(hipError_t status) {
    // A poll that finds work pending has not failed. Keep it out of the last
    // error, where a later launch check would report it.
    if (status != hipSuccess && status != hipErrorNotReady)
        last = status;
    return status;
}

// Runtime logging. A disabled log costs one relaxed load per API call.
std::atomic<bool> logging{};
std::atomic<size_t> logLevel{4}, logMask{SIZE_MAX};
void logCall(const char* name) {
    if (logLevel.load(std::memory_order_relaxed) >= 3 && (logMask.load(std::memory_order_relaxed) & 1))
        std::fprintf(stderr, ":3:aurora-hip: [%d] %s\n", int(getpid()), name);
}

// Coherent storage stays mapped on both processors. Store placement hints
// as changes at CPU page boundaries, with implicit defaults before the
// first boundary. Even a very large untouched allocation needs no entries.
struct Advice {
    int preferred = hipInvalidDeviceId;
    int prefetch = hipInvalidDeviceId;
    unsigned access = 0;
    bool readMostly = false;
    bool operator==(const Advice& other) const {
        return preferred == other.preferred && prefetch == other.prefetch &&
               access == other.access && readMostly == other.readMostly;
    }
};
using Hints = std::map<uintptr_t, Advice>;

struct Allocation {
    uint64_t signalUse{};
    // Created lazily on first compiled graph use. An async free ends the
    // generation as soon as it leaves the public map, before pool reuse.
    std::shared_ptr<void> graphGeneration;
    bool symbol{}; // Owned by a global variable, never by hipFree.
    bool syncMemops{};
    bool uncached{}; // CPU reads bypass the cache. See copyRow.
    bool readOnly{};
    bool unmapOnDestroy{true};
    bool externalOwned{};
    bool isExternalHost{};
    bool isDmaBuf{};
    bool quarantined{};
    uint64_t id{};
    hipMemoryType type{};
    unsigned allocationFlags{};
    hipMemPool_t owner{};
    VkDevice device;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress deviceAddress{};
    uintptr_t key{}; // Public HIP base, independent of the coherent CPU mapping.
    void* data{};
    void* staging{};
    size_t size{};
    uint32_t heap{};
    VkDeviceSize reserved{};
    size_t pitchedWidth{}, pitchedHeight{}; // Requested by hipMallocPitch.
    Hints hints;
    explicit Allocation(VkDevice d) : device(d) {}
    ~Allocation() {
        if (quarantined || aurora::isDeviceFaulted())
            return;
        if (data && unmapOnDestroy)
            vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

struct MemoryPool {
    uint64_t threshold{}, reserved{}, reservedHigh{}, used{}, usedHigh{};
    size_t limit{}, inFlight{};
    hipMemAllocationType kind = hipMemAllocationTypePinned;
    using Blocks = std::multimap<uintptr_t, std::unique_ptr<Allocation>>;
    Blocks idle;

    // Explicit trim takes a floor. In contrast, synchronization and
    // allocation pressure can drop whole blocks below a target.
    void trim(uint64_t minimum) {
        for (auto it = idle.begin(); it != idle.end() && reserved > minimum;) {
            if (reserved - it->second->reserved < minimum) break;
            reserved -= it->second->reserved;
            it = idle.erase(it);
        }
    }
    void releaseTo(uint64_t target, Blocks* discard = nullptr) {
        while (!idle.empty() && reserved > target) {
            auto it = std::prev(idle.end());
            reserved -= it->second->reserved;
            if (discard) discard->insert(idle.extract(it));
            else idle.erase(it);
        }
    }
};

struct Runtime;
struct Graph;

// Host counts and graph counts are independent. The shared payload keeps
// cloned graphs, child nodes and older executable snapshots alive together.
struct UserPayload {
    hipUserObject_t id;
    hipHostFn_t destroy;
    void* ptr;
    uint64_t through{};
    UserPayload* next{};
};
struct UserRefs {
    std::shared_ptr<UserPayload> payload;
    unsigned count{};
};
struct UserEntry {
    std::weak_ptr<UserPayload> weak;
    UserRefs host;
};

// The last snapshot can be released by a DOT writer outside the runtime
// lock. Use a separate, allocation-free handoff to the callback thread.
struct Destructors {
    std::mutex mutex;
    std::condition_variable ready;
    std::thread worker;
    UserPayload* first{};
    UserPayload* last{};
    bool stopping{};
    void enqueue(UserPayload* p) {
        std::lock_guard guard(mutex);
        if (last) last->next = p;
        else first = p;
        last = p;
        ready.notify_one();
    }
    void run(Runtime& r);
    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard guard(mutex);
            stopping = true;
        }
        ready.notify_one();
        worker.join();
    }
};
// A node query exposes graph-owned argument slots. Keep their addresses
// stable across graph clones and edits to unrelated nodes. Dispatch has
// its own packed values and never dereferences these host-facing slots.
struct KernelParams {
    hipKernelNodeParams params{};
    std::string name;
    std::vector<const void*> pointers;
    // One naturally aligned slot per scalar, even when a 64-bit value
    // follows an odd number of push-constant words.
    std::vector<uint64_t> scalars;
    std::vector<void*> args;
    // Keep the original host ABI, including pointers inside by-value records.
    std::vector<unsigned char> packed;
    KernelParams(const aurora::KernelRegistration& entry, dim3 grid, dim3 block, size_t shared,
                 const void* data, const void* const* tracked)
        : name(entry.info.name ? entry.info.name : ""), packed(entry.info.argBytes) {
        const auto& k = entry.info;
        if (k.argBytes) std::memcpy(packed.data(), data, k.argBytes);
        size_t n = 0, patch = 0;
        for (uint32_t i = 0; i < k.argSpecCount; ++i) {
            const auto& spec = k.argSpecs[i];
            args.push_back(packed.data() + spec.offset);
            if (spec.kind) std::memcpy(args.back(), &tracked[n++], sizeof(void*));
            while (patch < k.ptrPatchCount && k.ptrPatches[patch].offset < spec.offset + spec.size)
                std::memcpy(packed.data() + k.ptrPatches[patch++].offset, &tracked[n++], sizeof(void*));
        }
        params = {block, nullptr, const_cast<void*>(entry.address), grid, args.data(), unsigned(shared)};
    }
    KernelParams(const aurora::KernelRegistration& entry, dim3 grid, dim3 block, size_t shared,
                 const std::vector<const void*>& ptrs, const std::vector<uint32_t>& words)
        : name(entry.info.name ? entry.info.name : ""), pointers(ptrs) {
        size_t p = 0, s = 0;
        scalars.reserve(words.size());
        for (auto c = entry.info.layout; *c && *c != '-'; ++c) {
            if (*c == 'p') {
                args.push_back(&pointers[p++]);
            } else {
                uint64_t value = words[s++];
                if (*c == 'q') value |= uint64_t(words[s++]) << 32;
                args.push_back(&scalars.emplace_back(value));
            }
        }
        params = {block, nullptr, const_cast<void*>(entry.address), grid, args.data(), unsigned(shared)};
    }
};
// The node owns its operations. A query exposes that copy.
struct BatchParams {
    hipBatchMemOpNodeParams params;
    std::vector<hipStreamBatchMemOpParams> ops;
    explicit BatchParams(const hipBatchMemOpNodeParams& p) : params(p), ops(p.paramArray, p.paramArray + p.count) {
        params.paramArray = ops.data();
    }
    BatchParams(const BatchParams&) = delete;
};
// Driver nodes return their own descriptor. Its memory types and array
// handles cannot be recovered from the runtime form.
struct DriverCopyParams {
    hipMemcpy3DParms params;
    HIP_MEMCPY3D driver;
};
using NodeParams = std::variant<KernelParams, hipMemcpy3DParms, hipMemsetParams, hipHostNodeParams, BatchParams,
                                DriverCopyParams>;
const hipMemcpy3DParms* copyParams(const NodeParams* p) {
    if (auto* driver = std::get_if<DriverCopyParams>(p)) return &driver->params;
    return std::get_if<hipMemcpy3DParms>(p);
}
struct GraphAllocation {
    hipMemAllocNodeParams params{};
    hipMemAccessDesc access{};
};
struct KernelAttributes {
    hipAccessPolicyWindow window{};
    int cooperative{}, priority{};
};
struct Command {
    std::shared_ptr<const GraphAllocation> allocation;
    void* freeAddress{};
    std::shared_ptr<const KernelAttributes> attributes;
    hipGraphNodeType type;
    using Run = std::function<hipError_t(Runtime&, aurora::CompiledGraph*)>;
    Run run;
    bool gpuOnly{};
    size_t indirectBytes{}, scratchBytes{};
    uint32_t descriptorSets{}, descriptorBuffers{};
    std::shared_ptr<const Graph> child;
    hipEvent_t event{};
    std::shared_ptr<const NodeParams> params;
    // Replacing a node must retire only its own buffer references.
    std::vector<std::pair<uintptr_t, uint64_t>> refs;
    Command(hipGraphNodeType type, Run fn)
        : type(type), run(std::move(fn)) {}
};
struct Graph {
    std::map<hipUserObject_t, UserRefs> users;
    // Commands own their child snapshots. Index the nested resources so
    // their lifetime reaches the last operation of the whole parent launch.
    std::set<UserPayload*> childUsers;
    void includeUsers(const Graph& child) {
        for (const auto& entry : child.users) childUsers.insert(entry.second.payload.get());
        childUsers.insert(child.childUsers.begin(), child.childUsers.end());
    }
    std::vector<Command> commands;
    // Node indices stay stable across dependency edits. Only a backward
    // edge needs a separate execution order. Further appends always follow
    // the sorted prefix because their dependencies already exist.
    std::vector<size_t> order;
    std::vector<std::pair<size_t, size_t>> edges;
    std::vector<size_t> roots;
    std::map<uintptr_t, uint64_t> allocations;
    std::set<hipEvent_t> events;
    void remember(Command& cmd, const Allocation* a) {
        cmd.refs.emplace_back(a->key, a->id);
        allocations.emplace(a->key, a->id);
    }
};

// Clones share immutable commands but have distinct opaque node IDs.
// Executables outlive the graph and keep their own enable state.
struct GraphView {
    std::shared_ptr<Graph> data;
    std::vector<hipGraphNode_t> inherited;
    hipGraph_t parent;
    std::vector<hipGraphNode_t> nodes;
    // Embedded handles are created on demand. Clones get their own
    // handles even when the underlying command snapshots are shared.
    hipGraph_t owner{};
    hipGraphNode_t ownerNode{};
    std::map<hipGraphNode_t, hipGraph_t> embedded;
    explicit GraphView(std::shared_ptr<Graph> g, hipGraph_t origin = nullptr,
                       std::vector<hipGraphNode_t> ids = {})
        : data(std::move(g)), inherited(std::move(ids)), parent(origin), nodes(data->commands.size()) {
        for (auto& n : nodes) n = aurora::newHandle<hipGraphNode_t>();
    }
    static size_t lookup(const std::vector<hipGraphNode_t>& nodes, hipGraphNode_t node) {
        auto it = std::lower_bound(nodes.begin(), nodes.end(), node, std::less<hipGraphNode_t>{});
        return it != nodes.end() && *it == node ? size_t(it - nodes.begin()) : SIZE_MAX;
    }
    size_t index(hipGraphNode_t node) const { return lookup(nodes, node); }
};
struct Executable {
    std::shared_ptr<const Graph> data;
    hipGraph_t source;
    std::vector<hipGraphNode_t> nodes;
    std::vector<unsigned char> disabled;
    unsigned long long flags;
    struct Replay {
        std::shared_ptr<aurora::CompiledGraph> recording;
        std::vector<std::weak_ptr<void>> generations;
        VkDeviceAddress scratchAddr{};
        size_t scratchCapacity{};
        bool fallback{};
    } replay;
};

// Linux DT cells are big endian. A mask can span several cells on Ultra.
// Probe once at device initialization, never on the property-query hot path.
bool dtNodeEnabled(const std::string& path) {
    const std::string statusPath = path + "/status";
    struct stat st{};
    if (::stat(statusPath.c_str(), &st) != 0) return errno == ENOENT;
    std::ifstream file(statusPath, std::ios::binary);
    if (!file) return false;
    char buf[33];
    file.read(buf, sizeof(buf));
    auto n = file.gcount();
    if (!file.eof() || file.bad()) return false;
    while (n > 0 && buf[n - 1] == '\0') --n;
    const std::string status(buf, static_cast<size_t>(n));
    return status == "okay" || status == "ok";
}

bool validDtAliasPath(const std::string& alias) {
    if (alias.size() < 2 || alias[0] != '/' || alias.back() == '/' ||
        alias.find('\0') != std::string::npos)
        return false;
    size_t pos = 1;
    while (pos < alias.size()) {
        size_t slash = alias.find('/', pos);
        size_t end = (slash == std::string::npos) ? alias.size() : slash;
        size_t len = end - pos;
        if (len == 0) return false;
        if ((len == 1 && alias[pos] == '.') ||
            (len == 2 && alias[pos] == '.' && alias[pos + 1] == '.'))
            return false;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

std::string escapeGlobPrefix(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '*' || c == '?' || c == '[' || c == ']') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string dtAliasGpuPath(const std::string& prefix) {
    std::ifstream file(prefix + "/aliases/gpu", std::ios::binary);
    if (!file) return {};
    char buf[257];
    file.read(buf, sizeof(buf));
    auto n = file.gcount();
    if (!file.eof() || file.bad() || n <= 0) return {};
    while (n > 0 && buf[n - 1] == '\0') --n;
    std::string alias(buf, static_cast<size_t>(n));
    if (!validDtAliasPath(alias)) return {};
    return prefix + alias;
}

unsigned probeGpuNode(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    if (!dtNodeEnabled(path)) return 0;
    // Prefer core-mask properties over num-cores so binned GPUs report active cores.
    for (auto name : {"/apple,core-mask", "/core-mask", "/apple,num-cores", "/num-cores"}) {
        std::ifstream file(path + name, std::ios::binary);
        if (!file) continue;
        unsigned char data[33];
        file.read(reinterpret_cast<char*>(data), sizeof(data));
        auto n = file.gcount();
        if (!file.eof() || file.bad() || !n || n % 4) continue;
        if (std::strstr(name, "mask")) {
            unsigned value = 0;
            for (std::streamsize j = 0; j < n; ++j) value += __builtin_popcount(data[j]);
            if (value) return value;
        } else if (n == 4) {
            uint32_t value = 0;
            for (std::streamsize j = 0; j < n; ++j) value = (value << 8) | data[j];
            if (value && value <= INT32_MAX) return value;
        }
    }
    return 0;
}

unsigned probeDtRoot(const char* root) {
    if (!root || !root[0]) return 0;
    std::string base(root);
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    const std::string prefix = (base == "/") ? "" : base;

    if (auto alias = dtAliasGpuPath(prefix); !alias.empty()) {
        if (unsigned count = probeGpuNode(alias)) return count;
    }

    // T6040/T6041 place gpu@* directly at DT root; other Apple SoCs use soc*/gpu@*.
    const std::string globPrefix = escapeGlobPrefix(prefix);
    for (auto suffix : {"/gpu@*", "/soc*/gpu@*"}) {
        glob_t nodes{};
        unsigned count = 0;
        const std::string pattern = globPrefix + suffix;
        if (!glob(pattern.c_str(), 0, nullptr, &nodes)) {
            for (size_t i = 0; i < nodes.gl_pathc && !count; ++i)
                count = probeGpuNode(nodes.gl_pathv[i]);
        }
        globfree(&nodes);
        if (count) return count;
    }
    return 0;
}

struct Runtime {
    std::mutex mutex;
    unsigned bufferWorkers{};
    std::condition_variable buffersIdle;
    VkInstance instance{};
    VkDevice device{};
    VkQueue queue{};
    bool nativeHip{}, wave32{}, wmma{};
    uint32_t wmmaShapes{}; // Native bundle subgroup bits 16..26, see hip_spv_wmma.py.
    uint32_t family{}, timestampBits{}, subgroupSize{}, subgroupOps{}, coopMatrixMask{};
    size_t totalGlobalMem{}, defaultSlab{};
    size_t stackSlabCap() const {
        const auto target = limits.scratch ? limits.scratch : defaultSlab;
        return std::min({target, aurora::maxStackSlab, totalGlobalMem / 2,
                         maxBufferSize ? size_t(maxBufferSize) : SIZE_MAX});
    }
    VkPhysicalDevice physical{};
    hipUUID uuid{};
    uint32_t coherentHeaps{};
    std::atomic<bool> primaryActive{};
    unsigned flags{}, primaryRefs{};
    std::map<hipCtx_t, unsigned> contextFlags;
    // Stack size is per lane. A nonzero scratch limit overrides the default
    // slab budget in bytes. Heap and FIFO limits remain query hints.
    struct Limits {
        size_t stack = 65536, heap = 8 << 20, fifo = 1 << 20, scratch = 0;
    } limits;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceShaderCoreProperties2AMD cores{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
    unsigned gfx{}, coreMHz{}, memoryMHz{}, busWidth{};
    unsigned detectedUnits{};
    unsigned computeUnits() const {
        if (const char* env = std::getenv("AURORA_HIP_CU_COUNT")) {
            const char* end = env + std::strlen(env);
            int units{};
            auto parsed = std::from_chars(env, end, units);
            if (parsed.ec == std::errc{} && parsed.ptr == end && units > 0) return units;
        }
        return std::max(1u, detectedUnits);
    }
    // On AMD Linux, KFD publishes the ISA version and memory clock outside
    // Vulkan. Match by PCI address, never by the order of the two enumerations.
    void readTopology() {
        if (props.vendorID != 0x1002) return;
        for (unsigned i = 0; ; ++i) {
            auto node = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(i);
            std::ifstream input(node + "/properties");
            if (!input) break;
            unsigned domain = UINT32_MAX, location = UINT32_MAX, target = 0, mhz = 0;
            std::string key;
            uint64_t value;
            while (input >> key >> value) {
                if (key == "domain") domain = value;
                if (key == "location_id") location = value;
                if (key == "gfx_target_version") target = value;
                if (key == "max_engine_clk_fcompute") mhz = value;
            }
            if (!target || domain != pci.pciDomain ||
                location != ((pci.pciBus << 8) | (pci.pciDevice << 3) | pci.pciFunction)) continue;
            gfx = target;
            coreMHz = mhz;
            std::ifstream bank(node + "/mem_banks/0/properties");
            while (bank >> key >> value) {
                if (key == "width") busWidth = value;
                if (key == "mem_clk_max") memoryMHz = value;
            }
            break;
        }
    }
    bool hasBudget{}, hasBda{}, hasVmm{}, hasStorage8{}, hasScalarLayout{};
    AuroraExternalInteropCaps externalCaps{};
    bool dmaBufImportable{}, dmaBufExportable{}, dmaBufDedicatedOnly{};
    VkDeviceSize maxBufferSize{};
    PFN_vkGetBufferDeviceAddress getAddress{};
    bool hasHalf{}, hasDouble{}, bufferAtomics64{}, sharedAtomics64{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::map<uintptr_t, std::unique_ptr<Allocation>> allocations;
    // Transfer the map node itself so a valid free and its eventual
    // retirement cannot fail due to a host allocation. Pending keys are
    // queue serials. Idle pool blocks are keyed by requested byte count.
    static_assert(sizeof(uintptr_t) == sizeof(uint64_t));
    std::multimap<uintptr_t, std::unique_ptr<Allocation>> pending;
    std::map<hipMemPool_t, MemoryPool> pools;
    hipMemPool_t defaultPool{}, currentPool{};
    hipMemPool_t defaultManagedPool{}, currentManagedPool{}; // Created on first query.
    MemoryPool* lookupPool(hipMemPool_t handle) {
        auto it = pools.find(handle);
        return it == pools.end() ? nullptr : &it->second;
    }
    std::map<hipStream_t, std::unique_ptr<ihipStream_t>> streams;
    std::map<hipEvent_t, std::unique_ptr<ihipEvent_t>> events;
    // Device globals by host shadow address, managed globals by name.
    std::map<const void*, void*> symbols;
    std::map<std::string, void*> managedSymbols;
    void* nullStorage{}; // Bound for permitted null kernel arguments.
    aurora::ArgumentRing sharedScratch{}; // Per-workgroup BDA spills and device call stacks.
    size_t hwSharedLimit{};
    size_t sharedLimit(bool kernelSpills = false) const {
        constexpr size_t kMinBdaSharedMem = 65536;
        return (hasBda && (nativeHip || kernelSpills))
            ? std::max<size_t>(hwSharedLimit, kMinBdaSharedMem) : hwSharedLimit;
    }
    hipError_t ensureSharedScratch(size_t needed, VkDeviceAddress& out) {
        if (sharedScratch.capacity >= needed) {
            out = sharedScratch.address;
            return hipSuccess;
        }
        const size_t prev = sharedScratch.capacity;
        if (prev) {
            if (auto rc = aurora::synchronize(device)) return rc;
            sharedScratch = {};
        }
        size_t target = std::max<size_t>(needed, std::max<size_t>(1024 * 1024, prev * 2));
        if (target > stackSlabCap()) target = needed;
        bool limited = false;
        if (auto rc = createBuffer(nullptr, target, hipMemoryTypeDevice, 0, nullptr, limited, false, &sharedScratch))
            return rc;
        out = sharedScratch.address;
        return hipSuccess;
    }
    // Addresses invalidated by reset have lost their device context.
    std::set<uintptr_t> resetAddresses;
    uint64_t nextAllocation{};
    uint64_t nextSyntheticKey = 0x100000000000ull;
    Destructors destructors;
    std::map<hipUserObject_t, UserEntry> users;
    std::map<hipGraph_t, GraphView> graphs;
    std::map<hipGraphExec_t, Executable> executables;
    struct GraphBlock {
        std::weak_ptr<const GraphAllocation> owner;
        bool live;
    };
    std::map<uintptr_t, GraphBlock> graphMemory;
    uint64_t graphStats[4]{};

    hipError_t graphLifetime(void* address, bool allocate, bool autoFree = false) {
        auto key = reinterpret_cast<uintptr_t>(address);
        auto it = graphMemory.find(key);
        if (it == graphMemory.end()) return hipErrorInvalidValue;
        if (it->second.live == allocate)
            return allocate && autoFree ? hipSuccess : hipErrorInvalidValue;
        it->second.live = allocate;
        const auto bytes = allocations.at(key)->size;
        for (auto index : {hipGraphMemAttrUsedMemCurrent, hipGraphMemAttrReservedMemCurrent}) {
            if (allocate) graphStats[index] += bytes;
            else graphStats[index] -= bytes;
            graphStats[index + 1] = std::max(graphStats[index], graphStats[index + 1]);
        }
        return hipSuccess;
    }

    // Move the backing storage to the normal fence retirement queue only
    // after the last graph snapshot and the last live allocation are gone.
    void retireGraphMemory() {
        for (auto it = graphMemory.begin(); it != graphMemory.end();) {
            if (it->second.live || !it->second.owner.expired()) {
                ++it;
                continue;
            }
            auto node = allocations.extract(it->first);
            node.mapped()->graphGeneration.reset();
            node.key() = aurora::submitted();
            pending.insert(std::move(node));
            it = graphMemory.erase(it);
        }
    }
    void retireGraph(hipGraph_t graph) {
        auto it = graphs.find(graph);
        for (auto [node, child] : it->second.embedded) retireGraph(child);
        graphs.erase(it);
    }
    void retireChild(GraphView& view, hipGraphNode_t node) {
        auto it = view.embedded.find(node);
        if (it == view.embedded.end()) return;
        retireGraph(it->second);
        view.embedded.erase(it);
    }
    // Map values have stable addresses. A capture into an existing graph
    // retains its original view until the capture commits or rolls back.
    using Frontier = std::vector<hipGraphNode_t>;
    struct Capture {
        GraphView* view{};
        std::unique_ptr<GraphView> previous;
        hipStream_t origin{};
        hipStreamCaptureMode mode{};
        std::thread::id owner;
        unsigned long long id{};
        bool invalidated{};
        std::map<hipStream_t, Frontier> streams;
        std::map<hipEvent_t, Frontier> events;
        bool applies() const {
            return mode == hipStreamCaptureModeGlobal ||
                   (mode == hipStreamCaptureModeThreadLocal && owner == std::this_thread::get_id());
        }
        hipError_t invalidate(hipError_t error = hipErrorStreamCaptureUnsupported) {
            invalidated = true;
            return error;
        }
    };
    std::map<hipGraph_t, Capture> captures;
    unsigned long long captureId{};
    auto findCapture(hipStream_t stream) {
        return std::find_if(captures.begin(), captures.end(), [&](auto& item) {
            const auto& c = item.second;
            return c.streams.count(stream) &&
                   (stream != hipStreamPerThread || c.owner == std::this_thread::get_id());
        });
    }
    // The calling thread can opt out of other threads' captures or of the
    // whole check. Its own strict captures still apply in ThreadLocal mode.
    static inline thread_local hipStreamCaptureMode threadMode = hipStreamCaptureModeGlobal;
    hipError_t checkUnsafe() {
        if (threadMode == hipStreamCaptureModeRelaxed) return hipSuccess;
        for (auto& item : captures) {
            auto& c = item.second;
            if (threadMode == hipStreamCaptureModeThreadLocal && c.owner != std::this_thread::get_id()) continue;
            if (c.applies()) return c.invalidate();
        }
        return hipSuccess;
    }
    // Find a recording that the legacy stream would implicitly wait on.
    std::map<hipGraph_t, Capture>::iterator implicitCapture() {
        return std::find_if(captures.begin(), captures.end(), [&](auto& item) {
            for (auto& branch : item.second.streams)
                if (!(streamInfo(branch.first).flags & hipStreamNonBlocking)) return true;
            return false;
        });
    }
    hipError_t checkImplicit() {
        auto it = implicitCapture();
        return it == captures.end() ? hipSuccess
                                    : it->second.invalidate(hipErrorStreamCaptureImplicit);
    }
    hipError_t checkUncaptured(hipStream_t stream) {
        if (legacy(stream)) return checkImplicit();
        auto it = findCapture(stream);
        return it == captures.end() ? hipSuccess : it->second.invalidate();
    }
    Capture* capturingView(const GraphView& view) {
        for (auto& item : captures)
            if (item.second.view == &view) return &item.second;
        return nullptr;
    }
    // Only the current locked operation may append commands. Select its
    // stream's dependency list without affecting independent captures.
    Capture* recording{};
    Frontier* parents{};
    GraphView* capture{};
    void publishCapture() {
        auto& frontier = *parents;
        auto& nodes = capture->nodes;
        auto& data = *capture->data;
        while (nodes.size() < data.commands.size()) {
            size_t next = nodes.size();
            if (frontier.empty()) data.roots.push_back(next);
            // Ordinary stream capture is a chain. Only explicitly changed
            // dependencies need a lookup in the handle table.
            for (auto parent : frontier) {
                size_t from = next && nodes.back() == parent ? next - 1 : capture->index(parent);
                data.edges.emplace_back(from, next);
            }
            auto node = aurora::newHandle<hipGraphNode_t>();
            nodes.push_back(node);
            frontier.assign(1, node);
        }
    }
    hipError_t checkCapture(hipStream_t stream) {
        if (captures.empty()) return hipSuccess;
        if (legacy(stream)) return checkImplicit();
        auto it = findCapture(stream);
        if (it == captures.end()) return hipSuccess;
        recording = &it->second;
        if (recording->invalidated) return hipErrorStreamCaptureInvalidated;
        capture = recording->view;
        parents = &recording->streams.at(stream);
        // A clone, child graph or instantiated prefix must remain immutable.
        if (!capture->data.unique())
            capture->data = std::make_shared<Graph>(*capture->data);
        return hipSuccess;
    }
    uint64_t defaultTail{}, blockingTail{};
    ihipStream_t defaultStream; // Attributes only. Its tails live above.
    ihipStream_t& attributes(hipStream_t stream) { return legacy(stream) ? defaultStream : streamInfo(stream); }
    static bool legacy(hipStream_t stream) { return !stream || stream == hipStreamLegacy; }
    ihipStream_t& streamInfo(hipStream_t stream) const {
        if (stream == hipStreamPerThread) {
            static thread_local ihipStream_t perThread;
            return perThread;
        }
        return *streams.at(stream);
    }
    uint64_t tail(hipStream_t stream) const {
        if (legacy(stream))
            return blockingTail;
        auto& info = streamInfo(stream);
        return info.flags & hipStreamNonBlocking ? info.tail : std::max(info.tail, defaultTail);
    }
    // Pending legacy work delays the next command of a blocking stream. It is
    // not yet work in that stream, so queries ignore it.
    uint64_t ownTail(hipStream_t stream) const {
        return legacy(stream) ? tail(stream) : streamInfo(stream).tail;
    }
    void depend(hipStream_t stream, uint64_t serial) {
        auto& current = legacy(stream) ? defaultTail : streamInfo(stream).tail;
        current = std::max(current, serial);
        if (legacy(stream) || !(streamInfo(stream).flags & hipStreamNonBlocking))
            blockingTail = std::max(blockingTail, serial);
    }
    void mark(hipStream_t stream) { depend(stream, aurora::submitted()); }
    bool valid(hipStream_t stream) const { return legacy(stream) || stream == hipStreamPerThread || streams.count(stream); }
    hipError_t status;

    Runtime() {
        try {
            status = init();
        } catch (const std::bad_alloc&) {
            status = hipErrorOutOfMemory;
        }
    }
    ~Runtime() {
        {
            std::unique_lock guard(mutex);
            buffersIdle.wait(guard, [&] { return !bufferWorkers; });
        }
        if (destructors.worker.joinable()) {
            {
                std::lock_guard guard(mutex);
                captures.clear();
                graphs.clear();
                executables.clear();
                users.clear();
            }
            destructors.stop();
        }
        if (device) {
            executables.clear();
            aurora::clearPipelines(device);
            if (!aurora::isDeviceFaulted()) {
                sharedScratch = {};
                events.clear();
                pending.clear();
                pools.clear();
                allocations.clear();
                vkDestroyDevice(device, nullptr);
            } else {
                // Quarantine device handles on a faulted device to prevent hang/double-free.
                for (auto& entry : allocations) entry.second->quarantined = true;
                for (auto& entry : pending) entry.second->quarantined = true;
                for (auto& p : pools)
                    for (auto& b : p.second.idle) b.second->quarantined = true;
                sharedScratch = {};
                events.clear();
                pending.clear();
                pools.clear();
                allocations.clear();
            }
        }
        if (!aurora::isDeviceFaulted())
            vkDestroyInstance(instance, nullptr);
    }

    hipError_t init() {
        currentPool = defaultPool = aurora::newHandle<hipMemPool_t>();
        pools.try_emplace(defaultPool);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Aurora HIP";
        uint32_t version = VK_API_VERSION_1_1;
        if (vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_1)
            return hipErrorInitializationError;
        app.apiVersion = std::min(version, VK_API_VERSION_1_3);
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        if (vkCreateInstance(&ci, nullptr, &instance))
            return hipErrorInitializationError;
        uint32_t n = 0;
        if (vkEnumeratePhysicalDevices(instance, &n, nullptr) || !n)
            return hipErrorNoDevice;
        std::vector<VkPhysicalDevice> devices(n);
        if (vkEnumeratePhysicalDevices(instance, &n, devices.data()))
            return hipErrorInitializationError;
        for (auto gpu : devices) {
            vkGetPhysicalDeviceProperties(gpu, &props);
            if (props.apiVersion < VK_API_VERSION_1_1)
                continue;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
            for (family = 0; family < n; ++family) {
                if (!(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
                    continue;
                float priority = 1;
                VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                qc.queueFamilyIndex = family;
                qc.queueCount = 1;
                qc.pQueuePriorities = &priority;
                VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                dc.queueCreateInfoCount = 1;
                dc.pQueueCreateInfos = &qc;
                // Storage is core in Vulkan 1.1. FP16 arithmetic is core
                // in 1.2 and can be advertised as a 1.1 extension.
                constexpr const char* extension = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
                const bool core =
                    app.apiVersion >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2;
                bool advertised = core, hasPci = false, hasCores = false, hasSMs = false;
                const bool core13 = std::min(app.apiVersion, props.apiVersion) >= VK_API_VERSION_1_3;
                bool bdaAvailable = core, storage8Available = core, scalarAvailable = core;
                bool maintenance4Available = core13;
                bool sizeControl = core13;
                bool hasCoopExt = false;
                bool hasCoop2Ext = false;
                bool hasBfloatExt = false, hasFloat8Ext = false;
                constexpr const char* float8Name = "VK_EXT_shader_float8";
                bool hasVmmExt = core, hasAtomic64 = core;
                bool hasExtMemFd = false, hasExtMemDmaBuf = false, hasQueueFamilyForeign = false;
                bool hasExtSemFd = false, hasExtMemHost = false;
                bool hasPageableExt = false, hasMemoryPriorityExt = false;
                uint32_t extensions = 0;
                if (!vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensions, nullptr)) {
                    std::vector<VkExtensionProperties> list(extensions);
                    if (!vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensions,
                                                              list.data()))
                        for (const auto& ext : list) {
                            bdaAvailable |= !std::strcmp(ext.extensionName, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
                            storage8Available |= !std::strcmp(ext.extensionName, VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
                            scalarAvailable |= !std::strcmp(ext.extensionName, VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
                            sizeControl |= !std::strcmp(ext.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
                            maintenance4Available |= !std::strcmp(ext.extensionName, VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
                            hasPci |= std::strcmp(ext.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
                            hasCores |= std::strcmp(ext.extensionName, VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME) == 0;
                            hasSMs |= std::strcmp(ext.extensionName, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME) == 0;
                            advertised |= std::strcmp(ext.extensionName, extension) == 0;
                            hasBudget |= std::strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                            hasCoopExt |= std::strcmp(ext.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
                            hasCoop2Ext |= std::strcmp(ext.extensionName, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME) == 0;
                            hasFloat8Ext |= !std::strcmp(ext.extensionName, float8Name);
                            hasBfloatExt |= std::strcmp(ext.extensionName, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME) == 0;
                            hasAtomic64 |= std::strcmp(ext.extensionName, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0;
                            hasVmmExt |= std::strcmp(ext.extensionName, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) == 0;
                            hasExtMemFd |= std::strcmp(ext.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0;
                            hasExtMemDmaBuf |= std::strcmp(ext.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0;
                            hasQueueFamilyForeign |= std::strcmp(ext.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0;
                            hasExtSemFd |= std::strcmp(ext.extensionName, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0;
                            hasExtMemHost |= std::strcmp(ext.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0;
                            hasPageableExt |= std::strcmp(ext.extensionName, VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME) == 0;
                            hasMemoryPriorityExt |= std::strcmp(ext.extensionName, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) == 0;
                        }
                }
                const char* enabled[24]{};
                dc.ppEnabledExtensionNames = enabled;
                auto addExtension = [&](const char* name) {
                    if (dc.enabledExtensionCount < 24)
                        enabled[dc.enabledExtensionCount++] = name;
                };
                hasBudget &= !std::getenv("AURORA_HIP_DISABLE_MEMORY_BUDGET");
                if (hasBudget) addExtension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                VkBaseOutStructure* nextTail = nullptr;
                auto appendFeature = [&](void* feat) {
                    auto* node = static_cast<VkBaseOutStructure*>(feat);
                    node->pNext = nullptr;
                    if (!nextTail) dc.pNext = node;
                    else nextTail->pNext = node;
                    nextTail = node;
                };
                // Int64 arithmetic is a prerequisite for both atomic address
                // spaces. Neither it nor FP64 is required for device creation.
                VkPhysicalDeviceShaderAtomicInt64Features atomics{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
                VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                VkPhysicalDeviceBufferDeviceAddressFeatures bda{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
                VkPhysicalDeviceScalarBlockLayoutFeatures scalar{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
                VkPhysicalDevice8BitStorageFeatures storage8{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
                if (hasAtomic64) supported.pNext = &atomics;
                if (bdaAvailable) {
                    bda.pNext = supported.pNext;
                    supported.pNext = &bda;
                }
                if (scalarAvailable) {
                    scalar.pNext = supported.pNext;
                    supported.pNext = &scalar;
                }
                if (storage8Available) {
                    storage8.pNext = supported.pNext;
                    supported.pNext = &storage8;
                }
                nativeHip = aurora::hasClangBundles();
                VkPhysicalDeviceSubgroupSizeControlFeatures sizes{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
                if (nativeHip && sizeControl) {
                    sizes.pNext = supported.pNext;
                    supported.pNext = &sizes;
                }
                vkGetPhysicalDeviceFeatures2(gpu, &supported);
                if (nativeHip) {
                    VkPhysicalDeviceSubgroupSizeControlProperties limits{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
                    VkPhysicalDeviceSubgroupProperties group{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    props2.pNext = &group;
                    if (sizeControl) group.pNext = &limits;
                    vkGetPhysicalDeviceProperties2(gpu, &props2);
                    if (group.subgroupSize != 32) {
                        if (!sizes.subgroupSizeControl || limits.minSubgroupSize > 32 ||
                            limits.maxSubgroupSize < 32 ||
                            !(limits.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
                            return hipErrorNotSupported;
                        wave32 = true;
                        sizes.computeFullSubgroups = VK_FALSE;
                        appendFeature(&sizes);
                        if (!core13) enabled[dc.enabledExtensionCount++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
                    }
                }
                VkPhysicalDeviceFeatures base{};
                base.shaderFloat64 = supported.features.shaderFloat64;
                base.shaderInt64 = supported.features.shaderInt64;
                base.shaderInt16 = supported.features.shaderInt16;
                dc.pEnabledFeatures = &base;
                hasDouble = base.shaderFloat64;
                const bool enableBda = !std::getenv("AURORA_HIP_DISABLE_BDA");
                hasBda = enableBda && bda.bufferDeviceAddress;
                hasScalarLayout = enableBda && scalar.scalarBlockLayout;
                if (hasBda) {
                    bda.bufferDeviceAddressCaptureReplay = bda.bufferDeviceAddressMultiDevice = VK_FALSE;
                    appendFeature(&bda);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
                }
                if (hasScalarLayout) {
                    appendFeature(&scalar);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME;
                }
                bufferAtomics64 = base.shaderInt64 && atomics.shaderBufferInt64Atomics;
                sharedAtomics64 = base.shaderInt64 && atomics.shaderSharedInt64Atomics;
                if (bufferAtomics64 || sharedAtomics64) {
                    appendFeature(&atomics);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME;
                }
                VkPhysicalDeviceShaderFloat16Int8Features arithmetic{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
                VkPhysicalDevice16BitStorageFeatures storage{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
                bool int8Arithmetic = false;
                if (advertised || hasBda) {
                    VkPhysicalDeviceFeatures2 features{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    features.pNext = &storage;
                    if (advertised) storage.pNext = &arithmetic;
                    vkGetPhysicalDeviceFeatures2(gpu, &features);
                    int8Arithmetic = arithmetic.shaderInt8;
                    hasHalf = storage.storageBuffer16BitAccess && arithmetic.shaderFloat16 &&
                              !std::getenv("AURORA_HIP_DISABLE_FP16");
                    if (hasHalf || (hasBda && storage.storageBuffer16BitAccess)) {
                        storage.uniformAndStorageBuffer16BitAccess = storage.storageInputOutput16 =
                            storage.storagePushConstant16 = VK_FALSE;
                        appendFeature(&storage);
                    }
                }
                // Query optional VK_KHR_cooperative_matrix shapes for hipBLAS GEMM.
                VkPhysicalDeviceVulkanMemoryModelFeatures vmm{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
                VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
                VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
                VkPhysicalDeviceCooperativeMatrix2FeaturesNV tensor{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
#ifdef VK_EXT_shader_float8
                VkPhysicalDeviceShaderFloat8FeaturesEXT float8{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
#else
                // Match the EXT ABI even on SDKs with only the NV component aliases.
                struct {
                    VkStructureType sType;
                    void* pNext;
                    VkBool32 shaderFloat8, shaderFloat8CooperativeMatrix;
                } float8{static_cast<VkStructureType>(1000567000)};
#endif
                uint32_t detectedCoopMask = 0;
                bool enableVmm = false;
                if (hasVmmExt) {
                    VkPhysicalDeviceFeatures2 vmmFeat{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    vmmFeat.pNext = &vmm;
                    vkGetPhysicalDeviceFeatures2(gpu, &vmmFeat);
                }
                if (hasCoopExt && hasVmmExt && !std::getenv("AURORA_HIP_DISABLE_COOPMAT")) {
                    auto getCoopProps =
                        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                            vkGetInstanceProcAddr(instance,
                                                  "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
                    VkPhysicalDeviceFeatures2 features{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    features.pNext = &coopFeat;
                    // Tensor shaders use SPIR-V 1.6 and the fixed subgroup shapes
                    // below. Flexible dimensions and workgroup scope are independent.
                    if (hasCoop2Ext && app.apiVersion >= VK_API_VERSION_1_3 &&
                        props.apiVersion >= VK_API_VERSION_1_3 &&
                        !std::getenv("AURORA_HIP_DISABLE_COOPMAT2"))
                        coopFeat.pNext = &tensor;
                    if (hasHalf && hasBfloatExt) {
                        bfloat.pNext = coopFeat.pNext;
                        coopFeat.pNext = &bfloat;
                    }
                    if (hasFloat8Ext && !std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT")) {
                        float8.pNext = coopFeat.pNext;
                        coopFeat.pNext = &float8;
                    }
                    vkGetPhysicalDeviceFeatures2(gpu, &features);
                    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
                    VkPhysicalDeviceSubgroupProperties sgProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                    VkPhysicalDeviceProperties2 prop2{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    prop2.pNext = &coopProps;
                    coopProps.pNext = &sgProps;
                    vkGetPhysicalDeviceProperties2(gpu, &prop2);
                    const bool sgOk = (sgProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                      sgProps.subgroupSize >= 16 && sgProps.subgroupSize <= 64;
                    if (getCoopProps && vmm.vulkanMemoryModel && coopFeat.cooperativeMatrix &&
                        (coopProps.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                        sgOk) {
                        uint32_t count = 0;
                        if (!getCoopProps(gpu, &count, nullptr) && count) {
                            std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count);
                            for (auto& s : shapes)
                                s.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                            if (!getCoopProps(gpu, &count, shapes.data())) {
                                for (const auto& s : shapes) {
                                    if (s.scope != VK_SCOPE_SUBGROUP_KHR) continue;
                                    if (s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.CType == s.ResultType) {
                                        if (hasHalf && !s.saturatingAccumulation &&
                                            s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && s.AType == s.BType) {
                                            if (s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) wmmaShapes |= 1u << 16;
                                            if (s.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) wmmaShapes |= 1u << 17;
                                        }
                                        if (core && hasBda && base.shaderInt64 && float8.shaderFloat8 &&
                                            float8.shaderFloat8CooperativeMatrix &&
                                            storage8.storageBuffer8BitAccess && !s.saturatingAccumulation &&
                                            s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                                            constexpr uint32_t e4m3 = 1000491002;
                                            const uint32_t a = uint32_t(s.AType) - e4m3;
                                            const uint32_t b = uint32_t(s.BType) - e4m3;
                                            if (a < 2 && b < 2)
                                                detectedCoopMask |= aurora::coopMatFp8[a][b];
                                        }
                                        auto byte = [](VkComponentTypeKHR t) {
                                            return t == VK_COMPONENT_TYPE_UINT8_KHR || t == VK_COMPONENT_TYPE_SINT8_KHR;
                                        };
                                        if (int8Arithmetic && storage8.storageBuffer8BitAccess &&
                                            byte(s.AType) && byte(s.BType) && s.CType == VK_COMPONENT_TYPE_SINT32_KHR)
                                            wmmaShapes |= 1u << (19 + (s.AType == VK_COMPONENT_TYPE_SINT8_KHR) +
                                                2 * (s.BType == VK_COMPONENT_TYPE_SINT8_KHR) + 4 * !!s.saturatingAccumulation);
                                    }
                                    if (hasHalf && s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP16_16x16x16_F32;
                                    if (hasHalf && s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP16_8x8x8_F32;
                                    if (bfloat.shaderBFloat16Type && bfloat.shaderBFloat16CooperativeMatrix &&
                                        !s.saturatingAccumulation && s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR && s.CType == s.ResultType) {
                                        if (s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                            detectedCoopMask |= aurora::CoopMatBF16_16x16x16_F32;
                                        if (s.CType == VK_COMPONENT_TYPE_BFLOAT16_KHR)
                                            detectedCoopMask |= aurora::CoopMatBF16_16x16x16_BF16;
                                    }
                                    if (bfloat.shaderBFloat16Type && bfloat.shaderBFloat16CooperativeMatrix &&
                                        !s.saturatingAccumulation && s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatBF16_8x8x8_F32;
                                    if (core && int8Arithmetic && storage8.storageBuffer8BitAccess &&
                                        !s.saturatingAccumulation &&
                                        s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatINT8_16x16x16_I32;
                                    if (s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP32_8x8x8_F32;
                                }
                            }
                        }
                    }
                    // Direct stores require both the FP32 accumulation shape and
                    // the matching BF16 result shape. Only advertise the pair.
                    if (!(detectedCoopMask & aurora::CoopMatBF16_16x16x16_F32))
                        detectedCoopMask &= ~aurora::CoopMatBF16_16x16x16_BF16;
                    if (detectedCoopMask) {
                        enableVmm = true;
                        coopFeat.cooperativeMatrixRobustBufferAccess = VK_FALSE;
                        appendFeature(&coopFeat);
                        if (tensor.cooperativeMatrixTensorAddressing) {
                            tensor = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
                            tensor.cooperativeMatrixTensorAddressing = VK_TRUE;
                            appendFeature(&tensor);
                            enabled[dc.enabledExtensionCount++] = VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME;
                            detectedCoopMask |= aurora::CoopMat2;
                        }
                        if (detectedCoopMask & aurora::coopMatFp8Mask) {
                            appendFeature(&float8);
                            enabled[dc.enabledExtensionCount++] = float8Name;
                        }
                        if (detectedCoopMask & (aurora::CoopMatBF16_16x16x16_F32 | aurora::CoopMatBF16_8x8x8_F32)) {
                            bfloat.shaderBFloat16DotProduct = VK_FALSE;
                            appendFeature(&bfloat);
                            addExtension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
                        }
                        addExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
                    }
                }
                if (hasBda && vmm.vulkanMemoryModel) enableVmm = true;
                if (enableVmm && vmm.vulkanMemoryModel) {
                    vmm.pNext = nullptr;
                    vmm.vulkanMemoryModelDeviceScope = VK_FALSE;
                    vmm.vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE;
                    appendFeature(&vmm);
                    hasVmm = true;
                    if (!core)
                        addExtension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
                }
                // Byte cooperative matrices also use this feature without BDA.
                hasStorage8 = storage8.storageBuffer8BitAccess &&
                              (enableBda || (detectedCoopMask & (aurora::CoopMatINT8_16x16x16_I32 |
                                                                   aurora::coopMatFp8Mask)));
                arithmetic.shaderFloat16 = hasHalf;
                arithmetic.shaderInt8 = hasStorage8 && int8Arithmetic;
                if (hasHalf || arithmetic.shaderInt8) {
                    appendFeature(&arithmetic);
                    if (!core) enabled[dc.enabledExtensionCount++] = extension;
                }
                if (hasStorage8) {
                    storage8.uniformAndStorageBuffer8BitAccess = storage8.storagePushConstant8 = VK_FALSE;
                    appendFeature(&storage8);
                    if (!core) addExtension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
                }
                const bool enableDmaBuf = hasExtMemFd && hasExtMemDmaBuf;
                if (enableDmaBuf) {
                    addExtension(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
                    addExtension(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
                }
                if (hasQueueFamilyForeign)
                    addExtension(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
                if (hasExtSemFd)
                    addExtension(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
                if (hasExtMemHost)
                    addExtension(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
                VkPhysicalDeviceMemoryPriorityFeaturesEXT priorityFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
                VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
                bool pageableEnabled = false;
                if (hasPageableExt && hasMemoryPriorityExt) {
                    VkPhysicalDeviceFeatures2 memFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    memFeat.pNext = &priorityFeat;
                    priorityFeat.pNext = &pageableFeat;
                    vkGetPhysicalDeviceFeatures2(gpu, &memFeat);
                    if (priorityFeat.memoryPriority && pageableFeat.pageableDeviceLocalMemory) {
                        pageableEnabled = true;
                        appendFeature(&priorityFeat);
                        appendFeature(&pageableFeat);
                        addExtension(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
                        addExtension(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
                    }
                }
                if (vkCreateDevice(gpu, &dc, nullptr, &device))
                    return hipErrorInitializationError;
                if (hasBda) {
                    getAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(
                        device, core ? "vkGetBufferDeviceAddress" : "vkGetBufferDeviceAddressKHR"));
                    if (!getAddress) return hipErrorInitializationError;
                }
                coopMatrixMask = detectedCoopMask;
                externalCaps = {};
                dmaBufImportable = dmaBufExportable = dmaBufDedicatedOnly = false;
                if (enableDmaBuf) {
                    VkPhysicalDeviceExternalBufferInfo extBufInfo{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
                    extBufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (hasBda) extBufInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    extBufInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                    VkExternalBufferProperties extBufProps{
                        VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
                    vkGetPhysicalDeviceExternalBufferProperties(gpu, &extBufInfo, &extBufProps);
                    const auto feats = extBufProps.externalMemoryProperties.externalMemoryFeatures;
                    dmaBufImportable = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
                    dmaBufExportable = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT);
                    dmaBufDedicatedOnly = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
                    externalCaps.hasDmaBuf = (dmaBufImportable || dmaBufExportable) ? 1 : 0;
                }
                externalCaps.hasQueueFamilyForeign = hasQueueFamilyForeign ? 1 : 0;
                if (hasExtSemFd) {
                    VkPhysicalDeviceExternalSemaphoreInfo extSemInfo{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
                    extSemInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                    VkExternalSemaphoreProperties extSemProps{
                        VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
                    vkGetPhysicalDeviceExternalSemaphoreProperties(gpu, &extSemInfo, &extSemProps);
                    externalCaps.hasExternalSemaphoreFd = 1;
                    externalCaps.hasSyncFileImport =
                        !!(extSemProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT);
                    externalCaps.hasSyncFileExport =
                        !!(extSemProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT);
                }
                if (hasExtMemHost) {
                    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
                    VkPhysicalDeviceProperties2 hostProp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    hostProp2.pNext = &hostProps;
                    vkGetPhysicalDeviceProperties2(gpu, &hostProp2);
                    externalCaps.hasExternalMemoryHost = 1;
                    externalCaps.minImportedHostPointerAlignment =
                        hostProps.minImportedHostPointerAlignment ? size_t(hostProps.minImportedHostPointerAlignment) : 1;
                }
                externalCaps.hasPageableDeviceLocalMemory = pageableEnabled ? 1 : 0;
                externalCaps.hasCoopMatBf16_8x8x8 = !!(detectedCoopMask & aurora::CoopMatBF16_8x8x8_F32);
                externalCaps.hasCoopMatFp16_8x8x8 = !!(detectedCoopMask & aurora::CoopMatFP16_8x8x8_F32);
                externalCaps.hasCoopMatInt8_16x16x16 = !!(detectedCoopMask & aurora::CoopMatINT8_16x16x16_I32);
                externalCaps.hasCoopMat16x16x16 =
                    !!(detectedCoopMask & (aurora::CoopMatFP16_16x16x16_F32 | aurora::CoopMatBF16_16x16x16_F32));
                if (detectedCoopMask & aurora::CoopMatBF16_16x16x16_F32) wmmaShapes |= 1u << 18;
                if (!arithmetic.shaderInt8) wmmaShapes &= (1u << 19) - 1;
                const char* opt = std::getenv("AURORA_HIP_WMMA");
                wmma = nativeHip && opt && !std::strcmp(opt, "1") && (wmmaShapes & (1u << 16));
                timestampBits = families[family].timestampValidBits;
                vkGetDeviceQueue(device, family, 0, &queue);
                VkPhysicalDeviceSubgroupProperties subgroups{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                VkPhysicalDeviceProperties2 properties{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
                if (hasPci) ids.pNext = &pci;
                if (hasCores) {
                    cores.pNext = ids.pNext;
                    ids.pNext = &cores;
                }
                VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sms{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
                if (hasSMs) {
                    sms.pNext = ids.pNext;
                    ids.pNext = &sms;
                }
                subgroups.pNext = &ids;
                VkPhysicalDeviceMaintenance3Properties maintenance3{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
                VkPhysicalDeviceMaintenance4Properties maintenance4{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
                properties.pNext = &maintenance3;
                maintenance3.pNext = &subgroups;
                if (maintenance4Available) {
                    maintenance4.pNext = properties.pNext;
                    properties.pNext = &maintenance4;
                }
                vkGetPhysicalDeviceProperties2(gpu, &properties);
                detectedUnits = aurora::resolveComputeUnits(
                    props.vendorID, cores.activeComputeUnitCount, sms.shaderSMCount,
                    props.deviceName);
                maxBufferSize = maintenance3.maxMemoryAllocationSize;
                if (maintenance4.maxBufferSize)
                    maxBufferSize = std::min(maxBufferSize, maintenance4.maxBufferSize);
                hwSharedLimit = props.limits.maxComputeSharedMemorySize;
                if (const char* env = std::getenv("AURORA_HIP_WG_SHARED_LIMIT")) {
                    unsigned long limit = std::strtoul(env, nullptr, 0);
                    if (limit && limit < hwSharedLimit) hwSharedLimit = limit;
                }
                if (hasPci) readTopology();
                static_assert(sizeof(uuid.bytes) == VK_UUID_SIZE);
                std::memcpy(uuid.bytes, ids.deviceUUID, VK_UUID_SIZE);
                subgroupSize = wave32 ? 32 : subgroups.subgroupSize;
                if (subgroups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
                    subgroupOps = subgroups.supportedOperations;
                if (std::getenv("AURORA_HIP_DISABLE_SHUFFLE"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
                if (std::getenv("AURORA_HIP_DISABLE_VOTE"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_VOTE_BIT;
                if (subgroupSize > 64 || std::getenv("AURORA_HIP_DISABLE_BALLOT"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_BALLOT_BIT;
                vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
                // totalGlobalMem also counts system RAM on discrete GPUs.
                VkDeviceSize localBytes = 0;
                for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
                    const auto& heap = memory.memoryHeaps[i];
                    if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                        localBytes = std::max(localBytes, heap.size);
                }
                defaultSlab = aurora::defaultStackSlab(localBytes);
                if (const char* env = std::getenv("AURORA_HIP_STACK_SLAB_CAP")) {
                    size_t bytes{};
                    const char* end = env + std::strlen(env);
                    const auto parsed = std::from_chars(env, end, bytes);
                    if (parsed.ec == std::errc{} && parsed.ptr == end && bytes) defaultSlab = bytes;
                }
                // Several types often reference the same physical heap.
                // Count only heaps that can back our coherent allocations.
                physical = gpu;
                constexpr auto host =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                    const auto type = memory.memoryTypes[i];
                    const uint32_t bit = 1u << type.heapIndex;
                    if ((type.propertyFlags & host) == host && !(coherentHeaps & bit)) {
                        coherentHeaps |= bit;
                        totalGlobalMem += memory.memoryHeaps[type.heapIndex].size;
                    }
                }
                return hipSuccess;
            }
        }
        return hipErrorNoDevice;
    }

    // Only standalone allocation APIs can drop the lock. A dispatch, graph
    // edit or symbol lookup can already hold live references into runtime state.
    using Guard = std::unique_lock<std::mutex>;
    struct BufferWork {
        Runtime& r;
        Guard* guard;
        std::unique_ptr<Allocation> buffer;
        MemoryPool::Blocks discard;

        void unlock() {
            if (!guard || !guard->owns_lock()) return;
            ++r.bufferWorkers;
            guard->unlock();
        }
        void lock() {
            if (!guard || guard->owns_lock()) return;
            guard->lock();
            if (!--r.bufferWorkers) r.buffersIdle.notify_all();
            // Another thread may have recorded a capture while we were away.
            // This API never owns a capture frontier.
            r.recording = nullptr;
            r.capture = nullptr;
        }
        ~BufferWork() {
            if (buffer || !discard.empty()) {
                unlock();
                buffer.reset();
                discard.clear();
            }
            lock();
        }
    };

    // Keep requested bounds separate from Vulkan's rounded allocation size.
    hipError_t allocate(void** ptr, size_t bytes, hipMemoryType type, unsigned flags,
                        Guard* guard = nullptr, bool hostKey = false, hipMemPool_t pool = nullptr,
                        hipStream_t stream = nullptr) {
        // Reject impossible sizes before the driver rounds them up to
        // its allocation granularity (SIZE_MAX wraps to zero on RADV).
        if (bytes > totalGlobalMem || (maxBufferSize && bytes > maxBufferSize) || bytes > SIZE_MAX - 3)
            return hipErrorOutOfMemory;
        bool limited = false;
        auto attempt = [&] {
            return createBuffer(ptr, bytes, type, flags, pool, limited, hostKey, nullptr, guard, stream);
        };
        auto rc = attempt();
        if (rc != hipErrorOutOfMemory || limited) return rc;
        {
            BufferWork pressure{*this, guard};
            for (auto& entry : pools) entry.second.releaseTo(0, &pressure.discard);
            if (pressure.discard.empty()) return rc;
        }
        return attempt();
    }

    hipError_t createBuffer(void** ptr, size_t bytes, hipMemoryType type, unsigned allocationFlags,
                            hipMemPool_t owner, bool& limited, bool hostKey, aurora::ArgumentRing* ring = nullptr,
                            Guard* guard = nullptr, hipStream_t stream = nullptr) {
        BufferWork work{*this, guard, std::make_unique<Allocation>(device)};
        auto& a = work.buffer;
        a->size = bytes;
        a->type = type;
        a->allocationFlags = allocationFlags;
        a->owner = owner;
        const auto* selected = owner ? lookupPool(owner) : nullptr;
        if (owner && !selected) return hipErrorInvalidValue;
        const bool bounded = selected && selected->limit;
        work.unlock();
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        // Byte and short kernels access the last partial storage word.
        // Keep allocation and copy bounds at the requested byte size.
        bc.size = (bytes + 3) & ~VkDeviceSize(3);
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (hasBda) bc.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        // Vulkan output parameters are undefined on failure. Only transfer
        // successfully created objects to the rollback owner.
        VkBuffer buffer;
        if (vkCreateBuffer(device, &bc, nullptr, &buffer)) return hipErrorOutOfMemory;
        a->buffer = buffer;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, a->buffer, &req);
        if (req.size < bc.size) return hipErrorOutOfMemory;
        if (bounded) {
            // Reserve the rounded size across the driver call. Pool destruction
            // is legal meanwhile, so only carry the handle across an unlock.
            work.lock();
            auto* pool = lookupPool(owner);
            if (!pool) return hipErrorInvalidValue;
            const auto available = pool->limit - pool->inFlight;
            if (req.size <= available) pool->releaseTo(available - req.size, &work.discard);
            if (req.size > available - pool->reserved) {
                limited = true;
                return hipErrorOutOfMemory;
            }
            pool->inFlight += req.size;
            work.unlock();
            work.discard.clear();
        }
        const auto rc = mapBuffer(*a, req);
        work.lock();
        if (owner) {
            auto* pool = lookupPool(owner);
            if (!pool) return hipErrorInvalidValue;
            if (bounded) pool->inFlight -= req.size;
            if (!valid(stream)) return hipErrorInvalidResourceHandle;
            if (auto error = checkUncaptured(stream)) return error;
        } else if (guard && type == hipMemoryTypeHost) {
            if (auto error = checkUnsafe()) return error;
        }
        if (rc) return rc;
        if (ring) {
            // Private dispatch storage never enters the public pointer map.
            std::shared_ptr<Allocation> storage(std::move(a));
            *ring = {std::shared_ptr<void>(storage, storage->data), storage->deviceAddress, bytes};
            return hipSuccess;
        }
        const uintptr_t key = type == hipMemoryTypeDevice && hasBda && !hostKey
                                ? a->deviceAddress : uintptr_t(a->data);
        if (overlaps(key, bytes)) return hipErrorOutOfMemory;
        a->key = key;
        a->id = ++nextAllocation;
        allocations.try_emplace(key, std::move(a));
        resetAddresses.erase(key);
        *ptr = reinterpret_cast<void*>(key);
        return hipSuccess;
    }

    hipError_t mapBuffer(Allocation& a, const VkMemoryRequirements& req) const {
        uint32_t allowed = req.memoryTypeBits;
        while (allowed) {
            const auto i = aurora::bufferMemoryType(memory, allowed, a.type, a.allocationFlags);
            if (i == UINT32_MAX) break;
            allowed &= ~(1u << i);
            VkMemoryAllocateInfo mc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            VkMemoryAllocateFlagsInfo addressFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            addressFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            if (hasBda) mc.pNext = &addressFlags;
            mc.memoryTypeIndex = i;
            mc.allocationSize = req.size;
            VkDeviceMemory storage;
            if (vkAllocateMemory(device, &mc, nullptr, &storage)) continue;
            a.memory = storage;
            void* mapping;
            if (vkBindBufferMemory(device, a.buffer, storage, 0) ||
                vkMapMemory(device, storage, 0, req.size, 0, &mapping))
                return hipErrorOutOfMemory;
            a.data = mapping;
            a.heap = memory.memoryTypes[i].heapIndex;
            a.uncached = !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            a.reserved = req.size;
            if (hasBda) {
                VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                info.buffer = a.buffer;
                a.deviceAddress = getAddress(device, &info);
                if (!a.deviceAddress) return hipErrorOutOfMemory;
            }
            return hipSuccess;
        }
        return hipErrorOutOfMemory;
    }

    void retireFrees() {
        const auto through = aurora::completed();
        while (!pending.empty() && pending.begin()->first <= through) {
            auto node = pending.extract(pending.begin());
            auto& a = *node.mapped();
            // Destroyed pools disappear immediately. Live and pending
            // allocations own their buffers until the last use retires.
            auto* pool = lookupPool(a.owner);
            if (!pool) continue;
            pool->used -= a.size;
            node.key() = a.size;
            pool->idle.insert(std::move(node));
        }
    }

    hipError_t waitThrough(uint64_t serial) {
        auto rc = aurora::synchronizeThrough(device, serial);
        if (rc != hipSuccess) return rc;
        if (!pending.empty()) retireFrees();
        for (auto& entry : pools) entry.second.releaseTo(entry.second.threshold);
        return hipSuccess;
    }

    hipError_t allocateAsync(void** ptr, size_t bytes, hipMemPool_t owner, hipStream_t stream, Guard& guard) {
        if (!valid(stream)) return hipErrorInvalidResourceHandle;
        auto* selected = lookupPool(owner);
        if (!selected) return hipErrorInvalidValue;
        if (auto rc = checkUncaptured(stream)) return rc;
        if (!bytes) return hipSuccess;
        if (selected->limit && bytes > selected->limit) return hipErrorOutOfMemory;
        if (!pending.empty()) {
            auto rc = aurora::queryThrough(device, pending.rbegin()->first);
            if (rc != hipSuccess && rc != hipErrorNotReady) return rc;
            retireFrees();
        }
        auto it = selected->idle.find(bytes);
        if (it != selected->idle.end()) {
            const auto key = it->second->key;
            if (overlaps(key, bytes)) return hipErrorOutOfMemory;
            auto node = selected->idle.extract(it);
            *ptr = reinterpret_cast<void*>(key);
            node.key() = key;
            node.mapped()->id = ++nextAllocation;
            allocations.insert(std::move(node));
        } else {
            const auto type = selected->kind == hipMemAllocationTypeManaged
                                ? hipMemoryTypeManaged : hipMemoryTypeDevice;
            if (auto rc = allocate(ptr, bytes, type, 0, &guard, false, owner, stream)) return rc;
            auto& a = *allocations.at(reinterpret_cast<uintptr_t>(*ptr));
            selected = lookupPool(owner);
            selected->reserved += a.reserved;
            selected->reservedHigh = std::max(selected->reservedHigh, selected->reserved);
        }
        // Even without a new submission the allocation is a stream
        // operation. Forward inherited default-stream dependencies.
        depend(stream, tail(stream));
        selected->used += bytes;
        selected->usedHigh = std::max(selected->usedHigh, selected->used);
        return hipSuccess;
    }

    // CPU and Vulkan address spaces can overlap numerically. Reject an
    // ambiguous range without replacing either allocation or its generation.
    bool overlaps(uintptr_t key, size_t bytes) {
        auto next = allocations.lower_bound(key);
        if (bytes > UINTPTR_MAX - key || (next != allocations.end() && next->first < key + bytes))
            return true;
        if (next == allocations.begin()) return false;
        const auto& prev = *std::prev(next)->second;
        return key - prev.key < prev.size;
    }
    struct Span {
        Allocation* alloc;
        size_t offset;
        size_t remaining;
        char* host(const void* fallback = nullptr) const {
            if (alloc)
                return alloc->data ? static_cast<char*>(alloc->data) + offset : nullptr;
            return static_cast<char*>(const_cast<void*>(fallback));
        }
    };
    Span find(const void* ptr) {
        auto addr = reinterpret_cast<uintptr_t>(ptr);
        auto it = allocations.upper_bound(addr);
        if (it != allocations.begin()) {
            --it;
            auto offset = addr - it->second->key;
            if (offset < it->second->size)
                return {it->second.get(), offset, it->second->size - offset};
        }
        return {};
    }
};

thread_local bool inUserDestructor = false;

void Destructors::run(Runtime& r) {
    for (;;) {
        std::unique_ptr<UserPayload> job;
        {
            std::unique_lock lock(mutex);
            ready.wait(lock, [&] { return stopping || first; });
            if (!first) return;
            job.reset(first);
            first = first->next;
            if (!first) last = nullptr;
        }
        for (;;) {
            {
                std::lock_guard guard(r.mutex);
                if (job->through <= aurora::completed() ||
                    aurora::queryThrough(r.device, job->through) != hipErrorNotReady) {
                    r.users.erase(job->id);
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (job->destroy) {
            inUserDestructor = true;
            try {
                job->destroy(job->ptr);
            } catch (...) {
                inUserDestructor = false;
                throw;
            }
            inUserDestructor = false;
        }
    }
}

// A forked child inherits handles but none of Vulkan's worker threads.
// Abandon both device and submission state without running their destructors.
// The child initializes a fresh device on its first runtime call.
struct ProcessRuntime {
    static inline Runtime* instance{};
    // RADV may share an inherited DRM file description even across two
    // Vulkan instances. Release an idle probe before fork. Keep the HIP
    // metadata alive for readers and reopen under the device lock.
    static void prepareFork() {
        auto* r = instance;
        if (!r || !r->mutex.try_lock()) return;
        std::lock_guard guard(r->mutex, std::adopt_lock);
        if (!r->device || r->bufferWorkers || !r->allocations.empty() || !r->pending.empty() ||
            !r->streams.empty() || !r->events.empty() || !r->graphs.empty() ||
            !r->executables.empty() || aurora::hasImages() ||
            !r->users.empty() || r->pools.size() != 1 || r->pools.begin()->second.reserved ||
            aurora::submitted() || !r->contextFlags.empty() || r->primaryRefs ||
            r->sharedScratch.capacity) return;
        aurora::clearPipelines(r->device);
        vkDestroyDevice(r->device, nullptr);
        vkDestroyInstance(r->instance, nullptr);
        r->device = VK_NULL_HANDLE;
        r->instance = VK_NULL_HANDLE;
    }
    ProcessRuntime() {
        pthread_atfork(prepareFork, nullptr, [] {
            instance = nullptr;
            aurora::abandonQueueAfterFork();
        });
        instance = new Runtime;
    }
    ~ProcessRuntime() { delete instance; }
};
Runtime& runtime() {
    static ProcessRuntime process;
    if (!ProcessRuntime::instance) ProcessRuntime::instance = new Runtime;
    return *ProcessRuntime::instance;
}

template <class F> hipError_t lockedWithGuard(F fn, const char* api = __builtin_FUNCTION()) {
    if (logging.load(std::memory_order_relaxed)) logCall(api);
    // A synchronizing caller can hold the device mutex awaiting this
    // callback. Reject recursive queue access before taking that lock.
    if (aurora::inHostCallback) return record(hipErrorNotPermitted);
    auto& r = runtime();
    if (r.status)
        return record(r.status);
    std::unique_lock guard(r.mutex);
    if (!r.device) {
        Runtime fresh;
        if (fresh.status) return record(fresh.status);
        if (std::memcmp(&fresh.uuid, &r.uuid, sizeof(r.uuid))) return record(hipErrorInvalidDevice);
        r.instance = std::exchange(fresh.instance, VK_NULL_HANDLE);
        r.device = std::exchange(fresh.device, VK_NULL_HANDLE);
        r.physical = fresh.physical;
        r.getAddress = fresh.getAddress;
        r.queue = fresh.queue;
        r.externalCaps = fresh.externalCaps;
        r.dmaBufImportable = fresh.dmaBufImportable;
        r.dmaBufExportable = fresh.dmaBufExportable;
        r.dmaBufDedicatedOnly = fresh.dmaBufDedicatedOnly;
    }
    r.recording = nullptr;
    r.capture = nullptr;
    try {
        auto result = fn(r, guard);
        if (r.capture && result == hipSuccess) r.publishCapture();
        if (!r.pending.empty()) r.retireFrees();
        if (r.recording && result != hipSuccess && result != hipErrorNotReady)
            r.recording->invalidated = true;
        return record(result);
    } catch (const std::bad_alloc&) {
        if (r.recording) r.recording->invalidated = true;
        r.retireGraphMemory();
        return record(hipErrorOutOfMemory);
    }
}
template <class F> hipError_t locked(F fn, const char* api = __builtin_FUNCTION()) {
    return lockedWithGuard([&](Runtime& r, auto&) { return fn(r); }, api);
}
} // namespace

hipError_t aurora::allocateArgumentRing(ArgumentRing& ring, size_t bytes) {
    // Called under the queue lock, just before recording an indirect launch.
    bool limited = false;
    return runtime().createBuffer(nullptr, bytes, hipMemoryTypeHost, 0, nullptr, limited, true, &ring);
}
void* aurora::hostMapping(const void* ptr) {
    void* mapping = nullptr;
    locked([&](Runtime& r) {
        mapping = r.find(ptr).host();
        return hipSuccess;
    });
    return mapping;
}

static uint64_t deviceAddressLocked(Runtime& r, const void* ptr) {
    if (!ptr) return 0;
    if (aurora::resolveVmm(ptr, 1, false)) return 0;
    auto s = r.find(ptr);
    return s.alloc && s.alloc->deviceAddress ? s.alloc->deviceAddress + s.offset : uintptr_t(ptr);
}
uint64_t aurora::deviceAddress(const void* ptr) {
    if (!ptr) return 0;
    uint64_t address = 0;
    locked([&](Runtime& r) {
        address = deviceAddressLocked(r, ptr);
        return hipSuccess;
    });
    return address;
}

int auroraHasHalf() { return runtime().status == hipSuccess && runtime().hasHalf; }
hipError_t hipInit(unsigned flags) {
    return record(flags ? hipErrorInvalidValue : runtime().status);
}
hipError_t hipGetDeviceCount(int* count) {
    if (!count)
        return record(hipErrorInvalidValue);
    *count = runtime().status == hipSuccess;
    return hipInit(0);
}
namespace {
bool validFlags(unsigned flags) {
    unsigned schedule = flags & hipDeviceScheduleMask;
    return !(flags & ~(hipDeviceScheduleMask | hipDeviceMapHost | hipDeviceLmemResizeToMax)) &&
           !(schedule & (schedule - 1));
}

// A destroyed handle can still appear on another thread's context stack.
// Discard stale entries lazily without ever dereferencing those handles.
thread_local std::vector<hipCtx_t> contexts;
hipCtx_t currentContext(Runtime& r) {
    while (!contexts.empty() && contexts.back() && contexts.back() != &primaryContext &&
           !r.contextFlags.count(contexts.back()))
        contexts.pop_back();
    return contexts.empty() ? &primaryContext : contexts.back();
}
bool validContext(Runtime& r, hipCtx_t ctx) {
    return ctx == &primaryContext || r.contextFlags.count(ctx);
}
}

hipError_t hipCtxCreate(hipCtx_t* ctx, unsigned flags, hipDevice_t device) {
    if (!ctx || !validFlags(flags)) return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidDevice);
    return locked([&](Runtime& r) {
        auto h = aurora::newHandle<hipCtx_t>();
        contexts.reserve(contexts.size() + 1);
        r.contextFlags.emplace(h, flags);
        contexts.push_back(h);
        *ctx = h;
        return hipSuccess;
    });
}
hipError_t hipCtxDestroy(hipCtx_t ctx) {
    return locked([&](Runtime& r) {
        if (!r.contextFlags.erase(ctx)) return hipErrorInvalidContext;
        currentContext(r);
        return hipSuccess;
    });
}
hipError_t hipCtxPushCurrent(hipCtx_t ctx) {
    return locked([&](Runtime& r) {
        if (!validContext(r, ctx)) return hipErrorInvalidContext;
        contexts.push_back(ctx);
        return hipSuccess;
    });
}
hipError_t hipCtxPopCurrent(hipCtx_t* ctx) {
    if (!ctx) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto current = currentContext(r);
        if (!current) return hipErrorInvalidContext;
        if (contexts.empty()) contexts.push_back(nullptr);
        else contexts.pop_back();
        *ctx = current;
        return hipSuccess;
    });
}
hipError_t hipCtxSetCurrent(hipCtx_t ctx) {
    return locked([&](Runtime& r) {
        if (ctx && !validContext(r, ctx)) return hipErrorInvalidContext;
        currentContext(r);
        if (contexts.empty()) contexts.push_back(ctx);
        else if (ctx) contexts.back() = ctx;
        else contexts.pop_back();
        return hipSuccess;
    });
}
hipError_t hipCtxGetCurrent(hipCtx_t* ctx) {
    if (!ctx) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        *ctx = currentContext(r);
        return hipSuccess;
    });
}
hipError_t hipCtxGetApiVersion(hipCtx_t ctx, unsigned* version) {
    if (!version) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!validContext(r, ctx)) return hipErrorInvalidContext;
        *version = HIP_VERSION;
        return hipSuccess;
    });
}
hipError_t hipCtxGetFlags(unsigned* flags) {
    if (!flags) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto ctx = currentContext(r);
        if (!ctx) return hipErrorInvalidContext;
        *flags = ctx == &primaryContext ? r.flags : r.contextFlags.at(ctx);
        return hipSuccess;
    });
}
hipError_t hipGetDeviceFlags(unsigned* flags) { return hipCtxGetFlags(flags); }
hipError_t hipSetDeviceFlags(unsigned flags) {
    if (!validFlags(flags)) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto ctx = currentContext(r);
        if (!ctx || ctx == &primaryContext) r.flags = flags & hipDeviceScheduleMask;
        else r.contextFlags.at(ctx) = flags;
        return hipSuccess;
    });
}
hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* out, hipDevice_t device) {
    if (!out) return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidDevice);
    return locked([&](Runtime& r) {
        ++r.primaryRefs;
        *out = &primaryContext;
        return hipSuccess;
    });
}
hipError_t hipDevicePrimaryCtxRelease(hipDevice_t device) {
    if (device) return record(hipErrorInvalidDevice);
    return locked([](Runtime& r) {
        if (!r.primaryRefs) return hipErrorInvalidContext;
        --r.primaryRefs;
        return hipSuccess;
    });
}
hipError_t hipDevicePrimaryCtxGetState(hipDevice_t device, unsigned* flags, int* active) {
    if (!flags || !active) return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidDevice);
    return locked([&](Runtime& r) {
        *flags = r.flags;
        *active = r.primaryRefs || r.primaryActive;
        return hipSuccess;
    });
}
hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t device, unsigned flags) {
    if (device) return record(hipErrorInvalidDevice);
    if (!validFlags(flags)) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (r.primaryRefs || r.primaryActive) return hipErrorContextAlreadyInUse;
        r.flags = flags;
        return hipSuccess;
    });
}
hipError_t hipDeviceReset() {
    return locked([](Runtime& r) {
        if (!r.captures.empty()) return r.captures.begin()->second.invalidate();
        if (auto rc = aurora::synchronize(r.device)) return rc;
        r.graphs.clear();
        r.executables.clear();
        r.events.clear();
        r.streams.clear();
        aurora::resetImages();
        r.graphMemory.clear();
        std::fill_n(r.graphStats, 4, 0);
        r.resetAddresses.clear();
        for (auto& item : r.allocations) r.resetAddresses.insert(item.first);
        // Host references stay bound to managed globals for the whole
        // process. Device globals start over from their initial values.
        decltype(r.allocations) retained;
        auto retain = [&](void* data) {
            auto key = reinterpret_cast<uintptr_t>(data);
            retained.insert(r.allocations.extract(key));
            r.resetAddresses.erase(key);
        };
        for (auto& item : r.managedSymbols) retain(item.second);
        if (r.nullStorage) retain(r.nullStorage);
        r.allocations = std::move(retained);
        r.sharedScratch = {};
        r.symbols.clear();
        r.pending.clear();
        r.pools.clear();
        r.defaultManagedPool = r.currentManagedPool = nullptr;
        r.defaultStream = {};
        r.pools.try_emplace(r.defaultPool);
        r.currentPool = r.defaultPool;
        r.defaultTail = r.blockingTail = 0;
        r.primaryActive = false;
        r.flags = r.primaryRefs = 0;
        r.limits = {};
        r.contextFlags.clear();
        contexts.clear();
        return hipSuccess;
    });
}
hipError_t hipDevicePrimaryCtxReset(hipDevice_t device) {
    return device ? record(hipErrorInvalidDevice) : hipDeviceReset();
}

hipError_t hipDeviceGetLimit(size_t* value, hipLimit_t limit) {
    if (!value) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        switch (limit) {
        case hipLimitStackSize: *value = r.limits.stack; break;
        case hipLimitMallocHeapSize: *value = r.limits.heap; break;
        case hipLimitPrintfFifoSize: *value = r.limits.fifo; break;
        case hipExtLimitScratchMin: *value = 0; break;
        case hipExtLimitScratchMax: *value = r.totalGlobalMem; break;
        case hipExtLimitScratchCurrent: *value = r.limits.scratch; break;
        default: return hipErrorInvalidValue;
        }
        return hipSuccess;
    });
}
hipError_t hipDeviceSetLimit(hipLimit_t limit, size_t value) {
    return locked([&](Runtime& r) {
        if (value > r.totalGlobalMem) return hipErrorInvalidValue;
        switch (limit) {
        case hipLimitStackSize: r.limits.stack = value; break;
        case hipLimitMallocHeapSize: r.limits.heap = value; break;
        case hipLimitPrintfFifoSize: r.limits.fifo = value; break;
        case hipExtLimitScratchMin:
        case hipExtLimitScratchMax: return hipErrorUnsupportedLimit;
        case hipExtLimitScratchCurrent: r.limits.scratch = value; break;
        default: return hipErrorInvalidValue;
        }
        return hipSuccess;
    });
}
// Early local clients linked the C++ spelling before the context getter
// joined the rest of the public driver API in the C linkage block.
extern "C" hipError_t legacyCtxGetCurrent(hipCtx_t*) asm("_Z16hipCtxGetCurrentPP9ihipCtx_t");
hipError_t legacyCtxGetCurrent(hipCtx_t* ctx) { return hipCtxGetCurrent(ctx); }
hipError_t hipCtxGetDevice(hipDevice_t* device) { return hipGetDevice(device); }
hipError_t hipCtxSynchronize() { return hipDeviceSynchronize(); }

hipError_t hipGetDevice(int* device) {
    if (!device)
        return record(hipErrorInvalidValue);
    *device = 0;
    return hipInit(0);
}
hipError_t hipSetDevice(int device) {
    if (device) return record(hipErrorInvalidDevice);
    if (auto rc = hipInit(0)) return rc;
    runtime().primaryActive = true;
    if (!contexts.empty()) contexts.back() = &primaryContext;
    return hipSuccess;
}
bool aurora::requireWave32() { return runtime().wave32; }

unsigned aurora::appleTreeCores(const char* root) {
    if (root) return probeDtRoot(root);
    for (auto base : {"/sys/firmware/devicetree/base", "/proc/device-tree"}) {
        if (unsigned count = probeDtRoot(base)) return count;
    }
    return 0;
}

unsigned aurora::resolveComputeUnits(uint32_t vendorId, unsigned amdCores, unsigned nvSMs,
                                     const char* deviceName, const char* dtRoot) {
    if (amdCores) return amdCores;
    if (nvSMs) return nvSMs;
    if (vendorId == 0x106b) {
        if (unsigned tree = appleTreeCores(dtRoot)) return tree;
        return appleGpuCores(deviceName);
    }
    return 0;
}

// Borealis reports the GPU family (e.g. "Apple G17C (B1)", "Apple M4 Max (G16C B0)",
// or "Apple A18 Pro (G17P B0)"). These are full-die fallback estimates used only
// when Vulkan core/SM properties and Linux DT core masks are unavailable.
unsigned aurora::appleGpuCores(const char* name) {
    if (!name) return 0;
    static constexpr unsigned cores[][5] = {
        // P, G, S, C, D
        {4, 8, 16, 32, 64},  // G13
        {5, 10, 19, 38, 76}, // G14
        {5, 10, 18, 40, 80}, // G15
        {6, 10, 20, 40, 64}, // G16
        {6, 10, 20, 40, 80}, // G17
        {0, 12, 0, 0, 0},    // G18
    };
    constexpr char variants[] = "PGSCD";
    for (const char* family = name; (family = std::strstr(family, "G1")); ++family) {
        if (family != name && family[-1] != ' ' && family[-1] != '(') continue;
        if (family[2] < '3' || family[2] > '8' || !family[3]) continue;
        const char* variant = std::strchr(variants, family[3]);
        if (!variant) continue;
        if (family[4] && family[4] != ' ' && family[4] != '(' && family[4] != ')') continue;
        if (unsigned count = cores[family[2] - '3'][variant - variants]) return count;
    }
    return 0;
}

hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int device) {
    if (!p)
        return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidDevice);
    if (auto err = hipInit(0)) return err;
    const auto& props = runtime().props;
    *p = {};
    std::memcpy(p->name, props.deviceName, sizeof(p->name));
    p->integrated = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    p->warpSize = runtime().subgroupSize;
    p->hasShuffle = (runtime().subgroupOps & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    p->hasVote = (runtime().subgroupOps & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0;
    p->hasBallot = (runtime().subgroupOps & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    p->totalGlobalMem = runtime().totalGlobalMem;
    p->uuid = runtime().uuid;
    p->memoryPoolsSupported = 1;
    p->hasHalf = auroraHasHalf();
    p->canMapHostMemory = p->managedMemory = p->unifiedAddressing = 1;
    p->maxThreadsPerBlock = props.limits.maxComputeWorkGroupInvocations;
    p->sharedMemPerBlock = runtime().sharedLimit();
    p->sharedMemPerBlockOptin = p->sharedMemPerMultiprocessor =
        p->maxSharedMemoryPerMultiProcessor = p->sharedMemPerBlock;
    p->coopMatMask = runtime().coopMatrixMask;
    p->arch.hasWarpShuffle = p->hasShuffle;
    p->arch.hasWarpVote = p->hasVote;
    p->arch.hasWarpBallot = p->hasBallot;
    p->arch.hasGlobalInt32Atomics = p->arch.hasSharedInt32Atomics = p->arch.has3dGrid = 1;
    // Float exchange and add use the same 32-bit bitwise exchange/CAS
    // primitives as integers. Coherent mappings support system fences.
    p->arch.hasGlobalFloatAtomicExch = p->arch.hasSharedFloatAtomicExch = 1;
    p->arch.hasFloatAtomicAdd = p->arch.hasThreadFenceSystem = 1;
    p->arch.hasGlobalInt64Atomics = runtime().bufferAtomics64;
    p->arch.hasSharedInt64Atomics = runtime().sharedAtomics64;
    p->arch.hasDoubles = runtime().hasDouble;
    p->pciDomainID = runtime().pci.pciDomain;
    p->pciBusID = runtime().pci.pciBus;
    p->pciDeviceID = runtime().pci.pciDevice;
    p->pciFunction = runtime().pci.pciFunction;
    // Vulkan has no portable compute-unit count, residency or clock query.
    // Report one workgroup per known unit and leave unknown rates at zero.
    p->multiProcessorCount = runtime().computeUnits();
    p->maxThreadsPerMultiProcessor = p->maxThreadsPerBlock;
    p->maxBlocksPerMultiProcessor = 1;
    p->totalConstMem = props.limits.maxUniformBufferRange;
    p->memPitch = std::min<uint32_t>(INT32_MAX, props.limits.maxStorageBufferRange);
    p->textureAlignment = props.limits.minTexelBufferOffsetAlignment;
    p->texturePitchAlignment = props.limits.optimalBufferCopyRowPitchAlignment;
    p->hostRegisterSupported = p->canUseHostPointerForRegisteredMem = 1;
    p->directManagedMemAccessFromHost = 1;
    const auto& l = props.limits;
    p->maxTexture1D = p->maxSurface1D = p->maxTexture1DMipmap = l.maxImageDimension1D;
    p->maxTexture1DLinear = std::min<uint32_t>(INT32_MAX, l.maxTexelBufferElements);
    p->maxTextureCubemap = p->maxSurfaceCubemap = l.maxImageDimensionCube;
    for (int i = 0; i < 2; ++i) {
        p->maxTexture2D[i] = p->maxSurface2D[i] = p->maxTexture2DGather[i] =
            p->maxTexture2DMipmap[i] = p->maxTexture2DLinear[i] = l.maxImageDimension2D;
        p->maxTexture1DLayered[i] = p->maxSurface1DLayered[i] =
            i ? l.maxImageArrayLayers : l.maxImageDimension1D;
        p->maxTextureCubemapLayered[i] = p->maxSurfaceCubemapLayered[i] =
            i ? l.maxImageArrayLayers : l.maxImageDimensionCube;
    }
    p->maxTexture2DLinear[2] = p->memPitch;
    p->surfaceAlignment = l.minStorageBufferOffsetAlignment;
    p->major = VK_API_VERSION_MAJOR(props.apiVersion);
    p->minor = VK_API_VERSION_MINOR(props.apiVersion);
    std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "vulkan-%04x:%04x",
                  props.vendorID, props.deviceID);
    if (auto gfx = runtime().gfx) {
        p->major = gfx / 10000;
        p->minor = (gfx / 100) % 100;
        p->asicRevision = gfx % 100;
        std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "gfx%d%d%x",
                      p->major, p->minor, p->asicRevision);
        p->clockRate = runtime().coreMHz * 1000;
        p->memoryClockRate = runtime().memoryMHz * 1000;
        p->memoryBusWidth = runtime().busWidth;
    }
    // Report the compiler target for code selection. The device name and
    // PCI IDs continue to identify the physical Vulkan device.
    if (runtime().nativeHip) {
        std::strcpy(p->gcnArchName, runtime().wmma ? "gfx1100" : "gfx1030");
        p->major = runtime().wmma ? 11 : 10;
        p->minor = runtime().wmma ? 0 : 3;
        p->asicRevision = 0;
    }
    for (int i = 0; i < 3; ++i) {
        p->maxTexture3D[i] = p->maxSurface3D[i] = p->maxTexture3DAlt[i] = l.maxImageDimension3D;
        p->maxTexture2DLayered[i] = p->maxSurface2DLayered[i] =
            i == 2 ? l.maxImageArrayLayers : l.maxImageDimension2D;
        p->maxThreadsDim[i] = props.limits.maxComputeWorkGroupSize[i];
        p->maxGridSize[i] = std::min(props.limits.maxComputeWorkGroupCount[i], uint32_t(INT32_MAX));
    }
    return hipSuccess;
}
namespace {
hipError_t allocate(void** ptr, size_t bytes, hipMemoryType type, unsigned flags) {
    if (!ptr)
        return record(hipErrorInvalidValue);
    *ptr = nullptr;
    if (!bytes) return hipSuccess;
    return lockedWithGuard([&](Runtime& r, auto& guard) {
        if (type == hipMemoryTypeHost) {
            if (auto rc = r.checkUnsafe()) return rc;
        }
        return r.allocate(ptr, bytes, type, flags, &guard);
    });
}
hipError_t release(void* ptr, bool host, bool vmm = false) {
    if (!ptr)
        return hipSuccess;
    return lockedWithGuard([&](Runtime& r, auto& guard) {
        auto it = r.allocations.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == r.allocations.end() || it->second->staging)
            return host || r.resetAddresses.count(uintptr_t(ptr)) ? hipErrorInvalidValue
                                                                  : hipErrorInvalidDevicePointer;
        if (it->second->symbol || it->second->externalOwned) return hipErrorInvalidDevicePointer;
        if ((it->second->type == hipMemoryTypeHost) != host &&
            (host || (it->second->allocationFlags & hipHostMallocMapped)))
            return hipErrorInvalidDevicePointer;
        if (!vmm && !inUserDestructor) {
            if (auto rc = r.checkUnsafe()) return rc;
        }
        if (auto e = aurora::synchronize(r.device))
            return e;
        if (r.graphMemory.count(it->first)) {
            auto rc = r.graphLifetime(ptr, false);
            r.retireGraphMemory();
            return rc;
        }
        if (auto* pool = r.lookupPool(it->second->owner)) {
            pool->reserved -= it->second->reserved;
            pool->used -= it->second->size;
        }
        Runtime::BufferWork work{r, &guard, std::move(it->second)};
        r.allocations.erase(it);
        return hipSuccess;
    });
}
} // namespace
hipError_t aurora::allocateVmm(void** ptr, size_t bytes) {
    // A reservation can gain host access after creation via hipMemSetAccess.
    return lockedWithGuard([&](Runtime& r, auto& guard) {
        return r.allocate(ptr, bytes, hipMemoryTypeDevice, 0, &guard, true);
    });
}
hipError_t hipMalloc(void** ptr, size_t bytes) {
    return allocate(ptr, bytes, hipMemoryTypeDevice, 0);
}
hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* pool, int device) {
    if (!pool) return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidDevice);
    if (auto rc = hipInit(0)) return rc;
    *pool = runtime().defaultPool;
    return hipSuccess;
}
hipError_t hipDeviceGetMemPool(hipMemPool_t* pool, int device) {
    if (!pool) return record(hipErrorInvalidValue);
    if (device) return record(hipErrorInvalidValue);
    if (auto rc = hipInit(0)) return rc;
    return locked([&](Runtime& r) {
        *pool = r.currentPool;
        return hipSuccess;
    });
}
hipError_t hipDeviceSetMemPool(int device, hipMemPool_t pool) {
    if (device) return record(hipErrorInvalidValue);
    if (auto rc = hipInit(0)) return rc;
    return locked([&](Runtime& r) {
        auto* selected = r.lookupPool(pool);
        if (!selected || selected->kind != hipMemAllocationTypePinned) return hipErrorInvalidValue;
        r.currentPool = pool;
        return hipSuccess;
    });
}
namespace {
hipError_t locatePool(hipMemPool_t* out, const hipMemLocation* location, hipMemAllocationType type, bool original) {
    if (!out || !location || location->type != hipMemLocationTypeDevice || location->id ||
        (type != hipMemAllocationTypePinned && type != hipMemAllocationTypeManaged))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (type == hipMemAllocationTypePinned) {
            *out = original ? r.defaultPool : r.currentPool;
            return hipSuccess;
        }
        if (!r.defaultManagedPool) {
            auto handle = aurora::newHandle<hipMemPool_t>();
            r.pools.try_emplace(handle).first->second.kind = type;
            r.defaultManagedPool = handle;
        }
        if (!r.currentManagedPool) r.currentManagedPool = r.defaultManagedPool;
        *out = original ? r.defaultManagedPool : r.currentManagedPool;
        return hipSuccess;
    });
}
} // namespace
hipError_t hipMemGetDefaultMemPool(hipMemPool_t* pool, hipMemLocation* location, hipMemAllocationType type) {
    return locatePool(pool, location, type, true);
}
hipError_t hipMemGetMemPool(hipMemPool_t* pool, hipMemLocation* location, hipMemAllocationType type) {
    return locatePool(pool, location, type, false);
}
hipError_t hipMemSetMemPool(hipMemLocation* location, hipMemAllocationType type, hipMemPool_t pool) {
    if (!location || location->type != hipMemLocationTypeDevice || location->id)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto* selected = r.lookupPool(pool);
        if (!selected || selected->kind != type) return hipErrorInvalidValue;
        (type == hipMemAllocationTypePinned ? r.currentPool : r.currentManagedPool) = pool;
        return hipSuccess;
    });
}
// Sharing a pool needs exportable backing memory, which these buffers do not
// have. Report that only for calls that are otherwise valid.
static bool shareable(hipMemAllocationHandleType type) {
    return type == hipMemHandleTypePosixFileDescriptor || type == hipMemHandleTypeWin32 ||
           type == hipMemHandleTypeWin32Kmt;
}
hipError_t hipMemPoolExportToShareableHandle(void*, hipMemPool_t, hipMemAllocationHandleType, unsigned) {
    // Every pool here was created without a handle type, so none can match.
    return record(hipErrorInvalidValue);
}
hipError_t hipMemPoolImportFromShareableHandle(hipMemPool_t* pool, void* handle,
                                               hipMemAllocationHandleType type, unsigned flags) {
    if (!pool || !handle || flags || !shareable(type)) return record(hipErrorInvalidValue);
    return record(hipErrorNotSupported);
}
hipError_t hipMemPoolExportPointer(hipMemPoolPtrExportData* data, void* ptr) {
    return record(data && ptr ? hipErrorNotSupported : hipErrorInvalidValue);
}
hipError_t hipMemPoolImportPointer(void** ptr, hipMemPool_t pool, hipMemPoolPtrExportData* data) {
    return record(ptr && pool && data ? hipErrorNotSupported : hipErrorInvalidValue);
}

hipError_t hipMemPoolCreate(hipMemPool_t* out, const hipMemPoolProps* props) {
    if (!out || !props) return record(hipErrorInvalidValue);
    *out = nullptr;
    if ((props->allocType != hipMemAllocationTypePinned && props->allocType != hipMemAllocationTypeManaged) ||
        props->location.type != hipMemLocationTypeDevice || props->location.id != 0 ||
        props->win32SecurityAttributes)
        return record(hipErrorInvalidValue);
    for (auto byte : props->reserved)
        if (byte) return record(hipErrorInvalidValue);
    if (props->handleTypes != hipMemHandleTypeNone) return record(hipErrorNotSupported);
    return locked([&](Runtime& r) {
        auto handle = aurora::newHandle<hipMemPool_t>();
        auto& pool = r.pools.try_emplace(handle).first->second;
        pool.limit = props->maxSize;
        pool.kind = props->allocType;
        *out = handle;
        return hipSuccess;
    });
}
hipError_t hipMemPoolDestroy(hipMemPool_t pool) {
    return locked([&](Runtime& r) {
        if (pool == r.defaultPool || (pool && pool == r.defaultManagedPool) || !r.pools.erase(pool))
            return hipErrorInvalidValue;
        if (r.currentPool == pool) r.currentPool = r.defaultPool;
        if (r.currentManagedPool == pool) r.currentManagedPool = r.defaultManagedPool;
        return hipSuccess;
    });
}
hipError_t hipMemPoolGetAccess(hipMemAccessFlags* flags, hipMemPool_t pool, hipMemLocation* location) {
    if (!flags || !location || location->type != hipMemLocationTypeDevice || location->id)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.lookupPool(pool)) return hipErrorInvalidValue;
        *flags = hipMemAccessFlagsProtReadWrite;
        return hipSuccess;
    });
}
hipError_t hipMemPoolSetAccess(hipMemPool_t pool, const hipMemAccessDesc* desc, size_t count) {
    // The owning device always has read/write access. No peers exist.
    if (!desc || !count) return record(hipErrorInvalidValue);
    if (count > 1 || (desc->location.type == hipMemLocationTypeDevice && desc->location.id))
        return record(hipErrorInvalidDevice);
    if (desc->location.type != hipMemLocationTypeDevice || desc->flags != hipMemAccessFlagsProtReadWrite)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        return r.lookupPool(pool) ? hipSuccess : hipErrorInvalidValue;
    });
}
hipError_t hipMemPoolGetAttribute(hipMemPool_t handle, hipMemPoolAttr attr, void* value) {
    if (!value) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto* pool = r.lookupPool(handle);
        if (!pool) return hipErrorInvalidValue;
        uint64_t result;
        switch (attr) {
        case hipMemPoolAttrReleaseThreshold: result = pool->threshold; break;
        case hipMemPoolAttrReservedMemCurrent: result = pool->reserved; break;
        case hipMemPoolAttrReservedMemHigh: result = pool->reservedHigh; break;
        case hipMemPoolAttrUsedMemCurrent: result = pool->used; break;
        case hipMemPoolAttrUsedMemHigh: result = pool->usedHigh; break;
        default: return hipErrorNotSupported;
        }
        std::memcpy(value, &result, sizeof(result));
        return hipSuccess;
    });
}
hipError_t hipMemPoolSetAttribute(hipMemPool_t handle, hipMemPoolAttr attr, void* value) {
    if (!value) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto* pool = r.lookupPool(handle);
        if (!pool) return hipErrorInvalidValue;
        if (attr != hipMemPoolAttrReleaseThreshold && attr != hipMemPoolAttrReservedMemHigh &&
            attr != hipMemPoolAttrUsedMemHigh) return hipErrorNotSupported;
        uint64_t input;
        std::memcpy(&input, value, sizeof(input));
        if (attr == hipMemPoolAttrReleaseThreshold) pool->threshold = input;
        else if (input != 0) return hipErrorInvalidValue;
        else if (attr == hipMemPoolAttrReservedMemHigh) pool->reservedHigh = pool->reserved;
        else pool->usedHigh = pool->used;
        return hipSuccess;
    });
}
hipError_t hipMemPoolTrimTo(hipMemPool_t pool, size_t minimum) {
    return locked([&](Runtime& r) {
        auto* selected = r.lookupPool(pool);
        if (!selected) return hipErrorInvalidValue;
        selected->trim(minimum);
        return hipSuccess;
    });
}
hipError_t hipMallocFromPoolAsync(void** ptr, size_t bytes, hipMemPool_t pool, hipStream_t stream) {
    if (!ptr) return record(hipErrorInvalidValue);
    *ptr = nullptr;
    return lockedWithGuard([&](Runtime& r, auto& guard) {
        return r.allocateAsync(ptr, bytes, pool, stream, guard);
    });
}
hipError_t hipMallocAsync(void** ptr, size_t bytes, hipStream_t stream) {
    if (!ptr) return record(hipErrorInvalidValue);
    *ptr = nullptr;
    return lockedWithGuard([&](Runtime& r, auto& guard) {
        return r.allocateAsync(ptr, bytes, r.currentPool, stream, guard);
    });
}
hipError_t hipFreeAsync(void* ptr, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        if (!ptr) return hipSuccess;
        auto it = r.allocations.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == r.allocations.end() || it->second->symbol ||
            (it->second->type != hipMemoryTypeDevice && !it->second->owner))
            return hipErrorInvalidValue;
        if (r.graphMemory.count(it->first)) {
            auto rc = r.graphLifetime(ptr, false);
            r.retireGraphMemory();
            return rc;
        }
        auto node = r.allocations.extract(it);
        node.mapped()->graphGeneration.reset();
        const auto serial = r.tail(stream);
        r.depend(stream, serial);
        node.key() = serial;
        r.pending.insert(std::move(node));
        return hipSuccess;
    });
}
hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned flags) {
    constexpr auto allowed = hipHostMallocMapped | hipHostMallocPortable | hipHostMallocWriteCombined |
        hipHostMallocNumaUser | hipHostMallocCoherent | hipHostMallocNonCoherent | hipHostMallocUncached;
    if ((flags & ~allowed) || ((flags & hipHostMallocCoherent) && (flags & hipHostMallocNonCoherent)))
        return record(hipErrorInvalidValue);
    return allocate(ptr, bytes, hipMemoryTypeHost, flags);
}
hipError_t hipMallocHost(void** ptr, size_t bytes) { return hipHostMalloc(ptr, bytes); }
hipError_t hipHostAlloc(void** ptr, size_t bytes, unsigned flags) { return hipHostMalloc(ptr, bytes, flags); }
hipError_t hipFreeHost(void* ptr) { return hipHostFree(ptr); }

// An arbitrary caller-owned byte range cannot be bound directly to a Vulkan
// storage buffer. Keep the original address as the HIP pointer and stage only
// kernel arguments that actually reference a registration. CPU copies use
// the original address, including for interior pointers.
hipError_t hipHostRegister(void* ptr, size_t bytes, unsigned flags) {
    constexpr auto allowed = hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterIoMemory |
                             hipHostRegisterReadOnly | hipExtHostRegisterUncached;
    auto base = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || !bytes || bytes > UINTPTR_MAX - base || (flags & ~allowed))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (r.overlaps(base, bytes)) return hipErrorHostMemoryAlreadyRegistered;
        void* mapped{};
        if (auto rc = r.allocate(&mapped, bytes, hipMemoryTypeHost, flags)) return rc;
        auto node = r.allocations.extract(reinterpret_cast<uintptr_t>(mapped));
        node.key() = node.mapped()->key = base;
        r.resetAddresses.erase(base);
        node.mapped()->staging = mapped;
        node.mapped()->data = ptr;
        r.allocations.insert(std::move(node));
        return hipSuccess;
    });
}
static hipError_t unregisterHost(void* ptr, bool vmm) {
    if (!ptr) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.allocations.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == r.allocations.end() || !it->second->staging) return hipErrorHostMemoryNotRegistered;
        if (it->second->signalUse) {
            if (auto rc = r.waitThrough(it->second->signalUse)) return rc;
        }
        if (!vmm) {
            if (auto rc = r.checkUnsafe()) return rc;
        }
        r.allocations.erase(it);
        return hipSuccess;
    });
}
hipError_t hipHostUnregister(void* ptr) { return unregisterHost(ptr, false); }
namespace aurora {
hipError_t unregisterVmm(void* ptr) { return unregisterHost(ptr, true); }
// VMM mapping changes must wait for submitted work, but they are not
// stream operations and do not participate in graph capture.
hipError_t synchronizeVmm() {
    return locked([](Runtime& r) { return r.waitThrough(aurora::submitted()); });
}
hipError_t freeVmm(void* ptr) { return release(ptr, false, true); }
} // namespace aurora

hipError_t hipFree(void* ptr) { return release(ptr, false); }
hipError_t hipHostFree(void* ptr) { return release(ptr, true); }
hipError_t hipMemGetInfo(size_t* available, size_t* total) {
    if (!available) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        if (r.hasBudget) {
            VkPhysicalDeviceMemoryProperties2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            info.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(r.physical, &info);
        }
        // Count the driver's rounded sizes, separately for each heap. The
        // budget extension includes these buffers in its usage estimate.
        VkDeviceSize reserved[VK_MAX_MEMORY_HEAPS]{};
        auto count = [&](const auto& blocks) {
            for (const auto& entry : blocks)
                reserved[entry.second->heap] += entry.second->reserved;
        };
        count(r.allocations);
        count(r.pending);
        for (const auto& entry : r.pools) count(entry.second.idle);
        size_t remaining = 0;
        for (uint32_t i = 0; i < r.memory.memoryHeapCount; ++i) {
            if (!(r.coherentHeaps & (1u << i))) continue;
            auto size = r.memory.memoryHeaps[i].size;
            auto limit = r.hasBudget ? std::min(size, budget.heapBudget[i]) : size;
            auto used = std::max(reserved[i], budget.heapUsage[i]);
            if (limit > used) remaining += limit - used;
        }
        *available = remaining;
        if (total) *total = r.totalGlobalMem;
        return hipSuccess;
    });
}

hipError_t hipDrvPointerGetAttributes(unsigned count, hipPointer_attribute* attributes,
                                       void** data, hipDeviceptr_t ptr) {
    if (!count || !attributes || !data || !ptr) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        const auto* a = r.find(ptr).alloc;
        if (!a) return hipErrorInvalidValue;
        // The driver API uses bool and unsigned results for several
        // attributes, unlike the fields in the runtime attribute struct.
        auto query = [&](unsigned i, bool write) {
            if (!data[i]) return hipErrorInvalidValue;
            auto emit = [&](auto value) {
                if (write) std::memcpy(data[i], &value, sizeof(value));
                return hipSuccess;
            };
            switch (attributes[i]) {
            case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE:
                return emit(a->type == hipMemoryTypeDevice ? hipMemoryTypeDevice : hipMemoryTypeHost);
            case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER: return emit(ptr);
            case HIP_POINTER_ATTRIBUTE_HOST_POINTER:
                return emit(a->type == hipMemoryTypeDevice ? nullptr : ptr);
            case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: return emit(a->syncMemops);
            case HIP_POINTER_ATTRIBUTE_BUFFER_ID: return emit(unsigned(a->id));
            case HIP_POINTER_ATTRIBUTE_IS_MANAGED: return emit(a->type == hipMemoryTypeManaged);
            case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: return emit(0);
            case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR: return emit(reinterpret_cast<void*>(a->key));
            case HIP_POINTER_ATTRIBUTE_RANGE_SIZE:
                if (a->size > UINT32_MAX) return hipErrorNotSupported;
                return emit(unsigned(a->size));
            case HIP_POINTER_ATTRIBUTE_MAPPED: return emit(true);
            case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: return emit(a->owner);
            default: return hipErrorNotSupported;
            }
        };
        // Validate the complete request before publishing any result.
        for (unsigned i = 0; i < count; ++i)
            if (auto rc = query(i, false)) return rc;
        for (unsigned i = 0; i < count; ++i)
            if (auto rc = query(i, true)) return rc;
        return hipSuccess;
    });
}

hipError_t hipPointerSetAttribute(const void* value, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
    if (!value || !ptr || attribute != HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto* a = r.find(ptr).alloc;
        if (!a) return hipErrorInvalidDevicePointer;
        int flag;
        std::memcpy(&flag, value, sizeof(flag));
        a->syncMemops = flag != 0;
        return hipSuccess;
    });
}
hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
    return hipDrvPointerGetAttributes(1, &attribute, &data, ptr);
}

hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attrs, const void* ptr) {
    if (!attrs || !ptr)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto a = r.find(ptr).alloc;
        auto address = const_cast<void*>(ptr);
        *attrs = {a ? a->type : hipMemoryTypeUnregistered,
                  a ? 0 : -1,
                  a ? address : nullptr,
                  a && a->type == hipMemoryTypeDevice ? nullptr : address,
                  a && a->type == hipMemoryTypeManaged,
                  a ? a->allocationFlags : 0};
        return hipSuccess;
    });
}
hipError_t hipHostGetDevicePointer(void** device, void* host, unsigned flags) {
    if (!device || flags)
        return record(hipErrorInvalidValue);
    hipPointerAttribute_t info;
    if (auto e = hipPointerGetAttributes(&info, host))
        return e;
    if (info.type != hipMemoryTypeHost)
        return record(hipErrorInvalidValue);
    *device = info.devicePointer;
    return hipSuccess;
}
hipError_t hipHostGetFlags(unsigned* flags, void* ptr) {
    if (!flags)
        return record(hipErrorInvalidValue);
    hipPointerAttribute_t info;
    if (auto e = hipPointerGetAttributes(&info, ptr))
        return e;
    if (info.type != hipMemoryTypeHost)
        return record(hipErrorInvalidValue);
    *flags = info.allocationFlags;
    return hipSuccess;
}
hipError_t hipMemGetAddressRange(void** base, size_t* size, void* ptr) {
    return locked([&](Runtime& r) {
        auto a = r.find(ptr).alloc;
        if (!a)
            return hipErrorNotFound;
        if (base)
            *base = reinterpret_cast<void*>(a->key);
        if (size)
            *size = a->size;
        return hipSuccess;
    });
}
namespace {
struct ManagedRange {
    Hints* hints{};
    uintptr_t first{}, end{};
    bool resolve(Runtime& r, const void* ptr, size_t bytes) {
        auto span = r.find(ptr);
        if (!bytes || bytes > span.remaining || span.alloc->type != hipMemoryTypeManaged)
            return false;
        static const auto page = static_cast<uintptr_t>(getpagesize());
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        first = addr / page;
        end = (addr + bytes - 1) / page + 1;
        hints = &span.alloc->hints;
        return true;
    }

    static Advice at(const Hints& map, uintptr_t page) {
        auto it = map.upper_bound(page);
        return it == map.begin() ? Advice{} : std::prev(it)->second;
    }

    template<class F> void update(Hints& map, F change) const {
        auto stop = map.emplace(end, at(map, end)).first;
        auto it = map.emplace(first, at(map, first)).first;
        Advice prior = it == map.begin() ? Advice{} : std::prev(it)->second;
        while (it != stop) {
            change(it->second);
            if (prior == it->second) it = map.erase(it);
            else prior = (it++)->second;
        }
        if (stop->second == prior) map.erase(stop);
    }

    Advice common() const {
        Advice value = at(*hints, first);
        for (auto it = hints->upper_bound(first); it != hints->end() && it->first < end; ++it) {
            const auto& next = it->second;
            value.readMostly &= next.readMostly;
            value.access &= next.access;
            if (value.preferred != next.preferred) value.preferred = hipInvalidDeviceId;
            if (value.prefetch != next.prefetch) value.prefetch = hipInvalidDeviceId;
        }
        return value;
    }
};

int destination(hipMemLocation loc) {
    if (loc.type == hipMemLocationTypeHost) return hipCpuDeviceId;
    return loc.type == hipMemLocationTypeDevice && loc.id == 0 ? 0 : hipInvalidDeviceId;
}
} // namespace

hipError_t hipMemAdvise(const void* ptr, size_t bytes, hipMemoryAdvise advice, int device) {
    return locked([&](Runtime& r) {
        ManagedRange range;
        if (!range.resolve(r, ptr, bytes)) return hipErrorInvalidValue;
        if (advice == hipMemAdviseSetCoarseGrain || advice == hipMemAdviseUnsetCoarseGrain)
            return hipErrorNotSupported;
        if (advice < hipMemAdviseSetReadMostly || advice > hipMemAdviseUnsetAccessedBy)
            return hipErrorInvalidValue;
        if ((advice == hipMemAdviseSetPreferredLocation || advice == hipMemAdviseSetAccessedBy ||
             advice == hipMemAdviseUnsetAccessedBy) && device != 0 && device != hipCpuDeviceId)
            return hipErrorInvalidDevice;
        const unsigned bit = device == hipCpuDeviceId ? 2u : 1u;
        range.update(*range.hints, [&](Advice& a) {
            switch (advice) {
            case hipMemAdviseSetReadMostly: a.readMostly = true; break;
            case hipMemAdviseUnsetReadMostly: a.readMostly = false; break;
            case hipMemAdviseSetPreferredLocation: a.preferred = device; break;
            case hipMemAdviseUnsetPreferredLocation: a.preferred = hipInvalidDeviceId; break;
            case hipMemAdviseSetAccessedBy: a.access |= bit; break;
            case hipMemAdviseUnsetAccessedBy: a.access &= ~bit; break;
            default: break;
            }
        });
        return hipSuccess;
    });
}
hipError_t hipMemAdvise_v2(const void* ptr, size_t bytes, hipMemoryAdvise advice, hipMemLocation loc) {
    return hipMemAdvise(ptr, bytes, advice, destination(loc));
}

hipError_t hipMemPrefetchAsync(const void* ptr, size_t bytes, int device, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        ManagedRange range;
        if (!range.resolve(r, ptr, bytes)) return hipErrorInvalidValue;
        if (device != 0 && device != hipCpuDeviceId) return hipErrorInvalidDevice;
        // Both destinations already have access. Record the request now,
        // leaving the stream's existing completion boundary intact.
        range.update(*range.hints, [device](Advice& a) { a.prefetch = device; });
        return hipSuccess;
    });
}
hipError_t hipMemPrefetchAsync_v2(const void* ptr, size_t bytes, hipMemLocation loc,
                                  unsigned flags, hipStream_t stream) {
    if (flags) return record(hipErrorInvalidValue);
    return hipMemPrefetchAsync(ptr, bytes, destination(loc), stream);
}

hipError_t hipMemPrefetchBatchAsync(void** ptrs, size_t* sizes, size_t count,
                                    hipMemLocation* locations, size_t* indices, size_t locationCount,
                                    unsigned long long flags, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        if (flags || !ptrs || !sizes || !locations || !indices || !locationCount ||
            locationCount > count || indices[0]) return hipErrorInvalidValue;
        // Each index starts a run of ranges. Stage each affected allocation
        // once so a bad later range cannot publish a partial batch.
        std::map<Hints*, Hints> staged;
        for (size_t j = 0; j < locationCount; ++j) {
            size_t stop = j + 1 < locationCount ? indices[j + 1] : count;
            if (stop <= indices[j] || stop > count) return hipErrorInvalidValue;
            int device = destination(locations[j]);
            if (device == hipInvalidDeviceId) return hipErrorInvalidDevice;
            for (size_t i = indices[j]; i < stop; ++i) {
                ManagedRange range;
                if (!range.resolve(r, ptrs[i], sizes[i])) return hipErrorInvalidValue;
                auto& map = staged.try_emplace(range.hints, *range.hints).first->second;
                range.update(map, [device](Advice& a) { a.prefetch = device; });
            }
        }
        for (auto& entry : staged) entry.first->swap(entry.second);
        return hipSuccess;
    });
}

hipError_t hipMemRangeGetAttributes(void** data, size_t* sizes, hipMemRangeAttribute* attrs,
                                     size_t count, const void* ptr, size_t bytes) {
    return locked([&](Runtime& r) {
        ManagedRange range;
        if (!count || !data || !sizes || !attrs || !range.resolve(r, ptr, bytes))
            return hipErrorInvalidValue;
        for (size_t i = 0; i < count; ++i) {
            if (!data[i] || !sizes[i] || sizes[i] % sizeof(int) ||
                (attrs[i] != hipMemRangeAttributeAccessedBy && sizes[i] != sizeof(int)))
                return hipErrorInvalidValue;
            if ((attrs[i] < hipMemRangeAttributeReadMostly || attrs[i] > hipMemRangeAttributeLastPrefetchLocation)
                && attrs[i] != hipMemRangeAttributeCoherencyMode) return hipErrorInvalidValue;
        }
        Advice a = range.common();
        for (size_t i = 0; i < count; ++i) {
            int value = hipInvalidDeviceId;
            switch (attrs[i]) {
            case hipMemRangeAttributeReadMostly: value = a.readMostly; break;
            case hipMemRangeAttributePreferredLocation: value = a.preferred; break;
            case hipMemRangeAttributeLastPrefetchLocation: value = a.prefetch; break;
            case hipMemRangeAttributeCoherencyMode: value = hipMemRangeCoherencyModeFineGrain; break;
            case hipMemRangeAttributeAccessedBy: {
                auto out = static_cast<unsigned char*>(data[i]);
                unsigned mask = a.access;
                for (size_t j = 0; j < sizes[i]; j += sizeof(int)) {
                    value = mask & 1 ? 0 : mask & 2 ? hipCpuDeviceId : hipInvalidDeviceId;
                    mask &= mask - 1;
                    std::memcpy(out + j, &value, sizeof(value));
                }
                continue;
            }
            }
            std::memcpy(data[i], &value, sizeof(value));
        }
        return hipSuccess;
    });
}
hipError_t hipMemRangeGetAttribute(void* data, size_t size, hipMemRangeAttribute attr,
                                    const void* ptr, size_t bytes) {
    return hipMemRangeGetAttributes(&data, &size, &attr, 1, ptr, bytes);
}

hipError_t hipMallocManaged(void** ptr, size_t bytes, unsigned flags) {
    // Keep the CPU mapping as the HIP pointer. Wrappers translate it when
    // packing physical shader addresses. Host access still requires completion.
    if (flags != hipMemAttachGlobal && flags != hipMemAttachHost)
        return record(hipErrorInvalidValue);
    return allocate(ptr, bytes, hipMemoryTypeManaged, flags);
}
hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
    if (!ptr || !pitch || width > SIZE_MAX - 127)
        return record(hipErrorInvalidValue);
    size_t stride = (width + 127) & ~size_t(127);
    if (stride && height > SIZE_MAX / stride)
        return record(hipErrorOutOfMemory);
    *pitch = stride;
    if (auto rc = hipMalloc(ptr, stride * height)) return rc;
    if (!*ptr) return hipSuccess;
    return locked([&](Runtime& r) {
        if (auto d = r.find(*ptr); d.alloc) {
            d.alloc->pitchedWidth = width;
            d.alloc->pitchedHeight = height;
        }
        return hipSuccess;
    });
}

namespace {
bool fitsRows(size_t pitch, size_t width, size_t height, Runtime::Span span) {
    size_t limit = span.alloc ? span.remaining : SIZE_MAX;
    return width <= pitch && width <= limit && height - 1 <= (limit - width) / pitch;
}
// ROCm reports a row wider than its pitch separately from a region that
// leaves its allocation. The latter takes precedence.
hipError_t checkPitch(Runtime& r, const void* dst, size_t dpitch, const void* src, size_t spitch,
                      size_t width, size_t height) {
    if (width <= dpitch && width <= spitch) return hipSuccess;
    auto inside = [&](const void* ptr, size_t pitch) {
        auto span = r.find(ptr);
        return !span.alloc || (width <= span.remaining &&
                               (!pitch || height - 1 <= (span.remaining - width) / pitch));
    };
    return inside(dst, dpitch) && inside(src, spitch) ? hipErrorInvalidPitchValue : hipErrorInvalidValue;
}

#if defined(__x86_64__)
// Ordinary loads from write-combined memory fetch a few bytes at a time.
// Streaming loads fetch whole lines and are over ten times faster.
__attribute__((target("sse4.1"))) void streamRow(char* dst, const char* src, size_t bytes) {
    const size_t head = std::min(bytes, -reinterpret_cast<uintptr_t>(src) & 15);
    std::memcpy(dst, src, head);
    _mm_mfence();
    size_t i = head;
    for (; i + 16 <= bytes; i += 16)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<char*>(src + i))));
    std::memcpy(dst + i, src + i, bytes - i);
}
#endif
void copyRow(void* dst, const void* src, size_t bytes, const Allocation* source) {
#if defined(__x86_64__)
    static const bool streaming = __builtin_cpu_supports("sse4.1");
    const auto d = reinterpret_cast<uintptr_t>(dst), from = reinterpret_cast<uintptr_t>(src);
    if (source && source->uncached && streaming && bytes >= 64 && (d + bytes <= from || from + bytes <= d))
        return streamRow(static_cast<char*>(dst), static_cast<const char*>(src), bytes);
#else
    (void)source;
#endif
    std::memmove(dst, src, bytes);
}

// A synchronous copy within device memory need not wait for the device. Use
// the host while the queue is idle, and otherwise queue behind pending work.
bool defersCopy(Runtime& r, Runtime::Span d, Runtime::Span s) {
    if ((d.alloc && !d.alloc->data) || (s.alloc && !s.alloc->data))
        return true;
    auto device = [](Runtime::Span x) {
        return x.alloc && x.alloc->type == hipMemoryTypeDevice && !x.alloc->staging && !x.alloc->syncMemops;
    };
    return device(d) && device(s) && aurora::query(r.device) == hipErrorNotReady;
}
bool copiesWords(Runtime::Span d, size_t dpitch, Runtime::Span s, size_t spitch, size_t width, size_t height) {
    const size_t pitches = height > 1 ? dpitch | spitch : 0;
    return d.alloc && s.alloc && !d.alloc->staging && !s.alloc->staging &&
           !((d.offset | s.offset | width | pitches) & 3) &&
           (d.alloc != s.alloc || d.offset + (height - 1) * dpitch + width <= s.offset ||
            s.offset + (height - 1) * spitch + width <= d.offset);
}
// Only called after both endpoints qualify for a Vulkan buffer copy.
// Explicit host copies keep their ordinary per-launch behavior.
bool graphDeviceCopy(hipMemcpyKind kind) {
    return kind == hipMemcpyDefault || kind == hipMemcpyDeviceToDevice ||
           kind == hipMemcpyDeviceToDeviceNoCU;
}

hipError_t validateCopy(Runtime::Span d, Runtime::Span s, hipMemcpyKind kind) {
    // Host-mapped and managed storage can participate on either side.
    auto host = [](Runtime::Span span) {
        return !span.alloc || span.alloc->type != hipMemoryTypeDevice;
    };
    if (!d.alloc && !s.alloc && (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToHost))
        return hipErrorInvalidValue;
    if (d.alloc && d.alloc->readOnly)
        return hipErrorNotPermitted;
    bool valid = false;
    switch (kind) {
    case hipMemcpyDefault:
        valid = true;
        break;
    case hipMemcpyHostToDevice:
        valid = d.alloc && host(s);
        break;
    case hipMemcpyDeviceToHost:
        valid = host(d) && s.alloc;
        break;
    case hipMemcpyDeviceToDeviceNoCU:
    case hipMemcpyDeviceToDevice:
        valid = d.alloc && s.alloc;
        break;
    case hipMemcpyHostToHost:
        valid = host(d) && host(s);
        break;
    }
    return valid ? hipSuccess : hipErrorInvalidMemcpyDirection;
}
} // namespace

hipError_t hipMalloc3D(hipPitchedPtr* dst, hipExtent e) {
    if (!dst || (e.height && e.depth > SIZE_MAX / e.height))
        return record(hipErrorInvalidValue);
    hipPitchedPtr result{nullptr, 0, e.width, e.height};
    auto rc = hipMallocPitch(&result.ptr, &result.pitch, e.width, e.height * e.depth);
    if (rc == hipSuccess) *dst = result;
    return rc;
}

namespace {
struct Volume {
    Runtime::Span span{};
    char* data{};
    size_t pitch{}, slice{}, end{};

    // Validate the last byte before touching any row. Positions are relative
    // to the supplied subview, while graph descriptors use allocation offsets.
    bool bind(Runtime& r, hipPitchedPtr p, hipPos pos, hipExtent e) {
        // A single plane needs no slice height.
        if (!p.ysize && !pos.z && e.depth == 1 && pos.y <= SIZE_MAX - e.height) p.ysize = pos.y + e.height;
        if (!p.ptr || p.xsize > p.pitch || pos.x > p.xsize || e.width > p.xsize - pos.x ||
            pos.y > p.ysize || e.height > p.ysize - pos.y || p.ysize > SIZE_MAX / p.pitch)
            return false;
        pitch = p.pitch;
        slice = pitch * p.ysize;
        span = r.find(p.ptr);
        size_t limit = span.alloc ? span.remaining : UINTPTR_MAX - uintptr_t(p.ptr);
        const size_t row = pos.y * pitch + pos.x;
        const size_t tail = row + (e.height - 1) * pitch + e.width;
        if (tail > limit || pos.z > (limit - tail) / slice ||
            e.depth - 1 > (limit - tail) / slice - pos.z)
            return false;
        end = span.offset + (pos.z + e.depth - 1) * slice + tail;
        size_t start = pos.z * slice + row;
        span.offset += start;
        data = span.alloc ? (span.alloc->data ? span.host() : nullptr)
                          : static_cast<char*>(p.ptr) + start;
        return true;
    }
    bool aligned(hipExtent e) const {
        return !(span.alloc && span.alloc->staging) && !(span.offset % 4 || (e.height > 1 && pitch % 4) || (e.depth > 1 && slice % 4));
    }
};

// Fill regions that a Vulkan word transfer cannot address.
void prepareHostFill(Command& command, char* dst, size_t pitch, size_t bytes, size_t height, unsigned word) {
    // The word repeats every four bytes from the start of each row.
    command.run = [=](Runtime& ctx, aurora::CompiledGraph*) {
        if (auto rc = aurora::synchronize(ctx.device)) return rc;
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < bytes; x += sizeof(word))
                std::memcpy(dst + y * pitch + x, &word, std::min(bytes - x, sizeof(word)));
        return hipSuccess;
    };
}

// Pageable and unaligned regions require a host copy. Keep caller-owned
// storage live through replay and validate mapped allocation generations.
void prepareHostCopy(Graph& graph, Command& cmd, const hipMemcpy3DParms& p, Volume d, Volume s) {
    if (d.span.alloc) graph.remember(cmd, d.span.alloc);
    if (s.span.alloc) graph.remember(cmd, s.span.alloc);
    cmd.params = std::make_shared<NodeParams>(p);
    cmd.run = [d, s, e = p.extent](Runtime& ctx, aurora::CompiledGraph*) {
        if (auto rc = aurora::synchronize(ctx.device)) return rc;
        for (size_t z = 0; z < e.depth; ++z)
            for (size_t y = 0; y < e.height; ++y)
                copyRow(d.data + z * d.slice + y * d.pitch,
                        s.data + z * s.slice + y * s.pitch, e.width, s.span.alloc);
        return hipSuccess;
    };
}

hipError_t stageUnmappedCopy(Runtime& r, Runtime::Span d, void* dst, size_t dpitch, size_t dslice,
                             Runtime::Span s, const void* src, size_t spitch, size_t sslice,
                             size_t width, size_t height, size_t depth) {
    if (d.alloc && s.alloc && !copiesWords(d, dpitch, s, spitch, width, height))
        return hipErrorNotSupported;
    if ((height > 1 && width > SIZE_MAX / height) ||
        (depth > 1 && width * height > SIZE_MAX / depth))
        return hipErrorOutOfMemory;
    const size_t total = width * height * depth;
    auto stage = std::make_unique<Allocation>(r.device);
    stage->size = total;
    stage->type = hipMemoryTypeHost;
    VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bc.size = (total + 3) & ~VkDeviceSize(3);
    bc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf{};
    if (vkCreateBuffer(r.device, &bc, nullptr, &buf)) return hipErrorOutOfMemory;
    stage->buffer = buf;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(r.device, buf, &req);
    if (auto e = r.mapBuffer(*stage, req)) return e;
    const size_t plane = width * height;
    if (d.alloc && !d.alloc->data) {
        const char* from = s.alloc ? s.host() : static_cast<const char*>(src);
        if (!from) return hipErrorNotSupported;
        if (s.alloc) {
            if (auto e = aurora::synchronize(r.device)) return e;
        }
        for (size_t z = 0; z < depth; ++z)
            for (size_t row = 0; row < height; ++row)
                std::memmove(static_cast<char*>(stage->data) + z * plane + row * width,
                             from + z * sslice + row * spitch, width);
        if (auto e = aurora::transfer(r.device, r.queue, r.family, d.alloc->buffer, d.offset,
                                      stage->buffer, 0, width, 0, height, dpitch, width,
                                      depth, dslice, plane, nullptr, d.alloc->externalOwned, false))
            return e;
        return aurora::synchronize(r.device);
    }
    char* to = d.alloc ? d.host() : static_cast<char*>(dst);
    if (!to) return hipErrorNotSupported;
    if (auto e = aurora::transfer(r.device, r.queue, r.family, stage->buffer, 0,
                                  s.alloc->buffer, s.offset, width, 0, height, width, spitch,
                                  depth, plane, sslice, nullptr, false, s.alloc->externalOwned))
        return e;
    if (auto e = aurora::synchronize(r.device)) return e;
    for (size_t z = 0; z < depth; ++z)
        for (size_t row = 0; row < height; ++row)
            std::memmove(to + z * dslice + row * dpitch,
                         static_cast<const char*>(stage->data) + z * plane + row * width, width);
    return hipSuccess;
}

hipError_t volumeTransfer(hipMemcpy3DParms p, bool fill, int value, bool async, hipStream_t stream) {
    if (p.srcArray || p.dstArray) {
        if (auto rc = aurora::resolveArrayCopy(p)) return record(rc);
    }
    return locked([&](Runtime& r) {
        if (async) {
            if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
            if (auto rc = r.checkCapture(stream)) return rc;
        }
        auto e = p.extent;
        if (!e.width || !e.height || !e.depth) return hipSuccess;
        Volume d, s;
        if (!fill && p.dstPtr.ptr && !p.dstArray && e.width > p.dstPtr.pitch) return hipErrorInvalidPitchValue;
        if (!fill && p.srcPtr.ptr && !p.srcArray && e.width > p.srcPtr.pitch) return hipErrorInvalidPitchValue;
        if (!d.bind(r, p.dstPtr, p.dstPos, e)) return hipErrorInvalidValue;
        if (fill) {
            if (!d.span.alloc) return hipErrorInvalidValue;
            if (d.span.alloc->readOnly) return hipErrorNotPermitted;
        } else {
            if (!s.bind(r, p.srcPtr, p.srcPos, e)) return hipErrorInvalidValue;
            if (auto rc = validateCopy(d.span, s.span, p.kind)) return rc;
        }
        if (!async && !r.captures.empty()) {
            if (auto rc = r.checkImplicit()) return rc;
        }
        const bool deferred = !async && !fill && defersCopy(r, d.span, s.span);
        if ((async || deferred) && d.span.alloc && d.aligned(e) && e.width % 4 == 0 &&
            (fill || (s.span.alloc && s.aligned(e) &&
                      (s.span.alloc != d.span.alloc || s.end <= d.span.offset || d.end <= s.span.offset)))) {
            auto submit = [=](Runtime& ctx, aurora::CompiledGraph* recording = nullptr) {
                return aurora::transfer(ctx.device, ctx.queue, ctx.family, d.span.alloc->buffer,
                    d.span.offset, fill ? VK_NULL_HANDLE : s.span.alloc->buffer, s.span.offset,
                    e.width, (value & 255u) * 0x01010101u, e.height, d.pitch, s.pitch,
                    e.depth, d.slice, s.slice, recording, d.span.alloc->externalOwned,
                    fill ? false : s.span.alloc->externalOwned);
            };
            if (r.capture) {
                r.capture->data->commands.emplace_back(fill ? hipGraphNodeTypeMemset : hipGraphNodeTypeMemcpy, submit);
                auto& cmd = r.capture->data->commands.back();
                cmd.gpuOnly = fill || graphDeviceCopy(p.kind);
                if (!fill) cmd.params = std::make_shared<NodeParams>(p);
                else if (e.depth == 1 || e.height == p.dstPtr.ysize)
                    cmd.params = std::make_shared<NodeParams>(hipMemsetParams{
                        reinterpret_cast<void*>(d.span.alloc->key + d.span.offset), 1, e.height * e.depth, d.pitch, unsigned(value) & 255u, e.width});
                r.capture->data->remember(cmd, d.span.alloc);
                if (!fill) r.capture->data->remember(r.capture->data->commands.back(), s.span.alloc);
                return hipSuccess;
            }
            auto rc = submit(r);
            if (!rc) r.mark(async ? stream : nullptr);
            return rc;
        }
        if ((d.span.alloc && !d.span.alloc->data) || (!fill && s.span.alloc && !s.span.alloc->data)) {
            if (fill || r.capture) return hipErrorNotSupported;
            return stageUnmappedCopy(r, d.span, d.data, d.pitch, d.slice,
                                     s.span, s.data, s.pitch, s.slice,
                                     e.width, e.height, e.depth);
        }
        if (r.capture) {
            auto& graph = *r.capture->data;
            if (fill) {
                auto& cmd = graph.commands.emplace_back(hipGraphNodeTypeMemset, nullptr);
                graph.remember(cmd, d.span.alloc);
                cmd.run = [=](Runtime& ctx, aurora::CompiledGraph*) {
                    if (auto rc = aurora::synchronize(ctx.device)) return rc;
                    for (size_t z = 0; z < e.depth; ++z)
                        for (size_t y = 0; y < e.height; ++y)
                            std::memset(d.data + z * d.slice + y * d.pitch, value, e.width);
                    return hipSuccess;
                };
                return hipSuccess;
            }
            auto& cmd = graph.commands.emplace_back(hipGraphNodeTypeMemcpy, nullptr);
            prepareHostCopy(graph, cmd, p, d, s);
            return hipSuccess;
        }
        if (auto rc = aurora::synchronize(r.device)) return rc;
        for (size_t z = 0; z < e.depth; ++z)
            for (size_t y = 0; y < e.height; ++y) {
                char* dst = d.data + z * d.slice + y * d.pitch;
                if (fill) std::memset(dst, value, e.width);
                else copyRow(dst, s.data + z * s.slice + y * s.pitch, e.width, s.span.alloc);
            }
        return hipSuccess;
    });
}
} // namespace

// Driver descriptors use separate host and device fields. Normalize once so
// range checks, stream ordering and captured parameters match runtime copies.
template<class Copy>
static hipError_t driverParams(const Copy* c, hipMemcpy3DParms& p) {
    if (!c) return record(hipErrorInvalidValue);
    p.extent = {c->WidthInBytes, c->Height, 1};
    p.srcPos = {c->srcXInBytes, c->srcY, 0};
    p.dstPos = {c->dstXInBytes, c->dstY, 0};
    if constexpr (std::is_same_v<Copy, HIP_MEMCPY3D>) {
        if (c->srcLOD || c->dstLOD) return record(hipErrorInvalidValue);
        p.extent.depth = c->Depth;
        p.srcPos.z = c->srcZ;
        p.dstPos.z = c->dstZ;
        p.srcPtr.ysize = c->srcHeight;
        p.dstPtr.ysize = c->dstHeight;
    }
    auto endpoint = [&](hipPitchedPtr& ptr, hipPos pos, hipMemoryType type,
                        const void* host, void* device, size_t pitch) {
        switch (type) {
        case hipMemoryTypeHost: ptr.ptr = const_cast<void*>(host); break;
        case hipMemoryTypeDevice: ptr.ptr = device; break;
        case hipMemoryTypeUnified:
        case hipMemoryTypeManaged: ptr.ptr = device ? device : const_cast<void*>(host); break;
        default: return hipErrorInvalidValue;
        }
        if (ptr.ptr && pitch < p.extent.width) return hipErrorInvalidValue;
        ptr.pitch = ptr.xsize = pitch;
        // A zero slice height describes tightly packed planes at z=0.
        if (!ptr.ysize && !pos.z) {
            if (pos.y > SIZE_MAX - p.extent.height) return hipErrorInvalidValue;
            ptr.ysize = pos.y + p.extent.height;
        }
        return hipSuccess;
    };
    if (c->srcMemoryType == hipMemoryTypeArray) {
        if (!c->srcArray) return record(c->srcDevice ? hipErrorNotSupported : hipErrorInvalidValue);
        p.srcArray = c->srcArray;
    } else if (auto rc = endpoint(p.srcPtr, p.srcPos, c->srcMemoryType, c->srcHost, c->srcDevice,
                           c->srcPitch)) return record(rc);
    if (c->dstMemoryType == hipMemoryTypeArray) {
        if (!c->dstArray) return record(hipErrorInvalidValue);
        p.dstArray = c->dstArray;
    } else if (auto rc = endpoint(p.dstPtr, p.dstPos, c->dstMemoryType, c->dstHost, c->dstDevice,
                           c->dstPitch)) return record(rc);
    bool fromHost = c->srcMemoryType == hipMemoryTypeHost;
    bool toHost = c->dstMemoryType == hipMemoryTypeHost;
    p.kind = fromHost ? (toHost ? hipMemcpyHostToHost : hipMemcpyHostToDevice)
                      : (toHost ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice);
    if (c->srcMemoryType == hipMemoryTypeUnified || c->dstMemoryType == hipMemoryTypeUnified ||
        c->srcMemoryType == hipMemoryTypeManaged || c->dstMemoryType == hipMemoryTypeManaged)
        p.kind = hipMemcpyDefault;
    if (p.srcArray || p.dstArray) return record(aurora::resolveDriverArrayCopy(p));
    return hipSuccess;
}

template<class Copy>
static hipError_t driverCopy(const Copy* c, bool async, hipStream_t stream) {
    hipMemcpy3DParms p{};
    if (auto rc = driverParams(c, p)) return rc;
    return volumeTransfer(p, false, 0, async, stream);
}

hipError_t hipMemcpyParam2D(const hip_Memcpy2D* c) { return driverCopy(c, false, nullptr); }
hipError_t hipDrvMemcpy2DUnaligned(const hip_Memcpy2D* c) { return hipMemcpyParam2D(c); }
hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* c, hipStream_t stream) {
    return driverCopy(c, true, stream);
}
hipError_t hipDrvMemcpy3D(const HIP_MEMCPY3D* c) { return driverCopy(c, false, nullptr); }
hipError_t hipDrvMemcpy3DAsync(const HIP_MEMCPY3D* c, hipStream_t stream) {
    return driverCopy(c, true, stream);
}

hipError_t hipMemcpy3D(const hipMemcpy3DParms* p) {
    return p ? volumeTransfer(*p, false, 0, false, nullptr) : record(hipErrorInvalidValue);
}
hipError_t hipMemcpy3DAsync(const hipMemcpy3DParms* p, hipStream_t stream) {
    return p ? volumeTransfer(*p, false, 0, true, stream) : record(hipErrorInvalidValue);
}
hipError_t hipMemset3D(hipPitchedPtr dst, int value, hipExtent extent) {
    hipMemcpy3DParms p{};
    p.dstPtr = dst;
    p.extent = extent;
    return volumeTransfer(p, true, value, false, nullptr);
}
hipError_t hipMemset3DAsync(hipPitchedPtr dst, int value, hipExtent extent, hipStream_t stream) {
    hipMemcpy3DParms p{};
    p.dstPtr = dst;
    p.extent = extent;
    return volumeTransfer(p, true, value, true, stream);
}

hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                       size_t height, hipMemcpyKind kind) {
    if (!width || !height)
        return hipSuccess;
    if (!dst || !src)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (auto rc = checkPitch(r, dst, dpitch, src, spitch, width, height)) return rc;
        if (auto rc = aurora::resolveVmmRows(dst, dpitch, width, height, true))
            return rc;
        if (auto rc = aurora::resolveVmmRows(src, spitch, width, height, false))
            return rc;
        auto d = r.find(dst), s = r.find(src);
        if (!fitsRows(dpitch, width, height, d) || !fitsRows(spitch, width, height, s))
            return hipErrorInvalidValue;
        if (auto e = validateCopy(d, s, kind))
            return e;
        if (height > 1 && (!d.alloc || !s.alloc)) {
            if (auto rc = r.checkUnsafe()) return rc;
        }
        if (auto rc = r.checkImplicit()) return rc;
        if (copiesWords(d, dpitch, s, spitch, width, height) && defersCopy(r, d, s)) {
            auto e = aurora::transfer(r.device, r.queue, r.family, d.alloc->buffer, d.offset,
                                      s.alloc->buffer, s.offset, width, 0, height, dpitch, spitch,
                                      1, 0, 0, nullptr, d.alloc->externalOwned, s.alloc->externalOwned);
            if (!e) r.mark(nullptr);
            return e;
        }
        // Unmapped external buffers (e.g. read-only dma-bufs) have no CPU mapping;
        // stage host transfers through a temporary mapped buffer.
        if ((d.alloc && !d.alloc->data) || (s.alloc && !s.alloc->data))
            return stageUnmappedCopy(r, d, dst, dpitch, 0, s, src, spitch, 0, width, height, 1);
        // A device pointer can be written indirectly from any stream. The
        // coherent mapping needs only producer completion, no staging copy.
        if (auto e = aurora::synchronize(r.device))
            return e;
        for (size_t row = 0; row < height; ++row)
            copyRow(d.host(dst) + row * dpitch, s.host(src) + row * spitch, width, s.alloc);
        return hipSuccess;
    });
}
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    return hipMemcpy2D(dst, bytes, src, bytes, bytes, 1, kind);
}
hipError_t hipDeviceSynchronize() {
    return locked([](Runtime& r) {
        if (auto rc = r.checkUnsafe()) return rc;
        return r.waitThrough(aurora::submitted());
    });
}
hipError_t hipPeekAtLastError() { return last; }
hipError_t hipGetLastError() { return std::exchange(last, hipSuccess); }
hipError_t hipExtGetLastError() { return hipGetLastError(); }

namespace {
// ROCm aliases several error numbers. Use the canonical spelling for both
// the driver and runtime interfaces, including for unknown numeric codes.
struct ErrorInfo { const char* name; const char* description; };
ErrorInfo errorInfo(hipError_t error) {
#define HIP_ERROR(code, text) case code: return {#code, text}
    switch (error) {
    HIP_ERROR(hipSuccess, "no error");
    HIP_ERROR(hipErrorInvalidValue, "invalid argument");
    HIP_ERROR(hipErrorOutOfMemory, "out of memory");
    HIP_ERROR(hipErrorNotInitialized, "initialization error");
    HIP_ERROR(hipErrorDeinitialized, "driver shutting down");
    HIP_ERROR(hipErrorProfilerDisabled, "profiler disabled while using external profiling tool");
    HIP_ERROR(hipErrorProfilerNotInitialized, "profiler is not initialized");
    HIP_ERROR(hipErrorProfilerAlreadyStarted, "profiler already started");
    HIP_ERROR(hipErrorProfilerAlreadyStopped, "profiler already stopped");
    HIP_ERROR(hipErrorInvalidConfiguration, "invalid configuration argument");
    HIP_ERROR(hipErrorInvalidPitchValue, "invalid pitch argument");
    HIP_ERROR(hipErrorInvalidSymbol, "invalid device symbol");
    HIP_ERROR(hipErrorInvalidDevicePointer, "invalid device pointer");
    HIP_ERROR(hipErrorInvalidMemcpyDirection, "invalid copy direction for memcpy");
    HIP_ERROR(hipErrorInsufficientDriver, "driver version is insufficient for runtime version");
    HIP_ERROR(hipErrorMissingConfiguration, "__global__ function call is not configured");
    HIP_ERROR(hipErrorPriorLaunchFailure, "unspecified launch failure in prior launch");
    HIP_ERROR(hipErrorInvalidDeviceFunction, "invalid device function");
    HIP_ERROR(hipErrorNoDevice, "no ROCm-capable device is detected");
    HIP_ERROR(hipErrorInvalidDevice, "invalid device ordinal");
    HIP_ERROR(hipErrorInvalidImage, "device kernel image is invalid");
    HIP_ERROR(hipErrorInvalidContext, "invalid device context");
    HIP_ERROR(hipErrorContextAlreadyCurrent, "context is already current context");
    HIP_ERROR(hipErrorMapFailed, "mapping of buffer object failed");
    HIP_ERROR(hipErrorUnmapFailed, "unmapping of buffer object failed");
    HIP_ERROR(hipErrorArrayIsMapped, "array is mapped");
    HIP_ERROR(hipErrorAlreadyMapped, "resource already mapped");
    HIP_ERROR(hipErrorNoBinaryForGpu, "no kernel image is available for execution on the device");
    HIP_ERROR(hipErrorAlreadyAcquired, "resource already acquired");
    HIP_ERROR(hipErrorNotMapped, "resource not mapped");
    HIP_ERROR(hipErrorNotMappedAsArray, "resource not mapped as array");
    HIP_ERROR(hipErrorNotMappedAsPointer, "resource not mapped as pointer");
    HIP_ERROR(hipErrorECCNotCorrectable, "uncorrectable ECC error encountered");
    HIP_ERROR(hipErrorUnsupportedLimit, "limit is not supported on this architecture");
    HIP_ERROR(hipErrorContextAlreadyInUse, "exclusive-thread device already in use by a different thread");
    HIP_ERROR(hipErrorPeerAccessUnsupported, "peer access is not supported between these two devices");
    HIP_ERROR(hipErrorInvalidKernelFile, "invalid kernel file");
    HIP_ERROR(hipErrorInvalidGraphicsContext, "invalid OpenGL or DirectX context");
    HIP_ERROR(hipErrorInvalidSource, "device kernel image is invalid");
    HIP_ERROR(hipErrorFileNotFound, "file not found");
    HIP_ERROR(hipErrorSharedObjectSymbolNotFound, "shared object symbol not found");
    HIP_ERROR(hipErrorSharedObjectInitFailed, "shared object initialization failed");
    HIP_ERROR(hipErrorOperatingSystem, "OS call failed or operation not supported on this OS");
    HIP_ERROR(hipErrorInvalidHandle, "invalid resource handle");
    HIP_ERROR(hipErrorIllegalState, "the operation cannot be performed in the present state");
    HIP_ERROR(hipErrorNotFound, "named symbol not found");
    HIP_ERROR(hipErrorNotReady, "device not ready");
    HIP_ERROR(hipErrorIllegalAddress, "an illegal memory access was encountered");
    HIP_ERROR(hipErrorLaunchOutOfResources, "too many resources requested for launch");
    HIP_ERROR(hipErrorLaunchTimeOut, "the launch timed out and was terminated");
    HIP_ERROR(hipErrorPeerAccessAlreadyEnabled, "peer access is already enabled");
    HIP_ERROR(hipErrorPeerAccessNotEnabled, "peer access has not been enabled");
    HIP_ERROR(hipErrorSetOnActiveProcess, "cannot set while device is active in this process");
    HIP_ERROR(hipErrorContextIsDestroyed, "context is destroyed");
    HIP_ERROR(hipErrorAssert, "device-side assert triggered");
    HIP_ERROR(hipErrorHostMemoryAlreadyRegistered, "part or all of the requested memory range is already mapped");
    HIP_ERROR(hipErrorHostMemoryNotRegistered, "pointer does not correspond to a registered memory region");
    HIP_ERROR(hipErrorLaunchFailure, "unspecified launch failure");
    HIP_ERROR(hipErrorCooperativeLaunchTooLarge, "too many blocks in cooperative launch");
    HIP_ERROR(hipErrorNotPermitted, "operation not permitted");
    HIP_ERROR(hipErrorNotSupported, "operation not supported");
    HIP_ERROR(hipErrorStreamCaptureUnsupported, "operation not permitted when stream is capturing");
    HIP_ERROR(hipErrorStreamCaptureInvalidated, "operation failed due to a previous error during capture");
    HIP_ERROR(hipErrorStreamCaptureMerge, "operation would result in a merge of separate capture sequences");
    HIP_ERROR(hipErrorStreamCaptureUnmatched, "capture was not ended in the same stream as it began");
    HIP_ERROR(hipErrorStreamCaptureUnjoined, "capturing stream has unjoined work");
    HIP_ERROR(hipErrorStreamCaptureIsolation, "dependency created on uncaptured work in another stream");
    HIP_ERROR(hipErrorStreamCaptureImplicit, "operation would make the legacy stream depend on a capturing blocking stream");
    HIP_ERROR(hipErrorCapturedEvent, "operation not permitted on an event last recorded in a capturing stream");
    HIP_ERROR(hipErrorStreamCaptureWrongThread, "attempt to terminate a thread-local capture sequence from another thread");
    HIP_ERROR(hipErrorGraphExecUpdateFailure, "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update");
    HIP_ERROR(hipErrorInvalidChannelDescriptor, "invalid channel descriptor");
    HIP_ERROR(hipErrorInvalidTexture, "invalid texture");
    HIP_ERROR(hipErrorInvalidResourceType, "invalid resource type");
    HIP_ERROR(hipErrorInvalidResourceConfiguration, "invalid resource configuration");
    HIP_ERROR(hipErrorStreamDetached, "stream detached");
    HIP_ERROR(hipErrorUnknown, "unknown error");
    HIP_ERROR(hipErrorRuntimeMemory, "runtime memory call returned error");
    HIP_ERROR(hipErrorRuntimeOther, "runtime call other than memory returned error");
    HIP_ERROR(hipErrorInvalidClusterSize, "invalid cluster size");
    HIP_ERROR(hipErrorTbd, "unspecified HIP error");
    default: return {nullptr, nullptr};
    }
#undef HIP_ERROR
}
} // namespace

const char* hipGetErrorName(hipError_t error) {
    auto name = errorInfo(error).name;
    return name ? name : "hipErrorUnknown";
}
const char* hipGetErrorString(hipError_t error) {
    auto text = errorInfo(error).description;
    return text ? text : "unknown error";
}
hipError_t hipDrvGetErrorName(hipError_t error, const char** out) {
    auto name = errorInfo(error).name;
    if (!out || !name) return record(hipErrorInvalidValue);
    *out = name;
    return hipSuccess;
}
hipError_t hipDrvGetErrorString(hipError_t error, const char** out) {
    auto text = errorInfo(error).description;
    if (!out || !text) return record(hipErrorInvalidValue);
    *out = text;
    return hipSuccess;
}

namespace {
// Registration and lookup are independent of device initialization. The
// intrusive list avoids allocation and keeps loader callbacks lightweight.
struct KernelRegistry {
    std::mutex mutex;
    aurora::KernelRegistration* head{};
};
KernelRegistry& registry() {
    static KernelRegistry value;
    return value;
}
} // namespace

aurora::KernelRegistration::KernelRegistration(const void* key, KernelInfo metadata)
    : address(key), info(metadata), handle(newHandle<hipFunction_t>()) {
    auto& table = registry();
    std::lock_guard guard(table.mutex);
    next = table.head;
    table.head = this;
}
aurora::KernelRegistration::~KernelRegistration() {
    auto& table = registry();
    std::lock_guard guard(table.mutex);
    auto** at = &table.head;
    while (*at && *at != this) at = &(*at)->next;
    if (*at) *at = next;
}

namespace {
// Lock order is device, kernel registry, then this table.
struct SymbolRegistry {
    std::mutex mutex;
    aurora::SymbolRegistration* head{};
    // An unloaded library can release a shadow address for later reuse.
    std::set<const void*> removed;
    aurora::SymbolRegistration* find(const void* key) const {
        auto* entry = head;
        while (entry && entry->address != key) entry = entry->next;
        return entry;
    }
};
SymbolRegistry& symbolRegistry() {
    static SymbolRegistry value;
    return value;
}

hipError_t allocateSymbol(Runtime& r, void*& out, size_t bytes, const void* init, hipMemoryType type) {
    void* data{};
    if (auto rc = r.allocate(&data, bytes, type, type == hipMemoryTypeManaged ? hipMemAttachGlobal : 0))
        return rc;
    auto* a = r.find(data).alloc;
    a->symbol = true;
    // No submission can reference this fresh coherent mapping yet.
    if (init) std::memcpy(a->data, init, bytes);
    else std::memset(a->data, 0, bytes);
    out = data;
    return hipSuccess;
}

// The caller holds the device mutex, and may hold the kernel registry.
hipError_t resolveSymbol(Runtime& r, const void* key, void*& out, size_t* size = nullptr) {
    // A texture reference stands for the image it is bound to.
    if (auto image = aurora::boundTexture(key)) {
        if (size) *size = sizeof(textureReference);
        out = const_cast<void*>(image);
        return hipSuccess;
    }
    // A managed variable's address is already its device storage.
    if (auto it = r.allocations.find(reinterpret_cast<uintptr_t>(key));
        it != r.allocations.end() && it->second->symbol && it->second->type == hipMemoryTypeManaged) {
        if (size) *size = it->second->size;
        out = it->second->data;
        return hipSuccess;
    }
    auto& table = symbolRegistry();
    std::lock_guard guard(table.mutex);
    auto* entry = key ? table.find(key) : nullptr;
    if (!entry || !entry->bytes) return hipErrorInvalidSymbol;
    if (size) *size = entry->bytes;
    if (!table.removed.empty() && table.removed.erase(key)) {
        if (auto old = r.symbols.find(key); old != r.symbols.end()) {
            if (auto rc = aurora::synchronize(r.device)) return rc;
            r.allocations.erase(reinterpret_cast<uintptr_t>(old->second));
            r.symbols.erase(old);
        }
    }
    auto [slot, added] = r.symbols.try_emplace(key, nullptr);
    if (added || !slot->second) {
        if (auto rc = allocateSymbol(r, slot->second, entry->bytes, entry->init, hipMemoryTypeDevice))
            return rc;
    }
    out = slot->second;
    return hipSuccess;
}
} // namespace

aurora::SymbolRegistration::SymbolRegistration(const void* key, const char* symbol, size_t size,
                                               const void* data)
    : address(key), name(symbol), bytes(size), init(data) {
    auto& table = symbolRegistry();
    std::lock_guard guard(table.mutex);
    next = table.head;
    table.head = this;
}
aurora::SymbolRegistration::~SymbolRegistration() {
    auto& table = symbolRegistry();
    std::lock_guard guard(table.mutex);
    auto** at = &table.head;
    while (*at && *at != this) at = &(*at)->next;
    if (*at) *at = next;
    if (!table.find(address)) table.removed.insert(address);
}
void* aurora::symbolAddress(const void* address) {
    void* out{};
    return locked([&](Runtime& r) { return resolveSymbol(r, address, out); }) ? nullptr : out;
}
void* aurora::managedSymbol(const char* name, size_t bytes, const void* init) {
    void* out{};
    auto rc = locked([&](Runtime& r) {
        if (!name || !bytes) return hipErrorInvalidValue;
        auto it = r.managedSymbols.find(name);
        if (it != r.managedSymbols.end()) {
            if (r.allocations.at(reinterpret_cast<uintptr_t>(it->second))->size != bytes)
                return hipErrorInvalidSymbol;
            out = it->second;
            return hipSuccess;
        }
        it = r.managedSymbols.emplace(name, nullptr).first;
        auto rc = allocateSymbol(r, it->second, bytes, init, hipMemoryTypeManaged);
        if (rc) r.managedSymbols.erase(it);
        else out = it->second;
        return rc;
    });
    return rc ? nullptr : out;
}

hipError_t hipGetSymbolAddress(void** out, const void* symbol) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) { return resolveSymbol(r, symbol, *out); });
}
hipError_t hipGetSymbolSize(size_t* out, const void* symbol) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        void* unused;
        return resolveSymbol(r, symbol, unused, out);
    });
}
namespace {
hipError_t symbolRange(const void* symbol, const void* other, size_t bytes, size_t offset, void*& out) {
    return locked([&](Runtime& r) {
        size_t size;
        if (auto rc = resolveSymbol(r, symbol, out, &size)) return rc;
        if (!other || offset > size || bytes > size - offset) return hipErrorInvalidValue;
        out = static_cast<char*>(out) + offset;
        return hipSuccess;
    });
}
} // namespace
hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t bytes, size_t offset,
                             hipMemcpyKind kind) {
    void* dst;
    if (auto rc = symbolRange(symbol, src, bytes, offset, dst)) return rc;
    return hipMemcpy(dst, src, bytes, kind);
}
hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src, size_t bytes, size_t offset,
                                  hipMemcpyKind kind, hipStream_t stream) {
    void* dst;
    if (auto rc = symbolRange(symbol, src, bytes, offset, dst)) return rc;
    return hipMemcpyAsync(dst, src, bytes, kind, stream);
}
hipError_t hipMemcpyFromSymbol(void* dst, const void* symbol, size_t bytes, size_t offset,
                               hipMemcpyKind kind) {
    void* src;
    if (auto rc = symbolRange(symbol, dst, bytes, offset, src)) return rc;
    return hipMemcpy(dst, src, bytes, kind);
}
hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t bytes, size_t offset,
                                    hipMemcpyKind kind, hipStream_t stream) {
    void* src;
    if (auto rc = symbolRange(symbol, dst, bytes, offset, src)) return rc;
    return hipMemcpyAsync(dst, src, bytes, kind, stream);
}

hipError_t aurora::fillAttributes(hipFuncAttributes* out, unsigned bound, size_t bytes, bool dynamic) {
    hipDeviceProp_t props{};
    if (auto rc = hipGetDeviceProperties(&props, 0)) return rc;
    *out = {};
    out->maxThreadsPerBlock = bound ? std::min(bound, unsigned(props.maxThreadsPerBlock))
                                    : props.maxThreadsPerBlock;
    out->sharedSizeBytes = bytes;
    if (dynamic && bytes < props.sharedMemPerBlock)
        out->maxDynamicSharedSizeBytes = int(props.sharedMemPerBlock - bytes);
    return hipSuccess;
}

namespace {
// Never initialize the device while holding the registry mutex. Capture
// acquires the device mutex before consulting the wrapper registry.
hipError_t querySymbol(hipFuncAttributes* out, const void* address, hipFunction_t handle) {
    aurora::KernelInfo info{};
    {
        auto& table = registry();
        std::lock_guard guard(table.mutex);
        auto* entry = table.head;
        while (entry && (handle ? entry->handle != handle : entry->address != address))
            entry = entry->next;
        if (!entry) return address ? hipErrorInvalidDeviceFunction : hipErrorInvalidResourceHandle;
        info = entry->info;
    }
    return aurora::fillAttributes(out, info.maxThreads, info.staticBytes + info.staticSpillBytes,
                                  info.dynamic);
}
} // namespace

hipError_t aurora::symbolAttributes(hipFuncAttributes* out, hipFunction_t handle) {
    return querySymbol(out, nullptr, handle);
}

hipError_t hipFuncGetAttributes(hipFuncAttributes* out, const void* address) {
    if (!out) return record(hipErrorInvalidValue);
    if (!address) return record(hipErrorInvalidDeviceFunction);
    return record(querySymbol(out, address, nullptr));
}

hipError_t hipGetFuncBySymbol(hipFunction_t* out, const void* address) {
    if (!out || !address) return record(hipErrorInvalidValue);
    auto& table = registry();
    std::lock_guard guard(table.mutex);
    for (auto* entry = table.head; entry; entry = entry->next)
        if (entry->address == address) {
            *out = entry->handle;
            return hipSuccess;
        }
    return record(hipErrorInvalidDeviceFunction);
}

namespace {
struct LaunchDimensions {
    dim3 grid, block;
    size_t shared;
    hipStream_t stream;
    std::vector<unsigned char> arguments;
};
thread_local std::vector<LaunchDimensions> launchStack;
hipError_t occupancyHandle(const void* address, hipFunction_t& handle) {
    if (!address) return record(hipErrorInvalidDeviceFunction);
    return hipGetFuncBySymbol(&handle, address);
}
}

hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared, hipStream_t stream) {
    try {
        launchStack.push_back({grid, block, shared, stream});
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return record(hipErrorOutOfMemory);
    }
}
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, hipStream_t* stream) {
    if (!grid || !block || !shared || !stream) return record(hipErrorInvalidValue);
    if (launchStack.empty()) return record(hipErrorMissingConfiguration);
    auto config = std::move(launchStack.back());
    launchStack.pop_back();
    *grid = config.grid;
    *block = config.block;
    *shared = config.shared;
    *stream = config.stream;
    return hipSuccess;
}

hipError_t hipConfigureCall(dim3 grid, dim3 block, size_t shared, hipStream_t stream) {
    return __hipPushCallConfiguration(grid, block, shared, stream);
}

hipError_t hipSetupArgument(const void* arg, size_t size, size_t offset) {
    if (launchStack.empty()) return record(hipErrorMissingConfiguration);
    auto& bytes = launchStack.back().arguments;
    if (!arg || !size || offset > bytes.max_size() || size > bytes.max_size() - offset)
        return record(hipErrorInvalidValue);
    try {
        if (bytes.size() < offset + size) bytes.resize(offset + size);
        std::memcpy(bytes.data() + offset, arg, size);
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return record(hipErrorOutOfMemory);
    }
}

hipError_t hipLaunchByPtr(const void* fn) {
    if (launchStack.empty()) {
        aurora::clearBdaAccessHint();
        return record(hipErrorMissingConfiguration);
    }
    auto config = std::move(launchStack.back());
    launchStack.pop_back();
    hipFunction_t handle;
    if (auto rc = occupancyHandle(fn, handle)) {
        aurora::clearBdaAccessHint();
        return rc;
    }
    size_t size = config.arguments.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, config.arguments.data(),
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
    return aurora::launchSymbol(handle, config.grid, config.block, config.shared,
                                config.stream, nullptr, size ? extra : nullptr, nullptr, nullptr);
}

hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int* blocks, const void* address, int threads, size_t shared, unsigned flags) {
    hipFunction_t fn;
    if (auto rc = occupancyHandle(address, fn)) return rc;
    if (auto rc = hipInit(0)) return rc;
    if (!blocks || threads <= 0 || (flags & ~hipOccupancyDisableCachingOverride))
        return record(hipErrorInvalidValue);
    // An otherwise valid runtime query can describe a kernel that cannot
    // reside even once. Report zero without setting a sticky launch error.
    if (shared > runtime().sharedLimit()) {
        *blocks = 0;
        return hipSuccess;
    }
    return hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(blocks, fn, threads, shared, flags);
}
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(
        int* blocks, const void* address, int threads, size_t shared) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(blocks, address, threads, shared, 0);
}
hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(int* grid, int* block, const void* address,
                                                       size_t shared, int limit, unsigned flags) {
    hipFunction_t fn;
    if (auto rc = occupancyHandle(address, fn)) return rc;
    return hipModuleOccupancyMaxPotentialBlockSizeWithFlags(grid, block, fn, shared, limit, flags);
}
hipError_t hipOccupancyMaxPotentialBlockSize(int* grid, int* block, const void* address,
                                             size_t shared, int limit) {
    return hipOccupancyMaxPotentialBlockSizeWithFlags(grid, block, address, shared, limit, 0);
}
hipError_t hipOccupancyAvailableDynamicSMemPerBlock(size_t* bytes, const void* address,
                                                    int blocks, int threads) {
    if (!bytes || blocks <= 0 || threads <= 0) return record(hipErrorInvalidValue);
    int active;
    if (auto rc = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, address, threads, 0)) return rc;
    if (blocks > active) return record(hipErrorInvalidValue);
    hipFuncAttributes fn{};
    if (auto rc = hipFuncGetAttributes(&fn, address)) return rc;
    hipDeviceProp_t p;
    if (auto rc = hipGetDeviceProperties(&p, 0)) return rc;
    *bytes = std::min(p.sharedMemPerBlock, p.sharedMemPerMultiprocessor / blocks) - fn.sharedSizeBytes;
    return hipSuccess;
}
hipError_t hipLaunchCooperativeKernel(const void* address, dim3 grid, dim3 block, void** args,
                                      unsigned shared, hipStream_t stream) {
    hipFunction_t fn;
    if (auto rc = occupancyHandle(address, fn)) {
        aurora::clearBdaAccessHint();
        return rc;
    }
    return hipModuleLaunchCooperativeKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                             shared, stream, args);
}

hipError_t hipFuncSetAttribute(const void* address, hipFuncAttribute attr, int value) {
    hipFuncAttributes fn;
    if (auto rc = hipFuncGetAttributes(&fn, address)) return rc;
    // Vulkan allocates shared memory per pipeline. These HIP hints cannot
    // increase a shader's declared dynamic range or repartition its cache.
    switch (attr) {
    case hipFuncAttributeMaxDynamicSharedMemorySize:
        if (value < 0 || size_t(value) + fn.sharedSizeBytes > runtime().sharedLimit())
            return record(hipErrorInvalidValue);
        break;
    case hipFuncAttributePreferredSharedMemoryCarveout:
        if (value < -1 || value > 100) return record(hipErrorInvalidValue);
        break;
    case hipFuncAttributeMax: break; // ROCm accepts the sentinel and ignores it.
    default: return record(hipErrorInvalidValue);
    }
    return hipSuccess;
}
hipError_t hipFuncSetCacheConfig(const void* address, hipFuncCache_t config) {
    hipFuncAttributes fn;
    if (auto rc = hipFuncGetAttributes(&fn, address)) return rc;
    return hipDeviceSetCacheConfig(config);
}
hipError_t hipFuncSetSharedMemConfig(const void* address, hipSharedMemConfig config) {
    hipFuncAttributes fn;
    if (auto rc = hipFuncGetAttributes(&fn, address)) return rc;
    return hipDeviceSetSharedMemConfig(config);
}

const char* aurora::symbolName(hipFunction_t handle) {
    auto& table = registry();
    std::lock_guard guard(table.mutex);
    for (auto* entry = table.head; entry; entry = entry->next)
        if (entry->handle == handle) return entry->info.name;
    return nullptr;
}

const char* hipKernelNameRefByPtr(const void* address, hipStream_t stream) {
    if (stream && locked([&](Runtime& r) {
            return r.valid(stream) ? hipSuccess : hipErrorInvalidResourceHandle;
        })) return nullptr;
    hipFunction_t handle{};
    return hipGetFuncBySymbol(&handle, address) ? nullptr : aurora::symbolName(handle);
}

static hipError_t recordEvent(Runtime& r, hipStream_t stream, hipEvent_t event) {
    auto& info = *r.events.at(event);
    // The event completes with the work before it. The timestamp shares a
    // batch with later work, so waiting for that would wait too long.
    const auto prior = r.tail(stream);
    if (info.timed && r.timestampBits) {
        if (auto rc = aurora::recordTimestamp(r.device, r.queue, r.family, info.timestamp)) return rc;
        r.mark(stream);
    }
    info.marker = prior;
    return hipSuccess;
}

static hipError_t checkLaunch(Runtime& r, Graph* capture, size_t staticBytes, size_t shared,
                              bool dynamic, bool needsHalf, uint32_t subgroupOps, uint32_t minWarpSize,
                              hipEvent_t start, hipEvent_t stop,
                              size_t staticSpillBytes = 0, bool canSpillDynamic = false) {
    if ((start && !r.events.count(start)) || (stop && !r.events.count(stop)))
        return hipErrorInvalidResourceHandle;
    if (capture && (start || stop)) return hipErrorStreamCaptureUnsupported;
    if ((subgroupOps & r.subgroupOps) != subgroupOps || minWarpSize > r.subgroupSize)
        return hipErrorNotSupported;
    if (needsHalf && !r.hasHalf)
        return hipErrorNotSupported;
    if (shared && !dynamic)
        return hipErrorNotSupported;
    const size_t hwLimit = r.hwSharedLimit;
    const bool allowSpill = r.hasBda && (staticSpillBytes > 0 || canSpillDynamic);
    const size_t limit = r.sharedLimit(allowSpill);
    if ((dynamic && (!shared || shared % 4)) || staticBytes > hwLimit ||
        staticSpillBytes > limit ||
        (canSpillDynamic ? shared > limit - staticSpillBytes
                         : (staticBytes > limit - staticSpillBytes ||
                            shared > limit - (staticBytes + staticSpillBytes) ||
                            shared > hwLimit - staticBytes)))
        return hipErrorInvalidConfiguration;
    return hipSuccess;
}

static hipError_t prepareLaunch(Runtime& r, const std::vector<Allocation*>& staged,
                                const std::vector<aurora::TextureCopy>& textures) {
    for (auto a : staged) std::memcpy(a->staging, a->data, a->size);
    // Linear and pitched textures sample a copy taken in stream order.
    for (auto t : textures) {
        if (auto rc = aurora::resolveVmm(t.source, 1, false)) return rc;
        auto src = r.find(t.source), dst = r.find(t.texels);
        if (!src.alloc || !dst.alloc) return hipErrorInvalidDevicePointer;
        if (src.remaining < t.width) t.width = src.remaining, t.height = 1;
        t.height = std::min(t.height, (src.remaining - t.width) / t.sourcePitch + 1);
        if (src.alloc->staging) {
            if (auto rc = aurora::synchronize(r.device)) return rc;
            std::memcpy(src.alloc->staging, src.alloc->data, src.alloc->size);
        }
        if (auto rc = aurora::transfer(r.device, r.queue, r.family, dst.alloc->buffer, dst.offset,
                                       src.alloc->buffer, src.offset, t.width, 0, t.height,
                                       t.pitch, t.sourcePitch, 1, 0, 0, nullptr,
                                       dst.alloc->externalOwned, src.alloc->externalOwned))
            return rc;
    }
    return hipSuccess;
}

static hipError_t finishLaunch(Runtime& r, const std::vector<Allocation*>& staged) {
    if (!staged.empty()) {
        if (auto rc = aurora::synchronize(r.device)) return rc;
        for (auto a : staged)
            if (!(a->allocationFlags & hipHostRegisterReadOnly))
                std::memcpy(a->data, a->staging, a->size);
    }
    return hipSuccess;
}

namespace {
constexpr size_t kInlineHintCapacity = 16;

struct ActiveLaunchHint {
    AuroraAccessHint inlineHints[kInlineHintCapacity]{};
    const aurora::AccessHint* externalHints{};
    size_t count{};
    bool active{};

    AuroraAccessHint at(size_t i) const {
        if (externalHints) {
            const auto& h = externalHints[i];
            return AuroraAccessHint{h.ptr, h.bytes, static_cast<uint8_t>(h.write ? 1u : 0u)};
        }
        return inlineHints[i];
    }
};

thread_local ActiveLaunchHint gLaunchAccessHint{};

ActiveLaunchHint takeLaunchAccessHint() {
    const ActiveLaunchHint consumed = gLaunchAccessHint;
    gLaunchAccessHint = {};
    return consumed;
}

aurora::AccessList resolveLaunchAccessHint(
    Runtime& r, const ActiveLaunchHint& hint, bool allowElision,
    std::vector<std::pair<uintptr_t, uint64_t>>* captureRefs = nullptr) {
    if (!allowElision || !hint.active || !hint.count || hint.count > aurora::kMaxTrackedSpans)
        return aurora::AccessList::opaque();
    aurora::AccessList resolved{};
    std::vector<std::pair<uintptr_t, uint64_t>> tmpRefs;
    if (captureRefs) tmpRefs.reserve(hint.count);
    for (size_t i = 0; i < hint.count; ++i) {
        const AuroraAccessHint h = hint.at(i);
        const void* ptr = h.ptr;
        if (!ptr)
            return aurora::AccessList::opaque();
        if (aurora::resolveVmm(ptr, h.bytes ? h.bytes : 1, h.write != 0) != hipSuccess)
            return aurora::AccessList::opaque();
        const auto s = r.find(ptr);
        if (!s.alloc || !s.alloc->buffer || s.alloc->staging || !s.remaining)
            return aurora::AccessList::opaque();
        if (h.bytes && h.bytes > s.remaining)
            return aurora::AccessList::opaque();
        if (captureRefs)
            tmpRefs.emplace_back(s.alloc->key, s.alloc->id);
        const VkDeviceSize len = h.bytes ? h.bytes : s.remaining;
        if (s.alloc->externalOwned) {
            if (h.write)
                resolved.opaqueWrite = true;
            else
                resolved.opaqueRead = true;
        } else {
            resolved.add(s.alloc->buffer, s.offset, len, h.write != 0);
        }
    }
    if (captureRefs)
        captureRefs->insert(captureRefs->end(), tmpRefs.begin(), tmpRefs.end());
    return resolved;
}
} // namespace

extern "C" void auroraSetNextLaunchAccessHints(const AuroraAccessHint* hints, size_t count) {
    gLaunchAccessHint = {};
    gLaunchAccessHint.active = true;
    if (!hints || count == 0 || count > kInlineHintCapacity) {
        // Invalid or >16 entries: armed as opaque so it never inherits stale hints.
        return;
    }
    std::memcpy(gLaunchAccessHint.inlineHints, hints, count * sizeof(AuroraAccessHint));
    gLaunchAccessHint.count = count;
}

extern "C" void auroraClearNextLaunchAccessHints(void) {
    gLaunchAccessHint = {};
}

namespace aurora {
void setNullStorageBuffer(VkBuffer buffer);
}

static hipError_t launchLocked(Runtime& r, Graph* capture, dim3 grid, dim3 block, size_t shared, hipStream_t stream,
                          const uint32_t* code, size_t bytes,
                          const std::vector<const void*>& pointers, std::vector<uint32_t> scalars,
                          size_t staticBytes, bool dynamic, bool subviews, uint32_t halfMask,
                          bool needsHalf, uint32_t subgroupOps, uint32_t minWarpSize,
                          uint32_t vec2Mask, uint32_t vec4Mask, uint32_t nullMask,
                          const aurora::KernelRegistration* entry = nullptr,
                          hipEvent_t start = nullptr, hipEvent_t stop = nullptr,
                          const ActiveLaunchHint& launchHint = {}) {
    if (auto rc = checkLaunch(r, capture, staticBytes, shared, dynamic, needsHalf || halfMask,
                              subgroupOps, minWarpSize, start, stop)) return rc;
    std::vector<std::pair<uintptr_t, uint64_t>> refs;
    if (capture) refs.reserve(pointers.size());
    std::vector<Allocation*> staged;
    std::vector<aurora::TextureCopy> textures;
    const size_t scalarCount = scalars.size();
    std::vector<VkDescriptorBufferInfo> buffers;
    buffers.reserve(pointers.size());
    VkBuffer nullStorageBuf = VK_NULL_HANDLE;
    uint64_t externalMask = 0;
    bool anyHighExternal = false;
    if (subviews)
        scalars.reserve(scalars.size() + pointers.size());
    for (auto ptr : pointers) {
        if (const size_t i = buffers.size(); !ptr && subviews && i < 32 && (nullMask >> i & 1)) {
            // A descriptor cannot be null. Bind process-lifetime storage.
            if (auto rc = r.nullStorage ? hipSuccess : allocateSymbol(r, r.nullStorage, 16, nullptr,
                                                                      hipMemoryTypeManaged)) return rc;
            nullStorageBuf = r.find(r.nullStorage).alloc->buffer;
            buffers.push_back({nullStorageBuf, 0, 16});
            scalars.push_back(UINT32_MAX);
            continue;
        }
        if (auto rc = aurora::resolveVmm(ptr, 1, false))
            return rc;
        aurora::TextureCopy texture;
        if (aurora::textureCopy(ptr, texture)) {
            if (capture) return hipErrorNotSupported;
            textures.push_back(texture);
        }
        auto s = r.find(ptr);
        if (!s.alloc)
            return hipErrorInvalidDevicePointer;
        if (s.alloc->staging) {
            if (capture) return hipErrorNotSupported;
            staged.push_back(s.alloc);
        }
        if (s.alloc->externalOwned) {
            const size_t binding = buffers.size();
            if (binding < 64)
                externalMask |= (1ull << binding);
            else
                anyHighExternal = true;
        }
        // Descriptor alignment can exceed the element size. Bind the
        // closest aligned prefix and let the shader skip that prefix.
        const size_t prefix = s.offset % r.props.limits.minStorageBufferOffsetAlignment;
        size_t range = ((s.alloc->size + 3) & ~size_t(3)) - s.offset + prefix;
        if (subviews) {
            const size_t binding = buffers.size();
            const uint32_t bit = binding < 32 ? 1u << binding : 0;
            const size_t width = (halfMask & bit) ? 2 : (vec2Mask & bit) ? 8 :
                                 (vec4Mask & bit) ? 16 : 4;
            if (s.offset % width || range - prefix < width)
                return hipErrorInvalidValue;
            scalars.push_back(static_cast<uint32_t>(prefix / width));
        } else if (prefix) {
            return hipErrorNotSupported;
        }
        // The remaining allocation can exceed one descriptor even for a
        // small subview. Bind a legal window at the rebased offset. Kernels
        // accessing beyond that window require BDA or another subview.
        const size_t maxRange = r.props.limits.maxStorageBufferRange & ~size_t(3);
        if (range > maxRange) range = maxRange;
        if (capture) refs.emplace_back(s.alloc->key, s.alloc->id);
        buffers.push_back({s.alloc->buffer, s.offset - prefix, range});
    }
    if (capture) {
        if (auto e =
                aurora::validateDispatch(r.props.limits, grid, block, code, bytes, buffers, scalars))
            return e;
        // Address launches already hold the registry lock. For generated
        // wrappers the code array identifies the corresponding host symbol.
        std::shared_ptr<const NodeParams> params;
        {
            auto& table = registry();
            std::unique_lock lock(table.mutex, std::defer_lock);
            if (!entry) {
                lock.lock();
                entry = table.head;
                while (entry && entry->info.code != code) entry = entry->next;
            }
            if (entry) {
                const char* layout = entry->info.layout;
                size_t ptrs = 0, words = 0;
                for (auto c = layout; *c && *c != '-'; ++c) {
                    if (*c == 'p') ++ptrs;
                    else words += *c == 'q' ? 2 : 1;
                }
                if (ptrs + entry->info.symbolCount != pointers.size() || words != scalarCount)
                    return hipErrorInvalidValue;
                params = std::make_shared<NodeParams>(std::in_place_type<KernelParams>,
                                                       *entry, grid, block, shared, pointers, scalars);
            }
        }
        const bool allowHintElision = staged.empty() && textures.empty();
        const bool hasHintAccess = launchHint.active;
        const aurora::AccessList hintAccess =
            hasHintAccess ? resolveLaunchAccessHint(r, launchHint, allowHintElision, &refs)
                          : aurora::AccessList{};
        // Module handles and wrapper arguments need not survive capture.
        std::vector<uint32_t> words(code, code + bytes / 4);
        const bool gpuOnly = staged.empty() && textures.empty();
        const uint32_t descSets = buffers.empty() ? 0u : 1u;
        const uint32_t descBufs = static_cast<uint32_t>(buffers.size());
        auto& cmd = capture->commands.emplace_back(hipGraphNodeTypeKernel, [grid, block, shared,
                                          words = std::move(words), buffers = std::move(buffers),
                                          scalars = std::move(scalars), nullStorageBuf, externalMask,
                                          anyHighExternal, hasHintAccess, hintAccess]
                                          (Runtime& ctx, aurora::CompiledGraph* recording) {
            if (nullStorageBuf) aurora::setNullStorageBuffer(nullStorageBuf);
            return aurora::dispatch(ctx.device, ctx.queue, ctx.family, ctx.props.limits, grid, block,
                            words.data(), words.size() * 4, buffers, scalars,
                            static_cast<uint32_t>(shared / 4), recording, externalMask, anyHighExternal,
                            hasHintAccess ? &hintAccess : nullptr);
        });
        cmd.gpuOnly = gpuOnly;
        cmd.descriptorSets = descSets;
        cmd.descriptorBuffers = descBufs;
        cmd.params = std::move(params);
        capture->allocations.insert(refs.begin(), refs.end());
        cmd.refs = std::move(refs);
        return hipSuccess;
    }
    if (start) {
        if (auto rc = aurora::validateDispatch(r.props.limits, grid, block, code, bytes, buffers, scalars))
            return rc;
        if (auto rc = recordEvent(r, stream, start)) return rc;
    }
    if (auto rc = prepareLaunch(r, staged, textures)) return rc;
    const bool allowHintElision = staged.empty() && textures.empty();
    const bool hasHintAccess = launchHint.active;
    const aurora::AccessList hintAccess =
        hasHintAccess ? resolveLaunchAccessHint(r, launchHint, allowHintElision)
                      : aurora::AccessList{};
    if (nullStorageBuf) aurora::setNullStorageBuffer(nullStorageBuf);
    auto result = aurora::dispatch(r.device, r.queue, r.family, r.props.limits, grid, block, code,
                           bytes, buffers, scalars, static_cast<uint32_t>(shared / 4), nullptr,
                           externalMask, anyHighExternal, hasHintAccess ? &hintAccess : nullptr);
    if (result) return result;
    r.mark(stream);
    if (auto rc = finishLaunch(r, staged)) return rc;
    return stop ? recordEvent(r, stream, stop) : hipSuccess;
}

hipError_t aurora::launch(dim3 grid, dim3 block, size_t shared, hipStream_t stream,
                          const uint32_t* code, size_t bytes,
                          const std::vector<const void*>& pointers, std::vector<uint32_t> scalars,
                          size_t staticBytes, bool dynamic, bool subviews, uint32_t halfMask,
                          bool needsHalf, uint32_t subgroupOps, uint32_t minWarpSize,
                          uint32_t vec2Mask, uint32_t vec4Mask, hipEvent_t start, hipEvent_t stop,
                          uint32_t nullMask) {
    const ActiveLaunchHint launchHint = takeLaunchAccessHint();
    return locked([&](Runtime& r) {
        if (!r.valid(stream))
            return hipErrorInvalidResourceHandle;
        if (auto e = r.checkCapture(stream))
            return e;
        return launchLocked(r, r.capture ? r.capture->data.get() : nullptr, grid, block, shared, stream, code, bytes,
                            pointers, std::move(scalars), staticBytes, dynamic, subviews,
                            halfMask, needsHalf, subgroupOps, minWarpSize, vec2Mask, vec4Mask, nullMask, nullptr, start, stop,
                            launchHint);
    });
}

static bool spirvUsesVulkanMemoryModel(const uint32_t* code, size_t bytes) {
    const size_t words = bytes / sizeof(uint32_t);
    for (size_t i = 5; i < words;) {
        const uint32_t word = code[i];
        const uint32_t len = word >> 16;
        const uint32_t op = word & 0xffffu;
        if (!len || i + len > words) break;
        if (op == 14u) return len >= 3 && code[i + 2] == 3u; // OpMemoryModel ... Vulkan
        if (op == 17u && len >= 2 && code[i + 1] == 5345u) return true; // OpCapability VulkanMemoryModel
        i += len;
    }
    return false;
}

aurora::ScopedBdaAccessHint::ScopedBdaAccessHint(const AccessHint* hints, size_t count)
    : prevExternal_(gLaunchAccessHint.externalHints),
      prevCount_(gLaunchAccessHint.count),
      prevActive_(gLaunchAccessHint.active) {
    if (prevActive_ && !prevExternal_ && prevCount_) {
        const size_t n = std::min(prevCount_, kInlineCapacity);
        std::memcpy(prevInline_, gLaunchAccessHint.inlineHints, n * sizeof(AuroraAccessHint));
    }
    gLaunchAccessHint = {};
    gLaunchAccessHint.active = true;
    if (hints && count) {
        if (count <= kInlineCapacity) {
            for (size_t i = 0; i < count; ++i) {
                gLaunchAccessHint.inlineHints[i] = {
                    hints[i].ptr, hints[i].bytes, static_cast<uint8_t>(hints[i].write ? 1u : 0u)};
            }
            gLaunchAccessHint.count = count;
        } else {
            overflow_.assign(hints, hints + count);
            gLaunchAccessHint.externalHints = overflow_.data();
            gLaunchAccessHint.count = overflow_.size();
        }
    }
}

aurora::ScopedBdaAccessHint::ScopedBdaAccessHint(std::initializer_list<AccessHint> hints)
    : ScopedBdaAccessHint(hints.begin(), hints.size()) {}

aurora::ScopedBdaAccessHint::~ScopedBdaAccessHint() {
    gLaunchAccessHint = {};
    gLaunchAccessHint.active = prevActive_;
    gLaunchAccessHint.count = prevCount_;
    gLaunchAccessHint.externalHints = prevExternal_;
    if (prevActive_ && !prevExternal_ && prevCount_) {
        const size_t n = std::min(prevCount_, kInlineCapacity);
        std::memcpy(gLaunchAccessHint.inlineHints, prevInline_, n * sizeof(AuroraAccessHint));
    }
}

void aurora::clearBdaAccessHint() {
    auroraClearNextLaunchAccessHints();
}

static hipError_t launchBdaLocked(Runtime& r, Graph* capture, dim3 grid, dim3 block, size_t shared,
                                  hipStream_t stream, const uint32_t* code, size_t bytes,
                                  const void* argData, size_t argBytes, const void* const* tracked,
                                  size_t count, size_t staticBytes, bool dynamic, bool indirect,
                                  bool needsHalf, bool needsDouble, bool needsAtomics64,
                                  uint32_t subgroupOps, uint32_t minWarpSize, hipEvent_t start,
                                  hipEvent_t stop, const aurora::KernelRegistration* entry = nullptr,
                                  uint32_t staticSpillBytes = 0, uint32_t scratchOffset = 0,
                                  const uint32_t* spillCode = nullptr, size_t spillBytes = 0,
                                  uint32_t spillArgBytes = 0, uint32_t spillScratchOffset = 0,
                                  bool spillIndirectArgs = false,
                                  const ActiveLaunchHint& bdaHint = {}) {
    if (!r.hasBda || (needsDouble && !r.hasDouble) ||
        (needsAtomics64 && !(r.bufferAtomics64 && r.sharedAtomics64))) return hipErrorNotSupported;
    if ((argBytes && !argData) || (count && !tracked)) return hipErrorInvalidValue;
    if (const auto shapes = subgroupOps & 0x07ff0000u) {
        if (!r.wmma || (shapes & ~r.wmmaShapes)) return hipErrorNotSupported;
        subgroupOps &= ~shapes;
        const uint64_t threads = uint64_t(block.x) * block.y * block.z;
        if (threads % 32 || threads > r.props.limits.maxComputeWorkGroupInvocations)
            return hipErrorInvalidConfiguration;
        staticBytes += threads * 32; // One 1024-byte staging tile per full wave.
    }
    const bool needsStack = (subgroupOps & aurora::needsStack) != 0;
    subgroupOps &= ~aurora::needsStack;
    // v9 has no staticSpillBytes field. Stack kernels can carry the
    // workgroup prefix in otherwise unused bits of the requirements word.
    if (needsStack && (subgroupOps & 0xff00u)) {
        staticSpillBytes = ((subgroupOps >> 8) & 255u) * 512u;
        subgroupOps &= ~0xff00u;
    }
    const bool stackDynamic = needsStack && dynamic;
    const bool canSpillDynamic = dynamic && spillCode != nullptr && spillBytes != 0;
    if (auto rc = checkLaunch(r, capture, staticBytes, shared, dynamic, needsHalf,
                              subgroupOps, minWarpSize, start, stop,
                              staticSpillBytes, canSpillDynamic || stackDynamic)) return rc;
    const bool useDynamicSpill = canSpillDynamic && (staticBytes + shared > r.hwSharedLimit);
    const bool useScratch = needsStack || useDynamicSpill || staticSpillBytes > 0;
    const uint32_t* activeCode = useDynamicSpill ? spillCode : code;
    const size_t activeBytes = useDynamicSpill ? spillBytes : bytes;
    const bool activeIndirect = useDynamicSpill ? spillIndirectArgs : indirect;
    const size_t activeArgBytes = useDynamicSpill ? spillArgBytes : argBytes;
    const uint32_t activeScratchOffset = useDynamicSpill ? spillScratchOffset : scratchOffset;
    const uint32_t activeDynamicWords = (stackDynamic || useDynamicSpill) ? 0u : static_cast<uint32_t>(shared / 4);
    if (auto rc = aurora::validateBda(r.props.limits, grid, block, activeCode, activeBytes,
                                      activeArgBytes, activeIndirect))
        return rc;
    if (!r.hasVmm && spirvUsesVulkanMemoryModel(activeCode, activeBytes))
        return hipErrorNotSupported;
    size_t perWgScratch = 0, totalScratch = 0;
    aurora::StackDispatch stack;
    if (useScratch) {
        if (argBytes > activeArgBytes) return hipErrorInvalidValue;
        const size_t raw = size_t(staticSpillBytes) + (stackDynamic || useDynamicSpill ? shared : 0);
        perWgScratch = (raw + 15) & ~size_t(15);
        if (needsStack) {
            if (activeArgBytes < sizeof(aurora::StackArguments)) return hipErrorInvalidValue;
            if (auto rc = aurora::planStack(grid, block, r.limits.stack, r.stackSlabCap(), stack,
                                             perWgScratch, totalScratch)) return rc;
            if (activeIndirect && stack.count > SIZE_MAX / aurora::argumentStride(activeArgBytes))
                return hipErrorOutOfMemory;
        } else {
            if (activeArgBytes < 12 || activeScratchOffset > activeArgBytes - 12)
                return hipErrorInvalidValue;
            const uint64_t blocks = uint64_t(grid.x) * grid.y * grid.z;
            if (perWgScratch && (blocks > SIZE_MAX / perWgScratch || perWgScratch > UINT32_MAX))
                return hipErrorOutOfMemory;
            totalScratch = size_t(blocks * perWgScratch);
        }
    }
    auto patchScratch = [=](unsigned char* dst, VkDeviceAddress address) {
        const uint32_t stride = static_cast<uint32_t>(perWgScratch);
        if (needsStack) {
            aurora::StackArguments args{address, stride, stack.stride, grid, dim3(0, 0, 0)};
            std::memcpy(dst + activeArgBytes - sizeof(args), &args, sizeof(args));
        } else {
            std::memcpy(dst + activeScratchOffset, &address, sizeof(address));
            std::memcpy(dst + activeScratchOffset + 8, &stride, sizeof(stride));
        }
    };

    std::vector<Allocation*> staged;
    std::vector<aurora::TextureCopy> textures;
    std::vector<std::pair<uintptr_t, uint64_t>> refs;
    for (size_t i = 0; i < count; ++i) {
        auto ptr = tracked[i];
        if (!ptr) continue;
        if (auto rc = aurora::resolveVmm(ptr, 1, false)) return rc;
        auto* a = r.find(ptr).alloc;
        if (!a) return hipErrorInvalidDevicePointer;
        if (capture) refs.emplace_back(a->key, a->id);
        if (a->staging) staged.push_back(a);
        aurora::TextureCopy texture;
        if (aurora::textureCopy(ptr, texture)) {
            if (capture) {
                if (auto rc = aurora::resolveVmm(texture.source, 1, false)) return rc;
                auto* src = r.find(texture.source).alloc;
                if (!src) return hipErrorInvalidDevicePointer;
                refs.emplace_back(src->key, src->id);
            }
            textures.push_back(texture);
        }
    }
    if (capture) {
        std::shared_ptr<const NodeParams> params;
        {
            auto& table = registry();
            std::unique_lock lock(table.mutex, std::defer_lock);
            if (!entry) {
                lock.lock();
                entry = table.head;
                while (entry && (!entry->info.bda || entry->info.code != code)) entry = entry->next;
            }
            if (entry) {
                const auto& k = entry->info;
                if (argBytes != k.argBytes || (k.argSpecCount && !k.argSpecs) ||
                    (k.ptrPatchCount && !k.ptrPatches)) return hipErrorInvalidValue;
                size_t required = size_t(k.ptrPatchCount) + k.symbolCount;
                for (uint32_t i = 0; i < k.argSpecCount; ++i) {
                    const auto& spec = k.argSpecs[i];
                    if (!spec.size || spec.offset > argBytes || spec.size > argBytes - spec.offset ||
                        (spec.kind && spec.size != 8)) return hipErrorInvalidValue;
                    required += spec.kind != 0;
                }
                for (uint32_t i = 0; i < k.ptrPatchCount; ++i)
                    if (argBytes < 8 || k.ptrPatches[i].offset > argBytes - 8) return hipErrorInvalidValue;
                if (required > count) return hipErrorInvalidValue;
                params = std::make_shared<NodeParams>(std::in_place_type<KernelParams>,
                                                       *entry, grid, block, shared, argData, tracked);
            }
        }
        if (useScratch && totalScratch) {
            VkDeviceAddress prealloc{};
            if (auto rc = r.ensureSharedScratch(totalScratch, prealloc)) return rc;
        }
        const bool allowBdaElision = !useScratch && staged.empty() && textures.empty() && stack.count <= 1;
        const aurora::AccessList bdaAccess =
            resolveLaunchAccessHint(r, bdaHint, allowBdaElision, &refs);
        std::vector<uint32_t> words(activeCode, activeCode + activeBytes / 4);
        std::vector<unsigned char> args(activeArgBytes);
        if (argBytes) std::memcpy(args.data(), argData, argBytes);
        // Staged pointers and texture snapshots require work on every launch.
        const bool gpuOnly = staged.empty() && textures.empty();
        auto& cmd = capture->commands.emplace_back(hipGraphNodeTypeKernel,
            [grid, block, activeDynamicWords, activeIndirect, useScratch, totalScratch,
             patchScratch, stack, bdaAccess, words = std::move(words), args = std::move(args),
             staged = std::move(staged), textures = std::move(textures)]
            (Runtime& ctx, aurora::CompiledGraph* recording) mutable {
                if (useScratch && totalScratch) {
                    VkDeviceAddress scratchAddr{};
                    if (auto rc = ctx.ensureSharedScratch(totalScratch, scratchAddr)) return rc;
                    patchScratch(args.data(), scratchAddr);
                }
                if (auto rc = prepareLaunch(ctx, staged, textures)) return rc;
                if (auto rc = aurora::dispatchBda(ctx.device, ctx.queue, ctx.family, ctx.props.limits,
                        grid, block, words.data(), words.size() * 4, args.data(), args.size(),
                        activeIndirect, activeDynamicWords, recording, &stack, &bdaAccess)) return rc;
                return finishLaunch(ctx, staged);
            });
        cmd.gpuOnly = gpuOnly;
        cmd.indirectBytes = activeIndirect ? stack.count * aurora::argumentStride(activeArgBytes) : 0;
        cmd.scratchBytes = totalScratch;
        cmd.params = std::move(params);
        capture->allocations.insert(refs.begin(), refs.end());
        cmd.refs = std::move(refs);
        return hipSuccess;
    }
    unsigned char stackArgs[512];
    std::vector<unsigned char> heapArgs;
    const void* dispatchData = argData;
    if (useScratch) {
        VkDeviceAddress scratchAddr{};
        if (totalScratch) {
            if (auto rc = r.ensureSharedScratch(totalScratch, scratchAddr)) return rc;
        }
        unsigned char* dst = activeArgBytes <= sizeof(stackArgs) ? stackArgs
                             : (heapArgs.resize(activeArgBytes), heapArgs.data());
        std::memset(dst, 0, activeArgBytes);
        if (argBytes) std::memcpy(dst, argData, argBytes);
        patchScratch(dst, scratchAddr);
        dispatchData = dst;
    }
    if (start) {
        if (auto rc = recordEvent(r, stream, start)) return rc;
    }
    if (auto rc = prepareLaunch(r, staged, textures)) return rc;
    const bool allowBdaElision = !useScratch && staged.empty() && textures.empty() && stack.count <= 1;
    const aurora::AccessList bdaAccess = resolveLaunchAccessHint(r, bdaHint, allowBdaElision);
    if (auto rc = aurora::dispatchBda(r.device, r.queue, r.family, r.props.limits, grid, block,
                                     activeCode, activeBytes, dispatchData, activeArgBytes,
                                     activeIndirect, activeDynamicWords, nullptr, &stack,
                                     &bdaAccess)) return rc;
    r.mark(stream);
    if (auto rc = finishLaunch(r, staged)) return rc;
    return stop ? recordEvent(r, stream, stop) : hipSuccess;
}

hipError_t aurora::launchBda(dim3 grid, dim3 block, size_t shared, hipStream_t stream,
                             const uint32_t* code, size_t bytes, const void* argData, size_t argBytes,
                             const void* const* tracked, size_t count, size_t staticBytes, bool dynamic,
                             bool indirect, bool needsHalf, bool needsDouble, bool needsAtomics64,
                             uint32_t subgroupOps, uint32_t minWarpSize, hipEvent_t start, hipEvent_t stop,
                             uint32_t staticSpillBytes, uint32_t scratchOffset,
                             const uint32_t* spillCode, size_t spillBytes,
                             uint32_t spillArgBytes, uint32_t spillScratchOffset,
                             bool spillIndirectArgs) {
    const ActiveLaunchHint bdaHint = takeLaunchAccessHint();
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkCapture(stream)) return rc;
        return launchBdaLocked(r, r.capture ? r.capture->data.get() : nullptr, grid, block, shared,
                               stream, code, bytes, argData, argBytes, tracked, count, staticBytes,
                               dynamic, indirect, needsHalf, needsDouble, needsAtomics64,
                               subgroupOps, minWarpSize, start, stop, nullptr, staticSpillBytes,
                               scratchOffset, spillCode, spillBytes, spillArgBytes,
                               spillScratchOffset, spillIndirectArgs, bdaHint);
    });
}

// The module and registered-function entry points share one packing ABI.
// Module globals are already allocated. Registered globals use shadow keys.
static hipError_t packBda(Runtime& r, Graph* capture, const aurora::KernelInfo& k, dim3 grid,
                          dim3 block, size_t shared, hipStream_t stream, void** args, void** extra,
                          hipEvent_t start, hipEvent_t stop, const aurora::KernelRegistration* entry,
                          const ActiveLaunchHint& bdaHint) {
    if (!r.hasBda) return hipErrorNotSupported;
    if ((args && extra) || (!args && !extra && k.argSpecCount) || (k.argSpecCount && !k.argSpecs) ||
        (k.ptrPatchCount && !k.ptrPatches) || (k.symbolCount && (!k.symbols || !k.symbolOffsets)))
        return hipErrorInvalidValue;
    const unsigned char* buffer = nullptr;
    size_t size = 0;
    if (auto rc = aurora::packedArguments(extra, buffer, size)) return rc;
    std::vector<unsigned char> data(k.argBytes);
    std::vector<const void*> tracked;
    auto patch = [&](uint32_t offset) {
        const void* ptr;
        std::memcpy(&ptr, data.data() + offset, sizeof(ptr));
        tracked.push_back(ptr);
        uint64_t address = deviceAddressLocked(r, ptr);
        std::memcpy(data.data() + offset, &address, sizeof(address));
    };
    uint32_t next = 0;
    for (uint32_t i = 0; i < k.argSpecCount; ++i) {
        auto spec = k.argSpecs[i];
        if (!spec.size || spec.offset > k.argBytes || spec.size > k.argBytes - spec.offset ||
            (spec.kind && (spec.kind != 1 || spec.size != 8)) ||
            (buffer && (spec.offset > size || spec.size > size - spec.offset))) return hipErrorInvalidValue;
        const void* src = buffer ? buffer + spec.offset : args[i];
        if (!src) return hipErrorInvalidValue;
        std::memcpy(data.data() + spec.offset, src, spec.size);
        if (spec.kind) patch(spec.offset);
        while (next < k.ptrPatchCount && k.ptrPatches[next].offset < spec.offset + spec.size) {
            auto offset = k.ptrPatches[next++].offset;
            if (spec.kind || offset < spec.offset || spec.offset + spec.size - offset < 8)
                return hipErrorInvalidValue;
            patch(offset);
        }
    }
    if (next != k.ptrPatchCount) return hipErrorInvalidValue;
    for (uint32_t i = 0; i < k.symbolCount; ++i) {
        auto offset = k.symbolOffsets[i];
        if (offset > k.argBytes || k.argBytes - offset < 8) return hipErrorInvalidValue;
        const void* ptr = k.symbols[i];
        if (entry) {
            void* resolved;
            if (auto rc = resolveSymbol(r, ptr, resolved)) return rc;
            ptr = resolved;
        } else if (auto image = aurora::boundTexture(ptr)) ptr = image;
        std::memcpy(data.data() + offset, &ptr, sizeof(ptr));
        patch(offset);
    }
    return launchBdaLocked(r, capture, grid, block, shared, stream, k.code, k.bytes,
                           data.data(), data.size(), tracked.data(), tracked.size(), k.staticBytes,
                           k.dynamic, k.indirectArgs, k.needsHalf, k.needsDouble, k.needsAtomics64,
                           k.subgroupOps, k.minWarpSize, start, stop, entry, k.staticSpillBytes,
                           k.scratchOffset, k.spillCode, k.spillBytes, k.spillArgBytes,
                           k.spillScratchOffset, k.spillIndirectArgs, bdaHint);
}

hipError_t aurora::launchModuleBda(const KernelInfo& k, dim3 grid, dim3 block, size_t shared,
                                   hipStream_t stream, void** args, void** extra, hipEvent_t start, hipEvent_t stop) {
    const ActiveLaunchHint bdaHint = takeLaunchAccessHint();
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkCapture(stream)) return rc;
        return packBda(r, r.capture ? r.capture->data.get() : nullptr, k, grid, block, shared,
                       stream, args, extra, start, stop, nullptr, bdaHint);
    });
}

namespace {
hipError_t launchAddress(Runtime& r, Graph* capture, const void* key, dim3 grid, dim3 block,
                         void** args, size_t shared, hipStream_t stream,
                         hipFunction_t handle = nullptr, void** extra = nullptr,
                         hipEvent_t start = nullptr, hipEvent_t stop = nullptr,
                         const ActiveLaunchHint& launchHint = {}) {
    auto& table = registry();
    std::lock_guard guard(table.mutex);
    auto* entry = table.head;
    while (entry && (handle ? entry->handle != handle : entry->address != key))
        entry = entry->next;
    if (!entry) {
        return handle ? hipErrorInvalidResourceHandle : hipErrorInvalidDeviceFunction;
    }
    const auto& k = entry->info;
    if (shared > r.sharedLimit(k.bda && (k.spillCode || k.staticSpillBytes))) {
        return hipErrorInvalidValue;
    }
    if (k.maxThreads && !aurora::fitsLaunchBounds(block, k.maxThreads)) {
        return hipErrorInvalidConfiguration;
    }
    if (k.bda)
        return packBda(r, capture, k, grid, block, shared, stream, args, extra, start, stop, entry,
                       launchHint);
    if (extra && !handle) return hipErrorNotSupported;
    std::vector<const void*> pointers;
    std::vector<uint32_t> scalars;
    if (auto rc = aurora::decodeArguments(k.layout, args, extra, pointers, scalars)) return rc;
    for (uint32_t i = 0; i < k.symbolCount; ++i) {
        void* data;
        if (auto rc = resolveSymbol(r, k.symbols[i], data)) return rc;
        pointers.push_back(data);
    }
    return launchLocked(r, capture, grid, block, shared, stream, k.code, k.bytes, pointers,
                        std::move(scalars), k.staticBytes, k.dynamic, true, k.halfMask,
                        k.needsHalf, k.subgroupOps, k.minWarpSize, k.vec2Mask, k.vec4Mask, k.nullMask, entry, start, stop,
                        launchHint);
}
} // namespace

hipError_t aurora::launchSymbol(hipFunction_t handle, dim3 grid, dim3 block, size_t shared,
                                hipStream_t stream, void** args, void** extra, hipEvent_t start, hipEvent_t stop) {
    const ActiveLaunchHint launchHint = takeLaunchAccessHint();
    if (!handle) {
        return hipErrorInvalidResourceHandle;
    }
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) {
            return hipErrorInvalidValue;
        }
        if (auto rc = r.checkCapture(stream)) {
            return rc;
        }
        return launchAddress(r, r.capture ? r.capture->data.get() : nullptr, nullptr, grid, block, args, shared, stream, handle, extra, start, stop, launchHint);
    });
}

hipError_t hipLaunchKernel(const void* address, dim3 grid, dim3 block, void** args,
                           size_t shared, hipStream_t stream) {
    // Library handles are generated integer keys. Avoid taking the module
    // mutex on ordinary host addresses. Consult the module index before
    // entering the device lock, matching hipModuleLaunchKernel lock order.
    auto key = reinterpret_cast<uintptr_t>(address);
    if (key && key < aurora::nextHandle.load(std::memory_order_relaxed)) {
        if (auto fn = aurora::libraryFunction(reinterpret_cast<hipKernel_t>(key))) {
            if (shared > UINT32_MAX) {
                aurora::clearBdaAccessHint();
                return record(hipErrorInvalidConfiguration);
            }
            return hipModuleLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                         unsigned(shared), stream, args, nullptr);
        }
    }
    const ActiveLaunchHint launchHint = takeLaunchAccessHint();
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) {
            return hipErrorInvalidValue;
        }
        if (auto rc = r.checkCapture(stream)) {
            return rc;
        }
        return launchAddress(r, r.capture ? r.capture->data.get() : nullptr, address, grid, block, args, shared, stream, nullptr, nullptr, nullptr, nullptr, launchHint);
    });
}

// All streams currently share a single ordered compute queue. A wait may
// therefore also finish unrelated work submitted from another stream.
// The single compute queue cannot schedule by priority. Expose ROCm's range,
// clamp requests to it and retain the result as a hint.
constexpr int leastPriority = 1, greatestPriority = -1;
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) {
    if (auto rc = hipInit(0)) return rc;
    if (least) *least = leastPriority;
    if (greatest) *greatest = greatestPriority;
    return hipSuccess;
}
hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned flags, int priority) {
    if (auto rc = hipStreamCreateWithFlags(stream, flags)) return rc;
    hipStreamAttrValue value{};
    value.priority = priority;
    return hipStreamSetAttribute(*stream, hipStreamAttributePriority, &value);
}
int hipGetStreamDeviceId(hipStream_t stream) {
    int device;
    return hipStreamGetDevice(stream, &device) ? hipInvalidDeviceId : device;
}
hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                               hipStream_t stream) {
    if (auto rc = hipMemcpyAsync(dst, src, bytes, kind, stream)) return rc;
    return hipStreamSynchronize(stream);
}
hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device) {
    if (!device) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        *device = 0;
        return hipSuccess;
    });
}
hipError_t hipStreamGetPriority(hipStream_t stream, int* priority) {
    if (!priority) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        *priority = r.attributes(stream).priority;
        return hipSuccess;
    });
}
hipError_t hipStreamGetId(hipStream_t stream, unsigned long long* id) {
    if (!id) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (stream == hipStreamPerThread) {
            static thread_local auto key = aurora::newHandle<hipStream_t>();
            *id = reinterpret_cast<uintptr_t>(key);
        } else *id = r.legacy(stream) ? 0 : reinterpret_cast<uintptr_t>(stream);
        return hipSuccess;
    });
}
hipError_t hipStreamGetAttribute(hipStream_t stream, hipStreamAttrID attr, hipStreamAttrValue* value) {
    if (!value || (attr != hipStreamAttributePriority && attr != hipStreamAttributeSynchronizationPolicy))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        const auto& info = r.attributes(stream);
        if (attr == hipStreamAttributePriority) value->priority = info.priority;
        else value->syncPolicy = info.policy;
        return hipSuccess;
    });
}
hipError_t hipStreamSetAttribute(hipStream_t stream, hipStreamAttrID attr, const hipStreamAttrValue* value) {
    if (!value || (attr != hipStreamAttributePriority && attr != hipStreamAttributeSynchronizationPolicy))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        auto& info = r.attributes(stream);
        if (attr == hipStreamAttributePriority) {
            info.priority = std::clamp(value->priority, greatestPriority, leastPriority);
            return hipSuccess;
        }
        if (value->syncPolicy < hipSyncPolicyAuto || value->syncPolicy > hipSyncPolicyBlockingSync)
            return hipErrorInvalidValue;
        info.policy = value->syncPolicy;
        return hipSuccess;
    });
}
hipError_t hipStreamCopyAttributes(hipStream_t dst, hipStream_t src) {
    return locked([&](Runtime& r) {
        if (!r.valid(src) || !r.valid(dst)) return hipErrorInvalidResourceHandle;
        const auto& from = r.attributes(src);
        auto& to = r.attributes(dst);
        to.priority = from.priority;
        to.policy = from.policy;
        return hipSuccess;
    });
}
hipError_t hipStreamCreate(hipStream_t* stream) {
    return hipStreamCreateWithFlags(stream, hipStreamDefault);
}
hipError_t hipStreamGetFlags(hipStream_t stream, unsigned* flags) {
    // Match ROCm, which has no creation flags for the null stream.
    if (!stream || !flags)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream))
            return hipErrorInvalidResourceHandle;
        *flags = r.legacy(stream) ? hipStreamDefault : r.streamInfo(stream).flags;
        return hipSuccess;
    });
}
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned flags) {
    if (!stream || (flags & ~hipStreamNonBlocking))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto item = std::make_unique<ihipStream_t>();
        item->flags = flags;
        auto handle = aurora::newHandle<hipStream_t>();
        r.streams.emplace(handle, std::move(item));
        *stream = handle;
        return hipSuccess;
    });
}
// Vulkan has no portable per-stream CU scheduling controls. Retain the
// requested affinity as a hint, clipped to the device's active CU count.
static uint32_t cuMaskWord(unsigned units, unsigned word) {
    if (word > units / 32) return 0;
    return word < units / 32 ? UINT32_MAX : (1u << (units % 32)) - 1;
}
hipError_t hipExtStreamCreateWithCUMask(hipStream_t* out, uint32_t size, const uint32_t* mask) {
    if (!out || !size || !mask) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto item = std::make_unique<ihipStream_t>();
        auto units = r.computeUnits();
        for (unsigned i = 0; i < size && i <= (units - 1) / 32; ++i)
            item->mask.push_back(mask[i] & cuMaskWord(units, i));
        if (std::all_of(item->mask.begin(), item->mask.end(), [](auto word) { return !word; }))
            item->mask.clear();
        auto id = aurora::newHandle<hipStream_t>();
        r.streams.emplace(id, std::move(item));
        *out = id;
        return hipSuccess;
    });
}
hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t size, uint32_t* mask) {
    if (!size || !mask) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidHandle;
        unsigned units = r.computeUnits();
        auto custom = r.legacy(stream) ? nullptr : &r.streamInfo(stream).mask;
        for (unsigned i = 0; i < size; ++i)
            mask[i] = !custom || custom->empty() ? cuMaskWord(units, i)
                      : i < custom->size() ? (*custom)[i] : 0;
        return hipSuccess;
    });
}

hipError_t hipExtMallocWithFlags(void** ptr, size_t bytes, unsigned flags) {
    if (flags > hipDeviceMallocContiguous || (flags == hipMallocSignalMemory && bytes != 8))
        return record(hipErrorInvalidValue);
    if (flags > hipMallocSignalMemory) return record(hipErrorNotSupported);
    return allocate(ptr, bytes, hipMemoryTypeDevice, flags);
}

namespace {
struct StreamValue {
    Allocation* allocation;
    void* address;
    uint64_t value, mask;
    unsigned flags;
    bool wait, wide;

    template<class T> void execute() const {
        auto p = static_cast<T*>(address);
        T v = T(value);
        if (!wait) {
            if (flags == hipExtStreamWriteValueIncrement) __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
            else if (flags == hipExtStreamWriteValueDecrement) __atomic_fetch_sub(p, v, __ATOMIC_ACQ_REL);
            else __atomic_store_n(p, v, __ATOMIC_RELEASE);
            return;
        }
        for (;;) {
            T x = __atomic_load_n(p, __ATOMIC_ACQUIRE) & T(mask);
            if ((flags == hipStreamWaitValueEq && x == v) ||
                (flags == hipStreamWaitValueGte && x >= v) ||
                (flags == hipStreamWaitValueAnd && (x & v)) ||
                (flags == hipStreamWaitValueNor && T(~(x | v)) & T(mask))) return;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    void run() const { wide ? execute<uint64_t>() : execute<uint32_t>(); }
};
using StreamValues = std::vector<StreamValue>;
hipError_t decodeValues(Runtime& r, unsigned count, const hipStreamBatchMemOpParams* params, uint64_t mask,
                        StreamValues& ops, bool& writesOnly) {
    ops.reserve(count);
    writesOnly = true;
    for (unsigned i = 0; i < count; ++i) {
        auto op = params[i].operation;
        bool wait = op == hipStreamMemOpWaitValue32 || op == hipStreamMemOpWaitValue64;
        bool wide = op == hipStreamMemOpWaitValue64 || op == hipStreamMemOpWriteValue64;
        if (!wait && op != hipStreamMemOpWriteValue32 && op != hipStreamMemOpWriteValue64)
            return hipErrorInvalidValue;
        auto& arg = wait ? params[i].waitValue : params[i].writeValue;
        unsigned width = wide ? 8 : 4;
        auto span = r.find(arg.address);
        if (uintptr_t(arg.address) % width || span.remaining < width)
            return hipErrorInvalidValue;
        if (span.alloc) {
            if (!span.alloc->data) return hipErrorNotSupported;
            if (!wait && span.alloc->readOnly) return hipErrorNotPermitted;
        }
        if (wait ? arg.flags > hipStreamWaitValueNor :
            arg.flags && arg.flags != hipExtStreamWriteValueIncrement &&
                         arg.flags != hipExtStreamWriteValueDecrement) return hipErrorInvalidValue;
        ops.push_back({span.alloc, span.host(), wide ? arg.value64 : arg.value, mask, arg.flags, wait, wide});
        writesOnly &= !wait;
    }
    return hipSuccess;
}
hipError_t enqueueValues(Runtime& r, hipStream_t stream, const std::shared_ptr<StreamValues>& ops) {
    auto run = [](void* data) {
        for (auto& op : *static_cast<StreamValues*>(data)) op.run();
    };
    if (auto rc = aurora::enqueueHost(r.device, r.queue, {run, ops.get()}, nullptr, stream, ops)) return rc;
    for (auto& op : *ops) op.allocation->signalUse = aurora::submitted();
    return hipSuccess;
}
hipError_t streamValues(hipStream_t stream, unsigned count, const hipStreamBatchMemOpParams* params,
                        uint64_t mask = UINT64_MAX) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorContextIsDestroyed;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        auto ops = std::make_shared<StreamValues>();
        bool writesOnly;
        if (auto rc = decodeValues(r, count, params, mask, *ops, writesOnly)) return rc;
        // A ready stream may release a pending wait on the single queue.
        // Queueing its write behind that wait would deadlock the worker.
        if (writesOnly && r.tail(stream) <= aurora::completed()) {
            for (auto& op : *ops) op.run();
            return hipSuccess;
        }
        if (auto rc = enqueueValues(r, stream, ops)) return rc;
        r.mark(stream);
        return hipSuccess;
    });
}
template<class T>
hipError_t singleValue(hipStream_t stream, void* ptr, T value, unsigned flags, T mask, bool wait) {
    hipStreamBatchMemOpParams p{};
    auto& arg = wait ? p.waitValue : p.writeValue;
    if constexpr (sizeof(T) == 4) {
        arg.operation = wait ? hipStreamMemOpWaitValue32 : hipStreamMemOpWriteValue32;
        arg.value = value;
    } else {
        arg.operation = wait ? hipStreamMemOpWaitValue64 : hipStreamMemOpWriteValue64;
        arg.value64 = value;
    }
    arg.address = ptr;
    arg.flags = flags;
    return streamValues(stream, 1, &p, mask);
}
} // namespace

hipError_t hipStreamWriteValue32(hipStream_t s, void* ptr, uint32_t v, unsigned flags) {
    return singleValue(s, ptr, v, flags, UINT32_MAX, false);
}
hipError_t hipStreamWriteValue64(hipStream_t s, void* ptr, uint64_t v, unsigned flags) {
    return singleValue(s, ptr, v, flags, UINT64_MAX, false);
}
hipError_t hipStreamWaitValue32(hipStream_t s, void* ptr, uint32_t v, unsigned flags, uint32_t mask) {
    return singleValue(s, ptr, v, flags, mask, true);
}
hipError_t hipStreamWaitValue64(hipStream_t s, void* ptr, uint64_t v, unsigned flags, uint64_t mask) {
    return singleValue(s, ptr, v, flags, mask, true);
}
hipError_t hipStreamBatchMemOp(hipStream_t s, unsigned count, hipStreamBatchMemOpParams* ops,
                               unsigned flags) {
    if (!ops || !count || count >= 256 || flags) return record(hipErrorInvalidValue);
    return streamValues(s, count, ops);
}

hipError_t hipStreamDestroy(hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (auto it = r.findCapture(stream); it != r.captures.end()) return it->second.invalidate();
        return r.streams.erase(stream) ? hipSuccess : hipErrorInvalidResourceHandle;
    });
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (auto rc = r.checkUncaptured(stream)) return rc;
        return r.valid(stream) ? r.waitThrough(r.tail(stream))
                               : hipErrorInvalidResourceHandle;
    });
}
hipError_t hipStreamQuery(hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (auto rc = r.checkUncaptured(stream)) return rc;
        return r.valid(stream) ? aurora::queryThrough(r.device, r.ownTail(stream))
                               : hipErrorInvalidResourceHandle;
    });
}

// Host pointers may refer to pageable memory. Complete their copies before
// returning so the caller can immediately reuse the storage. Aligned device
// transfers stay in the same queue as compute.
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream) {
    return hipMemcpy2DAsync(dst, bytes, src, bytes, bytes, 1, kind, stream);
}

hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream))
            return hipErrorInvalidResourceHandle;
        if (auto e = r.checkCapture(stream))
            return e;
        if (!width || !height)
            return hipSuccess;
        if (!dst || !src)
            return hipErrorInvalidValue;
        if (auto rc = checkPitch(r, dst, dpitch, src, spitch, width, height)) return rc;
        if (auto rc = aurora::resolveVmmRows(dst, dpitch, width, height, true))
            return rc;
        if (auto rc = aurora::resolveVmmRows(src, spitch, width, height, false))
            return rc;
        auto d = r.find(dst), s = r.find(src);
        if (!fitsRows(dpitch, width, height, d) || !fitsRows(spitch, width, height, s))
            return hipErrorInvalidValue;
        if (auto e = validateCopy(d, s, kind))
            return e;
        if (copiesWords(d, dpitch, s, spitch, width, height)) {
            auto submit = [=](Runtime& ctx, aurora::CompiledGraph* recording = nullptr) {
                return aurora::transfer(ctx.device, ctx.queue, ctx.family, d.alloc->buffer,
                                        d.offset, s.alloc->buffer, s.offset, width, 0, height,
                                        dpitch, spitch, 1, 0, 0, recording,
                                        d.alloc->externalOwned, s.alloc->externalOwned);
            };
            if (r.capture) {
                r.capture->data->commands.emplace_back(hipGraphNodeTypeMemcpy, submit);
                auto& cmd = r.capture->data->commands.back();
                cmd.gpuOnly = graphDeviceCopy(kind);
                hipMemcpy3DParms p{};
                p.srcPtr = make_hipPitchedPtr(const_cast<void*>(src), spitch, width, height);
                p.dstPtr = make_hipPitchedPtr(dst, dpitch, width, height);
                p.extent = make_hipExtent(width, height, 1);
                p.kind = kind;
                cmd.params = std::make_shared<NodeParams>(p);
                r.capture->data->remember(cmd, d.alloc);
                r.capture->data->remember(cmd, s.alloc);
                return hipSuccess;
            }
            auto e = submit(r);
            if (!e)
                r.mark(stream);
            return e;
        }
        if ((d.alloc && !d.alloc->data) || (s.alloc && !s.alloc->data)) {
            if (r.capture)
                return hipErrorNotSupported;
            return stageUnmappedCopy(r, d, dst, dpitch, 0, s, src, spitch, 0, width, height, 1);
        }
        if (r.capture) {
            auto& graph = *r.capture->data;
            auto& cmd = graph.commands.emplace_back(hipGraphNodeTypeMemcpy, nullptr);
            hipMemcpy3DParms p{};
            p.srcPtr = make_hipPitchedPtr(const_cast<void*>(src), spitch, width, height);
            p.dstPtr = make_hipPitchedPtr(dst, dpitch, width, height);
            p.extent = make_hipExtent(width, height, 1);
            p.kind = kind;
            prepareHostCopy(graph, cmd, p, {d, d.host(dst), dpitch}, {s, s.host(src), spitch});
            return hipSuccess;
        }
        if (auto e = aurora::synchronize(r.device))
            return e;
        for (size_t row = 0; row < height; ++row)
            copyRow(d.host(dst) + row * dpitch, s.host(src) + row * spitch, width, s.alloc);
        return hipSuccess;
    });
}

hipError_t hipMemAllocPitch(hipDeviceptr_t* dst, size_t* pitch, size_t width, size_t height,
                            unsigned elementSizeBytes) {
    if (elementSizeBytes != 4 && elementSizeBytes != 8 && elementSizeBytes != 16)
        return record(hipErrorInvalidValue);
    return hipMallocPitch(dst, pitch, width, height);
}
hipError_t hipMemPtrGetInfo(void* ptr, size_t* size) {
    if (!size) return record(hipErrorInvalidValue);
    if (!ptr) {
        *size = 0;
        return hipSuccess;
    }
    return locked([&](Runtime& r) {
        auto a = r.find(ptr).alloc;
        if (!a) return hipErrorInvalidValue;
        *size = a->size;
        return hipSuccess;
    });
}

hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, const void* src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}
hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, const void* src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
}
hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}
hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream);
}
hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
}

namespace {
// Count and width use elements, while pitch and Vulkan transfer sizes use
// bytes. Keep byte fills and typed fills on the same capture/ordering path.
template<typename T>
hipError_t fillRows(void* dst, size_t pitch, T value, size_t count, size_t height,
                    bool async, hipStream_t stream, const char* api = __builtin_FUNCTION()) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4);
    if (!async && (!count || !height)) return hipSuccess;
    return locked([&](Runtime& r) {
        if (async) {
            if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
            if (auto e = r.checkCapture(stream)) return e;
        }
        if (!count || !height) return hipSuccess;
        if (count > SIZE_MAX / sizeof(T)) return hipErrorInvalidValue;
        size_t width = count * sizeof(T);
        if (auto rc = aurora::resolveVmmRows(dst, pitch, width, height, true))
            return rc;
        auto d = r.find(dst);
        if (!d.alloc || d.offset % sizeof(T) || (height > 1 && pitch % sizeof(T)) ||
            !fitsRows(pitch, width, height, d))
            return hipErrorInvalidValue;
        if (d.alloc->readOnly) return hipErrorNotPermitted;
        if ((async || !d.alloc->data) && !d.alloc->staging &&
            !((d.offset | width | (height > 1 ? pitch : 0)) & 3)) {
            uint32_t word = uint32_t(value);
            if constexpr (sizeof(T) == 1) word *= 0x01010101u;
            if constexpr (sizeof(T) == 2) word *= 0x00010001u;
            auto submit = [=](Runtime& ctx, aurora::CompiledGraph* recording = nullptr) {
                return aurora::transfer(ctx.device, ctx.queue, ctx.family, d.alloc->buffer,
                                        d.offset, VK_NULL_HANDLE, 0, width,
                                        word, height, pitch, 0, 1, 0, 0, recording,
                                        d.alloc->externalOwned, false);
            };
            if (r.capture) {
                r.capture->data->commands.emplace_back(hipGraphNodeTypeMemset, submit);
                auto& cmd = r.capture->data->commands.back();
                cmd.gpuOnly = true;
                cmd.params = std::make_shared<NodeParams>(hipMemsetParams{
                    dst, sizeof(T), height, pitch, unsigned(value), count});
                r.capture->data->remember(cmd, d.alloc);
                return hipSuccess;
            }
            auto e = submit(r);
            if (!e)
                r.mark(stream);
            return e;
        }
        if (!d.alloc->data)
            return hipErrorNotSupported;
        if (r.capture) {
            auto& graph = *r.capture->data;
            auto& cmd = graph.commands.emplace_back(hipGraphNodeTypeMemset, nullptr);
            unsigned word = uint32_t(value);
            if constexpr (sizeof(T) == 1) word = (word & 255u) * 0x01010101u;
            if constexpr (sizeof(T) == 2) word = (word & 65535u) * 0x00010001u;
            cmd.params = std::make_shared<NodeParams>(hipMemsetParams{
                dst, sizeof(T), height, pitch, unsigned(value), count});
            graph.remember(cmd, d.alloc);
            prepareHostFill(cmd, d.host(), pitch, width, height, word);
            return hipSuccess;
        }
        if (!async) {
            if (auto rc = r.checkImplicit()) return rc;
        }
        if (auto e = aurora::synchronize(r.device)) return e;
        for (size_t row = 0; row < height; ++row) {
            char* ptr = d.host() + row * pitch;
            if constexpr (sizeof(T) == 1)
                std::memset(ptr, value, width);
            else
                for (size_t i = 0; i < width; i += sizeof(T))
                    std::memcpy(ptr + i, &value, sizeof(T));
        }
        return hipSuccess;
    }, api);
}
} // namespace

hipError_t hipMemset(void* dst, int value, size_t bytes) {
    return hipMemsetD8(dst, static_cast<unsigned char>(value), bytes);
}
hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t stream) {
    return hipMemsetD8Async(dst, static_cast<unsigned char>(value), bytes, stream);
}
hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width, size_t height) {
    return hipMemsetD2D8(dst, pitch, static_cast<unsigned char>(value), width, height);
}
hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height,
                            hipStream_t stream) {
    return hipMemsetD2D8Async(dst, pitch, static_cast<unsigned char>(value), width, height, stream);
}

hipError_t hipMemsetD8(hipDeviceptr_t dst, unsigned char value, size_t count) {
    return fillRows(dst, count * sizeof(value), value, count, 1, false, nullptr);
}
hipError_t hipMemsetD8Async(hipDeviceptr_t dst, unsigned char value, size_t count, hipStream_t stream) {
    return fillRows(dst, count * sizeof(value), value, count, 1, true, stream);
}
hipError_t hipMemsetD2D8(hipDeviceptr_t dst, size_t pitch, unsigned char value, size_t width, size_t height) {
    return fillRows(dst, pitch, value, width, height, false, nullptr);
}
hipError_t hipMemsetD2D8Async(hipDeviceptr_t dst, size_t pitch, unsigned char value, size_t width, size_t height, hipStream_t stream) {
    return fillRows(dst, pitch, value, width, height, true, stream);
}
hipError_t hipMemsetD16(hipDeviceptr_t dst, unsigned short value, size_t count) {
    return fillRows(dst, count * sizeof(value), value, count, 1, false, nullptr);
}
hipError_t hipMemsetD16Async(hipDeviceptr_t dst, unsigned short value, size_t count, hipStream_t stream) {
    return fillRows(dst, count * sizeof(value), value, count, 1, true, stream);
}
hipError_t hipMemsetD2D16(hipDeviceptr_t dst, size_t pitch, unsigned short value, size_t width, size_t height) {
    return fillRows(dst, pitch, value, width, height, false, nullptr);
}
hipError_t hipMemsetD2D16Async(hipDeviceptr_t dst, size_t pitch, unsigned short value, size_t width, size_t height, hipStream_t stream) {
    return fillRows(dst, pitch, value, width, height, true, stream);
}
hipError_t hipMemsetD32(hipDeviceptr_t dst, int value, size_t count) {
    return fillRows(dst, count * sizeof(value), value, count, 1, false, nullptr);
}
hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, size_t count, hipStream_t stream) {
    return fillRows(dst, count * sizeof(value), value, count, 1, true, stream);
}
hipError_t hipMemsetD2D32(hipDeviceptr_t dst, size_t pitch, unsigned int value, size_t width, size_t height) {
    return fillRows(dst, pitch, value, width, height, false, nullptr);
}
hipError_t hipMemsetD2D32Async(hipDeviceptr_t dst, size_t pitch, unsigned int value, size_t width, size_t height, hipStream_t stream) {
    return fillRows(dst, pitch, value, width, height, true, stream);
}

// No Vulkan memory or semaphore is exported. An event token identifies
// local creation so the same process cannot import its own event.
hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle, hipEvent_t event) {
    if (!handle || !event) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.events.find(event);
        if (it == r.events.end() || !it->second->interprocess) return hipErrorInvalidHandle;
        auto pid = getpid();
        *handle = {};
        std::memcpy(handle->reserved, &pid, sizeof(pid));
        std::memcpy(handle->reserved + sizeof(pid), &event, sizeof(event));
        return hipSuccess;
    });
}
hipError_t hipIpcOpenEventHandle(hipEvent_t* event, hipIpcEventHandle_t handle) {
    if (!event) return record(hipErrorInvalidValue);
    pid_t pid;
    std::memcpy(&pid, handle.reserved, sizeof(pid));
    if (pid <= 0) return record(hipErrorInvalidHandle);
    return record(pid == getpid() ? hipErrorInvalidContext : hipErrorNotSupported);
}
hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* ptr) {
    if (!handle || !ptr) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto span = r.find(ptr);
        if (!span.alloc || span.offset || span.alloc->type != hipMemoryTypeDevice)
            return hipErrorInvalidValue;
        return hipErrorNotSupported;
    });
}
hipError_t hipIpcOpenMemHandle(void** ptr, hipIpcMemHandle_t, unsigned flags) {
    if (!ptr || flags != hipIpcMemLazyEnablePeerAccess) return record(hipErrorInvalidValue);
    return record(hipErrorNotSupported);
}
hipError_t hipIpcCloseMemHandle(void* ptr) {
    return record(ptr ? hipErrorNotSupported : hipErrorInvalidValue);
}

hipError_t hipEventCreate(hipEvent_t* event) {
    return hipEventCreateWithFlags(event, hipEventDefault);
}
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags) {
    if (!event || ((flags & hipEventInterprocess) && !(flags & hipEventDisableTiming)) ||
        (flags & ~(hipEventInterprocess | hipEventBlockingSync | hipEventDisableTiming | hipEventDisableSystemFence |
                            hipEventReleaseToDevice | hipEventReleaseToSystem)) ||
        ((flags & hipEventReleaseToDevice) && (flags & hipEventReleaseToSystem)))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto item = std::make_unique<ihipEvent_t>();
        item->interprocess = flags & hipEventInterprocess;
        item->timed = !(flags & hipEventDisableTiming);
        auto handle = aurora::newHandle<hipEvent_t>();
        r.events.emplace(handle, std::move(item));
        *event = handle;
        return hipSuccess;
    });
}
hipError_t hipEventDestroy(hipEvent_t event) {
    return locked([&](Runtime& r) {
        for (auto& item : r.captures) item.second.events.erase(event);
        return r.events.erase(event) ? hipSuccess : hipErrorInvalidResourceHandle;
    });
}
namespace {
hipError_t streamEvent(hipStream_t stream, hipEvent_t event, unsigned flags, hipGraphNodeType kind) {
    return locked([&](Runtime& r) {
        if (flags > 1) return hipErrorInvalidValue;
        if (!r.valid(stream) || !r.events.count(event)) return hipErrorInvalidResourceHandle;
        // An internal event snapshots dependencies. A wait can fork a
        // second stream into this capture or join its work back in.
        if (!flags && kind == hipGraphNodeTypeWaitEvent) {
            for (auto& item : r.captures) {
                auto& c = item.second;
                auto found = c.events.find(event);
                if (found == c.events.end()) continue;
                if (r.legacy(stream)) return c.invalidate(hipErrorStreamCaptureImplicit);
                auto existing = r.findCapture(stream);
                if (existing != r.captures.end() && &existing->second != &c)
                    return c.invalidate(hipErrorStreamCaptureMerge);
                auto& deps = c.streams[stream];
                for (auto node : found->second)
                    if (std::find(deps.begin(), deps.end(), node) == deps.end()) deps.push_back(node);
                return hipSuccess;
            }
        }
        if (auto rc = r.checkCapture(stream)) return rc;
        if (kind == hipGraphNodeTypeEventRecord)
            for (auto& item : r.captures) item.second.events.erase(event);
        if (r.capture) {
            if (!flags) {
                if (kind == hipGraphNodeTypeEventRecord) r.recording->events[event] = *r.parents;
                return hipSuccess;
            }
            r.capture->data->events.insert(event);
            r.capture->data->commands.emplace_back(kind, nullptr);
            r.capture->data->commands.back().event = event;
            return hipSuccess;
        }
        if (kind == hipGraphNodeTypeEventRecord) return recordEvent(r, stream, event);
        // On the single ordered queue all new submissions follow this
        // marker. Keep it for queries before the stream submits more work.
        r.depend(stream, r.events.at(event)->marker);
        return hipSuccess;
    });
}
} // namespace

hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned flags) {
    return streamEvent(stream, event, flags, hipGraphNodeTypeEventRecord);
}
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
    return hipEventRecordWithFlags(event, stream, hipEventRecordDefault);
}
hipError_t hipEventQuery(hipEvent_t event) {
    return locked([&](Runtime& r) {
        if (!r.events.count(event)) return hipErrorInvalidResourceHandle;
        for (auto& item : r.captures)
            if (item.second.events.count(event)) return item.second.invalidate(hipErrorCapturedEvent);
        return aurora::queryThrough(r.device, r.events.at(event)->marker);
    });
}
hipError_t hipEventSynchronize(hipEvent_t event) {
    return locked([&](Runtime& r) {
        if (!r.events.count(event)) return hipErrorInvalidResourceHandle;
        for (auto& item : r.captures)
            if (item.second.events.count(event)) return item.second.invalidate(hipErrorCapturedEvent);
        return r.waitThrough(r.events.at(event)->marker);
    });
}
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags) {
    return streamEvent(stream, event, flags, hipGraphNodeTypeWaitEvent);
}

hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    if (!ms)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto first = r.events.find(start), last = r.events.find(stop);
        if (first == r.events.end() || last == r.events.end() ||
            !first->second->timed || !last->second->timed)
            return hipErrorInvalidResourceHandle;
        // Two completed events may still have a queued timestamp.
        auto& a = *first->second;
        auto& b = *last->second;
        if (a.timestamp && b.timestamp && std::max(a.marker, b.marker) <= aurora::completed()) {
            const auto through = std::max(aurora::timestampSerial(a.timestamp),
                                          aurora::timestampSerial(b.timestamp));
            if (through > aurora::completed()) {
                if (auto rc = r.waitThrough(through)) return rc;
            }
        }
        return aurora::elapsed(ms, a.timestamp, b.timestamp,
                               r.props.limits.timestampPeriod, r.timestampBits);
    });
}
hipError_t aurora::recordError(hipError_t error) { return record(error); }

aurora::CoopMatrixCaps aurora::coopMatrixCaps() {
    aurora::CoopMatrixCaps caps{};
    locked([&](Runtime& r) {
        caps.mask = r.coopMatrixMask;
        if (r.subgroupOps & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
            caps.mask |= aurora::SubgroupArithmetic;
        caps.subgroupSize = r.subgroupSize;
        caps.maxInvocations = r.props.limits.maxComputeWorkGroupInvocations;
        return hipSuccess;
    });
    return caps;
}

// Capture the ordered operations of one stream. The graph retains argument
// values and shader words, while the application owns allocation lifetimes.
static hipError_t mergeDependencies(const GraphView& view, std::vector<hipGraphNode_t>& list,
                                    const hipGraphNode_t* deps, size_t count) {
    if (count && !deps) return hipErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (view.index(deps[i]) == SIZE_MAX) return hipErrorInvalidValue;
        list.push_back(deps[i]);
    }
    std::sort(list.begin(), list.end(), std::less<hipGraphNode_t>{});
    list.erase(std::unique(list.begin(), list.end()), list.end());
    return hipSuccess;
}

static hipError_t beginCapture(hipStream_t stream, hipStreamCaptureMode mode,
                               hipGraph_t graph, const hipGraphNode_t* deps, size_t count) {
    return locked([&](Runtime& r) {
        if (r.legacy(stream)) return hipErrorStreamCaptureUnsupported;
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (unsigned(mode) > hipStreamCaptureModeRelaxed) return hipErrorInvalidValue;
        if (r.findCapture(stream) != r.captures.end() || r.captures.count(graph)) return hipErrorIllegalState;
        Runtime::Capture session;
        std::vector<hipGraphNode_t> parents;
        if (graph) {
            auto it = r.graphs.find(graph);
            if (it == r.graphs.end()) return hipErrorInvalidValue;
            if (auto rc = mergeDependencies(it->second, parents, deps, count)) return rc;
            if (it->second.owner) return hipErrorNotSupported;
            session.previous = std::make_unique<GraphView>(it->second);
        } else {
            graph = aurora::newHandle<hipGraph_t>();
            r.graphs.try_emplace(graph, std::make_shared<Graph>());
        }
        session.view = &r.graphs.at(graph);
        session.streams.emplace(stream, std::move(parents));
        session.id = ++r.captureId;
        session.owner = std::this_thread::get_id();
        session.origin = stream;
        session.mode = mode;
        r.captures.emplace(graph, std::move(session));
        return hipSuccess;
    });
}
hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode) {
    if (!mode || unsigned(*mode) > hipStreamCaptureModeRelaxed) return record(hipErrorInvalidValue);
    std::swap(*mode, Runtime::threadMode);
    return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
    return beginCapture(stream, mode, nullptr, nullptr, 0);
}
hipError_t hipStreamBeginCaptureToGraph(hipStream_t stream, hipGraph_t graph,
        const hipGraphNode_t* deps, const hipGraphEdgeData* data, size_t count, hipStreamCaptureMode mode) {
    if (!graph || data) return record(hipErrorInvalidValue);
    return beginCapture(stream, mode, graph, deps, count);
}
hipError_t hipStreamUpdateCaptureDependencies(hipStream_t stream, hipGraphNode_t* deps,
                                              size_t count, unsigned flags) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkCapture(stream)) return rc;
        if (!r.capture) return hipErrorIllegalState;
        if (flags > hipStreamSetCaptureDependencies) return hipErrorInvalidValue;
        std::vector<hipGraphNode_t> parents;
        if (flags == hipStreamAddCaptureDependencies) parents = *r.parents;
        if (auto rc = mergeDependencies(*r.capture, parents, deps, count)) return rc;
        *r.parents = std::move(parents);
        return hipSuccess;
    });
}
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus* status) {
    return hipStreamGetCaptureInfo(stream, status, nullptr);
}
hipError_t hipStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus* status,
                                   unsigned long long* id) {
    return hipStreamGetCaptureInfo_v2(stream, status, id);
}
hipError_t hipStreamGetCaptureInfo_v2(hipStream_t stream, hipStreamCaptureStatus* status,
        unsigned long long* id, hipGraph_t* graph, const hipGraphNode_t** deps, size_t* count) {
    if (!status)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream))
            return hipErrorInvalidResourceHandle;
        // A query does not invalidate the capture it would depend on.
        if (r.legacy(stream) && r.implicitCapture() != r.captures.end())
            return hipErrorStreamCaptureImplicit;
        auto it = r.findCapture(stream);
        if (it == r.captures.end()) {
            *status = hipStreamCaptureStatusNone;
            return hipSuccess;
        }
        auto& c = it->second;
        if (id) *id = c.id;
        *status = c.invalidated ? hipStreamCaptureStatusInvalidated : hipStreamCaptureStatusActive;
        if (!c.invalidated) {
            auto& frontier = c.streams.at(stream);
            if (graph) *graph = it->first;
            if (deps) *deps = frontier.empty() ? nullptr : frontier.data();
            if (count) *count = frontier.size();
        }
        return hipSuccess;
    });
}
// Private mapped-array bridge. Capture boundaries are recorded in command
// units so a library call can expand into any number of dispatches.
extern "C" hipError_t auroraCaptureCount(hipStream_t stream, size_t* count) {
    if (!count) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.findCapture(stream);
        if (it == r.captures.end()) return hipErrorInvalidValue;
        if (it->second.invalidated) return hipErrorStreamCaptureInvalidated;
        *count = it->second.view->data->commands.size();
        return hipSuccess;
    });
}
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph) {
    if (graph) *graph = nullptr;
    return locked([&](Runtime& r) {
        auto it = r.findCapture(stream);
        if (it == r.captures.end()) return hipErrorIllegalState;
        auto& c = it->second;
        if (c.origin != stream) return hipErrorStreamCaptureUnmatched;
        if (c.owner != std::this_thread::get_id() && c.mode != hipStreamCaptureModeRelaxed)
            return hipErrorStreamCaptureWrongThread;
        if (!graph) return hipErrorInvalidValue;
        auto error = c.invalidated ? hipErrorStreamCaptureInvalidated : hipSuccess;
        if (!error && c.streams.size() > 1) {
            // Capture appends edges in dependency order. Walk backwards
            // from the origin's final dependencies to find unjoined forks.
            std::set<hipGraphNode_t> joined(c.streams.at(stream).begin(), c.streams.at(stream).end());
            const auto& edges = c.view->data->edges;
            for (auto edge = edges.rbegin(); edge != edges.rend(); ++edge)
                if (joined.count(c.view->nodes[edge->second])) joined.insert(c.view->nodes[edge->first]);
            for (auto& branch : c.streams)
                for (auto node : branch.second)
                    if (!joined.count(node)) error = hipErrorStreamCaptureUnjoined;
        }
        const auto handle = it->first;
        auto previous = std::move(c.previous);
        r.captures.erase(it);
        if (error) {
            if (previous) {
                auto& view = r.graphs.at(handle);
                for (auto [node, child] : view.embedded)
                    if (!previous->embedded.count(node)) r.retireGraph(child);
                view = std::move(*previous);
            } else r.retireGraph(handle);
            return error;
        }
        *graph = handle;
        return hipSuccess;
    });
}
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, hipGraphNode_t* errorNode,
                               char* log, size_t logSize) {
    if (!exec)
        return record(hipErrorInvalidValue);
    if (errorNode)
        *errorNode = nullptr;
    if (log && logSize)
        *log = 0;
    return hipGraphInstantiateWithFlags(exec, graph, 0);
}

namespace {
hipError_t checkGraphInputs(Runtime& r, const Graph& graph) {
    for (auto event : graph.events)
        if (!r.events.count(event)) return hipErrorInvalidResourceHandle;
    // Validate all generations before the first submission. A new mapping
    // at the same address must never receive work from the old graph.
    for (auto [address, id] : graph.allocations) {
        auto allocation = r.allocations.find(address);
        if (allocation == r.allocations.end() || allocation->second->id != id)
            return hipErrorInvalidDevicePointer;
    }
    return hipSuccess;
}
} // namespace

hipError_t hipGraphUpload(hipGraphExec_t exec, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (auto rc = r.checkUncaptured(stream)) return rc;
        auto it = r.executables.find(exec);
        if (it == r.executables.end() || !r.valid(stream)) return hipErrorInvalidValue;
        // Command data and coherent buffers are resident already. There is
        // no transfer or queue marker to submit for this backend.
        return checkGraphInputs(r, *it->second.data);
    });
}

hipError_t hipGraphExecGetFlags(hipGraphExec_t exec, unsigned long long* flags) {
    if (!flags) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.executables.find(exec);
        if (it == r.executables.end()) return hipErrorInvalidValue;
        *flags = it->second.flags;
        return hipSuccess;
    });
}

hipError_t hipGraphInstantiateWithParams(hipGraphExec_t* exec, hipGraph_t graph,
                                         hipGraphInstantiateParams* params) {
    if (!params) return record(hipErrorInvalidValue);
    params->errNode_out = nullptr;
    params->result_out = hipGraphInstantiateError;
    if (!exec || !graph || (params->flags & ~15ull)) return record(hipErrorInvalidValue);
    if (params->flags & ~static_cast<unsigned long long>(hipGraphInstantiateFlagUpload | hipGraphInstantiateFlagAutoFreeOnLaunch))
        return record(hipErrorNotSupported);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        if (!r.graphMemory.empty() && std::any_of(it->second.data->commands.begin(),
                it->second.data->commands.end(), [](const auto& c) { return c.allocation || c.freeAddress; })) {
            for (const auto& e : r.executables)
                if (e.second.source == graph) return hipErrorNotSupported;
        }
        if (params->flags & hipGraphInstantiateFlagUpload) {
            if (auto rc = r.checkUncaptured(params->uploadStream)) return rc;
            if (!r.valid(params->uploadStream)) return hipErrorInvalidValue;
            if (auto rc = checkGraphInputs(r, *it->second.data)) return rc;
        }
        auto handle = aurora::newHandle<hipGraphExec_t>();
        r.executables.emplace(handle, Executable{it->second.data, graph, it->second.nodes, {}, params->flags});
        *exec = handle;
        params->result_out = hipGraphInstantiateSuccess;
        return hipSuccess;
    });
}

namespace {
// Count queries require no output storage. A short array receives a
// prefix, and excess output slots are cleared as specified by HIP.
template<class At>
void reportNodes(hipGraphNode_t* out, size_t* count, size_t n, At at) {
    if (!out) {
        *count = n;
        return;
    }
    const size_t take = std::min(*count, n);
    for (size_t i = 0; i < take; ++i) out[i] = at(i);
    std::fill(out + take, out + *count, nullptr);
    *count = take;
}

hipError_t graphNodes(hipGraph_t graph, hipGraphNode_t* out, size_t* count, bool roots) {
    if (!count) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        const auto& g = it->second;
        reportNodes(out, count, roots ? g.data->roots.size() : g.nodes.size(),
                    [&](size_t i) { return g.nodes[roots ? g.data->roots[i] : i]; });
        return hipSuccess;
    });
}

hipError_t neighbors(hipGraphNode_t node, hipGraphNode_t* out, size_t* count, bool forward) {
    if (!count) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        for (const auto& item : r.graphs) {
            const auto& g = item.second;
            auto i = g.index(node);
            if (i == SIZE_MAX) continue;
            size_t n = 0;
            for (auto [a, b] : g.data->edges) {
                if ((forward ? a : b) != i) continue;
                if (out && n < *count) out[n] = g.nodes[forward ? b : a];
                ++n;
            }
            if (out) {
                n = std::min(n, *count);
                std::fill(out + n, out + *count, nullptr);
            }
            *count = n;
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

hipError_t rebuildInputs(Graph& next) {
    next.allocations.clear();
    next.events.clear();
    next.childUsers.clear();
    for (const auto& cmd : next.commands) {
        if (cmd.event) next.events.insert(cmd.event);
        if (cmd.child) {
            next.events.insert(cmd.child->events.begin(), cmd.child->events.end());
            next.includeUsers(*cmd.child);
        }
        for (auto [address, id] : cmd.refs) {
            auto [entry, added] = next.allocations.emplace(address, id);
            if (!added && entry->second != id) return hipErrorInvalidDevicePointer;
        }
    }
    return hipSuccess;
}

// Publish an embedded edit from the root down only after every ancestor
// has a valid replacement. Never mutate a snapshot held by an executable.
hipError_t publishEdit(Runtime& r, GraphView& view, std::shared_ptr<Graph> next) {
    if (view.owner) {
        auto& parent = r.graphs.at(view.owner);
        if (auto c = r.capturingView(parent)) return c->invalidate();
        auto updated = std::make_shared<Graph>(*parent.data);
        auto& child = updated->commands[parent.index(view.ownerNode)];
        child.child = next;
        child.refs.assign(next->allocations.begin(), next->allocations.end());
        if (auto rc = rebuildInputs(*updated)) return rc;
        if (auto rc = publishEdit(r, parent, std::move(updated))) return rc;
    }
    view.data = std::move(next);
    return hipSuccess;
}

hipError_t rebuildEdges(Graph& next, const std::set<std::pair<size_t, size_t>>& edges) {
    next.edges.clear();
    next.roots.clear();
    next.order.clear();
    size_t n = next.commands.size();
    std::vector<size_t> indegree(n);
    std::vector<std::vector<size_t>> successors(n);
    bool backward = false;
    for (auto [b, a] : edges) {
        next.edges.emplace_back(a, b);
        successors[a].push_back(b);
        ++indegree[b];
        backward |= a > b;
    }
    for (size_t i = 0; i < n; ++i)
        if (!indegree[i]) next.roots.push_back(i);
    if (backward) {
        std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready(
            next.roots.begin(), next.roots.end());
        while (!ready.empty()) {
            size_t i = ready.top();
            ready.pop();
            next.order.push_back(i);
            for (auto j : successors[i])
                if (!--indegree[j]) ready.push(j);
        }
        if (next.order.size() != n) return hipErrorInvalidValue;
    }
    return hipSuccess;
}

hipError_t editEdges(hipGraph_t graph, const hipGraphNode_t* from,
                     const hipGraphNode_t* to, size_t count, bool add) {
    if (count && (!from || !to)) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        if (!count) return hipSuccess;
        auto& view = it->second;
        // Destination first reproduces the canonical order used by appendNode.
        std::set<std::pair<size_t, size_t>> edges;
        for (auto [a, b] : view.data->edges) edges.emplace(b, a);
        for (size_t i = 0; i < count; ++i) {
            size_t a = view.index(from[i]), b = view.index(to[i]);
            if (a == SIZE_MAX || b == SIZE_MAX || a == b) return hipErrorInvalidValue;
            if (add ? !edges.emplace(b, a).second : !edges.erase({b, a}))
                return hipErrorInvalidValue;
        }
        auto next = std::make_shared<Graph>(*view.data);
        if (auto rc = rebuildEdges(*next, edges)) return rc;
        return publishEdit(r, view, std::move(next));
    });
}

hipError_t nodeEnabled(hipGraphExec_t exec, hipGraphNode_t node, unsigned* flag, bool update) {
    if (!flag) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.executables.find(exec);
        if (it == r.executables.end()) return hipErrorInvalidValue;
        auto& instance = it->second;
        auto graph = r.graphs.find(instance.source);
        if (graph == r.graphs.end()) return hipErrorInvalidValue;
        if (graph->second.index(node) == SIZE_MAX) return hipErrorInvalidValue;
        auto i = GraphView::lookup(instance.nodes, node);
        if (i >= instance.data->commands.size() ||
            instance.data->commands[i].type > hipGraphNodeTypeMemset) return hipErrorInvalidValue;
        if (update) {
            if (!*flag && instance.disabled.empty())
                instance.disabled.resize(instance.data->commands.size());
            if (!instance.disabled.empty() && instance.disabled[i] != !*flag) {
                instance.disabled[i] = !*flag;
                instance.replay = {};
            }
        } else {
            *flag = instance.disabled.empty() || !instance.disabled[i];
        }
        return hipSuccess;
    });
}
} // namespace

hipError_t hipGraphDestroyNode(hipGraphNode_t node) {
    return locked([&](Runtime& r) {
        for (auto& [handle, view] : r.graphs) {
            const size_t i = view.index(node);
            if (i == SIZE_MAX) continue;
            if (auto c = r.capturingView(view)) return c->invalidate();
            // A removed dependency can make a formerly blocked node ready
            // earlier. Recompute the order even if the old order is legal.
            auto next = std::make_shared<Graph>(*view.data);
            next->commands.erase(next->commands.begin() + i);
            std::set<std::pair<size_t, size_t>> edges;
            for (auto [a, b] : view.data->edges)
                if (a != i && b != i) edges.emplace(b - (b > i), a - (a > i));
            if (auto rc = rebuildEdges(*next, edges)) return rc;
            if (auto rc = rebuildInputs(*next)) return rc;
            if (auto rc = publishEdit(r, view, std::move(next))) return rc;
            r.retireChild(view, node);
            view.nodes.erase(view.nodes.begin() + i);
            r.retireGraphMemory();
            if (i < view.inherited.size()) view.inherited.erase(view.inherited.begin() + i);
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

hipError_t hipGraphAddDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                    const hipGraphNode_t* to, size_t count) {
    return editEdges(graph, from, to, count, true);
}
hipError_t hipGraphRemoveDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                    const hipGraphNode_t* to, size_t count) {
    return editEdges(graph, from, to, count, false);
}
hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char* path, unsigned flags) {
    // HIP reserves bit 1 between Verbose and KernelNodeParams.
    constexpr unsigned known = hipGraphDebugDotFlagsVerbose |
        ((hipGraphDebugDotFlagsHandles << 1) - hipGraphDebugDotFlagsKernelNodeParams);
    if (!path || !*path || (flags & ~known)) return record(hipErrorInvalidValue);
    if (flags & hipGraphDebugDotFlagsVerbose) flags = known;
    // Pin the copy-on-write snapshot while the caller's file may block.
    // Child graphs retain the commands but have no independent node handles.
    std::shared_ptr<const Graph> root;
    std::vector<hipGraphNode_t> nodes;
    auto status = locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        root = it->second.data;
        if (flags & hipGraphDebugDotFlagsHandles) nodes = it->second.nodes;
        return hipSuccess;
    });
    if (status != hipSuccess) return status;
    try {
        std::ofstream out(path);
        if (!out) return record(hipErrorOperatingSystem);
        out.imbue(std::locale::classic());
        out << "digraph hip {\n";
        // Reused children form a DAG. Emit each distinct snapshot once.
        std::vector<const Graph*> graphs{root.get()};
        std::map<const Graph*, size_t> ids{{root.get(), 0}};
        for (size_t g = 0; g < graphs.size(); ++g) {
            const Graph& data = *graphs[g];
            out << "  subgraph cluster_" << g << " {\n    label=\"graph " << g << "\";\n";
            for (size_t i = 0; i < data.commands.size(); ++i) {
                const auto& c = data.commands[i];
                out << "    n" << g << '_' << i << " [label=\"";
                switch (c.type) {
                case hipGraphNodeTypeMemAlloc: out << "MemAlloc"; break;
                case hipGraphNodeTypeMemFree: out << "MemFree"; break;
                case hipGraphNodeTypeMemcpyFromSymbol: out << "MemcpyFromSymbol"; break;
                case hipGraphNodeTypeMemcpyToSymbol: out << "MemcpyToSymbol"; break;
                case hipGraphNodeTypeHost: out << "Host"; break;
                case hipGraphNodeTypeEmpty: out << "Empty"; break;
                case hipGraphNodeTypeKernel: out << "Kernel"; break;
                case hipGraphNodeTypeMemcpy: out << "Memcpy"; break;
                case hipGraphNodeTypeMemset: out << "Memset"; break;
                case hipGraphNodeTypeWaitEvent: out << "WaitEvent"; break;
                case hipGraphNodeTypeEventRecord: out << "EventRecord"; break;
                case hipGraphNodeTypeBatchMemOp: out << "BatchMemOp"; break;
                case hipGraphNodeTypeExtSemaphoreSignal:
                case hipGraphNodeTypeExtSemaphoreWait:
                case hipGraphNodeTypeCount: break; // Never created by this runtime.
                case hipGraphNodeTypeGraph: {
                    auto [it, inserted] = ids.emplace(c.child.get(), graphs.size());
                    if (inserted) graphs.push_back(c.child.get());
                    out << "Child graph " << it->second;
                    break;
                }
                }
                if (!g && !nodes.empty()) out << "\\nhandle=" << nodes[i];
                if (c.event && (flags & hipGraphDebugDotFlagsEventNodeParams))
                    out << "\\nevent=" << c.event;
                if (c.params) {
                    if (auto k = std::get_if<KernelParams>(c.params.get())) {
                        const auto& p = k->params;
                        out << ' ';
                        for (char ch : k->name) {
                            if (ch == '"' || ch == '\\') out << '\\';
                            out << (ch >= ' ' ? ch : '_');
                        }
                        if (flags & hipGraphDebugDotFlagsHandles) out << "\\nfunc=" << p.func;
                        if (flags & hipGraphDebugDotFlagsKernelNodeParams)
                            out << "\\ngrid=" << p.gridDim.x << 'x' << p.gridDim.y << 'x' << p.gridDim.z
                                << " block=" << p.blockDim.x << 'x' << p.blockDim.y << 'x' << p.blockDim.z
                                << " shared=" << p.sharedMemBytes;
                    } else if (auto p = copyParams(c.params.get())) {
                        if (flags & hipGraphDebugDotFlagsMemcpyNodeParams)
                            out << "\\nextent=" << p->extent.width << 'x' << p->extent.height << 'x'
                                << p->extent.depth << " kind=" << p->kind;
                    } else if (auto h = std::get_if<hipHostNodeParams>(c.params.get())) {
                        if (flags & hipGraphDebugDotFlagsHostNodeParams)
                            out << "\nuserData=" << h->userData;
                    } else if (auto b = std::get_if<BatchParams>(c.params.get())) {
                        if (flags & hipGraphDebugDotFlagsVerbose)
                            out << "\\noperations=" << b->ops.size();
                    } else if (flags & hipGraphDebugDotFlagsMemsetNodeParams) {
                        const auto& m = std::get<hipMemsetParams>(*c.params);
                        out << "\\nvalue=" << m.value << " elementSize=" << m.elementSize
                            << " width=" << m.width << " height=" << m.height;
                    }
                }
                out << "\"];\n";
            }
            for (auto [a, b] : data.edges)
                out << "    n" << g << '_' << a << " -> n" << g << '_' << b << ";\n";
            out << "  }\n";
        }
        out << "}\n";
        out.close();
        return record(out ? hipSuccess : hipErrorOperatingSystem);
    } catch (const std::bad_alloc&) {
        return record(hipErrorOutOfMemory);
    }
}
hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* nodes, size_t* count) {
    return graphNodes(graph, nodes, count, false);
}
hipError_t hipGraphGetRootNodes(hipGraph_t graph, hipGraphNode_t* roots, size_t* count) {
    return graphNodes(graph, roots, count, true);
}
hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t* from, hipGraphNode_t* to,
                            size_t* count) {
    if (!count || bool(from) != bool(to)) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        const auto& g = it->second;
        const auto& edges = g.data->edges;
        if (to) {
            size_t capacity = *count;
            reportNodes(to, &capacity, edges.size(), [&](size_t i) { return g.nodes[edges[i].second]; });
        }
        reportNodes(from, count, edges.size(), [&](size_t i) { return g.nodes[edges[i].first]; });
        return hipSuccess;
    });
}
hipError_t hipGraphNodeGetType(hipGraphNode_t node, hipGraphNodeType* type) {
    if (!type) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        for (const auto& item : r.graphs) {
            auto i = item.second.index(node);
            if (i == SIZE_MAX) continue;
            *type = item.second.data->commands[i].type;
            // Symbol copies are an internal distinction.
            if (*type == hipGraphNodeTypeMemcpyFromSymbol || *type == hipGraphNodeTypeMemcpyToSymbol)
                *type = hipGraphNodeTypeMemcpy;
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}
hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node, hipGraphNode_t* nodes, size_t* count) {
    return neighbors(node, nodes, count, false);
}
hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node, hipGraphNode_t* nodes, size_t* count) {
    return neighbors(node, nodes, count, true);
}
hipError_t hipGraphClone(hipGraph_t* clone, hipGraph_t original) {
    if (!clone) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(original);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        auto handle = aurora::newHandle<hipGraph_t>();
        r.graphs.try_emplace(handle, it->second.data, original, it->second.nodes);
        *clone = handle;
        return hipSuccess;
    });
}
hipError_t hipGraphNodeFindInClone(hipGraphNode_t* out, hipGraphNode_t node, hipGraph_t clone) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(clone);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        auto origin = r.graphs.find(it->second.parent);
        if (origin == r.graphs.end()) return hipErrorInvalidValue;
        if (origin->second.index(node) == SIZE_MAX) return hipErrorInvalidValue;
        auto i = GraphView::lookup(it->second.inherited, node);
        if (i == SIZE_MAX) return hipErrorInvalidValue;
        *out = it->second.nodes[i];
        return hipSuccess;
    });
}
hipError_t hipGraphNodeSetEnabled(hipGraphExec_t exec, hipGraphNode_t node, unsigned enabled) {
    return nodeEnabled(exec, node, &enabled, true);
}
hipError_t hipGraphNodeGetEnabled(hipGraphExec_t exec, hipGraphNode_t node, unsigned* enabled) {
    return nodeEnabled(exec, node, enabled, false);
}
hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* exec, hipGraph_t graph,
                                        unsigned long long flags) {
    hipGraphInstantiateParams params{};
    params.flags = flags;
    return hipGraphInstantiateWithParams(exec, graph, &params);
}

namespace {
// Build each operation off to the side. Appending to an instantiated or
// cloned graph splits the graph data without changing any existing handles.
template<class Prepare>
hipError_t appendNode(hipGraphNode_t* out, hipGraph_t graph, const hipGraphNode_t* deps,
                      size_t count, hipGraphNodeType type, Prepare prepare) {
    if (!out || (count && !deps)) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end() || count > it->second.nodes.size()) return hipErrorInvalidValue;
        auto& view = it->second;
        std::vector<size_t> parents;
        for (size_t i = 0; i < count; ++i) {
            size_t index = view.index(deps[i]);
            if (index == SIZE_MAX) return hipErrorInvalidValue;
            parents.push_back(index);
        }
        std::sort(parents.begin(), parents.end());
        if (std::adjacent_find(parents.begin(), parents.end()) != parents.end())
            return hipErrorInvalidValue;

        Command command(type, {});
        Graph inputs;
        if (auto rc = prepare(r, inputs, command)) return rc;
        for (auto [address, id] : inputs.allocations) {
            auto old = view.data->allocations.find(address);
            if (old != view.data->allocations.end() && old->second != id)
                return hipErrorInvalidDevicePointer;
        }
        auto next = view.owner || !view.data.unique() ? std::make_shared<Graph>(*view.data) : view.data;
        auto& g = *next;
        size_t index = view.nodes.size();
        auto handle = aurora::newHandle<hipGraphNode_t>();
        // Grow before committing any indices, including when allocation fails.
        if (view.nodes.capacity() == index) view.nodes.reserve(index * 2 + 1);
        if (!count && g.roots.size() == g.roots.capacity()) g.roots.reserve(index + 1);
        if (g.edges.capacity() - g.edges.size() < count)
            g.edges.reserve(g.edges.size() * 2 + count);
        g.commands.push_back(std::move(command));
        if (!count) g.roots.push_back(index);
        for (size_t parent : parents) g.edges.emplace_back(parent, index);
        g.allocations.merge(inputs.allocations);
        g.events.merge(inputs.events);
        g.childUsers.merge(inputs.childUsers);
        if (auto rc = publishEdit(r, view, std::move(next))) return rc;
        view.nodes.push_back(handle);
        *out = handle;
        return hipSuccess;
    });
}

// Compute longest-path levels before recording any GPU work. Empty and
// disabled nodes still propagate dependencies. A child spans all its levels,
// so no successor can run until the last child branch has finished.
struct GraphPlan {
    struct Op {
        const Command* command;
        size_t level, index;
    };
    std::vector<Op> commands;
    size_t argumentBytes{}, scratchBytes{};
    uint32_t descriptorSets{}, descriptorBuffers{};

    bool collect(const Graph& graph, const std::vector<unsigned char>& disabled,
                 size_t first, size_t& end) {
        const size_t n = graph.commands.size();
        std::vector<size_t> indegree(n), levels(n, first), ready;
        std::vector<std::vector<size_t>> successors(n);
        for (auto [from, to] : graph.edges) {
            successors[from].push_back(to);
            ++indegree[to];
        }
        for (size_t i = 0; i < n; ++i)
            if (!indegree[i]) ready.push_back(i);
        for (size_t step = 0; step < ready.size(); ++step) {
            size_t i = ready[step];
            const auto& cmd = graph.commands[i];
            size_t next = levels[i] + 1;
            if (disabled.empty() || !disabled[i]) {
                if (cmd.child) {
                    if (!collect(*cmd.child, {}, levels[i], next)) return false;
                } else if (cmd.type != hipGraphNodeTypeEmpty) {
                    if (!cmd.gpuOnly || cmd.indirectBytes > SIZE_MAX - argumentBytes ||
                        cmd.descriptorSets > UINT32_MAX - descriptorSets ||
                        cmd.descriptorBuffers > UINT32_MAX - descriptorBuffers) return false;
                    argumentBytes += cmd.indirectBytes;
                    scratchBytes = std::max(scratchBytes, cmd.scratchBytes);
                    descriptorSets += cmd.descriptorSets;
                    descriptorBuffers += cmd.descriptorBuffers;
                    commands.push_back({&cmd, levels[i], i});
                }
            }
            end = std::max(end, next);
            for (size_t j : successors[i]) {
                levels[j] = std::max(levels[j], next);
                if (!--indegree[j]) ready.push_back(j);
            }
        }
        return ready.size() == n;
    }
};

hipError_t prepareReplay(Runtime& r, Executable& instance) {
    auto& replay = instance.replay;
    if (replay.recording) {
        for (const auto& generation : replay.generations)
            if (generation.expired()) return hipErrorInvalidDevicePointer;
        if (!replay.scratchCapacity || (replay.scratchAddr == r.sharedScratch.address &&
                                        replay.scratchCapacity == r.sharedScratch.capacity))
            return hipSuccess;
        replay = {};
    }
    if (auto rc = checkGraphInputs(r, *instance.data)) return rc;
    if (replay.fallback) return hipSuccess;

    GraphPlan plan;
    size_t end = 0;
    if (!plan.collect(*instance.data, instance.disabled, 0, end) || plan.commands.empty() ||
        plan.argumentBytes > r.totalGlobalMem || (r.maxBufferSize && plan.argumentBytes > r.maxBufferSize)) {
        replay.fallback = true;
        return hipSuccess;
    }
    Executable::Replay next;
    // Reserve the largest spill before recording the first address. Growing
    // the slab mid-recording would invalidate all earlier scratch arguments.
    if (plan.scratchBytes) {
        if (auto rc = r.ensureSharedScratch(plan.scratchBytes, next.scratchAddr)) return rc;
        next.scratchCapacity = r.sharedScratch.capacity;
    }
    // checkGraphInputs validated each distinct address and generation under
    // the device mutex. Subsequent launches only need a linear liveness pass.
    next.generations.reserve(instance.data->allocations.size());
    for (const auto& ref : instance.data->allocations) {
        auto& generation = r.allocations.at(ref.first)->graphGeneration;
        if (!generation) generation = std::make_shared<char>();
        next.generations.emplace_back(generation);
    }
    // Sample once per recording. Keep node order identical for A/B runs.
    const char* mode = std::getenv("AURORA_HIP_GRAPH_WAVEFRONT_BARRIERS");
    const bool wavefront = !mode || std::strcmp(mode, "0") != 0;
    const char* dagMode = std::getenv("AURORA_HIP_GRAPH_DAG_BARRIERS");
    const bool dagBarriers = wavefront && (!dagMode || std::strcmp(dagMode, "0") != 0);
    auto rc = aurora::beginCompiledGraph(r.device, r.family, plan.argumentBytes,
                                         plan.descriptorSets, plan.descriptorBuffers,
                                         next.recording, dagBarriers);
    if (rc == hipErrorOutOfMemory) {
        // A large graph may exceed the maximum size of a single buffer.
        // Ordinary replay can still split its arguments across small batches.
        replay.fallback = true;
        return hipSuccess;
    }
    if (rc) return rc;
    std::stable_sort(plan.commands.begin(), plan.commands.end(), [](auto& a, auto& b) {
        return std::tie(a.level, a.index) < std::tie(b.level, b.index);
    });
    size_t previous = SIZE_MAX;
    bool usedScratch = false;
    for (auto [cmd, level, index] : plan.commands) {
        // finishRecording covers the preceding submission. Within a level
        // descriptors and argument slots are private, but spills alias the
        // same slab even when unrelated dispatches intervene.
        if (previous != SIZE_MAX) {
            if (!dagBarriers) {
                if (!wavefront || level != previous || (usedScratch && cmd->scratchBytes)) {
                    aurora::graphBarrier(*next.recording);
                    usedScratch = false;
                }
            } else {
                if (level != previous)
                    aurora::graphAdvanceLevel(*next.recording);
                if (usedScratch && cmd->scratchBytes) {
                    aurora::graphBarrier(*next.recording);
                    usedScratch = false;
                }
            }
        }
        const uint64_t barriersBefore = aurora::recordedGraphBarriers();
        if (auto error = cmd->run(r, next.recording.get())) return error;
        if (aurora::recordedGraphBarriers() != barriersBefore)
            usedScratch = false;
        usedScratch |= cmd->scratchBytes != 0;
        previous = level;
    }
    if (auto error = aurora::endCompiledGraph(*next.recording)) return error;
    replay = std::move(next);
    return hipSuccess;
}

hipError_t submitGraph(Runtime& r, hipStream_t stream, const Graph& graph,
                       const std::vector<unsigned char>& disabled, bool autoFree = false) {
    for (size_t step = 0; step < graph.commands.size(); ++step) {
        size_t i = step < graph.order.size() ? graph.order[step] : step;
        if (!disabled.empty() && disabled[i]) continue;
        const auto& command = graph.commands[i];
        if (command.allocation) {
            if (auto rc = r.graphLifetime(command.allocation->params.dptr, true, autoFree)) return rc;
        } else if (command.freeAddress) {
            if (auto rc = r.graphLifetime(command.freeAddress, false)) return rc;
        } else if (command.child) {
            if (auto rc = submitGraph(r, stream, *command.child, {}, autoFree)) return rc;
        } else if (command.event) {
            if (command.type == hipGraphNodeTypeEventRecord) {
                if (auto rc = recordEvent(r, stream, command.event)) return rc;
            } else {
                r.depend(stream, r.events.at(command.event)->marker);
            }
        } else if (command.run) {
            if (auto rc = command.run(r, nullptr)) return rc;
            r.mark(stream);
        }
    }
    return hipSuccess;
}

bool sameStructure(const Graph& a, const Graph& b) {
    if (&a == &b) return true;
    if (a.edges != b.edges || a.commands.size() != b.commands.size()) return false;
    for (size_t i = 0; i < a.commands.size(); ++i) {
        const auto& x = a.commands[i];
        const auto& y = b.commands[i];
        if (x.type != y.type || (x.child && !sameStructure(*x.child, *y.child))) return false;
    }
    return true;
}
} // namespace

hipError_t hipUserObjectCreate(hipUserObject_t* out, void* ptr, hipHostFn_t destroy,
                               unsigned count, unsigned flags) {
    if (!out || !destroy || !count || count > INT32_MAX || flags != hipUserObjectNoDestructorSync)
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto& queue = r.destructors;
        if (!queue.worker.joinable()) {
            try {
                queue.worker = std::thread(&Destructors::run, &queue, std::ref(r));
            } catch (const std::system_error&) {
                return hipErrorOperatingSystem;
            }
        }
        auto id = aurora::newHandle<hipUserObject_t>();
        // Arm the callback only after the registry entry is published.
        auto data = std::shared_ptr<UserPayload>(new UserPayload{id, nullptr, ptr},
            [&queue](UserPayload* p) { if (p->destroy) queue.enqueue(p); else delete p; });
        r.users.emplace(id, UserEntry{data, {data, count}});
        data->destroy = destroy;
        *out = id;
        return hipSuccess;
    });
}

static void releaseRefs(UserRefs& refs, unsigned count) {
    refs.count -= count;
    if (!refs.count) refs.payload.reset();
}

hipError_t hipUserObjectRetain(hipUserObject_t object, unsigned count) {
    return locked([&](Runtime& r) {
        auto it = r.users.find(object);
        if (!count || it == r.users.end() || count > INT32_MAX - it->second.host.count)
            return hipErrorInvalidValue;
        auto& refs = it->second.host;
        if (!refs.payload) refs.payload = it->second.weak.lock();
        if (!refs.payload) return hipErrorInvalidValue;
        refs.count += count;
        return hipSuccess;
    });
}
hipError_t hipUserObjectRelease(hipUserObject_t object, unsigned count) {
    return locked([&](Runtime& r) {
        auto it = r.users.find(object);
        if (!count || it == r.users.end() || count > it->second.host.count)
            return hipErrorInvalidValue;
        releaseRefs(it->second.host, count);
        return hipSuccess;
    });
}

hipError_t hipGraphRetainUserObject(hipGraph_t graph, hipUserObject_t object,
                                    unsigned count, unsigned flags) {
    return locked([&](Runtime& r) {
        auto g = r.graphs.find(graph);
        auto u = r.users.find(object);
        if (!count || flags > hipGraphUserObjectMove || g == r.graphs.end() || u == r.users.end())
            return hipErrorInvalidValue;
        if (flags && count > u->second.host.count) return hipErrorInvalidValue;
        // An aborted extension would roll back the graph but consume
        // the caller's ownership. Require moves outside active capture.
        if (auto c = r.capturingView(g->second); flags && c) return c->invalidate();
        auto payload = u->second.weak.lock();
        if (!payload) return hipErrorInvalidValue;
        auto next = std::make_shared<Graph>(*g->second.data);
        auto& refs = next->users[object];
        if (count > INT32_MAX - refs.count) return hipErrorInvalidValue;
        refs.payload = std::move(payload);
        refs.count += count;
        if (auto rc = publishEdit(r, g->second, std::move(next))) return rc;
        if (flags) releaseRefs(u->second.host, count);
        return hipSuccess;
    });
}
hipError_t hipGraphReleaseUserObject(hipGraph_t graph, hipUserObject_t object, unsigned count) {
    return locked([&](Runtime& r) {
        auto g = r.graphs.find(graph);
        if (!count || g == r.graphs.end()) return hipErrorInvalidValue;
        const auto& users = g->second.data->users;
        auto it = users.find(object);
        if (it == users.end() || count > it->second.count) return hipErrorInvalidValue;
        auto next = std::make_shared<Graph>(*g->second.data);
        if (count == it->second.count) next->users.erase(object);
        else next->users.at(object).count -= count;
        return publishEdit(r, g->second, std::move(next));
    });
}

hipError_t hipGraphCreate(hipGraph_t* graph, unsigned flags) {
    if (!graph || flags) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto handle = aurora::newHandle<hipGraph_t>();
        r.graphs.try_emplace(handle, std::make_shared<Graph>());
        *graph = handle;
        return hipSuccess;
    });
}

namespace {
// Rebuild the preflight table before publishing a replacement. Other
// executables, clones and child snapshots can still reference the old data.
// An instantiated fill keeps its extent. Its address and value may change.
bool sameFill(const Command& before, const Command& after) {
    auto* a = before.params ? std::get_if<hipMemsetParams>(before.params.get()) : nullptr;
    auto* b = after.params ? std::get_if<hipMemsetParams>(after.params.get()) : nullptr;
    return !a || !b || (a->height == b->height && a->width * a->elementSize == b->width * b->elementSize);
}

template<class Prepare>
hipError_t replaceNode(const hipGraphExec_t* exec, hipGraphNode_t node,
                       hipGraphNodeType type, Prepare prepare) {
    return locked([&](Runtime& r) {
        Executable* target = nullptr;
        if (exec) {
            auto it = r.executables.find(*exec);
            if (it == r.executables.end()) return hipErrorInvalidValue;
            target = &it->second;
        }
        for (auto& [handle, view] : r.graphs) {
            if (target && handle != target->source) continue;
            auto i = view.index(node);
            if (i == SIZE_MAX) continue;
            if (target) i = GraphView::lookup(target->nodes, node);
            const Graph& old = target ? *target->data : *view.data;
            if (i >= old.commands.size() || old.commands[i].type != type)
                return hipErrorInvalidValue;
            Command command(type, {});
            Graph inputs;
            if (auto rc = prepare(r, inputs, command)) return rc;
            if (command.child && !sameStructure(*old.commands[i].child, *command.child))
                return hipErrorInvalidValue;
            if (target && type == hipGraphNodeTypeMemset && !sameFill(old.commands[i], command))
                return hipErrorInvalidValue;
            auto next = std::make_shared<Graph>(old);
            command.attributes = old.commands[i].attributes;
            next->commands[i] = std::move(command);
            if (auto rc = rebuildInputs(*next)) return rc;
            if (target) {
                target->data = std::move(next);
                target->replay = {};
            } else {
                if (auto c = r.capturingView(view); c && view.embedded.count(node)) return c->invalidate();
                if (auto rc = publishEdit(r, view, std::move(next))) return rc;
                r.retireChild(view, node);
            }
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

auto prepareEvent(hipEvent_t event) {
    return [event](Runtime& r, Graph& inputs, Command& command) {
        if (!r.events.count(event)) return hipErrorInvalidValue;
        inputs.events.insert(event);
        command.event = event;
        return hipSuccess;
    };
}

hipError_t readEvent(hipGraphNode_t node, hipGraphNodeType kind, hipEvent_t* out) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        for (const auto& item : r.graphs) {
            const auto& view = item.second;
            auto i = view.index(node);
            if (i == SIZE_MAX) continue;
            const auto& command = view.data->commands[i];
            if (command.type != kind) return hipErrorInvalidValue;
            *out = command.event;
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

auto prepareChild(hipGraph_t child) {
    return [child](Runtime& r, Graph& inputs, Command& command) {
        auto it = r.graphs.find(child);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        command.child = it->second.data;
        inputs.allocations = command.child->allocations;
        inputs.events = command.child->events;
        inputs.includeUsers(*command.child);
        command.refs.assign(inputs.allocations.begin(), inputs.allocations.end());
        return hipSuccess;
    };
}

template<class T>
hipError_t readParams(hipGraphNode_t node, hipGraphNodeType kind, T* out) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        for (const auto& [handle, view] : r.graphs) {
            auto i = view.index(node);
            if (i == SIZE_MAX) continue;
            const auto& command = view.data->commands[i];
            if (command.type != kind) return hipErrorInvalidValue;
            if (!command.params) return hipErrorNotSupported;
            if constexpr (std::is_same_v<T, hipKernelNodeParams>)
                *out = std::get<KernelParams>(*command.params).params;
            else if constexpr (std::is_same_v<T, hipBatchMemOpNodeParams>)
                *out = std::get<BatchParams>(*command.params).params;
            else if constexpr (std::is_same_v<T, hipMemcpy3DParms>)
                *out = *copyParams(command.params.get());
            else
                *out = std::get<T>(*command.params);
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

static auto prepareKernel(const hipKernelNodeParams* params) {
    return [params](Runtime& r, Graph& inputs, Command& command) {
        if (!params) return hipErrorInvalidValue;
        auto rc = launchAddress(r, &inputs, params->func, params->gridDim, params->blockDim,
                                params->kernelParams, params->sharedMemBytes, nullptr, nullptr, params->extra);
        if (rc == hipSuccess) command = std::move(inputs.commands.front());
        return rc;
    };
}

const Command* lookupCommand(Runtime& r, hipGraphNode_t node, hipGraphNodeType type);

static auto prepareMemset(const hipMemsetParams* params) {
    return [params](Runtime& r, Graph& inputs, Command& command) {
        if (!params) return hipErrorInvalidValue;
        const auto p = *params;
        if ((p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4) ||
            !p.width || !p.height || p.width > SIZE_MAX / p.elementSize)
            return hipErrorInvalidValue;
        size_t bytes = p.width * p.elementSize;
        size_t pitch = p.height == 1 ? bytes : p.pitch;
        auto d = r.find(p.dst);
        if (!d.alloc || !fitsRows(pitch, bytes, p.height, d) || d.offset % p.elementSize)
            return hipErrorInvalidValue;
        if (d.alloc->readOnly)
            return hipErrorNotPermitted;
        if (p.height > 1 && !d.offset && d.alloc->pitchedWidth &&
            (bytes > d.alloc->pitchedWidth || p.height > d.alloc->pitchedHeight))
            return hipErrorInvalidValue;
        unsigned word = p.value;
        if (p.elementSize == 1) word = (word & 255u) * 0x01010101u;
        if (p.elementSize == 2) word = (word & 65535u) * 0x00010001u;
        command.params = std::make_shared<NodeParams>(p);
        inputs.remember(command, d.alloc);
        if (d.alloc->staging || ((bytes | pitch | d.offset) & 3)) {
            if (!d.alloc->data)
                return hipErrorNotSupported;
            prepareHostFill(command, d.host(), pitch, bytes, p.height, word);
            return hipSuccess;
        }
        command.gpuOnly = true;
        command.run = [=](Runtime& ctx, aurora::CompiledGraph* recording) {
            return aurora::transfer(ctx.device, ctx.queue, ctx.family, d.alloc->buffer,
                                    d.offset, VK_NULL_HANDLE, 0, bytes, word, p.height, pitch, 0, 1, 0, 0, recording,
                                    d.alloc->externalOwned, false);
        };
        return hipSuccess;
    };
}

// Call this before entering the runtime lock. Array handles take the array
// lock, which must come first. The node keeps the caller's own descriptor.
static auto prepareMemcpy(const hipMemcpy3DParms* params, const HIP_MEMCPY3D* driver = nullptr,
                          bool linear = false) {
    hipMemcpy3DParms p{};
    auto status = params ? hipSuccess : hipErrorInvalidValue;
    std::shared_ptr<const NodeParams> original;
    if (params) {
        p = *params;
        original = driver ? std::make_shared<NodeParams>(DriverCopyParams{p, *driver})
                          : std::make_shared<NodeParams>(p);
        if (p.srcArray || p.dstArray) status = aurora::resolveArrayCopy(p);
    }
    return [p, status, original, linear](Runtime& r, Graph& inputs, Command& command) {
        if (status) return status;
        Volume d, s;
        auto e = p.extent;
        if (!e.width || !e.height || !e.depth || !p.dstPtr.ptr || !p.srcPtr.ptr) return hipErrorInvalidValue;
        if (e.width > p.dstPtr.pitch || e.width > p.srcPtr.pitch) return hipErrorInvalidPitchValue;
        if (!d.bind(r, p.dstPtr, p.dstPos, e) || !s.bind(r, p.srcPtr, p.srcPos, e))
            return hipErrorInvalidValue;
        if (d.span.alloc && d.span.alloc->readOnly)
            return hipErrorNotPermitted;
        // Graph copies between two mapped allocations can use the
        // device path even when the supplied hint names a host endpoint.
        if (auto rc = validateCopy(d.span, s.span, p.kind)) {
            // The linear node APIs report any bad operand as a bad value.
            if (!d.span.alloc || !s.span.alloc ||
                (p.kind != hipMemcpyHostToDevice && p.kind != hipMemcpyDeviceToHost))
                return linear ? hipErrorInvalidValue : rc;
        }
        if (d.span.alloc && d.span.alloc == s.span.alloc && d.end > s.span.offset && s.end > d.span.offset)
            return hipErrorInvalidValue;
        if (!d.span.alloc || !s.span.alloc || !d.aligned(e) || !s.aligned(e) || e.width % 4) {
            if ((d.span.alloc && !d.span.alloc->data) || (s.span.alloc && !s.span.alloc->data))
                return hipErrorNotSupported;
            prepareHostCopy(inputs, command, p, d, s);
            command.params = original;
            return hipSuccess;
        }
        command.params = original;
        inputs.remember(command, d.span.alloc);
        inputs.remember(command, s.span.alloc);
        command.gpuOnly = graphDeviceCopy(p.kind);
        command.run = [=](Runtime& ctx, aurora::CompiledGraph* recording) {
            return aurora::transfer(ctx.device, ctx.queue, ctx.family, d.span.alloc->buffer,
                                    d.span.offset, s.span.alloc->buffer, s.span.offset,
                                    e.width, 0, e.height, d.pitch, s.pitch, e.depth, d.slice, s.slice, recording,
                                    d.span.alloc->externalOwned, s.span.alloc->externalOwned);
        };
        return hipSuccess;
    };
}

hipMemcpy3DParms linearCopy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    hipMemcpy3DParms p{};
    p.srcPtr = make_hipPitchedPtr(const_cast<void*>(src), bytes, bytes, 1);
    p.dstPtr = make_hipPitchedPtr(dst, bytes, bytes, 1);
    p.extent = make_hipExtent(bytes, 1, 1);
    p.kind = kind;
    return p;
}
} // namespace

namespace {
// Normalize the two SDK descriptors before queueing anything. A bad later
// operand must not leave earlier copies submitted or host bytes modified.
struct BatchItem {
    hipMemcpy3DParms params{};
    Volume dst, src;
    hipMemcpySrcAccessOrder order = hipMemcpySrcAccessOrderStream;
    unsigned flags{};
    size_t index{};
};

template<class Decode>
hipError_t copyBatch(size_t count, size_t* failed, hipStream_t stream, Decode decode) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkCapture(stream)) return rc;
        std::vector<BatchItem> items;
        bool gpu = true;
        for (size_t i = 0; i < count; ++i) {
            auto fail = [&](hipError_t rc) {
                if (failed) *failed = i;
                return rc;
            };
            BatchItem item;
            item.index = i;
            if (auto rc = decode(i, item)) return fail(rc);
            if (item.flags & ~(hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE))
                return fail(hipErrorNotSupported);
            if (item.order != hipMemcpySrcAccessOrderStream && item.order != hipMemcpySrcAccessOrderAny &&
                item.order != hipMemcpySrcAccessOrderDuringApiCall) return fail(hipErrorInvalidValue);
            const auto& p = item.params;
            auto e = p.extent;
            if (!e.width || !e.height || !e.depth) continue;
            auto& d = item.dst;
            auto& s = item.src;
            if (!d.bind(r, p.dstPtr, {}, e) || !s.bind(r, p.srcPtr, {}, e))
                return fail(hipErrorInvalidValue);
            if (d.span.alloc && d.span.alloc->readOnly)
                return fail(hipErrorNotPermitted);
            if (d.span.alloc && d.span.alloc == s.span.alloc &&
                d.end > s.span.offset && s.end > d.span.offset) return fail(hipErrorInvalidValue);
            if (!d.span.alloc || !s.span.alloc || !d.aligned(e) || !s.aligned(e) ||
                e.width % 4 || item.order == hipMemcpySrcAccessOrderDuringApiCall) {
                if (r.capture && item.order == hipMemcpySrcAccessOrderDuringApiCall) return fail(hipErrorStreamCaptureUnsupported);
                gpu = false;
            }
            items.push_back(item);
        }
        if (items.empty()) return hipSuccess;
        if (r.capture) {
            // Keep each copy editable using the normal graph parameter API.
            auto& graph = *r.capture->data;
            for (const auto& item : items) {
                auto& cmd = graph.commands.emplace_back(hipGraphNodeTypeMemcpy, nullptr);
                if (auto rc = prepareMemcpy(&item.params)(r, graph, cmd)) {
                    if (failed) *failed = item.index;
                    return rc;
                }
            }
            return hipSuccess;
        }
        if (!gpu) {
            for (const auto& item : items) {
                if ((item.dst.span.alloc && !item.dst.span.alloc->data) ||
                    (item.src.span.alloc && !item.src.span.alloc->data)) {
                    if (failed) *failed = item.index;
                    return hipErrorNotSupported;
                }
            }
            // Pageable lifetimes end at return. One wait covers the entire
            // mixed batch, including all earlier device work.
            if (auto rc = aurora::synchronize(r.device)) return rc;
            for (const auto& item : items) {
                const auto& d = item.dst;
                const auto& s = item.src;
                auto e = item.params.extent;
                for (size_t z = 0; z < e.depth; ++z)
                    for (size_t y = 0; y < e.height; ++y)
                        std::memmove(d.data + z * d.slice + y * d.pitch,
                                     s.data + z * s.slice + y * s.pitch, e.width);
            }
            return hipSuccess;
        }
        std::vector<aurora::CopyRegion> regions;
        regions.reserve(items.size());
        for (const auto& item : items) {
            const auto& d = item.dst;
            const auto& s = item.src;
            auto e = item.params.extent;
            regions.push_back({d.span.alloc->buffer, s.span.alloc->buffer, d.span.offset, s.span.offset,
                               e.width, e.height, e.depth, d.pitch, s.pitch, d.slice, s.slice,
                               d.span.alloc->externalOwned, s.span.alloc->externalOwned});
        }
        if (auto rc = aurora::copyBatch(r.device, r.queue, r.family, regions.data(), regions.size())) return rc;
        r.mark(stream);
        return hipSuccess;
    });
}
} // namespace

hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count,
                               hipMemcpyAttributes* attrs, size_t* indices, size_t numAttrs,
                               size_t* failed, hipStream_t stream) {
    if ((count && (!dsts || !srcs || !sizes)) || numAttrs > count ||
        (numAttrs && (!attrs || !indices || indices[0]))) return record(hipErrorInvalidValue);
    for (size_t j = 1; j < numAttrs; ++j)
        if (indices[j] <= indices[j - 1] || indices[j] >= count) return record(hipErrorInvalidValue);
    size_t group = 0;
    return copyBatch(count, failed, stream, [&](size_t i, BatchItem& item) {
        if (numAttrs) {
            if (group + 1 < numAttrs && i == indices[group + 1]) ++group;
            item.order = attrs[group].srcAccessOrder;
            item.flags = attrs[group].flags;
        }
        item.params = linearCopy(dsts[i], srcs[i], sizes[i], hipMemcpyDefault);
        return hipSuccess;
    });
}

hipError_t hipMemcpy3DBatchAsync(size_t count, hipMemcpy3DBatchOp* ops, size_t* failed,
                                 unsigned long long flags, hipStream_t stream) {
    if (flags || (count && !ops)) return record(hipErrorInvalidValue);
    return copyBatch(count, failed, stream, [&](size_t i, BatchItem& item) {
        const auto& op = ops[i];
        if (op.src.type == hipMemcpyOperandTypeArray || op.dst.type == hipMemcpyOperandTypeArray)
            return hipErrorNotSupported;
        if (op.src.type != hipMemcpyOperandTypePointer || op.dst.type != hipMemcpyOperandTypePointer)
            return hipErrorInvalidValue;
        auto operand = [&](const hipMemcpy3DOperand& value) {
            const auto& p = value.op.ptr;
            const auto pitch = p.rowLength ? p.rowLength : op.extent.width;
            const auto rows = p.layerHeight ? p.layerHeight : op.extent.height;
            return make_hipPitchedPtr(p.ptr, pitch, pitch, rows);
        };
        item.params.dstPtr = operand(op.dst);
        item.params.srcPtr = operand(op.src);
        item.params.extent = op.extent;
        item.params.kind = hipMemcpyDefault;
        item.order = op.srcAccessOrder;
        item.flags = op.flags;
        return hipSuccess;
    });
}

static auto prepareHost(const hipHostNodeParams* params) {
    return [params](Runtime&, Graph&, Command& command) {
        if (!params || !params->fn) return hipErrorInvalidValue;
        command.params = std::make_shared<NodeParams>(*params);
        command.run = [p = *params](Runtime& r, aurora::CompiledGraph*) {
            return aurora::enqueueHost(r.device, r.queue, p);
        };
        return hipSuccess;
    };
}

hipError_t hipStreamAddCallback(hipStream_t stream, hipStreamCallback_t callback,
                                void* userData, unsigned flags) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (!callback || flags) return hipErrorInvalidValue;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        if (auto rc = aurora::enqueueHost(r.device, r.queue, {nullptr, userData}, callback, stream))
            return rc;
        r.mark(stream);
        return hipSuccess;
    });
}

hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn, void* userData) {
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (!fn) return hipErrorInvalidValue;
        if (auto rc = r.checkCapture(stream)) return rc;
        hipHostNodeParams params{fn, userData};
        if (r.capture) {
            auto& graph = *r.capture->data;
            auto& command = graph.commands.emplace_back(hipGraphNodeTypeHost, nullptr);
            return prepareHost(&params)(r, graph, command);
        }
        if (auto rc = aurora::enqueueHost(r.device, r.queue, params)) return rc;
        r.mark(stream);
        return hipSuccess;
    });
}

static auto prepareBatch(const hipBatchMemOpNodeParams* params) {
    return [params](Runtime& r, Graph& inputs, Command& command) {
        if (!params || !params->paramArray || !params->count || params->count >= 256 || params->flags)
            return hipErrorInvalidValue;
        if (params->ctx && !validContext(r, params->ctx)) return hipErrorInvalidContext;
        auto ops = std::make_shared<StreamValues>();
        bool writesOnly;
        if (auto rc = decodeValues(r, params->count, params->paramArray, UINT64_MAX, *ops, writesOnly)) return rc;
        command.params = std::make_shared<NodeParams>(std::in_place_type<BatchParams>, *params);
        for (auto& op : *ops) inputs.remember(command, op.allocation);
        command.run = [ops](Runtime& ctx, aurora::CompiledGraph*) { return enqueueValues(ctx, nullptr, ops); };
        return hipSuccess;
    };
}
hipError_t hipGraphAddBatchMemOpNode(hipGraphNode_t* node, hipGraph_t graph, const hipGraphNode_t* deps,
                                     size_t count, const hipBatchMemOpNodeParams* params) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeBatchMemOp, prepareBatch(params));
}
hipError_t hipGraphBatchMemOpNodeGetParams(hipGraphNode_t node, hipBatchMemOpNodeParams* params) {
    return readParams(node, hipGraphNodeTypeBatchMemOp, params);
}
hipError_t hipGraphBatchMemOpNodeSetParams(hipGraphNode_t node, hipBatchMemOpNodeParams* params) {
    return replaceNode(nullptr, node, hipGraphNodeTypeBatchMemOp, prepareBatch(params));
}
hipError_t hipGraphExecBatchMemOpNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                               const hipBatchMemOpNodeParams* params) {
    return replaceNode(&exec, node, hipGraphNodeTypeBatchMemOp, prepareBatch(params));
}

hipError_t hipGraphAddHostNode(hipGraphNode_t* node, hipGraph_t graph,
                               const hipGraphNode_t* deps, size_t count, const hipHostNodeParams* params) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeHost, prepareHost(params));
}
hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node, hipHostNodeParams* params) {
    return readParams(node, hipGraphNodeTypeHost, params);
}
hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node, const hipHostNodeParams* params) {
    return replaceNode(nullptr, node, hipGraphNodeTypeHost, prepareHost(params));
}
hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                         const hipHostNodeParams* params) {
    return replaceNode(&exec, node, hipGraphNodeTypeHost, prepareHost(params));
}

// Generic descriptors share validation, parameter snapshots and buffer
// lifetime tracking with the typed graph APIs.
static auto prepareGeneric(const hipGraphNodeParams* p) {
    auto copy = prepareMemcpy(p->type == hipGraphNodeTypeMemcpy ? &p->memcpy.copyParams : nullptr);
    return [p, copy](Runtime& r, Graph& inputs, Command& command) {
        if (p->reserved0[0] || p->reserved0[1] || p->reserved0[2] || p->reserved2)
            return hipErrorInvalidValue;
        switch (p->type) {
        case hipGraphNodeTypeKernel:
            return prepareKernel(&p->kernel)(r, inputs, command);
        case hipGraphNodeTypeMemcpy:
            if (p->memcpy.flags || p->memcpy.reserved[0] || p->memcpy.reserved[1] ||
                p->memcpy.reserved[2]) return hipErrorInvalidValue;
            return copy(r, inputs, command);
        case hipGraphNodeTypeMemset:
            return prepareMemset(&p->memset)(r, inputs, command);
        case hipGraphNodeTypeHost:
            return prepareHost(&p->host)(r, inputs, command);
        case hipGraphNodeTypeGraph:
            return prepareChild(p->graph.graph)(r, inputs, command);
        case hipGraphNodeTypeEventRecord:
            return prepareEvent(p->eventRecord.event)(r, inputs, command);
        case hipGraphNodeTypeWaitEvent:
            return prepareEvent(p->eventWait.event)(r, inputs, command);
        case hipGraphNodeTypeEmpty:
            return hipSuccess;
        default:
            return hipErrorNotSupported;
        }
    };
}

hipError_t hipGraphAddNode(hipGraphNode_t* node, hipGraph_t graph,
                           const hipGraphNode_t* deps, size_t count, hipGraphNodeParams* p) {
    if (!p || (p->type == hipGraphNodeTypeGraph && p->graph.graph == graph))
        return record(hipErrorInvalidValue);
    if (p->type == hipGraphNodeTypeMemAlloc)
        return hipGraphAddMemAllocNode(node, graph, deps, count, &p->alloc);
    if (p->type == hipGraphNodeTypeMemFree)
        return hipGraphAddMemFreeNode(node, graph, deps, count, p->free.dptr);
    return appendNode(node, graph, deps, count, p->type, prepareGeneric(p));
}

hipError_t hipGraphNodeSetParams(hipGraphNode_t node, hipGraphNodeParams* p) {
    if (!p) return record(hipErrorInvalidValue);
    return replaceNode(nullptr, node, p->type, prepareGeneric(p));
}

hipError_t hipGraphExecNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node, hipGraphNodeParams* p) {
    if (!p) return record(hipErrorInvalidValue);
    return replaceNode(&exec, node, p->type, prepareGeneric(p));
}

hipError_t hipGraphAddKernelNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipKernelNodeParams* params) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeKernel, prepareKernel(params));
}

hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node, hipKernelNodeParams* params) {
    return readParams(node, hipGraphNodeTypeKernel, params);
}

hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                        const hipKernelNodeParams* params) {
    return replaceNode(nullptr, node, hipGraphNodeTypeKernel, prepareKernel(params));
}

hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        const hipKernelNodeParams* params) {
    return replaceNode(&exec, node, hipGraphNodeTypeKernel, prepareKernel(params));
}

hipError_t hipGraphAddEventRecordNode(hipGraphNode_t* out, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipEvent_t event) {
    return appendNode(out, graph, deps, count, hipGraphNodeTypeEventRecord, prepareEvent(event));
}
hipError_t hipGraphEventRecordNodeGetEvent(hipGraphNode_t node, hipEvent_t* event) {
    return readEvent(node, hipGraphNodeTypeEventRecord, event);
}
hipError_t hipGraphEventRecordNodeSetEvent(hipGraphNode_t node, hipEvent_t event) {
    return replaceNode(nullptr, node, hipGraphNodeTypeEventRecord, prepareEvent(event));
}
hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t exec, hipGraphNode_t node, hipEvent_t event) {
    return replaceNode(&exec, node, hipGraphNodeTypeEventRecord, prepareEvent(event));
}

hipError_t hipGraphAddEventWaitNode(hipGraphNode_t* out, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipEvent_t event) {
    return appendNode(out, graph, deps, count, hipGraphNodeTypeWaitEvent, prepareEvent(event));
}
hipError_t hipGraphEventWaitNodeGetEvent(hipGraphNode_t node, hipEvent_t* event) {
    return readEvent(node, hipGraphNodeTypeWaitEvent, event);
}
hipError_t hipGraphEventWaitNodeSetEvent(hipGraphNode_t node, hipEvent_t event) {
    return replaceNode(nullptr, node, hipGraphNodeTypeWaitEvent, prepareEvent(event));
}
hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t exec, hipGraphNode_t node, hipEvent_t event) {
    return replaceNode(&exec, node, hipGraphNodeTypeWaitEvent, prepareEvent(event));
}

hipError_t hipGraphAddEmptyNode(hipGraphNode_t* node, hipGraph_t graph,
                                const hipGraphNode_t* deps, size_t count) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeEmpty,
                      [](Runtime&, Graph&, Command&) { return hipSuccess; });
}

hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node, hipGraph_t* graph) {
    if (!graph) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        for (auto& [handle, view] : r.graphs) {
            size_t i = view.index(node);
            if (i == SIZE_MAX) continue;
            const auto& child = view.data->commands[i].child;
            if (!child) return hipErrorInvalidValue;
            auto existing = view.embedded.find(node);
            if (existing != view.embedded.end()) {
                *graph = existing->second;
                return hipSuccess;
            }
            GraphView nested(std::make_shared<Graph>(*child));
            nested.owner = handle;
            nested.ownerNode = node;
            auto id = aurora::newHandle<hipGraph_t>();
            // Allocate both map entries before publishing either.
            std::map<hipGraph_t, GraphView> pending;
            pending.emplace(id, std::move(nested));
            view.embedded.emplace(node, id);
            r.graphs.merge(pending);
            *graph = id;
            return hipSuccess;
        }
        return hipErrorInvalidValue;
    });
}

hipError_t hipGraphAddChildGraphNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count, hipGraph_t child) {
    if (child == graph) return record(hipErrorInvalidValue);
    return appendNode(node, graph, deps, count, hipGraphNodeTypeGraph, prepareChild(child));
}

hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                               hipGraph_t child) {
    return replaceNode(&exec, node, hipGraphNodeTypeGraph, prepareChild(child));
}

hipError_t hipGraphAddMemsetNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipMemsetParams* params) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemset, prepareMemset(params));
}

hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node, hipMemsetParams* params) {
    return readParams(node, hipGraphNodeTypeMemset, params);
}

hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                        const hipMemsetParams* params) {
    return replaceNode(nullptr, node, hipGraphNodeTypeMemset, prepareMemset(params));
}

hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        const hipMemsetParams* params) {
    return replaceNode(&exec, node, hipGraphNodeTypeMemset, prepareMemset(params));
}

hipError_t hipGraphAddMemcpyNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipMemcpy3DParms* params) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemcpy, prepareMemcpy(params));
}

hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node, hipMemcpy3DParms* params) {
    return readParams(node, hipGraphNodeTypeMemcpy, params);
}

hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                        const hipMemcpy3DParms* params) {
    return replaceNode(nullptr, node, hipGraphNodeTypeMemcpy, prepareMemcpy(params));
}

hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        hipMemcpy3DParms* params) {
    return replaceNode(&exec, node, hipGraphNodeTypeMemcpy, prepareMemcpy(params));
}

hipError_t hipDrvGraphAddMemsetNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count,
                                     const hipMemsetParams* params, hipCtx_t ctx) {
    unsigned version;
    if (ctx != &primaryContext && hipCtxGetApiVersion(ctx, &version)) return record(hipErrorInvalidValue);
    return hipGraphAddMemsetNode(node, graph, deps, count, params);
}
hipError_t hipDrvGraphExecMemsetNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                              const hipMemsetParams* params, hipCtx_t ctx) {
    unsigned version;
    if (ctx != &primaryContext && hipCtxGetApiVersion(ctx, &version)) return record(hipErrorInvalidValue);
    return hipGraphExecMemsetNodeSetParams(exec, node, params);
}
hipError_t hipDrvGraphAddMemFreeNode(hipGraphNode_t* node, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipDeviceptr_t ptr) {
    return hipGraphAddMemFreeNode(node, graph, deps, count, ptr);
}
hipError_t hipDrvGraphAddMemcpyNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count,
                                     const HIP_MEMCPY3D* params, hipCtx_t ctx) {
    if (ctx != &primaryContext) {
        unsigned version;
        if (hipCtxGetApiVersion(ctx, &version)) return record(hipErrorInvalidValue);
    }
    hipMemcpy3DParms p{};
    if (auto rc = driverParams(params, p)) return rc;
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, params));
}

hipError_t hipDrvGraphMemcpyNodeSetParams(hipGraphNode_t node, const HIP_MEMCPY3D* params) {
    hipMemcpy3DParms p{};
    if (auto rc = driverParams(params, p)) return rc;
    return replaceNode(nullptr, node, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, params));
}

hipError_t hipDrvGraphExecMemcpyNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                              const HIP_MEMCPY3D* params, hipCtx_t ctx) {
    if (ctx != &primaryContext) {
        unsigned version;
        if (hipCtxGetApiVersion(ctx, &version)) return record(hipErrorInvalidValue);
    }
    hipMemcpy3DParms p{};
    if (auto rc = driverParams(params, p)) return rc;
    return replaceNode(&exec, node, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, params));
}

hipError_t hipDrvGraphMemcpyNodeGetParams(hipGraphNode_t node, HIP_MEMCPY3D* params) {
    if (!params) return record(hipErrorInvalidValue);
    bool driver = false;
    if (auto rc = locked([&](Runtime& r) {
            auto cmd = lookupCommand(r, node, hipGraphNodeTypeMemcpy);
            if (!cmd) return hipErrorInvalidValue;
            if (auto* p = cmd->params ? std::get_if<DriverCopyParams>(cmd->params.get()) : nullptr) {
                *params = p->driver;
                driver = true;
            }
            return hipSuccess;
        })) return rc;
    if (driver) return hipSuccess;
    hipMemcpy3DParms p{};
    if (auto rc = hipGraphMemcpyNodeGetParams(node, &p)) return rc;
    // Captured default copies always bind two GPU-visible allocations.
    const bool sh = p.kind == hipMemcpyHostToDevice || p.kind == hipMemcpyHostToHost;
    const bool dh = p.kind == hipMemcpyDeviceToHost || p.kind == hipMemcpyHostToHost;
    *params = {
        p.srcPos.x, p.srcPos.y, p.srcPos.z, 0, sh ? hipMemoryTypeHost : hipMemoryTypeDevice,
        sh ? p.srcPtr.ptr : nullptr, sh ? nullptr : p.srcPtr.ptr, nullptr, p.srcPtr.pitch, p.srcPtr.ysize,
        p.dstPos.x, p.dstPos.y, p.dstPos.z, 0, dh ? hipMemoryTypeHost : hipMemoryTypeDevice,
        dh ? p.dstPtr.ptr : nullptr, dh ? nullptr : p.dstPtr.ptr, nullptr, p.dstPtr.pitch, p.dstPtr.ysize,
        p.extent.width, p.extent.height, p.extent.depth
    };
    return hipSuccess;
}

// Vulkan descriptors reference a concrete buffer, so the address is reserved
// at node creation. The alloc and free commands control its logical lifetime.
// An executable can replay the same address after the graph has been destroyed.
hipError_t hipGraphAddMemAllocNode(hipGraphNode_t* node, hipGraph_t graph,
                                   const hipGraphNode_t* deps, size_t count, hipMemAllocNodeParams* p) {
    if (!p || !p->bytesize || p->poolProps.allocType != hipMemAllocationTypePinned ||
        p->poolProps.location.type != hipMemLocationTypeDevice || p->poolProps.location.id ||
        p->poolProps.handleTypes != hipMemHandleTypeNone || p->accessDescCount > 1)
        return record(hipErrorInvalidValue);
    if (p->accessDescCount && (!p->accessDescs ||
        p->accessDescs->location.type != hipMemLocationTypeDevice || p->accessDescs->location.id ||
        p->accessDescs->flags != hipMemAccessFlagsProtReadWrite)) return record(hipErrorInvalidValue);
    void* address{};
    auto result = appendNode(node, graph, deps, count, hipGraphNodeTypeMemAlloc,
        [&](Runtime& r, Graph& inputs, Command& cmd) {
            if (p->bytesize > r.totalGlobalMem) return hipErrorOutOfMemory;
            auto state = std::make_shared<GraphAllocation>();
            state->params = *p;
            if (p->accessDescCount) state->access = *p->accessDescs;
            state->params.accessDescs = p->accessDescCount ? &state->access : nullptr;
            if (auto rc = r.allocate(&address, p->bytesize, hipMemoryTypeDevice, 0)) return rc;
            auto key = reinterpret_cast<uintptr_t>(address);
            // Keep ownership local until all fallible bookkeeping is complete.
            auto reservation = r.allocations.extract(key);
            inputs.remember(cmd, reservation.mapped().get());
            state->params.dptr = address;
            cmd.allocation = state;
            r.graphMemory.emplace(key, Runtime::GraphBlock{state, false});
            r.allocations.insert(std::move(reservation));
            return hipSuccess;
        });
    if (!result) p->dptr = address;
    return result;
}

hipError_t hipGraphAddMemFreeNode(hipGraphNode_t* node, hipGraph_t graph,
                                  const hipGraphNode_t* deps, size_t count, void* address) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemFree,
        [&](Runtime& r, Graph& inputs, Command& cmd) {
            auto key = reinterpret_cast<uintptr_t>(address);
            if (!r.graphMemory.count(key)) return hipErrorInvalidValue;
            for (auto& other : r.graphs.at(graph).data->commands)
                if (other.freeAddress == address) return hipErrorInvalidValue;
            inputs.remember(cmd, r.allocations.at(key).get());
            cmd.freeAddress = address;
            return hipSuccess;
        });
}

namespace {
const Command* lookupCommand(Runtime& r, hipGraphNode_t node, hipGraphNodeType type) {
    for (auto& entry : r.graphs) {
        auto& view = entry.second;
        auto index = view.index(node);
        if (index == SIZE_MAX) continue;
        auto& command = view.data->commands[index];
        return command.type == type ? &command : nullptr;
    }
    return nullptr;
}
}
hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node, hipMemAllocNodeParams* out) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto cmd = lookupCommand(r, node, hipGraphNodeTypeMemAlloc);
        if (!cmd) return hipErrorInvalidValue;
        *out = cmd->allocation->params;
        return hipSuccess;
    });
}
hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node, void* out) {
    if (!out) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto cmd = lookupCommand(r, node, hipGraphNodeTypeMemFree);
        if (!cmd) return hipErrorInvalidValue;
        std::memcpy(out, &cmd->freeAddress, sizeof(void*));
        return hipSuccess;
    });
}

hipError_t hipDeviceGetGraphMemAttribute(int device, hipGraphMemAttributeType attr, void* out) {
    if (device) return record(hipErrorInvalidDevice);
    if (!out || unsigned(attr) > hipGraphMemAttrReservedMemHigh) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        std::memcpy(out, &r.graphStats[attr], sizeof(uint64_t));
        return hipSuccess;
    });
}
hipError_t hipDeviceSetGraphMemAttribute(int device, hipGraphMemAttributeType attr, void* value) {
    if (device) return record(hipErrorInvalidDevice);
    if (!value || (attr != hipGraphMemAttrUsedMemHigh && attr != hipGraphMemAttrReservedMemHigh))
        return record(hipErrorInvalidValue);
    uint64_t input;
    std::memcpy(&input, value, sizeof(input));
    if (input) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        r.graphStats[attr] = r.graphStats[attr - 1];
        return hipSuccess;
    });
}
hipError_t hipDeviceGraphMemTrim(int device) {
    if (device) return record(hipErrorInvalidDevice);
    return locked([](Runtime& r) {
        r.retireGraphMemory();
        return hipSuccess;
    });
}

namespace {
hipError_t setKernelAttributes(Runtime& r, hipGraphNode_t node, const KernelAttributes& attrs) {
    for (auto& entry : r.graphs) {
        auto& view = entry.second;
        auto i = view.index(node);
        if (i == SIZE_MAX) continue;
        if (view.data->commands[i].type != hipGraphNodeTypeKernel) return hipErrorInvalidValue;
        auto next = std::make_shared<Graph>(*view.data);
        next->commands[i].attributes = std::make_shared<KernelAttributes>(attrs);
        return publishEdit(r, view, std::move(next));
    }
    return hipErrorInvalidValue;
}
}
hipError_t hipGraphKernelNodeSetAttribute(hipGraphNode_t node, hipKernelNodeAttrID attr,
                                          const hipKernelNodeAttrValue* value) {
    if (!value) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto cmd = lookupCommand(r, node, hipGraphNodeTypeKernel);
        if (!cmd) return hipErrorInvalidValue;
        auto attrs = cmd->attributes ? *cmd->attributes : KernelAttributes{};
        switch (attr) {
        case hipKernelNodeAttributePriority: attrs.priority = value->priority; break;
        case hipKernelNodeAttributeCooperative: attrs.cooperative = value->cooperative; break;
        case hipKernelNodeAttributeAccessPolicyWindow: {
            const auto& w = value->accessPolicyWindow;
            hipDeviceProp_t props;
            if (auto rc = hipGetDeviceProperties(&props, 0)) return rc;
            if (w.num_bytes > size_t(props.accessPolicyMaxWindowSize) ||
                !(w.hitRatio >= 0 && w.hitRatio <= 1) || unsigned(w.hitProp) > hipAccessPropertyPersisting ||
                unsigned(w.missProp) > hipAccessPropertyStreaming) return hipErrorInvalidValue;
            attrs.window = w;
            break;
        }
        default: return hipErrorInvalidValue;
        }
        return setKernelAttributes(r, node, attrs);
    });
}
hipError_t hipGraphKernelNodeGetAttribute(hipGraphNode_t node, hipKernelNodeAttrID attr,
                                          hipKernelNodeAttrValue* value) {
    if (!value) return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        auto cmd = lookupCommand(r, node, hipGraphNodeTypeKernel);
        if (!cmd) return hipErrorInvalidValue;
        auto attrs = cmd->attributes ? *cmd->attributes : KernelAttributes{};
        switch (attr) {
        case hipKernelNodeAttributePriority: value->priority = attrs.priority; break;
        case hipKernelNodeAttributeCooperative: value->cooperative = attrs.cooperative; break;
        case hipKernelNodeAttributeAccessPolicyWindow: value->accessPolicyWindow = attrs.window; break;
        default: return hipErrorInvalidValue;
        }
        return hipSuccess;
    });
}
hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t src, hipGraphNode_t dst) {
    return locked([&](Runtime& r) {
        auto cmd = lookupCommand(r, src, hipGraphNodeTypeKernel);
        if (!cmd) return hipErrorInvalidValue;
        return setKernelAttributes(r, dst, cmd->attributes ? *cmd->attributes : KernelAttributes{});
    });
}

// Resolve a registered global first, then a subview of an existing device
// allocation such as a module global. Bounds are relative to the symbol.
static auto prepareSymbol(void* dst, const void* src, size_t bytes, size_t offset, hipMemcpyKind kind, bool to) {
    return [=](Runtime& r, Graph& inputs, Command& cmd) {
        auto key = to ? dst : src;
        auto other = to ? src : dst;
        void* data = const_cast<void*>(key);
        auto symbol = r.find(key);
        if (!symbol.alloc) {
            if (auto rc = resolveSymbol(r, key, data)) return rc;
            symbol = r.find(data);
        }
        if (symbol.alloc->type == hipMemoryTypeHost) return hipErrorInvalidSymbol;
        if (!other || !bytes || offset > symbol.remaining || bytes > symbol.remaining - offset)
            return hipErrorInvalidValue;
        data = static_cast<char*>(data) + offset;
        auto p = to ? linearCopy(data, src, bytes, kind) : linearCopy(dst, data, bytes, kind);
        return prepareMemcpy(&p)(r, inputs, cmd);
    };
}
hipError_t hipGraphAddMemcpyNodeToSymbol(hipGraphNode_t* node, hipGraph_t graph,
        const hipGraphNode_t* deps, size_t count, const void* symbol, const void* src,
        size_t bytes, size_t offset, hipMemcpyKind kind) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemcpyToSymbol,
                      prepareSymbol(const_cast<void*>(symbol), src, bytes, offset, kind, true));
}
hipError_t hipGraphAddMemcpyNodeFromSymbol(hipGraphNode_t* node, hipGraph_t graph,
        const hipGraphNode_t* deps, size_t count, void* dst, const void* symbol,
        size_t bytes, size_t offset, hipMemcpyKind kind) {
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemcpyFromSymbol,
                      prepareSymbol(dst, symbol, bytes, offset, kind, false));
}
hipError_t hipGraphMemcpyNodeSetParamsToSymbol(hipGraphNode_t node, const void* symbol, const void* src,
                                               size_t bytes, size_t offset, hipMemcpyKind kind) {
    return replaceNode(nullptr, node, hipGraphNodeTypeMemcpyToSymbol,
                       prepareSymbol(const_cast<void*>(symbol), src, bytes, offset, kind, true));
}
hipError_t hipGraphExecMemcpyNodeSetParamsToSymbol(hipGraphExec_t exec, hipGraphNode_t node,
                                                   const void* symbol, const void* src, size_t bytes,
                                                   size_t offset, hipMemcpyKind kind) {
    return replaceNode(&exec, node, hipGraphNodeTypeMemcpyToSymbol,
                       prepareSymbol(const_cast<void*>(symbol), src, bytes, offset, kind, true));
}
hipError_t hipGraphMemcpyNodeSetParamsFromSymbol(hipGraphNode_t node, void* dst, const void* symbol,
                                                 size_t bytes, size_t offset, hipMemcpyKind kind) {
    return replaceNode(nullptr, node, hipGraphNodeTypeMemcpyFromSymbol,
                       prepareSymbol(dst, symbol, bytes, offset, kind, false));
}
hipError_t hipGraphExecMemcpyNodeSetParamsFromSymbol(hipGraphExec_t exec, hipGraphNode_t node, void* dst,
                                                     const void* symbol, size_t bytes, size_t offset,
                                                     hipMemcpyKind kind) {
    return replaceNode(&exec, node, hipGraphNodeTypeMemcpyFromSymbol,
                       prepareSymbol(dst, symbol, bytes, offset, kind, false));
}

hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t* node, hipGraph_t graph,
                                   const hipGraphNode_t* deps, size_t count, void* dst,
                                   const void* src, size_t bytes, hipMemcpyKind kind) {
    auto p = linearCopy(dst, src, bytes, kind);
    return appendNode(node, graph, deps, count, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, nullptr, true));
}

hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node,
                                        void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    auto p = linearCopy(dst, src, bytes, kind);
    return replaceNode(nullptr, node, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, nullptr, true));
}

hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t exec, hipGraphNode_t node,
                                        void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    // An instantiated node keeps its copy direction.
    if (auto rc = locked([&](Runtime& r) {
            auto it = r.executables.find(exec);
            if (it == r.executables.end()) return hipErrorInvalidValue;
            auto i = GraphView::lookup(it->second.nodes, node);
            if (i >= it->second.data->commands.size()) return hipErrorInvalidValue;
            const auto& cmd = it->second.data->commands[i];
            return cmd.type != hipGraphNodeTypeMemcpy || (cmd.params && copyParams(cmd.params.get())->kind != kind)
                ? hipErrorInvalidValue : hipSuccess;
        })) return rc;
    auto p = linearCopy(dst, src, bytes, kind);
    return replaceNode(&exec, node, hipGraphNodeTypeMemcpy, prepareMemcpy(&p, nullptr, true));
}

hipError_t hipGraphExecUpdate(hipGraphExec_t exec, hipGraph_t graph, hipGraphNode_t* errorNode,
                              hipGraphExecUpdateResult* result) {
    if (!result || !errorNode) return record(hipErrorInvalidValue);
    *errorNode = nullptr;
    *result = hipGraphExecUpdateError;
    return locked([&](Runtime& r) {
        auto current = r.executables.find(exec);
        auto next = r.graphs.find(graph);
        if (current == r.executables.end() || next == r.graphs.end()) return hipErrorInvalidValue;
        const auto& before = current->second.data->commands;
        const auto& after = next->second.data->commands;
        if (before.size() != after.size()) {
            *result = hipGraphExecUpdateErrorTopologyChanged;
            return hipErrorGraphExecUpdateFailure;
        }
        for (size_t i = 0; i < before.size(); ++i) {
            if (before[i].child && after[i].child &&
                !sameStructure(*before[i].child, *after[i].child)) {
                *errorNode = next->second.nodes[i];
                *result = hipGraphExecUpdateErrorTopologyChanged;
                return hipErrorGraphExecUpdateFailure;
            }
            if (before[i].type != after[i].type) {
                *errorNode = next->second.nodes[i];
                *result = hipGraphExecUpdateErrorNodeTypeChanged;
                return hipErrorGraphExecUpdateFailure;
            }
        }
        const auto& from = current->second.data->edges;
        const auto& to = next->second.data->edges;
        if (from != to) {
            // Name a node whose dependencies differ.
            size_t i = 0;
            while (i < from.size() && i < to.size() && from[i] == to[i]) ++i;
            *errorNode = next->second.nodes[i < to.size() ? to[i].second : from[i].second];
            *result = hipGraphExecUpdateErrorTopologyChanged;
            return hipErrorGraphExecUpdateFailure;
        }
        for (size_t i = 0; i < before.size(); ++i) {
            // Keep the direction of a copy. Only the address and value of a
            // 2D fill may change.
            auto* from = copyParams(before[i].params.get());
            auto* to = copyParams(after[i].params.get());
            const bool turned = from && to && from->kind != to->kind &&
                                from->kind != hipMemcpyDefault && to->kind != hipMemcpyDefault;
            auto* fill = std::get_if<hipMemsetParams>(before[i].params.get());
            if (turned || (fill && fill->height > 1 && !sameFill(before[i], after[i]))) {
                *errorNode = next->second.nodes[i];
                *result = hipGraphExecUpdateErrorParametersChanged;
                return hipErrorGraphExecUpdateFailure;
            }
        }
        // Each captured dispatch owns its complete code and binding layout.
        // Swap the immutable sequence only after checking the entire chain.
        // Existing node controls still refer to the instantiating graph.
        current->second.data = next->second.data;
        current->second.replay = {};
        r.retireGraphMemory();
        *result = hipGraphExecUpdateSuccess;
        return hipSuccess;
    });
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
    return locked([&](Runtime& r) {
        if (auto it = r.captures.find(graph); it != r.captures.end()) return it->second.invalidate();
        auto it = r.graphs.find(graph);
        if (it == r.graphs.end()) return hipErrorInvalidValue;
        if (it->second.owner) return hipErrorInvalidValue;
        r.retireGraph(graph);
        r.retireGraphMemory();
        return hipSuccess;
    });
}
hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
    return locked([&](Runtime& r) {
        if (!r.executables.erase(exec)) return hipErrorInvalidValue;
        r.retireGraphMemory();
        return hipSuccess;
    });
}
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
    return locked([&](Runtime& r) {
        if (auto rc = r.checkUncaptured(stream)) return rc;
        auto it = r.executables.find(exec);
        if (!r.valid(stream) || it == r.executables.end())
            return hipErrorInvalidValue;
        auto& instance = it->second;
        if (auto rc = prepareReplay(r, instance)) return rc;
        // Record the submitted prefix even when a later command fails.
        struct LastUse {
            const Graph& graph;
            ~LastUse() {
                for (const auto& entry : graph.users)
                    entry.second.payload->through = aurora::submitted();
                for (auto* payload : graph.childUsers) payload->through = aurora::submitted();
            }
        } lastUse{*instance.data};
        hipError_t rc;
        if (instance.replay.recording) {
            rc = aurora::submitCompiledGraph(r.queue, instance.replay.recording);
            if (!rc) r.mark(stream);
        } else {
            rc = submitGraph(r, stream, *instance.data, instance.disabled,
                             instance.flags & hipGraphInstantiateFlagAutoFreeOnLaunch);
        }
        if (!r.graphMemory.empty()) r.retireGraphMemory();
        return rc;
    });
}

hipError_t hipMemAllocHost(void** ptr, size_t size) { return hipHostMalloc(ptr, size, 0); }

// Exactly one device exists, so every valid list selects it.
hipError_t hipSetValidDevices(int* devices, int count) {
    int available;
    if (auto rc = hipGetDeviceCount(&available)) return rc;
    if (count < 0 || count > available || (!devices && count)) return record(hipErrorInvalidValue);
    for (int i = 0; i < count; ++i)
        if (devices[i] < 0 || devices[i] >= available) return record(hipErrorInvalidDevice);
    return hipSuccess;
}
hipError_t hipExtGetLinkTypeAndHopCount(int device1, int device2, uint32_t* linkType, uint32_t* hops) {
    if (!linkType || !hops || device1 < 0 || device2 < 0) return record(hipErrorInvalidValue);
    if (device1 || device2) return record(hipErrorInvalidDevice);
    return record(hipErrorInvalidValue); // A device has no link to itself.
}
hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attr, int, int) {
    if (!value || unsigned(attr) > hipDevP2PAttrHipArrayAccessSupported) return record(hipErrorInvalidValue);
    return record(hipErrorInvalidDevice); // No second device can form a pair.
}
static hipError_t peerContext(hipCtx_t peer, hipError_t result) {
    return locked([&](Runtime& r) { return validContext(r, peer) ? result : hipErrorInvalidContext; });
}
hipError_t hipCtxEnablePeerAccess(hipCtx_t peer, unsigned flags) {
    return flags ? record(hipErrorInvalidValue) : peerContext(peer, hipErrorPeerAccessUnsupported);
}
hipError_t hipCtxDisablePeerAccess(hipCtx_t peer) { return peerContext(peer, hipErrorPeerAccessNotEnabled); }

hipError_t hipExtEnableLogging() {
    logging = true;
    return hipSuccess;
}
hipError_t hipExtDisableLogging() {
    logging = false;
    return hipSuccess;
}
// The size limits ROCm's log file. This log goes to stderr only.
hipError_t hipExtSetLoggingParams(size_t level, size_t, size_t mask) {
    logLevel = level;
    logMask = mask;
    return hipSuccess;
}
const char* hipApiName(uint32_t id) {
    // Indexed by the SDK's hip_api_id_t. Empty entries are reserved.
    static constexpr const char* names[] = {
    "__hipPopCallConfiguration", "__hipPushCallConfiguration", "hipArray3DCreate", "hipArrayCreate",
    "hipArrayDestroy", "hipChooseDeviceR0000", "hipConfigureCall", "hipCtxCreate", "hipCtxDestroy",
    "hipCtxDisablePeerAccess", "hipCtxEnablePeerAccess", "hipCtxGetApiVersion", "hipCtxGetCacheConfig",
    "hipCtxGetCurrent", "hipCtxGetDevice", "hipCtxGetFlags", "hipCtxGetSharedMemConfig", "hipCtxPopCurrent",
    "hipCtxPushCurrent", "hipCtxSetCacheConfig", "hipCtxSetCurrent", "hipCtxSetSharedMemConfig",
    "hipCtxSynchronize", "hipDestroyExternalMemory", "hipDestroyExternalSemaphore",
    "hipDeviceCanAccessPeer", "hipDeviceComputeCapability", "hipDeviceDisablePeerAccess",
    "hipDeviceEnablePeerAccess", "hipDeviceGet", "hipDeviceGetAttribute", "hipDeviceGetByPCIBusId",
    "hipDeviceGetCacheConfig", "hipDeviceGetLimit", "hipDeviceGetName", "hipDeviceGetP2PAttribute",
    "hipDeviceGetPCIBusId", "hipDeviceGetSharedMemConfig", "hipDeviceGetStreamPriorityRange",
    "hipDevicePrimaryCtxGetState", "hipDevicePrimaryCtxRelease", "hipDevicePrimaryCtxReset",
    "hipDevicePrimaryCtxRetain", "hipDevicePrimaryCtxSetFlags", "hipDeviceReset", "hipDeviceSetCacheConfig",
    "hipDeviceSetSharedMemConfig", "hipDeviceSynchronize", "hipDeviceTotalMem", "RESERVED_50",
    "hipDrvMemcpy2DUnaligned", "hipDrvMemcpy3D", "hipDrvMemcpy3DAsync", "hipEventCreate",
    "hipEventCreateWithFlags", "hipEventDestroy", "hipEventElapsedTime", "hipEventQuery", "hipEventRecord",
    "hipEventSynchronize", "hipExtGetLinkTypeAndHopCount", "hipExtLaunchKernel",
    "hipExtLaunchMultiKernelMultiDevice", "hipExtMallocWithFlags", "hipExtModuleLaunchKernel",
    "hipExtStreamCreateWithCUMask", "hipExtStreamGetCUMask", "hipExternalMemoryGetMappedBuffer", "hipFree",
    "hipFreeArray", "hipFreeHost", "hipFreeMipmappedArray", "hipFuncGetAttribute", "hipFuncGetAttributes",
    "hipFuncSetAttribute", "hipFuncSetCacheConfig", "hipFuncSetSharedMemConfig", "hipGetDevice",
    "hipGetDeviceCount", "hipGetDeviceFlags", "hipGetDevicePropertiesR0000", "RESERVED_82", "RESERVED_83",
    "hipGetLastError", "hipGetMipmappedArrayLevel", "hipGetSymbolAddress", "hipGetSymbolSize",
    "hipHccModuleLaunchKernel", "hipHostAlloc", "hipHostFree", "hipHostGetDevicePointer", "hipHostGetFlags",
    "hipHostMalloc", "hipHostRegister", "hipHostUnregister", "hipImportExternalMemory",
    "hipImportExternalSemaphore", "hipInit", "hipIpcCloseMemHandle", "hipIpcGetEventHandle",
    "hipIpcGetMemHandle", "hipIpcOpenEventHandle", "hipIpcOpenMemHandle", "hipLaunchByPtr",
    "hipLaunchCooperativeKernel", "hipLaunchCooperativeKernelMultiDevice", "hipLaunchKernel", "hipMalloc",
    "hipMalloc3D", "hipMalloc3DArray", "hipMallocArray", "hipMallocHost", "hipMallocManaged",
    "hipMallocMipmappedArray", "hipMallocPitch", "hipMemAdvise", "hipMemAllocHost", "hipMemAllocPitch",
    "hipMemGetAddressRange", "hipMemGetInfo", "hipMemPrefetchAsync", "hipMemPtrGetInfo",
    "hipMemRangeGetAttribute", "hipMemRangeGetAttributes", "hipMemcpy", "hipMemcpy2D", "hipMemcpy2DAsync",
    "hipMemcpy2DFromArray", "hipMemcpy2DFromArrayAsync", "hipMemcpy2DToArray", "hipMemcpy2DToArrayAsync",
    "hipMemcpy3D", "hipMemcpy3DAsync", "hipMemcpyAsync", "hipMemcpyAtoH", "hipMemcpyDtoD",
    "hipMemcpyDtoDAsync", "hipMemcpyDtoH", "hipMemcpyDtoHAsync", "hipMemcpyFromArray",
    "hipMemcpyFromSymbol", "hipMemcpyFromSymbolAsync", "hipMemcpyHtoA", "hipMemcpyHtoD",
    "hipMemcpyHtoDAsync", "hipMemcpyParam2D", "hipMemcpyParam2DAsync", "hipMemcpyPeer",
    "hipMemcpyPeerAsync", "hipMemcpyToArray", "hipMemcpyToSymbol", "hipMemcpyToSymbolAsync",
    "hipMemcpyWithStream", "hipMemset", "hipMemset2D", "hipMemset2DAsync", "hipMemset3D",
    "hipMemset3DAsync", "hipMemsetAsync", "hipMemsetD16", "hipMemsetD16Async", "hipMemsetD32",
    "hipMemsetD32Async", "hipMemsetD8", "hipMemsetD8Async", "hipModuleGetFunction", "hipModuleGetGlobal",
    "hipModuleGetTexRef", "hipModuleLaunchKernel", "hipModuleLoad", "hipModuleLoadData",
    "hipModuleLoadDataEx", "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
    "hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
    "hipModuleOccupancyMaxPotentialBlockSize", "hipModuleOccupancyMaxPotentialBlockSizeWithFlags",
    "hipModuleUnload", "hipOccupancyMaxActiveBlocksPerMultiprocessor",
    "hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", "hipOccupancyMaxPotentialBlockSize",
    "hipPeekAtLastError", "hipPointerGetAttributes", "hipProfilerStart", "hipProfilerStop", "RESERVED_185",
    "hipSetDevice", "hipSetDeviceFlags", "hipSetupArgument", "hipSignalExternalSemaphoresAsync",
    "hipStreamAddCallback", "hipStreamAttachMemAsync", "hipStreamCreate", "hipStreamCreateWithFlags",
    "hipStreamCreateWithPriority", "hipStreamDestroy", "hipStreamGetFlags", "hipStreamGetPriority",
    "hipStreamQuery", "hipStreamSynchronize", "hipStreamWaitEvent", "hipStreamWaitValue32",
    "hipStreamWaitValue64", "hipStreamWriteValue32", "hipStreamWriteValue64",
    "hipWaitExternalSemaphoresAsync", "hipCreateSurfaceObject", "hipDestroySurfaceObject",
    "hipGraphAddKernelNode", "hipGraphAddMemcpyNode", "hipGraphAddMemsetNode", "hipGraphCreate",
    "hipGraphDestroy", "hipGraphExecDestroy", "hipGraphInstantiate", "hipGraphLaunch",
    "hipMipmappedArrayCreate", "hipMipmappedArrayDestroy", "hipMipmappedArrayGetLevel",
    "hipStreamBeginCapture", "hipStreamEndCapture", "hipTexRefGetAddress", "hipTexRefGetFlags",
    "hipTexRefGetFormat", "hipTexRefGetMaxAnisotropy", "hipTexRefGetMipMappedArray",
    "hipTexRefGetMipmapLevelBias", "hipTexRefGetMipmapLevelClamp", "hipTexRefSetAddress",
    "hipTexRefSetAddress2D", "hipTexRefSetBorderColor", "hipTexRefSetFormat", "hipTexRefSetMaxAnisotropy",
    "hipTexRefSetMipmapLevelClamp", "hipTexRefSetMipmappedArray", "hipGLGetDevices",
    "hipGraphAddDependencies", "hipGraphAddEmptyNode", "hipGraphExecKernelNodeSetParams",
    "hipGraphGetNodes", "hipGraphGetRootNodes", "hipGraphKernelNodeGetParams",
    "hipGraphKernelNodeSetParams", "hipGraphMemcpyNodeGetParams", "hipGraphMemcpyNodeSetParams",
    "hipGraphMemsetNodeGetParams", "hipGraphMemsetNodeSetParams", "hipGraphicsGLRegisterBuffer",
    "hipGraphicsMapResources", "hipGraphicsResourceGetMappedPointer", "hipGraphicsUnmapResources",
    "hipGraphicsUnregisterResource", "hipGraphAddChildGraphNode", "hipGraphAddEventRecordNode",
    "hipGraphAddEventWaitNode", "hipGraphAddHostNode", "hipGraphAddMemcpyNode1D",
    "hipGraphAddMemcpyNodeFromSymbol", "hipGraphAddMemcpyNodeToSymbol", "hipGraphChildGraphNodeGetGraph",
    "hipGraphClone", "hipGraphDestroyNode", "hipGraphEventRecordNodeGetEvent",
    "hipGraphEventRecordNodeSetEvent", "hipGraphEventWaitNodeGetEvent", "hipGraphEventWaitNodeSetEvent",
    "hipGraphExecChildGraphNodeSetParams", "hipGraphExecEventRecordNodeSetEvent",
    "hipGraphExecEventWaitNodeSetEvent", "hipGraphExecHostNodeSetParams", "hipGraphExecMemcpyNodeSetParams",
    "hipGraphExecMemcpyNodeSetParams1D", "hipGraphExecMemcpyNodeSetParamsFromSymbol",
    "hipGraphExecMemcpyNodeSetParamsToSymbol", "hipGraphExecMemsetNodeSetParams", "hipGraphExecUpdate",
    "hipGraphGetEdges", "hipGraphHostNodeGetParams", "hipGraphHostNodeSetParams",
    "hipGraphInstantiateWithFlags", "hipGraphMemcpyNodeSetParams1D",
    "hipGraphMemcpyNodeSetParamsFromSymbol", "hipGraphMemcpyNodeSetParamsToSymbol",
    "hipGraphNodeFindInClone", "hipGraphNodeGetDependencies", "hipGraphNodeGetDependentNodes",
    "hipGraphNodeGetType", "hipGraphRemoveDependencies", "hipStreamGetCaptureInfo",
    "hipStreamGetCaptureInfo_v2", "hipStreamIsCapturing", "hipStreamUpdateCaptureDependencies",
    "hipDrvPointerGetAttributes", "hipGraphicsGLRegisterImage", "hipGraphicsSubResourceGetMappedArray",
    "hipPointerGetAttribute", "RESERVED_296", "hipThreadExchangeStreamCaptureMode", "hipDeviceGetUuid",
    "hipGetChannelDesc", "hipGraphKernelNodeGetAttribute", "hipGraphKernelNodeSetAttribute",
    "hipLaunchHostFunc", "hipDeviceGetDefaultMemPool", "hipDeviceGetMemPool", "hipDeviceSetMemPool",
    "hipFreeAsync", "hipMallocAsync", "hipMallocFromPoolAsync", "hipMemPoolCreate", "hipMemPoolDestroy",
    "hipMemPoolExportPointer", "hipMemPoolExportToShareableHandle", "hipMemPoolGetAccess",
    "hipMemPoolGetAttribute", "hipMemPoolImportFromShareableHandle", "hipMemPoolImportPointer",
    "hipMemPoolSetAccess", "hipMemPoolSetAttribute", "hipMemPoolTrimTo", "hipMemAddressFree",
    "hipMemAddressReserve", "hipMemCreate", "hipMemExportToShareableHandle", "hipMemGetAccess",
    "hipMemGetAllocationGranularity", "hipMemGetAllocationPropertiesFromHandle",
    "hipMemImportFromShareableHandle", "hipMemMap", "hipMemMapArrayAsync", "hipMemRelease",
    "hipMemRetainAllocationHandle", "hipMemSetAccess", "hipMemUnmap", "hipDeviceSetGraphMemAttribute",
    "hipDeviceGetGraphMemAttribute", "hipDeviceGraphMemTrim", "hipDeviceSetLimit", "hipTexRefSetArray",
    "hipTexRefSetFlags", "hipTexRefSetMipmapLevelBias", "hipDriverGetVersion", "hipGraphUpload",
    "hipRuntimeGetVersion", "hipUserObjectCreate", "hipUserObjectRelease", "hipUserObjectRetain",
    "hipGraphRetainUserObject", "hipGraphReleaseUserObject", "hipGraphDebugDotPrint",
    "hipGraphKernelNodeCopyAttributes", "hipGraphNodeGetEnabled", "hipGraphNodeSetEnabled",
    "hipPointerSetAttribute", "hipGraphAddMemAllocNode", "hipGraphAddMemFreeNode",
    "hipGraphMemAllocNodeGetParams", "hipGraphMemFreeNodeGetParams", "hipModuleLaunchCooperativeKernel",
    "hipModuleLaunchCooperativeKernelMultiDevice", "hipArray3DGetDescriptor", "hipArrayGetDescriptor",
    "hipArrayGetInfo", "hipStreamGetDevice", "hipExternalMemoryGetMappedMipmappedArray",
    "hipChooseDeviceR0600", "hipDrvGraphAddMemcpyNode", "hipDrvGraphAddMemsetNode",
    "hipDrvGraphMemcpyNodeGetParams", "hipDrvGraphMemcpyNodeSetParams", "hipGetDevicePropertiesR0600",
    "hipGraphAddExternalSemaphoresSignalNode", "hipGraphAddExternalSemaphoresWaitNode",
    "hipGraphExecExternalSemaphoresSignalNodeSetParams", "hipGraphExecExternalSemaphoresWaitNodeSetParams",
    "hipGraphExternalSemaphoresSignalNodeGetParams", "hipGraphExternalSemaphoresSignalNodeSetParams",
    "hipGraphExternalSemaphoresWaitNodeGetParams", "hipGraphExternalSemaphoresWaitNodeSetParams",
    "hipExtGetLastError", "hipGraphAddNode", "hipGetProcAddress", "hipGraphExecGetFlags",
    "hipGraphExecNodeSetParams", "hipGraphInstantiateWithParams", "hipGraphNodeSetParams",
    "hipDrvGraphAddMemFreeNode", "hipDrvGraphExecMemcpyNodeSetParams", "hipDrvGraphExecMemsetNodeSetParams",
    "hipTexRefGetArray", "hipTexRefGetBorderColor", "hipStreamBeginCaptureToGraph", "hipGetFuncBySymbol",
    "RESERVED_393", "RESERVED_394", "RESERVED_395", "RESERVED_396", "RESERVED_397", "RESERVED_398",
    "RESERVED_399", "hipMemcpy2DArrayToArray", "hipMemcpyAtoA", "hipMemcpyAtoD", "hipMemcpyAtoHAsync",
    "hipMemcpyDtoA", "hipMemcpyHtoAAsync", "hipSetValidDevices", "RESERVED_407", "hipStreamBatchMemOp",
    "hipGraphAddBatchMemOpNode", "hipGraphBatchMemOpNodeGetParams", "hipGraphBatchMemOpNodeSetParams",
    "hipGraphExecBatchMemOpNodeSetParams", "hipEventRecordWithFlags", "hipLinkAddData", "hipLinkAddFile",
    "hipLinkComplete", "hipLinkCreate", "hipLinkDestroy", "hipLaunchKernelExC", "hipDrvLaunchKernelEx",
    "hipModuleGetFunctionCount", "hipMemsetD2D16", "hipMemsetD2D16Async", "hipMemsetD2D32",
    "hipMemsetD2D32Async", "hipMemsetD2D8", "hipMemsetD2D8Async", "hipStreamGetAttribute",
    "hipStreamSetAttribute", "hipModuleLoadFatBinary", "hipMemcpy3DBatchAsync", "hipMemcpy3DPeer",
    "hipMemcpy3DPeerAsync", "hipMemcpyBatchAsync", "hipGetDriverEntryPoint", "hipMemPrefetchAsync_v2",
    "hipMemAdvise_v2", "hipStreamGetId", "hipLibraryLoadData", "hipLibraryLoadFromFile", "hipLibraryUnload",
    "hipLibraryGetKernel", "hipLibraryGetKernelCount", "hipMemGetHandleForAddressRange",
    "hipStreamCopyAttributes", "hipKernelGetLibrary", "hipLibraryEnumerateKernels", "hipKernelGetName",
    "hipOccupancyAvailableDynamicSMemPerBlock", "hipKernelGetParamInfo", "hipExtDisableLogging",
    "hipExtEnableLogging", "hipExtSetLoggingParams", "hipMemSetMemPool", "hipMemGetMemPool",
    "hipMipmappedArrayGetMemoryRequirements", "hipKernelGetAttribute", "hipKernelSetAttribute",
    "hipKernelGetFunction", "hipMemPrefetchBatchAsync", "hipOccupancyMaxActiveClusters",
    "hipOccupancyMaxPotentialClusterSize", "hipGreenCtxCreate", "hipExecutionCtxDestroy",
    "hipExecutionCtxStreamCreate", "hipDeviceGetDevResource", "hipDevSmResourceSplitByCount",
    "hipDevSmResourceSplit", "hipDevResourceGenerateDesc", "hipDeviceGetExecutionCtx",
    "hipExecutionCtxGetDevResource", "hipExecutionCtxGetDevice", "hipExecutionCtxGetId",
    "hipStreamGetDevResource", "hipExecutionCtxRecordEvent", "hipExecutionCtxSynchronize",
    "hipExecutionCtxWaitEvent", "hipLibraryGetGlobal", "hipLibraryGetManaged", "hipMemDiscardBatchAsync",
    "hipDrvMemDiscardBatchAsync", "hipMemDiscardAndPrefetchBatchAsync",
    "hipDrvMemDiscardAndPrefetchBatchAsync", "hipMemGetDefaultMemPool", "hipDeviceGetLuid", "hipInitDevice",
    "hipModuleEnumerateFunctions", "hipDeviceFlushGPUDirectRDMAWrites", "hipLibraryGetModule",
    "hipKernelSetAttributeForDevice",
    };
    return id && id <= std::size(names) && *names[id - 1] ? names[id - 1] : "unknown";
}

static hipError_t launchList(const hipLaunchParams* list, int devices, unsigned flags, unsigned allowed) {
    if (!list || devices <= 0 || (flags & ~allowed)) return record(hipErrorInvalidValue);
    if (devices != 1) return record(hipErrorInvalidDevice);
    return hipSuccess;
}
hipError_t hipLaunchCooperativeKernelMultiDevice(hipLaunchParams* list, int devices, unsigned flags) {
    if (auto rc = launchList(list, devices, flags, hipCooperativeLaunchMultiDeviceNoPreSync |
                                                   hipCooperativeLaunchMultiDeviceNoPostSync)) {
        aurora::clearBdaAccessHint();
        return rc;
    }
    if (list->sharedMem > UINT32_MAX) {
        aurora::clearBdaAccessHint();
        return record(hipErrorInvalidConfiguration);
    }
    return hipLaunchCooperativeKernel(list->func, list->gridDim, list->blockDim, list->args,
                                      unsigned(list->sharedMem), list->stream);
}
hipError_t hipExtLaunchMultiKernelMultiDevice(hipLaunchParams* list, int devices, unsigned flags) {
    if (auto rc = launchList(list, devices, flags, hipCooperativeLaunchMultiDeviceNoPreSync |
                                                   hipCooperativeLaunchMultiDeviceNoPostSync)) {
        aurora::clearBdaAccessHint();
        return rc;
    }
    return hipLaunchKernel(list->func, list->gridDim, list->blockDim, list->args, list->sharedMem, list->stream);
}

// The device imports no external handles. Report bad arguments first so a
// caller can tell a misuse from the missing capability.
static hipError_t external(bool valid) {
    if (auto rc = hipInit(0)) return rc;
    return record(valid ? hipErrorNotSupported : hipErrorInvalidValue);
}
hipError_t hipImportExternalMemory(hipExternalMemory_t* out, const hipExternalMemoryHandleDesc* desc) {
    return external(out && desc && desc->size);
}
// Import always fails, so no handle passed below can be valid.
hipError_t hipExternalMemoryGetMappedBuffer(void**, hipExternalMemory_t, const hipExternalMemoryBufferDesc*) {
    return external(false);
}
hipError_t hipDestroyExternalMemory(hipExternalMemory_t) { return external(false); }
hipError_t hipImportExternalSemaphore(hipExternalSemaphore_t* out, const hipExternalSemaphoreHandleDesc* desc) {
    return external(out && desc);
}
hipError_t hipDestroyExternalSemaphore(hipExternalSemaphore_t) { return external(false); }
hipError_t hipSignalExternalSemaphoresAsync(const hipExternalSemaphore_t*, const hipExternalSemaphoreSignalParams*,
                                            unsigned, hipStream_t) { return external(false); }
hipError_t hipWaitExternalSemaphoresAsync(const hipExternalSemaphore_t*, const hipExternalSemaphoreWaitParams*,
                                          unsigned, hipStream_t) { return external(false); }

// Coherent managed storage is already visible to every stream. Validate the
// request and forward the stream's dependencies as any other operation does.
hipError_t hipStreamAttachMemAsync(hipStream_t stream, void* ptr, size_t length, unsigned flags) {
    if (!ptr || (flags != hipMemAttachGlobal && flags != hipMemAttachHost && flags != hipMemAttachSingle))
        return record(hipErrorInvalidValue);
    return locked([&](Runtime& r) {
        if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
        if (auto rc = r.checkUncaptured(stream)) return rc;
        auto span = r.find(ptr);
        if (!span.alloc || span.alloc->type != hipMemoryTypeManaged || (length && length != span.alloc->size))
            return hipErrorInvalidValue;
        if (flags == hipMemAttachSingle && r.legacy(stream)) return hipErrorInvalidValue;
        r.depend(stream, r.tail(stream));
        return hipSuccess;
    });
}

// Per-thread default stream variants. Only a null handle is remapped. An
// explicit hipStreamLegacy keeps its meaning.
static hipStream_t spt(hipStream_t stream) { return stream ? stream : hipStreamPerThread; }
static hipError_t finish(hipError_t rc) { return rc ? rc : hipStreamSynchronize(hipStreamPerThread); }

hipError_t hipMemcpyToSymbol_spt(const void* symbol, const void* src, size_t n, size_t offset, hipMemcpyKind kind) {
    return finish(hipMemcpyToSymbolAsync(symbol, src, n, offset, kind, hipStreamPerThread));
}
hipError_t hipMemcpyFromSymbol_spt(void* dst, const void* symbol, size_t n, size_t offset, hipMemcpyKind kind) {
    return finish(hipMemcpyFromSymbolAsync(dst, symbol, n, offset, kind, hipStreamPerThread));
}
hipError_t hipMemcpyToSymbolAsync_spt(const void* symbol, const void* src, size_t n, size_t offset,
                                      hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpyToSymbolAsync(symbol, src, n, offset, kind, spt(stream));
}
hipError_t hipMemcpyFromSymbolAsync_spt(void* dst, const void* symbol, size_t n, size_t offset,
                                        hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpyFromSymbolAsync(dst, symbol, n, offset, kind, spt(stream));
}
hipError_t hipMemcpy2D_spt(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                           size_t height, hipMemcpyKind kind) {
    return finish(hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, hipStreamPerThread));
}
hipError_t hipMemcpy3D_spt(const hipMemcpy3DParms* p) { return finish(hipMemcpy3DAsync(p, hipStreamPerThread)); }
hipError_t hipMemset_spt(void* dst, int value, size_t n) {
    return finish(hipMemsetAsync(dst, value, n, hipStreamPerThread));
}
hipError_t hipMemsetAsync_spt(void* dst, int value, size_t n, hipStream_t stream) {
    return hipMemsetAsync(dst, value, n, spt(stream));
}
hipError_t hipMemset2D_spt(void* dst, size_t pitch, int value, size_t width, size_t height) {
    return finish(hipMemset2DAsync(dst, pitch, value, width, height, hipStreamPerThread));
}
hipError_t hipMemset2DAsync_spt(void* dst, size_t pitch, int value, size_t width, size_t height,
                                hipStream_t stream) {
    return hipMemset2DAsync(dst, pitch, value, width, height, spt(stream));
}
hipError_t hipMemset3D_spt(hipPitchedPtr dst, int value, hipExtent extent) {
    return finish(hipMemset3DAsync(dst, value, extent, hipStreamPerThread));
}
hipError_t hipMemset3DAsync_spt(hipPitchedPtr dst, int value, hipExtent extent, hipStream_t stream) {
    return hipMemset3DAsync(dst, value, extent, spt(stream));
}
hipError_t hipMemcpyAsync_spt(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, n, kind, spt(stream));
}
hipError_t hipMemcpy2DAsync_spt(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                size_t height, hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, spt(stream));
}
hipError_t hipMemcpy3DAsync_spt(const hipMemcpy3DParms* p, hipStream_t stream) {
    return hipMemcpy3DAsync(p, spt(stream));
}
hipError_t hipMemcpy2DFromArray_spt(void* dst, size_t dpitch, hipArray_const_t src, size_t x, size_t y,
                                    size_t width, size_t height, hipMemcpyKind kind) {
    return finish(hipMemcpy2DFromArrayAsync(dst, dpitch, src, x, y, width, height, kind, hipStreamPerThread));
}
hipError_t hipMemcpy2DFromArrayAsync_spt(void* dst, size_t dpitch, hipArray_const_t src, size_t x, size_t y,
                                         size_t width, size_t height, hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpy2DFromArrayAsync(dst, dpitch, src, x, y, width, height, kind, spt(stream));
}
hipError_t hipMemcpy2DToArray_spt(hipArray_t dst, size_t x, size_t y, const void* src, size_t spitch,
                                  size_t width, size_t height, hipMemcpyKind kind) {
    return finish(hipMemcpy2DToArrayAsync(dst, x, y, src, spitch, width, height, kind, hipStreamPerThread));
}
hipError_t hipMemcpy2DToArrayAsync_spt(hipArray_t dst, size_t x, size_t y, const void* src, size_t spitch,
                                       size_t width, size_t height, hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpy2DToArrayAsync(dst, x, y, src, spitch, width, height, kind, spt(stream));
}
hipError_t hipMemcpyFromArray_spt(void* dst, hipArray_const_t src, size_t x, size_t y, size_t n,
                                  hipMemcpyKind kind) {
    if (auto rc = hipStreamSynchronize(hipStreamPerThread)) return rc;
    return hipMemcpyFromArray(dst, src, x, y, n, kind);
}
hipError_t hipStreamQuery_spt(hipStream_t stream) { return hipStreamQuery(spt(stream)); }
hipError_t hipStreamSynchronize_spt(hipStream_t stream) { return hipStreamSynchronize(spt(stream)); }
hipError_t hipStreamGetPriority_spt(hipStream_t stream, int* priority) {
    return hipStreamGetPriority(spt(stream), priority);
}
hipError_t hipStreamGetFlags_spt(hipStream_t stream, unsigned* flags) { return hipStreamGetFlags(spt(stream), flags); }
hipError_t hipStreamWaitEvent_spt(hipStream_t stream, hipEvent_t event, unsigned flags) {
    return hipStreamWaitEvent(spt(stream), event, flags);
}
hipError_t hipStreamAddCallback_spt(hipStream_t stream, hipStreamCallback_t callback, void* data, unsigned flags) {
    return hipStreamAddCallback(spt(stream), callback, data, flags);
}
hipError_t hipEventRecord_spt(hipEvent_t event, hipStream_t stream) { return hipEventRecord(event, spt(stream)); }
hipError_t hipLaunchCooperativeKernel_spt(const void* fn, dim3 grid, dim3 block, void** args, uint32_t shared,
                                          hipStream_t stream) {
    return hipLaunchCooperativeKernel(fn, grid, block, args, shared, spt(stream));
}
hipError_t hipLaunchKernel_spt(const void* fn, dim3 grid, dim3 block, void** args, size_t shared,
                               hipStream_t stream) {
    return hipLaunchKernel(fn, grid, block, args, shared, spt(stream));
}
hipError_t hipGraphLaunch_spt(hipGraphExec_t exec, hipStream_t stream) { return hipGraphLaunch(exec, spt(stream)); }
hipError_t hipStreamBeginCapture_spt(hipStream_t stream, hipStreamCaptureMode mode) {
    return hipStreamBeginCapture(spt(stream), mode);
}
hipError_t hipStreamEndCapture_spt(hipStream_t stream, hipGraph_t* graph) {
    return hipStreamEndCapture(spt(stream), graph);
}
hipError_t hipStreamIsCapturing_spt(hipStream_t stream, hipStreamCaptureStatus* status) {
    return hipStreamIsCapturing(spt(stream), status);
}
hipError_t hipStreamGetCaptureInfo_spt(hipStream_t stream, hipStreamCaptureStatus* status, unsigned long long* id) {
    return hipStreamGetCaptureInfo(spt(stream), status, id);
}
hipError_t hipStreamGetCaptureInfo_v2_spt(hipStream_t stream, hipStreamCaptureStatus* status,
        unsigned long long* id, hipGraph_t* graph, const hipGraphNode_t** dependencies, size_t* count) {
    return hipStreamGetCaptureInfo_v2(spt(stream), status, id, graph, dependencies, count);
}
hipError_t hipLaunchHostFunc_spt(hipStream_t stream, hipHostFn_t fn, void* data) {
    return hipLaunchHostFunc(spt(stream), fn, data);
}

// Older clients provide only the prefix that existed at compile time.
#undef hipGetDeviceProperties
static hipError_t legacyProperties(void* out, int device, size_t bytes) {
    if (!out) return record(hipErrorInvalidValue);
    hipDeviceProp_t current{};
    if (auto rc = auroraHipGetDevicePropertiesV4(&current, device)) return rc;
    std::memcpy(out, &current, bytes);
    return hipSuccess;
}
extern "C" hipError_t hipGetDeviceProperties(void* out, int device) {
    return legacyProperties(out, device, offsetof(hipDeviceProp_t, uuid));
}
extern "C" hipError_t auroraHipGetDevicePropertiesV2(void* out, int device) {
    return legacyProperties(out, device, offsetof(hipDeviceProp_t, memoryPoolsSupported));
}
extern "C" hipError_t auroraHipGetDevicePropertiesV3(void* out, int device) {
    return legacyProperties(out, device, offsetof(hipDeviceProp_t, coopMatMask));
}

namespace aurora {

hipError_t recordExternalError(hipError_t error) { return record(error); }

hipError_t withExternalRuntime(hipError_t (*fn)(ExternalRuntimeView&, void*), void* arg) {
    return locked([&](Runtime& r) {
        ExternalRuntimeView view{};
        view.instance = r.instance;
        view.physical = r.physical;
        view.device = r.device;
        view.queue = r.queue;
        view.family = r.family;
        view.memory = &r.memory;
        view.hasBda = r.hasBda;
        view.dmaBufImportable = r.dmaBufImportable;
        view.dmaBufExportable = r.dmaBufExportable;
        view.dmaBufDedicatedOnly = r.dmaBufDedicatedOnly;
        view.getAddress = r.getAddress;
        view.caps = r.externalCaps;
        view.owner = &r;
        return fn(view, arg);
    });
}

hipError_t registerExternalBuffer(ExternalRuntimeView& view, const ExternalBufferInfo& info,
                                  void** outDevPtr) {
    auto& r = *static_cast<Runtime*>(view.owner);
    if (!outDevPtr || !info.buffer || !info.memory || !info.size)
        return hipErrorInvalidValue;
    uintptr_t key = 0;
    // Prefer the native BDA GPU address so BDA kernels can dereference the
    // returned pointer directly. If the same underlying GEM BO is already
    // registered (e.g. re-importing a self-exported DMA-BUF or creating a
    // second read-only alias on drivers that deduplicate imported BO VAs),
    // fall back to a non-overlapping host mapping or synthetic handle key so
    // each imported handle keeps its own readOnly flag and lifetime.
    if (view.hasBda && info.deviceAddress &&
        !r.overlaps(static_cast<uintptr_t>(info.deviceAddress), info.size)) {
        key = static_cast<uintptr_t>(info.deviceAddress);
    } else if (info.data && !r.overlaps(reinterpret_cast<uintptr_t>(info.data), info.size)) {
        key = reinterpret_cast<uintptr_t>(info.data);
    } else {
        if (info.size > UINT64_MAX - 0xFFFFull)
            return hipErrorOutOfMemory;
        const uint64_t stride = (static_cast<uint64_t>(info.size) + 0xFFFFull) & ~uint64_t(0xFFFFull);
        uint64_t candidate = r.nextSyntheticKey;
        for (size_t attempt = 0; attempt < 1024; ++attempt) {
            if (candidate > UINT64_MAX - stride)
                return hipErrorOutOfMemory;
            if (!r.overlaps(static_cast<uintptr_t>(candidate), info.size)) {
                key = static_cast<uintptr_t>(candidate);
                r.nextSyntheticKey = candidate + stride;
                break;
            }
            candidate += stride;
        }
        if (!key)
            return hipErrorOutOfMemory;
    }
    auto a = std::make_unique<Allocation>(r.device);
    a->buffer = info.buffer;
    a->memory = info.memory;
    a->deviceAddress = info.deviceAddress;
    a->data = info.data;
    a->size = info.size;
    a->heap = info.heap;
    a->reserved = info.reserved;
    a->type = info.hostMemory ? hipMemoryTypeHost : hipMemoryTypeDevice;
    a->readOnly = info.readOnly;
    a->unmapOnDestroy = info.unmapOnDestroy;
    a->externalOwned = true;
    a->isExternalHost = info.hostMemory;
    a->isDmaBuf = info.dmaBuf;
    a->key = key;
    a->id = ++r.nextAllocation;
    r.allocations.try_emplace(key, std::move(a));
    r.resetAddresses.erase(key);
    *outDevPtr = reinterpret_cast<void*>(key);
    return hipSuccess;
}

hipError_t lookupExternalBuffer(ExternalRuntimeView& view, const void* devPtr,
                                ExternalBufferInfo& outInfo, bool exactBase) {
    auto& r = *static_cast<Runtime*>(view.owner);
    if (!devPtr) return hipErrorInvalidDevicePointer;
    const auto span = r.find(devPtr);
    if (!span.alloc || (exactBase && span.offset != 0))
        return hipErrorInvalidDevicePointer;
    const auto& a = *span.alloc;
    outInfo = {};
    outInfo.buffer = a.buffer;
    outInfo.memory = a.memory;
    outInfo.deviceAddress = a.deviceAddress;
    outInfo.data = a.data;
    outInfo.size = a.size;
    outInfo.heap = a.heap;
    outInfo.reserved = a.reserved;
    outInfo.readOnly = a.readOnly;
    outInfo.unmapOnDestroy = a.unmapOnDestroy;
    outInfo.hostMemory = a.isExternalHost;
    outInfo.dmaBuf = a.isDmaBuf;
    outInfo.externalOwned = a.externalOwned;
    return hipSuccess;
}

hipError_t freeExternalBufferLocked(ExternalRuntimeView& view, void* devPtr,
                                    bool isHostMemory, bool quarantine) {
    auto& r = *static_cast<Runtime*>(view.owner);
    if (!devPtr) return hipSuccess;
    auto it = r.allocations.find(reinterpret_cast<uintptr_t>(devPtr));
    if (it == r.allocations.end())
        return hipErrorInvalidDevicePointer;
    auto& a = *it->second;
    if (!a.externalOwned || a.isExternalHost != isHostMemory)
        return hipErrorInvalidDevicePointer;
    if (!quarantine) {
        if (auto rc = aurora::synchronize(r.device)) {
            if (aurora::isDeviceFaulted()) {
                a.quarantined = true;
                r.allocations.erase(it);
                return hipSuccess;
            }
            return rc;
        }
    } else {
        a.quarantined = true;
    }
    r.allocations.erase(it);
    return hipSuccess;
}

hipError_t validateExternalStream(ExternalRuntimeView& view, hipStream_t stream) {
    auto& r = *static_cast<Runtime*>(view.owner);
    if (!r.valid(stream)) return hipErrorInvalidResourceHandle;
    return r.checkUncaptured(stream);
}

void markExternalStream(ExternalRuntimeView& view, hipStream_t stream) {
    auto& r = *static_cast<Runtime*>(view.owner);
    r.mark(stream);
}

} // namespace aurora
