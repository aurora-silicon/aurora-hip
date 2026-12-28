// SPDX-License-Identifier: MIT
#pragma once

#include <hip/device_functions.h>
#include <hip/hip_runtime_api.h>

#if defined(__HIP_DEVICE_COMPILE__) || (defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__))
#define AURORA_CG __attribute__((device, always_inline)) inline
#else
#define AURORA_CG inline
#endif

namespace cooperative_groups {
namespace detail {
using mask = unsigned long long;

#ifdef __HIP_DEVICE_COMPILE__
AURORA_CG dim3 tid() { return dim3(threadIdx.x, threadIdx.y, threadIdx.z); }
AURORA_CG dim3 bid() { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
AURORA_CG dim3 block() { return dim3(blockDim.x, blockDim.y, blockDim.z); }
AURORA_CG dim3 grid() { return dim3(gridDim.x, gridDim.y, gridDim.z); }
AURORA_CG unsigned width() { return warpSize; }
AURORA_CG mask vote(bool pred) { return __ballot(pred); }
AURORA_CG void barrier() { __syncthreads(); }
AURORA_CG void fence() { __threadfence(); }
AURORA_CG void wave_fence() {
    // Aurora currently has no subgroup execution barrier. Order memory on
    // lockstep waves without requiring inactive threads to reach a block barrier.
    __threadfence_block();
}
#else
// Standalone C++ and the translated host pass have no HIP execution context.
// Model a single participant without introducing global threadIdx etc.
AURORA_CG dim3 tid() { return dim3(0, 0, 0); }
AURORA_CG dim3 bid() { return dim3(0, 0, 0); }
AURORA_CG dim3 block() { return dim3(); }
AURORA_CG dim3 grid() { return dim3(); }
AURORA_CG unsigned width() { return 1; }
AURORA_CG mask vote(bool pred) { return pred; }
AURORA_CG void barrier() {}
AURORA_CG void fence() {}
AURORA_CG void wave_fence() {}
#endif

AURORA_CG unsigned volume(dim3 d) { return d.x * d.y * d.z; }
AURORA_CG unsigned linear(dim3 i, dim3 d) { return i.x + d.x * (i.y + d.y * i.z); }
AURORA_CG unsigned local() { return linear(tid(), block()); }
AURORA_CG unsigned lane() { return local() % width(); }
AURORA_CG mask low(unsigned n) { return n >= 64 ? ~0ull : (1ull << n) - 1; }
// The SPIR-V backend lowers bit counts and scans on 32-bit words.
AURORA_CG unsigned count(mask m) {
    return __builtin_popcount(unsigned(m)) + __builtin_popcount(unsigned(m >> 32));
}
AURORA_CG unsigned first(mask m) {
    if (unsigned(m))
        return __builtin_ctz(unsigned(m));
    return m ? 32 + __builtin_ctz(unsigned(m >> 32)) : 64;
}
AURORA_CG unsigned nth(mask m, unsigned rank) {
    while (rank--)
        m &= m - 1;
    return first(m);
}
// A coalesced ballot uses group ranks as bit positions, including when
// the physical lanes are sparse.
AURORA_CG mask compact(mask members, mask bits) {
    mask result = 0;
    for (mask bit = 1; members; members &= members - 1, bit <<= 1)
        if (bits & (members & -members))
            result |= bit;
    return result;
}
AURORA_CG constexpr bool valid_size(unsigned n) { return n && n <= 64 && !(n & (n - 1)); }

enum class scope { wave, block, grid };
} // namespace detail

class thread_group {
    unsigned size_, rank_;
    detail::scope scope_;

  protected:
    AURORA_CG thread_group(unsigned size, unsigned rank, detail::scope scope)
        : size_(size), rank_(rank), scope_(scope) {}
    friend AURORA_CG thread_group tiled_partition(const thread_group&, unsigned);
    friend AURORA_CG thread_group this_thread();

  public:
    AURORA_CG unsigned size() const { return size_; }
    AURORA_CG unsigned num_threads() const { return size_; }
    AURORA_CG unsigned thread_rank() const { return rank_; }
    AURORA_CG unsigned block_rank() const { return detail::linear(detail::bid(), detail::grid()); }
    AURORA_CG bool is_valid() const {
        return size_ && (scope_ != detail::scope::grid || detail::volume(detail::grid()) == 1);
    }
    AURORA_CG void sync() const {
        // A Vulkan dispatch has no cross-workgroup rendezvous. A grid with
        // multiple blocks is invalid for synchronization and can only fence.
        if (scope_ == detail::scope::grid && !is_valid())
            detail::fence();
        else if (scope_ == detail::scope::wave)
            detail::wave_fence();
        else
            detail::barrier();
    }
    struct arrival_token {};
    AURORA_CG arrival_token barrier_arrive() const {
        sync(); // Implement split barriers eagerly.
        return {};
    }
    AURORA_CG void barrier_wait(arrival_token&&) const {}
};

AURORA_CG thread_group this_thread() { return thread_group(1, 0, detail::scope::wave); }

class thread_block : public thread_group {
    friend AURORA_CG thread_block this_thread_block();
    AURORA_CG thread_block() : thread_group(size(), thread_rank(), detail::scope::block) {}

  public:
    static AURORA_CG dim3 group_index() { return detail::bid(); }
    static AURORA_CG dim3 thread_index() { return detail::tid(); }
    static AURORA_CG dim3 group_dim() { return detail::block(); }
    static AURORA_CG dim3 dim_threads() { return group_dim(); }
    static AURORA_CG unsigned size() { return detail::volume(group_dim()); }
    static AURORA_CG unsigned num_threads() { return size(); }
    static AURORA_CG unsigned thread_rank() { return detail::local(); }
    static AURORA_CG unsigned block_rank() { return detail::linear(group_index(), detail::grid()); }
    static AURORA_CG bool is_valid() { return true; }
    static AURORA_CG void sync() { detail::barrier(); }
};
AURORA_CG thread_block this_thread_block() { return thread_block(); }

class grid_group : public thread_group {
    friend AURORA_CG grid_group this_grid();
    friend class multi_grid_group;
    AURORA_CG grid_group()
        : thread_group(num_blocks() * thread_block::size(),
                       thread_block::block_rank() * thread_block::size() + detail::local(),
                       detail::scope::grid) {}

  public:
    static AURORA_CG dim3 group_dim() { return detail::grid(); }
    static AURORA_CG dim3 dim_blocks() { return group_dim(); }
    static AURORA_CG dim3 block_dim() { return detail::block(); }
    static AURORA_CG dim3 block_index() { return detail::bid(); }
    static AURORA_CG dim3 thread_index() { return detail::tid(); }
    static AURORA_CG unsigned num_blocks() { return detail::volume(group_dim()); }
};
AURORA_CG grid_group this_grid() { return grid_group(); }

// Aurora executes one grid on one device per dispatch.
class multi_grid_group : public grid_group {
    friend AURORA_CG multi_grid_group this_multi_grid();
    AURORA_CG multi_grid_group() = default;

  public:
    AURORA_CG unsigned grid_rank() const { return 0; }
    AURORA_CG unsigned num_grids() const { return 1; }
};
AURORA_CG multi_grid_group this_multi_grid() { return multi_grid_group(); }

AURORA_CG thread_group tiled_partition(const thread_group& parent, unsigned n) {
    if (!detail::valid_size(n))
        return thread_group(0, 0, detail::scope::wave);
    unsigned rank = parent.thread_rank() % n;
    unsigned remaining = parent.size() - parent.thread_rank() + rank;
    return thread_group(remaining < n ? remaining : n, rank,
                        n <= detail::width() ? detail::scope::wave : detail::scope::block);
}
AURORA_CG thread_group tiled_partition(const thread_block& parent, unsigned n) {
    return tiled_partition(static_cast<const thread_group&>(parent), n);
}

namespace detail {
// Tile sizes above the hardware wave width require the whole block to
// participate. Use two barriers so a subsequent exchange can reuse the LDS.
AURORA_CG unsigned exchange(unsigned word, unsigned src, bool cross_wave) {
#ifdef __HIP_DEVICE_COMPILE__
    if (cross_wave) {
        __shared__ unsigned scratch[1024];
        scratch[local()] = word;
        barrier();
        unsigned result = scratch[src];
        barrier();
        return result;
    }
    return __shfl(word, src, warpSize);
#else
    (void)src;
    (void)cross_wave;
    return word;
#endif
}

template <class Group> class collectives : public thread_group {
    unsigned meta_rank_, meta_size_;
    AURORA_CG const Group& group() const { return static_cast<const Group&>(*this); }

  protected:
    AURORA_CG collectives(unsigned n, unsigned rank, unsigned meta_rank, unsigned meta_size)
        : thread_group(n, rank, n > width() ? scope::block : scope::wave), meta_rank_(meta_rank),
          meta_size_(meta_size) {}

  public:
    AURORA_CG unsigned meta_group_rank() const { return meta_rank_; }
    AURORA_CG unsigned meta_group_size() const { return meta_size_; }
    template <class T> AURORA_CG T shfl(T value, int src) const {
        static_assert(__is_trivially_copyable(T), "shuffle requires a trivially copyable value");
        unsigned index = group().source(unsigned(src) % size());
        struct words {
            unsigned data[(sizeof(T) + 3) / 4];
        };
        words bits{};
        __builtin_memcpy(&bits, &value, sizeof(T));
        for (unsigned& word : bits.data)
            word = exchange(word, index, group().cross_wave());
        __builtin_memcpy(&value, &bits, sizeof(T));
        return value;
    }
    template <class T> AURORA_CG T shfl_down(T value, unsigned delta) const {
        unsigned r = thread_rank();
        return shfl(value, delta < size() - r ? r + delta : r);
    }
    template <class T> AURORA_CG T shfl_up(T value, unsigned delta) const {
        unsigned r = thread_rank();
        return shfl(value, delta <= r ? r - delta : r);
    }
    template <class T> AURORA_CG T shfl_xor(T value, int delta) const {
        unsigned r = thread_rank() ^ delta;
        return shfl(value, r < size() ? r : thread_rank());
    }
    AURORA_CG int any(int pred) const { return group().ballot(pred) != 0; }
    AURORA_CG int all(int pred) const { return group().ballot(pred) == low(size()); }
    template <class T> AURORA_CG mask match_any(T value) const {
        mask result = 0;
        for (unsigned i = 0; i < size(); ++i)
            if (shfl(value, i) == value)
                result |= 1ull << i;
        return result;
    }
    template <class T> AURORA_CG mask match_all(T value, int& pred) const {
        pred = all(shfl(value, 0) == value);
        return pred ? low(size()) : 0;
    }
};
} // namespace detail

template <unsigned TileSize, class ParentT = void>
class thread_block_tile : public detail::collectives<thread_block_tile<TileSize, ParentT>> {
    static_assert(detail::valid_size(TileSize), "expected a power of two through 64");
    using base = detail::collectives<thread_block_tile<TileSize, ParentT>>;
    friend base;
    AURORA_CG bool cross_wave() const { return TileSize > detail::width(); }
    AURORA_CG unsigned source(unsigned rank) const {
        return detail::local() - this->thread_rank() + rank;
    }

  public:
    explicit AURORA_CG thread_block_tile(const thread_group& parent)
        : base(TileSize, parent.thread_rank() % TileSize, parent.thread_rank() / TileSize,
               (parent.size() + TileSize - 1) / TileSize) {}
    template <class P>
    AURORA_CG thread_block_tile(const thread_block_tile<TileSize, P>& other)
        : base(TileSize, other.thread_rank(), other.meta_group_rank(), other.meta_group_size()) {}
    static AURORA_CG constexpr unsigned size() { return TileSize; }
    static AURORA_CG constexpr unsigned num_threads() { return TileSize; }
    AURORA_CG detail::mask ballot(int pred) const {
#ifdef __HIP_DEVICE_COMPILE__
        if (cross_wave()) {
            // Use one workgroup exchange for all predicates in the tile.
            __shared__ unsigned predicates[1024];
            predicates[detail::local()] = pred != 0;
            detail::barrier();
            detail::mask bits = 0;
            for (unsigned i = 0; i < TileSize; ++i)
                bits |= detail::mask(predicates[source(i)]) << i;
            detail::barrier();
            return bits;
        }
#endif
        return (detail::vote(pred) >> (detail::lane() - this->thread_rank())) &
               detail::low(TileSize);
    }
};
template <unsigned N>
AURORA_CG thread_block_tile<N, thread_block> tiled_partition(const thread_block& parent) {
    return thread_block_tile<N, thread_block>(parent);
}
template <unsigned N, unsigned M, class P>
AURORA_CG thread_block_tile<N, thread_block_tile<M, P>>
tiled_partition(const thread_block_tile<M, P>& parent) {
    static_assert(N <= M, "a sub-tile cannot exceed its parent");
    return thread_block_tile<N, thread_block_tile<M, P>>(static_cast<const thread_group&>(parent));
}

class coalesced_group : public detail::collectives<coalesced_group> {
    using base = detail::collectives<coalesced_group>;
    friend base;
    detail::mask members_;
    AURORA_CG bool cross_wave() const { return false; }
    AURORA_CG unsigned source(unsigned rank) const { return detail::nth(members_, rank); }

  public:
    explicit AURORA_CG coalesced_group(detail::mask members, unsigned rank = 0, unsigned groups = 1)
        : base(detail::count(members), detail::count(members & detail::low(detail::lane())), rank,
               groups),
          members_(members) {}
    AURORA_CG detail::mask ballot(int pred) const {
        return detail::compact(members_, detail::vote(pred));
    }
    AURORA_CG detail::mask members() const { return members_; }
};
AURORA_CG coalesced_group coalesced_threads() { return coalesced_group(detail::vote(true)); }
AURORA_CG coalesced_group tiled_partition(const coalesced_group& parent, unsigned n) {
    if (!detail::valid_size(n))
        return coalesced_group(0, 0, 0);
    unsigned tile = parent.thread_rank() / n;
    auto members = parent.members();
    for (unsigned i = 0; i < tile * n; ++i)
        members &= members - 1;
    auto tail = members;
    for (unsigned i = 0; i < n; ++i)
        tail &= tail - 1;
    return coalesced_group(members ^ tail, tile, (parent.size() + n - 1) / n);
}

namespace detail {
AURORA_CG mask members(const coalesced_group& g) { return g.members(); }
template <unsigned N, class P> AURORA_CG mask members(const thread_block_tile<N, P>& g) {
    // A coalesced group is confined to one hardware wave.
    if (N > width())
        return 0;
    return (low(N) << (lane() - g.thread_rank())) & vote(true);
}
} // namespace detail

template <class Group> AURORA_CG coalesced_group binary_partition(const Group& parent, bool pred) {
    auto members = detail::members(parent);
    auto yes = detail::vote(pred) & members;
    auto no = members ^ yes;
    return coalesced_group(pred ? yes : no, pred && no, 1 + bool(yes && no));
}
template <class Group, class Label>
AURORA_CG coalesced_group labeled_partition(const Group& parent, Label label) {
    auto members = detail::members(parent);
    if (!members)
        return coalesced_group(0, 0, 0);
    auto matches = parent.match_any(label);
    unsigned leader = detail::first(matches);
    auto leaders = parent.ballot(parent.thread_rank() == leader);
    detail::mask selected = 0;
    for (unsigned i = 0; members; ++i, members &= members - 1)
        if ((matches >> i) & 1)
            selected |= members & -members;
    return coalesced_group(selected, detail::count(leaders & detail::low(leader)),
                           detail::count(leaders));
}

// HIP reduction functors are also used by host-side reference calculations.
#if defined(__HIP_DEVICE_COMPILE__) || (defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__))
#define AURORA_CG_OP __attribute__((host, device))
#else
#define AURORA_CG_OP
#endif
template <class T> struct plus {
    AURORA_CG_OP T operator()(T a, T b) const { return a + b; }
};
template <class T> struct less {
    AURORA_CG_OP T operator()(T a, T b) const { return b < a ? b : a; }
};
template <class T> struct greater {
    AURORA_CG_OP T operator()(T a, T b) const { return a < b ? b : a; }
};
template <class T> struct bit_and {
    AURORA_CG_OP T operator()(T a, T b) const { return a & b; }
};
template <class T> struct bit_or {
    AURORA_CG_OP T operator()(T a, T b) const { return a | b; }
};
template <class T> struct bit_xor {
    AURORA_CG_OP T operator()(T a, T b) const { return a ^ b; }
};
#undef AURORA_CG_OP

template <class Group, class T, class Op = plus<T>>
AURORA_CG T reduce(const Group& group, T value, Op op = {}) {
    // Iterate participating ranks so a divergent tile never reads an
    // inactive lane. Seeding with the first value also handles custom types
    // whose reduction has no default identity.
    auto active = group.ballot(true);
    T result = group.shfl(value, detail::first(active));
    for (active &= active - 1; active; active &= active - 1)
        result = op(result, group.shfl(value, detail::first(active)));
    return result;
}

template <class Group> AURORA_CG void sync(const Group& g) { g.sync(); }
template <class Group> AURORA_CG unsigned thread_rank(const Group& g) { return g.thread_rank(); }
template <class Group> AURORA_CG unsigned group_size(const Group& g) { return g.size(); }
} // namespace cooperative_groups
#undef AURORA_CG
