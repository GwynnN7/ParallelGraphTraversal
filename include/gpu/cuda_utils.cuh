#pragma once

#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>

namespace bfs {
namespace gpu {

#ifdef BFS_GPU_IS_HIP
constexpr uint64_t FULL_WARP_MASK = 0xffffffffull;
#else
constexpr unsigned FULL_WARP_MASK = 0xffffffffu;
#endif

constexpr uint32_t WARP_SIZE = 32;
constexpr uint32_t SMEM_SIZE = 1024;

// Warp-aggregated atomic increment using coalesced groups
__device__ __forceinline__ uint32_t atomic_inc_warp(uint32_t* counter) {
    cooperative_groups::coalesced_group g = cooperative_groups::coalesced_threads();
    uint32_t base = 0;
    // Only rank 0 of the active coalesced group performs a single atomicAdd by the group size
    if (g.thread_rank() == 0) {
        base = atomicAdd(counter, g.size());
    }
    // Broadcast the base offset from rank 0 to all threads in the group via warp shuffle
    base = g.shfl(base, 0);
    // Assign each active thread its own contiguous slot
    return base + g.thread_rank();
}

// Helper to catch and print any cuda error during execution
inline void check_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "GPU error at " << file << ":" << line << " in '" << expr << "': " << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

} // namespace gpu
} // namespace bfs

#define CUDA_CHECK(expr) ::bfs::gpu::check_cuda_error((expr), #expr, __FILE__, __LINE__)
