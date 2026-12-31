#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bfs {

__global__ void bfs_push_frontier_warp_cg_kernel(const EdgeOffset* row_ptr, const VertexId* col_idx, Distance* distances, const VertexId* current_frontier, const uint32_t current_frontier_size, VertexId* next_frontier, uint32_t* next_frontier_size, const Distance level) {
    // All the 32 threads of a warp are assigned to a node
    VertexId uid = blockIdx.x * (blockDim.x / gpu::WARP_SIZE) + (threadIdx.x / gpu::WARP_SIZE);
    // Relative id of the thread in the node
    uint32_t lane = threadIdx.x % gpu::WARP_SIZE;

    if (uid >= current_frontier_size) {
        return;
    }
    VertexId u = current_frontier[uid];

    EdgeOffset start = row_ptr[u];
    EdgeOffset end = row_ptr[u + 1];
    // Foreach node at distance `level`, update the distance of each unvisited connected node
    // Since the frontier is shared across threads, use atomic operations to check/update the distance and the new frontier size
    // Coalesced access to col_idx (the 32 threads of each warp access positions 0..31 | 32..63 | ...)
    for (EdgeOffset offset = start + lane; offset < end; offset += gpu::WARP_SIZE) {
        VertexId v = col_idx[offset];
        if (distances[v] != UNVISITED) {
            continue;
        }
        // Check and update atomically the distance of the current node
        if (atomicCAS(&distances[v], UNVISITED, level + 1) == UNVISITED) {
            // Update atomically the new size of the frontier
            uint32_t pos = gpu::atomic_inc_warp(next_frontier_size);
            next_frontier[pos] = v;
        }
    }
}

BfsResult bfs_cuda_push_frontier_warp_cg(const Graph& graph, VertexId source, const BfsConfig& cfg) {
    if (source >= graph.num_vertices()) {
        throw std::out_of_range("Invalid source vertex");
    }

    const CSR& out_csr = graph.out();
    const VertexId num_vertices = out_csr.num_vertices;
    const EdgeOffset num_edges = out_csr.num_edges;

    // Create device pointers
    EdgeOffset* d_row_ptr = nullptr;
    VertexId* d_col_idx = nullptr;
    Distance* d_distances = nullptr;

    VertexId* d_curr_frontier = nullptr;
    VertexId* d_next_frontier = nullptr;
    uint32_t* d_next_size = nullptr;

    // Allocate memory on the device
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (num_vertices + 1) * sizeof(EdgeOffset)));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_col_idx, num_edges * sizeof(VertexId)));
    }
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(Distance)));
    CUDA_CHECK(cudaMalloc(&d_curr_frontier, num_vertices * sizeof(VertexId)));
    CUDA_CHECK(cudaMalloc(&d_next_frontier, num_vertices * sizeof(VertexId)));
    CUDA_CHECK(cudaMalloc(&d_next_size, sizeof(uint32_t)));

    // Copy the outgoing CSR adjacency to the device
    CUDA_CHECK(cudaMemcpy(d_row_ptr, out_csr.row_ptr.data(), (num_vertices + 1) * sizeof(EdgeOffset), cudaMemcpyHostToDevice));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_col_idx, out_csr.col_idx.data(), num_edges * sizeof(VertexId), cudaMemcpyHostToDevice));
    }

    static_assert(UNVISITED == static_cast<Distance>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(Distance)));
    Distance initial_distance = 0;
    // Copy the source data into the device memory
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(Distance), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_curr_frontier, &source, sizeof(VertexId), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    const uint32_t warps_per_block = block_size / gpu::WARP_SIZE;
    uint32_t grid_size;
    float elapsed_ms = 0.0f;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    Distance level = 0;
    uint32_t h_curr_size = 1;
    while (h_curr_size > 0) {
        CUDA_CHECK(cudaMemset(d_next_size, 0x00, sizeof(uint32_t)));

        // To make room for all nodes in the frontier, need to take into account the size of the frontier and the warps per block, instead of the number of nodes and the threads per block (block size)
        grid_size = (h_curr_size + warps_per_block - 1) / warps_per_block;

        bfs_push_frontier_warp_cg_kernel<<<grid_size, block_size>>>(d_row_ptr, d_col_idx, d_distances, d_curr_frontier, h_curr_size, d_next_frontier, d_next_size, level);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&h_curr_size, d_next_size, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::swap(d_curr_frontier, d_next_frontier);
        ++level;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    BfsResult result;
    result.elapsed_ms = elapsed_ms;
    result.distances.resize(num_vertices);
    // Copy the distances updated by the threads on the host memory
    CUDA_CHECK(cudaMemcpy(result.distances.data(), d_distances, num_vertices * sizeof(Distance), cudaMemcpyDeviceToHost));
    fill_stats(graph, result);
    CUDA_CHECK(cudaFree(d_row_ptr));
    if (num_edges > 0) {
        CUDA_CHECK(cudaFree(d_col_idx));
    }
    CUDA_CHECK(cudaFree(d_distances));
    CUDA_CHECK(cudaFree(d_curr_frontier));
    CUDA_CHECK(cudaFree(d_next_frontier));
    CUDA_CHECK(cudaFree(d_next_size));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return result;
}

namespace {
BfsAlgoRegistrar reg_cuda_push_frontier_warp_cg("cuda_push_frontier_warp_cg", "Frontier Warp CG push-based CUDA BFS", true, bfs_cuda_push_frontier_warp_cg);
} // namespace

} // namespace bfs
