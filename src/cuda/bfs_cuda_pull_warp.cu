#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

namespace bfs {

__global__ void bfs_pull_warp_kernel(const edge_t* row_ptr, const vertex_t* col_idx, level_t* distances, uint32_t* changed, const vertex_t num_vertices, const level_t level) {
    // All the 32 threads of a warp are assigned to a node
    vertex_t u = blockIdx.x * (blockDim.x / gpu::WARP_SIZE) + (threadIdx.x / gpu::WARP_SIZE);
    // Relative id of the thread in the node
    uint32_t lane = threadIdx.x % gpu::WARP_SIZE;

    if (u >= num_vertices || distances[u] != UNVISITED) {
        return;
    }

    edge_t start = row_ptr[u];
    edge_t end = row_ptr[u + 1];
    // Coalesced access to col_idx (the 32 threads of each warp access positions 0..31 | 32..63 | ...)
    // The offset is calculated inside the loop to allow all the threads to reach __any_sync
    for (edge_t pos = start; pos < end; pos += gpu::WARP_SIZE) {
        edge_t offset = pos + lane;
        // Only the working threads check the node's level
        bool found = (offset < end) && (distances[col_idx[offset]] == level);
        if (__any_sync(gpu::FULL_WARP_MASK, found)) {
            // Only the first thread of the warp modifies the variables
            if (lane == 0) {
                distances[u] = level + 1;
                *changed = 1;
            }
            break;
        }
    }
}

BfsResult bfs_cuda_pull_warp(const Graph& graph, vertex_t source, const BfsConfig& cfg) {
    const vertex_t num_vertices = graph.num_vertices();
    const edge_t num_edges = graph.num_edges();
    if (source >= num_vertices) {
        throw std::out_of_range("Invalid source vertex");
    }

    edge_t* d_row_ptr = nullptr;
    vertex_t* d_col_idx = nullptr;
    level_t* d_distances = nullptr;
    uint32_t* d_changed = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (num_vertices + 1) * sizeof(edge_t)));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_col_idx, num_edges * sizeof(vertex_t)));
    }
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(level_t)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(uint32_t)));

    const CSR& in_csr = graph.in();
    CUDA_CHECK(cudaMemcpy(d_row_ptr, in_csr.row_ptr.data(), (num_vertices + 1) * sizeof(edge_t), cudaMemcpyHostToDevice));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_col_idx, in_csr.col_idx.data(), num_edges * sizeof(vertex_t), cudaMemcpyHostToDevice));
    }
    static_assert(UNVISITED == static_cast<level_t>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(level_t)));
    level_t initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(level_t), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    if (block_size < gpu::WARP_SIZE || block_size % gpu::WARP_SIZE != 0) {
        throw std::runtime_error("Block size must be a multiple of gpu::WARP_SIZE");
    }

    // To make room for all nodes, need to take into account the warps per block, instead of the threads per block (block size)
    const uint32_t warps_per_block = block_size / gpu::WARP_SIZE;
    const uint32_t grid_size = (num_vertices + warps_per_block - 1) / warps_per_block;
    float elapsed_ms = 0.0f;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    uint32_t h_changed = 1;
    level_t level = 0;
    while (h_changed) {
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(uint32_t)));
        bfs_pull_warp_kernel<<<grid_size, block_size>>>(d_row_ptr, d_col_idx, d_distances, d_changed, num_vertices, level);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&h_changed, d_changed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        ++level;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    BfsResult result;
    result.elapsed_ms = elapsed_ms;
    result.distances.resize(num_vertices);
    CUDA_CHECK(cudaMemcpy(result.distances.data(), d_distances, num_vertices * sizeof(level_t), cudaMemcpyDeviceToHost));

    fill_stats(graph, result);

    CUDA_CHECK(cudaFree(d_row_ptr));
    if (num_edges > 0) {
        CUDA_CHECK(cudaFree(d_col_idx));
    }
    CUDA_CHECK(cudaFree(d_distances));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return result;
}

namespace {
BfsAlgoRegistrar reg_cuda_pull_warp("cuda_pull_warp", "Warp pull-based CUDA BFS", true, bfs_cuda_pull_warp);
} // namespace

} // namespace bfs
