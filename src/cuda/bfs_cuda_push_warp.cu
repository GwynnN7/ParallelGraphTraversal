#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

namespace bfs {
__global__ void bfs_push_warp_kernel(const EdgeOffset* row_ptr, const VertexId* col_idx, Distance* distances, uint32_t* changed, const VertexId num_vertices, const Distance level) {
    // All the 32 threads of a warp are assigned to a node
    VertexId u = blockIdx.x * (blockDim.x / gpu::WARP_SIZE) + (threadIdx.x / gpu::WARP_SIZE);
    // Relative id of the thread in the node
    uint32_t lane = threadIdx.x % gpu::WARP_SIZE;

    if (u >= num_vertices || distances[u] != level) {
        return;
    }

    EdgeOffset start = row_ptr[u];
    EdgeOffset end = row_ptr[u + 1];
    // Coalesced access to col_idx (the 32 threads of each warp access positions 0..31 | 32..63 | ...)
    for (EdgeOffset offset = start + lane; offset < end; offset += gpu::WARP_SIZE) {
        VertexId v = col_idx[offset];
        if (distances[v] == UNVISITED) {
            distances[v] = level + 1;
            *changed = 1;
        }
    }
}

BfsResult bfs_cuda_push_warp(const Graph& graph, VertexId source, const BfsConfig& cfg) {
    const VertexId num_vertices = graph.num_vertices();
    const EdgeOffset num_edges = graph.num_edges();
    if (source >= num_vertices) {
        throw std::out_of_range("Invalid source vertex");
    }

    EdgeOffset* d_row_ptr = nullptr;
    VertexId* d_col_idx = nullptr;
    Distance* d_distances = nullptr;
    uint32_t* d_changed = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (num_vertices + 1) * sizeof(EdgeOffset)));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_col_idx, num_edges * sizeof(VertexId)));
    }
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(Distance)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(uint32_t)));

    const CSR& out_csr = graph.out();
    CUDA_CHECK(cudaMemcpy(d_row_ptr, out_csr.row_ptr.data(), (num_vertices + 1) * sizeof(EdgeOffset), cudaMemcpyHostToDevice));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_col_idx, out_csr.col_idx.data(), num_edges * sizeof(VertexId), cudaMemcpyHostToDevice));
    }
    static_assert(UNVISITED == static_cast<Distance>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(Distance)));
    Distance initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(Distance), cudaMemcpyHostToDevice));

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
    Distance level = 0;
    while (h_changed) {
        h_changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &h_changed, sizeof(uint32_t), cudaMemcpyHostToDevice));
        bfs_push_warp_kernel<<<grid_size, block_size>>>(d_row_ptr, d_col_idx, d_distances, d_changed, num_vertices, level);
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
    CUDA_CHECK(cudaMemcpy(result.distances.data(), d_distances, num_vertices * sizeof(Distance), cudaMemcpyDeviceToHost));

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
BfsAlgoRegistrar reg_cuda_push_warp("cuda_push_warp", "Warp push-based CUDA BFS", true, bfs_cuda_push_warp);
} // namespace

} // namespace bfs
