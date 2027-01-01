#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace bfs {

__global__ void bfs_edge_kernel(const vertex_t* src, const vertex_t* dst, level_t* distances, uint32_t* changed, const edge_t num_edges, const level_t level) {
    edge_t e = static_cast<edge_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= num_edges) {
        return;
    }

    if (distances[src[e]] == level) {
        vertex_t v = dst[e];
        if (distances[v] == UNVISITED) {
            distances[v] = level + 1;
            *changed = 1u;
        }
    }
}

BfsResult bfs_cuda_edge(const Graph& graph, vertex_t source, const BfsConfig& cfg) {
    const vertex_t num_vertices = graph.num_vertices();
    const edge_t num_edges = graph.num_edges();
    if (source >= num_vertices) {
        throw std::out_of_range("Invalid source vertex");
    }
    if (num_edges == 0) {
        BfsResult result;
        fill_stats(graph, result);
        return result;
    }

    // Create device pointers
    vertex_t* d_src = nullptr;
    vertex_t* d_dst = nullptr;
    level_t* d_distances = nullptr;
    uint32_t* d_changed = nullptr;

    // Allocate memory on the device
    CUDA_CHECK(cudaMalloc(&d_src, num_edges * sizeof(vertex_t)));
    CUDA_CHECK(cudaMalloc(&d_dst, num_edges * sizeof(vertex_t)));
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(level_t)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(uint32_t)));

    const COO& edges = graph.coo();
    CUDA_CHECK(cudaMemcpy(d_src, edges.src.data(), num_edges * sizeof(vertex_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dst, edges.dest.data(), num_edges * sizeof(vertex_t), cudaMemcpyHostToDevice));
    static_assert(UNVISITED == static_cast<level_t>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(level_t)));
    level_t initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(level_t), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    const uint32_t grid_size = static_cast<uint32_t>((num_edges + block_size - 1) / block_size);
    float elapsed_ms = 0.0f;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    uint32_t h_changed = 1;
    level_t level = 0;
    while (h_changed) {
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(uint32_t)));
        bfs_edge_kernel<<<grid_size, block_size>>>(d_src, d_dst, d_distances, d_changed, num_edges, level);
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

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_distances));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return result;
}

namespace {
BfsAlgoRegistrar reg_cuda_edge("cuda_edge", "Edge-based CUDA BFS", true, bfs_cuda_edge);
} // namespace

} // namespace bfs
