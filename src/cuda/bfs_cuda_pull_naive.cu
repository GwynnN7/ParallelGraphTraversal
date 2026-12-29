#include "bfs/bfs.hpp"
#include "gpu/cuda_check.cuh"

#include <cuda_runtime.h>
#include <stdexcept>

namespace bfs {

    __global__ void bfs_pull_naive_kernel(const EdgeOffset* row_ptr, const VertexId* col_idx, Distance* distances, uint32_t* changed, VertexId num_vertices, Distance level) {
        VertexId u = blockIdx.x * blockDim.x + threadIdx.x;
        if (u >= num_vertices || distances[u] != UNVISITED) return;

        for (VertexId offset = row_ptr[u]; offset < row_ptr[u + 1]; ++offset) {
            VertexId v = col_idx[offset];
            if (distances[v] == level) {
                distances[u] = level + 1;
                *changed = 1;
                break;
            }
        }
    }

BfsResult bfs_cuda_pull_naive(const Graph& graph, VertexId source, const BfsConfig& cfg) {
        if(source >= graph.num_vertices()) {
        throw std::out_of_range("Invalid source vertex");
    }

    const CSR& csr = graph.in();
    const uint32_t num_vertices = csr.num_vertices;
    const uint32_t num_edges = csr.num_edges;

    EdgeOffset* d_row_ptr = nullptr;
    VertexId* d_col_idx = nullptr;
    Distance* d_distances = nullptr;
    uint32_t* d_changed = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (num_vertices + 1) * sizeof(EdgeOffset)));
    if(num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_col_idx, num_edges * sizeof(VertexId)));
    }
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(Distance)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, csr.row_ptr.data(), (num_vertices + 1) * sizeof(EdgeOffset), cudaMemcpyHostToDevice));
    if(num_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_col_idx, csr.col_idx.data(), num_edges * sizeof(VertexId), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(Distance)));
    Distance initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(Distance), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    const uint32_t grid_size = (num_vertices + block_size - 1) / block_size;
    float elapsed_ms = 0.0f;

    cudaEvent_t start, stop;    
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    uint32_t h_changed = 1;
    Distance level = 0;
    while(h_changed) {
        h_changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &h_changed, sizeof(uint32_t), cudaMemcpyHostToDevice));
        bfs_pull_naive_kernel<<<grid_size, block_size>>>(d_row_ptr, d_col_idx, d_distances, d_changed, num_vertices, level);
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
    populate_bfs_stats(graph, result);
    CUDA_CHECK(cudaFree(d_row_ptr));
    if(num_edges > 0) {
        CUDA_CHECK(cudaFree(d_col_idx));
    }
    CUDA_CHECK(cudaFree(d_distances));
    CUDA_CHECK(cudaFree(d_changed));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return result;
}

namespace {
BfsAlgoRegistrar reg_cuda_pull_naive(
    "cuda_pull_naive",
    "Naive pull-based CUDA BFS",
    true,
    bfs_cuda_pull_naive);
} // namespace

} // namespace bfs
