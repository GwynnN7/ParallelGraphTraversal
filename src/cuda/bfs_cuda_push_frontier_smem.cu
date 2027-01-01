#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace bfs {

__global__ void bfs_push_frontier_smem_kernel(const edge_t* row_ptr, const vertex_t* col_idx, level_t* distances, const vertex_t* current_frontier, const uint32_t current_frontier_size, vertex_t* next_frontier, uint32_t* next_frontier_size, const level_t level) {
    // Prepare the buffer and variables in shared memory to avoid doing atomic operation in each cycle in global memory
    __shared__ vertex_t s_buf[gpu::SMEM_SIZE];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_global_offset;

    // Only one thread per block resets its block's shared count
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < current_frontier_size) {
        vertex_t u = current_frontier[tid];

        edge_t start = row_ptr[u];
        edge_t end = row_ptr[u + 1];
        // Foreach node at distance `level`, update the distance of each unvisited connected node
        // Since the frontier is shared across threads, use atomic operations to check/update the distance and the new frontier size
        for (edge_t offset = start; offset < end; ++offset) {
            vertex_t v = col_idx[offset];
            if (distances[v] != UNVISITED) {
                continue;
            }

            // Check and update atomically the distance of the current node
            if (atomicCAS(&distances[v], UNVISITED, level + 1) == UNVISITED) {
                // Update atomically the new size of the frontier
                uint32_t pos = atomicAdd(&s_count, 1u);
                // If there is still space in the shared buffer, save the node there
                if (pos < gpu::SMEM_SIZE) {
                    s_buf[pos] = v;
                } else {
                    // Otherwise fallback to global memory if the shared buffer is full
                    uint32_t g_pos = atomicAdd(next_frontier_size, 1u);
                    next_frontier[g_pos] = v;
                }
            }
        }
    }

    // Check the actual number of elements in the shared buffer after every thread finished writing in it
    __syncthreads();
    uint32_t s_size = (s_count < gpu::SMEM_SIZE) ? s_count : gpu::SMEM_SIZE;
    if (s_size == 0) {
        return;
    }

    // Only the first thread of each block updates its block's the global offset in the next frontier
    if (threadIdx.x == 0) {
        s_global_offset = atomicAdd(next_frontier_size, s_size);
    }

    // Coalesced cooperative update to global memory with the new offset
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < s_size; i += blockDim.x) {
        next_frontier[s_global_offset + i] = s_buf[i];
    }
}

BfsResult bfs_cuda_push_frontier_smem(const Graph& graph, vertex_t source, const BfsConfig& cfg) {
    const vertex_t num_vertices = graph.num_vertices();
    const edge_t num_edges = graph.num_edges();
    if (source >= num_vertices) {
        throw std::out_of_range("Invalid source vertex");
    }

    edge_t* d_row_ptr = nullptr;
    vertex_t* d_col_idx = nullptr;
    level_t* d_distances = nullptr;
    vertex_t* d_curr_frontier = nullptr;
    vertex_t* d_next_frontier = nullptr;
    uint32_t* d_next_size = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, (num_vertices + 1) * sizeof(edge_t)));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_col_idx, num_edges * sizeof(vertex_t)));
    }
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(level_t)));
    CUDA_CHECK(cudaMalloc(&d_curr_frontier, num_vertices * sizeof(vertex_t)));
    CUDA_CHECK(cudaMalloc(&d_next_frontier, num_vertices * sizeof(vertex_t)));
    CUDA_CHECK(cudaMalloc(&d_next_size, sizeof(uint32_t)));

    const CSR& out_csr = graph.out();
    CUDA_CHECK(cudaMemcpy(d_row_ptr, out_csr.row_ptr.data(), (num_vertices + 1) * sizeof(edge_t), cudaMemcpyHostToDevice));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMemcpy(d_col_idx, out_csr.col_idx.data(), num_edges * sizeof(vertex_t), cudaMemcpyHostToDevice));
    }

    static_assert(UNVISITED == static_cast<level_t>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(level_t)));
    level_t initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(level_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_curr_frontier, &source, sizeof(vertex_t), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    if (block_size < gpu::WARP_SIZE || block_size % gpu::WARP_SIZE != 0) {
        throw std::runtime_error("Block size must be a multiple of gpu::WARP_SIZE");
    }

    float elapsed_ms = 0.0f;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    level_t level = 0;
    uint32_t h_curr_size = 1;
    while (h_curr_size > 0) {
        CUDA_CHECK(cudaMemset(d_next_size, 0, sizeof(uint32_t)));
        const uint32_t grid_size = (h_curr_size + block_size - 1) / block_size;
        bfs_push_frontier_smem_kernel<<<grid_size, block_size>>>(d_row_ptr, d_col_idx, d_distances, d_curr_frontier, h_curr_size, d_next_frontier, d_next_size, level);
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
    CUDA_CHECK(cudaMemcpy(result.distances.data(), d_distances, num_vertices * sizeof(level_t), cudaMemcpyDeviceToHost));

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
BfsAlgoRegistrar reg_cuda_push_frontier_smem("cuda_push_frontier_smem", "Frontier SMEM push-based CUDA BFS", true, bfs_cuda_push_frontier_smem);
} // namespace

} // namespace bfs
