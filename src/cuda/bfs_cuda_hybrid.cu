#include "bfs/bfs.hpp"
#include "gpu/cuda_utils.cuh"
#include "graph/types.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace bfs {

__global__ void bfs_hybrid_push_kernel(const EdgeOffset* row_ptr, const VertexId* col_idx, Distance* distances, const VertexId* current_frontier, const uint32_t current_frontier_size, VertexId* next_frontier, uint32_t* next_frontier_size, const Distance level) {
    VertexId uid = blockIdx.x * (blockDim.x / gpu::WARP_SIZE) + (threadIdx.x / gpu::WARP_SIZE);
    uint32_t lane = threadIdx.x % gpu::WARP_SIZE;

    if (uid >= current_frontier_size) {
        return;
    }
    VertexId u = current_frontier[uid];

    EdgeOffset start = row_ptr[u];
    EdgeOffset end = row_ptr[u + 1];
    for (EdgeOffset offset = start + lane; offset < end; offset += gpu::WARP_SIZE) {
        VertexId v = col_idx[offset];
        if (distances[v] != UNVISITED) {
            continue;
        }
        if (atomicCAS(&distances[v], UNVISITED, level + 1) == UNVISITED) {
            uint32_t pos = atomicAdd(next_frontier_size, 1u);
            next_frontier[pos] = v;
        }
    }
}

__global__ void bfs_hybrid_pull_kernel(const EdgeOffset* row_ptr, const VertexId* col_idx, Distance* distances, uint32_t* next_frontier_size, const uint32_t num_vertices, const Distance level) {
    __shared__ uint32_t s_count;
    if (threadIdx.x == 0) {
        s_count = 0;
    }
    __syncthreads();

    VertexId u = blockIdx.x * blockDim.x + threadIdx.x;

    if (u < num_vertices && distances[u] == UNVISITED) {
        EdgeOffset start = row_ptr[u];
        EdgeOffset end = row_ptr[u + 1];
        for (EdgeOffset offset = start; offset < end; ++offset) {
            VertexId v = col_idx[offset];
            if (distances[v] == level) {
                distances[u] = level + 1;
                atomicAdd(&s_count, 1u);
                break;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0 && s_count > 0) {
        atomicAdd(next_frontier_size, s_count);
    }
}

__global__ void rebuild_frontier_kernel(const Distance* distances, VertexId* frontier, uint32_t* frontier_size, const VertexId num_vertices, const Distance target_level) {
    VertexId u = blockIdx.x * blockDim.x + threadIdx.x;
    // When switching from pull to push, need to rebuild the frontier with all vertices at distance `level`
    if (u < num_vertices && distances[u] == target_level) {
        uint32_t pos = atomicAdd(frontier_size, 1u);
        frontier[pos] = u;
    }
}

enum class Mode { Push, Pull };

BfsResult bfs_cuda_hybrid(const Graph& graph, VertexId source, const BfsConfig& cfg) {
    const VertexId num_vertices = graph.num_vertices();
    const EdgeOffset num_edges = graph.num_edges();
    if (source >= num_vertices) {
        throw std::out_of_range("Invalid source vertex");
    }

    EdgeOffset* d_out_row_ptr = nullptr;
    EdgeOffset* d_in_row_ptr = nullptr;
    VertexId* d_out_col_idx = nullptr;
    VertexId* d_in_col_idx = nullptr;

    const CSR& out_csr = graph.out();
    CUDA_CHECK(cudaMalloc(&d_out_row_ptr, (num_vertices + 1) * sizeof(EdgeOffset)));
    CUDA_CHECK(cudaMemcpy(d_out_row_ptr, out_csr.row_ptr.data(), (num_vertices + 1) * sizeof(EdgeOffset), cudaMemcpyHostToDevice));
    if (num_edges > 0) {
        CUDA_CHECK(cudaMalloc(&d_out_col_idx, num_edges * sizeof(VertexId)));
        CUDA_CHECK(cudaMemcpy(d_out_col_idx, out_csr.col_idx.data(), num_edges * sizeof(VertexId), cudaMemcpyHostToDevice));
    }

    // For directed graphs, allocate separate memory for the incoming CSR
    if (graph.directed) {
        const CSR& in_csr = graph.in();
        CUDA_CHECK(cudaMalloc(&d_in_row_ptr, (num_vertices + 1) * sizeof(EdgeOffset)));
        CUDA_CHECK(cudaMemcpy(d_in_row_ptr, in_csr.row_ptr.data(), (num_vertices + 1) * sizeof(EdgeOffset), cudaMemcpyHostToDevice));
        if (num_edges > 0) {
            CUDA_CHECK(cudaMalloc(&d_in_col_idx, num_edges * sizeof(VertexId)));
            CUDA_CHECK(cudaMemcpy(d_in_col_idx, in_csr.col_idx.data(), num_edges * sizeof(VertexId), cudaMemcpyHostToDevice));
        }
    } else {
        // For undirected graphs, the in and out CSR are the same, so we reuse the out CSR for the pull
        d_in_row_ptr = d_out_row_ptr;
        d_in_col_idx = d_out_col_idx;
    }

    Distance* d_distances = nullptr;
    VertexId* d_curr_frontier = nullptr;
    VertexId* d_next_frontier = nullptr;
    uint32_t* d_next_size = nullptr;
    CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(Distance)));
    CUDA_CHECK(cudaMalloc(&d_curr_frontier, num_vertices * sizeof(VertexId)));
    CUDA_CHECK(cudaMalloc(&d_next_frontier, num_vertices * sizeof(VertexId)));
    CUDA_CHECK(cudaMalloc(&d_next_size, sizeof(uint32_t)));

    static_assert(UNVISITED == static_cast<Distance>(-1), "UNVISITED has to be 0xFF");
    CUDA_CHECK(cudaMemset(d_distances, 0xFF, num_vertices * sizeof(Distance)));
    Distance initial_distance = 0;
    CUDA_CHECK(cudaMemcpy(d_distances + source, &initial_distance, sizeof(Distance), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_curr_frontier, &source, sizeof(VertexId), cudaMemcpyHostToDevice));

    const uint32_t block_size = cfg.cuda_block_size;
    if (block_size < gpu::WARP_SIZE || block_size % gpu::WARP_SIZE != 0) {
        throw std::runtime_error("Block size must be a multiple of gpu::WARP_SIZE");
    }

    const uint32_t warps_per_block = block_size / gpu::WARP_SIZE;
    const uint32_t full_grid_size = (num_vertices + block_size - 1) / block_size;

    float elapsed_ms = 0.0f;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    uint32_t c1 = 16;
    uint32_t c2 = 24;
    Mode mode = Mode::Push;

    Distance level = 0;
    uint32_t h_curr_size = 1;
    uint32_t h_prev_size = 0;
    uint32_t h_unvisited = num_vertices - h_curr_size;
    while (h_curr_size > 0) {
        if (mode == Mode::Push) {
            // Switch to pull if the frontier size is increasing and the frontier size is larger than the unvisited vertices divided by c1
            mode = (h_curr_size >= h_prev_size && h_curr_size > h_unvisited / c1) ? Mode::Pull : Mode::Push;
        } else {
            // Switch to push if the frontier size is decreasing and the frontier size is smaller than the total vertices divided by c2
            mode = (h_curr_size < h_prev_size && h_curr_size < num_vertices / c2) ? Mode::Push : Mode::Pull;
            if (mode == Mode::Push) {
                // Rebuild d_curr_frontier for vertices at distance `level`
                CUDA_CHECK(cudaMemset(d_next_size, 0, sizeof(uint32_t)));
                rebuild_frontier_kernel<<<full_grid_size, block_size>>>(d_distances, d_curr_frontier, d_next_size, num_vertices, level);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        CUDA_CHECK(cudaMemset(d_next_size, 0, sizeof(uint32_t)));
        if (mode == Mode::Push) {
            const uint32_t grid_size = (h_curr_size + warps_per_block - 1) / warps_per_block;
            bfs_hybrid_push_kernel<<<grid_size, block_size>>>(d_out_row_ptr, d_out_col_idx, d_distances, d_curr_frontier, h_curr_size, d_next_frontier, d_next_size, level);
        } else {
            bfs_hybrid_pull_kernel<<<full_grid_size, block_size>>>(d_in_row_ptr, d_in_col_idx, d_distances, d_next_size, num_vertices, level);
        }
        CUDA_CHECK(cudaGetLastError());

        uint32_t h_next_size = 0;
        CUDA_CHECK(cudaMemcpy(&h_next_size, d_next_size, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // Swap the frontiers only in push mode, since in pull mode there isn't one
        if (mode == Mode::Push) {
            std::swap(d_curr_frontier, d_next_frontier);
        }

        h_prev_size = h_curr_size;
        h_curr_size = h_next_size;
        h_unvisited -= h_next_size;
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

    CUDA_CHECK(cudaFree(d_out_row_ptr));
    if (num_edges > 0) {
        CUDA_CHECK(cudaFree(d_out_col_idx));
    }
    if (graph.directed) {
        CUDA_CHECK(cudaFree(d_in_row_ptr));
        if (num_edges > 0) {
            CUDA_CHECK(cudaFree(d_in_col_idx));
        }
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
BfsAlgoRegistrar reg_cuda_hybrid("cuda_hybrid", "Hybrid CUDA BFS", true, bfs_cuda_hybrid);
} // namespace

} // namespace bfs
