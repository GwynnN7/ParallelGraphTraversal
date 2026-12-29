#include "bfs/bfs.hpp"
#include "utils/timer.hpp"

#ifdef BFS_HAS_OPENMP
#include <omp.h>
#endif

namespace bfs {

BfsResult bfs_openmp(const Graph& graph, VertexId source, const BfsConfig& cfg) {
#ifndef BFS_HAS_OPENMP
    return bfs_sequential(graph, source, cfg);
#else
    if (source >= graph.num_vertices()) {
        throw std::out_of_range("Invalid source vertex");
    }
    std::vector<Distance> distances(graph.num_vertices(), UNVISITED);

    // Setup the two frontiers for the swap
    std::vector<VertexId> current_frontier;
    current_frontier.reserve(graph.num_vertices());
    std::vector<VertexId> next_frontier;
    next_frontier.reserve(graph.num_vertices());

    distances[source] = 0;
    // Put the only source in the frontier
    current_frontier.push_back(source);
    Distance level = 0;

    CSR const& csr = graph.out();

    // Setup OpenMP schedule and thread count
    omp_sched_t kind = omp_sched_static;
    if (cfg.omp_schedule == "dynamic") {
        kind = omp_sched_dynamic;
    } else if (cfg.omp_schedule == "guided") {
        kind = omp_sched_guided;
    }
    omp_set_schedule(kind, cfg.omp_chunk);

    const int num_threads = (cfg.omp_threads > 0) ? cfg.omp_threads : omp_get_max_threads();

    // Initialize counts (number of visited nodes) and offsets (starting indices of each thread)
    std::vector<size_t> counts(num_threads, 0);
    std::vector<size_t> offsets(num_threads + 1, 0);

    Timer timer;
    timer.start();
    BfsResult result;

    // Start the parallel section
#pragma omp parallel num_threads(num_threads)
    {
        const int tid = omp_get_thread_num();
        std::vector<VertexId> local_next;

        while (!current_frontier.empty()) {
            const Distance next_distance = level + 1;

            // Distribute current frontier nodes across OpenMP threads (nowait to avoid a double barrier)
#pragma omp for schedule(runtime) nowait
            for (size_t i = 0; i < current_frontier.size(); ++i) {
                VertexId u = current_frontier[i];
                VertexId const* neighbors_begin = csr.neighbors_begin(u);
                VertexId const* neighbors_end = csr.neighbors_end(u);

                // Foreach connected unvisited node, atomically check and update its distance and only the winner thread adds the node to its local next frontier
                for (VertexId const* v = neighbors_begin; v != neighbors_end; ++v) {
                    if (__atomic_load_n(&distances[*v], __ATOMIC_RELAXED) == UNVISITED) {
                        Distance expected = UNVISITED;
                        if (__atomic_compare_exchange_n(&distances[*v], &expected, next_distance, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                            local_next.push_back(*v);
                        }
                    }
                }
            }
            // Number of nodes visited by each thread
            counts[tid] = local_next.size();
#pragma omp barrier

            // Only one thread updates the offsets
#pragma omp single
            {
                offsets[0] = 0;
                // Resize the next frontier to the number of total visited nodes and update each thread's offset
                for (int i = 0; i < num_threads; ++i) {
                    offsets[i + 1] = offsets[i] + counts[i];
                }
                next_frontier.resize(offsets[num_threads]);
            }

            // Each thread now can update its portion of the next frontier
            if (!local_next.empty()) {
                std::copy(local_next.begin(), local_next.end(), next_frontier.begin() + offsets[tid]);
                local_next.clear();
            }
#pragma omp barrier

            // Only one thread swaps the two frontiers
#pragma omp single
            {
                // Swap the two frontiers to avoid a new allocation of memory
                current_frontier.swap(next_frontier);
                next_frontier.clear();
                ++level;
            }
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    result.distances = std::move(distances);
    populate_bfs_stats(graph, result);
    return result;
#endif
}

namespace {
BfsAlgoRegistrar reg_omp("omp", "BFS using OpenMP", false, bfs_openmp);
} // namespace

} // namespace bfs
