#include "bfs/bfs.hpp"
#include "utils/timer.hpp"

#include <stdexcept>

namespace bfs {

BfsResult bfs_sequential(const Graph& graph, vertex_t source, const BfsConfig& /*cfg*/) {
    if (source >= graph.num_vertices()) {
        throw std::out_of_range("Invalid source vertex");
    }
    std::vector<level_t> distances(graph.num_vertices(), UNVISITED);
    distances[source] = 0;

    // Use a simple head-tail FIFO queue
    std::vector<vertex_t> queue(graph.num_vertices());
    queue[0] = source;
    size_t head = 0;
    size_t tail = 1;

    Timer timer;
    timer.start();
    BfsResult result;

    CSR const& csr = graph.out();
    while (head < tail) {
        vertex_t u = queue[head++];
        vertex_t const* neighbors_begin = csr.neighbors_begin(u);
        vertex_t const* neighbors_end = csr.neighbors_end(u);
        const level_t current_distance = distances[u];

        // Foreach connected unvisited node, update its distance and add it to the queue
        for (vertex_t const* v = neighbors_begin; v != neighbors_end; ++v) {
            if (distances[*v] == UNVISITED) {
                distances[*v] = current_distance + 1;
                queue[tail++] = *v;
            }
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    result.distances = std::move(distances);
    fill_stats(graph, result);
    return result;
}

namespace {
BfsAlgoRegistrar reg_seq("seq", "BFS sequential", false, bfs_sequential);
} // namespace

} // namespace bfs
