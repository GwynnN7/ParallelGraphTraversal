#include "bfs/bfs.hpp"
#include "utils/timer.hpp"

#include <stdexcept>

namespace bfs {

BfsResult bfs_sequential(const Graph& graph, VertexId source, const BfsConfig& /*cfg*/) {
    if (source >= graph.num_vertices()) {
        throw std::out_of_range("Invalid source vertex");
    }
    std::vector<Distance> distances(graph.num_vertices(), UNVISITED);
    distances[source] = 0;

    // Use a simple head-tail FIFO queue
    std::vector<VertexId> queue(graph.num_vertices());
    queue[0] = source;
    size_t head = 0;
    size_t tail = 1;

    Timer timer;
    timer.start();
    BfsResult result;

    CSR const& csr = graph.out();
    while (head < tail) {
        VertexId u = queue[head++];
        VertexId const* neighbors_begin = csr.neighbors_begin(u);
        VertexId const* neighbors_end = csr.neighbors_end(u);
        const Distance current_distance = distances[u];

        // Foreach connected unvisited node, update its distance and add it to the queue
        for (VertexId const* v = neighbors_begin; v != neighbors_end; ++v) {
            if (distances[*v] == UNVISITED) {
                distances[*v] = current_distance + 1;
                queue[tail++] = *v;
            }
        }
    }
    result.elapsed_ms = timer.elapsed_ms();
    result.distances = std::move(distances);
    populate_bfs_stats(graph, result);
    return result;
}

namespace {
BfsAlgoRegistrar reg_seq("seq", "BFS sequential", false, bfs_sequential);
} // namespace

} // namespace bfs
