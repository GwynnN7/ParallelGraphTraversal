#pragma once

#include "graph/graph.hpp"

#include <cstdint>
#include <vector>

namespace bfs {

enum class ReorderStrategy {
    OutDegree,
    InDegree,
    TotalDegree,
    Shuffled,
};

enum class ReorderAlgorithm {
    CountingSort,
    StdSort,
};

struct ReorderOptions {
    ReorderStrategy strategy = ReorderStrategy::OutDegree;
    ReorderAlgorithm algorithm = ReorderAlgorithm::CountingSort;
    bool sort_neighbors = false;
    uint64_t seed = 42;
};

struct ReorderedGraph {
    Graph graph;
    std::vector<vertex_t> new_indices;
    std::vector<vertex_t> old_indices;
    double reorder_ms = 0.0;
};

ReorderedGraph reorder_graph(const Graph& g, const ReorderOptions& options = {});

inline std::vector<level_t> unmap_distances(const std::vector<level_t>& reordered_dist, const ReorderedGraph& r) {
    const vertex_t num_vertices = r.new_indices.size();
    std::vector<level_t> orig_dist(num_vertices, UNVISITED);
    for (vertex_t old_u = 0; old_u < num_vertices; ++old_u) {
        orig_dist[old_u] = reordered_dist[r.new_indices[old_u]];
    }
    return orig_dist;
}

} // namespace bfs