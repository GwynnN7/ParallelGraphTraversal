#include "bfs/bfs.hpp"

#include <algorithm>

namespace bfs {

void fill_stats(const Graph& graph, BfsResult& result) {
    level_t max_dist = 0;
    uint64_t visited = 0;
    uint64_t edges = 0;

    const auto& csr = graph.out();
    const vertex_t n = std::min<vertex_t>(graph.num_vertices(), static_cast<vertex_t>(result.distances.size()));
    // Calculate the number of visited vertices and traversed edges
    for (vertex_t u = 0; u < n; ++u) {
        level_t d = result.distances[u];
        if (d != UNVISITED) {
            ++visited;
            edges += csr.degree(u);
            if (d > max_dist) {
                max_dist = d;
            }
        }
    }

    result.visited_vertices = visited;
    result.traversed_edges = edges;
    result.levels = (visited > 0) ? (max_dist + 1) : 0;
}

VerifyReport verify_distances(const std::vector<level_t>& expected, const std::vector<level_t>& actual) {
    VerifyReport report;
    if (expected.size() != actual.size()) {
        report.ok = false;
        report.mismatch_count = (expected.size() > actual.size()) ? (expected.size() - actual.size()) : (actual.size() - expected.size());
        return report;
    }

    // Check that each node's distance correspond to the expected one
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual[i]) {
            if (report.ok) {
                report.ok = false;
                report.first_mismatch_vertex = static_cast<vertex_t>(i);
                report.expected = expected[i];
                report.actual = actual[i];
            }
            report.mismatch_count++;
        }
    }
    return report;
}

BfsRegistry& BfsRegistry::instance() {
    static BfsRegistry reg;
    return reg;
}

void BfsRegistry::register_algorithm(BfsAlgoEntry entry) {
    entries_.push_back(std::move(entry));
}

const BfsAlgoEntry* BfsRegistry::find(const std::string& name) const {
    for (const auto& e : entries_) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

} // namespace bfs
