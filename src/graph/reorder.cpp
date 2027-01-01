#include "graph/reorder.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

namespace bfs {
namespace {

std::vector<edge_t> get_degrees(const Graph& g, ReorderStrategy strategy) {
    const vertex_t n = g.num_vertices();
    std::vector<edge_t> keys(n, 0);
    // Sum all degrees for each vertex to compute the key for sorting
    for (vertex_t u = 0; u < n; ++u) {
        switch (strategy) {
        case ReorderStrategy::OutDegree:
            keys[u] = static_cast<edge_t>(g.out().degree(u));
            break;
        case ReorderStrategy::InDegree:
            keys[u] = static_cast<edge_t>(g.in().degree(u));
            break;
        case ReorderStrategy::TotalDegree:
            keys[u] = static_cast<edge_t>(g.out().degree(u) + g.in().degree(u));
            break;
        case ReorderStrategy::Shuffled:
            break;
        }
    }
    return keys;
}

void reorder_degrees(const Graph& g, const ReorderOptions& options, std::vector<vertex_t>& old_indices, std::vector<vertex_t>& new_indices) {
    const vertex_t n = g.num_vertices();
    if (n == 0) {
        return;
    }
    old_indices.resize(n);
    new_indices.resize(n);

    if (options.strategy == ReorderStrategy::Shuffled) {
        std::iota(old_indices.begin(), old_indices.end(), 0);
        std::mt19937_64 rng(options.seed);
        std::shuffle(old_indices.begin(), old_indices.end(), rng);
    } else {
        std::vector<edge_t> degrees = get_degrees(g, options.strategy);
        switch (options.algorithm) {
        case ReorderAlgorithm::CountingSort: {
            const edge_t max_deg = *std::max_element(degrees.begin(), degrees.end());
            std::vector<vertex_t> counts(static_cast<size_t>(max_deg) + 1, 0);
            for (vertex_t u = 0; u < n; u++) {
                counts[degrees[u]]++;
            }

            std::vector<vertex_t> bucket_start(counts.size(), 0);
            vertex_t next_slot = 0;
            for (size_t i = 0; i < counts.size(); i++) {
                const size_t d = (counts.size() - 1) - i;
                bucket_start[d] = next_slot;
                next_slot += counts[d];
            }

            for (vertex_t u = 0; u < n; u++) {
                const edge_t deg = degrees[u];
                const vertex_t pos = bucket_start[deg];
                old_indices[pos] = u;
                bucket_start[deg] = pos + 1;
            }
            break;
        }
        case ReorderAlgorithm::StdSort: {
            std::iota(old_indices.begin(), old_indices.end(), 0);
            std::sort(old_indices.begin(), old_indices.end(), [&](vertex_t a, vertex_t b) { return degrees[a] > degrees[b]; });
            break;
        }
        }
    }

    for (vertex_t new_u = 0; new_u < n; ++new_u) {
        new_indices[old_indices[new_u]] = new_u;
    }
}

CSR remap_csr(const CSR& old_csr, const std::vector<vertex_t>& old_indices, const std::vector<vertex_t>& new_indices, bool sort_neighbors) {
    const vertex_t n = old_csr.num_vertices();
    CSR csr;
    csr.row_ptr.assign(static_cast<size_t>(n) + 1, 0);

    for (vertex_t new_u = 0; new_u < n; ++new_u) {
        csr.row_ptr[new_u + 1] = csr.row_ptr[new_u] + old_csr.degree(old_indices[new_u]);
    }

    csr.col_idx.resize(csr.row_ptr[n]);
    for (vertex_t new_u = 0; new_u < n; ++new_u) {
        const vertex_t old_u = old_indices[new_u];
        const edge_t start = old_csr.row_ptr[old_u];
        const edge_t end = old_csr.row_ptr[old_u + 1];
        edge_t out_pos = csr.row_ptr[new_u];

        for (edge_t e = start; e < end; ++e) {
            csr.col_idx[out_pos++] = new_indices[old_csr.col_idx[e]];
        }
        if (sort_neighbors) {
            std::sort(csr.col_idx.begin() + csr.row_ptr[new_u], csr.col_idx.begin() + csr.row_ptr[new_u + 1]);
        }
    }
    return csr;
}

} // namespace

ReorderedGraph reorder_graph(const Graph& g, const ReorderOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<vertex_t> old_indices, new_indices;
    reorder_degrees(g, options, old_indices, new_indices);

    CSR new_out = remap_csr(g.out(), old_indices, new_indices, options.sort_neighbors);
    CSR new_in;
    if (g.is_directed()) {
        new_in = remap_csr(g.in(), old_indices, new_indices, options.sort_neighbors);
    }
    Graph out(std::move(new_out), std::move(new_in), g.is_directed());

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ReorderedGraph{std::move(out), std::move(new_indices), std::move(old_indices), ms};
}

} // namespace bfs