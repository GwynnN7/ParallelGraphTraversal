#include "graph/graph.hpp"

#include "graph/types.hpp"

#include <algorithm>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace bfs {

bool CSR::validate(std::string* err) const {
    if (row_ptr.size() != static_cast<size_t>(num_vertices) + 1) {
        if (err) {
            *err = "row_ptr size does not match num_vertices + 1";
        }
        return false;
    }
    if (row_ptr.empty() || row_ptr.front() != 0 || row_ptr.back() != num_edges) {
        if (err) {
            *err = "row_ptr endpoints invalid";
        }
        return false;
    }
    if (col_idx.size() != num_edges) {
        if (err) {
            *err = "col_idx size does not match num_edges";
        }
        return false;
    }
    for (uint32_t u = 0; u < num_vertices; ++u) {
        if (row_ptr[u] > row_ptr[u + 1]) {
            if (err) {
                *err = "row_ptr is not non-decreasing";
            }
            return false;
        }
    }
    for (VertexId v : col_idx) {
        if (v >= num_vertices) {
            if (err) {
                *err = "col_idx contains out-of-range vertex";
            }
            return false;
        }
    }
    return true;
}

namespace {

CSR build_csr_from_edges(uint32_t num_vertices, const std::vector<Edge>& edges, bool deduplicate) {
    CSR csr;
    csr.num_vertices = num_vertices;
    csr.row_ptr.assign(static_cast<size_t>(num_vertices) + 1, 0);

    for (const auto& e : edges) {
        if (e.src >= num_vertices || e.dst >= num_vertices) {
            throw std::out_of_range("Edge endpoint exceeds num_vertices");
        }
        csr.row_ptr[e.src + 1]++;
    }

    for (uint32_t u = 0; u < num_vertices; ++u) {
        csr.row_ptr[u + 1] += csr.row_ptr[u];
    }

    csr.col_idx.resize(csr.row_ptr.back());
    std::vector<EdgeOffset> cursor = csr.row_ptr;
    for (const auto& e : edges) {
        csr.col_idx[cursor[e.src]++] = e.dst;
    }

    if (!deduplicate) {
        for (uint32_t u = 0; u < num_vertices; ++u) {
            std::sort(csr.col_idx.begin() + csr.row_ptr[u], csr.col_idx.begin() + csr.row_ptr[u + 1]);
        }
        csr.num_edges = static_cast<uint32_t>(csr.col_idx.size());
        return csr;
    }

    EdgeOffset write_pos = 0;
    for (uint32_t u = 0; u < num_vertices; ++u) {
        auto beg = csr.col_idx.begin() + csr.row_ptr[u];
        auto end = csr.col_idx.begin() + csr.row_ptr[u + 1];
        csr.row_ptr[u] = write_pos;
        std::sort(beg, end);
        auto unique_end = std::unique(beg, end);
        write_pos = static_cast<EdgeOffset>(std::copy(beg, unique_end, csr.col_idx.begin() + write_pos) - csr.col_idx.begin());
    }
    csr.row_ptr[num_vertices] = write_pos;
    csr.col_idx.resize(write_pos);
    csr.num_edges = write_pos;
    return csr;
}

} // namespace

Graph Graph::from_edges(uint32_t num_vertices, const std::vector<Edge>& raw_edges, bool directed, bool remove_self_loops, bool deduplicate) {
    Graph g;
    g.directed = directed;

    std::vector<Edge> expanded;
    expanded.reserve(directed ? raw_edges.size() : raw_edges.size() * 2);

    for (const auto& e : raw_edges) {
        if (remove_self_loops && e.src == e.dst) {
            continue;
        }
        // Add an edge and the reversed one for undirected graphs
        expanded.push_back(e);
        if (!directed) {
            expanded.push_back(Edge{e.dst, e.src});
        }
    }

    g.out_csr = build_csr_from_edges(num_vertices, expanded, deduplicate);

    if (directed) {
        std::vector<Edge> transposed;
        transposed.reserve(g.out_csr.num_edges);
        for (uint32_t u = 0; u < num_vertices; ++u) {
            // Add the reversed edges for CSC
            for (EdgeOffset i = g.out_csr.row_ptr[u]; i < g.out_csr.row_ptr[u + 1]; ++i) {
                transposed.push_back(Edge{g.out_csr.col_idx[i], u});
            }
        }
        g.in_csc = build_csr_from_edges(num_vertices, transposed, false);
    }

    return g;
}

const std::vector<Edge>& Graph::coo_edges() const {
    if (!coo_ready_) {
        coo_cache_.clear();
        coo_cache_.reserve(out_csr.num_edges);
        for (uint32_t u = 0; u < out_csr.num_vertices; ++u) {
            // Add the edges for the COO representation
            for (EdgeOffset i = out_csr.row_ptr[u]; i < out_csr.row_ptr[u + 1]; ++i) {
                coo_cache_.push_back(Edge{u, out_csr.col_idx[i]});
            }
        }
        coo_ready_ = true;
    }
    return coo_cache_;
}

EdgeOffset Graph::max_out_degree() const {
    EdgeOffset max_deg = 0;
    for (uint32_t u = 0; u < out_csr.num_vertices; ++u) {
        max_deg = std::max(max_deg, out_csr.degree(u));
    }
    return max_deg;
}

double Graph::avg_out_degree() const {
    if (out_csr.num_vertices == 0) {
        return 0.0;
    }
    return static_cast<double>(out_csr.num_edges) / static_cast<double>(out_csr.num_vertices);
}

void Graph::print_summary(std::ostream& os, const std::string& name) const {
    os << "Graph" << (name.empty() ? "" : " [" + name + "]") << ": V=" << num_vertices() << ", E=" << num_edges() << " (" << (directed ? "directed" : "undirected") << ")"
       << ", avg_deg=" << std::fixed << std::setprecision(2) << avg_out_degree() << ", max_deg=" << max_out_degree() << "\n";
}

} // namespace bfs
