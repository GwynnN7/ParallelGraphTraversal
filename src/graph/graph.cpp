#include "graph/graph.hpp"

#include "graph/types.hpp"

#include <algorithm>
#include <iomanip>
#include <stdexcept>

namespace bfs {

namespace {

CSR build_csr_from_edges(vertex_t num_vertices, const std::vector<Edge>& edges, bool deduplicate) {
    CSR csr;
    csr.row_ptr.assign(static_cast<size_t>(num_vertices) + 1, 0);

    for (const auto& e : edges) {
        if (e.src >= num_vertices || e.dst >= num_vertices) {
            throw std::out_of_range("Edge endpoint exceeds num_vertices");
        }
        csr.row_ptr[e.src + 1]++;
    }

    for (vertex_t u = 0; u < num_vertices; ++u) {
        csr.row_ptr[u + 1] += csr.row_ptr[u];
    }

    csr.col_idx.resize(csr.row_ptr.back());
    std::vector<edge_t> cursor = csr.row_ptr;
    for (const auto& e : edges) {
        csr.col_idx[cursor[e.src]++] = e.dst;
    }

    if (!deduplicate) {
        for (vertex_t u = 0; u < num_vertices; ++u) {
            std::sort(csr.col_idx.begin() + csr.row_ptr[u], csr.col_idx.begin() + csr.row_ptr[u + 1]);
        }
        return csr;
    }

    edge_t write_pos = 0;
    for (vertex_t u = 0; u < num_vertices; ++u) {
        auto beg = csr.col_idx.begin() + csr.row_ptr[u];
        auto end = csr.col_idx.begin() + csr.row_ptr[u + 1];
        csr.row_ptr[u] = write_pos;
        std::sort(beg, end);
        auto unique_end = std::unique(beg, end);
        write_pos = static_cast<edge_t>(std::copy(beg, unique_end, csr.col_idx.begin() + write_pos) - csr.col_idx.begin());
    }
    csr.row_ptr[num_vertices] = write_pos;
    csr.col_idx.resize(write_pos);
    return csr;
}

} // namespace

bool CSR::validate(const vertex_t num_vertices, const edge_t num_edges, std::string* err) const {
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
    if (this->num_edges() != num_edges) {
        if (err) {
            *err = "col_idx size does not match num_edges";
        }
        return false;
    }
    for (vertex_t u = 0; u < num_vertices; ++u) {
        if (row_ptr[u] > row_ptr[u + 1]) {
            if (err) {
                *err = "row_ptr is not non-decreasing";
            }
            return false;
        }
    }
    for (vertex_t v : col_idx) {
        if (v >= num_vertices) {
            if (err) {
                *err = "col_idx contains out-of-range vertex";
            }
            return false;
        }
    }
    return true;
}

Graph Graph::from_edges(vertex_t num_vertices, const std::vector<Edge>& raw_edges, bool directed, bool remove_self_loops, bool deduplicate) {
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

    CSR out = build_csr_from_edges(num_vertices, expanded, deduplicate);
    if (!directed) {
        return Graph(std::move(out));
    }

    std::vector<Edge> transposed;
    transposed.reserve(out.num_edges());
    for (vertex_t u = 0; u < num_vertices; ++u) {
        // Add the reversed edges for CSC
        for (edge_t i = out.row_ptr[u]; i < out.row_ptr[u + 1]; ++i) {
            transposed.push_back(Edge{out.col_idx[i], u});
        }
    }
    CSR in = build_csr_from_edges(num_vertices, transposed, false);
    return Graph(std::move(out), std::move(in), true);
}

const COO& Graph::coo() const {
    if (!coo_cache.has_value()) {
        COO edges;
        edges.src.reserve(n_edges);
        edges.dest.reserve(n_edges);
        for (vertex_t u = 0; u < n_vertices; ++u) {
            for (edge_t i = out_csr.row_ptr[u]; i < out_csr.row_ptr[u + 1]; ++i) {
                edges.src.push_back(u);
                edges.dest.push_back(out_csr.col_idx[i]);
            }
        }
        coo_cache = std::move(edges);
    }
    return *coo_cache;
}

edge_t Graph::max_out_degree() const {
    edge_t max_deg = 0;
    for (vertex_t u = 0; u < n_vertices; ++u) {
        max_deg = std::max(max_deg, out_csr.degree(u));
    }
    return max_deg;
}

double Graph::avg_out_degree() const {
    if (n_vertices == 0) {
        return 0.0;
    }
    return static_cast<double>(n_edges) / static_cast<double>(n_vertices);
}

void Graph::print_summary(std::ostream& os, const std::string& name) const {
    os << "Graph" << (name.empty() ? "" : " [" + name + "]") << ": V=" << num_vertices() << ", E=" << num_edges() << " (" << (directed ? "directed" : "undirected") << ")\n";
    os << "Degree (Avg/Max): " << std::fixed << std::setprecision(2) << avg_out_degree() << " / " << max_out_degree() << "\n";
}

} // namespace bfs
