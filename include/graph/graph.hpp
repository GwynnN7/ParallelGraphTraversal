#pragma once

#include "graph/types.hpp"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bfs {

// Compressed Sparse Row
struct CSR {
    std::vector<edge_t> row_ptr;   // size = num_vertices + 1
    std::vector<vertex_t> col_idx; // size = num_edges

    edge_t degree(vertex_t u) const { return row_ptr[u + 1] - row_ptr[u]; }

    // Get the index of the first neighbor of `u`
    const vertex_t* neighbors_begin(vertex_t u) const { return col_idx.data() + row_ptr[u]; }

    // Get the index of the last neighbor of `u`
    const vertex_t* neighbors_end(vertex_t u) const { return col_idx.data() + row_ptr[u + 1]; }

    vertex_t num_vertices() const { return row_ptr.empty() ? 0 : static_cast<vertex_t>(row_ptr.size() - 1); }

    edge_t num_edges() const { return static_cast<edge_t>(col_idx.size()); }

    bool validate(const vertex_t num_vertices, const edge_t num_edges, std::string* err = nullptr) const;
};

struct COO {
    std::vector<edge_t> src;
    std::vector<edge_t> dest;
};

class Graph {
  public:
    explicit Graph(CSR out, CSR in = {}, bool directed = false) : out_csr(std::move(out)), in_csc(std::move(in)), n_vertices(out_csr.num_vertices()), n_edges(out_csr.num_edges()), directed(directed) {}

    vertex_t num_vertices() const { return n_vertices; }

    edge_t num_edges() const { return n_edges; }

    bool empty() const { return num_vertices() == 0; }

    bool is_directed() const { return directed; }

    const CSR& out() const { return out_csr; }

    const CSR& in() const { return directed ? in_csc : out_csr; }

    // Lazy COO edge list
    const COO& coo() const;

    // Build CSR (and CSC if directed) from raw edge list
    static Graph from_edges(vertex_t num_vertices, const std::vector<Edge>& raw_edges, bool directed, bool remove_self_loops = true, bool deduplicate = true);

    edge_t max_out_degree() const;
    double avg_out_degree() const;
    void print_summary(std::ostream& os = std::cout, const std::string& name = "") const;

    bool validate() const { return out().validate(n_vertices, n_edges) && (!directed || in().validate(n_vertices, n_edges)); }

  private:
    CSR out_csr;
    CSR in_csc; // only when directed == true
    vertex_t n_vertices = 0;
    edge_t n_edges = 0;
    bool directed = false;

    // Lazy COO cache
    mutable std::optional<COO> coo_cache;
};

} // namespace bfs
