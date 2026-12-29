#pragma once

#include "graph/types.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace bfs {

// Compressed Sparse Row
struct CSR {
    uint32_t num_vertices = 0;
    uint32_t num_edges = 0;
    std::vector<EdgeOffset> row_ptr; // size = num_vertices + 1
    std::vector<VertexId> col_idx;   // size = num_edges

    EdgeOffset degree(VertexId u) const { return row_ptr[u + 1] - row_ptr[u]; }

    // Get the index of the first neighbor of `u`
    const VertexId* neighbors_begin(VertexId u) const { return col_idx.data() + row_ptr[u]; }

    // Get the index of the last neighbor of `u`
    const VertexId* neighbors_end(VertexId u) const { return col_idx.data() + row_ptr[u + 1]; }

    bool empty() const { return num_vertices == 0; }

    bool validate(std::string* err = nullptr) const;
};

class Graph {
  public:
    bool directed = false;
    CSR out_csr;
    CSR in_csc; // only when directed == true

    uint32_t num_vertices() const { return out_csr.num_vertices; }

    uint32_t num_edges() const { return out_csr.num_edges; }

    const CSR& out() const { return out_csr; }

    const CSR& in() const { return directed ? in_csc : out_csr; }

    // Lazy COO edge list
    const std::vector<Edge>& coo_edges() const;

    // Build CSR (and CSC if directed) from raw edge list
    static Graph from_edges(uint32_t num_vertices, const std::vector<Edge>& raw_edges, bool directed, bool remove_self_loops = true, bool deduplicate = true);

    EdgeOffset max_out_degree() const;
    double avg_out_degree() const;
    void print_summary(std::ostream& os = std::cout, const std::string& name = "") const;

  private:
    // Variables for Lazy COO
    mutable bool coo_ready_ = false;
    mutable std::vector<Edge> coo_cache_;
};

} // namespace bfs
