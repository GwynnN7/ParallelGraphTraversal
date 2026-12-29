#pragma once

#include "graph/graph.hpp"

#include <cstdint>
#include <string>

namespace bfs {
namespace gen {

// 0 -> 1 -> 2 -> ... -> (n-1)
Graph make_chain(uint32_t n, bool directed = false);

// Hub 0 connected to 1..(n-1)
Graph make_star(uint32_t n, bool directed = false);

// 2D grid (rows x cols), 4-neighbor connectivity, undirected
Graph make_grid2d(uint32_t rows, uint32_t cols);

// `num_components` disjoint cliques/chains to test unreachable nodes
Graph make_disconnected_chains(uint32_t comp_size, uint32_t num_components);

// Random Erdős–Rényi G(n, m) with m ~= n * avg_degree / (directed ? 1 : 2)
Graph make_erdos_renyi(uint32_t n, double avg_degree, bool directed = false, uint64_t seed = 42);

// Power-law R-MAT graph (Graph500), N = 2^scale, M = N * edge_factor
Graph make_rmat(uint32_t scale, uint32_t edge_factor = 16, bool directed = false, uint64_t seed = 42);

// Parse a CLI generator spec such as:
//   "chain:1000", "star:1000", "grid:100x100", "er:10000:16", "rmat:16:16"
Graph make_from_spec(const std::string& spec, bool directed = false, uint64_t seed = 42);

} // namespace gen
} // namespace bfs
