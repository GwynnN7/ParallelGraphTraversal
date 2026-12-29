#pragma once

#include "graph/graph.hpp"

#include <string>

namespace bfs {

// Load text edge-list (SNAP .txt/.edges or Matrix Market .mtx)
Graph load_edgelist(const std::string& path, bool directed = false, bool remove_self_loops = true, bool deduplicate = true);

// Fast compact binary format (.bfsbin) storing prebuilt CSR
void save_binary(const Graph& graph, const std::string& path);
Graph load_binary(const std::string& path);

Graph load_graph(const std::string& path, bool directed = false);

} // namespace bfs
