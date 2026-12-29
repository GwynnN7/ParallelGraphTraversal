#pragma once

#include "graph/graph.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace bfs {

// Throw a dedicated error that skips the test for unimplemented algorithms
class NotImplementedError : public std::runtime_error {
  public:
    explicit NotImplementedError(const std::string& algo_name) : std::runtime_error("BFS algorithm '" + algo_name + "' is not implemented yet") {}
};

// Shared configuration of BFS across algorithms
struct BfsConfig {
    int omp_threads = 0;                 // 0 = OpenMP default
    int omp_chunk = 0;                   // 0 = default chunk
    std::string omp_schedule = "static"; // static | dynamic | guided
    uint32_t cuda_block_size = 256;
};

// Shared results for BFS algorithms
struct BfsResult {
    std::vector<Distance> distances;
    double elapsed_ms = 0.0; // traversal time
    uint32_t levels = 0;     // max distance + 1
    uint64_t visited_vertices = 0;
    uint64_t traversed_edges = 0;

    // Million Traversed Edges Per Second metric
    double mteps() const {
        if (elapsed_ms <= 0.0) {
            return 0.0;
        }
        return (static_cast<double>(traversed_edges) / (elapsed_ms * 1e-3)) / 1e6;
    }
};

// Populate results starting from Distances
void fill_stats(const Graph& graph, BfsResult& result);

// Utilites to quickly verified algorithm's results
struct VerifyReport {
    bool ok = true;
    size_t mismatch_count = 0;
    VertexId first_mismatch_vertex = INVALID_VERTEX;
    Distance expected = UNVISITED;
    Distance actual = UNVISITED;
};

VerifyReport verify_distances(const std::vector<Distance>& expected, const std::vector<Distance>& actual);

// Utilities for registering the algorithms dynamically
using BfsFunc = std::function<BfsResult(const Graph&, VertexId, const BfsConfig&)>;

struct BfsAlgoEntry {
    std::string name;
    std::string description;
    bool is_gpu = false;
    BfsFunc fn;
};

class BfsRegistry {
  public:
    static BfsRegistry& instance();

    void register_algorithm(BfsAlgoEntry entry);
    const BfsAlgoEntry* find(const std::string& name) const;

    const std::vector<BfsAlgoEntry>& all() const { return entries_; }

  private:
    std::vector<BfsAlgoEntry> entries_;
};

// Helper for static self-registration in each algorithm .cpp / .cu file
struct BfsAlgoRegistrar {
    BfsAlgoRegistrar(std::string name, std::string description, bool is_gpu, BfsFunc fn) { BfsRegistry::instance().register_algorithm(BfsAlgoEntry{std::move(name), std::move(description), is_gpu, std::move(fn)}); }
};

// Reference sequential
BfsResult bfs_sequential(const Graph& graph, VertexId source, const BfsConfig& cfg = {});

} // namespace bfs
