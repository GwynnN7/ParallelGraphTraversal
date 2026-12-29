#include "bfs/bfs.hpp"
#include "graph/generators.hpp"
#include "test_runner.hpp"

#include <iostream>
#include <vector>

using namespace bfs;
using test::check;

void check_known_graphs(const BfsAlgoEntry& algo) {
    BfsConfig cfg;

    // Undirected chain: dist(0, i) == i
    {
        constexpr int nodes = 25;
        Graph g = gen::make_chain(nodes, false);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(nodes);
        for (uint32_t i = 0; i < nodes; ++i) {
            expected[i] = i;
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": chain failed");
    }

    // Directed chain from node 4: nodes 0 to 3 must not be visited
    {
        constexpr int nodes = 10;
        constexpr int start = 4;
        Graph g = gen::make_chain(nodes, true);
        BfsResult res = algo.fn(g, start, cfg);
        std::vector<Distance> expected(10, UNVISITED);
        for (uint32_t i = start; i < nodes; ++i) {
            expected[i] = i - start;
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": directed chain failed");
    }

    // Star graph from hub 0: hub=0, all leaves=1
    {
        constexpr int nodes = 64;
        Graph g = gen::make_star(nodes, false);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(nodes, 1);
        expected[0] = 0;
        check(verify_distances(expected, res.distances).ok, algo.name + ": star failed");
    }

    // 2D grid (6x7) from (0, 0): Manhattan distance r + c
    {
        constexpr uint32_t R = 6, C = 7;
        Graph g = gen::make_grid2d(R, C);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(R * C);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < C; ++c) {
                expected[r * C + c] = r + c;
            }
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": grid 2d failed");
    }

    // Disconnected components: only first component reachable from 0
    {
        constexpr int nodes = 5;
        constexpr int components = 3;
        Graph g = gen::make_disconnected_chains(nodes, components);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(nodes * components, UNVISITED);
        for (uint32_t i = 0; i < nodes; ++i) {
            expected[i] = i;
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": disconnected failed");
    }
}

void test_all_algos() {
    const auto* seq = BfsRegistry::instance().find("seq");
    check(seq != nullptr, "'seq' algorithm not registered");

    // Reference results from sequential on random graphs
    BfsConfig cfg;
    Graph er_undir = gen::make_erdos_renyi(500, 10.0, false, 101);
    Graph er_dir = gen::make_erdos_renyi(500, 8.0, true, 202);
    Graph rmat = gen::make_rmat(10, 12, false, 303);

    BfsResult ref_er_undir = seq->fn(er_undir, 0, cfg);
    BfsResult ref_er_dir = seq->fn(er_dir, 0, cfg);
    BfsResult ref_rmat = seq->fn(rmat, 0, cfg);

    auto check_random_graphs = [cfg](const BfsAlgoEntry& algo, const Graph& graph, const BfsResult& reference, const std::string& msg) { check(verify_distances(reference.distances, algo.fn(graph, 0, cfg).distances).ok, algo.name + msg); };

    for (const auto& algo : BfsRegistry::instance().all()) {
        try {
            check_known_graphs(algo);
            if (algo.name != "seq") {
                check_random_graphs(algo, er_undir, ref_er_undir, "ER undirected mismatch");
                check_random_graphs(algo, er_dir, ref_er_dir, "ER directed mismatch");
                check_random_graphs(algo, rmat, ref_rmat, "R-MAT mismatch");
            }
            std::cout << "  verified algorithm: " << algo.name << "\n";
        } catch (const NotImplementedError&) {
            std::cout << "  [skip] unimplemented algorithm: " << algo.name << "\n";
        }
    }
}

int main() {
    test::Suite suite;
    suite.run("all_registered_bfs_algos", test_all_algos);
    return suite.summary();
}
