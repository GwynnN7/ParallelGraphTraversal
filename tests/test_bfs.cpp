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
        Graph g = gen::make_chain(25, /*directed=*/false);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(25);
        for (uint32_t i = 0; i < 25; ++i) {
            expected[i] = i;
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": chain failed");
    }

    // Directed chain from node 4: nodes 0 to 3 must not be visited
    {
        Graph g = gen::make_chain(10, /*directed=*/true);
        BfsResult res = algo.fn(g, 4, cfg);
        std::vector<Distance> expected(10, UNVISITED);
        for (uint32_t i = 4; i < 10; ++i) {
            expected[i] = i - 4;
        }
        check(verify_distances(expected, res.distances).ok, algo.name + ": directed chain failed");
    }

    // Star graph from hub 0: hub=0, all leaves=1
    {
        Graph g = gen::make_star(64, /*directed=*/false);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(64, 1);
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
        check(verify_distances(expected, res.distances).ok, algo.name + ": grid2d failed");
    }

    // Disconnected components: only first component reachable from 0
    {
        Graph g = gen::make_disconnected_chains(5, 3);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<Distance> expected(15, UNVISITED);
        for (uint32_t i = 0; i < 5; ++i) {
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

    for (const auto& algo : BfsRegistry::instance().all()) {
        try {
            check_known_graphs(algo);
            if (algo.name != "seq") {
                check(verify_distances(ref_er_undir.distances, algo.fn(er_undir, 0, cfg).distances).ok, algo.name + ": ER undirected mismatch");
                check(verify_distances(ref_er_dir.distances, algo.fn(er_dir, 0, cfg).distances).ok, algo.name + ": ER directed mismatch");
                check(verify_distances(ref_rmat.distances, algo.fn(rmat, 0, cfg).distances).ok, algo.name + ": R-MAT mismatch");
            }
            std::cout << "  verified algo: " << algo.name << "\n";
        } catch (const NotImplementedError&) {
            std::cout << "  [skip] unimplemented algo: " << algo.name << "\n";
        }
    }
}

int main() {
    test::Suite suite;
    suite.run("all_registered_bfs_algos", test_all_algos);
    return suite.summary();
}
