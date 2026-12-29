#include "bfs/bfs.hpp"
#include "graph/generators.hpp"
#include "graph/graph.hpp"
#include "graph/io.hpp"
#include "test_runner.hpp"

#include <cstdio>
#include <fstream>
#include <string>

using namespace bfs;
using test::check;

void test_csr_undirected() {
    std::vector<Edge> edges = {{0, 1},
                               {1, 0},
                               {0, 1}, // duplicates + reverse
                               {1, 1}, // self-loop
                               {1, 2}};
    Graph g = Graph::from_edges(3, edges, /*directed=*/false);
    check(g.out().validate(), "CSR should be valid");
    check(g.num_vertices() == 3, "expected 3 vertices");
    check(g.num_edges() == 4, "expected 4 directed edges (0-1, 1-0, 1-2, 2-1)");
    check(g.out().degree(0) == 1 && g.out().degree(1) == 2 && g.out().degree(2) == 1, "unexpected degrees");
    check(&g.in() == &g.out(), "undirected graph should reuse out_csr for in()");
}

void test_csr_and_csc_directed() {
    std::vector<Edge> edges = {{0, 1}, {0, 2}, {2, 1}};
    Graph g = Graph::from_edges(3, edges, true);
    check(g.out().validate() && g.in().validate(), "CSR and CSC should be valid");
    check(g.out().degree(0) == 2 && g.out().degree(1) == 0, "unexpected out-degrees");
    check(g.in().degree(0) == 0 && g.in().degree(1) == 2 && g.in().degree(2) == 1, "unexpected in-degrees");
    check(g.coo_edges().size() == 3, "expected 3 COO edges");
}

void test_edgelist_and_binary_io() {
    const std::string txt_path = "test_tmp_snap.txt";
    const std::string bin_path = "test_tmp_snap.bfsbin";

    {
        std::ofstream out(txt_path);
        out << "# SNAP comment\n"
            << "100 200\n"
            << "200 500\n"
            << "500 500\n"
            << "100 200\n";
    }

    Graph g1 = load_edgelist(txt_path, true);
    check(g1.num_vertices() == 3 && g1.num_edges() == 2, "edgelist remap/dedup failed");

    save_binary(g1, bin_path);
    Graph g2 = load_binary(bin_path);
    check(g2.directed == g1.directed, "binary directed flag mismatch");
    check(g2.out().row_ptr == g1.out().row_ptr && g2.out().col_idx == g1.out().col_idx, "binary CSR mismatch");
    check(g2.in().row_ptr == g1.in().row_ptr && g2.in().col_idx == g1.in().col_idx, "binary CSC mismatch");

    std::remove(txt_path.c_str());
    std::remove(bin_path.c_str());
}

void test_generators() {
    check(gen::make_chain(10, false).out().validate(), "chain invalid");
    check(gen::make_star(12, true).out().validate(), "star invalid");
    check(gen::make_grid2d(4, 5).out().validate(), "grid2d invalid");
    check(gen::make_rmat(8, 8, false, 123).out().validate(), "rmat invalid");
}

int main() {
    test::Suite suite;
    suite.run("csr_undirected", test_csr_undirected);
    suite.run("csr_and_csc_directed", test_csr_and_csc_directed);
    suite.run("edgelist_and_binary_io", test_edgelist_and_binary_io);
    suite.run("generators", test_generators);
    return suite.summary();
}
