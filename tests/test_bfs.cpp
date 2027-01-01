#include "bfs/bfs.hpp"
#include "graph/generators.hpp"
#include "graph/reorder.hpp"
#include "test_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace bfs;
using test::check;

namespace {

void check_distances(const std::string& label, const std::vector<level_t>& expected, const std::vector<level_t>& actual) {
    VerifyReport r = verify_distances(expected, actual);
    if (!r.ok) {
        std::ostringstream oss;
        oss << label << " (" << r.mismatch_count << " mismatches; first at vertex " << r.first_mismatch_vertex << ": expected=" << r.expected << ", actual=" << r.actual << ")";
        check(false, oss.str());
    }
}

void check_result(const std::string& label, const BfsResult& expected, const BfsResult& actual) {
    check_distances(label, expected.distances, actual.distances);
    check(actual.visited_vertices == expected.visited_vertices, label + ": visited_vertices mismatch");
    check(actual.traversed_edges == expected.traversed_edges, label + ": traversed_edges mismatch");
    check(actual.levels == expected.levels, label + ": levels mismatch");
}

// Pick a connected low-degree vertex away from R-MAT's low-ID mega-hubs
// so the traversal produces a realistic small -> huge -> small frontier curve.
vertex_t find_low_degree_source(const Graph& g) {
    for (vertex_t u = g.num_vertices() / 2; u < g.num_vertices(); ++u) {
        edge_t d = g.out().degree(u);
        if (d >= 2 && d <= 8) {
            return u;
        }
    }
    return 0;
}

struct TimingRow {
    std::string name;
    double ms;
    double mteps;
    double speedup;
    uint64_t visited;
    level_t levels;
};

void print_timing_table(const std::string& title, const Graph& g, vertex_t src, const std::vector<TimingRow>& rows) {
    std::cout << "\n  " << title << " (" << g.num_vertices() << " vertices, " << g.num_edges() << " edges, source=" << src << "):\n";
    std::cout << "  " << std::left << std::setw(34) << "algorithm" << std::right << std::setw(10) << "time_ms" << std::setw(10) << "MTEPS" << std::setw(10) << "speedup" << std::setw(10) << "visited" << std::setw(8) << "levels" << "\n";
    std::cout << "  " << std::string(82, '-') << "\n";

    for (const auto& r : rows) {
        std::cout << "  " << std::left << std::setw(34) << r.name << std::right << std::fixed << std::setprecision(3) << std::setw(10) << r.ms << std::setprecision(1) << std::setw(10) << r.mteps << std::setprecision(2) << std::setw(9) << r.speedup << "x" << std::setw(10) << r.visited << std::setw(8) << r.levels << "\n";
    }
}

void check_permutation(const std::string& label, const ReorderedGraph& r) {
    const size_t n = r.graph.num_vertices();
    check(r.new_indices.size() == n && r.old_indices.size() == n, label + ": permutation size mismatch");
    for (size_t i = 0; i < n; ++i) {
        check(r.new_indices[i] < n && r.old_indices[i] < n, label + ": permutation index out of range");
        check(r.old_indices[r.new_indices[i]] == static_cast<vertex_t>(i), label + ": old_indices[new_indices[i]] != i");
        check(r.new_indices[r.old_indices[i]] == static_cast<vertex_t>(i), label + ": new_indices[old_indices[i]] != i");
    }
}

double verify_reordered_and_time_unmap(const std::string& label, const BfsResult& expected, const BfsResult& actual, const ReorderedGraph& r) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<level_t> unmapped = unmap_distances(actual.distances, r);
    const auto t1 = std::chrono::steady_clock::now();

    check_distances(label, expected.distances, unmapped);
    check(actual.visited_vertices == expected.visited_vertices, label + ": visited_vertices mismatch");
    check(actual.traversed_edges == expected.traversed_edges, label + ": traversed_edges mismatch");
    check(actual.levels == expected.levels, label + ": levels mismatch");

    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<vertex_t> find_reachable_sources(const Graph& g, const BfsAlgoEntry& seq, const BfsConfig& cfg, size_t max_count) {
    std::vector<vertex_t> sources;
    const vertex_t n = g.num_vertices();
    if (n == 0 || max_count == 0) {
        return sources;
    }

    const vertex_t step = std::max<vertex_t>(1, n / static_cast<vertex_t>(max_count * 4));
    const uint64_t min_visited = std::max<uint64_t>(2, n / 4);

    for (vertex_t u = 0; u < n && sources.size() < max_count; u += step) {
        if (g.out().degree(u) == 0) {
            continue;
        }
        if (seq.fn(g, u, cfg).visited_vertices >= min_visited) {
            sources.push_back(u);
        }
    }
    if (sources.empty()) {
        sources.push_back(0);
    }
    return sources;
}

std::string format_break_even(double reorder_ms, double saving_ms) {
    if (saving_ms <= 0.0) {
        return "inf";
    }
    const double k = std::ceil(reorder_ms / saving_ms);
    if (k > 1e12) {
        return ">1e12";
    }
    return std::to_string(static_cast<uint64_t>(k));
}

struct ReorderRow {
    std::string name;
    double orig_ms;
    double reord_ms;
    double speedup;
    double unmap_ms;
    size_t runs;
};

void print_reorder_table(const std::string& title, const ReorderedGraph& r, size_t num_sources, bool sort_neighbors, const std::vector<ReorderRow>& rows) {
    std::cout << "\n  " << title << " (" << r.graph.num_vertices() << " vertices, " << r.graph.num_edges() << " edges"
              << ", reorder_ms=" << std::fixed << std::setprecision(3) << r.reorder_ms << ", sort_neighbors=" << (sort_neighbors ? "on" : "off") << ", sources=" << num_sources << "):\n";
    std::cout << "  " << std::left << std::setw(34) << "algorithm" << std::right << std::setw(10) << "orig_ms" << std::setw(10) << "reord_ms" << std::setw(10) << "speedup" << std::setw(10) << "K" << std::setw(12) << "K(+unmap)" << std::setw(6) << "runs" << "\n";
    std::cout << "  " << std::string(92, '-') << "\n";

    for (const auto& row : rows) {
        const std::string k_pure = format_break_even(r.reorder_ms, row.orig_ms - row.reord_ms);
        const std::string k_unmap = format_break_even(r.reorder_ms, row.orig_ms - (row.reord_ms + row.unmap_ms));
        std::cout << "  " << std::left << std::setw(34) << row.name << std::right << std::fixed << std::setprecision(3) << std::setw(10) << row.orig_ms << std::setw(10) << row.reord_ms << std::setprecision(2) << std::setw(9) << row.speedup << "x" << std::setw(10) << k_pure << std::setw(12) << k_unmap << std::setw(6) << row.runs << "\n";
    }
}

void run_reorder_bench(const std::string& title, const Graph& base, const ReorderOptions& opts, const BfsAlgoEntry& seq, const BfsConfig& cfg, size_t num_sources = 8) {
    ReorderedGraph r = reorder_graph(base, opts);
    check_permutation(title, r);

    const std::vector<vertex_t> sources = find_reachable_sources(base, seq, cfg, num_sources);
    std::vector<BfsResult> refs;
    refs.reserve(sources.size());
    for (vertex_t src : sources) {
        refs.push_back(seq.fn(base, src, cfg));
    }

    std::vector<ReorderRow> rows;
    for (const auto& algo : BfsRegistry::instance().all()) {
        try {
            // Warmup; cap very slow kernels (e.g. pull_warp on Grid2D) to 1 run
            BfsResult orig_warm = algo.fn(base, sources[0], cfg);
            BfsResult reord_warm = algo.fn(r.graph, r.new_indices[sources[0]], cfg);

            const bool slow_algo = (orig_warm.elapsed_ms > 200.0 || reord_warm.elapsed_ms > 200.0);
            const size_t runs = slow_algo ? 1 : sources.size();

            double orig_sum_ms = 0.0;
            double reord_sum_ms = 0.0;
            double unmap_sum_ms = 0.0;

            if (slow_algo) {
                if (algo.name != "seq") {
                    check_result(title + " / " + algo.name + " (orig)", refs[0], orig_warm);
                }
                unmap_sum_ms = verify_reordered_and_time_unmap(title + " / " + algo.name + " (reord)", refs[0], reord_warm, r);
                orig_sum_ms = orig_warm.elapsed_ms;
                reord_sum_ms = reord_warm.elapsed_ms;
            } else {
                for (size_t i = 0; i < runs; ++i) {
                    BfsResult orig_res = algo.fn(base, sources[i], cfg);
                    BfsResult reord_res = algo.fn(r.graph, r.new_indices[sources[i]], cfg);
                    if (algo.name != "seq") {
                        check_result(title + " / " + algo.name + " (orig)", refs[i], orig_res);
                    }
                    unmap_sum_ms += verify_reordered_and_time_unmap(title + " / " + algo.name + " (reord)", refs[i], reord_res, r);
                    orig_sum_ms += orig_res.elapsed_ms;
                    reord_sum_ms += reord_res.elapsed_ms;
                }
            }

            const double orig_ms = orig_sum_ms / static_cast<double>(runs);
            const double reord_ms = reord_sum_ms / static_cast<double>(runs);
            const double unmap_ms = unmap_sum_ms / static_cast<double>(runs);
            const double speedup = (reord_ms > 0.0) ? (orig_ms / reord_ms) : 0.0;
            rows.push_back(ReorderRow{algo.name, orig_ms, reord_ms, speedup, unmap_ms, runs});
        } catch (const NotImplementedError&) {
            std::cout << "  [skip] unimplemented algorithm: " << algo.name << "\n";
        }
    }

    print_reorder_table(title, r, sources.size(), opts.sort_neighbors, rows);
}

void check_known_graphs(const BfsAlgoEntry& algo) {
    BfsConfig cfg;

    // 1. Undirected chain: dist(0, i) == i
    {
        constexpr vertex_t nodes = 25;
        Graph g = gen::make_chain(nodes, false);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<level_t> expected(nodes);
        for (vertex_t i = 0; i < nodes; ++i) {
            expected[i] = i;
        }
        check_distances(algo.name + ": undirected chain", expected, res.distances);
    }

    // 2. Directed chain from node 4 (partial reachability) and from sink node 9 (0 outgoing edges)
    {
        constexpr vertex_t nodes = 10;
        constexpr vertex_t start = 4;
        Graph g = gen::make_chain(nodes, true);

        BfsResult res = algo.fn(g, start, cfg);
        std::vector<level_t> expected(nodes, UNVISITED);
        for (vertex_t i = start; i < nodes; ++i) {
            expected[i] = i - start;
        }
        check_distances(algo.name + ": directed chain", expected, res.distances);

        BfsResult sink_res = algo.fn(g, nodes - 1, cfg);
        std::vector<level_t> sink_expected(nodes, UNVISITED);
        sink_expected[nodes - 1] = 0;
        check_distances(algo.name + ": directed chain sink", sink_expected, sink_res.distances);
        check(sink_res.visited_vertices == 1 && sink_res.levels == 1, algo.name + ": directed chain sink stats mismatch");
    }

    // 3. Directed star from hub 0 and from leaf 1 (CSR vs CSC asymmetry)
    {
        constexpr vertex_t nodes = 64;
        Graph g = gen::make_star(nodes, true);

        BfsResult hub_res = algo.fn(g, 0, cfg);
        std::vector<level_t> hub_expected(nodes, 1);
        hub_expected[0] = 0;
        check_distances(algo.name + ": directed star (hub)", hub_expected, hub_res.distances);

        BfsResult leaf_res = algo.fn(g, 1, cfg);
        std::vector<level_t> leaf_expected(nodes, UNVISITED);
        leaf_expected[1] = 0;
        check_distances(algo.name + ": directed star (leaf)", leaf_expected, leaf_res.distances);
    }

    // 4. Large undirected star from leaf 1 (forces single-block SMEM overflow > 4094 elements)
    {
        constexpr vertex_t nodes = 4096;
        Graph g = gen::make_star(nodes, false);
        BfsResult res = algo.fn(g, 1, cfg);
        std::vector<level_t> expected(nodes, 2);
        expected[1] = 0;
        expected[0] = 1;
        check_distances(algo.name + ": large star (leaf -> hub overflow)", expected, res.distances);
    }

    // 5. 2D grid (6x7) from (0, 0): Manhattan distance r + c
    {
        constexpr vertex_t R = 6, C = 7;
        Graph g = gen::make_grid2d(R, C);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<level_t> expected(R * C);
        for (vertex_t r = 0; r < R; ++r) {
            for (vertex_t c = 0; c < C; ++c) {
                expected[r * C + c] = r + c;
            }
        }
        check_distances(algo.name + ": grid 2d", expected, res.distances);
    }

    // 6. Disconnected components: only first component reachable from 0
    {
        constexpr vertex_t nodes = 5;
        constexpr vertex_t components = 3;
        Graph g = gen::make_disconnected_chains(nodes, components);
        BfsResult res = algo.fn(g, 0, cfg);
        std::vector<level_t> expected(nodes * components, UNVISITED);
        for (vertex_t i = 0; i < nodes; ++i) {
            expected[i] = i;
        }
        check_distances(algo.name + ": disconnected", expected, res.distances);
    }
}

void test_all_algos(bool show_timings, bool large_mode, bool run_reorder, bool sort_neighbors) {
    const auto* seq = BfsRegistry::instance().find("seq");
    check(seq != nullptr, "'seq' algorithm not registered");

    BfsConfig cfg;

    // Small/medium random + directed verification graphs
    Graph er_undir = gen::make_erdos_renyi(500, 10.0, false, 101);
    Graph er_dir = gen::make_erdos_renyi(500, 8.0, true, 202);
    Graph rmat_dir = gen::make_rmat(13, 16, true, 303);

    // Larger stress & timing graphs: power-law (low diameter) vs mesh (high diameter)
    const uint32_t rmat_scale = large_mode ? 18 : 16;  // 262K vs 65K vertices
    const vertex_t grid_side = large_mode ? 512 : 256; // 262K (1023 lvls) vs 65K (511 lvls)
    Graph rmat_big = gen::make_rmat(rmat_scale, 16, false, 404);
    Graph grid_big = gen::make_grid2d(grid_side, grid_side);

    const vertex_t rmat_low_src = find_low_degree_source(rmat_big);

    // Sequential reference results
    BfsResult ref_er_undir = seq->fn(er_undir, 0, cfg);
    BfsResult ref_er_dir = seq->fn(er_dir, 0, cfg);
    BfsResult ref_rmat_dir = seq->fn(rmat_dir, 0, cfg);
    BfsResult ref_rmat_big_hub = seq->fn(rmat_big, 0, cfg);
    BfsResult ref_rmat_big_low = seq->fn(rmat_big, rmat_low_src, cfg);
    BfsResult ref_grid_big = seq->fn(grid_big, 0, cfg);

    // Reordering correctness checks
    ReorderOptions er_out_opts;
    er_out_opts.strategy = ReorderStrategy::OutDegree;
    ReorderedGraph er_dir_reord = reorder_graph(er_dir, er_out_opts);
    check_permutation("ER directed OutDegree", er_dir_reord);

    for (ReorderStrategy s : {ReorderStrategy::InDegree, ReorderStrategy::TotalDegree, ReorderStrategy::Shuffled}) {
        ReorderOptions o;
        o.strategy = s;
        o.sort_neighbors = true;
        ReorderedGraph rg = reorder_graph(er_dir, o);
        check_permutation("ER directed strategy check", rg);
        verify_reordered_and_time_unmap("seq: ER directed strategy check", ref_er_dir, seq->fn(rg.graph, rg.new_indices[0], cfg), rg);
    }

    // Warmed-up sequential baselines for speedup
    const double seq_rmat_ms = seq->fn(rmat_big, rmat_low_src, cfg).elapsed_ms;
    const double seq_grid_ms = seq->fn(grid_big, 0, cfg).elapsed_ms;

    std::vector<TimingRow> rmat_rows;
    std::vector<TimingRow> grid_rows;

    auto make_row = [](const std::string& name, const BfsResult& r, double seq_ms) {
        const double ms = r.elapsed_ms;
        const double mteps = (ms > 0.0) ? (static_cast<double>(r.traversed_edges) / (ms * 1e3)) : 0.0;
        const double speedup = (ms > 0.0 && seq_ms > 0.0) ? (seq_ms / ms) : 0.0;
        return TimingRow{name, ms, mteps, speedup, r.visited_vertices, r.levels};
    };

    for (const auto& algo : BfsRegistry::instance().all()) {
        try {
            check_known_graphs(algo);

            if (algo.name != "seq") {
                check_result(algo.name + ": ER undirected", ref_er_undir, algo.fn(er_undir, 0, cfg));
                check_result(algo.name + ": ER directed", ref_er_dir, algo.fn(er_dir, 0, cfg));
                check_result(algo.name + ": R-MAT directed", ref_rmat_dir, algo.fn(rmat_dir, 0, cfg));
                check_result(algo.name + ": R-MAT big (hub src=0)", ref_rmat_big_hub, algo.fn(rmat_big, 0, cfg));
                check_result(algo.name + ": R-MAT big (low-deg src)", ref_rmat_big_low, algo.fn(rmat_big, rmat_low_src, cfg));
                check_result(algo.name + ": Grid2D big", ref_grid_big, algo.fn(grid_big, 0, cfg));

                verify_reordered_and_time_unmap(algo.name + ": ER directed (OutDegree)", ref_er_dir, algo.fn(er_dir_reord.graph, er_dir_reord.new_indices[0], cfg), er_dir_reord);
            }

            if (show_timings) {
                // Already warmed up by verification runs above
                rmat_rows.push_back(make_row(algo.name, algo.fn(rmat_big, rmat_low_src, cfg), seq_rmat_ms));
                grid_rows.push_back(make_row(algo.name, algo.fn(grid_big, 0, cfg), seq_grid_ms));
            } else {
                std::cout << "  verified algorithm: " << algo.name << "\n";
            }

        } catch (const NotImplementedError&) {
            std::cout << "  [skip] unimplemented algorithm: " << algo.name << "\n";
        }
    }

    if (run_reorder) {
        ReorderOptions shuf_opts;
        shuf_opts.strategy = ReorderStrategy::Shuffled;
        shuf_opts.seed = 42;
        Graph rmat_shuf = reorder_graph(rmat_big, shuf_opts).graph;

        ReorderOptions desc_opts;
        desc_opts.strategy = ReorderStrategy::OutDegree;
        desc_opts.algorithm = ReorderAlgorithm::CountingSort;
        desc_opts.sort_neighbors = sort_neighbors;

        run_reorder_bench("Shuffled R-MAT (" + std::to_string(rmat_scale) + ", 16) -> OutDegree", rmat_shuf, desc_opts, *seq, cfg);
        run_reorder_bench("Raw R-MAT (" + std::to_string(rmat_scale) + ", 16) -> OutDegree", rmat_big, desc_opts, *seq, cfg);
        run_reorder_bench("Grid2D (" + std::to_string(grid_side) + "x" + std::to_string(grid_side) + ") -> OutDegree", grid_big, desc_opts, *seq, cfg);
        std::cout << "\n";
    }

    if (show_timings) {
        print_timing_table("R-MAT (" + std::to_string(rmat_scale) + ", 16) [power-law, small-world]", rmat_big, rmat_low_src, rmat_rows);
        print_timing_table("Grid2D (" + std::to_string(grid_side) + "x" + std::to_string(grid_side) + ") [high-diameter]", grid_big, 0, grid_rows);
        std::cout << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    bool show_timings = false;
    bool large_mode = false;
    bool run_reorder = false;
    bool sort_neighbors = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--timings" || arg == "-t") {
            show_timings = true;
        } else if (arg == "--large" || arg == "-l") {
            large_mode = true;
        } else if (arg == "--reorder" || arg == "-r") {
            run_reorder = true;
        } else if (arg == "--sort-neighbors") {
            sort_neighbors = true;
        } else {
            std::cerr << "Usage: " << argv[0] << " [--timings|-t] [--large|-l] [--reorder|-r] [--sort-neighbors]\n";
            return 1;
        }
    }

    test::Suite suite;
    suite.run("all_registered_bfs_algos", [&]() { test_all_algos(show_timings, large_mode, run_reorder, sort_neighbors); });
    return suite.summary();
}