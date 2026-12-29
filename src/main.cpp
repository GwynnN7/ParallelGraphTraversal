#include "bfs/bfs.hpp"
#include "graph/generators.hpp"
#include "graph/io.hpp"
#include "utils/csv.hpp"
#include "utils/timer.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::cout << "Usage: bfs_bench [options]\n"
              << "  --graph <path>           Load graph (.bfsbin, SNAP .txt, .mtx)\n"
              << "  --gen <spec>             Generate synthetic graph (chain:N | star:N | grid:RxC | er:N:deg | rmat:scale[:ef])\n"
              << "  --directed               Treat graph as directed\n"
              << "  --algo <name>            BFS algorithm to run (default: seq)\n"
              << "  --source <id>            Single source vertex ID (default: 0)\n"
              << "  --num-sources <k>        Run across k random non-isolated sources\n"
              << "  --warmup <w>             Warmup runs per source (default: 1)\n"
              << "  --runs <r>               Timed runs per source (default: 5)\n"
              << "  --verify                 Verify distances against 'seq' oracle\n"
              << "  --omp-threads <n>        OpenMP thread count\n"
              << "  --omp-schedule <sched>   OpenMP schedule: static | dynamic | guided\n"
              << "  --omp-chunk <c>          OpenMP chunk size\n"
              << "  --block-size <b>         CUDA block size (default: 256)\n"
              << "  --csv <path>             Append benchmark rows to CSV file\n"
              << "  --seed <s>               Random seed (default: 42)\n"
              << "  --list-algos             List all registered BFS algorithms\n";
}

std::vector<bfs::VertexId> pick_sources(const bfs::Graph& g, uint32_t k, uint64_t seed) {
    std::vector<bfs::VertexId> candidates;
    candidates.reserve(g.num_vertices());
    for (uint32_t u = 0; u < g.num_vertices(); ++u) {
        // Add as source candidates only nodes connected to something
        if (g.out().degree(u) > 0) {
            candidates.push_back(u);
        }
    }
    if (candidates.empty()) {
        return g.num_vertices() > 0 ? std::vector<bfs::VertexId>{0} : std::vector<bfs::VertexId>{};
    }
    std::mt19937_64 rng(seed);
    std::shuffle(candidates.begin(), candidates.end(), rng);
    if (candidates.size() > k) {
        candidates.resize(k);
    }
    return candidates;
}

} // namespace

int main(int argc, char** argv) {
    std::string graph_path;
    std::string gen_spec;
    std::string algo_name = "seq";
    std::string csv_path;
    bool directed = false;
    bool verify = false;
    bool has_single_source = false;
    bfs::VertexId single_source = 0;
    uint32_t num_sources = 0;
    uint32_t warmup = 1;
    uint32_t runs = 5;
    uint64_t seed = 42;
    bfs::BfsConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return argv[++i];
        };

        try {
            if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else if (arg == "--list-algos") {
                std::cout << "Registered BFS algorithms:\n";
                for (const auto& e : bfs::BfsRegistry::instance().all()) {
                    std::cout << "  " << std::left << std::setw(22) << e.name << " [" << (e.is_gpu ? "GPU" : "CPU") << "] " << e.description << "\n";
                }
                return 0;
            } else if (arg == "--graph") {
                graph_path = need(arg);
            } else if (arg == "--gen") {
                gen_spec = need(arg);
            } else if (arg == "--directed") {
                directed = true;
            } else if (arg == "--algo") {
                algo_name = need(arg);
            } else if (arg == "--source") {
                single_source = static_cast<bfs::VertexId>(std::stoul(need(arg)));
                has_single_source = true;
            } else if (arg == "--num-sources") {
                num_sources = static_cast<uint32_t>(std::stoul(need(arg)));
            } else if (arg == "--warmup") {
                warmup = static_cast<uint32_t>(std::stoul(need(arg)));
            } else if (arg == "--runs") {
                runs = static_cast<uint32_t>(std::stoul(need(arg)));
            } else if (arg == "--verify") {
                verify = true;
            } else if (arg == "--omp-threads") {
                cfg.omp_threads = std::stoi(need(arg));
            } else if (arg == "--omp-schedule") {
                cfg.omp_schedule = need(arg);
            } else if (arg == "--omp-chunk") {
                cfg.omp_chunk = std::stoi(need(arg));
            } else if (arg == "--block-size") {
                cfg.cuda_block_size = static_cast<uint32_t>(std::stoul(need(arg)));
            } else if (arg == "--csv") {
                csv_path = need(arg);
            } else if (arg == "--seed") {
                seed = std::stoull(need(arg));
            } else {
                std::cerr << "Unknown option: " << arg << "\n";
                print_usage();
                return 1;
            }
        } catch (const std::exception& ex) {
            std::cerr << "Argument error: " << ex.what() << "\n";
            return 1;
        }
    }

    if (graph_path.empty() && gen_spec.empty()) {
        std::cerr << "Error: specify either --graph <path> or --gen <spec>\n";
        print_usage();
        return 1;
    }

    const auto* algo = bfs::BfsRegistry::instance().find(algo_name);
    if (!algo) {
        std::cerr << "Error: unknown algorithm '" << algo_name << "'. Use --list-algos to see available options.\n";
        return 1;
    }

    try {
        bfs::Timer io_timer;
        bfs::Graph g = !graph_path.empty() ? bfs::load_graph(graph_path, directed) : bfs::gen::make_from_spec(gen_spec, directed, seed);

        std::string graph_label = !graph_path.empty() ? graph_path : gen_spec;
        g.print_summary(std::cout, graph_label);
        std::cout << "Graph ready in " << std::fixed << std::setprecision(2) << io_timer.elapsed_ms() << " ms\n";

        std::vector<bfs::VertexId> sources;
        if (num_sources > 0) {
            sources = pick_sources(g, num_sources, seed);
        } else {
            sources.push_back(has_single_source ? single_source : 0u);
        }

        std::unique_ptr<bfs::CsvWriter> csv;
        if (!csv_path.empty()) {
            bool file_exists = std::ifstream(csv_path).good();
            csv = std::make_unique<bfs::CsvWriter>(csv_path, file_exists);
            if (!file_exists) {
                csv->write_row({"graph", "vertices", "edges", "directed", "algo", "source", "run", "elapsed_ms", "mteps", "levels", "visited_vertices", "traversed_edges", "omp_threads", "omp_schedule", "omp_chunk", "block_size"});
            }
        }

        for (bfs::VertexId src : sources) {
            if (src >= g.num_vertices()) {
                std::cerr << "Source " << src << " out of range [0, " << g.num_vertices() << ")\n";
                return 1;
            }

            bfs::BfsResult seq;
            if (verify && algo_name != "seq") {
                seq = bfs::bfs_sequential(g, src, cfg);
            }

            // Run the algorithm a few times to warm up the cache
            for (uint32_t w = 0; w < warmup; ++w) {
                (void)algo->fn(g, src, cfg);
            }

            double total_ms = 0.0;
            double total_mteps = 0.0;
            for (uint32_t r = 0; r < runs; ++r) {
                bfs::BfsResult res = algo->fn(g, src, cfg);
                if (verify && algo_name != "seq") {
                    auto rep = bfs::verify_distances(seq.distances, res.distances);
                    if (!rep.ok) {
                        std::cerr << "VERIFICATION FAILED for algo=" << algo_name << " source=" << src << " mismatches=" << rep.mismatch_count << " first_vertex=" << rep.first_mismatch_vertex << " expected=" << rep.expected << " actual=" << rep.actual << "\n";
                        return 2;
                    }
                }
                total_ms += res.elapsed_ms;
                total_mteps += res.mteps();

                if (csv) {
                    csv->write_row({
                        graph_label,
                        std::to_string(g.num_vertices()),
                        std::to_string(g.num_edges()),
                        g.directed ? "1" : "0",
                        algo_name,
                        std::to_string(src),
                        std::to_string(r),
                        std::to_string(res.elapsed_ms),
                        std::to_string(res.mteps()),
                        std::to_string(res.levels),
                        std::to_string(res.visited_vertices),
                        std::to_string(res.traversed_edges),
                        std::to_string(cfg.omp_threads),
                        cfg.omp_schedule,
                        std::to_string(cfg.omp_chunk),
                        std::to_string(cfg.cuda_block_size),
                    });
                }
            }

            std::cout << "algo=" << algo_name << " src=" << src << " avg_ms=" << std::fixed << std::setprecision(3) << (total_ms / runs) << " avg_MTEPS=" << std::setprecision(2) << (total_mteps / runs) << (verify ? " [VERIFIED]" : "") << "\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
