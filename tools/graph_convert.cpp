#include "graph/io.hpp"
#include "utils/timer.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: graph_convert <input.txt|.mtx> <output.bfsbin> [--directed]\n";
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];
    bool directed = false;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--directed") {
            directed = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 1;
        }
    }

    try {
        bfs::Timer timer;
        std::cout << "Loading edge list from " << input_path << "...\n";
        bfs::Graph g = bfs::load_edgelist(input_path, directed);
        double load_ms = timer.elapsed_ms();
        g.print_summary(std::cout, input_path);
        std::cout << "Parsed & built CSR/CSC in " << load_ms << " ms\n";

        timer.start();
        bfs::save_binary(g, output_path);
        std::cout << "Saved binary graph to " << output_path << " in " << timer.elapsed_ms() << " ms\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
