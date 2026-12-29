#include "graph/io.hpp"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace bfs {

namespace {

// Magic number and version number for the dumps
constexpr char BINARY_MAGIC[8] = {'B', 'F', 'S', 'G', 'R', 'A', 'P', 'H'};
constexpr uint32_t BINARY_VERSION = 1;

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void write_csr(std::ofstream& out, const CSR& csr) {
    out.write(reinterpret_cast<const char*>(&csr.num_vertices), sizeof(csr.num_vertices));
    out.write(reinterpret_cast<const char*>(&csr.num_edges), sizeof(csr.num_edges));
    out.write(reinterpret_cast<const char*>(csr.row_ptr.data()), static_cast<std::streamsize>(csr.row_ptr.size() * sizeof(EdgeOffset)));
    out.write(reinterpret_cast<const char*>(csr.col_idx.data()), static_cast<std::streamsize>(csr.col_idx.size() * sizeof(VertexId)));
}

CSR read_csr(std::ifstream& in) {
    CSR csr;
    // Read the size to allocate memory
    in.read(reinterpret_cast<char*>(&csr.num_vertices), sizeof(csr.num_vertices));
    in.read(reinterpret_cast<char*>(&csr.num_edges), sizeof(csr.num_edges));
    csr.row_ptr.resize(static_cast<size_t>(csr.num_vertices) + 1);
    csr.col_idx.resize(csr.num_edges);
    // Read the data
    in.read(reinterpret_cast<char*>(csr.row_ptr.data()), static_cast<std::streamsize>(csr.row_ptr.size() * sizeof(EdgeOffset)));
    in.read(reinterpret_cast<char*>(csr.col_idx.data()), static_cast<std::streamsize>(csr.col_idx.size() * sizeof(VertexId)));
    if (!in) {
        throw std::runtime_error("Corrupted or truncated binary graph file");
    }
    return csr;
}

} // namespace

Graph load_edgelist(const std::string& path, bool directed, bool remove_self_loops, bool deduplicate) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open graph file: " + path);
    }

    const bool is_mtx = ends_with(path, ".mtx");
    bool mtx_header_consumed = false;

    std::unordered_map<uint64_t, VertexId> id_map;
    std::vector<Edge> edges;
    std::string line;

    // Remap graph ids sequentially to avoid holes in the vertices
    auto get_or_assign = [&](uint64_t raw_id) -> VertexId {
        auto it = id_map.find(raw_id);
        if (it != id_map.end()) {
            return it->second;
        }
        VertexId next_id = static_cast<VertexId>(id_map.size());
        id_map.emplace(raw_id, next_id);
        return next_id;
    };

    while (std::getline(in, line)) {
        // Trim leading whitespace
        size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos) {
            continue;
        }
        if (line[pos] == '#' || line[pos] == '%') {
            continue;
        }

        std::istringstream iss(line.substr(pos));
        if (is_mtx && !mtx_header_consumed) {
            // Matrix Market dimensions line: rows cols nnz
            uint64_t rows = 0, cols = 0, nnz = 0;
            if (iss >> rows >> cols >> nnz) {
                mtx_header_consumed = true;
                edges.reserve(nnz);
                continue;
            }
        }

        uint64_t raw_u = 0, raw_v = 0;
        if (!(iss >> raw_u >> raw_v)) {
            continue;
        }

        VertexId u = get_or_assign(raw_u);
        VertexId v = get_or_assign(raw_v);
        edges.push_back(Edge{u, v});
    }

    return Graph::from_edges(static_cast<uint32_t>(id_map.size()), edges, directed, remove_self_loops, deduplicate);
}

void save_binary(const Graph& graph, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open output binary file: " + path);
    }

    uint32_t directed_flag = graph.directed ? 1u : 0u;
    out.write(BINARY_MAGIC, sizeof(BINARY_MAGIC));
    out.write(reinterpret_cast<const char*>(&BINARY_VERSION), sizeof(BINARY_VERSION));
    out.write(reinterpret_cast<const char*>(&directed_flag), sizeof(directed_flag));

    write_csr(out, graph.out_csr);
    if (graph.directed) {
        write_csr(out, graph.in_csc);
    }

    if (!out) {
        throw std::runtime_error("Failed writing binary graph file: " + path);
    }
}

Graph load_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open binary graph file: " + path);
    }

    char magic[8] = {};
    uint32_t version = 0;
    uint32_t directed_flag = 0;

    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&directed_flag), sizeof(directed_flag));

    if (!in || std::memcmp(magic, BINARY_MAGIC, sizeof(BINARY_MAGIC)) != 0) {
        throw std::runtime_error("Invalid .bfsbin magic header in: " + path);
    }
    if (version != BINARY_VERSION) {
        throw std::runtime_error("Unsupported .bfsbin version in: " + path);
    }

    Graph g;
    g.directed = (directed_flag != 0);
    g.out_csr = read_csr(in);
    if (g.directed) {
        g.in_csc = read_csr(in);
    }
    return g;
}

Graph load_graph(const std::string& path, bool directed) {
    if (ends_with(path, ".bfsbin")) {
        return load_binary(path);
    }
    return load_edgelist(path, directed);
}

} // namespace bfs
