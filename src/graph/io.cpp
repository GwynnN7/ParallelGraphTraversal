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

void write_csr(const CSR& csr, std::ofstream& out) {
    const vertex_t n = csr.num_vertices();
    const edge_t m = csr.num_edges();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(&m), sizeof(m));
    out.write(reinterpret_cast<const char*>(csr.row_ptr.data()), static_cast<std::streamsize>(csr.row_ptr.size() * sizeof(edge_t)));
    out.write(reinterpret_cast<const char*>(csr.col_idx.data()), static_cast<std::streamsize>(csr.col_idx.size() * sizeof(vertex_t)));
}

CSR read_csr(vertex_t expected_n, edge_t expected_m, std::ifstream& in) {
    vertex_t n = 0;
    edge_t m = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    in.read(reinterpret_cast<char*>(&m), sizeof(m));
    if (!in || n != expected_n || m != expected_m) {
        throw std::runtime_error("Bad binary graph file");
    }
    CSR csr;
    csr.row_ptr.resize(static_cast<size_t>(n) + 1);
    csr.col_idx.resize(m);
    in.read(reinterpret_cast<char*>(csr.row_ptr.data()), static_cast<std::streamsize>(csr.row_ptr.size() * sizeof(edge_t)));
    in.read(reinterpret_cast<char*>(csr.col_idx.data()), static_cast<std::streamsize>(csr.col_idx.size() * sizeof(vertex_t)));
    if (!in) {
        throw std::runtime_error("Bad binary graph file");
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

    std::unordered_map<uint64_t, vertex_t> id_map;
    std::vector<Edge> edges;
    std::string line;

    // Remap graph ids sequentially to avoid holes in the vertices
    auto get_id = [&](uint64_t raw_id) -> vertex_t {
        auto it = id_map.find(raw_id);
        if (it != id_map.end()) {
            return it->second;
        }
        vertex_t next_id = static_cast<vertex_t>(id_map.size());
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

        vertex_t u = get_id(raw_u);
        vertex_t v = get_id(raw_v);
        edges.push_back(Edge{u, v});
    }

    return Graph::from_edges(static_cast<vertex_t>(id_map.size()), edges, directed, remove_self_loops, deduplicate);
}

void save_binary(const Graph& graph, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open output binary file: " + path);
    }

    uint32_t directed_flag = graph.is_directed() ? 1u : 0u;
    out.write(BINARY_MAGIC, sizeof(BINARY_MAGIC));
    out.write(reinterpret_cast<const char*>(&BINARY_VERSION), sizeof(BINARY_VERSION));
    const vertex_t nv = graph.num_vertices();
    const edge_t ne = graph.num_edges();
    out.write(reinterpret_cast<const char*>(&nv), sizeof(nv));
    out.write(reinterpret_cast<const char*>(&ne), sizeof(ne));
    out.write(reinterpret_cast<const char*>(&directed_flag), sizeof(directed_flag));

    write_csr(graph.out(), out);
    if (graph.is_directed()) {
        write_csr(graph.in(), out);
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
    vertex_t num_vertices = 0;
    edge_t num_edges = 0;
    uint32_t directed_flag = 0;

    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&num_vertices), sizeof(num_vertices));
    in.read(reinterpret_cast<char*>(&num_edges), sizeof(num_edges));
    in.read(reinterpret_cast<char*>(&directed_flag), sizeof(directed_flag));

    if (!in || std::memcmp(magic, BINARY_MAGIC, sizeof(BINARY_MAGIC)) != 0) {
        throw std::runtime_error("Invalid .bfsbin magic header in: " + path);
    }
    if (version != BINARY_VERSION) {
        throw std::runtime_error("Unsupported .bfsbin version in: " + path);
    }

    CSR out = read_csr(num_vertices, num_edges, in);
    if (directed_flag == 0) {
        return Graph(std::move(out));
    }
    CSR in_csc = read_csr(num_vertices, num_edges, in);
    return Graph(std::move(out), std::move(in_csc), true);
}

Graph load_graph(const std::string& path, bool directed) {
    if (ends_with(path, ".bfsbin")) {
        return load_binary(path);
    }
    return load_edgelist(path, directed);
}

} // namespace bfs
