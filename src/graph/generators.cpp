#include "graph/generators.hpp"

#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace bfs {
namespace gen {

Graph make_chain(uint32_t n, bool directed) {
    std::vector<Edge> edges;
    if (n > 1) {
        edges.reserve(n - 1);
        // Link one node to the next
        for (uint32_t i = 0; i + 1 < n; ++i) {
            edges.push_back(Edge{i, i + 1});
        }
    }
    return Graph::from_edges(n, edges, directed);
}

Graph make_star(uint32_t n, bool directed) {
    std::vector<Edge> edges;
    if (n > 1) {
        edges.reserve(n - 1);
        // Link each node to the node `0`
        for (uint32_t i = 1; i < n; ++i) {
            edges.push_back(Edge{0, i});
        }
    }
    return Graph::from_edges(n, edges, directed);
}

Graph make_grid2d(uint32_t rows, uint32_t cols) {
    uint32_t n = rows * cols;
    std::vector<Edge> edges;
    edges.reserve(static_cast<size_t>(n) * 2);

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            uint32_t u = r * cols + c;
            // Link each node to the one to the bottom (undirected)
            if (c + 1 < cols) {
                edges.push_back(Edge{u, u + 1});
            }
            // Link each node to the one on the right (undirected)
            if (r + 1 < rows) {
                edges.push_back(Edge{u, u + cols});
            }
        }
    }
    return Graph::from_edges(n, edges, false);
}

Graph make_disconnected_chains(uint32_t comp_size, uint32_t num_components) {
    uint32_t n = comp_size * num_components;
    std::vector<Edge> edges;
    edges.reserve(n);
    // Create `num_components` disconnected chains
    for (uint32_t c = 0; c < num_components; ++c) {
        uint32_t base = c * comp_size;
        for (uint32_t i = 0; i + 1 < comp_size; ++i) {
            edges.push_back(Edge{base + i, base + i + 1});
        }
    }
    return Graph::from_edges(n, edges, false);
}

Graph make_erdos_renyi(uint32_t n, double avg_degree, bool directed, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<VertexId> dist(0, n > 0 ? n - 1 : 0);

    // Define the number of edges to reach
    size_t target_edges = static_cast<size_t>(std::round(static_cast<double>(n) * avg_degree / (directed ? 1.0 : 2.0)));

    std::vector<Edge> edges;
    edges.reserve(target_edges);
    if (n > 1) {
        // Create an edge linking two random nodes
        for (size_t i = 0; i < target_edges; ++i) {
            VertexId u = dist(rng);
            VertexId v = dist(rng);
            if (u != v) {
                edges.push_back(Edge{u, v});
            }
        }
    }
    return Graph::from_edges(n, edges, directed);
}

Graph make_rmat(uint32_t scale, uint32_t edge_factor, bool directed, uint64_t seed) {
    if (scale == 0 || scale > 28) {
        throw std::invalid_argument("R-MAT scale must be in [1, 28]");
    }
    const uint32_t n = 1u << scale;
    const size_t m = static_cast<size_t>(n) * edge_factor;

    // Standard Graph500 R-MAT probabilities: a=0.57, b=0.19, c=0.19, d=0.05
    constexpr double a = 0.57;
    constexpr double ab = 0.57 + 0.19;
    constexpr double abc = 0.57 + 0.19 + 0.19;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<Edge> edges;
    edges.reserve(m);
    for (size_t e = 0; e < m; ++e) {
        VertexId u = 0;
        VertexId v = 0;
        for (uint32_t step = 0; step < scale; ++step) {
            double p = uni(rng);
            VertexId u_bit = 0;
            VertexId v_bit = 0;
            if (p < a) {
                // quadrant (0, 0)
            } else if (p < ab) {
                v_bit = 1; // quadrant (0, 1)
            } else if (p < abc) {
                u_bit = 1; // quadrant (1, 0)
            } else {
                u_bit = 1;
                v_bit = 1; // quadrant (1, 1)
            }
            u = u * 2 + u_bit;
            v = v * 2 + v_bit;
        }
        edges.push_back(Edge{u, v});
    }
    return Graph::from_edges(n, edges, directed);
}

Graph make_from_spec(const std::string& spec, bool directed, uint64_t seed) {
    std::vector<std::string> parts;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ':')) {
        parts.push_back(item);
    }
    if (parts.empty()) {
        throw std::invalid_argument("Empty generator spec");
    }

    const std::string& kind = parts[0];
    if (kind == "chain" && parts.size() == 2) {
        return make_chain(static_cast<uint32_t>(std::stoul(parts[1])), directed);
    }
    if (kind == "star" && parts.size() == 2) {
        return make_star(static_cast<uint32_t>(std::stoul(parts[1])), directed);
    }
    if (kind == "grid" && parts.size() == 2) {
        auto x = parts[1].find('x');
        if (x == std::string::npos) {
            throw std::invalid_argument("grid spec must be grid:<rows>x<cols>");
        }
        uint32_t r = static_cast<uint32_t>(std::stoul(parts[1].substr(0, x)));
        uint32_t c = static_cast<uint32_t>(std::stoul(parts[1].substr(x + 1)));
        return make_grid2d(r, c);
    }
    if (kind == "er" && parts.size() == 3) {
        return make_erdos_renyi(static_cast<uint32_t>(std::stoul(parts[1])), std::stod(parts[2]), directed, seed);
    }
    if (kind == "rmat" && (parts.size() == 2 || parts.size() == 3)) {
        uint32_t scale = static_cast<uint32_t>(std::stoul(parts[1]));
        uint32_t ef = (parts.size() == 3) ? static_cast<uint32_t>(std::stoul(parts[2])) : 16u;
        return make_rmat(scale, ef, directed, seed);
    }

    throw std::invalid_argument("Unknown generator spec '" + spec + "'. Expected: chain:N | star:N | grid:RxC | er:N:deg | rmat:scale[:ef]");
}

} // namespace gen
} // namespace bfs
