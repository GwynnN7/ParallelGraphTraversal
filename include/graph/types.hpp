#pragma once

#include <cstdint>
#include <limits>

namespace bfs {

using vertex_t = uint32_t;
using edge_t = uint32_t;
using level_t = uint32_t;

constexpr level_t UNVISITED = std::numeric_limits<level_t>::max();
constexpr vertex_t INVALID_VERTEX = std::numeric_limits<vertex_t>::max();

struct Edge {
    vertex_t src;
    vertex_t dst;
};

} // namespace bfs
