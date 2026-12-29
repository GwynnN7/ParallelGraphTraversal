#pragma once

#include <cstdint>
#include <limits>

namespace bfs {

using VertexId = uint32_t;
using EdgeOffset = uint32_t;
using Distance = uint32_t;

constexpr Distance UNVISITED = std::numeric_limits<Distance>::max();
constexpr VertexId INVALID_VERTEX = std::numeric_limits<VertexId>::max();

struct Edge {
    VertexId src;
    VertexId dst;
};

} // namespace bfs
