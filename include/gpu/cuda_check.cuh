#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>

namespace bfs {
namespace gpu {

// Helper to catch and print any cuda error during execution
inline void check_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "GPU error at " << file << ":" << line << " in '" << expr
            << "': " << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

} // namespace gpu
} // namespace bfs

#define CUDA_CHECK(expr) ::bfs::gpu::check_cuda_error((expr), #expr, __FILE__, __LINE__)
