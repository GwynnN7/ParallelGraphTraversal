# Parallel Graph Traversal on GPU (BFS)

Project repository for **Accelerated Computing** (A.A. 2026/2027, University of Pisa).

## Repository Layout

```text
.
├── CMakeLists.txt           # C++17 + OpenMP + CUDA (or HIPIFY for local AMD dev)
├── include/
│   ├── graph/               # Types (uint32_t), CSR/CSC/COO Graph, SNAP/binary I/O, generators
│   ├── bfs/                 # Common BFS interface, algorithm registry, verifier
│   ├── gpu/                 # CUDA error-check macro
│   └── utils/               # WallTimer & CSV writer
├── src/
│   ├── graph/               # Graph CSR/CSC builder, SNAP/MTX parser, binary cache, generators
│   ├── bfs/                 # Registry, stats, distance verifier
│   ├── cpu/                 # Sequential (bfs_seq.cpp) & OpenMP BFS (bfs_omp.cpp)
│   ├── cuda/                # Native CUDA kernels (push/pull naive + optimizations)
│   └── main.cpp             # Benchmark & verification CLI (`bfs_bench`)
├── tools/
│   └── graph_convert.cpp    # Offline converter: SNAP .txt / .mtx -> .bfsbin
├── tests/
│   ├── test_runner.hpp      # Minimal test framework
│   ├── test_graph.cpp       # Graph / I/O / generator unit tests
│   └── test_bfs.cpp         # BFS correctness tests
└── scripts/
    └── plot_results.py      # Starter script for CSV analysis
```

## Building

By default (`-DBFS_GPU_BACKEND=AUTO`):
- On **NVIDIA machines**: detects `nvcc` and compiles `src/cuda/*.cu` natively as CUDA.
- On **AMD ROCm machines**: detects `hipcc` + `hipify-perl`, translates `src/cuda/*.cu` into `build/hipified/`, and compiles for the local AMD GPU.
- CPU-only builds are also supported via `-DBFS_GPU_BACKEND=OFF`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To force a specific backend:
```bash
cmake -S . -B build -DBFS_GPU_BACKEND=CUDA        # on NVIDIA
cmake -S . -B build -DBFS_GPU_BACKEND=HIP_HIPIFY  # on AMD GPU
cmake -S . -B build -DBFS_GPU_BACKEND=OFF         # on CPU
```

## Quick Usage

```bash
# List registered BFS implementations
./build/bfs_bench --list-algos

# Convert a SNAP edge list into a binary CSR/CSC file
./build/graph_convert data/roadNet-CA.txt data/roadNet-CA.bfsbin

# Run & verify a BFS implementation on a synthetic or real graph
./build/bfs_bench --gen rmat:14:16 --algo seq --runs 5 --csv results/bench.csv
./build/bfs_bench --gen rmat:14:16 --algo omp --verify --omp-threads 6 --omp-schedule dynamic
```

## Adding a New BFS Variant

1. Create a new `.cpp` (in `src/cpu/`) or `.cu` (in `src/cuda/`).
2. Implement a function with signature `BfsResult my_bfs(const Graph&, VertexId, const BfsConfig&)`.
3. Register it statically with `BfsAlgoRegistrar("my_algo", "description", is_gpu, my_bfs);`.
4. Add the file to `CPU_ALGO_SOURCES` or `CUDA_SOURCES` in `CMakeLists.txt`.
5. `bfs_bench` and `test_bfs` will pick it up automatically.
