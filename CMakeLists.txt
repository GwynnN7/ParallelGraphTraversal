cmake_minimum_required(VERSION 3.18)
project(parallel_bfs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------
option(BFS_ENABLE_OPENMP "Enable OpenMP for multicore CPU BFS" ON)
set(BFS_GPU_BACKEND "AUTO" CACHE STRING
    "GPU backend: AUTO, CUDA (native NVIDIA), HIP_HIPIFY (local AMD dev via hipify), or OFF")
set_property(CACHE BFS_GPU_BACKEND PROPERTY STRINGS AUTO CUDA HIP_HIPIFY OFF)
set(BFS_HIP_ARCH "" CACHE STRING "Optional AMD GPU target arch (e.g. gfx1032); auto-detected if empty")

# ---------------------------------------------------------------------------
# OpenMP
# ---------------------------------------------------------------------------
if(BFS_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

# ---------------------------------------------------------------------------
# Resolve GPU backend
# ---------------------------------------------------------------------------
set(RESOLVED_GPU_BACKEND "OFF")
if(BFS_GPU_BACKEND STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        set(RESOLVED_GPU_BACKEND "CUDA")
    else()
        find_program(HIPCC_EXECUTABLE hipcc)
        find_program(HIPIFY_EXECUTABLE hipify-perl)
        if(HIPCC_EXECUTABLE AND HIPIFY_EXECUTABLE)
            set(RESOLVED_GPU_BACKEND "HIP_HIPIFY")
        endif()
    endif()
else()
    set(RESOLVED_GPU_BACKEND "${BFS_GPU_BACKEND}")
endif()

message(STATUS "Selected GPU backend: ${RESOLVED_GPU_BACKEND}")

# ---------------------------------------------------------------------------
# Core C++ library
# ---------------------------------------------------------------------------
set(CORE_SOURCES
    src/graph/graph.cpp
    src/graph/io.cpp
    src/graph/generators.cpp
    src/graph/reorder.cpp
    src/bfs/bfs.cpp
)

set(CPU_ALGO_SOURCES
    src/cpu/bfs_seq.cpp
    src/cpu/bfs_omp.cpp
)

add_library(bfs_core STATIC ${CORE_SOURCES})
target_include_directories(bfs_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bfs_core PRIVATE -Wall -Wextra -Wpedantic)

if(BFS_ENABLE_OPENMP)
    target_link_libraries(bfs_core PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(bfs_core PUBLIC BFS_HAS_OPENMP=1)
endif()

# Object library so static algorithm self-registrations are never stripped by the linker
add_library(bfs_cpu_algos OBJECT ${CPU_ALGO_SOURCES})
target_link_libraries(bfs_cpu_algos PUBLIC bfs_core)
target_compile_options(bfs_cpu_algos PRIVATE -Wall -Wextra -Wpedantic)

# ---------------------------------------------------------------------------
# GPU sources
# ---------------------------------------------------------------------------
set(CUDA_SOURCES
    src/cuda/bfs_cuda_push_naive.cu
    src/cuda/bfs_cuda_pull_naive.cu
    src/cuda/bfs_cuda_push_warp.cu
    src/cuda/bfs_cuda_pull_warp.cu
    src/cuda/bfs_cuda_push_frontier.cu
    src/cuda/bfs_cuda_push_frontier_smem.cu
    src/cuda/bfs_cuda_push_frontier_warp.cu
    src/cuda/bfs_cuda_push_frontier_warp_cg.cu
    src/cuda/bfs_cuda_push_frontier_warp_smem.cu
    src/cuda/bfs_cuda_push_frontier_warp_cg_smem.cu
    src/cuda/bfs_cuda_hybrid.cu
    src/cuda/bfs_cuda_edge.cu
)

set(CUDA_HEADERS
    include/gpu/cuda_utils.cuh
)

if(RESOLVED_GPU_BACKEND STREQUAL "CUDA")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()

    add_library(bfs_gpu OBJECT ${CUDA_SOURCES})
    target_include_directories(bfs_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bfs_gpu PUBLIC bfs_core)
    target_compile_definitions(bfs_gpu PUBLIC BFS_HAS_GPU=1 BFS_GPU_IS_CUDA=1)

elseif(RESOLVED_GPU_BACKEND STREQUAL "HIP_HIPIFY")
    find_program(HIPCC_EXECUTABLE hipcc REQUIRED)
    find_program(HIPIFY_EXECUTABLE hipify-perl REQUIRED)

    # Auto-detect local AMD GPU arch if not explicitly provided
    if(NOT BFS_HIP_ARCH)
        find_program(ROCM_AGENT_ENUM rocm_agent_enumerator)
        if(ROCM_AGENT_ENUM)
            execute_process(
                COMMAND ${ROCM_AGENT_ENUM}
                OUTPUT_VARIABLE _rocm_agents
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            string(REGEX MATCH "gfx[0-9a-zA-Z]+" _detected_arch "${_rocm_agents}")
            if(_detected_arch)
                set(BFS_HIP_ARCH "${_detected_arch}")
            endif()
        endif()
    endif()
    message(STATUS "HIPIFY mode enabled (hipcc=${HIPCC_EXECUTABLE}, arch=${BFS_HIP_ARCH})")

    set(HIPIFY_ROOT "${CMAKE_CURRENT_BINARY_DIR}/hipified")
    set(HIPIFY_INCLUDE_DIR "${HIPIFY_ROOT}/include")
    set(HIPIFY_OBJECTS "")

    # 1) Hipify CUDA headers into build/hipified/include/...
    set(HIPIFY_HEADER_OUTPUTS "")
    foreach(_hdr ${CUDA_HEADERS})
        set(_in "${CMAKE_CURRENT_SOURCE_DIR}/${_hdr}")
        set(_out "${HIPIFY_ROOT}/${_hdr}")
        get_filename_component(_out_dir "${_out}" DIRECTORY)
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
            COMMAND ${HIPIFY_EXECUTABLE} "${_in}" > "${_out}"
            DEPENDS "${_in}"
            COMMENT "Hipifying header ${_hdr}"
            VERBATIM
        )
        list(APPEND HIPIFY_HEADER_OUTPUTS "${_out}")
    endforeach()

    # 2) Hipify each .cu -> .hip.cpp and compile with hipcc
    set(_hip_arch_flag "")
    if(BFS_HIP_ARCH)
        set(_hip_arch_flag "--offload-arch=${BFS_HIP_ARCH}")
    endif()

    set(_hip_build_flags "-O2" "-std=c++17")
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(_hip_build_flags "-g" "-O0" "-std=c++17")
    endif()

    foreach(_src ${CUDA_SOURCES})
        get_filename_component(_rel_dir "${_src}" DIRECTORY)
        get_filename_component(_name_we "${_src}" NAME_WE)
        set(_in "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        set(_hip_cpp "${HIPIFY_ROOT}/${_rel_dir}/${_name_we}.hip.cpp")
        set(_obj "${HIPIFY_ROOT}/${_rel_dir}/${_name_we}.hip.o")

        add_custom_command(
            OUTPUT "${_hip_cpp}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${HIPIFY_ROOT}/${_rel_dir}"
            COMMAND ${HIPIFY_EXECUTABLE} "${_in}" > "${_hip_cpp}"
            DEPENDS "${_in}" ${HIPIFY_HEADER_OUTPUTS}
            COMMENT "Hipifying source ${_src}"
            VERBATIM
        )

        add_custom_command(
            OUTPUT "${_obj}"
            COMMAND ${HIPCC_EXECUTABLE} ${_hip_build_flags} ${_hip_arch_flag}
                -DBFS_HAS_GPU=1 -DBFS_GPU_IS_HIP=1
                "-I${HIPIFY_INCLUDE_DIR}"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                -c "${_hip_cpp}" -o "${_obj}"
            DEPENDS "${_hip_cpp}" ${HIPIFY_HEADER_OUTPUTS}
            COMMENT "Compiling hipified ${_name_we}.hip.cpp"
            VERBATIM
        )
        list(APPEND HIPIFY_OBJECTS "${_obj}")
    endforeach()

    # Find ROCm lib dir relative to hipcc
    get_filename_component(_hip_bin_dir "${HIPCC_EXECUTABLE}" DIRECTORY)
    get_filename_component(_hip_root_dir "${_hip_bin_dir}" DIRECTORY)
    find_library(AMD_HIP_LIB amdhip64 HINTS "${_hip_root_dir}/lib" "${_hip_root_dir}/lib64" REQUIRED)

    add_custom_target(bfs_gpu_build DEPENDS ${HIPIFY_OBJECTS})
    add_library(bfs_gpu INTERFACE)
    add_dependencies(bfs_gpu bfs_gpu_build)
    target_sources(bfs_gpu INTERFACE ${HIPIFY_OBJECTS})
    target_link_libraries(bfs_gpu INTERFACE bfs_core "${AMD_HIP_LIB}")
    target_compile_definitions(bfs_gpu INTERFACE BFS_HAS_GPU=1 BFS_GPU_IS_HIP=1)
endif()

# Helper to link executables against core + CPU algos + optional GPU algos
function(bfs_link_libs target_name)
    target_link_libraries(${target_name} PRIVATE bfs_cpu_algos bfs_core)
    if(TARGET bfs_gpu)
        target_link_libraries(${target_name} PRIVATE bfs_gpu)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------
add_executable(bfs_bench src/main.cpp)
bfs_link_libs(bfs_bench)

add_executable(graph_convert tools/graph_convert.cpp)
target_link_libraries(graph_convert PRIVATE bfs_core)

# ---------------------------------------------------------------------------
# Minimal unit test executables
# ---------------------------------------------------------------------------
enable_testing()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_graph.cpp")
    add_executable(test_graph tests/test_graph.cpp)
    target_link_libraries(test_graph PRIVATE bfs_core)
    add_test(NAME test_graph COMMAND test_graph)
endif()

add_executable(test_bfs tests/test_bfs.cpp)
bfs_link_libs(test_bfs)
add_test(NAME test_bfs COMMAND test_bfs --timings)
