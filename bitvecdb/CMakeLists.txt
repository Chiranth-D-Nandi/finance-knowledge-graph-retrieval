cmake_minimum_required(VERSION 3.16)
project(bitvecdb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BITVECDB_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(BITVECDB_PORTABLE "Disable -march=native for portable builds" OFF)
option(BITVECDB_BUILD_PYTHON "Build pybind11 Python extension module" ON)

add_library(bitvecdb_core STATIC
    src/vfs.cpp
    src/wal.cpp
    src/snapshot.cpp
    src/simd_kernels.cpp
    src/metadata_index.cpp
    src/hnsw_acorn.cpp
    src/bm25.cpp
    src/bitemporal_graph.cpp
    src/bitvec_engine.cpp
)

target_include_directories(bitvecdb_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(bitvecdb_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(bitvecdb_core PRIVATE -Wall -Wextra -Wpedantic)

if(NOT BITVECDB_PORTABLE)
    if(MSVC)
        target_compile_options(bitvecdb_core PUBLIC /O2 /arch:AVX2)
    else()
        target_compile_options(bitvecdb_core PUBLIC -O3 -mavx2 -mfma)
    endif()
else()
    if(NOT MSVC)
        target_compile_options(bitvecdb_core PUBLIC -O3)
    endif()
endif()

if(BITVECDB_ENABLE_ASAN AND NOT MSVC)
    target_compile_options(bitvecdb_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(bitvecdb_core PUBLIC -fsanitize=address,undefined)
endif()

if(WIN32)
    target_link_libraries(bitvecdb_core PUBLIC ws2_32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(bitvecdb_core PUBLIC Threads::Threads)
endif()

# Unit test & crash consistency binaries (zero external dependency lightweight test harness)
add_executable(test_engine_unit tests/test_engine_unit.cpp)
target_link_libraries(test_engine_unit PRIVATE bitvecdb_core)

add_executable(test_crash_consistency tests/test_crash_consistency.cpp)
target_link_libraries(test_crash_consistency PRIVATE bitvecdb_core)

add_executable(bitvecdb_bench tests/bitvecdb_bench.cpp)
target_link_libraries(bitvecdb_bench PRIVATE bitvecdb_core)

if(BITVECDB_BUILD_PYTHON)
    set(Python3_FIND_STRATEGY LOCATION)
    find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
    if(NOT Python3_FOUND)
        find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    endif()
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        find_package(pybind11 CONFIG REQUIRED)
    endif()

    pybind11_add_module(_bitvecdb bindings/pybind_module.cpp)
    target_link_libraries(_bitvecdb PRIVATE bitvecdb_core)
    target_compile_options(_bitvecdb PRIVATE -Wall -Wextra)
    if(MINGW)
        # Statically link MinGW runtime & winpthread so _bitvecdb loads in Python without external DLL paths
        target_link_options(_bitvecdb PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
    endif()
endif()
