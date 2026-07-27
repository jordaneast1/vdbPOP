cmake_minimum_required(VERSION 3.24)

# Auto-detect a local vcpkg install (used for SampleVDBPOP's OpenVDB/NanoVDB
# dependency) so `cmake -B build` works with no extra flags on this machine.
# Must be set before project(). Override with -DCMAKE_TOOLCHAIN_FILE=... if
# vcpkg lives somewhere else.
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE AND EXISTS "C:/vcpkg/scripts/buildsystems/vcpkg.cmake")
    set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")
endif()

# Prefer the newest installed CUDA toolkit over whatever CUDA_PATH/PATH
# happens to default to. On this machine CUDA_PATH points at an older
# toolkit (12.1) whose nvcc rejects newer MSVC toolsets (host_config.h's
# version check) - the newest installed toolkit is the one most likely to
# support the currently installed MSVC. Must be set before project().
# Override with -DCMAKE_CUDA_COMPILER=... to pin a specific toolkit.
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    file(GLOB _cudaToolkitDirs "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*")
    if(_cudaToolkitDirs)
        list(SORT _cudaToolkitDirs COMPARE NATURAL)
        list(GET _cudaToolkitDirs -1 _newestCudaToolkitDir)
        if(EXISTS "${_newestCudaToolkitDir}/bin/nvcc.exe")
            set(CMAKE_CUDA_COMPILER "${_newestCudaToolkitDir}/bin/nvcc.exe" CACHE STRING "CUDA compiler")
        endif()
    endif()
endif()

project(CudaPOP LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Single-config generators (Ninja, NMake Makefiles - what VS Code's CMake
# Tools extension uses by default) need a build type; default to Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# TouchDesigner is 64-bit only.
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "TouchDesigner plugins must be built 64-bit (x64).")
endif()

# GPU architectures to build for. Override on the configure line with
# -DCMAKE_CUDA_ARCHITECTURES="80;86;89" to target only your own GPU(s)
# for much faster builds during development.
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 50 60 70 75 80 86 89 90)
endif()

# NanoVDB's CUDA-side GridHandle/checksum machinery (pulled in transitively
# by <nanovdb/GridHandle.h> once compiled with nvcc) uses __host__ __device__
# lambdas, which nvcc refuses to compile without this flag.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)

find_package(CUDAToolkit REQUIRED)

add_library(CudaPOP SHARED
    CudaPOP.cpp
    kernel.cu
    CudaPOP.h
    CPlusPlus_Common.h
    POP_CPlusPlusBase.h
)

target_include_directories(CudaPOP PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(CudaPOP PRIVATE
    CUDA::cudart
    opengl32
)

set_target_properties(CudaPOP PROPERTIES
    PREFIX ""
    SUFFIX ".dll"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_SEPARABLE_COMPILATION ON
)

if(MSVC)
    target_compile_definitions(CudaPOP PRIVATE WIN32 WIN64 _CONSOLE)
endif()

# After a successful build, copy the plugin into TouchDesigner's Plugins
# folder so it's picked up next time TouchDesigner (re)scans for custom OPs.
# Override with -DTD_PLUGIN_DIR=... to point at a different install location.
if(WIN32)
    set(TD_PLUGIN_DIR "$ENV{USERPROFILE}/Documents/Derivative/Plugins/CudaPOP" CACHE PATH
        "TouchDesigner Plugins folder to copy the built DLL into")

    add_custom_command(TARGET CudaPOP POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TD_PLUGIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:CudaPOP>" "${TD_PLUGIN_DIR}"
        COMMENT "Copying $<TARGET_FILE_NAME:CudaPOP> to ${TD_PLUGIN_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# SampleVDBPOP - reads a .vdb file (OpenVDB), converts each grid to a
# device-resident NanoVDB grid, and emits one point per active voxel of a
# chosen "position" grid with every grid in the file as a point attribute.
# ---------------------------------------------------------------------------
find_package(OpenVDB CONFIG REQUIRED)

add_library(SampleVDBPOP SHARED
    SampleVDBPOP.cpp
    SampleVDBKernel.cu
    SampleVDBPOP.h
    CPlusPlus_Common.h
    POP_CPlusPlusBase.h
)

target_include_directories(SampleVDBPOP PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(SampleVDBPOP PRIVATE
    CUDA::cudart
    OpenVDB::openvdb
)

set_target_properties(SampleVDBPOP PROPERTIES
    PREFIX ""
    SUFFIX ".dll"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_SEPARABLE_COMPILATION ON
    # Its own output directory (separate from CudaPOP's) so the runtime DLLs
    # vcpkg deposits alongside it (openvdb.dll, tbb12.dll, blosc.dll, etc. -
    # SampleVDBPOP.dll won't load in TouchDesigner without them next to it)
    # can be copied to the Plugins folder as a whole, without also sweeping
    # up CudaPOP.dll.
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/SampleVDBPOP"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/SampleVDBPOP"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/SampleVDBPOP"
)

if(MSVC)
    target_compile_definitions(SampleVDBPOP PRIVATE WIN32 WIN64 _CONSOLE)
    # SampleVDBPOP.cpp instantiates convertTypedToHost/convertVec3ToHostQuantized
    # across many OpenVDB source types x NanoVDB destination build types (float/
    # Fp8/Fp4), which pushed the object file's section count past MSVC's default
    # COFF limit (C1128).
    target_compile_options(SampleVDBPOP PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
endif()

if(WIN32)
    set(SAMPLEVDBPOP_PLUGIN_DIR "$ENV{USERPROFILE}/Documents/Derivative/Plugins/SampleVDBPOP" CACHE PATH
        "TouchDesigner Plugins folder to copy the built SampleVDBPOP DLL into")

    add_custom_command(TARGET SampleVDBPOP POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SAMPLEVDBPOP_PLUGIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_FILE_DIR:SampleVDBPOP>" "${SAMPLEVDBPOP_PLUGIN_DIR}"
        COMMENT "Copying SampleVDBPOP and its runtime DLLs to ${SAMPLEVDBPOP_PLUGIN_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Standalone CPU test tools (not part of the plugin, not loaded by
# TouchDesigner). Let the OpenVDB/NanoVDB conversion path be sanity-checked
# from the command line without needing TouchDesigner running.
# ---------------------------------------------------------------------------
add_executable(make_test_vdb tools/make_test_vdb.cpp)
target_link_libraries(make_test_vdb PRIVATE OpenVDB::openvdb)

add_executable(vdb_load_test tools/vdb_load_test.cpp SampleVDBKernel.cu)
target_link_libraries(vdb_load_test PRIVATE OpenVDB::openvdb CUDA::cudart)
