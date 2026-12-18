cmake_minimum_required(VERSION 3.20)
project(Sprezzatura LANGUAGES CXX)

# Pilot runtime uses POSIX directory locking and durable rename. No Python or GPU SDK.
if(NOT UNIX)
  message(FATAL_ERROR "The WFPCG1 session currently requires POSIX")
endif()
find_package(Threads REQUIRED)
find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)
if(NOT OPENSSL_VERSION VERSION_LESS 4)
  message(FATAL_ERROR "Require OpenSSL 3.x")
endif()

include(engine/cmake/upstream.cmake)

option(WF_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
option(WF_TSAN "Enable ThreadSanitizer (mutually exclusive with WF_SANITIZE)" OFF)
option(WF_COVERAGE "Enable code coverage instrumentation (gcov/llvm-cov)" OFF)
option(WF_FUZZ "Build parser fuzzing and seeded corpus regression harnesses" OFF)
option(WF_LIBFUZZER "Link fuzz harnesses with Clang libFuzzer runtime" OFF)
option(WF_WERROR "Treat compiler warnings as errors" OFF)
option(WF_HARDEN "Enable compiler and linker memory hardening flags" ON)
option(WF_STRICT_CONVERSIONS "Enable -Wconversion -Wsign-conversion on hardened targets" ON)
option(WF_QUAL "Build the optional bounded CPU spline kernels" OFF)
option(WF_GEOMETRY "Build the opt-in bounded surface and spiral kernels" OFF)
option(WF_CT "Build the opt-in CPU surface-grid sampler" OFF)
option(WF_CUDA "Build the optional CUDA field solver" OFF)

if(WF_SANITIZE AND WF_TSAN)
  message(FATAL_ERROR "WF_SANITIZE and WF_TSAN are mutually exclusive")
endif()

# A full checkout and the C++ source archive build the workflow by default.
# The small WFROWS1 container stages only engine/ and apps/native/.
set(_workflow_default OFF)
if(EXISTS "${WF_GEOMETRY}")
  set(_workflow_default ON)
endif()
option(WF_WORKFLOW "Build the standalone C++ scientific CLI and SDK" ${_workflow_default})

if(WF_CUDA)
  enable_language(CUDA)
endif()

include(CTest)
add_subdirectory(engine)
add_subdirectory(apps/native)
if(WF_WORKFLOW)
  option(WF_FIBRE_QUALITY "Build the offline fibre quality benchmark and tests" OFF)
  if(WF_FIBRE_QUALITY)
    add_subdirectory(benchmarks/fibre_quality)
  endif()
  # find_package(Sprezzatura) gives Sprezzatura::sdk (libsprezzatura, C ABI),
  # Sprezzatura::workflow (C++ engine, static) and Sprezzatura::cpu.
  install(EXPORT SprezzaturaTargets NAMESPACE Sprezzatura::
          DESTINATION lib/cmake/Sprezzatura COMPONENT cpp-sdk)
  configure_file(engine/cmake/SprezzaturaConfig.cmake.in SprezzaturaConfig.cmake @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SprezzaturaConfig.cmake"
          DESTINATION lib/cmake/Sprezzatura COMPONENT cpp-sdk)
endif()
if(BUILD_TESTING)
  add_subdirectory(engine/tests)
endif()
option(WF_NN "Build the native model worker (sprezzatura-nn)" ${_workflow_default})
if(WF_NN)
  add_subdirectory(engine/src/nn)
endif()
if((WF_FUZZ OR WF_LIBFUZZER) AND EXISTS "${PROJECT_SOURCE_DIR}/engine/fuzz/CMakeLists.txt")
  add_subdirectory(engine/fuzz)
endif()
include(engine/backends/cuda/slim/standalone.cmake)
