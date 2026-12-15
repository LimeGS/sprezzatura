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
option(WF_SANITIZE "Enable address and undefined behavior sanitizers" OFF)
add_library(wf_cpu STATIC engine/src/solvers/prepared.cpp engine/src/solvers/amg.cpp engine/src/storage/session.cpp)
target_sources(wf_cpu PRIVATE engine/src/solvers/grid.cpp engine/src/solvers/consensus.cpp
  engine/src/solvers/field_system.cpp)
target_compile_features(wf_cpu PUBLIC cxx_std_20)
target_include_directories(wf_cpu PUBLIC engine/include)
target_link_libraries(wf_cpu PRIVATE OpenSSL::Crypto Threads::Threads)
add_executable(sprezzatura-native apps/native/main.cpp)
target_link_libraries(sprezzatura-native PRIVATE wf_cpu)
function(wf_flags target)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
  if(WF_SANITIZE)
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()
wf_flags(wf_cpu)
wf_flags(sprezzatura-native)
install(TARGETS sprezzatura-native RUNTIME DESTINATION bin)
include(CTest)
if(BUILD_TESTING)
  add_executable(grid_test tests/native/grid.cpp)
  target_link_libraries(grid_test PRIVATE wf_cpu)
  wf_flags(grid_test)
  add_test(NAME grid-operators COMMAND grid_test)
  add_test(NAME prepared-cpu COMMAND bash ${CMAKE_SOURCE_DIR}/tests/native.sh
           ${CMAKE_BINARY_DIR} $<TARGET_FILE:sprezzatura-native>)
endif()

option(WF_QUAL "Build the optional bounded CPU spline kernels" OFF)
if(WF_QUAL)
  add_library(wf_qual SHARED components/cli/src/winding_field/native/qual_spline.cpp)
  target_compile_features(wf_qual PUBLIC cxx_std_20)
  wf_flags(wf_qual)
  install(TARGETS wf_qual LIBRARY DESTINATION lib)
endif()

option(WF_GEOMETRY "Build the opt-in bounded surface and spiral kernels" OFF)
if(WF_GEOMETRY)
  add_library(wf_geometry SHARED components/cli/src/winding_field/native/geometry.cpp)
  target_compile_features(wf_geometry PUBLIC cxx_std_20)
  wf_flags(wf_geometry)
  install(TARGETS wf_geometry LIBRARY DESTINATION lib)
endif()

option(WF_CT "Build the opt-in CPU surface-grid sampler" OFF)
if(WF_CT)
  add_library(wf_ct SHARED engine/src/sampling/ct.cpp)
  target_include_directories(wf_ct PUBLIC engine/include)
  target_compile_features(wf_ct PUBLIC cxx_std_20)
  wf_flags(wf_ct)
  install(TARGETS wf_ct LIBRARY DESTINATION lib)
  install(FILES engine/include/wf/ct.h DESTINATION include/wf)
  if(BUILD_TESTING)
    add_executable(ct_test tests/native/ct.cpp)
    target_link_libraries(ct_test PRIVATE wf_ct)
    wf_flags(ct_test)
    add_test(NAME surface-grid COMMAND ct_test)
  endif()
endif()

# The executable and the in-process SDK share the same arithmetic.
set_target_properties(wf_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(wf_solver SHARED
  engine/src/solvers/field.cpp
  engine/src/solvers/blocks.cpp
  engine/src/solvers/schwarz.cpp
  engine/src/solvers/relations.cpp
  engine/src/solvers/global.cpp
  engine/src/solvers/field_preconditioners.cpp
  engine/src/solvers/coarse.cpp
  engine/src/solvers/energy.cpp
  engine/src/solvers/exact.cpp
  engine/src/solvers/plan.cpp
  engine/src/solvers/restrict.cpp
  engine/src/storage/checkpoint.cpp
  engine/src/solvers/binding.cpp
  engine/src/solvers/grid_binding.cpp
  engine/src/solvers/consensus_binding.cpp
  engine/src/solvers/error.cpp)
target_link_libraries(wf_solver PRIVATE wf_cpu OpenSSL::Crypto Threads::Threads)
wf_flags(wf_solver)
install(TARGETS wf_solver LIBRARY DESTINATION lib)
install(FILES engine/include/wf/solver.h engine/include/wf/grid.h engine/include/wf/consensus.h engine/include/wf/field.h engine/include/wf/field_cells.h engine/include/wf/blocks.h
        engine/include/wf/schwarz.h
        engine/include/wf/relations.h
        engine/include/wf/global.h
        engine/include/wf/coarse.h
        engine/include/wf/energy.h
        engine/include/wf/exact.h
        engine/include/wf/plan.h
        engine/include/wf/restrict.h
        engine/include/wf/checkpoint.h
        DESTINATION include/wf)
install(TARGETS wf_cpu ARCHIVE DESTINATION lib)
install(FILES engine/include/wf/prepared.hpp engine/include/wf/grid.hpp engine/include/wf/consensus.hpp
        engine/include/wf/field.hpp
        DESTINATION include/wf)
if(BUILD_TESTING)
  add_executable(device_replay tests/native/device_replay.cpp)
  target_link_libraries(device_replay PRIVATE wf_cpu OpenSSL::Crypto Threads::Threads ${CMAKE_DL_LIBS})
  wf_flags(device_replay)
  add_test(NAME field-device-reference COMMAND device_replay $<TARGET_FILE:wf_solver>)
  add_executable(field_test tests/native/field.cpp)
  target_link_libraries(field_test PRIVATE wf_solver wf_cpu)
  wf_flags(field_test)
  add_test(NAME field-solver COMMAND field_test)
  function(wf_solver_test name label)
    add_executable(${name}_test tests/native/${name}.cpp)
    target_link_libraries(${name}_test PRIVATE wf_solver wf_cpu)
    wf_flags(${name}_test)
    add_test(NAME ${label} COMMAND ${name}_test)
  endfunction()
  wf_solver_test(blocks block-engine)
  wf_solver_test(checkpoint field-checkpoint)
  wf_solver_test(restrict stencil-restrictions)
  wf_solver_test(coarse field-coarse)
  wf_solver_test(energy field-energy)
  wf_solver_test(robust_weights field-robust-weights)
  wf_solver_test(field_cells field-cell-rows)
  target_link_libraries(field_cells_test PRIVATE ${CMAKE_DL_LIBS})
endif()

option(WF_CUDA "Build the optional CUDA field solver" OFF)
if(WF_CUDA)
  enable_language(CUDA)
  add_subdirectory(engine/backends/cuda)
endif()

# A full checkout and the C++ source archive build the workflow by default.
# The small WFROWS1 container stages only engine/ and apps/native/.
set(_workflow_default OFF)
if(EXISTS "${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/native/geometry.cpp")
  set(_workflow_default ON)
endif()
option(WF_WORKFLOW "Build the standalone C++ scientific CLI and SDK" ${_workflow_default})
if(WF_WORKFLOW)
  add_subdirectory(engine/src/workflow)
endif()
option(WF_NN "Build the native model worker (sprezzatura-nn)" ${_workflow_default})
if(WF_NN)
  add_subdirectory(engine/src/nn)
endif()
include(engine/backends/cuda/slim/standalone.cmake)
