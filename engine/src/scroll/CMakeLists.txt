# Whole-scroll reconstruction tools promoted from benchmarks/paris4/.
# Core `sprezzatura` keeps zero mandatory CUDA, Eigen, or CHOLMOD dependencies (C-OPS-004).

find_package(OpenMP QUIET)

add_executable(sprezzatura-scroll-pairs fibres_to_r14_pairs.cpp)
target_include_directories(sprezzatura-scroll-pairs PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sprezzatura-scroll-pairs PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sprezzatura-scroll-pairs PRIVATE OpenMP::OpenMP_CXX)
else()
  target_compile_options(sprezzatura-scroll-pairs PRIVATE -Wno-unknown-pragmas)
endif()
target_compile_features(sprezzatura-scroll-pairs PRIVATE cxx_std_20)
target_compile_options(sprezzatura-scroll-pairs PRIVATE -Wall -Wextra $<$<BOOL:${WF_WERROR}>:-Werror>)
set_target_properties(sprezzatura-scroll-pairs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
install(TARGETS sprezzatura-scroll-pairs RUNTIME DESTINATION bin COMPONENT cpp-scroll)

if(BUILD_TESTING)
  add_test(NAME scroll-pairs-selftest COMMAND sprezzatura-scroll-pairs --self-test)
  add_executable(scroll_ingest_test wsm_ridge_ingest_test.cpp)
  target_include_directories(scroll_ingest_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(scroll_ingest_test PRIVATE Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(scroll_ingest_test PRIVATE OpenMP::OpenMP_CXX)
  else()
    target_compile_options(scroll_ingest_test PRIVATE -Wno-unknown-pragmas)
  endif()
  target_compile_features(scroll_ingest_test PRIVATE cxx_std_20)
  target_compile_options(scroll_ingest_test PRIVATE -Wall -Wextra $<$<BOOL:${WF_WERROR}>:-Werror>)
  set_target_properties(scroll_ingest_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME scroll-ingest-manifest COMMAND scroll_ingest_test)
endif()

if(WF_WORKFLOW)
  add_executable(sprezzatura-scroll-audit validate_scroll_physical.cpp)
  target_include_directories(sprezzatura-scroll-audit PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/engine/include")
  target_link_libraries(sprezzatura-scroll-audit PRIVATE wf_workflow OpenSSL::Crypto Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(sprezzatura-scroll-audit PRIVATE OpenMP::OpenMP_CXX)
  else()
    target_compile_options(sprezzatura-scroll-audit PRIVATE -Wno-unknown-pragmas)
  endif()
  target_compile_features(sprezzatura-scroll-audit PRIVATE cxx_std_20)
  target_compile_options(sprezzatura-scroll-audit PRIVATE -Wall -Wextra $<$<BOOL:${WF_WERROR}>:-Werror>)
  set_target_properties(sprezzatura-scroll-audit PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  install(TARGETS sprezzatura-scroll-audit RUNTIME DESTINATION bin COMPONENT cpp-scroll)

  if(BUILD_TESTING)
    add_test(NAME scroll-audit-selftest COMMAND sprezzatura-scroll-audit --self-test)
  endif()
endif()

if(WF_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(sprezzatura-scroll-cuda wsm_ridge_global_cuda.cu)
  target_include_directories(sprezzatura-scroll-cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(sprezzatura-scroll-cuda PRIVATE Threads::Threads)
  set_target_properties(sprezzatura-scroll-cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED YES
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Static
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  if(OpenMP_CXX_FOUND)
    target_compile_options(sprezzatura-scroll-cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra$<$<BOOL:${WF_WERROR}>:,-Werror>,-fopenmp>)
    target_link_libraries(sprezzatura-scroll-cuda PRIVATE ${OpenMP_CXX_LIBRARIES})
  else()
    target_compile_options(sprezzatura-scroll-cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra$<$<BOOL:${WF_WERROR}>:,-Werror>>)
  endif()
  install(TARGETS sprezzatura-scroll-cuda RUNTIME DESTINATION bin COMPONENT cpp-scroll)
endif()

option(WF_SCROLL_CPU "Build optional Eigen3/CHOLMOD CPU reference whole-scroll solver" OFF)
if(WF_SCROLL_CPU)
  find_path(WF_EIGEN_INCLUDE_DIR Eigen/Sparse PATHS /usr/include/eigen3 REQUIRED)
  find_path(WF_SUITESPARSE_INCLUDE_DIR cholmod.h PATHS /usr/include/suitesparse REQUIRED)
  find_library(WF_CHOLMOD_LIBRARY cholmod REQUIRED)
  find_package(OpenMP REQUIRED)
  add_executable(sprezzatura-scroll-cpu wsm_ridge_global.cpp)
  target_include_directories(sprezzatura-scroll-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(sprezzatura-scroll-cpu SYSTEM PRIVATE
    "${WF_EIGEN_INCLUDE_DIR}"
    "${WF_SUITESPARSE_INCLUDE_DIR}")
  target_link_libraries(sprezzatura-scroll-cpu PRIVATE
    "${WF_CHOLMOD_LIBRARY}" OpenMP::OpenMP_CXX Threads::Threads)
  target_compile_features(sprezzatura-scroll-cpu PRIVATE cxx_std_20)
  target_compile_options(sprezzatura-scroll-cpu PRIVATE -Wall -Wextra $<$<BOOL:${WF_WERROR}>:-Werror>)
  set_target_properties(sprezzatura-scroll-cpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  install(TARGETS sprezzatura-scroll-cpu RUNTIME DESTINATION bin COMPONENT cpp-scroll)
endif()
