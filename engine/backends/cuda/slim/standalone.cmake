# Native cuDSS is optional and independent of the CUDA field solver.
# This target embeds the same source as the resident GPU comparison.
option(WF_CUDSS "Build the direct CUDA 12 cuDSS SLIM shared library" OFF)
if(WF_CUDSS)
  set(WF_CUDSS_ROOT "" CACHE PATH "cuDSS 1.0.0.35 CUDA 12 installation prefix")
  set(_slim_dir "${CMAKE_CURRENT_LIST_DIR}")
  set(_kernel "${_slim_dir}/../../../../components/cli/src/winding_field/flattening/slim_cuda.cu")
  set(_reduce "${_slim_dir}/reduce.cu")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_kernel}" "${_reduce}")
  file(SHA256 "${_kernel}" _kernel_sha)
  file(SHA256 "${_reduce}" _reduce_sha)
  if(NOT _kernel_sha STREQUAL "5049cd17b41c22314fe96cffd3604ba06e7696ff73ae5e2a047a7c59b9ecdd86"
     OR NOT _reduce_sha STREQUAL "1143e72ec1e22bb08f4b69d8e2ea6981928177ec3ed44eabe88f2b02acb1b484")
    message(FATAL_ERROR "Review the changed SLIM kernels before building the direct CUDA backend")
  endif()
  file(READ "${_kernel}" _source)
  file(READ "${_reduce}" _reduction)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/wf_slim_kernels.h"
    "constexpr char wf_slim_kernels[] = R\"wf_probe(${_source}\n${_reduction})wf_probe\";\n")

  find_package(CUDAToolkit 12.8 REQUIRED)
  if(NOT CUDAToolkit_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "Direct SLIM requires CUDA 12.8 or 12.9")
  endif()
  find_path(WF_CUDSS_INCLUDE_DIR NAMES cudss.h HINTS "${WF_CUDSS_ROOT}"
    PATH_SUFFIXES include include/libcudss/12 REQUIRED)
  find_library(WF_CUDSS_LIBRARY NAMES cudss libcudss.so.1 HINTS "${WF_CUDSS_ROOT}"
    PATH_SUFFIXES lib lib64 lib/12 lib64/12 REQUIRED)
  add_library(wf_cudss SHARED "${_slim_dir}/solver.cpp" "${_slim_dir}/factor.cpp" "${_slim_dir}/step.cpp")
  target_include_directories(wf_cudss PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${WF_CUDSS_INCLUDE_DIR}")
  target_link_libraries(wf_cudss PRIVATE "${WF_CUDSS_LIBRARY}" CUDA::cuda_driver CUDA::nvrtc CUDA::cudart)
  target_compile_features(wf_cudss PRIVATE cxx_std_20)
  wf_flags(wf_cudss)
  install(TARGETS wf_cudss LIBRARY DESTINATION lib COMPONENT cpp-cudss)
endif()
