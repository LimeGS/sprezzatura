add_library(wf_cuda SHARED field.cu)
target_link_libraries(wf_cuda PRIVATE wf_cpu)
set_target_properties(wf_cuda PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS OFF
  CUDA_RUNTIME_LIBRARY Static
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(wf_cuda PRIVATE
  --fmad=false -Xcompiler=-ffp-contract=off -Xcompiler=-fno-fast-math)
if(WF_SANITIZE)
  target_compile_options(wf_cuda PRIVATE -Xcompiler=-fsanitize=address
    -Xcompiler=-fsanitize=undefined -Xcompiler=-fno-omit-frame-pointer)
  target_link_options(wf_cuda PRIVATE -fsanitize=address,undefined)
endif()
install(TARGETS wf_cuda LIBRARY DESTINATION lib COMPONENT cpp-cuda)

# Optional GPU surface extraction, sheet-lock, rasterization, LBVH overlap,
# LSCM, fibre-SLIM, and mixed-precision SLIM plugin (loaded dynamically via dlopen;
# zero compile-time or link-time CUDA dependency in core sprezzatura engine).
find_package(CUDAToolkit REQUIRED)
add_library(wf_surface_cuda SHARED
  surface/gpu_overlap.cu
  surface/gpu_flattening.cu
  surface/gpu_extraction.cu)
target_include_directories(wf_surface_cuda PRIVATE
  "${PROJECT_SOURCE_DIR}/engine/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/surface")
target_link_libraries(wf_surface_cuda PRIVATE
  CUDA::cusolver
  CUDA::cusparse
  ${CMAKE_DL_LIBS})
set_target_properties(wf_surface_cuda PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS OFF
  CUDA_RUNTIME_LIBRARY Static
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(wf_surface_cuda PRIVATE
  -Xcompiler=-Wno-deprecated-declarations)
if(WF_SANITIZE)
  target_compile_options(wf_surface_cuda PRIVATE -Xcompiler=-fsanitize=address
    -Xcompiler=-fsanitize=undefined -Xcompiler=-fno-omit-frame-pointer)
  target_link_options(wf_surface_cuda PRIVATE -fsanitize=address,undefined)
endif()
install(TARGETS wf_surface_cuda LIBRARY DESTINATION lib COMPONENT cpp-cuda)
install(FILES "${PROJECT_SOURCE_DIR}/engine/include/wf/surface_cuda.h"
  DESTINATION include/wf COMPONENT cpp-cuda)
