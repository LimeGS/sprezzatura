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
