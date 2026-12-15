# Native model worker: runs the published networks without Python.
# The CPU reference backend needs no GPU. WF_CUDA adds the cuDNN backend when cuDNN is found.
add_library(wf_nn STATIC pth.cpp cpu.cpp profile.cpp layers.cpp backbone.cpp qual.cpp atlas.cpp surface.cpp npz.cpp serve.cpp
  selftest.cpp ../workflow/json.cpp)
target_include_directories(wf_nn PUBLIC ${PROJECT_SOURCE_DIR}/engine/include ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(wf_nn PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(wf_nn PUBLIC OpenSSL::Crypto Threads::Threads)
wf_flags(wf_nn)
# cuDNN 9 and cuBLAS come from the CUDA toolkit or from CUDNN_ROOT.
if(WF_CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_library(WF_CUDNN cudnn HINTS ${CUDNN_ROOT} ${CUDAToolkit_LIBRARY_DIR} PATH_SUFFIXES lib lib64)
  find_path(WF_CUDNN_INCLUDE cudnn.h HINTS ${CUDNN_ROOT} ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES include)
  if(WF_CUDNN AND WF_CUDNN_INCLUDE)
    target_sources(wf_nn PRIVATE cuda.cu)
    target_compile_definitions(wf_nn PUBLIC WF_NN_CUDA)
    target_include_directories(wf_nn PRIVATE ${WF_CUDNN_INCLUDE})
    target_link_libraries(wf_nn PUBLIC ${WF_CUDNN} CUDA::cublas CUDA::cudart)
    set_property(TARGET wf_nn PROPERTY CUDA_STANDARD 20)
    # Optional: the include directory of the cudnn-frontend headers of NVIDIA adds the fused attention of cuDNN.
    set(WF_NN_CUDNN_FRONTEND "" CACHE PATH "Include directory of cudnn-frontend")
    if(WF_NN_CUDNN_FRONTEND)
      target_sources(wf_nn PRIVATE sdpa.cpp)
      set_source_files_properties(sdpa.cpp PROPERTIES
        COMPILE_DEFINITIONS CUDNN_FRONTEND_SKIP_JSON_LIB
        INCLUDE_DIRECTORIES "${WF_NN_CUDNN_FRONTEND};${CUDAToolkit_INCLUDE_DIRS}"
        COMPILE_OPTIONS "-w")
      target_compile_definitions(wf_nn PRIVATE WF_NN_SDPA)
      target_link_libraries(wf_nn PUBLIC CUDA::nvrtc CUDA::cuda_driver ${CMAKE_DL_LIBS})  # the headers compile some kernels at run time
    endif()
    add_executable(sprezzatura-nn-fp8 fp8_probe.cpp)
    target_include_directories(sprezzatura-nn-fp8 PRIVATE ${WF_CUDNN_INCLUDE})
    target_link_libraries(sprezzatura-nn-fp8 PRIVATE ${WF_CUDNN} CUDA::cudart)
    set_target_properties(sprezzatura-nn-fp8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  else()
    message(WARNING "cuDNN was not found: sprezzatura-nn is built without the CUDA backend")
  endif()
endif()

add_executable(sprezzatura-nn main.cpp)
target_link_libraries(sprezzatura-nn PRIVATE wf_nn)
wf_flags(sprezzatura-nn)
set_target_properties(sprezzatura-nn PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
install(TARGETS sprezzatura-nn RUNTIME DESTINATION bin COMPONENT cpp)

if(BUILD_TESTING)
  foreach(mode IN ITEMS "fp32;first" "fp32;last" "bf16;first" "bf16;last")
    list(GET mode 0 precision)
    list(GET mode 1 layout)
    add_test(NAME nn-selftest-${precision}-${layout} COMMAND sprezzatura-nn selftest cpu ${precision} ${layout})
  endforeach()
  add_executable(nn_test ${PROJECT_SOURCE_DIR}/engine/tests/nn.cpp)
  target_link_libraries(nn_test PRIVATE wf_nn)
  wf_flags(nn_test)
  add_test(NAME nn COMMAND nn_test)
endif()
