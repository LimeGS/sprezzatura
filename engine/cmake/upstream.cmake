# Native C++ and CUDA kernels.
set(WF_KERNEL_DIR "${PROJECT_SOURCE_DIR}/engine/src/kernels")
set(WF_QUAL_SPLINE "${WF_KERNEL_DIR}/qual_spline.cpp")
set(WF_GEOMETRY "${WF_KERNEL_DIR}/geometry.cpp")
set(WF_PREDICATES "${WF_KERNEL_DIR}/predicates.cpp")
set(WF_SLIM_CUDA "${PROJECT_SOURCE_DIR}/engine/backends/cuda/slim/slim_cuda.cu")

function(wf_flags target)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  # A mixed target compiles each source with its own driver. NVCC parses
  # -Werror itself, and its generated host stubs use GNU line markers.
  set(nvcc "$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>")
  set(host "$<${nvcc}:-Xcompiler=>")
  target_compile_options(${target} PRIVATE
    "${host}-Wall" "${host}-Wextra" "$<$<NOT:${nvcc}>:-Wpedantic>" "${host}-Wformat=2"
    "${host}-fno-fast-math" "${host}-ffp-contract=off")
  if(WF_WERROR)
    target_compile_options(${target} PRIVATE "${host}-Werror" "$<${nvcc}:-Werror=all-warnings>")
    # GCC (libstdc++ <regex>) emits false-positive -Wmaybe-uninitialized under optimization/ASan.
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-Wno-error=maybe-uninitialized>")
  endif()
  get_target_property(_wf_target_type ${target} TYPE)
  set(_wf_linkable TRUE)
  if(_wf_target_type STREQUAL "STATIC_LIBRARY" OR _wf_target_type STREQUAL "OBJECT_LIBRARY")
    set(_wf_linkable FALSE)
  endif()
  if(WF_HARDEN)
    target_compile_options(${target} PRIVATE "${host}-fstack-protector-strong" -D_GLIBCXX_ASSERTIONS)
    if(NOT WF_SANITIZE AND NOT WF_TSAN)
      target_compile_options(${target} PRIVATE
        "$<$<AND:$<PLATFORM_ID:Linux>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=3>")
    endif()
    if(_wf_linkable)
      target_link_options(${target} PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,-z,relro,-z,now>")
    endif()
  endif()
  if(WF_SANITIZE)
    # NVCC splits comma-separated -Xcompiler values into separate flags.
    target_compile_options(${target} PRIVATE
      "${host}-fsanitize=address" "${host}-fsanitize=undefined" "${host}-fno-omit-frame-pointer")
    if(_wf_linkable)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
  endif()
  if(WF_TSAN)
    target_compile_options(${target} PRIVATE "${host}-fsanitize=thread" "${host}-fno-omit-frame-pointer")
    if(_wf_linkable)
      target_link_options(${target} PRIVATE -fsanitize=thread)
    endif()
  endif()
  if(WF_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options(${target} PRIVATE
        "$<$<NOT:${nvcc}>:-fprofile-instr-generate>" "$<$<NOT:${nvcc}>:-fcoverage-mapping>")
      if(_wf_linkable)
        target_link_options(${target} PRIVATE -fprofile-instr-generate)
      endif()
    else()
      target_compile_options(${target} PRIVATE "$<$<NOT:${nvcc}>:--coverage>")
      if(_wf_linkable)
        target_link_options(${target} PRIVATE --coverage)
      endif()
    endif()
  endif()
endfunction()

function(wf_strict_conversions target)
  if(WF_STRICT_CONVERSIONS)
    set(nvcc "$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>")
    target_compile_options(${target} PRIVATE
      "$<$<NOT:${nvcc}>:-Wconversion>" "$<$<NOT:${nvcc}>:-Wsign-conversion>")
  endif()
endfunction()
