# Pinned C++ and CUDA kernels consumed from the provenance-locked CLI tree.
set(WF_UPSTREAM_CLI_NATIVE_DIR "${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/native")
set(WF_UPSTREAM_QUAL_SPLINE "${WF_UPSTREAM_CLI_NATIVE_DIR}/qual_spline.cpp")
set(WF_UPSTREAM_GEOMETRY "${WF_UPSTREAM_CLI_NATIVE_DIR}/geometry.cpp")
set(WF_UPSTREAM_PREDICATES "${WF_UPSTREAM_CLI_NATIVE_DIR}/predicates.cpp")
set(WF_UPSTREAM_SLIM_CUDA "${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/flattening/slim_cuda.cu")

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
  endif()
  if(WF_HARDEN)
    target_compile_options(${target} PRIVATE "${host}-fstack-protector-strong" -D_GLIBCXX_ASSERTIONS)
    if(NOT WF_SANITIZE)
      target_compile_options(${target} PRIVATE
        "$<$<AND:$<PLATFORM_ID:Linux>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=3>")
    endif()
    get_target_property(_wf_target_type ${target} TYPE)
    if(NOT _wf_target_type STREQUAL "STATIC_LIBRARY")
      target_link_options(${target} PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,-z,relro,-z,now>")
    endif()
  endif()
  if(WF_SANITIZE)
    # NVCC splits comma-separated -Xcompiler values into separate flags.
    target_compile_options(${target} PRIVATE
      "${host}-fsanitize=address" "${host}-fsanitize=undefined" "${host}-fno-omit-frame-pointer")
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()
