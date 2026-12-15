set(_spz_fuzz_workflow
  fuzz_json
  fuzz_wfrows
  fuzz_arrays
  fuzz_tifxyz
  fuzz_spzpair
)

foreach(target IN LISTS _spz_fuzz_workflow)
  add_executable(${target} "${target}.cpp")
  target_link_libraries(${target} PRIVATE wf_workflow)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(${target})
  wf_strict_conversions(${target})
endforeach()

add_executable(fuzz_pth fuzz_pth.cpp)
target_link_libraries(fuzz_pth PRIVATE wf_nn)
target_include_directories(fuzz_pth PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/engine/src/nn")
set_target_properties(fuzz_pth PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(fuzz_pth)
wf_strict_conversions(fuzz_pth)

add_executable(fuzz_npz_nn fuzz_npz_nn.cpp)
target_link_libraries(fuzz_npz_nn PRIVATE wf_nn wf_workflow)
target_include_directories(fuzz_npz_nn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/engine/src/nn")
set_target_properties(fuzz_npz_nn PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(fuzz_npz_nn)
wf_strict_conversions(fuzz_npz_nn)

set(_spz_all_fuzz ${_spz_fuzz_workflow} fuzz_pth fuzz_npz_nn)
foreach(target IN LISTS _spz_all_fuzz)
  if(WF_LIBFUZZER)
    target_compile_definitions(${target} PRIVATE WF_USE_LIBFUZZER=1)
    target_compile_options(${target} PRIVATE -fsanitize=fuzzer)
    target_link_options(${target} PRIVATE -fsanitize=fuzzer)
  else()
    string(REPLACE "_" "-" _test_name "${target}")
    add_test(NAME "${_test_name}" COMMAND ${target})
  endif()
endforeach()
