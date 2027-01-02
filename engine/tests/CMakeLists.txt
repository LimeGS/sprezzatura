add_executable(grid_test grid.cpp)
target_link_libraries(grid_test PRIVATE wf_cpu)
set_target_properties(grid_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(grid_test)
add_test(NAME grid-operators COMMAND grid_test)
add_test(NAME prepared-cpu COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native.sh"
         "${CMAKE_BINARY_DIR}" $<TARGET_FILE:sprezzatura-native>)

# Exercise the model worker's mixed-language flags even without cuDNN.
# This object needs a CUDA compiler but never opens a device.
if(WF_CUDA)
  add_library(cuda_flags_test OBJECT cuda_flags.cu)
  set_target_properties(cuda_flags_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  target_include_directories(cuda_flags_test PRIVATE "${PROJECT_SOURCE_DIR}/engine/include")
  wf_flags(cuda_flags_test)
endif()

if(WF_CT)
  add_executable(ct_test ct.cpp)
  target_link_libraries(ct_test PRIVATE wf_ct)
  set_target_properties(ct_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(ct_test)
  add_test(NAME surface-grid COMMAND ct_test)
endif()

add_executable(device_replay device_replay.cpp)
target_link_libraries(device_replay PRIVATE wf_cpu OpenSSL::Crypto Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(device_replay PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(device_replay)
add_test(NAME field-device-reference COMMAND device_replay $<TARGET_FILE:wf_solver>)

add_executable(field_test field.cpp)
target_link_libraries(field_test PRIVATE wf_solver wf_cpu)
set_target_properties(field_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(field_test)
add_test(NAME field-solver COMMAND field_test)

function(wf_solver_test name label)
  add_executable(${name}_test ${name}.cpp)
  target_link_libraries(${name}_test PRIVATE wf_solver wf_cpu)
  set_target_properties(${name}_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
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

if(WF_WORKFLOW)
  add_executable(adaptive_test adaptive.cpp)
  target_link_libraries(adaptive_test PRIVATE wf_workflow Threads::Threads ${CMAKE_DL_LIBS})
  wf_flags(adaptive_test)
  add_test(NAME workflow-adaptive COMMAND adaptive_test)
  foreach(unit IN ITEMS
      retained patch_keys chunk_ledger
      disk traces field_inputs orientation product_inputs sheet_checks query_checks
      lasagna_export guide patches predicates topology surface_charts coherence
      handles chart_checkpoint pyramid arrival uvw_query split_afv evaluation safe_io
      splice spiral_quality surface_audit recovery range arrays events error_text
      fetch observations solve tile_merge afv fibre_pairs qual mesh slim_cpu spiral render workflow
      prediction winding_import scroll sweeps stream_verify turn stitch
      prepare_grid slabs resample infer_tiles fibre_stream winding_stream ridge calibration correction crossings uvw checkpoint_pins reconstruct benchmark whole_scroll sheet_extract multi_turn)
    add_executable(workflow_${unit}_test ${unit}.cpp)
    target_link_libraries(workflow_${unit}_test PRIVATE wf_workflow)
    wf_flags(workflow_${unit}_test)
    add_test(NAME workflow-${unit} COMMAND workflow_${unit}_test)
  endforeach()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT WF_SANITIZE AND NOT WF_TSAN)
    set(_afv_page_limit_kb 45056)
    if(WF_CURL)
      # libcurl and its TLS/GSSAPI transitive libraries map >34 MiB of virtual address space;
      # 96 MiB remains below the 128 MiB RLIMIT_AS paging threshold in afv.cpp.
      set(_afv_page_limit_kb 98304)
    endif()
    add_test(NAME workflow-afv-bounded-pages COMMAND bash -ec
             "ulimit -Sv ${_afv_page_limit_kb} && exec \"$1\" --pages" bash $<TARGET_FILE:workflow_afv_test>)
  endif()
  add_executable(workflow_surface_app surface_app.cpp)
  target_link_libraries(workflow_surface_app PRIVATE wf_workflow)
  wf_flags(workflow_surface_app)
  add_executable(workflow_provider_fixture provider.cpp)
  target_link_libraries(workflow_provider_fixture PRIVATE wf_workflow)
  wf_flags(workflow_provider_fixture)
  add_test(NAME workflow-isolation COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-isolation.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME workflow-integration COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-integration.sh"
           $<TARGET_FILE:sprezzatura> $<TARGET_FILE:workflow_winding_import_test>
           $<TARGET_FILE:workflow_turn_test> $<TARGET_FILE:workflow_provider_fixture>
           "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME workflow-worker COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-worker.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}" $<TARGET_FILE:workflow_winding_import_test>)
  add_test(NAME workflow-queue COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-queue.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME workflow-volume COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-volume.sh"
           $<TARGET_FILE:sprezzatura> $<TARGET_FILE:workflow_turn_test>
           $<TARGET_FILE:workflow_resample_test> $<TARGET_FILE:workflow_winding_import_test>
           "${CMAKE_CURRENT_BINARY_DIR}" $<TARGET_FILE:workflow_infer_tiles_test>)
  add_test(NAME workflow-rolled COMMAND workflow_slim_cpu_test --rolled)
  add_library(wf_nvml_stub MODULE nvml_stub.cpp)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME workflow-plugin-mapping COMMAND workflow_sweeps_test --mapping $<TARGET_FILE:wf_nvml_stub>)
  endif()
  add_test(NAME workflow-event-gpu COMMAND workflow_events_test $<TARGET_FILE:wf_nvml_stub>)
  add_test(NAME workflow-event-log COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-events.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME workflow-mcp COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-mcp.sh"
           $<TARGET_FILE:sprezzatura>)
  add_test(NAME workflow-sheets COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-sheets.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME workflow-cli COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/native-workflow.sh"
           $<TARGET_FILE:sprezzatura> "${CMAKE_CURRENT_BINARY_DIR}")
  if(TARGET wf_surface_cuda)
    add_executable(workflow_surface_cuda_test surface_cuda.cpp)
    target_link_libraries(workflow_surface_cuda_test PRIVATE wf_workflow ${CMAKE_DL_LIBS})
    wf_flags(workflow_surface_cuda_test)
    add_test(NAME workflow-surface_cuda
             COMMAND workflow_surface_cuda_test $<TARGET_FILE:wf_surface_cuda>)
  endif()
endif()

if(TARGET sprezzatura_sdk)
  add_executable(sdk_test sdk.cpp)
  target_compile_features(sdk_test PRIVATE cxx_std_20)
  target_link_libraries(sdk_test PRIVATE sprezzatura_sdk Threads::Threads)
  set_target_properties(sdk_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(sdk_test)
  add_test(NAME workflow-sdk COMMAND sdk_test "${CMAKE_BINARY_DIR}/sdk-test" $<TARGET_FILE:sprezzatura_sdk>)
  # The standalone archive and CPU image carry only the native test harness.
  # A full checkout requires both the binding and its test, plus the interpreter.
  if(WF_SANITIZE OR WF_TSAN)
    message(STATUS "Check Python bindings and extracted packages separately with the release build.")
  elseif(EXISTS "${PROJECT_SOURCE_DIR}/python" OR EXISTS "${PROJECT_SOURCE_DIR}/tests/integration")
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/python/sprezzatura/src/sprezzatura/workflow.py" OR
       NOT EXISTS "${PROJECT_SOURCE_DIR}/python/sprezzatura/tests/workflow_sdk.py")
      message(FATAL_ERROR "Incomplete Python workflow SDK test inputs")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME workflow-sdk-inference
             COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/python/sprezzatura/tests/inference_parity.py"
                     $<TARGET_FILE:sprezzatura> $<TARGET_FILE:workflow_infer_tiles_test>
                     $<TARGET_FILE:workflow_fibre_stream_test> $<TARGET_FILE:workflow_winding_stream_test>)
    add_test(NAME workflow-sdk-python
             COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/python/sprezzatura/tests/workflow_sdk.py"
                     "${CMAKE_BINARY_DIR}/sdk-python-test")
    set_tests_properties(workflow-sdk-python workflow-sdk-inference PROPERTIES ENVIRONMENT
      "SPREZZATURA_LIBRARY=$<TARGET_FILE:sprezzatura_sdk>;PYTHONPATH=${PROJECT_SOURCE_DIR}/python/sprezzatura/src")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
      add_test(NAME workflow-sdk-package COMMAND bash "${PROJECT_SOURCE_DIR}/tests/scripts/check-cpp-package.sh"
               "${CMAKE_BINARY_DIR}" "${Python3_EXECUTABLE}")
    endif()
  else()
    message(STATUS "Standalone native tests only. Run workflow-sdk-python from the full checkout.")
  endif()
endif()
