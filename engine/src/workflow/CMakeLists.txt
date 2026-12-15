# Self-contained scientific product. The optional provider is invoked only
# through explicit inference commands. Keep the small WFROWS1 target available without zlib or a GPU.
find_package(ZLIB REQUIRED)
option(WF_CURL "Allow explicit HTTPS staging of pinned public Zarr chunks" OFF)
if(WF_CURL)
  find_package(CURL REQUIRED)
endif()

get_target_property(field_sources wf_solver SOURCES)
list(TRANSFORM field_sources PREPEND "${PROJECT_SOURCE_DIR}/")
add_library(wf_workflow STATIC
  ${field_sources}
  ../sampling/ct.cpp
  ${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/native/geometry.cpp
  ${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/native/predicates.cpp
  json.cpp events.cpp events_read.cpp arrays.cpp arrays_zarr.cpp fetch.cpp observations.cpp solve.cpp tile_merge.cpp
  volume.cpp prepare_grid.cpp slabs.cpp resample.cpp infer_tiles.cpp fibre_stream.cpp winding_stream.cpp ridge.cpp
  inference.cpp prediction.cpp winding_import.cpp scroll.cpp sweeps.cpp stream_verify.cpp turn.cpp stitch.cpp
  calibration.cpp correction.cpp crossings.cpp uvw.cpp spiral_quality.cpp surface_audit.cpp recovery.cpp range.cpp
  afv.cpp fibre_pairs.cpp qual.cpp mesh.cpp splice.cpp evaluation.cpp split_afv.cpp uvw_query.cpp
  arrival.cpp pyramid.cpp atlas.cpp chart_checkpoint.cpp handles.cpp coherence.cpp
  surface_charts.cpp topology.cpp patches.cpp guide.cpp lasagna_export.cpp
  product_inputs.cpp sheet_checks.cpp query_checks.cpp traces.cpp field_inputs.cpp orientation.cpp
  retained.cpp patch_keys.cpp chunk_ledger.cpp
  disk.cpp slim_cpu.cpp spiral.cpp render.cpp recipe.cpp pipeline.cpp sheets.cpp)
target_link_libraries(wf_workflow PUBLIC wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
if(WF_CURL)
  target_compile_definitions(wf_workflow PRIVATE WF_CURL=1)
  target_link_libraries(wf_workflow PRIVATE CURL::libcurl)
endif()
wf_flags(wf_workflow)
# The imported exact predicate uses the GNU and Clang 128-bit integer extension.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/components/cli/src/winding_field/native/predicates.cpp
    PROPERTIES COMPILE_OPTIONS "-Wno-pedantic")
endif()

add_executable(sprezzatura
  ${PROJECT_SOURCE_DIR}/apps/native/workflow.cpp
  ${PROJECT_SOURCE_DIR}/apps/native/mcp.cpp
  ${PROJECT_SOURCE_DIR}/apps/native/worker.cpp
  ${PROJECT_SOURCE_DIR}/apps/native/worker_queue.cpp
  ${PROJECT_SOURCE_DIR}/apps/native/main.cpp)
target_include_directories(sprezzatura PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(sprezzatura PRIVATE WF_EMBED_PREPARED=1)
target_link_libraries(sprezzatura PRIVATE wf_workflow)
wf_flags(sprezzatura)
set_target_properties(sprezzatura PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

install(TARGETS sprezzatura RUNTIME DESTINATION bin COMPONENT cpp)
install(TARGETS wf_cpu wf_workflow ARCHIVE DESTINATION lib COMPONENT cpp-sdk)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/engine/include/wf DESTINATION include COMPONENT cpp-sdk)

if(BUILD_TESTING)
  foreach(unit IN ITEMS
      retained patch_keys chunk_ledger
      disk traces field_inputs orientation product_inputs sheet_checks query_checks
      lasagna_export guide patches predicates topology surface_charts coherence
      handles chart_checkpoint atlas pyramid arrival uvw_query split_afv evaluation
      splice spiral_quality surface_audit recovery range arrays events error_text
      fetch observations solve tile_merge afv fibre_pairs qual mesh slim_cpu spiral render workflow
      prediction winding_import scroll sweeps stream_verify turn stitch
      prepare_grid slabs resample infer_tiles fibre_stream winding_stream ridge calibration correction crossings uvw)
    add_executable(workflow_${unit}_test ${PROJECT_SOURCE_DIR}/tests/native/${unit}.cpp)
    target_link_libraries(workflow_${unit}_test PRIVATE wf_workflow)
    wf_flags(workflow_${unit}_test)
    add_test(NAME workflow-${unit} COMMAND workflow_${unit}_test)
  endforeach()
  add_executable(workflow_surface_app ${PROJECT_SOURCE_DIR}/tests/native/surface_app.cpp)
  target_link_libraries(workflow_surface_app PRIVATE wf_workflow)
  wf_flags(workflow_surface_app)
  add_executable(workflow_provider_fixture ${PROJECT_SOURCE_DIR}/tests/native/provider.cpp)
  target_link_libraries(workflow_provider_fixture PRIVATE wf_workflow)
  wf_flags(workflow_provider_fixture)
  add_test(NAME workflow-isolation COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-isolation.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME workflow-integration COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-integration.sh
           $<TARGET_FILE:sprezzatura> $<TARGET_FILE:workflow_winding_import_test>
           $<TARGET_FILE:workflow_turn_test> $<TARGET_FILE:workflow_provider_fixture>
           ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME workflow-worker COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-worker.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR} $<TARGET_FILE:workflow_winding_import_test>)
  add_test(NAME workflow-queue COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-queue.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME workflow-volume COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-volume.sh
           $<TARGET_FILE:sprezzatura> $<TARGET_FILE:workflow_turn_test>
           $<TARGET_FILE:workflow_resample_test> $<TARGET_FILE:workflow_winding_import_test>
           ${CMAKE_CURRENT_BINARY_DIR} $<TARGET_FILE:workflow_infer_tiles_test>)
  add_test(NAME workflow-rolled COMMAND workflow_slim_cpu_test --rolled)
  add_library(wf_nvml_stub MODULE ${PROJECT_SOURCE_DIR}/tests/native/nvml_stub.cpp)
  add_test(NAME workflow-event-gpu COMMAND workflow_events_test $<TARGET_FILE:wf_nvml_stub>)
  add_test(NAME workflow-event-log COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-events.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME workflow-mcp COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-mcp.sh
           $<TARGET_FILE:sprezzatura>)
  add_test(NAME workflow-sheets COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-sheets.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME workflow-cli COMMAND bash ${PROJECT_SOURCE_DIR}/tests/scripts/native-workflow.sh
           $<TARGET_FILE:sprezzatura> ${CMAKE_CURRENT_BINARY_DIR})
endif()
