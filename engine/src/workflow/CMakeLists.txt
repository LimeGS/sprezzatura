# Self-contained scientific product. The optional provider is invoked only
# through explicit inference commands. Keep the small WFROWS1 target available without zlib or a GPU.
find_package(ZLIB REQUIRED)
option(WF_CURL "Allow explicit online Zarr staging and Studio MCP client requests" OFF)
if(WF_CURL)
  find_package(CURL REQUIRED)
endif()

add_library(wf_wf_solvers OBJECT
  ${WF_SOLVER_SOURCES}
  ../sampling/ct.cpp
  "${WF_GEOMETRY}"
  "${WF_PREDICATES}")
target_link_libraries(wf_wf_solvers PRIVATE wf_cpu OpenSSL::Crypto Threads::Threads)
set_target_properties(wf_wf_solvers PROPERTIES POSITION_INDEPENDENT_CODE ON)
wf_flags(wf_wf_solvers)
# The imported exact predicate uses the GNU and Clang 128-bit integer extension.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set_source_files_properties("${WF_PREDICATES}"
    PROPERTIES COMPILE_OPTIONS "-Wno-pedantic")
endif()

add_library(wf_wf_io OBJECT
  json.cpp events.cpp events_read.cpp arrays.cpp arrays_zarr.cpp chunk_index.cpp
  fetch.cpp volume_source.cpp observations.cpp chunk_ledger.cpp retained.cpp patch_keys.cpp)
target_link_libraries(wf_wf_io PRIVATE wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
if(WF_CURL)
  target_compile_definitions(wf_wf_io PRIVATE WF_CURL=1)
  target_link_libraries(wf_wf_io PRIVATE CURL::libcurl)
endif()
set_target_properties(wf_wf_io PROPERTIES POSITION_INDEPENDENT_CODE ON)
wf_flags(wf_wf_io)
wf_strict_conversions(wf_wf_io)

add_library(wf_wf_field OBJECT
  solve.cpp tile_merge.cpp volume.cpp prepare_grid.cpp resample.cpp infer_tiles.cpp
  fibre_stream.cpp winding_stream.cpp ridge.cpp inference.cpp prediction.cpp winding_import.cpp
  scroll.cpp sweeps.cpp stream_verify.cpp correction.cpp recovery.cpp afv.cpp fibre_pairs.cpp
  qual.cpp evaluation.cpp split_afv.cpp traces.cpp field_inputs.cpp orientation.cpp)
target_link_libraries(wf_wf_field PRIVATE wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
set_target_properties(wf_wf_field PROPERTIES POSITION_INDEPENDENT_CODE ON)
wf_flags(wf_wf_field)

add_library(wf_wf_surfaces OBJECT
  slabs.cpp turn.cpp stitch.cpp calibration.cpp crossings.cpp uvw.cpp spiral_quality.cpp
  surface_audit.cpp range.cpp mesh.cpp splice.cpp uvw_query.cpp arrival.cpp pyramid.cpp
  chart_checkpoint.cpp handles.cpp coherence.cpp surface_charts.cpp topology.cpp patches.cpp
  guide.cpp lasagna_export.cpp product_inputs.cpp sheet_checks.cpp query_checks.cpp disk.cpp
  slim_cpu.cpp spiral.cpp render.cpp surface_solver.cpp sheet_extract.cpp multi_turn.cpp)
target_link_libraries(wf_wf_surfaces PRIVATE wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
set_target_properties(wf_wf_surfaces PROPERTIES POSITION_INDEPENDENT_CODE ON)
wf_flags(wf_wf_surfaces)

add_library(wf_wf_orchestration OBJECT
  recipe.cpp pipeline.cpp sheets.cpp reconstruct.cpp benchmark.cpp whole_scroll.cpp)
target_link_libraries(wf_wf_orchestration PRIVATE wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
set_target_properties(wf_wf_orchestration PROPERTIES POSITION_INDEPENDENT_CODE ON)
wf_flags(wf_wf_orchestration)

add_library(wf_workflow STATIC
  $<TARGET_OBJECTS:wf_wf_solvers>
  $<TARGET_OBJECTS:wf_wf_io>
  $<TARGET_OBJECTS:wf_wf_field>
  $<TARGET_OBJECTS:wf_wf_surfaces>
  $<TARGET_OBJECTS:wf_wf_orchestration>)
target_link_libraries(wf_workflow PUBLIC wf_cpu OpenSSL::Crypto ZLIB::ZLIB ${CMAKE_DL_LIBS})
if(WF_CURL)
  target_link_libraries(wf_workflow PRIVATE CURL::libcurl)
endif()
set_target_properties(wf_workflow PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME workflow)
wf_flags(wf_workflow)

install(TARGETS wf_cpu wf_workflow EXPORT SprezzaturaTargets ARCHIVE DESTINATION lib COMPONENT cpp-sdk)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/engine/include/wf" "${PROJECT_SOURCE_DIR}/engine/include/sprezzatura"
        DESTINATION include COMPONENT cpp-sdk)
