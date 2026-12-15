# Self-contained scientific product. The optional provider is invoked only
# through explicit inference commands. Keep the small WFROWS1 target available without zlib or a GPU.
find_package(ZLIB REQUIRED)
option(WF_CURL "Allow explicit HTTPS staging of pinned public Zarr chunks" OFF)
if(WF_CURL)
  find_package(CURL REQUIRED)
endif()

add_library(wf_workflow STATIC
  ${WF_SOLVER_SOURCES}
  ../sampling/ct.cpp
  "${WF_UPSTREAM_GEOMETRY}"
  "${WF_UPSTREAM_PREDICATES}"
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
set_target_properties(wf_workflow PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME workflow)
wf_flags(wf_workflow)
# The imported exact predicate uses the GNU and Clang 128-bit integer extension.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set_source_files_properties("${WF_UPSTREAM_PREDICATES}"
    PROPERTIES COMPILE_OPTIONS "-Wno-pedantic")
endif()

install(TARGETS wf_cpu wf_workflow EXPORT SprezzaturaTargets ARCHIVE DESTINATION lib COMPONENT cpp-sdk)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/engine/include/wf" "${PROJECT_SOURCE_DIR}/engine/include/sprezzatura"
        DESTINATION include COMPONENT cpp-sdk)
