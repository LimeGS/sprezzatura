add_executable(sprezzatura-native main.cpp sdk_console.cpp sdk_session.cpp sdk_archive.cpp sdk_arrays.cpp
  "${PROJECT_SOURCE_DIR}/engine/src/storage/checkpoint.cpp"
  "${PROJECT_SOURCE_DIR}/engine/src/solvers/plan.cpp"
  "${PROJECT_SOURCE_DIR}/engine/src/solvers/error.cpp"
  "${PROJECT_SOURCE_DIR}/engine/src/workflow/json.cpp")
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  target_link_libraries(sprezzatura-native PRIVATE ZLIB::ZLIB)
  target_compile_definitions(sprezzatura-native PRIVATE WF_SDK_ZLIB=1)
endif()
target_compile_definitions(sprezzatura-native PRIVATE WF_SDK_CONSOLE=1)
target_link_libraries(sprezzatura-native PRIVATE wf_cpu OpenSSL::Crypto ${CMAKE_DL_LIBS})
set_target_properties(sprezzatura-native PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(sprezzatura-native)
wf_strict_conversions(sprezzatura-native)
install(TARGETS sprezzatura-native RUNTIME DESTINATION bin COMPONENT cpp-solver)

if(WF_WORKFLOW)
  add_executable(sprezzatura workflow.cpp mcp.cpp worker.cpp worker_queue.cpp main.cpp)
  target_include_directories(sprezzatura PRIVATE "${PROJECT_SOURCE_DIR}/engine/src/workflow" "${CMAKE_CURRENT_BINARY_DIR}/sdk")
  target_compile_definitions(sprezzatura PRIVATE WF_EMBED_PREPARED=1)
  target_link_libraries(sprezzatura PRIVATE wf_workflow)
  set_target_properties(sprezzatura PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(sprezzatura)
  wf_strict_conversions(sprezzatura)
  install(TARGETS sprezzatura RUNTIME DESTINATION bin COMPONENT cpp)
  set(WF_E6_MODEL "" CACHE FILEPATH "Optional exported open-only E6 forest")
  if(WF_E6_MODEL)
    file(SHA256 "${WF_E6_MODEL}" e6_sha)
    if(NOT e6_sha STREQUAL "30b43bb4a021db3f77f583fe0c3e71f94d9b0aa862fd855b14781e54ec3cbeb3")
      message(FATAL_ERROR "Unexpected PHerc1447 E6 forest digest")
    endif()
    configure_file("${WF_E6_MODEL}" "${CMAKE_BINARY_DIR}/e6.npy" COPYONLY)
    install(FILES "${WF_E6_MODEL}" DESTINATION share/sprezzatura RENAME e6.npy COMPONENT cpp)
  endif()
  add_executable(sprezzatura-mesh studio_mesh.cpp)
  add_dependencies(sprezzatura sprezzatura-mesh)
  target_link_libraries(sprezzatura-mesh PRIVATE wf_workflow)
  set_target_properties(sprezzatura-mesh PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(sprezzatura-mesh)
  wf_strict_conversions(sprezzatura-mesh)
  install(TARGETS sprezzatura-mesh RUNTIME DESTINATION bin COMPONENT cpp-studio)
  # Report configured targets, including noncanonical CMake boolean values.
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/cpp-components.txt"
       CONTENT "NN=$<TARGET_EXISTS:sprezzatura-nn>\nCUDA=$<TARGET_EXISTS:wf_cuda>\nCUDSS=$<TARGET_EXISTS:wf_cudss>\n")
endif()

# In-process SDK: the same workflow sources as the executable, as a shared
# library with the C ABI of engine/include/sprezzatura/sprezzatura.h.
if(WF_WORKFLOW)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS catalogue.json)
  file(READ catalogue.json WF_SDK_CATALOGUE)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/catalogue.json" WF_CATALOGUE_SHA256)
  set_property(SOURCE worker_queue.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               "WF_CATALOGUE_SHA256=\"${WF_CATALOGUE_SHA256}\"")
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sdk/sz_catalogue.inc"
       CONTENT "R\"SZCAT(@WF_SDK_CATALOGUE@)SZCAT\"\n" @ONLY)
  add_library(sprezzatura_sdk SHARED workflow.cpp mcp.cpp worker.cpp worker_queue.cpp main.cpp)
  target_include_directories(sprezzatura_sdk PRIVATE
    "${PROJECT_SOURCE_DIR}/engine/src/workflow" "${CMAKE_CURRENT_BINARY_DIR}/sdk")
  target_include_directories(sprezzatura_sdk PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/engine/include>" "$<INSTALL_INTERFACE:include>")
  target_compile_definitions(sprezzatura_sdk PRIVATE WF_EMBED_PREPARED=1 SPREZZATURA_SDK=1)
  if(WF_CURL)
    find_package(CURL REQUIRED)
  endif()
  foreach(target sprezzatura sprezzatura_sdk)
    target_sources(${target} PRIVATE geometry.cpp remote.cpp)
    if(WF_CURL)
      target_link_libraries(${target} PRIVATE CURL::libcurl)
    endif()
    target_compile_definitions(${target} PRIVATE WF_ONLINE_FETCH=$<BOOL:${WF_CURL}>)
  endforeach()
  # Keep every engine C function in the library, then export only sz_* and wf_*_v1.
  target_link_libraries(sprezzatura_sdk PRIVATE
    "$<$<PLATFORM_ID:Darwin>:-Wl,-force_load,$<TARGET_FILE:wf_workflow>>"
    "$<$<NOT:$<PLATFORM_ID:Darwin>>:-Wl,--whole-archive,$<TARGET_FILE:wf_workflow>,--no-whole-archive>"
    wf_workflow
    "$<$<PLATFORM_ID:Darwin>:-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/sdk.exports>"
    "$<$<NOT:$<PLATFORM_ID:Darwin>>:-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/sdk.map>")
  set_property(TARGET sprezzatura_sdk APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/sdk.map" "${CMAKE_CURRENT_SOURCE_DIR}/sdk.exports")
  set_target_properties(sprezzatura_sdk PROPERTIES
    OUTPUT_NAME sprezzatura
    EXPORT_NAME sdk
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(sprezzatura_sdk)
  wf_strict_conversions(sprezzatura_sdk)
  install(TARGETS sprezzatura_sdk EXPORT SprezzaturaTargets LIBRARY DESTINATION lib COMPONENT cpp-sdk)
  install(FILES catalogue.json DESTINATION share/sprezzatura COMPONENT cpp-sdk)
endif()
