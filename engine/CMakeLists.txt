add_library(wf_cpu STATIC
  src/solvers/prepared.cpp
  src/solvers/amg.cpp
  src/storage/session.cpp
  src/solvers/grid.cpp
  src/solvers/consensus.cpp
  src/solvers/field_system.cpp)
target_compile_features(wf_cpu PUBLIC cxx_std_20)
target_include_directories(wf_cpu PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>" "$<INSTALL_INTERFACE:include>")
target_link_libraries(wf_cpu PRIVATE OpenSSL::Crypto Threads::Threads)
set_target_properties(wf_cpu PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(wf_cpu)
wf_strict_conversions(wf_cpu)

if(WF_QUAL)
  add_library(wf_qual SHARED "${WF_UPSTREAM_QUAL_SPLINE}")
  target_compile_features(wf_qual PUBLIC cxx_std_20)
  set_target_properties(wf_qual PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(wf_qual)
  install(TARGETS wf_qual LIBRARY DESTINATION lib)
endif()

if(WF_GEOMETRY)
  add_library(wf_geometry SHARED "${WF_UPSTREAM_GEOMETRY}")
  target_compile_features(wf_geometry PUBLIC cxx_std_20)
  set_target_properties(wf_geometry PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(wf_geometry)
  install(TARGETS wf_geometry LIBRARY DESTINATION lib)
endif()

if(WF_CT)
  add_library(wf_ct SHARED src/sampling/ct.cpp)
  target_include_directories(wf_ct PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_features(wf_ct PUBLIC cxx_std_20)
  set_target_properties(wf_ct PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  wf_flags(wf_ct)
  wf_strict_conversions(wf_ct)
  install(TARGETS wf_ct LIBRARY DESTINATION lib)
  install(FILES include/wf/ct.h DESTINATION include/wf)
endif()

# The executable and the in-process SDK share the same arithmetic.
set(WF_SOLVER_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/field.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/blocks.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/schwarz.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/relations.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/global.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/field_preconditioners.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/coarse.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/energy.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/exact.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/plan.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/restrict.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/storage/checkpoint.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/binding.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/grid_binding.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/consensus_binding.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/solvers/error.cpp")
add_library(wf_solver SHARED ${WF_SOLVER_SOURCES})
target_link_libraries(wf_solver PRIVATE wf_cpu OpenSSL::Crypto Threads::Threads)
set_target_properties(wf_solver PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
wf_flags(wf_solver)
wf_strict_conversions(wf_solver)
install(TARGETS wf_solver LIBRARY DESTINATION lib)
install(FILES
  include/wf/attributes.h include/wf/error.h
  include/wf/solver.h include/wf/grid.h include/wf/consensus.h include/wf/field.h
  include/wf/field_cells.h include/wf/blocks.h include/wf/schwarz.h
  include/wf/relations.h include/wf/global.h include/wf/coarse.h
  include/wf/energy.h include/wf/exact.h include/wf/plan.h
  include/wf/restrict.h include/wf/checkpoint.h
  DESTINATION include/wf)
if(NOT WF_WORKFLOW)
  install(TARGETS wf_cpu ARCHIVE DESTINATION lib)
endif()
set_target_properties(wf_cpu PROPERTIES EXPORT_NAME cpu)
install(FILES
  include/wf/prepared.hpp include/wf/grid.hpp include/wf/consensus.hpp include/wf/field.hpp
  DESTINATION include/wf)

if(WF_CUDA)
  add_subdirectory(backends/cuda)
endif()
if(WF_WORKFLOW)
  add_subdirectory(src/workflow)
endif()
