set(dir "${CMAKE_CURRENT_BINARY_DIR}/quality-cli")
file(MAKE_DIRECTORY "${dir}")
file(WRITE "${dir}/tree.json" [=[
{"trees":[{"attributes":{"id":7},"nodes":[
  {"id":0,"xyz":[0,0,0]},{"id":1,"xyz":[30,0,0]},{"id":2,"xyz":[60,0,0]}],
  "edges":[{"source":0,"target":1},{"source":1,"target":2}]}]}
]=])
file(WRITE "${dir}/trace.json" [=[
[{"id":"test","points_xyz":[[10,1,1],[40,1,1],[70,1,1]]}]
]=])
file(WRITE "${dir}/empty.json" "[]")
execute_process(COMMAND "${CLI}" score --trace "empty=${dir}/empty.json" --trace "test=${dir}/trace.json"
                --trace-offset -10 -1 -1 --reference "${dir}/tree.json" --radius 0.5 --voxel-um 8.64
                --out "${dir}" OUTPUT_VARIABLE stdout COMMAND_ERROR_IS_FATAL ANY)
file(READ "${dir}/fibre_quality.md" summary)
file(READ "${dir}/fibre_quality.json" report)
string(JSON first GET "${report}" ranking 0)
string(JSON coverage GET "${report}" tracers test reference coverage)
string(JSON continuity GET "${report}" tracers test reference same_chain_continuity)
string(JSON kept GET "${report}" tracers test matched curves_kept)
if(NOT summary STREQUAL stdout OR NOT first STREQUAL "test" OR NOT coverage EQUAL 1
   OR NOT continuity EQUAL 1 OR NOT kept EQUAL 1)
  message(FATAL_ERROR "Unexpected fibre quality score: ${report}")
endif()
file(WRITE "${dir}/broken.bin" "SPZFIBR1x")
execute_process(COMMAND "${CLI}" score --trace "broken=${dir}/broken.bin" --voxel-um 8.64
                --out "${dir}/broken" RESULT_VARIABLE code ERROR_VARIABLE error)
if(NOT code EQUAL 1 OR NOT error MATCHES "truncated fibre header")
  message(FATAL_ERROR "Expected rejection of truncated SPZFIBR1: ${error}")
endif()

# A missing fit must fail before publication unless the field takes precedence.
execute_process(COMMAND "${CLI}" score --trace "test=${dir}/trace.json" --voxel-um 8.64
                --spiral-fit "${dir}/fit.npz" --out "${dir}/fit"
                RESULT_VARIABLE code ERROR_VARIABLE error)
if(NOT code EQUAL 1 OR NOT error MATCHES "fit.npz"
   OR EXISTS "${dir}/fit/fibre_quality.json")
  message(FATAL_ERROR "Expected rejection of missing spiral fit: ${error}")
endif()
file(MAKE_DIRECTORY "${dir}/field")
file(WRITE "${dir}/field/.zarray" [=[
{"zarr_format":2,"dtype":"|u1","shape":[2,2,71],"chunks":[2,2,71],
 "compressor":null,"fill_value":0,"order":"C","filters":null}
]=])
string(REPEAT "x" 284 samples)
file(WRITE "${dir}/field/0.0.0" "${samples}")
execute_process(COMMAND "${CLI}" score --trace "test=${dir}/trace.json" --voxel-um 8.64
                --field "${dir}/field" --spiral-fit "${dir}/fit.npz" --out "${dir}/both"
                OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
file(READ "${dir}/both/fibre_quality.json" report)
string(JSON source GET "${report}" tracers test sheet labelling)
string(JSON length GET "${report}" tracers test sheet labelled_length_vox)
string(JSON jumps GET "${report}" tracers test sheet sheet_jumps)
if(NOT source STREQUAL "field field" OR NOT length EQUAL 60 OR NOT jumps EQUAL 0)
  message(FATAL_ERROR "Expected field labels for the whole trace: ${report}")
endif()
execute_process(COMMAND "${FIXTURES}" --write-fits "${dir}" COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${dir}/jump.json" [=[
[{"id":"jump","points_xyz":[[0,0,10],[36,0,10],[36,0,26],[72,0,26]]}]
]=])
foreach(fit IN ITEMS mesh mesh.npz)
  execute_process(COMMAND "${CLI}" score --trace "test=${dir}/jump.json" --voxel-um 8.64
                  --spiral-fit "${dir}/${fit}" --out "${dir}/score-${fit}"
                  OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
  file(READ "${dir}/score-${fit}/fibre_quality.json" report)
  string(JSON sheet GET "${report}" tracers test sheet)
  string(JSON source GET "${sheet}" labelling)
  string(JSON length GET "${sheet}" labelled_length_vox)
  string(JSON jumps GET "${sheet}" sheet_jumps)
  string(JSON worst GET "${sheet}" curves_with_most_jumps 0)
  if(NOT source STREQUAL "spiral ${fit}" OR NOT length EQUAL 88 OR NOT jumps EQUAL 1 OR NOT worst STREQUAL "jump")
    message(FATAL_ERROR "Unexpected spiral labels: ${report}")
  endif()
endforeach()
