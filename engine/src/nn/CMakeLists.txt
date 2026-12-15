# Native model worker: runs the published networks without Python.
# The CPU reference backend needs no GPU. WF_CUDA adds the cuDNN backend when cuDNN is found.
add_library(wf_nn STATIC pth.cpp cpu.cpp qual.cpp atlas.cpp npz.cpp serve.cpp)
target_include_directories(wf_nn PUBLIC ${PROJECT_SOURCE_DIR}/engine/include ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(wf_nn PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(wf_nn PUBLIC OpenSSL::Crypto Threads::Threads)
wf_flags(wf_nn)

add_executable(sprezzatura-nn main.cpp)
target_link_libraries(sprezzatura-nn PRIVATE wf_nn)
wf_flags(sprezzatura-nn)
set_target_properties(sprezzatura-nn PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
install(TARGETS sprezzatura-nn RUNTIME DESTINATION bin COMPONENT cpp)
