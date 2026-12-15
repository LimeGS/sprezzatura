cmake_minimum_required(VERSION 3.20)
project(SprezzaturaConsumer LANGUAGES C CXX)

# Refuse any other version of the SDK, including a package in a user registry.
find_package(Sprezzatura CONFIG REQUIRED PATHS "${SZ_SDK_PREFIX}" NO_DEFAULT_PATH)
if(NOT Sprezzatura_DIR STREQUAL "${SZ_SDK_PREFIX}/lib/cmake/Sprezzatura")
  message(FATAL_ERROR "Unexpected SDK directory: ${Sprezzatura_DIR}")
endif()

add_executable(consumer main.cpp abi.c)
target_link_libraries(consumer PRIVATE Sprezzatura::sdk Sprezzatura::workflow Sprezzatura::cpu)
