cmake_minimum_required(VERSION 3.16)
project(meshlock VERSION 1.3.0 LANGUAGES C)

option(MLK_BUILD_TESTS "Build libmeshlock unit tests" ON)
if(MLK_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(core)
