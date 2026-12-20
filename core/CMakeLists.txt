cmake_minimum_required(VERSION 3.16)
project(meshlock_core VERSION 1.3.0 LANGUAGES C)

# Zero-dependency C99 core: builds static + shared libmeshlock and tests.
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(MLK_SOURCES
  src/mlk_math.c
  src/mlk_rasterizer.c
  src/mlk_rerank.c
  src/mlk_detector.c
  src/mlk_tracker.c
)

add_library(meshlock_static STATIC ${MLK_SOURCES})
add_library(meshlock SHARED ${MLK_SOURCES})
add_library(meshlock::meshlock ALIAS meshlock_static)

foreach(target meshlock_static meshlock)
  set_target_properties(${target} PROPERTIES OUTPUT_NAME meshlock)
  target_include_directories(${target} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
  endif()
endforeach()

set_target_properties(meshlock PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
  C_VISIBILITY_PRESET hidden)
target_compile_definitions(meshlock PRIVATE MLK_BUILD_SHARED)

if(UNIX AND NOT APPLE)
  target_link_libraries(meshlock_static PUBLIC m)
  target_link_libraries(meshlock PUBLIC m)
endif()

option(MLK_BUILD_TESTS "Build libmeshlock unit tests" ON)
if(MLK_BUILD_TESTS)
  enable_testing()
  add_executable(test_core tests/test_core.c)
  target_link_libraries(test_core PRIVATE meshlock_static)
  if(MSVC)
    target_compile_options(test_core PRIVATE /W4)
  else()
    target_compile_options(test_core PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME test_core COMMAND test_core)
endif()

include(GNUInstallDirs)
install(TARGETS meshlock meshlock_static
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/meshlock.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
