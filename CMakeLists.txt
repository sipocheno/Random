cmake_minimum_required(VERSION 4.5)
project(Random VERSION 1.4.0 LANGUAGES CXX)

# The std module and all targets must be built with the same language settings.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RANDOM_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(RANDOM_WERROR "Treat warnings as errors" ${PROJECT_IS_TOP_LEVEL})
option(RANDOM_INSTALL "Generate install and export targets" ${PROJECT_IS_TOP_LEVEL})
set(RANDOM_SANITIZERS "" CACHE STRING "Comma-separated sanitizers for GCC/Clang (e.g. address,undefined or thread)")

find_package(Threads REQUIRED)

set(random_warnings "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(random_warnings -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
  if(RANDOM_WERROR)
    list(APPEND random_warnings -Werror)
  endif()
elseif(MSVC)
  set(random_warnings /W4 /permissive-)
  if(RANDOM_WERROR)
    list(APPEND random_warnings /WX)
  endif()
endif()

add_library(random)
add_library(rnd::random ALIAS random)
target_sources(random PUBLIC FILE_SET CXX_MODULES FILES
  Random.cppm
  modules/Random.Core.cppm
  modules/Random.Engines.cppm
  modules/Random.Noise.cppm
  modules/Random.Ids.cppm
  modules/Random.Tables.cppm
  modules/Random.Dice.cppm
  modules/Random.Streams.cppm
  modules/Random.Rng.cppm
  modules/Random.Distributions.cppm
  modules/Random.Global.cppm
  modules/Random.Parallel.cppm
  modules/Random.Tools.cppm
)
target_compile_features(random PUBLIC cxx_std_23)
target_compile_options(random PRIVATE ${random_warnings})
target_link_libraries(random PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(random PUBLIC bcrypt)
endif()

if(RANDOM_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(random_san_flags -fsanitize=${RANDOM_SANITIZERS} -fno-omit-frame-pointer)
  target_compile_options(random PUBLIC ${random_san_flags})
  target_link_options(random PUBLIC ${random_san_flags})
endif()

if(RANDOM_BUILD_TESTS)
  include(CTest)
  add_executable(random_tests
    tests/test_main.cpp
    tests/test_core.cpp
    tests/test_rng.cpp
    tests/test_dice.cpp
    tests/test_noise_geo.cpp
    tests/test_dist_misc.cpp
    tests/test_parallel_global.cpp
    tests/test_regressions.cpp
  )
  target_include_directories(random_tests PRIVATE tests)
  target_compile_options(random_tests PRIVATE ${random_warnings})
  target_link_libraries(random_tests PRIVATE rnd::random)
  add_test(NAME random_tests COMMAND random_tests)
  set_tests_properties(random_tests PROPERTIES LABELS "unit")
endif()

if(RANDOM_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(
    TARGETS random
    EXPORT RandomTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET CXX_MODULES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/Random
  )

  install(
    EXPORT RandomTargets
    FILE RandomTargets.cmake
    NAMESPACE rnd::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Random
  )

  configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RandomConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/RandomConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Random
  )

  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/RandomConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )

  install(
    FILES
      ${CMAKE_CURRENT_BINARY_DIR}/RandomConfig.cmake
      ${CMAKE_CURRENT_BINARY_DIR}/RandomConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Random
  )
endif()
