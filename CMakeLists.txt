cmake_minimum_required(VERSION 3.20)
project(emberlm VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# EMBER_SANITIZE: "", "address" (with undefined behavior checks) or "thread".
set(EMBER_SANITIZE "" CACHE STRING "Sanitizer: address (with undefined) or thread")
option(EMBER_BUILD_TESTS "Build the tests" ON)

add_library(ember_warnings INTERFACE)
target_compile_options(ember_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Werror)

if(EMBER_SANITIZE STREQUAL "address")
  set(_san -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
elseif(EMBER_SANITIZE STREQUAL "thread")
  set(_san -fsanitize=thread -fno-omit-frame-pointer)
elseif(NOT EMBER_SANITIZE STREQUAL "")
  message(FATAL_ERROR "EMBER_SANITIZE must be empty, address or thread")
endif()

add_library(ember src/version.cpp src/tensor.cpp src/kernels.cpp src/kernels_scalar.cpp src/kernels_avx2.cpp src/container.cpp src/model.cpp src/tokenizer.cpp src/sampler.cpp src/generate.cpp src/speculative.cpp src/quant.cpp src/eval.cpp src/threads.cpp src/scheduler.cpp src/server.cpp)
target_include_directories(ember PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(ember PUBLIC Threads::Threads)
target_link_libraries(ember PRIVATE ember_warnings)

if(DEFINED _san)
  target_compile_options(ember_warnings INTERFACE ${_san})
  target_link_options(ember_warnings INTERFACE ${_san})
  target_compile_options(ember PUBLIC ${_san})
  target_link_options(ember PUBLIC ${_san})
endif()

add_executable(ember_gen tools/ember_gen.cpp)
target_link_libraries(ember_gen PRIVATE ember ember_warnings)
add_executable(ember_scaling tools/ember_scaling.cpp)
target_link_libraries(ember_scaling PRIVATE ember ember_warnings)
target_include_directories(ember_scaling PRIVATE tests)
add_executable(ember_spec tools/ember_spec.cpp)
target_link_libraries(ember_spec PRIVATE ember ember_warnings)
add_executable(ember_server tools/ember_server.cpp)
target_link_libraries(ember_server PRIVATE ember ember_warnings)
add_executable(ember_eval tools/ember_eval.cpp)
target_link_libraries(ember_eval PRIVATE ember ember_warnings)

if(EMBER_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.2)
  FetchContent_MakeAvailable(Catch2)
  enable_testing()
  add_executable(ember_tests tests/test_version.cpp tests/test_tensor.cpp tests/test_kernels.cpp tests/test_container.cpp tests/test_model.cpp tests/test_tokenizer.cpp tests/test_sampler.cpp tests/test_generate.cpp tests/test_speculative.cpp tests/test_quant.cpp tests/test_eval.cpp tests/test_threads.cpp tests/test_scheduler.cpp tests/test_server.cpp)
  target_link_libraries(ember_tests PRIVATE ember ember_warnings Catch2::Catch2WithMain)
  add_test(NAME ember_tests COMMAND ember_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
