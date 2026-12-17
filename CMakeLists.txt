cmake_minimum_required(VERSION 3.25)
project(behavior_cv VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BCV_BUILD_TESTS "Build unit and replay tests" ON)
option(BCV_SANITIZE "Build with ASan + UBSan (GCC/Clang)" OFF)
option(BCV_COVERAGE "Build with coverage instrumentation (GCC/Clang)" OFF)

include(cmake/Dependencies.cmake)

# Warnings as errors, applied to our own targets only.
add_library(bcv_warnings INTERFACE)
if(MSVC)
  target_compile_options(bcv_warnings INTERFACE /W4 /WX /permissive- /utf-8)
else()
  target_compile_options(bcv_warnings INTERFACE -Wall -Wextra -Wpedantic -Werror)
endif()
if(BCV_SANITIZE AND NOT MSVC)
  target_compile_options(bcv_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(bcv_warnings INTERFACE -fsanitize=address,undefined)
endif()
if(BCV_COVERAGE AND NOT MSVC)
  target_compile_options(bcv_warnings INTERFACE --coverage -O0)
  target_link_options(bcv_warnings INTERFACE --coverage)
endif()

add_library(bcv_core
  src/core/types.cpp
  src/core/config.cpp
  src/features/face.cpp
  src/features/body.cpp
  src/features/extract.cpp
  src/temporal/time_window.cpp
  src/temporal/calibration.cpp
  src/temporal/event_detectors.cpp
  src/fusion/fsm.cpp
  src/fusion/score_engine.cpp
  src/tracking/one_euro.cpp
  src/tracking/tracker.cpp
  src/sinks/jsonl_sink.cpp
  src/replay/replay.cpp
  src/pipeline.cpp
  src/perception/crop.cpp
  src/perception/simcc.cpp
  src/perception/detection.cpp
)
target_include_directories(bcv_core PUBLIC include)
target_link_libraries(bcv_core
  PUBLIC bcv_warnings
  PRIVATE yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json)

add_executable(bcv_replay apps/bcv_replay/main.cpp)
target_link_libraries(bcv_replay PRIVATE bcv_core)

if(BCV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
