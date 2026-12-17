cmake_minimum_required(VERSION 3.25)
project(behavior_cv VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BCV_BUILD_TESTS "Build unit and replay tests" ON)
set(BCV_BUILD_VISION "AUTO" CACHE STRING "Build the OpenCV + ONNX Runtime live app: AUTO, ON or OFF")
option(BCV_SANITIZE "Build with ASan + UBSan (GCC/Clang)" OFF)
option(BCV_COVERAGE "Build with coverage instrumentation (GCC/Clang)" OFF)
option(BCV_TSAN "Build with ThreadSanitizer (GCC/Clang)" OFF)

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
if(BCV_TSAN AND NOT MSVC)
  target_compile_options(bcv_warnings INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(bcv_warnings INTERFACE -fsanitize=thread)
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

# ---- optional vision layer: capture, quality gate, ONNX models, bcv_live ----
set(BCV_HAVE_VISION OFF)
if(NOT BCV_BUILD_VISION STREQUAL "OFF")
  find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs videoio highgui)
  find_package(onnxruntime CONFIG QUIET)
  if(NOT onnxruntime_FOUND)
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime onnxruntime/core/session)
    find_library(ORT_LIBRARY onnxruntime)
    if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
      add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
      set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ORT_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES "${ORT_INCLUDE_DIR}")
      set(onnxruntime_FOUND ON)
    endif()
  endif()
  if(OpenCV_FOUND AND onnxruntime_FOUND)
    set(BCV_HAVE_VISION ON)
  elseif(BCV_BUILD_VISION STREQUAL "ON")
    message(FATAL_ERROR "BCV_BUILD_VISION=ON needs OpenCV and ONNX Runtime")
  endif()
endif()
message(STATUS "bcv: vision layer ${BCV_HAVE_VISION}")

if(BCV_HAVE_VISION)
  find_package(Threads REQUIRED)
  add_library(bcv_vision
    src/vision/frame_source.cpp
    src/vision/quality_gate.cpp
    src/vision/onnx_models.cpp
    src/vision/overlay.cpp
  )
  target_link_libraries(bcv_vision PUBLIC bcv_core ${OpenCV_LIBS} PRIVATE onnxruntime::onnxruntime)
  target_include_directories(bcv_vision SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})

  add_executable(bcv_live apps/bcv_live/main.cpp)
  target_link_libraries(bcv_live PRIVATE bcv_vision Threads::Threads)

  add_executable(bench_models bench/bench_models.cpp)
  target_link_libraries(bench_models PRIVATE bcv_vision)
endif()

if(BCV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
