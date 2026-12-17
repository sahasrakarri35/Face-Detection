include(GoogleTest)

add_executable(bcv_tests
  unit/test_types.cpp
  unit/test_face_features.cpp
  unit/test_body_features.cpp
  unit/test_extract.cpp
  unit/test_time_window.cpp
  unit/test_calibration.cpp
  unit/test_event_detectors.cpp
  unit/test_fsm.cpp
  unit/test_score_engine.cpp
  unit/test_config.cpp
  unit/test_tracking.cpp
  unit/test_sinks.cpp
  unit/test_replay_io.cpp
  replay/test_scenarios.cpp
  unit/test_perception.cpp
  unit/test_latest_slot.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(bcv_tests PRIVATE Threads::Threads bcv_core bcv_warnings GTest::gtest_main GTest::gmock nlohmann_json::nlohmann_json)
# Tests use partial designated initializers (FsmConfig{.asleep_dwell_ms = 1500}) on purpose.
if(NOT MSVC)
  target_compile_options(bcv_tests PRIVATE -Wno-missing-field-initializers)
endif()
target_include_directories(bcv_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(bcv_tests PRIVATE BCV_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(bcv_tests DISCOVERY_TIMEOUT 60 DISCOVERY_MODE PRE_TEST)

if(BCV_HAVE_VISION)
  add_executable(bcv_vision_tests vision/test_vision.cpp)
  target_link_libraries(bcv_vision_tests PRIVATE bcv_vision GTest::gtest_main)
  if(NOT MSVC)
    target_compile_options(bcv_vision_tests PRIVATE -Wno-missing-field-initializers)
  endif()
  target_compile_definitions(bcv_vision_tests PRIVATE BCV_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  gtest_discover_tests(bcv_vision_tests DISCOVERY_TIMEOUT 60 DISCOVERY_MODE PRE_TEST)
endif()
