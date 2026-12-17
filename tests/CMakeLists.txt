include(GoogleTest)

# Tests locate models/ and tests/fixtures/ through this definition.
set(FACECORE_TEST_DEFS FACECORE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# Pure unit tests: no models needed.
add_executable(unit_tests
  unit/smoke_test.cpp
  unit/matcher_test.cpp
  unit/protocol_test.cpp
  unit/sqlite_store_test.cpp
)
target_link_libraries(unit_tests PRIVATE facecore GTest::gtest GTest::gtest_main)
target_compile_definitions(unit_tests PRIVATE ${FACECORE_TEST_DEFS})
gtest_discover_tests(unit_tests)

# Tests that need the ONNX models (skipped when absent unless FACECORE_REQUIRE_MODELS=1).
add_executable(model_tests
  models/detector_test.cpp
  models/embedder_test.cpp
  models/face_engine_test.cpp
)
target_link_libraries(model_tests PRIVATE facecore GTest::gtest GTest::gtest_main)
target_compile_definitions(model_tests PRIVATE ${FACECORE_TEST_DEFS})
gtest_discover_tests(model_tests DISCOVERY_TIMEOUT 60)

# The real server in-process, driven over HTTP and WebSocket (needs the models).
add_executable(integration_tests
  integration/api_test.cpp
  integration/options_test.cpp
  e2e/ws_test.cpp
)
target_link_libraries(integration_tests PRIVATE face_server_lib ixwebsocket::ixwebsocket
  GTest::gtest GTest::gtest_main)
target_compile_definitions(integration_tests PRIVATE ${FACECORE_TEST_DEFS})
gtest_discover_tests(integration_tests DISCOVERY_TIMEOUT 60)
