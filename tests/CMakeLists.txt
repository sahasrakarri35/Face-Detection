include(GoogleTest)

add_executable(bcv_tests
  unit/test_types.cpp
)
target_link_libraries(bcv_tests PRIVATE bcv_core GTest::gtest_main GTest::gmock)
target_compile_definitions(bcv_tests PRIVATE BCV_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
gtest_discover_tests(bcv_tests DISCOVERY_TIMEOUT 60)
