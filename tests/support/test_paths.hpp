#pragma once
// Locations of models and fixtures for tests, plus the skip-or-fail rule for
// tests that need the downloaded ONNX models.
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

namespace testpaths {

inline std::string models_dir_for_tests() {
  if (const char* env = std::getenv("FACECORE_MODELS")) return env;
  return std::string(FACECORE_SOURCE_DIR) + "/models";
}

inline std::string yunet_path() {
  return models_dir_for_tests() + "/face_detection_yunet_2023mar.onnx";
}

inline std::string sface_path() {
  return models_dir_for_tests() + "/face_recognition_sface_2021dec.onnx";
}

inline bool models_present() {
  return std::filesystem::exists(yunet_path()) && std::filesystem::exists(sface_path());
}

inline bool models_required() {
  const char* env = std::getenv("FACECORE_REQUIRE_MODELS");
  return env && std::string(env) == "1";
}

inline std::string fixture(const std::string& name) {
  return std::string(FACECORE_SOURCE_DIR) + "/tests/fixtures/" + name;
}

inline cv::Mat load_fixture(const std::string& name) {
  cv::Mat img = cv::imread(fixture(name), cv::IMREAD_COLOR);
  if (img.empty()) ADD_FAILURE() << "could not read fixture " << name;
  return img;
}

inline int expected_group_faces() {
  std::ifstream f(fixture("expected.json"));
  return nlohmann::json::parse(f)["group_faces"].get<int>();
}

}  // namespace testpaths

// Use at the top of any test that needs the models.
#define REQUIRE_MODELS()                                                        \
  do {                                                                          \
    if (!testpaths::models_present()) {                                         \
      if (testpaths::models_required()) FAIL() << "models missing in "          \
                                               << testpaths::models_dir_for_tests(); \
      GTEST_SKIP() << "models missing; run scripts/download_models.py";         \
    }                                                                           \
  } while (0)
