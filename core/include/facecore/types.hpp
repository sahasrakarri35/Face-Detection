#pragma once
// Plain data types shared across facecore and the server.
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace facecore {

// 128 floats, L2-normalized (SFace output).
using Embedding = std::vector<float>;

struct Person {
  int64_t id;
  std::string name;
  int samples;
};

struct StoredEmbedding {
  int64_t person_id;
  std::string name;
  Embedding vec;
};

// For Unknown: person_id = -1, name = "Unknown", score = best score seen (0 if none).
struct Match {
  int64_t person_id;
  std::string name;
  float score;
};

struct Result {
  cv::Rect box;
  std::string name;
  float score;
};

// OpenCV's published cosine threshold for SFace.
constexpr float kDefaultThreshold = 0.363f;

inline const char* kUnknownName = "Unknown";

}  // namespace facecore
