#pragma once
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "facecore/detector.hpp"
#include "facecore/embedder.hpp"
#include "facecore/people_store.hpp"
#include "facecore/types.hpp"

namespace facecore {

struct EnrollError : std::runtime_error {
  EnrollError(int index, const std::string& msg) : std::runtime_error(msg), image_index(index) {}
  int image_index;  // 0-based
};

// Ties detection, embedding, matching and storage together. Thread-safe.
class FaceEngine {
 public:
  FaceEngine(Detector d, Embedder e, PeopleStore& store, float threshold);

  std::vector<Result> recognize(const cv::Mat& image);
  // Each image must contain exactly one face, else EnrollError for the first bad one.
  Person enroll(const std::string& name, const std::vector<cv::Mat>& images);
  bool remove(int64_t id);
  std::vector<Person> list();

 private:
  void refresh_cache();  // caller holds the exclusive lock

  Detector detector_;
  Embedder embedder_;
  PeopleStore& store_;
  float threshold_;
  std::mutex net_mutex_;          // OpenCV DNN nets are not safe to share across threads
  std::shared_mutex data_mutex_;  // guards gallery_ and store_
  std::vector<StoredEmbedding> gallery_;
};

}  // namespace facecore
