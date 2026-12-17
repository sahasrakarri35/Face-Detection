#include "facecore/face_engine.hpp"

#include <opencv2/imgproc.hpp>

#include "facecore/matcher.hpp"

namespace facecore {

namespace {

// Gray and BGRA uploads are accepted; the models want 3-channel BGR.
cv::Mat to_bgr(const cv::Mat& image) {
  cv::Mat out;
  switch (image.channels()) {
    case 1: cv::cvtColor(image, out, cv::COLOR_GRAY2BGR); break;
    case 4: cv::cvtColor(image, out, cv::COLOR_BGRA2BGR); break;
    default: out = image;
  }
  return out;
}

}  // namespace

FaceEngine::FaceEngine(Detector d, Embedder e, PeopleStore& store, float threshold)
    : detector_(std::move(d)), embedder_(std::move(e)), store_(store), threshold_(threshold) {
  std::unique_lock<std::shared_mutex> lock(data_mutex_);
  refresh_cache();
}

std::vector<Result> FaceEngine::recognize(const cv::Mat& image) {
  if (image.empty()) return {};
  const cv::Mat bgr = to_bgr(image);

  std::vector<DetectedFace> faces;
  std::vector<Embedding> embeddings;
  {
    std::lock_guard<std::mutex> nets(net_mutex_);
    faces = detector_.detect(bgr);
    for (const auto& f : faces) embeddings.push_back(embedder_.embed(bgr, f));
  }

  std::shared_lock<std::shared_mutex> lock(data_mutex_);
  std::vector<Result> results;
  for (size_t i = 0; i < faces.size(); ++i) {
    const Match m = best_match(embeddings[i], gallery_, threshold_);
    results.push_back({faces[i].box, m.name, m.score});
  }
  return results;
}

Person FaceEngine::enroll(const std::string& name, const std::vector<cv::Mat>& images) {
  std::vector<Embedding> embeddings;
  for (size_t i = 0; i < images.size(); ++i) {
    const cv::Mat bgr = to_bgr(images[i]);
    std::lock_guard<std::mutex> nets(net_mutex_);
    auto faces = detector_.detect(bgr);
    if (faces.empty()) throw EnrollError(int(i), "no face found");
    if (faces.size() > 1) throw EnrollError(int(i), "more than one face found");
    embeddings.push_back(embedder_.embed(bgr, faces[0]));
  }

  std::unique_lock<std::shared_mutex> lock(data_mutex_);
  const int64_t id = store_.add(name, embeddings);
  refresh_cache();
  return {id, name, int(embeddings.size())};
}

bool FaceEngine::remove(int64_t id) {
  std::unique_lock<std::shared_mutex> lock(data_mutex_);
  const bool removed = store_.remove(id);
  if (removed) refresh_cache();
  return removed;
}

std::vector<Person> FaceEngine::list() {
  // The store is not safe for concurrent use, so even reads take the write lock.
  std::unique_lock<std::shared_mutex> lock(data_mutex_);
  return store_.list();
}

void FaceEngine::refresh_cache() { gallery_ = store_.all_embeddings(); }

}  // namespace facecore
