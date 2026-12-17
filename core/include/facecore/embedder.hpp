#pragma once
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/objdetect/face.hpp>

#include "facecore/detector.hpp"
#include "facecore/types.hpp"

namespace facecore {

// SFace face embedder. Not thread-safe; FaceEngine serializes calls.
class Embedder {
 public:
  explicit Embedder(const std::string& onnx_path);
  // 128 floats, L2-normalized.
  Embedding embed(const cv::Mat& bgr, const DetectedFace& face);

 private:
  cv::Ptr<cv::FaceRecognizerSF> net_;
};

}  // namespace facecore
