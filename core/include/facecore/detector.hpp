#pragma once
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/objdetect/face.hpp>

namespace facecore {

struct DetectedFace {
  cv::Rect box;     // clamped to the image
  cv::Mat row;      // 1x15 CV_32F YuNet output row, as alignCrop expects
  float confidence;
};

cv::Rect clamp_box(const cv::Rect& r, const cv::Size& img);

// YuNet face detector. Not thread-safe; FaceEngine serializes calls.
class Detector {
 public:
  explicit Detector(const std::string& onnx_path);
  std::vector<DetectedFace> detect(const cv::Mat& bgr);

 private:
  cv::Ptr<cv::FaceDetectorYN> net_;
};

}  // namespace facecore
