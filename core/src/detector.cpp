#include "facecore/detector.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace facecore {

namespace {
constexpr float kScoreThreshold = 0.9f;
constexpr float kNmsThreshold = 0.3f;
// YuNet row: x, y, w, h, then 5 landmarks as (x, y) pairs, then the score.
constexpr int kCoordColumns = 14;
constexpr int kScoreColumn = 14;
// YuNet misses faces much larger than ~300 px, e.g. someone close to the
// camera, so detection runs on a copy whose longest side is at most this.
constexpr int kMaxDetectSide = 640;
}  // namespace

cv::Rect clamp_box(const cv::Rect& r, const cv::Size& img) {
  return r & cv::Rect(0, 0, img.width, img.height);
}

Detector::Detector(const std::string& onnx_path)
    : net_(cv::FaceDetectorYN::create(onnx_path, "", cv::Size(320, 320), kScoreThreshold,
                                      kNmsThreshold)) {}

std::vector<DetectedFace> Detector::detect(const cv::Mat& bgr) {
  if (bgr.empty()) return {};

  const double scale =
      std::min(1.0, double(kMaxDetectSide) / std::max(bgr.cols, bgr.rows));
  cv::Mat input = bgr;
  if (scale < 1.0) cv::resize(bgr, input, cv::Size(), scale, scale, cv::INTER_AREA);

  net_->setInputSize(input.size());
  cv::Mat rows;
  net_->detect(input, rows);

  std::vector<DetectedFace> faces;
  for (int i = 0; i < rows.rows; ++i) {
    cv::Mat row = rows.row(i).clone();
    float* r = row.ptr<float>();
    for (int c = 0; c < kCoordColumns; ++c) r[c] = float(r[c] / scale);
    cv::Rect box(cvRound(r[0]), cvRound(r[1]), cvRound(r[2]), cvRound(r[3]));
    box = clamp_box(box, bgr.size());
    if (box.empty()) continue;
    faces.push_back({box, row, r[kScoreColumn]});
  }
  return faces;
}

}  // namespace facecore
