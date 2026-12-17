#include "facecore/detector.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace facecore {

namespace {
// YuNet's own default is 0.9, which drops faces in dim light or partly out of
// frame (their scores fall to ~0.7). 0.6 keeps those and still finds nothing
// in empty, noisy or face-free scenes (see Detector.NoFalseFacesInEmptyFrames).
constexpr float kScoreThreshold = 0.6f;
constexpr float kNmsThreshold = 0.3f;
// YuNet row: x, y, w, h, then 5 landmarks as (x, y) pairs, then the score.
constexpr int kCoordColumns = 14;
constexpr int kScoreColumn = 14;
// YuNet misses faces much larger than ~300 px, e.g. someone close to the
// camera, so detection runs on a copy whose longest side is at most this.
constexpr int kMaxDetectSide = 640;
// Nothing narrower than this can hold a face, and YuNet/resize can fail on
// 1-pixel strips, so such images simply have no faces.
constexpr int kMinSide = 10;
}  // namespace

cv::Rect clamp_box(const cv::Rect& r, const cv::Size& img) {
  return r & cv::Rect(0, 0, img.width, img.height);
}

Detector::Detector(const std::string& onnx_path)
    : net_(cv::FaceDetectorYN::create(onnx_path, "", cv::Size(320, 320), kScoreThreshold,
                                      kNmsThreshold)) {}

std::vector<DetectedFace> Detector::detect(const cv::Mat& bgr) {
  if (bgr.empty() || std::min(bgr.cols, bgr.rows) < kMinSide) return {};

  const double scale =
      std::min(1.0, double(kMaxDetectSide) / std::max(bgr.cols, bgr.rows));
  cv::Mat input = bgr;
  if (scale < 1.0) {
    const cv::Size size(std::max(1, cvRound(bgr.cols * scale)), std::max(1, cvRound(bgr.rows * scale)));
    cv::resize(bgr, input, size, 0, 0, cv::INTER_AREA);
  }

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
