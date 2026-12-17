#include "facecore/embedder.hpp"

namespace facecore {

Embedder::Embedder(const std::string& onnx_path)
    : net_(cv::FaceRecognizerSF::create(onnx_path, "")) {}

Embedding Embedder::embed(const cv::Mat& bgr, const DetectedFace& face) {
  cv::Mat aligned, feature;
  net_->alignCrop(bgr, face.row, aligned);
  net_->feature(aligned, feature);
  cv::Mat normalized;
  cv::normalize(feature.reshape(1, 1), normalized);  // L2
  return Embedding(normalized.begin<float>(), normalized.end<float>());
}

}  // namespace facecore
