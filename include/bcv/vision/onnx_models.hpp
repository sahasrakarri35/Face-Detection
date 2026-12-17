#pragma once

#include <bcv/core/config.hpp>
#include <bcv/core/types.hpp>
#include <bcv/perception/detection.hpp>

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bcv {

struct TensorInfo {
    std::string name;
    std::vector<std::int64_t> shape;  // -1 for dynamic dimensions
};

class ModelError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct OnnxOptions {
    int intra_op_threads = 0;  // 0 = ONNX Runtime default
};

// YOLOX person detector exported by mmdeploy with NMS in the graph:
// input "input" [1,3,H,W] BGR 0..255 letterboxed (pad 114); outputs "dets" [1,N,5], "labels" [1,N].
class OnnxPersonDetector {
public:
    OnnxPersonDetector(const std::string& path, int input_size = 416, OnnxOptions opt = {});
    ~OnnxPersonDetector();
    std::vector<Detection> detect(const cv::Mat& bgr, float score_threshold, float nms_iou) const;
    const std::vector<TensorInfo>& inputs() const;
    const std::vector<TensorInfo>& outputs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// RTMW whole-body pose (SimCC head), exported by mmdeploy:
// input "input" [N,3,H,W] RGB normalised with ImageNet mean/std, top-down affine crop;
// outputs "simcc_x" [N,133,W*r], "simcc_y" [N,133,H*r], r = split ratio (2.0).
class OnnxPoseEstimator {
public:
    OnnxPoseEstimator(const std::string& path, OnnxOptions opt = {});
    ~OnnxPoseEstimator();
    // Keypoints in source pixels for the person inside `box`.
    PoseFrame estimate(const cv::Mat& bgr, const Box& box, float padding) const;
    int input_width() const;
    int input_height() const;
    const std::vector<TensorInfo>& inputs() const;
    const std::vector<TensorInfo>& outputs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Stage 3: detector -> pose for the most prominent people in the frame.
class WholebodyEstimator {
public:
    WholebodyEstimator(const std::string& detector_path, const std::string& pose_path,
                       const PerceptionConfig& cfg, OnnxOptions opt = {});
    // Not thread-safe: keeps the previous frame's poses for tracking frames.
    std::vector<PoseFrame> infer(const cv::Mat& bgr, std::int64_t ts_ms);
    int detector_runs() const { return detector_runs_; }

private:
    std::vector<Box> person_boxes(const cv::Mat& bgr);

    PerceptionConfig cfg_;
    OnnxPersonDetector detector_;
    OnnxPoseEstimator pose_;
    std::vector<PoseFrame> previous_;
    int frames_since_detect_ = 0;
    int detector_runs_ = 0;
};

}  // namespace bcv
