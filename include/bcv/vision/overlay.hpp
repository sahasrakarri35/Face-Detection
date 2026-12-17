#pragma once

#include <bcv/core/types.hpp>
#include <bcv/vision/quality_gate.hpp>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace bcv {

struct OverlayInfo {
    std::vector<PoseFrame> people;
    int primary_track = -1;
    std::string state_label;
    State state = State::Unknown;
    float calibration_progress = 1.0f;  // < 1 while calibrating
    QualityReport quality;
    double fps = 0.0;
    double latency_ms = 0.0;
    float min_score = 0.3f;
};

// Draws keypoints, the state, calibration progress, quality problems, FPS and a red
// "CAMERA ACTIVE" indicator onto `img` in place.
void draw_overlay(cv::Mat& img, const OverlayInfo& info);

}  // namespace bcv
