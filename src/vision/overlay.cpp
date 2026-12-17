#include <bcv/vision/overlay.hpp>

#include <opencv2/imgproc.hpp>

#include <cstdio>

namespace bcv {

namespace {
cv::Scalar state_color(State s) {
    switch (s) {
        case State::Alert:
            return {80, 200, 80};
        case State::Inactive:
            return {0, 200, 255};
        case State::Slumped:
            return {0, 140, 255};
        case State::Drowsy:
            return {0, 80, 255};
        case State::Asleep:
            return {0, 0, 255};
        case State::Absent:
            return {160, 160, 160};
        case State::Unknown:
            return {200, 200, 200};
    }
    return {200, 200, 200};
}

void text(cv::Mat& img, const std::string& s, cv::Point p, double scale, cv::Scalar c) {
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, {0, 0, 0}, 4, cv::LINE_AA);
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, 1, cv::LINE_AA);
}
}  // namespace

void draw_overlay(cv::Mat& img, const OverlayInfo& info) {
    for (const auto& p : info.people) {
        const bool primary = p.track_id == info.primary_track;
        const cv::Scalar body = primary ? cv::Scalar(255, 200, 0) : cv::Scalar(120, 120, 120);
        for (std::size_t i = 0; i < kNumKeypoints; ++i) {
            const auto& k = p.kp[i];
            if (k.score < info.min_score) continue;
            const int r = i < wb::kBodyCount ? 4 : 1;
            cv::circle(img, {static_cast<int>(k.x), static_cast<int>(k.y)}, r,
                       i < wb::kBodyCount ? body : cv::Scalar(255, 255, 255), cv::FILLED,
                       cv::LINE_AA);
        }
    }

    const cv::Scalar sc = state_color(info.state);
    cv::rectangle(img, {0, 0, img.cols, 44}, {0, 0, 0}, cv::FILLED);
    text(img, info.state_label, {12, 32}, 1.0, sc);

    char buf[96];
    std::snprintf(buf, sizeof buf, "%.1f FPS  %.0f ms", info.fps, info.latency_ms);
    text(img, buf, {img.cols - 300, 28}, 0.55, {230, 230, 230});

    // Camera-active indicator.
    cv::circle(img, {img.cols - 20, 22}, 8, {0, 0, 255}, cv::FILLED, cv::LINE_AA);

    int y = 70;
    if (info.calibration_progress < 1.0f) {
        const int w = img.cols - 24;
        cv::rectangle(img, {12, y - 14, w, 12}, {80, 80, 80}, cv::FILLED);
        cv::rectangle(img, {12, y - 14, static_cast<int>(w * info.calibration_progress), 12},
                      {255, 200, 0}, cv::FILLED);
        text(img, "Calibrating: sit normally and face the camera", {12, y + 16}, 0.55,
             {255, 255, 255});
        y += 40;
    }
    if (!info.quality.ok && !info.quality.reason.empty()) {
        text(img, "Image: " + info.quality.reason, {12, y}, 0.6, {0, 0, 255});
    }
}

}  // namespace bcv
