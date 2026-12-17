#include <bcv/vision/quality_gate.hpp>

#include <opencv2/imgproc.hpp>

namespace bcv {

QualityReport QualityGate::check(const cv::Mat& bgr, std::int64_t ts_ms) {
    QualityReport r;
    if (bgr.empty()) {
        r.reason = "empty";
        return r;
    }
    // Work on a fixed-width gray copy so thresholds do not depend on camera resolution.
    cv::Mat gray, small;
    if (bgr.channels() == 3) {
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = bgr;
    }
    const double scale = 320.0 / gray.cols;
    cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_AREA);

    r.brightness = static_cast<float>(cv::mean(small)[0]);
    cv::Mat lap;
    cv::Laplacian(small, lap, CV_32F);
    cv::Scalar mu, sigma;
    cv::meanStdDev(lap, mu, sigma);
    r.sharpness = static_cast<float>(sigma[0] * sigma[0]);

    if (!prev_small_.empty() && prev_small_.size() == small.size() &&
        cv::norm(small, prev_small_, cv::NORM_L1) / static_cast<double>(small.total()) < 0.25) {
        // The scene has been unchanged since the previous frame was captured.
        if (!unchanged_since_) unchanged_since_ = prev_ts_;
        r.frozen = static_cast<float>(ts_ms - *unchanged_since_) >= cfg_.max_frozen_ms;
    } else {
        unchanged_since_.reset();
    }
    prev_small_ = small.clone();
    prev_ts_ = ts_ms;

    if (r.brightness < cfg_.min_brightness) {
        r.reason = "too dark";
    } else if (r.brightness > cfg_.max_brightness) {
        r.reason = "too bright";
    } else if (r.sharpness < cfg_.min_sharpness) {
        r.reason = "blurry";
    } else if (r.frozen) {
        r.reason = "frozen";
    }
    r.ok = r.reason.empty();
    return r;
}

}  // namespace bcv
