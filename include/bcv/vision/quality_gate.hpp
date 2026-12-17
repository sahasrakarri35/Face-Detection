#pragma once

#include <bcv/core/config.hpp>

#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <string>

namespace bcv {

struct QualityReport {
    float brightness = 0.0f;  // mean gray level 0..255
    float sharpness = 0.0f;   // variance of the Laplacian
    bool frozen = false;      // identical to previous frames for max_frozen_ms
    bool ok = false;
    std::string reason;  // empty when ok: "too dark", "too bright", "blurry", "frozen", "empty"
};

// Stage 2: rejects frames the pose model should not be trusted on. Stateful only for the
// frozen-camera check.
class QualityGate {
public:
    explicit QualityGate(const QualityConfig& cfg) : cfg_(cfg) {}
    QualityReport check(const cv::Mat& bgr, std::int64_t ts_ms);

private:
    QualityConfig cfg_;
    cv::Mat prev_small_;
    std::optional<std::int64_t> unchanged_since_;
    std::int64_t prev_ts_ = 0;
};

}  // namespace bcv
