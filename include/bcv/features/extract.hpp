#pragma once

#include <bcv/core/types.hpp>

#include <optional>

namespace bcv {

// Per-frame measurements for one person. Every field is nullopt when it cannot be measured
// (low confidence, occluded, out of view); nullopt is never treated as 0 downstream.
struct Features {
    std::int64_t ts_ms = 0;
    std::optional<float> ear;          // mean eye aspect ratio of the visible eyes
    std::optional<float> mar;          // inner-mouth aspect ratio
    std::optional<float> trunk_deg;    // trunk angle from vertical (needs hips in view)
    std::optional<float> roll_deg;     // shoulder line roll
    std::optional<float> head_down;    // nose below ear line, in shoulder widths
    std::optional<float> neck;         // ear line above shoulder line, in shoulder widths
    std::optional<float> hand_face;    // nearest wrist to chin, in shoulder widths
    std::optional<float> motion;       // body keypoint speed, torso lengths / s
    std::optional<float> hand_motion;  // wrist + finger speed, torso lengths / s
    bool upper_body_visible = false;   // nose and both shoulders confident
};

// prev may be null (first frame of a track). Pure: no I/O, no OpenCV.
Features extract_features(const PoseFrame& cur, const PoseFrame* prev, float min_score);

}  // namespace bcv
