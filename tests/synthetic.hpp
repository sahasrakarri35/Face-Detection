#pragma once
// Synthetic COCO-WholeBody poses for tests. A seated person facing a 640x480 camera.

#include <bcv/core/types.hpp>

#include <cmath>
#include <cstdint>

namespace synth {

using bcv::Keypoint;
using bcv::PoseFrame;
namespace wb = bcv::wb;

inline constexpr float kOpenEar = 0.3f;
inline constexpr float kShoulderWidth = 120.0f;

inline void set(PoseFrame& p, std::size_t i, float x, float y) { p.kp[i] = {x, y, 1.0f}; }

// 6 iBUG eye points centred at (cx, cy), 20 px wide, EAR == ear.
inline void eye(PoseFrame& p, std::size_t begin, float cx, float cy, float ear) {
    const float w = 20.0f, h = ear * w;
    set(p, begin + 0, cx - w / 2, cy);
    set(p, begin + 1, cx - w / 6, cy - h / 2);
    set(p, begin + 2, cx + w / 6, cy - h / 2);
    set(p, begin + 3, cx + w / 2, cy);
    set(p, begin + 4, cx + w / 6, cy + h / 2);
    set(p, begin + 5, cx - w / 6, cy + h / 2);
}

// 8 inner-mouth points centred at (cx, cy), 30 px wide, MAR == mar.
inline void mouth(PoseFrame& p, float cx, float cy, float mar) {
    const float w = 30.0f, h = mar * w;
    const std::size_t b = wb::kInnerMouth;
    set(p, b + 0, cx - w / 2, cy);
    set(p, b + 1, cx - w / 4, cy - h / 2);
    set(p, b + 2, cx, cy - h / 2);
    set(p, b + 3, cx + w / 4, cy - h / 2);
    set(p, b + 4, cx + w / 2, cy);
    set(p, b + 5, cx + w / 4, cy + h / 2);
    set(p, b + 6, cx, cy + h / 2);
    set(p, b + 7, cx - w / 4, cy + h / 2);
}

inline void hand(PoseFrame& p, std::size_t begin, float wx, float wy) {
    for (std::size_t i = 0; i < 21; ++i) {
        const float a = static_cast<float>(i) * 0.3f;
        set(p, begin + i, wx + 15.0f * std::cos(a), wy + 15.0f * std::sin(a));
    }
}

inline PoseFrame upright(std::int64_t ts_ms) {
    PoseFrame p;
    p.ts_ms = ts_ms;
    p.track_id = 1;
    set(p, wb::kNose, 320, 215);
    set(p, wb::kLeftEye, 335, 195);
    set(p, wb::kRightEye, 305, 195);
    set(p, wb::kLeftEar, 350, 200);
    set(p, wb::kRightEar, 290, 200);
    set(p, wb::kLeftShoulder, 380, 300);
    set(p, wb::kRightShoulder, 260, 300);
    set(p, wb::kLeftElbow, 400, 380);
    set(p, wb::kRightElbow, 240, 380);
    set(p, wb::kLeftWrist, 360, 420);
    set(p, wb::kRightWrist, 280, 420);
    set(p, wb::kLeftHip, 370, 470);
    set(p, wb::kRightHip, 270, 470);
    // Generic face outline, then the measured parts on top.
    for (std::size_t i = 0; i < 68; ++i) {
        const float a = static_cast<float>(i) / 68.0f * 6.2832f;
        set(p, wb::face(i), 320 + 30 * std::cos(a), 220 + 40 * std::sin(a));
    }
    set(p, wb::kChin, 320, 260);
    eye(p, wb::kEyeA, 300, 195, kOpenEar);
    eye(p, wb::kEyeB, 340, 195, kOpenEar);
    mouth(p, 320, 240, 0.0f);
    hand(p, wb::kLeftHandBegin, 360, 420);
    hand(p, wb::kRightHandBegin, 280, 420);
    return p;
}

inline PoseFrame shifted(PoseFrame p, float dx, float dy) {
    for (auto& k : p.kp) {
        k.x += dx;
        k.y += dy;
    }
    return p;
}

inline PoseFrame with_eyes(PoseFrame p, float ear) {
    eye(p, wb::kEyeA, p.kp[wb::kEyeA].x + 10, p.kp[wb::kEyeA].y, ear);
    eye(p, wb::kEyeB, p.kp[wb::kEyeB].x + 10, p.kp[wb::kEyeB].y, ear);
    return p;
}

inline PoseFrame with_mouth(PoseFrame p, float mar) {
    const auto& c = p.kp[wb::kInnerMouth];
    mouth(p, c.x + 15, c.y, mar);
    return p;
}

// Moves the whole head (nose, eyes, ears, face) by dy pixels.
inline PoseFrame head_moved(PoseFrame p, float dy) {
    for (std::size_t i : {wb::kNose, wb::kLeftEye, wb::kRightEye, wb::kLeftEar, wb::kRightEar}) {
        p.kp[i].y += dy;
    }
    for (std::size_t i = 0; i < 68; ++i) p.kp[wb::face(i)].y += dy;
    return p;
}

// Pitches the head down: nose and face move down relative to the ears.
inline PoseFrame head_pitched(PoseFrame p, float shoulder_widths) {
    const float dy = shoulder_widths * kShoulderWidth;
    p.kp[wb::kNose].y += dy;
    p.kp[wb::kLeftEye].y += dy;
    p.kp[wb::kRightEye].y += dy;
    for (std::size_t i = 0; i < 68; ++i) p.kp[wb::face(i)].y += dy;
    return p;
}

// Slumped: head sinks toward the shoulders and pitches down, trunk leans.
inline PoseFrame slumped(PoseFrame p) {
    p = head_moved(p, 35.0f);    // neck shortens by 35%
    p = head_pitched(p, 0.35f);  // and looks down
    for (std::size_t i : {wb::kLeftShoulder, wb::kRightShoulder}) p.kp[i].x += 60.0f;
    return p;
}

inline PoseFrame with_wrists(PoseFrame p, float lx, float ly, float rx, float ry) {
    set(p, wb::kLeftWrist, lx, ly);
    set(p, wb::kRightWrist, rx, ry);
    hand(p, wb::kLeftHandBegin, lx, ly);
    hand(p, wb::kRightHandBegin, rx, ry);
    return p;
}

}  // namespace synth
