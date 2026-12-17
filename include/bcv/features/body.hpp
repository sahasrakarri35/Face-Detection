#pragma once

#include <bcv/core/types.hpp>

#include <optional>
#include <span>

namespace bcv {

// Angle in degrees between the hip-midpoint -> shoulder-midpoint line and image vertical.
// 0 is upright; grows as the trunk leans or collapses sideways.
std::optional<float> trunk_angle_deg(const Keypoint& l_shoulder, const Keypoint& r_shoulder,
                                     const Keypoint& l_hip, const Keypoint& r_hip,
                                     float min_score);

// Absolute angle in degrees of the shoulder line versus image horizontal.
std::optional<float> shoulder_roll_deg(const Keypoint& l_shoulder, const Keypoint& r_shoulder,
                                       float min_score);

// Vertical distance from ear midpoint down to the nose, divided by shoulder width.
// Grows when the head pitches down. Scale-invariant.
std::optional<float> head_down_ratio(const Keypoint& nose, const Keypoint& l_ear,
                                     const Keypoint& r_ear, const Keypoint& l_shoulder,
                                     const Keypoint& r_shoulder, float min_score);

// Vertical distance from ear midpoint down to shoulder midpoint, divided by shoulder width.
// Shrinks when the shoulders collapse up toward the ears or the head sinks.
std::optional<float> neck_ratio(const Keypoint& l_ear, const Keypoint& r_ear,
                                const Keypoint& l_shoulder, const Keypoint& r_shoulder,
                                float min_score);

// Smallest wrist-to-target distance divided by shoulder width. Uses whichever wrists are
// confident; nullopt if neither is, or the target or shoulders are not.
std::optional<float> hand_to_point_ratio(const Keypoint& target, const Keypoint& l_wrist,
                                         const Keypoint& r_wrist, const Keypoint& l_shoulder,
                                         const Keypoint& r_shoulder, float min_score);

// Mean speed of the points confident in both frames, in torso lengths per second.
// nullopt if dt <= 0, torso length <= 0 or no point is confident in both frames.
std::optional<float> motion_energy(std::span<const Keypoint> prev, std::span<const Keypoint> cur,
                                   std::int64_t dt_ms, float torso_length, float min_score);

}  // namespace bcv
