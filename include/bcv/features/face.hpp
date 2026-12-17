#pragma once

#include <bcv/core/types.hpp>

#include <optional>
#include <span>

namespace bcv {

// Eye aspect ratio (Soukupova & Cech 2016) over 6 iBUG eye points p1..p6:
// (|p2-p6| + |p3-p5|) / (2 |p1-p4|). nullopt means "cannot measure", which is different from 0.
std::optional<float> eye_aspect_ratio(std::span<const Keypoint, 6> eye, float min_score);

// Mouth aspect ratio over the 8 inner-mouth points (iBUG 60..67): mean of the three vertical
// gaps divided by the corner-to-corner width.
std::optional<float> mouth_aspect_ratio(std::span<const Keypoint, 8> inner_mouth, float min_score);

}  // namespace bcv
