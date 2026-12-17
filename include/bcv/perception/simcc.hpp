#pragma once

#include <bcv/core/types.hpp>

#include <span>
#include <vector>

namespace bcv {

// Decodes SimCC outputs: simcc_x is [k, wx] and simcc_y is [k, wy], row-major. Each keypoint is
// the argmax bin divided by split_ratio (model input pixels); its score is the smaller of the two
// maxima, clamped at 0. Throws std::invalid_argument if the spans do not match the shape.
std::vector<Keypoint> decode_simcc(std::span<const float> simcc_x, std::span<const float> simcc_y,
                                   int k, int wx, int wy, float split_ratio);

}  // namespace bcv
