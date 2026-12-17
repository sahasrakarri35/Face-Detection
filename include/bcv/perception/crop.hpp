#pragma once

#include <bcv/core/types.hpp>
#include <bcv/tracking/tracker.hpp>

#include <array>

namespace bcv {

// Top-down crop for the pose model, matching rtmlib / mmpose: centre on the person box, enlarge
// by `padding`, then grow one side so the crop has the model input's aspect ratio.
struct CropTransform {
    float cx = 0, cy = 0;    // crop centre, source pixels
    float sw = 0, sh = 0;    // crop size, source pixels
    int in_w = 0, in_h = 0;  // model input size
};

CropTransform make_crop(const Box& person, int in_w, int in_h, float padding = 1.25f);

// Row-major 2x3 affine matrix mapping source pixels to model input pixels.
std::array<float, 6> crop_affine(const CropTransform& t);

// Maps a point from model input pixels back to source pixels.
Keypoint input_to_source(const Keypoint& in, const CropTransform& t);

}  // namespace bcv
