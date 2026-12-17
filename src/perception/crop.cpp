#include <bcv/perception/crop.hpp>

namespace bcv {

CropTransform make_crop(const Box& b, int in_w, int in_h, float padding) {
    CropTransform t;
    t.in_w = in_w;
    t.in_h = in_h;
    t.cx = (b.x0 + b.x1) * 0.5f;
    t.cy = (b.y0 + b.y1) * 0.5f;
    float w = (b.x1 - b.x0) * padding;
    float h = (b.y1 - b.y0) * padding;
    const float aspect = static_cast<float>(in_w) / static_cast<float>(in_h);
    if (w > h * aspect) {
        h = w / aspect;
    } else {
        w = h * aspect;
    }
    t.sw = w;
    t.sh = h;
    return t;
}

std::array<float, 6> crop_affine(const CropTransform& t) {
    const float sx = static_cast<float>(t.in_w) / t.sw;
    const float sy = static_cast<float>(t.in_h) / t.sh;
    return {sx,   0.0f, static_cast<float>(t.in_w) * 0.5f - sx * t.cx,
            0.0f, sy,   static_cast<float>(t.in_h) * 0.5f - sy * t.cy};
}

Keypoint input_to_source(const Keypoint& in, const CropTransform& t) {
    return {in.x / static_cast<float>(t.in_w) * t.sw + t.cx - t.sw * 0.5f,
            in.y / static_cast<float>(t.in_h) * t.sh + t.cy - t.sh * 0.5f, in.score};
}

}  // namespace bcv
