#include <bcv/features/face.hpp>
#include <bcv/features/geometry.hpp>

namespace bcv {

using geom::dist;

std::optional<float> eye_aspect_ratio(std::span<const Keypoint, 6> e, float min_score) {
    for (const auto& k : e) {
        if (!geom::usable(k, min_score)) return std::nullopt;
    }
    const float width = dist(e[0], e[3]);
    if (width < geom::kEps) return std::nullopt;
    return (dist(e[1], e[5]) + dist(e[2], e[4])) / (2.0f * width);
}

std::optional<float> mouth_aspect_ratio(std::span<const Keypoint, 8> m, float min_score) {
    for (const auto& k : m) {
        if (!geom::usable(k, min_score)) return std::nullopt;
    }
    const float width = dist(m[0], m[4]);
    if (width < geom::kEps) return std::nullopt;
    const float gaps = dist(m[1], m[7]) + dist(m[2], m[6]) + dist(m[3], m[5]);
    return gaps / 3.0f / width;
}

}  // namespace bcv
