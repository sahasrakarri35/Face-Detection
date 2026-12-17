#pragma once

#include <bcv/core/types.hpp>

#include <cmath>
#include <initializer_list>

namespace bcv::geom {

inline bool usable(const Keypoint& k, float min_score) {
    // Written so NaN scores or coordinates fail the check.
    return k.score >= min_score && std::isfinite(k.x) && std::isfinite(k.y);
}

inline bool all_usable(std::initializer_list<const Keypoint*> ks, float min_score) {
    for (const Keypoint* k : ks) {
        if (!usable(*k, min_score)) return false;
    }
    return true;
}

inline float dist(const Keypoint& a, const Keypoint& b) { return std::hypot(a.x - b.x, a.y - b.y); }

inline Keypoint mid(const Keypoint& a, const Keypoint& b) {
    return {(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, a.score < b.score ? a.score : b.score};
}

inline constexpr float kEps = 1e-6f;
inline constexpr float kRadToDeg = 57.29577951308232f;

}  // namespace bcv::geom
