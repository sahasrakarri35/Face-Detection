#include <bcv/features/body.hpp>
#include <bcv/features/geometry.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace bcv {

using geom::all_usable;
using geom::dist;
using geom::mid;

std::optional<float> trunk_angle_deg(const Keypoint& ls, const Keypoint& rs, const Keypoint& lh,
                                     const Keypoint& rh, float min_score) {
    if (!all_usable({&ls, &rs, &lh, &rh}, min_score)) return std::nullopt;
    const Keypoint s = mid(ls, rs);
    const Keypoint h = mid(lh, rh);
    const float dx = s.x - h.x;
    const float dy = h.y - s.y;  // image y grows downward; upright trunk has dy > 0
    if (std::hypot(dx, dy) < geom::kEps) return std::nullopt;
    return std::atan2(std::fabs(dx), dy) * geom::kRadToDeg;
}

std::optional<float> shoulder_roll_deg(const Keypoint& ls, const Keypoint& rs, float min_score) {
    if (!all_usable({&ls, &rs}, min_score)) return std::nullopt;
    const float dx = std::fabs(ls.x - rs.x);
    const float dy = std::fabs(ls.y - rs.y);
    if (std::hypot(dx, dy) < geom::kEps) return std::nullopt;
    return std::atan2(dy, dx) * geom::kRadToDeg;
}

std::optional<float> head_down_ratio(const Keypoint& nose, const Keypoint& le, const Keypoint& re,
                                     const Keypoint& ls, const Keypoint& rs, float min_score) {
    if (!all_usable({&nose, &le, &re, &ls, &rs}, min_score)) return std::nullopt;
    const float sw = dist(ls, rs);
    if (sw < geom::kEps) return std::nullopt;
    return (nose.y - mid(le, re).y) / sw;
}

std::optional<float> neck_ratio(const Keypoint& le, const Keypoint& re, const Keypoint& ls,
                                const Keypoint& rs, float min_score) {
    if (!all_usable({&le, &re, &ls, &rs}, min_score)) return std::nullopt;
    const float sw = dist(ls, rs);
    if (sw < geom::kEps) return std::nullopt;
    return (mid(ls, rs).y - mid(le, re).y) / sw;
}

std::optional<float> hand_to_point_ratio(const Keypoint& target, const Keypoint& lw,
                                         const Keypoint& rw, const Keypoint& ls, const Keypoint& rs,
                                         float min_score) {
    if (!all_usable({&target, &ls, &rs}, min_score)) return std::nullopt;
    const float sw = dist(ls, rs);
    if (sw < geom::kEps) return std::nullopt;
    float best = std::numeric_limits<float>::infinity();
    for (const Keypoint* w : {&lw, &rw}) {
        if (geom::usable(*w, min_score)) best = std::min(best, dist(*w, target));
    }
    if (!std::isfinite(best)) return std::nullopt;
    return best / sw;
}

std::optional<float> motion_energy(std::span<const Keypoint> prev, std::span<const Keypoint> cur,
                                   std::int64_t dt_ms, float torso_length, float min_score) {
    if (dt_ms <= 0 || !(torso_length > geom::kEps) || prev.size() != cur.size()) {
        return std::nullopt;
    }
    double sum = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < cur.size(); ++i) {
        if (geom::usable(prev[i], min_score) && geom::usable(cur[i], min_score)) {
            sum += dist(prev[i], cur[i]);
            ++n;
        }
    }
    if (n == 0) return std::nullopt;
    const double px_per_s = sum / n / (static_cast<double>(dt_ms) / 1000.0);
    return static_cast<float>(px_per_s / torso_length);
}

}  // namespace bcv
