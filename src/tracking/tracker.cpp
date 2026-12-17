#include <bcv/features/geometry.hpp>
#include <bcv/tracking/tracker.hpp>

#include <algorithm>

namespace bcv {

std::optional<Box> keypoint_box(const PoseFrame& p, float min_score) {
    Box b{1e30f, 1e30f, -1e30f, -1e30f};
    int n = 0;
    for (const auto& k : p.kp) {
        if (!geom::usable(k, min_score)) continue;
        b.x0 = std::min(b.x0, k.x);
        b.y0 = std::min(b.y0, k.y);
        b.x1 = std::max(b.x1, k.x);
        b.y1 = std::max(b.y1, k.y);
        ++n;
    }
    if (n < 2) return std::nullopt;
    return b;
}

float iou(const Box& a, const Box& b) {
    const float ix = std::max(0.0f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
    const float iy = std::max(0.0f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
    const float inter = ix * iy;
    const float uni = a.area() + b.area() - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

Tracker::Tracker(float iou_threshold, std::int64_t max_missed_ms, float min_score)
    : iou_threshold_(iou_threshold), max_missed_ms_(max_missed_ms), min_score_(min_score) {}

std::vector<PoseFrame> Tracker::update(std::int64_t ts_ms, std::span<const PoseFrame> poses) {
    std::vector<PoseFrame> out;
    std::vector<Box> boxes;
    for (const auto& p : poses) {
        if (auto b = keypoint_box(p, min_score_)) {
            out.push_back(p);
            boxes.push_back(*b);
        }
    }

    // Greedy matching, best IoU pairs first.
    struct Pair {
        float iou;
        std::size_t det, trk;
    };
    std::vector<Pair> pairs;
    for (std::size_t d = 0; d < boxes.size(); ++d) {
        for (std::size_t t = 0; t < tracks_.size(); ++t) {
            const float v = iou(boxes[d], tracks_[t].box);
            if (v >= iou_threshold_) pairs.push_back({v, d, t});
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& a, const Pair& b) { return a.iou > b.iou; });
    std::vector<bool> det_used(boxes.size(), false), trk_used(tracks_.size(), false);
    for (const auto& pr : pairs) {
        if (det_used[pr.det] || trk_used[pr.trk]) continue;
        det_used[pr.det] = trk_used[pr.trk] = true;
        tracks_[pr.trk].box = boxes[pr.det];
        tracks_[pr.trk].last_seen_ms = ts_ms;
        out[pr.det].track_id = tracks_[pr.trk].id;
    }
    for (std::size_t d = 0; d < boxes.size(); ++d) {
        if (det_used[d]) continue;
        tracks_.push_back({next_id_, boxes[d], ts_ms});
        out[d].track_id = next_id_++;
    }
    std::erase_if(tracks_, [&](const Track& t) { return ts_ms - t.last_seen_ms > max_missed_ms_; });

    const auto alive = [&](int id) {
        return std::any_of(tracks_.begin(), tracks_.end(),
                           [id](const Track& t) { return t.id == id; });
    };
    if (!primary_ || !alive(*primary_)) {
        primary_.reset();
        float best = -1.0f;
        for (std::size_t d = 0; d < out.size(); ++d) {
            if (boxes[d].area() > best) {
                best = boxes[d].area();
                primary_ = out[d].track_id;
            }
        }
    }
    for (auto& p : out) p.ts_ms = ts_ms;
    return out;
}

}  // namespace bcv
