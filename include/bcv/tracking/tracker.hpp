#pragma once

#include <bcv/core/types.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace bcv {

struct Box {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float area() const { return (x1 - x0) * (y1 - y0); }
};

// Bounding box of the confident keypoints. nullopt if fewer than 2 are confident.
std::optional<Box> keypoint_box(const PoseFrame& p, float min_score);
float iou(const Box& a, const Box& b);

// Gives each detected person a stable ID across frames by greedy IoU matching, and picks one
// primary person (the one being monitored): the current primary while it is still tracked,
// otherwise the largest person in view.
class Tracker {
public:
    Tracker(float iou_threshold, std::int64_t max_missed_ms, float min_score);

    // Assigns track_id on each pose and returns them. Poses without a usable box are dropped.
    std::vector<PoseFrame> update(std::int64_t ts_ms, std::span<const PoseFrame> poses);
    std::optional<int> primary() const { return primary_; }

private:
    struct Track {
        int id;
        Box box;
        std::int64_t last_seen_ms;
    };
    float iou_threshold_;
    std::int64_t max_missed_ms_;
    float min_score_;
    int next_id_ = 1;
    std::vector<Track> tracks_;
    std::optional<int> primary_;
};

}  // namespace bcv
