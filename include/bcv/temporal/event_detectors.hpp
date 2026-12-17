#pragma once

#include <cstdint>
#include <optional>

namespace bcv {

// Tracks runs of eye closure. update() returns the duration of a closure run that just ended.
class ClosureTracker {
public:
    std::optional<std::int64_t> update(std::int64_t ts_ms, std::optional<bool> closed);
    // Length of the closure run in progress, 0 if eyes are open or unknown.
    std::int64_t current_ms(std::int64_t ts_ms) const;

private:
    std::optional<std::int64_t> closed_since_;
    std::int64_t last_ts_ = 0;
};

// A yawn is the mouth held open above a threshold for at least min_ms. Counted once per opening,
// when it reaches min_ms. Laughing and talking open the mouth in short bursts and do not count.
class YawnDetector {
public:
    YawnDetector(float mar_threshold, std::int64_t min_ms)
        : threshold_(mar_threshold), min_ms_(min_ms) {}
    // Returns true on the frame a yawn is recognised.
    bool update(std::int64_t ts_ms, std::optional<float> mar);

private:
    float threshold_;
    std::int64_t min_ms_;
    std::optional<std::int64_t> open_since_;
    bool counted_ = false;
};

// A nod is a fast head drop (head_down rising by at least `amplitude` above the baseline within
// `drop_ms`) followed by recovery to below half the amplitude within `recover_ms`.
class NodDetector {
public:
    NodDetector(float amplitude, std::int64_t drop_ms, std::int64_t recover_ms)
        : amplitude_(amplitude), drop_ms_(drop_ms), recover_ms_(recover_ms) {}
    // `delta` is head_down minus baseline. Returns true on the frame a nod completes.
    bool update(std::int64_t ts_ms, std::optional<float> delta);

private:
    enum class Phase { Up, Dropped };
    float amplitude_;
    std::int64_t drop_ms_;
    std::int64_t recover_ms_;
    Phase phase_ = Phase::Up;
    std::optional<std::int64_t> up_ts_;  // last time the head was near baseline
    std::int64_t dropped_ts_ = 0;
};

}  // namespace bcv
