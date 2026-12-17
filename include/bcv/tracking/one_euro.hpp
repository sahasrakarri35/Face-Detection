#pragma once

#include <bcv/core/types.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace bcv {

// One Euro filter (Casiez et al. 2012): low lag when moving, low jitter when still.
class OneEuroFilter {
public:
    OneEuroFilter(float min_cutoff_hz, float beta, float d_cutoff_hz)
        : min_cutoff_(min_cutoff_hz), beta_(beta), d_cutoff_(d_cutoff_hz) {}

    float filter(float x, std::int64_t ts_ms);
    void reset() { last_ts_.reset(); }

private:
    float min_cutoff_, beta_, d_cutoff_;
    std::optional<std::int64_t> last_ts_;
    float x_prev_ = 0.0f;
    float dx_prev_ = 0.0f;
};

// Smooths every keypoint of one track. Low-confidence points pass through unchanged and reset
// their filters, so a point that reappears does not drag a stale position along.
class PoseSmoother {
public:
    PoseSmoother(float min_cutoff_hz, float beta, float d_cutoff_hz, float min_score);
    PoseFrame smooth(const PoseFrame& p);
    void reset();

private:
    struct Axis {
        OneEuroFilter x, y;
    };
    float min_score_;
    std::vector<Axis> filters_;
};

}  // namespace bcv
