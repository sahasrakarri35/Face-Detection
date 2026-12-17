#pragma once

#include <bcv/features/extract.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace bcv {

// Per-person neutral baseline: medians over the calibration period. A field stays nullopt when
// it was not measurable often enough (for example hips out of view on a laptop camera).
struct Baseline {
    std::optional<float> ear;
    std::optional<float> trunk_deg;
    std::optional<float> roll_deg;
    std::optional<float> head_down;
    std::optional<float> neck;
};

struct CalibrationConfig {
    std::int64_t duration_ms = 30000;
    std::int64_t max_gap_ms = 1000;  // a longer gap (person left, camera stalled) restarts it
    int min_samples = 10;            // per field
};

class Calibrator {
public:
    explicit Calibrator(const CalibrationConfig& cfg) : cfg_(cfg) {}

    // Frames without a visible upper body interrupt calibration like a gap does.
    void push(const Features& f);
    void reset();
    bool done() const { return baseline_.has_value(); }
    const std::optional<Baseline>& baseline() const { return baseline_; }
    // 0..1 progress of the current attempt.
    float progress(std::int64_t now_ms) const;

private:
    CalibrationConfig cfg_;
    std::optional<std::int64_t> start_ms_;
    std::optional<std::int64_t> last_ms_;
    std::vector<float> ear_, trunk_, roll_, head_, neck_;
    std::optional<Baseline> baseline_;
};

}  // namespace bcv
