#pragma once

#include <bcv/features/extract.hpp>
#include <bcv/fusion/scores.hpp>
#include <bcv/temporal/calibration.hpp>
#include <bcv/temporal/event_detectors.hpp>
#include <bcv/temporal/time_window.hpp>

#include <cstdint>
#include <map>
#include <string>

namespace bcv {

struct EngineConfig {
    float min_keypoint_score = 0.3f;
    std::int64_t max_gap_ms = 1000;
    std::int64_t short_window_ms = 10000;
    std::int64_t perclos_window_ms = 60000;

    float default_open_ear = 0.28f;  // used when calibration could not measure the eyes
    float closed_ear = 0.05f;        // EAR of a fully closed eye
    float closed_fraction = 0.8f;    // closure counted as "eyes closed" for PERCLOS
    std::int64_t long_blink_ms = 400;
    std::int64_t microsleep_ms = 1500;

    float yawn_mar = 0.6f;
    std::int64_t yawn_min_ms = 2000;

    float nod_amplitude = 0.25f;  // in shoulder widths
    std::int64_t nod_drop_ms = 600;
    std::int64_t nod_recover_ms = 3000;

    float motion_ref = 0.3f;       // torso lengths / s treated as fully active
    float hand_motion_ref = 0.5f;  // torso lengths / s treated as fully active

    float slump_trunk_deg = 20.0f;  // trunk angle increase versus baseline for slump score 1
    float slump_neck_drop = 0.15f;  // relative neck shortening versus baseline for slump score 1
    float head_down_delta = 0.25f;  // head_down increase versus baseline counted as "head down"
};

using Metrics = std::map<std::string, float>;

struct EngineOutput {
    Scores scores;
    Metrics metrics;  // the measured values behind the scores, for auditing
    bool calibrated = false;
};

// Turns per-frame features into the time-aggregated scores the FSM consumes. Deterministic:
// all time comes from the timestamps passed in.
class ScoreEngine {
public:
    ScoreEngine(const EngineConfig& cfg, const CalibrationConfig& cal);

    // `f` is null when no person is tracked. `image_ok` is the image quality gate's verdict.
    EngineOutput update(std::int64_t ts_ms, const Features* f, bool image_ok);
    const Calibrator& calibrator() const { return calibrator_; }

private:
    EngineConfig cfg_;
    Calibrator calibrator_;
    TimeWindow closure_;
    TimeWindow motion_;
    TimeWindow hand_motion_;
    TimeWindow slump_;
    TimeWindow head_down_;
    ClosureTracker closure_runs_;
    YawnDetector yawn_;
    NodDetector nod_;
    EventCounter yawns_;
    EventCounter nods_;
    EventCounter long_blinks_;
    EventCounter microsleeps_;
};

}  // namespace bcv
