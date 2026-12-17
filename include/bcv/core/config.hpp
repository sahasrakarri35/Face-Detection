#pragma once

#include <bcv/core/types.hpp>
#include <bcv/fusion/fsm.hpp>
#include <bcv/fusion/score_engine.hpp>
#include <bcv/temporal/calibration.hpp>

#include <map>
#include <stdexcept>
#include <string>

namespace bcv {

struct SmoothingConfig {
    bool enabled = true;
    float min_cutoff = 1.0f;  // Hz
    float beta = 0.05f;
    float d_cutoff = 1.0f;  // Hz
};

struct TrackerConfig {
    float iou_threshold = 0.3f;
    std::int64_t max_missed_ms = 1000;
    float min_keypoint_score = 0.3f;
};

struct AppConfig {
    EngineConfig engine;
    CalibrationConfig calibration;
    FsmConfig fsm;
    SmoothingConfig smoothing;
    TrackerConfig tracker;
    // Display label per state. Defaults are the measured names; map "slumped" to "sulking" etc.
    // only where that wording is appropriate for the deployment.
    std::map<State, std::string> labels;

    const std::string& label(State s) const;
};

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

AppConfig default_config();
// Parse YAML text. Throws ConfigError on unknown keys, wrong types, or invalid values.
AppConfig parse_config(const std::string& yaml_text);
// Load from a file. Throws ConfigError if the file cannot be read.
AppConfig load_config(const std::string& path);

}  // namespace bcv
