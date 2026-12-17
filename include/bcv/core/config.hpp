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

// Stage 2: frames failing these checks make the state Unknown instead of a guess.
struct QualityConfig {
    float min_brightness = 40.0f;  // mean gray level, 0..255
    float max_brightness = 225.0f;
    float min_sharpness = 15.0f;    // variance of the Laplacian
    float max_frozen_ms = 2000.0f;  // identical frames for this long = camera stalled
};

// Stage 3: detector + pose model settings (paths come from the command line).
struct PerceptionConfig {
    float detector_score = 0.5f;
    float detector_nms_iou = 0.45f;
    int max_people = 2;
    float crop_padding = 1.25f;
    // Run the person detector every N frames; in between, crop the pose model from the previous
    // frame's keypoints (much cheaper). 1 = detect on every frame.
    int detect_every_n_frames = 5;
    int intra_op_threads = 4;  // ONNX Runtime threads per model; 0 = runtime default
};

struct AppConfig {
    EngineConfig engine;
    CalibrationConfig calibration;
    FsmConfig fsm;
    SmoothingConfig smoothing;
    TrackerConfig tracker;
    QualityConfig quality;
    PerceptionConfig perception;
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
