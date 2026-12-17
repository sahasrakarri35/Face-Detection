#include <bcv/fusion/score_engine.hpp>

#include <algorithm>
#include <cmath>

namespace bcv {

namespace {
constexpr std::int64_t kMinute = 60000;
constexpr std::int64_t kTenMinutes = 600000;

std::optional<float> diff(const std::optional<float>& a, const std::optional<float>& b) {
    if (!a || !b) return std::nullopt;
    return *a - *b;
}
float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }
}  // namespace

ScoreEngine::ScoreEngine(const EngineConfig& cfg, const CalibrationConfig& cal)
    : cfg_(cfg),
      calibrator_(cal),
      closure_(cfg.perclos_window_ms, cfg.max_gap_ms),
      motion_(cfg.short_window_ms, cfg.max_gap_ms),
      hand_motion_(cfg.short_window_ms, cfg.max_gap_ms),
      slump_(cfg.short_window_ms, cfg.max_gap_ms),
      head_down_(cfg.short_window_ms, cfg.max_gap_ms),
      yawn_(cfg.yawn_mar, cfg.yawn_min_ms),
      nod_(cfg.nod_amplitude, cfg.nod_drop_ms, cfg.nod_recover_ms),
      yawns_(kTenMinutes),
      nods_(kMinute),
      long_blinks_(kMinute),
      microsleeps_(kMinute) {}

EngineOutput ScoreEngine::update(std::int64_t ts, const Features* f, bool image_ok) {
    EngineOutput out;
    if (f == nullptr) {
        out.scores.present = false;
        out.scores.quality_ok = false;
        for (TimeWindow* w : {&closure_, &motion_, &hand_motion_, &slump_, &head_down_}) {
            w->push(ts, std::nullopt);
        }
        closure_runs_.update(ts, std::nullopt);
        yawn_.update(ts, std::nullopt);
        nod_.update(ts, std::nullopt);
        out.calibrated = calibrator_.done();
        return out;
    }

    if (!calibrator_.done()) {
        calibrator_.push(*f);
        out.metrics["calibration_progress"] = calibrator_.progress(ts);
    }
    out.calibrated = calibrator_.done();
    const Baseline base = calibrator_.baseline().value_or(Baseline{});
    Scores& s = out.scores;
    Metrics& m = out.metrics;

    // Eyes.
    std::optional<float> closure;
    if (f->ear) {
        const float open = base.ear.value_or(cfg_.default_open_ear);
        const float range = std::max(open - cfg_.closed_ear, 1e-3f);
        closure = clamp01((open - *f->ear) / range);
        m["ear"] = *f->ear;
        m["eye_closure"] = *closure;
    }
    s.eyes_visible = closure.has_value();
    s.eyes_closed = closure.value_or(0.0f);
    closure_.push(ts, closure);
    const float cf = cfg_.closed_fraction;
    s.perclos = closure_.fraction([cf](float v) { return v >= cf; }).value_or(0.0f);
    m["perclos"] = s.perclos;

    std::optional<bool> closed;
    if (closure) closed = *closure >= cf;
    if (const auto run = closure_runs_.update(ts, closed)) {
        if (*run >= cfg_.long_blink_ms) long_blinks_.add(ts);
        if (*run >= cfg_.microsleep_ms) microsleeps_.add(ts);
    }
    m["eyes_closed_ms"] = static_cast<float>(closure_runs_.current_ms(ts));
    s.long_blinks_per_min = static_cast<float>(long_blinks_.count(ts));
    s.microsleeps_per_min = static_cast<float>(microsleeps_.count(ts));

    // Mouth and head events.
    if (f->mar) m["mar"] = *f->mar;
    if (yawn_.update(ts, f->mar)) yawns_.add(ts);
    s.yawns_per_10min = static_cast<float>(yawns_.count(ts));  // window is 10 min
    const auto head_delta = diff(f->head_down, base.head_down);
    if (head_delta) m["head_down_delta"] = *head_delta;
    if (nod_.update(ts, head_delta)) nods_.add(ts);
    s.nods_per_min = static_cast<float>(nods_.count(ts));
    m["yawns_per_10min"] = s.yawns_per_10min;
    m["nods_per_min"] = s.nods_per_min;
    m["long_blinks_per_min"] = s.long_blinks_per_min;
    m["microsleeps_per_min"] = s.microsleeps_per_min;

    // Motion. No measurement means no evidence of inactivity, so the score stays neutral (1).
    motion_.push(ts, f->motion);
    hand_motion_.push(ts, f->hand_motion ? f->hand_motion : f->motion);
    if (const auto mm = motion_.mean()) {
        m["motion"] = *mm;
        s.motion = clamp01(*mm / cfg_.motion_ref);
    }
    if (const auto hm = hand_motion_.mean()) {
        m["hand_motion"] = *hm;
        s.hand_activity = clamp01(*hm / cfg_.hand_motion_ref);
    }

    // Posture versus the calibrated baseline.
    std::optional<float> slump_raw;
    if (const auto dt = diff(f->trunk_deg, base.trunk_deg)) {
        m["trunk_delta_deg"] = *dt;
        slump_raw = *dt / cfg_.slump_trunk_deg;
    }
    if (f->neck && base.neck && *base.neck > 1e-3f) {
        const float drop = (*base.neck - *f->neck) / *base.neck;
        m["neck_drop"] = drop;
        const float v = drop / cfg_.slump_neck_drop;
        slump_raw = slump_raw ? std::max(*slump_raw, v) : v;
    }
    slump_.push(ts, slump_raw ? std::optional<float>(clamp01(*slump_raw)) : std::nullopt);
    s.slump = slump_.mean().value_or(0.0f);
    m["slump"] = s.slump;

    head_down_.push(ts, head_delta);
    const float hd = cfg_.head_down_delta;
    s.head_down = head_down_.fraction([hd](float v) { return v >= hd; }).value_or(0.0f);
    m["head_down"] = s.head_down;

    if (f->roll_deg) m["shoulder_roll_deg"] = *f->roll_deg;
    if (f->hand_face) m["hand_to_chin"] = *f->hand_face;

    s.present = true;
    s.quality_ok = image_ok && f->upper_body_visible && out.calibrated;
    return out;
}

}  // namespace bcv
