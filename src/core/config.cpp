#include <bcv/core/config.hpp>

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <type_traits>
#include <variant>
#include <vector>

namespace bcv {

namespace {

constexpr State kAllStates[] = {State::Unknown, State::Absent, State::Alert, State::Inactive,
                                State::Slumped, State::Drowsy, State::Asleep};

enum class Range { Any, NonNegative, Unit, Positive };

template <typename T>
struct Field {
    using Member = std::variant<float T::*, std::int64_t T::*, int T::*, bool T::*>;
    Field(const char* n, Member m, Range r = Range::NonNegative) : name(n), member(m), range(r) {}
    const char* name;
    Member member;
    Range range;
};

[[noreturn]] void fail(const std::string& key, const std::string& why) {
    throw ConfigError("config: " + key + ": " + why);
}

template <typename V>
V scalar_as(const YAML::Node& n, const std::string& key, const char* type_name) {
    if (!n.IsScalar()) fail(key, std::string("expected ") + type_name);
    try {
        return n.as<V>();
    } catch (const YAML::Exception&) {
        fail(key, std::string("expected ") + type_name + ", got '" + n.Scalar() + "'");
    }
}

void check_range(double v, Range r, const std::string& key) {
    if (!std::isfinite(v)) fail(key, "must be a finite number");
    switch (r) {
        case Range::Any:
            break;
        case Range::NonNegative:
            if (v < 0) fail(key, "must be >= 0");
            break;
        case Range::Positive:
            if (v <= 0) fail(key, "must be > 0");
            break;
        case Range::Unit:
            if (v < 0 || v > 1) fail(key, "must be in [0, 1]");
            break;
    }
}

template <typename T>
void read_section(const YAML::Node& root, const char* section, T& obj,
                  const std::vector<Field<T>>& fields) {
    const YAML::Node node = root[section];
    if (!node || node.IsNull()) return;
    if (!node.IsMap()) fail(section, "expected a mapping");
    for (const auto& kv : node) {
        const std::string name = kv.first.as<std::string>();
        const std::string key = std::string(section) + "." + name;
        const Field<T>* field = nullptr;
        for (const auto& f : fields) {
            if (name == f.name) field = &f;
        }
        if (field == nullptr) fail(key, "unknown key");
        std::visit(
            [&](auto member) {
                using M = std::remove_reference_t<decltype(obj.*member)>;
                if constexpr (std::is_same_v<M, bool>) {
                    obj.*member = scalar_as<bool>(kv.second, key, "true or false");
                } else if constexpr (std::is_same_v<M, float>) {
                    const double v = scalar_as<double>(kv.second, key, "a number");
                    check_range(v, field->range, key);
                    obj.*member = static_cast<float>(v);
                } else {
                    const auto v = scalar_as<std::int64_t>(kv.second, key, "an integer");
                    check_range(static_cast<double>(v), field->range, key);
                    obj.*member = static_cast<M>(v);
                }
            },
            field->member);
    }
}

void check_hysteresis(float enter, float exit, bool higher_is_worse, const char* name) {
    // For "at or above" thresholds the exit must be lower; for "below" thresholds, higher.
    if (higher_is_worse ? exit > enter : exit < enter) {
        fail(std::string("fsm.") + name, "exit threshold must be easier to meet than enter");
    }
}

void validate(const AppConfig& c) {
    const auto& f = c.fsm;
    check_hysteresis(f.eyes_closed_enter, f.eyes_closed_exit, true, "eyes_closed_exit");
    check_hysteresis(f.asleep_motion_enter, f.asleep_motion_exit, false, "asleep_motion_exit");
    check_hysteresis(f.perclos_enter, f.perclos_exit, true, "perclos_exit");
    check_hysteresis(f.slump_enter, f.slump_exit, true, "slump_exit");
    check_hysteresis(f.head_down_enter, f.head_down_exit, true, "head_down_exit");
    check_hysteresis(f.inactive_motion_enter, f.inactive_motion_exit, false,
                     "inactive_motion_exit");
    check_hysteresis(f.inactive_hand_enter, f.inactive_hand_exit, false, "inactive_hand_exit");
    if (c.quality.max_brightness <= c.quality.min_brightness) {
        fail("quality.max_brightness", "must be greater than quality.min_brightness");
    }
    if (c.engine.default_open_ear <= c.engine.closed_ear) {
        fail("engine.default_open_ear", "must be greater than engine.closed_ear");
    }
}

}  // namespace

const std::string& AppConfig::label(State s) const {
    auto it = labels.find(s);
    if (it != labels.end()) return it->second;
    static const std::map<State, std::string> names = [] {
        std::map<State, std::string> m;
        for (State st : kAllStates) m[st] = to_string(st);
        return m;
    }();
    return names.at(s);
}

AppConfig default_config() { return AppConfig{}; }

AppConfig parse_config(const std::string& yaml_text) {
    YAML::Node root;
    try {
        root = YAML::Load(yaml_text);
    } catch (const YAML::Exception& e) {
        throw ConfigError(std::string("config: invalid YAML: ") + e.what());
    }
    AppConfig c = default_config();
    if (!root || root.IsNull()) return c;
    if (!root.IsMap()) throw ConfigError("config: top level must be a mapping");

    static const char* kSections[] = {"engine",  "calibration", "fsm",        "smoothing",
                                      "tracker", "quality",     "perception", "labels"};
    for (const auto& kv : root) {
        const std::string name = kv.first.as<std::string>();
        bool known = false;
        for (const char* s : kSections) known = known || name == s;
        if (!known) fail(name, "unknown section");
    }

    using E = EngineConfig;
    read_section<E>(root, "engine", c.engine,
                    {{"min_keypoint_score", &E::min_keypoint_score, Range::Unit},
                     {"max_gap_ms", &E::max_gap_ms, Range::Positive},
                     {"short_window_ms", &E::short_window_ms, Range::Positive},
                     {"perclos_window_ms", &E::perclos_window_ms, Range::Positive},
                     {"default_open_ear", &E::default_open_ear, Range::Positive},
                     {"closed_ear", &E::closed_ear},
                     {"closed_fraction", &E::closed_fraction, Range::Unit},
                     {"long_blink_ms", &E::long_blink_ms},
                     {"microsleep_ms", &E::microsleep_ms},
                     {"yawn_mar", &E::yawn_mar, Range::Positive},
                     {"yawn_min_ms", &E::yawn_min_ms},
                     {"nod_amplitude", &E::nod_amplitude, Range::Positive},
                     {"nod_drop_ms", &E::nod_drop_ms},
                     {"nod_recover_ms", &E::nod_recover_ms},
                     {"motion_ref", &E::motion_ref, Range::Positive},
                     {"hand_motion_ref", &E::hand_motion_ref, Range::Positive},
                     {"slump_trunk_deg", &E::slump_trunk_deg, Range::Positive},
                     {"slump_neck_drop", &E::slump_neck_drop, Range::Positive},
                     {"head_down_delta", &E::head_down_delta, Range::Positive}});

    using C = CalibrationConfig;
    read_section<C>(root, "calibration", c.calibration,
                    {{"duration_ms", &C::duration_ms},
                     {"max_gap_ms", &C::max_gap_ms, Range::Positive},
                     {"min_samples", &C::min_samples, Range::Positive}});

    using F = FsmConfig;
    read_section<F>(
        root, "fsm", c.fsm,
        {{"alert_dwell_ms", &F::alert_dwell_ms},
         {"asleep_dwell_ms", &F::asleep_dwell_ms},
         {"drowsy_dwell_ms", &F::drowsy_dwell_ms},
         {"slumped_dwell_ms", &F::slumped_dwell_ms},
         {"inactive_dwell_ms", &F::inactive_dwell_ms},
         {"absent_dwell_ms", &F::absent_dwell_ms},
         {"max_gap_ms", &F::max_gap_ms, Range::Positive},
         {"candidate_grace_ms", &F::candidate_grace_ms},
         {"eyes_closed_enter", &F::eyes_closed_enter, Range::Unit},
         {"eyes_closed_exit", &F::eyes_closed_exit, Range::Unit},
         {"asleep_motion_enter", &F::asleep_motion_enter, Range::Unit},
         {"asleep_motion_exit", &F::asleep_motion_exit, Range::Unit},
         {"asleep_hidden_eyes_motion_enter", &F::asleep_hidden_eyes_motion_enter, Range::Unit},
         {"drowsy_min_signals", &F::drowsy_min_signals, Range::Positive},
         {"perclos_enter", &F::perclos_enter, Range::Unit},
         {"perclos_exit", &F::perclos_exit, Range::Unit},
         {"yawns_per_10min_enter", &F::yawns_per_10min_enter},
         {"nods_per_min_enter", &F::nods_per_min_enter},
         {"long_blinks_per_min_enter", &F::long_blinks_per_min_enter},
         {"microsleeps_per_min_enter", &F::microsleeps_per_min_enter},
         {"slump_enter", &F::slump_enter, Range::Unit},
         {"slump_exit", &F::slump_exit},
         {"head_down_enter", &F::head_down_enter, Range::Unit},
         {"head_down_exit", &F::head_down_exit, Range::Unit},
         {"inactive_motion_enter", &F::inactive_motion_enter, Range::Unit},
         {"inactive_motion_exit", &F::inactive_motion_exit, Range::Unit},
         {"inactive_hand_enter", &F::inactive_hand_enter, Range::Unit},
         {"inactive_hand_exit", &F::inactive_hand_exit, Range::Unit}});

    using S = SmoothingConfig;
    read_section<S>(root, "smoothing", c.smoothing,
                    {{"enabled", &S::enabled},
                     {"min_cutoff", &S::min_cutoff, Range::Positive},
                     {"beta", &S::beta},
                     {"d_cutoff", &S::d_cutoff, Range::Positive}});

    using T = TrackerConfig;
    read_section<T>(root, "tracker", c.tracker,
                    {{"iou_threshold", &T::iou_threshold, Range::Unit},
                     {"max_missed_ms", &T::max_missed_ms},
                     {"min_keypoint_score", &T::min_keypoint_score, Range::Unit}});

    using Q = QualityConfig;
    read_section<Q>(root, "quality", c.quality,
                    {{"min_brightness", &Q::min_brightness},
                     {"max_brightness", &Q::max_brightness},
                     {"min_sharpness", &Q::min_sharpness},
                     {"max_frozen_ms", &Q::max_frozen_ms, Range::Positive}});

    using P = PerceptionConfig;
    read_section<P>(root, "perception", c.perception,
                    {{"detector_score", &P::detector_score, Range::Unit},
                     {"detector_nms_iou", &P::detector_nms_iou, Range::Unit},
                     {"max_people", &P::max_people, Range::Positive},
                     {"crop_padding", &P::crop_padding, Range::Positive},
                     {"detect_every_n_frames", &P::detect_every_n_frames, Range::Positive},
                     {"intra_op_threads", &P::intra_op_threads}});

    if (const YAML::Node labels = root["labels"]; labels && !labels.IsNull()) {
        if (!labels.IsMap()) fail("labels", "expected a mapping");
        for (const auto& kv : labels) {
            const std::string name = kv.first.as<std::string>();
            const std::string key = "labels." + name;
            bool found = false;
            for (State st : kAllStates) {
                if (name == to_string(st)) {
                    c.labels[st] = scalar_as<std::string>(kv.second, key, "a string");
                    found = true;
                }
            }
            if (!found) fail(key, "unknown state");
        }
    }

    validate(c);
    return c;
}

AppConfig load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw ConfigError("config: cannot read file '" + path + "'");
    std::stringstream ss;
    ss << in.rdbuf();
    return parse_config(ss.str());
}

}  // namespace bcv
