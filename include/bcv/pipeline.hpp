#pragma once

#include <bcv/core/config.hpp>
#include <bcv/core/types.hpp>
#include <bcv/features/extract.hpp>
#include <bcv/fusion/fsm.hpp>
#include <bcv/fusion/score_engine.hpp>
#include <bcv/tracking/one_euro.hpp>
#include <bcv/tracking/tracker.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace bcv {

// Emitted on every state change. Carries the evidence that caused it so a human can audit it.
struct Event {
    std::int64_t ts_ms = 0;
    State from = State::Unknown;
    State to = State::Unknown;
    std::string label;  // display label for `to`
    int track_id = -1;
    Metrics metrics;
};

// Stages 4-7: tracking + smoothing -> features -> temporal scores -> FSM. Single-threaded and
// deterministic; time comes only from the timestamps passed in.
class Pipeline {
public:
    explicit Pipeline(const AppConfig& cfg);

    // One frame's detections (possibly none). `image_ok` is the quality gate verdict.
    std::optional<Event> process(std::int64_t ts_ms, std::span<const PoseFrame> people,
                                 bool image_ok = true);
    State state() const { return fsm_.state(); }
    const EngineOutput& last_output() const { return last_; }

private:
    AppConfig cfg_;
    Tracker tracker_;
    PoseSmoother smoother_;
    ScoreEngine engine_;
    BehaviorFsm fsm_;
    std::optional<PoseFrame> prev_;
    EngineOutput last_;
};

}  // namespace bcv
