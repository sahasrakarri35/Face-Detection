#pragma once

#include <bcv/core/types.hpp>
#include <bcv/fusion/scores.hpp>

#include <cstdint>
#include <optional>

namespace bcv {

// Thresholds come in enter / exit pairs (hysteresis). A candidate state must hold continuously
// for its dwell time before the machine switches to it, which rejects flicker.
struct FsmConfig {
    std::int64_t alert_dwell_ms = 2000;
    std::int64_t asleep_dwell_ms = 5000;
    std::int64_t drowsy_dwell_ms = 10000;
    std::int64_t slumped_dwell_ms = 30000;
    std::int64_t inactive_dwell_ms = 120000;
    std::int64_t absent_dwell_ms = 30000;
    std::int64_t max_gap_ms = 2000;  // longer gaps between frames reset to Unknown
    // While a candidate is pending, frames pointing at a *different* new state for up to this
    // long do not restart its dwell (a blink must not reset an inactivity timer). Frames that
    // support the current state always reset it, which keeps flicker rejection.
    std::int64_t candidate_grace_ms = 1000;

    float eyes_closed_enter = 0.8f;
    float eyes_closed_exit = 0.5f;
    float asleep_motion_enter = 0.2f;  // motion must be at or below
    float asleep_motion_exit = 0.35f;
    // When the eyes are not visible, sleep needs head down + slump + near-zero motion.
    float asleep_hidden_eyes_motion_enter = 0.1f;

    int drowsy_min_signals = 2;
    float perclos_enter = 0.15f;
    float perclos_exit = 0.10f;
    float yawns_per_10min_enter = 3.0f;
    float nods_per_min_enter = 2.0f;
    float long_blinks_per_min_enter = 6.0f;
    float microsleeps_per_min_enter = 1.0f;

    float slump_enter = 0.95f;  // slump score 1.0 means at the configured threshold
    float slump_exit = 0.7f;
    float head_down_enter = 0.5f;
    float head_down_exit = 0.3f;

    float inactive_motion_enter = 0.1f;  // below
    float inactive_motion_exit = 0.2f;
    float inactive_hand_enter = 0.1f;
    float inactive_hand_exit = 0.2f;
};

struct Transition {
    State from;
    State to;
    std::int64_t ts_ms;
};

class BehaviorFsm {
public:
    explicit BehaviorFsm(const FsmConfig& cfg) : cfg_(cfg) {}

    State update(const Scores& s, std::int64_t ts_ms);
    State state() const { return state_; }
    // Set by the update() call that changed the state, cleared by the next one.
    const std::optional<Transition>& last_transition() const { return transition_; }
    // The state the evidence points to right now, before dwell is applied.
    State candidate(const Scores& s) const;

private:
    void set_state(State to, std::int64_t ts_ms);
    std::int64_t dwell_ms(State s) const;

    FsmConfig cfg_;
    State state_ = State::Unknown;
    std::optional<State> pending_;
    std::int64_t pending_since_ = 0;
    std::int64_t pending_last_seen_ = 0;
    std::optional<std::int64_t> last_ts_;
    std::optional<Transition> transition_;
};

}  // namespace bcv
