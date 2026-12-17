#include <bcv/fusion/fsm.hpp>

namespace bcv {

State BehaviorFsm::candidate(const Scores& s) const {
    if (!s.present) return State::Absent;
    if (!s.quality_ok) return State::Unknown;
    const auto& c = cfg_;
    const auto pick = [this](State st, float enter, float exit) {
        return state_ == st ? exit : enter;
    };

    bool asleep = false;
    if (s.eyes_visible) {
        asleep = s.eyes_closed >= pick(State::Asleep, c.eyes_closed_enter, c.eyes_closed_exit) &&
                 s.motion <= pick(State::Asleep, c.asleep_motion_enter, c.asleep_motion_exit);
    } else {
        asleep = s.motion <=
                     pick(State::Asleep, c.asleep_hidden_eyes_motion_enter, c.asleep_motion_exit) &&
                 s.slump >= pick(State::Asleep, c.slump_enter, c.slump_exit) &&
                 s.head_down >= pick(State::Asleep, c.head_down_enter, c.head_down_exit);
    }
    if (asleep) return State::Asleep;

    int signals = 0;
    signals += s.perclos >= pick(State::Drowsy, c.perclos_enter, c.perclos_exit) ? 1 : 0;
    signals += s.yawns_per_10min >= c.yawns_per_10min_enter ? 1 : 0;
    signals += s.nods_per_min >= c.nods_per_min_enter ? 1 : 0;
    signals += s.long_blinks_per_min >= c.long_blinks_per_min_enter ? 1 : 0;
    signals += s.microsleeps_per_min >= c.microsleeps_per_min_enter ? 1 : 0;
    if (signals >= c.drowsy_min_signals) return State::Drowsy;

    if (s.slump >= pick(State::Slumped, c.slump_enter, c.slump_exit) &&
        s.head_down >= pick(State::Slumped, c.head_down_enter, c.head_down_exit)) {
        return State::Slumped;
    }

    if (s.motion < pick(State::Inactive, c.inactive_motion_enter, c.inactive_motion_exit) &&
        s.hand_activity < pick(State::Inactive, c.inactive_hand_enter, c.inactive_hand_exit)) {
        return State::Inactive;
    }
    return State::Alert;
}

std::int64_t BehaviorFsm::dwell_ms(State s) const {
    switch (s) {
        case State::Alert:
            return cfg_.alert_dwell_ms;
        case State::Asleep:
            return cfg_.asleep_dwell_ms;
        case State::Drowsy:
            return cfg_.drowsy_dwell_ms;
        case State::Slumped:
            return cfg_.slumped_dwell_ms;
        case State::Inactive:
            return cfg_.inactive_dwell_ms;
        case State::Absent:
            return cfg_.absent_dwell_ms;
        case State::Unknown:
            return 0;
    }
    return 0;
}

void BehaviorFsm::set_state(State to, std::int64_t ts_ms) {
    transition_ = Transition{state_, to, ts_ms};
    state_ = to;
}

State BehaviorFsm::update(const Scores& s, std::int64_t ts_ms) {
    transition_.reset();
    if (last_ts_ && ts_ms <= *last_ts_) return state_;
    const bool gap = last_ts_ && ts_ms - *last_ts_ > cfg_.max_gap_ms;
    last_ts_ = ts_ms;
    if (gap) {
        // We did not observe the gap, so nothing that needed sustained evidence still holds.
        pending_.reset();
        if (state_ != State::Unknown) set_state(State::Unknown, ts_ms);
    }

    const State c = candidate(s);
    if (c == State::Unknown) {
        pending_.reset();
        if (state_ != State::Unknown) set_state(State::Unknown, ts_ms);
        return state_;
    }
    if (c == state_) {
        pending_.reset();
        return state_;
    }
    if (c == State::Absent && state_ != State::Unknown) {
        // Nobody in view: say we do not know until absence is confirmed.
        set_state(State::Unknown, ts_ms);
    }
    if (pending_ && *pending_ == c) {
        pending_last_seen_ = ts_ms;
    } else if (!pending_ || ts_ms - pending_last_seen_ > cfg_.candidate_grace_ms) {
        pending_ = c;
        pending_since_ = ts_ms;
        pending_last_seen_ = ts_ms;
    } else {
        return state_;  // brief excursion to another candidate: keep the pending one
    }
    if (ts_ms - pending_since_ >= dwell_ms(c)) {
        set_state(c, ts_ms);
        pending_.reset();
    }
    return state_;
}

}  // namespace bcv
