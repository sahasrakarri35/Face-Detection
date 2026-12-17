#include <bcv/temporal/event_detectors.hpp>

namespace bcv {

std::optional<std::int64_t> ClosureTracker::update(std::int64_t ts_ms, std::optional<bool> closed) {
    last_ts_ = ts_ms;
    if (!closed) {
        closed_since_.reset();
        return std::nullopt;
    }
    if (*closed) {
        if (!closed_since_) closed_since_ = ts_ms;
        return std::nullopt;
    }
    if (closed_since_) {
        const std::int64_t run = ts_ms - *closed_since_;
        closed_since_.reset();
        return run;
    }
    return std::nullopt;
}

std::int64_t ClosureTracker::current_ms(std::int64_t ts_ms) const {
    return closed_since_ ? ts_ms - *closed_since_ : 0;
}

bool YawnDetector::update(std::int64_t ts_ms, std::optional<float> mar) {
    if (!mar || *mar < threshold_) {
        open_since_.reset();
        counted_ = false;
        return false;
    }
    if (!open_since_) open_since_ = ts_ms;
    if (!counted_ && ts_ms - *open_since_ >= min_ms_) {
        counted_ = true;
        return true;
    }
    return false;
}

bool NodDetector::update(std::int64_t ts_ms, std::optional<float> delta) {
    if (!delta) {
        phase_ = Phase::Up;
        up_ts_.reset();
        return false;
    }
    const float d = *delta;
    if (phase_ == Phase::Up) {
        if (d < amplitude_ * 0.5f) {
            up_ts_ = ts_ms;
        } else if (d >= amplitude_ && up_ts_ && ts_ms - *up_ts_ <= drop_ms_) {
            phase_ = Phase::Dropped;
            dropped_ts_ = ts_ms;
        }
        return false;
    }
    // Dropped
    if (d < amplitude_ * 0.5f) {
        phase_ = Phase::Up;
        up_ts_ = ts_ms;
        return ts_ms - dropped_ts_ <= recover_ms_;
    }
    return false;
}

}  // namespace bcv
