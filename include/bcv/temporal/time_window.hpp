#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <optional>

namespace bcv {

// Time-weighted sliding window over optional samples. Each sample stands for the time until the
// next sample, capped at max_gap_ms, so irregular frame rates do not bias the statistics and a
// stall does not stretch one stale value. The newest sample has no duration yet.
class TimeWindow {
public:
    TimeWindow(std::int64_t span_ms, std::int64_t max_gap_ms);

    // Samples with a timestamp not after the newest one are ignored.
    void push(std::int64_t ts_ms, std::optional<float> value);
    void clear();

    // Fraction of measured time for which pred(value) holds. nullopt if nothing measured.
    std::optional<float> fraction(const std::function<bool(float)>& pred) const;
    // Time-weighted mean of measured values. nullopt if nothing measured.
    std::optional<float> mean() const;
    // Measured time / span, in [0, 1].
    float coverage() const;
    std::size_t size() const { return samples_.size(); }

private:
    struct Sample {
        std::int64_t ts_ms;
        std::optional<float> value;
    };
    template <typename F>
    void for_each_weighted(F&& f) const;

    std::int64_t span_ms_;
    std::int64_t max_gap_ms_;
    std::deque<Sample> samples_;
};

// Counts timestamps of discrete events (yawns, nods, blinks) inside a trailing window.
class EventCounter {
public:
    explicit EventCounter(std::int64_t span_ms) : span_ms_(span_ms) {}
    void add(std::int64_t ts_ms) { events_.push_back(ts_ms); }
    // Events in (now - span, now].
    int count(std::int64_t now_ms);
    // count scaled to events per `per_ms`.
    float rate(std::int64_t now_ms, std::int64_t per_ms);
    void clear() { events_.clear(); }

private:
    std::int64_t span_ms_;
    std::deque<std::int64_t> events_;
};

}  // namespace bcv
