#include <bcv/temporal/time_window.hpp>

#include <algorithm>

namespace bcv {

TimeWindow::TimeWindow(std::int64_t span_ms, std::int64_t max_gap_ms)
    : span_ms_(span_ms), max_gap_ms_(max_gap_ms) {}

void TimeWindow::push(std::int64_t ts_ms, std::optional<float> value) {
    if (!samples_.empty() && ts_ms <= samples_.back().ts_ms) return;
    samples_.push_back({ts_ms, value});
    while (samples_.front().ts_ms < ts_ms - span_ms_) samples_.pop_front();
}

void TimeWindow::clear() { samples_.clear(); }

template <typename F>
void TimeWindow::for_each_weighted(F&& f) const {
    for (std::size_t i = 0; i + 1 < samples_.size(); ++i) {
        if (!samples_[i].value) continue;
        const std::int64_t dt =
            std::min(samples_[i + 1].ts_ms - samples_[i].ts_ms, max_gap_ms_);
        f(*samples_[i].value, static_cast<double>(dt));
    }
}

std::optional<float> TimeWindow::fraction(const std::function<bool(float)>& pred) const {
    double total = 0.0, hit = 0.0;
    for_each_weighted([&](float v, double w) {
        total += w;
        if (pred(v)) hit += w;
    });
    if (total <= 0.0) return std::nullopt;
    return static_cast<float>(hit / total);
}

std::optional<float> TimeWindow::mean() const {
    double total = 0.0, sum = 0.0;
    for_each_weighted([&](float v, double w) {
        total += w;
        sum += v * w;
    });
    if (total <= 0.0) return std::nullopt;
    return static_cast<float>(sum / total);
}

float TimeWindow::coverage() const {
    double total = 0.0;
    for_each_weighted([&](float, double w) { total += w; });
    return static_cast<float>(std::min(1.0, total / static_cast<double>(span_ms_)));
}

int EventCounter::count(std::int64_t now_ms) {
    while (!events_.empty() && events_.front() <= now_ms - span_ms_) events_.pop_front();
    return static_cast<int>(std::count_if(events_.begin(), events_.end(),
                                          [now_ms](std::int64_t t) { return t <= now_ms; }));
}

float EventCounter::rate(std::int64_t now_ms, std::int64_t per_ms) {
    return static_cast<float>(count(now_ms)) * static_cast<float>(per_ms) /
           static_cast<float>(span_ms_);
}

}  // namespace bcv
