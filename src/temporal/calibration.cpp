#include <bcv/temporal/calibration.hpp>

#include <algorithm>

namespace bcv {

namespace {
std::optional<float> median(std::vector<float> v, int min_samples) {
    if (static_cast<int>(v.size()) < min_samples || v.empty()) return std::nullopt;
    const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
}
void add(std::vector<float>& v, const std::optional<float>& x) {
    if (x) v.push_back(*x);
}
}  // namespace

void Calibrator::reset() {
    start_ms_.reset();
    last_ms_.reset();
    for (auto* v : {&ear_, &trunk_, &roll_, &head_, &neck_}) v->clear();
    baseline_.reset();
}

void Calibrator::push(const Features& f) {
    if (done()) return;
    const bool gap = last_ms_ && f.ts_ms - *last_ms_ > cfg_.max_gap_ms;
    if (!f.upper_body_visible || gap) {
        reset();
        if (!f.upper_body_visible) return;
    }
    if (!start_ms_) start_ms_ = f.ts_ms;
    last_ms_ = f.ts_ms;
    add(ear_, f.ear);
    add(trunk_, f.trunk_deg);
    add(roll_, f.roll_deg);
    add(head_, f.head_down);
    add(neck_, f.neck);
    if (f.ts_ms - *start_ms_ >= cfg_.duration_ms) {
        baseline_ = Baseline{median(ear_, cfg_.min_samples), median(trunk_, cfg_.min_samples),
                             median(roll_, cfg_.min_samples), median(head_, cfg_.min_samples),
                             median(neck_, cfg_.min_samples)};
    }
}

float Calibrator::progress(std::int64_t now_ms) const {
    if (done()) return 1.0f;
    if (!start_ms_ || cfg_.duration_ms <= 0) return 0.0f;
    const float p = static_cast<float>(now_ms - *start_ms_) / static_cast<float>(cfg_.duration_ms);
    return std::clamp(p, 0.0f, 1.0f);
}

}  // namespace bcv
