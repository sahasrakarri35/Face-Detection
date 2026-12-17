#include <bcv/features/geometry.hpp>
#include <bcv/tracking/one_euro.hpp>

#include <cmath>

namespace bcv {

namespace {
float alpha(float cutoff_hz, float dt_s) {
    const float tau = 1.0f / (2.0f * 3.14159265f * cutoff_hz);
    return 1.0f / (1.0f + tau / dt_s);
}
}  // namespace

float OneEuroFilter::filter(float x, std::int64_t ts_ms) {
    if (!last_ts_ || ts_ms <= *last_ts_) {
        last_ts_ = ts_ms;
        x_prev_ = x;
        dx_prev_ = 0.0f;
        return x;
    }
    const float dt = static_cast<float>(ts_ms - *last_ts_) / 1000.0f;
    last_ts_ = ts_ms;
    const float dx = (x - x_prev_) / dt;
    const float a_d = alpha(d_cutoff_, dt);
    dx_prev_ = a_d * dx + (1.0f - a_d) * dx_prev_;
    const float cutoff = min_cutoff_ + beta_ * std::fabs(dx_prev_);
    const float a = alpha(cutoff, dt);
    x_prev_ = a * x + (1.0f - a) * x_prev_;
    return x_prev_;
}

PoseSmoother::PoseSmoother(float min_cutoff_hz, float beta, float d_cutoff_hz, float min_score)
    : min_score_(min_score),
      filters_(kNumKeypoints, Axis{OneEuroFilter{min_cutoff_hz, beta, d_cutoff_hz},
                                   OneEuroFilter{min_cutoff_hz, beta, d_cutoff_hz}}) {}

PoseFrame PoseSmoother::smooth(const PoseFrame& p) {
    PoseFrame out = p;
    for (std::size_t i = 0; i < kNumKeypoints; ++i) {
        if (!geom::usable(p.kp[i], min_score_)) {
            filters_[i].x.reset();
            filters_[i].y.reset();
            continue;
        }
        out.kp[i].x = filters_[i].x.filter(p.kp[i].x, p.ts_ms);
        out.kp[i].y = filters_[i].y.filter(p.kp[i].y, p.ts_ms);
    }
    return out;
}

void PoseSmoother::reset() {
    for (auto& f : filters_) {
        f.x.reset();
        f.y.reset();
    }
}

}  // namespace bcv
