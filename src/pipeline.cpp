#include <bcv/pipeline.hpp>

#include <algorithm>

namespace bcv {

Pipeline::Pipeline(const AppConfig& cfg)
    : cfg_(cfg),
      tracker_(cfg.tracker.iou_threshold, cfg.tracker.max_missed_ms,
               cfg.tracker.min_keypoint_score),
      smoother_(cfg.smoothing.min_cutoff, cfg.smoothing.beta, cfg.smoothing.d_cutoff,
                cfg.engine.min_keypoint_score),
      engine_(cfg.engine, cfg.calibration),
      fsm_(cfg.fsm) {}

std::optional<Event> Pipeline::process(std::int64_t ts_ms, std::span<const PoseFrame> people,
                                       bool image_ok) {
    const auto tracked = tracker_.update(ts_ms, people);
    const auto primary = tracker_.primary();
    const PoseFrame* person = nullptr;
    for (const auto& p : tracked) {
        if (primary && p.track_id == *primary) person = &p;
    }

    if (person == nullptr) {
        prev_.reset();
        smoother_.reset();
        last_ = engine_.update(ts_ms, nullptr, image_ok);
    } else {
        if (prev_ && prev_->track_id != person->track_id) {
            prev_.reset();
            smoother_.reset();
        }
        const PoseFrame cur = cfg_.smoothing.enabled ? smoother_.smooth(*person) : *person;
        const Features f =
            extract_features(cur, prev_ ? &*prev_ : nullptr, cfg_.engine.min_keypoint_score);
        last_ = engine_.update(ts_ms, &f, image_ok);
        prev_ = cur;
    }

    fsm_.update(last_.scores, ts_ms);
    const auto& tr = fsm_.last_transition();
    if (!tr) return std::nullopt;
    Event e;
    e.ts_ms = tr->ts_ms;
    e.from = tr->from;
    e.to = tr->to;
    e.label = cfg_.label(tr->to);
    e.track_id = person ? person->track_id : -1;
    e.metrics = last_.metrics;
    return e;
}

}  // namespace bcv
