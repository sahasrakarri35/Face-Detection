#include <bcv/fusion/score_engine.hpp>

#include <gtest/gtest.h>

#include <functional>

#include "synthetic.hpp"

using namespace bcv;

namespace {

const CalibrationConfig kCal{.duration_ms = 1000, .max_gap_ms = 500, .min_samples = 5};

struct Harness {
    ScoreEngine engine{EngineConfig{}, kCal};
    PoseFrame prev{};
    bool has_prev = false;
    EngineOutput last;

    // Runs frames every 100 ms over [from, to], generating each pose with `make`.
    void run(std::int64_t from, std::int64_t to, const std::function<PoseFrame(std::int64_t)>& make,
             bool image_ok = true) {
        for (std::int64_t t = from; t <= to; t += 100) {
            PoseFrame p = make(t);
            p.ts_ms = t;
            Features f = extract_features(p, has_prev ? &prev : nullptr, 0.3f);
            last = engine.update(t, &f, image_ok);
            prev = p;
            has_prev = true;
        }
    }
    void calibrate() { run(0, 1000, [](std::int64_t t) { return synth::upright(t); }); }
};

// Small sway so the person is not perfectly still.
PoseFrame swaying(std::int64_t t) {
    return synth::shifted(synth::upright(t), (t / 100) % 2 ? 6.0f : -6.0f, 0.0f);
}

}  // namespace

TEST(ScoreEngine, UnknownQualityWhileCalibrating) {
    Harness h;
    h.run(0, 500, [](std::int64_t t) { return synth::upright(t); });
    EXPECT_FALSE(h.last.calibrated);
    EXPECT_FALSE(h.last.scores.quality_ok);
    EXPECT_TRUE(h.last.scores.present);
    EXPECT_GT(h.last.metrics.at("calibration_progress"), 0.0f);
}

TEST(ScoreEngine, NeutralAfterCalibration) {
    Harness h;
    h.calibrate();
    h.run(1100, 3000, swaying);
    const auto& s = h.last.scores;
    EXPECT_TRUE(h.last.calibrated);
    EXPECT_TRUE(s.quality_ok);
    EXPECT_TRUE(s.eyes_visible);
    EXPECT_NEAR(s.eyes_closed, 0.0f, 1e-3f);
    EXPECT_NEAR(s.perclos, 0.0f, 1e-6f);
    EXPECT_NEAR(s.slump, 0.0f, 1e-3f);
    EXPECT_NEAR(s.head_down, 0.0f, 1e-6f);
    EXPECT_GT(s.motion, 0.5f);
}

TEST(ScoreEngine, ClosedEyesRaiseClosureAndPerclos) {
    Harness h;
    h.calibrate();
    h.run(1100, 7000, [](std::int64_t t) { return synth::with_eyes(synth::upright(t), 0.0f); });
    EXPECT_NEAR(h.last.scores.eyes_closed, 1.0f, 1e-3f);
    EXPECT_GT(h.last.scores.perclos, 0.5f);
    EXPECT_GT(h.last.metrics.at("eyes_closed_ms"), 5000.0f);
}

TEST(ScoreEngine, LongClosureCountsAsMicrosleepAndLongBlink) {
    Harness h;
    h.calibrate();
    h.run(1100, 3000, [](std::int64_t t) { return synth::with_eyes(synth::upright(t), 0.0f); });
    h.run(3100, 3500, [](std::int64_t t) { return synth::upright(t); });
    EXPECT_EQ(h.last.scores.microsleeps_per_min, 1.0f);
    EXPECT_EQ(h.last.scores.long_blinks_per_min, 1.0f);
}

TEST(ScoreEngine, YawnIsCounted) {
    Harness h;
    h.calibrate();
    h.run(1100, 4000, [](std::int64_t t) { return synth::with_mouth(synth::upright(t), 0.9f); });
    EXPECT_EQ(h.last.scores.yawns_per_10min, 1.0f);
}

TEST(ScoreEngine, SlumpedPostureScoresSlumpAndHeadDown) {
    Harness h;
    h.calibrate();
    h.run(1100, 12000, [](std::int64_t t) { return synth::slumped(synth::upright(t)); });
    EXPECT_GT(h.last.scores.slump, 0.95f);
    EXPECT_GT(h.last.scores.head_down, 0.9f);
}

TEST(ScoreEngine, ReadingPostureIsHeadDownWithoutSlump) {
    Harness h;
    h.calibrate();
    h.run(1100, 12000,
          [](std::int64_t t) { return synth::head_pitched(synth::upright(t), 0.35f); });
    EXPECT_LT(h.last.scores.slump, 0.3f);
    EXPECT_GT(h.last.scores.head_down, 0.9f);
}

TEST(ScoreEngine, StillPersonHasNoMotion) {
    Harness h;
    h.calibrate();
    h.run(1100, 12000, [](std::int64_t t) { return synth::upright(t); });
    EXPECT_NEAR(h.last.scores.motion, 0.0f, 1e-6f);
    EXPECT_NEAR(h.last.scores.hand_activity, 0.0f, 1e-6f);
}

TEST(ScoreEngine, HiddenHandsFallBackToBodyMotion) {
    Harness h;
    h.calibrate();
    h.run(1100, 5000, [](std::int64_t t) {
        PoseFrame p = swaying(t);
        for (std::size_t i = wb::kLeftHandBegin; i < bcv::kNumKeypoints; ++i) p.kp[i].score = 0;
        p.kp[wb::kLeftWrist].score = 0;
        p.kp[wb::kRightWrist].score = 0;
        return p;
    });
    EXPECT_GT(h.last.scores.hand_activity, 0.5f);
}

TEST(ScoreEngine, HiddenEyesAreNotClosedEyes) {
    Harness h;
    h.calibrate();
    h.run(1100, 3000, [](std::int64_t t) {
        PoseFrame p = synth::upright(t);
        for (std::size_t i = 0; i < 12; ++i) p.kp[wb::kEyeA + i].score = 0;
        return p;
    });
    EXPECT_FALSE(h.last.scores.eyes_visible);
    EXPECT_EQ(h.last.scores.eyes_closed, 0.0f);
    EXPECT_EQ(h.last.metrics.count("ear"), 0u);
}

TEST(ScoreEngine, NoPersonIsNotPresent) {
    Harness h;
    h.calibrate();
    auto out = h.engine.update(1100, nullptr, true);
    EXPECT_FALSE(out.scores.present);
    EXPECT_TRUE(out.calibrated);
}

TEST(ScoreEngine, BadImageFailsQuality) {
    Harness h;
    h.calibrate();
    h.run(1100, 1500, [](std::int64_t t) { return synth::upright(t); }, false);
    EXPECT_FALSE(h.last.scores.quality_ok);
}

TEST(ScoreEngine, MetricsExplainTheScores) {
    Harness h;
    h.calibrate();
    h.run(1100, 2000, swaying);
    for (const char* key : {"ear", "eye_closure", "perclos", "mar", "motion", "hand_motion",
                            "slump", "head_down", "head_down_delta", "neck_drop",
                            "trunk_delta_deg", "shoulder_roll_deg", "hand_to_chin"}) {
        EXPECT_EQ(h.last.metrics.count(key), 1u) << key;
    }
}
