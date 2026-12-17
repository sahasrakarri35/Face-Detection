#include <bcv/temporal/calibration.hpp>

#include <gtest/gtest.h>

using bcv::CalibrationConfig;
using bcv::Calibrator;
using bcv::Features;

namespace {
Features neutral(std::int64_t ts, float head = 0.3f) {
    Features f;
    f.ts_ms = ts;
    f.upper_body_visible = true;
    f.ear = 0.3f;
    f.head_down = head;
    f.neck = 1.0f;
    f.roll_deg = 2.0f;
    return f;
}
const CalibrationConfig kCfg{.duration_ms = 1000, .max_gap_ms = 200, .min_samples = 5};
}  // namespace

TEST(Calibrator, CompletesAfterDurationWithMedians) {
    Calibrator c{kCfg};
    for (std::int64_t t = 0; t < 1000; t += 100) c.push(neutral(t, t == 300 ? 5.0f : 0.3f));
    EXPECT_FALSE(c.done());
    c.push(neutral(1000));
    ASSERT_TRUE(c.done());
    const auto& b = *c.baseline();
    EXPECT_NEAR(*b.head_down, 0.3f, 1e-6f);  // the outlier does not move the median
    EXPECT_NEAR(*b.ear, 0.3f, 1e-6f);
    EXPECT_NEAR(*b.neck, 1.0f, 1e-6f);
    EXPECT_FALSE(b.trunk_deg.has_value());  // hips never visible
}

TEST(Calibrator, GapRestartsCalibration) {
    Calibrator c{kCfg};
    for (std::int64_t t = 0; t <= 800; t += 100) c.push(neutral(t));
    for (std::int64_t t = 1100; t <= 1900; t += 100) c.push(neutral(t));  // 300 ms gap
    EXPECT_FALSE(c.done());
    c.push(neutral(2100));
    EXPECT_TRUE(c.done());
}

TEST(Calibrator, LosingThePersonInterruptsCalibration) {
    Calibrator c{kCfg};
    for (std::int64_t t = 0; t <= 500; t += 100) c.push(neutral(t));
    Features gone;
    gone.ts_ms = 600;
    c.push(gone);
    EXPECT_NEAR(c.progress(600), 0.0f, 1e-6f);
    for (std::int64_t t = 700; t <= 1600; t += 100) c.push(neutral(t));
    EXPECT_FALSE(c.done());
    c.push(neutral(1700));
    EXPECT_TRUE(c.done());
}

TEST(Calibrator, TooFewSamplesLeavesFieldUnset) {
    Calibrator c{CalibrationConfig{.duration_ms = 1000, .max_gap_ms = 600, .min_samples = 5}};
    c.push(neutral(0));
    c.push(neutral(500));
    c.push(neutral(1000));
    ASSERT_TRUE(c.done());
    EXPECT_FALSE(c.baseline()->ear.has_value());
}

TEST(Calibrator, ProgressAndReset) {
    Calibrator c{kCfg};
    EXPECT_NEAR(c.progress(0), 0.0f, 1e-6f);
    c.push(neutral(0));
    c.push(neutral(100));
    EXPECT_NEAR(c.progress(500), 0.5f, 1e-6f);
    for (std::int64_t t = 200; t <= 1000; t += 100) c.push(neutral(t));
    EXPECT_TRUE(c.done());
    EXPECT_NEAR(c.progress(1000), 1.0f, 1e-6f);
    c.reset();
    EXPECT_FALSE(c.done());
}

TEST(Calibrator, IgnoresFramesAfterDone) {
    Calibrator c{kCfg};
    for (std::int64_t t = 0; t <= 1000; t += 100) c.push(neutral(t));
    c.push(neutral(1100, 9.0f));
    EXPECT_NEAR(*c.baseline()->head_down, 0.3f, 1e-6f);
}
