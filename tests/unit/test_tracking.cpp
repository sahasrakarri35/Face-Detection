#include <bcv/tracking/one_euro.hpp>
#include <bcv/tracking/tracker.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "synthetic.hpp"

using namespace bcv;

TEST(OneEuro, FirstSamplePassesThrough) {
    OneEuroFilter f{1.0f, 0.0f, 1.0f};
    EXPECT_FLOAT_EQ(f.filter(5.0f, 0), 5.0f);
}

TEST(OneEuro, ReducesJitterWhenStill) {
    OneEuroFilter f{1.0f, 0.0f, 1.0f};
    float max_dev = 0.0f;
    f.filter(0.0f, 0);
    for (int i = 1; i < 100; ++i) {
        const float noisy = (i % 2) ? 1.0f : -1.0f;
        max_dev = std::max(max_dev, std::fabs(f.filter(noisy, i * 33)));
    }
    EXPECT_LT(max_dev, 0.5f);
}

TEST(OneEuro, ConvergesToStep) {
    OneEuroFilter f{1.0f, 0.5f, 1.0f};
    f.filter(0.0f, 0);
    float y = 0.0f;
    for (int i = 1; i <= 90; ++i) y = f.filter(100.0f, i * 33);
    EXPECT_NEAR(y, 100.0f, 1.0f);
}

TEST(OneEuro, NonIncreasingTimestampReturnsInputAndResets) {
    OneEuroFilter f{1.0f, 0.0f, 1.0f};
    f.filter(0.0f, 100);
    EXPECT_FLOAT_EQ(f.filter(7.0f, 100), 7.0f);
    f.reset();
    EXPECT_FLOAT_EQ(f.filter(3.0f, 50), 3.0f);
}

TEST(PoseSmoother, LowConfidencePointsPassThrough) {
    PoseSmoother s{1.0f, 0.0f, 1.0f, 0.3f};
    PoseFrame a = synth::upright(0);
    s.smooth(a);
    PoseFrame b = synth::shifted(synth::upright(33), 50.0f, 0.0f);
    b.kp[0].score = 0.1f;
    PoseFrame out = s.smooth(b);
    EXPECT_FLOAT_EQ(out.kp[0].x, b.kp[0].x);    // passed through
    EXPECT_LT(out.kp[5].x, b.kp[5].x);          // smoothed: lags behind the jump
    EXPECT_EQ(out.ts_ms, 33);
    s.reset();
    out = s.smooth(b);
    EXPECT_FLOAT_EQ(out.kp[5].x, b.kp[5].x);
}

TEST(KeypointBox, BoundsConfidentPoints) {
    PoseFrame p{};
    p.kp[0] = {10, 20, 1};
    p.kp[1] = {30, 60, 1};
    p.kp[2] = {500, 500, 0.1f};
    auto b = keypoint_box(p, 0.3f);
    ASSERT_TRUE(b.has_value());
    EXPECT_FLOAT_EQ(b->x0, 10);
    EXPECT_FLOAT_EQ(b->y1, 60);
    PoseFrame empty{};
    EXPECT_FALSE(keypoint_box(empty, 0.3f).has_value());
}

TEST(Iou, KnownOverlap) {
    EXPECT_FLOAT_EQ(iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.0f);
    EXPECT_FLOAT_EQ(iou({0, 0, 10, 10}, {20, 20, 30, 30}), 0.0f);
    EXPECT_NEAR(iou({0, 0, 10, 10}, {5, 0, 15, 10}), 50.0f / 150.0f, 1e-6f);
    EXPECT_FLOAT_EQ(iou({0, 0, 0, 0}, {0, 0, 0, 0}), 0.0f);
}

TEST(Tracker, KeepsIdAcrossSmallMotion) {
    Tracker t{0.3f, 1000, 0.3f};
    std::vector<PoseFrame> f1{synth::upright(0)};
    auto a = t.update(0, f1);
    std::vector<PoseFrame> f2{synth::shifted(synth::upright(33), 5, 0)};
    auto b = t.update(33, f2);
    ASSERT_EQ(a.size(), 1u);
    ASSERT_EQ(b.size(), 1u);
    EXPECT_EQ(a[0].track_id, b[0].track_id);
    EXPECT_EQ(t.primary(), a[0].track_id);
}

TEST(Tracker, TwoPeopleGetDistinctIdsAndPrimaryIsLargest) {
    Tracker t{0.3f, 1000, 0.3f};
    PoseFrame near = synth::upright(0);
    PoseFrame far = synth::shifted(synth::upright(0), 0, 0);
    for (auto& k : far.kp) {  // half size, off to the side
        k.x = k.x * 0.5f + 600;
        k.y = k.y * 0.5f;
    }
    std::vector<PoseFrame> f{far, near};
    auto out = t.update(0, f);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NE(out[0].track_id, out[1].track_id);
    EXPECT_EQ(t.primary(), out[1].track_id);
}

TEST(Tracker, PrimaryIsStickyWhileTracked) {
    Tracker t{0.3f, 1000, 0.3f};
    std::vector<PoseFrame> f1{synth::upright(0)};
    const int first = t.update(0, f1)[0].track_id;
    PoseFrame bigger = synth::upright(33);
    for (auto& k : bigger.kp) {
        k.x = k.x * 2.0f + 700;
        k.y = k.y * 2.0f;
    }
    std::vector<PoseFrame> f2{bigger, synth::upright(33)};
    t.update(33, f2);
    EXPECT_EQ(t.primary(), first);
}

TEST(Tracker, LostTrackExpiresAndNewPersonGetsNewId) {
    Tracker t{0.3f, 1000, 0.3f};
    std::vector<PoseFrame> f1{synth::upright(0)};
    const int first = t.update(0, f1)[0].track_id;
    t.update(500, {});
    EXPECT_EQ(t.primary(), first);  // briefly missing: still tracked
    t.update(1600, {});
    EXPECT_FALSE(t.primary().has_value());
    std::vector<PoseFrame> f3{synth::upright(1700)};
    EXPECT_NE(t.update(1700, f3)[0].track_id, first);
}

TEST(Tracker, DropsPosesWithoutBox) {
    Tracker t{0.3f, 1000, 0.3f};
    std::vector<PoseFrame> f{PoseFrame{}};
    EXPECT_TRUE(t.update(0, f).empty());
}
