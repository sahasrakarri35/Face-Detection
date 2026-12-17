#include <bcv/temporal/time_window.hpp>

#include <gtest/gtest.h>

using bcv::EventCounter;
using bcv::TimeWindow;

namespace {
auto below(float t) {
    return [t](float v) { return v < t; };
}
}  // namespace

TEST(TimeWindow, EmptyHasNoStatistics) {
    TimeWindow w{1000, 500};
    EXPECT_FALSE(w.mean().has_value());
    EXPECT_FALSE(w.fraction(below(1)).has_value());
    EXPECT_FLOAT_EQ(w.coverage(), 0.0f);
}

TEST(TimeWindow, SingleSampleHasNoDurationYet) {
    TimeWindow w{1000, 500};
    w.push(0, 1.0f);
    EXPECT_FALSE(w.mean().has_value());
}

TEST(TimeWindow, IrregularFrameRateIsTimeWeighted) {
    TimeWindow w{10000, 1000};
    w.push(0, 0.0f);    // lasts 100 ms
    w.push(100, 1.0f);  // lasts 900 ms
    w.push(1000, 0.0f);
    ASSERT_TRUE(w.mean().has_value());
    EXPECT_NEAR(*w.mean(), 0.9f, 1e-6f);
    EXPECT_NEAR(*w.fraction(below(0.5f)), 0.1f, 1e-6f);
}

TEST(TimeWindow, GapIsCappedSoStaleValuesDoNotDominate) {
    TimeWindow w{100000, 200};
    w.push(0, 1.0f);     // 5 s stall: counts only 200 ms
    w.push(5000, 0.0f);  // 100 ms
    w.push(5100, 0.0f);
    EXPECT_NEAR(*w.mean(), 200.0f / 300.0f, 1e-5f);
}

TEST(TimeWindow, UnmeasurableSamplesAreExcludedNotZero) {
    TimeWindow w{10000, 1000};
    w.push(0, 1.0f);
    w.push(500, std::nullopt);
    w.push(1000, 1.0f);
    EXPECT_NEAR(*w.mean(), 1.0f, 1e-6f);
    EXPECT_NEAR(w.coverage(), 500.0f / 10000.0f, 1e-6f);
}

TEST(TimeWindow, AllUnmeasurableHasNoStatistics) {
    TimeWindow w{10000, 1000};
    w.push(0, std::nullopt);
    w.push(100, std::nullopt);
    EXPECT_FALSE(w.mean().has_value());
    EXPECT_FALSE(w.fraction(below(1)).has_value());
}

TEST(TimeWindow, ExactBoundarySampleIsKept) {
    TimeWindow w{1000, 1000};
    w.push(0, 5.0f);
    w.push(500, 1.0f);
    w.push(1000, 1.0f);  // sample at newest - span is still inside
    EXPECT_EQ(w.size(), 3u);
    w.push(1001, 1.0f);  // now it falls out
    EXPECT_EQ(w.size(), 3u);
    EXPECT_NEAR(*w.mean(), 1.0f, 1e-6f);
}

TEST(TimeWindow, OutOfOrderAndDuplicateTimestampsAreIgnored) {
    TimeWindow w{1000, 1000};
    w.push(100, 1.0f);
    w.push(100, 9.0f);
    w.push(50, 9.0f);
    w.push(200, 1.0f);
    EXPECT_EQ(w.size(), 2u);
    EXPECT_NEAR(*w.mean(), 1.0f, 1e-6f);
}

TEST(TimeWindow, ClearEmpties) {
    TimeWindow w{1000, 1000};
    w.push(0, 1.0f);
    w.push(10, 1.0f);
    w.clear();
    EXPECT_EQ(w.size(), 0u);
    EXPECT_FALSE(w.mean().has_value());
}

TEST(TimeWindow, CoverageIsClampedToOne) {
    TimeWindow w{100, 1000};
    for (int t = 0; t <= 100; t += 10) w.push(t, 1.0f);
    EXPECT_LE(w.coverage(), 1.0f);
    EXPECT_NEAR(w.coverage(), 1.0f, 1e-6f);
}

TEST(EventCounter, CountsInsideTrailingWindow) {
    EventCounter c{60000};
    c.add(0);
    c.add(30000);
    c.add(59999);
    EXPECT_EQ(c.count(60000), 2);  // event at 0 is at now - span: outside (now - span, now]
    EXPECT_EQ(c.count(119999), 1);  // 59999 is still inside (59999, 119999]
    EXPECT_EQ(c.count(120000), 0);
}

TEST(EventCounter, RateScalesToRequestedPeriod) {
    EventCounter c{60000};
    c.add(1000);
    c.add(2000);
    EXPECT_NEAR(c.rate(10000, 600000), 20.0f, 1e-4f);  // 2 per minute -> 20 per 10 min
    c.clear();
    EXPECT_EQ(c.count(10000), 0);
}
