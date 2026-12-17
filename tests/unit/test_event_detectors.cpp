#include <bcv/temporal/event_detectors.hpp>

#include <gtest/gtest.h>

using bcv::ClosureTracker;
using bcv::NodDetector;
using bcv::YawnDetector;

TEST(ClosureTracker, ReportsRunLengthWhenEyesReopen) {
    ClosureTracker c;
    EXPECT_FALSE(c.update(0, false));
    EXPECT_FALSE(c.update(100, true));
    EXPECT_EQ(c.current_ms(350), 250);
    EXPECT_FALSE(c.update(300, true));
    auto run = c.update(500, false);
    ASSERT_TRUE(run.has_value());
    EXPECT_EQ(*run, 400);
    EXPECT_EQ(c.current_ms(600), 0);
}

TEST(ClosureTracker, UnknownEndsRunWithoutReporting) {
    ClosureTracker c;
    c.update(0, true);
    EXPECT_FALSE(c.update(100, std::nullopt).has_value());
    EXPECT_EQ(c.current_ms(200), 0);
    EXPECT_FALSE(c.update(200, false).has_value());
}

TEST(YawnDetector, LongOpeningCountsOnce) {
    YawnDetector y{0.6f, 2000};
    EXPECT_FALSE(y.update(0, 0.8f));
    EXPECT_FALSE(y.update(1999, 0.8f));
    EXPECT_TRUE(y.update(2000, 0.8f));  // boundary
    EXPECT_FALSE(y.update(3000, 0.8f));
    EXPECT_FALSE(y.update(3100, 0.1f));
    EXPECT_FALSE(y.update(3200, 0.8f));
    EXPECT_TRUE(y.update(5200, 0.8f));
}

TEST(YawnDetector, LaughingBurstsDoNotCount) {
    YawnDetector y{0.6f, 2000};
    int yawns = 0;
    for (std::int64_t t = 0; t < 10000; t += 100) {
        const bool open = (t / 500) % 2 == 0;  // 0.5 s open, 0.5 s closed
        yawns += y.update(t, open ? 0.9f : 0.2f) ? 1 : 0;
    }
    EXPECT_EQ(yawns, 0);
}

TEST(YawnDetector, UnmeasurableMouthResets) {
    YawnDetector y{0.6f, 2000};
    y.update(0, 0.8f);
    y.update(1500, std::nullopt);
    EXPECT_FALSE(y.update(2500, 0.8f));
}

TEST(NodDetector, FastDropAndRecoveryIsANod) {
    NodDetector n{0.3f, 600, 3000};
    EXPECT_FALSE(n.update(0, 0.0f));
    EXPECT_FALSE(n.update(400, 0.4f));   // dropped within 400 ms
    EXPECT_FALSE(n.update(1500, 0.3f));  // still down
    EXPECT_TRUE(n.update(2500, 0.1f));   // recovered below half amplitude
}

TEST(NodDetector, SlowLookDownIsNotANod) {
    NodDetector n{0.3f, 600, 3000};
    bool nod = false;
    for (std::int64_t t = 0; t <= 4000; t += 100) {
        nod |= n.update(t, 0.4f * static_cast<float>(t) / 4000.0f);  // reading posture, slow
    }
    for (std::int64_t t = 4100; t <= 6000; t += 100) nod |= n.update(t, 0.0f);
    EXPECT_FALSE(nod);
}

TEST(NodDetector, StayingDownTooLongIsNotANod) {
    NodDetector n{0.3f, 600, 3000};
    n.update(0, 0.0f);
    n.update(300, 0.5f);
    EXPECT_FALSE(n.update(4000, 0.0f));
}

TEST(NodDetector, UnknownResets) {
    NodDetector n{0.3f, 600, 3000};
    n.update(0, 0.0f);
    n.update(300, 0.5f);
    n.update(500, std::nullopt);
    EXPECT_FALSE(n.update(800, 0.0f));
}
