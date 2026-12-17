#include <bcv/fusion/fsm.hpp>

#include <gtest/gtest.h>

using bcv::BehaviorFsm;
using bcv::FsmConfig;
using bcv::Scores;
using bcv::State;

namespace {

FsmConfig fast() {
    FsmConfig c;
    c.alert_dwell_ms = 100;
    c.asleep_dwell_ms = 1500;
    c.drowsy_dwell_ms = 1000;
    c.slumped_dwell_ms = 1000;
    c.inactive_dwell_ms = 1000;
    c.absent_dwell_ms = 1000;
    c.max_gap_ms = 500;
    return c;
}

// Feeds the same scores every 100 ms over [from, to] and returns the final state.
State feed(BehaviorFsm& fsm, const Scores& s, std::int64_t from, std::int64_t to) {
    State st = fsm.state();
    for (std::int64_t t = from; t <= to; t += 100) st = fsm.update(s, t);
    return st;
}

const Scores kAlert{};
const Scores kClosed{.eyes_closed = 1.0f, .motion = 0.0f};
const Scores kDrowsy{.perclos = 0.3f, .yawns_per_10min = 4.0f};
const Scores kSlumped{.slump = 1.0f, .head_down = 0.8f};
const Scores kIdle{.motion = 0.0f, .hand_activity = 0.0f};
const Scores kGone{.present = false};
const Scores kBad{.quality_ok = false};

}  // namespace

// The playbook's reference test.
TEST(BehaviorFsm, ShortEyeClosureIsNotSleep) {
    BehaviorFsm fsm{FsmConfig{.asleep_dwell_ms = 1500}};
    const Scores closed{.eyes_closed = 1.0f, .motion = 0.0f};

    fsm.update(closed, 0);
    EXPECT_NE(fsm.update(closed, 1499), State::Asleep);  // long blink
    EXPECT_EQ(fsm.update(closed, 1500), State::Asleep);  // boundary
}

TEST(BehaviorFsm, StartsUnknown) {
    BehaviorFsm fsm{fast()};
    EXPECT_EQ(fsm.state(), State::Unknown);
}

TEST(BehaviorFsm, AlertAfterDwell) {
    BehaviorFsm fsm{fast()};
    EXPECT_EQ(fsm.update(kAlert, 0), State::Unknown);
    EXPECT_EQ(fsm.update(kAlert, 99), State::Unknown);
    EXPECT_EQ(fsm.update(kAlert, 100), State::Alert);
    ASSERT_TRUE(fsm.last_transition().has_value());
    EXPECT_EQ(fsm.last_transition()->from, State::Unknown);
    EXPECT_EQ(fsm.last_transition()->to, State::Alert);
    EXPECT_EQ(fsm.last_transition()->ts_ms, 100);
    fsm.update(kAlert, 200);
    EXPECT_FALSE(fsm.last_transition().has_value());
}

TEST(BehaviorFsm, ClosedEyesWhileMovingIsNotSleep) {
    BehaviorFsm fsm{fast()};
    const Scores s{.eyes_closed = 1.0f, .motion = 0.8f};
    EXPECT_NE(feed(fsm, s, 0, 5000), State::Asleep);
}

TEST(BehaviorFsm, HiddenEyesSleepNeedsHeadDropSlumpAndStillness) {
    BehaviorFsm fsm{fast()};
    const Scores s{.eyes_visible = false, .motion = 0.0f, .slump = 1.0f, .head_down = 0.9f};
    EXPECT_EQ(feed(fsm, s, 0, 2000), State::Asleep);

    BehaviorFsm fsm2{fast()};
    const Scores moving{.eyes_visible = false, .motion = 0.5f, .slump = 1.0f, .head_down = 0.9f};
    EXPECT_NE(feed(fsm2, moving, 0, 2000), State::Asleep);
}

TEST(BehaviorFsm, DrowsyNeedsTwoSignals) {
    BehaviorFsm one{fast()};
    EXPECT_EQ(feed(one, Scores{.perclos = 0.3f}, 0, 3000), State::Alert);

    BehaviorFsm two{fast()};
    EXPECT_EQ(feed(two, kDrowsy, 0, 3000), State::Drowsy);
}

TEST(BehaviorFsm, EachDrowsySignalCounts) {
    const Scores pairs[] = {
        {.nods_per_min = 3.0f, .long_blinks_per_min = 8.0f},
        {.perclos = 0.2f, .microsleeps_per_min = 1.0f},
        {.yawns_per_10min = 3.0f, .nods_per_min = 2.0f},
    };
    for (const auto& s : pairs) {
        BehaviorFsm fsm{fast()};
        EXPECT_EQ(feed(fsm, s, 0, 3000), State::Drowsy);
    }
}

TEST(BehaviorFsm, SlumpedNeedsSlumpAndHeadDown) {
    BehaviorFsm fsm{fast()};
    EXPECT_EQ(feed(fsm, kSlumped, 0, 3000), State::Slumped);

    BehaviorFsm reading{fast()};  // head down, trunk upright
    EXPECT_EQ(feed(reading, Scores{.slump = 0.2f, .head_down = 0.9f}, 0, 3000), State::Alert);

    BehaviorFsm leaning{fast()};  // slumped trunk, looking at the screen
    EXPECT_EQ(feed(leaning, Scores{.slump = 1.0f, .head_down = 0.1f}, 0, 3000), State::Alert);
}

TEST(BehaviorFsm, InactiveNeedsLowMotionAndLowHands) {
    BehaviorFsm fsm{fast()};
    EXPECT_EQ(feed(fsm, kIdle, 0, 3000), State::Inactive);

    BehaviorFsm typing{fast()};  // body still, hands busy
    EXPECT_EQ(feed(typing, Scores{.motion = 0.05f, .hand_activity = 0.6f}, 0, 3000), State::Alert);
}

TEST(BehaviorFsm, PriorityAsleepOverDrowsyOverSlumped) {
    BehaviorFsm fsm{fast()};
    Scores all = kClosed;
    all.perclos = 0.5f;
    all.yawns_per_10min = 5.0f;
    all.slump = 1.0f;
    all.head_down = 1.0f;
    all.hand_activity = 0.0f;
    EXPECT_EQ(fsm.candidate(all), State::Asleep);
    all.eyes_closed = 0.0f;
    EXPECT_EQ(fsm.candidate(all), State::Drowsy);
    all.perclos = 0.0f;
    EXPECT_EQ(fsm.candidate(all), State::Slumped);
    all.slump = 0.0f;
    EXPECT_EQ(fsm.candidate(all), State::Inactive);
}

TEST(BehaviorFsm, FlickerIsRejected) {
    BehaviorFsm fsm{fast()};
    feed(fsm, kAlert, 0, 500);
    // Alternate slumped / upright every 200 ms for 5 s: never sustained for 1 s.
    State st = State::Alert;
    for (std::int64_t t = 600; t <= 5600; t += 100) {
        st = fsm.update(((t / 200) % 2) ? kSlumped : kAlert, t);
        EXPECT_EQ(st, State::Alert) << "at t=" << t;
    }
}

TEST(BehaviorFsm, HysteresisKeepsStateBetweenExitAndEnter) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kSlumped, 0, 3000), State::Slumped);
    // Slump 0.8 is below enter (1.0) but above exit (0.7): stays slumped.
    EXPECT_EQ(feed(fsm, Scores{.slump = 0.8f, .head_down = 0.4f}, 3100, 6000), State::Slumped);
    // Below exit: goes back to alert after alert dwell.
    EXPECT_EQ(feed(fsm, Scores{.slump = 0.5f, .head_down = 0.4f}, 6100, 7000), State::Alert);

    BehaviorFsm fresh{fast()};  // the same in-between value cannot enter
    EXPECT_EQ(feed(fresh, Scores{.slump = 0.8f, .head_down = 0.4f}, 0, 3000), State::Alert);
}

TEST(BehaviorFsm, AsleepHysteresisOnEyesAndMotion) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kClosed, 0, 2000), State::Asleep);
    EXPECT_EQ(feed(fsm, Scores{.eyes_closed = 0.6f, .motion = 0.3f}, 2100, 5000), State::Asleep);
    EXPECT_NE(feed(fsm, Scores{.eyes_closed = 0.2f, .motion = 0.3f}, 5100, 7000), State::Asleep);
}

TEST(BehaviorFsm, DrowsyHysteresisOnPerclos) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kDrowsy, 0, 2000), State::Drowsy);
    EXPECT_EQ(feed(fsm, Scores{.perclos = 0.12f, .yawns_per_10min = 4.0f}, 2100, 5000),
              State::Drowsy);
    EXPECT_EQ(feed(fsm, Scores{.perclos = 0.05f, .yawns_per_10min = 4.0f}, 5100, 7000),
              State::Alert);
}

TEST(BehaviorFsm, InactiveHysteresis) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kIdle, 0, 2000), State::Inactive);
    EXPECT_EQ(feed(fsm, Scores{.motion = 0.15f, .hand_activity = 0.15f}, 2100, 5000),
              State::Inactive);
    EXPECT_EQ(feed(fsm, Scores{.motion = 0.5f, .hand_activity = 0.5f}, 5100, 7000), State::Alert);
}

TEST(BehaviorFsm, BadQualityIsUnknownImmediately) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kAlert, 0, 500), State::Alert);
    EXPECT_EQ(fsm.update(kBad, 600), State::Unknown);
    ASSERT_TRUE(fsm.last_transition().has_value());
    EXPECT_EQ(fsm.last_transition()->to, State::Unknown);
    // Recovery needs the alert dwell again.
    EXPECT_EQ(fsm.update(kAlert, 700), State::Unknown);
    EXPECT_EQ(fsm.update(kAlert, 800), State::Alert);
}

TEST(BehaviorFsm, LeavingIsUnknownThenAbsent) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kAlert, 0, 500), State::Alert);
    EXPECT_EQ(fsm.update(kGone, 600), State::Unknown);
    EXPECT_EQ(feed(fsm, kGone, 700, 1500), State::Unknown);
    EXPECT_EQ(fsm.update(kGone, 1600), State::Absent);
    EXPECT_EQ(feed(fsm, kAlert, 1700, 1800), State::Alert);
}

TEST(BehaviorFsm, TimestampGapResetsToUnknown) {
    BehaviorFsm fsm{fast()};
    ASSERT_EQ(feed(fsm, kAlert, 0, 300), State::Alert);
    ASSERT_EQ(feed(fsm, kSlumped, 400, 1300), State::Alert);  // slump pending, 100 ms short
    EXPECT_EQ(fsm.update(kSlumped, 2400), State::Unknown);     // 1.1 s gap: dwell must restart
    EXPECT_EQ(feed(fsm, kSlumped, 2500, 3300), State::Unknown);
    EXPECT_EQ(fsm.update(kSlumped, 3400), State::Slumped);
}

TEST(BehaviorFsm, OldTimestampsAreIgnored) {
    BehaviorFsm fsm{fast()};
    feed(fsm, kAlert, 0, 500);
    EXPECT_EQ(fsm.update(kBad, 100), State::Alert);
    EXPECT_FALSE(fsm.last_transition().has_value());
}

TEST(BehaviorFsm, NewCandidateStartsItsOwnDwellAfterGrace) {
    BehaviorFsm fsm{fast()};
    feed(fsm, kAlert, 0, 500);
    feed(fsm, kSlumped, 600, 1200);  // 600 ms of slump, last seen at 1200
    // Idle frames inside the 1 s grace do not replace the slump candidate; at 2300 the grace has
    // expired and idle starts its own 1 s dwell.
    EXPECT_EQ(feed(fsm, kIdle, 1300, 3200), State::Alert);
    EXPECT_EQ(fsm.update(kIdle, 3300), State::Inactive);
}

TEST(BehaviorFsm, BriefOtherCandidateDoesNotRestartDwell) {
    // A normal blink makes "asleep" the candidate for a frame or two; it must not reset the
    // inactivity dwell of a still person.
    BehaviorFsm fsm{fast()};
    feed(fsm, kAlert, 0, 500);
    feed(fsm, kIdle, 600, 1000);
    fsm.update(kClosed, 1100);
    fsm.update(kClosed, 1200);
    EXPECT_EQ(feed(fsm, kIdle, 1300, 1500), State::Alert);
    EXPECT_EQ(fsm.update(kIdle, 1600), State::Inactive);  // 1000 ms after 600
}

TEST(BehaviorFsm, EvidenceForCurrentStateResetsPending) {
    BehaviorFsm fsm{fast()};
    feed(fsm, kAlert, 0, 500);
    feed(fsm, kIdle, 600, 1000);
    fsm.update(kAlert, 1100);
    EXPECT_EQ(feed(fsm, kIdle, 1200, 2100), State::Alert);
    EXPECT_EQ(fsm.update(kIdle, 2200), State::Inactive);
}
