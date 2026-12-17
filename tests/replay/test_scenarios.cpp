// End-to-end scenarios: synthetic keypoint traces through tracking, smoothing, features,
// temporal scores and the FSM, with the shipped default thresholds (only calibration is
// shortened). Reading, typing and the false-positive cases are permanent negative tests.

#include <bcv/pipeline.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <set>
#include <sstream>
#include <vector>

#include "synthetic.hpp"

using namespace bcv;

namespace {

constexpr std::int64_t kStep = 100;  // 10 FPS
constexpr std::int64_t kCalibrationMs = 3000;

using Scene = std::function<std::vector<PoseFrame>(std::int64_t)>;

struct Run {
    std::vector<Event> events;
    State final_state = State::Unknown;
    std::set<State> visited;
    std::int64_t first_entry(State s) const {
        for (const auto& e : events) {
            if (e.to == s) return e.ts_ms;
        }
        return -1;
    }
};

AppConfig test_config() {
    AppConfig c = default_config();
    c.calibration.duration_ms = kCalibrationMs;
    return c;
}

Run play(std::int64_t duration_ms, const Scene& scene, const AppConfig& cfg = test_config()) {
    Pipeline p{cfg};
    Run r;
    for (std::int64_t t = 0; t <= duration_ms; t += kStep) {
        const auto people = scene(t);
        if (auto e = p.process(t, people)) r.events.push_back(*e);
        r.visited.insert(p.state());
    }
    r.final_state = p.state();
    return r;
}

std::string describe(const Run& r) {
    std::ostringstream os;
    for (const auto& e : r.events) os << e.ts_ms << ":" << to_string(e.to) << " ";
    return os.str();
}

// A normally moving person: small side-to-side sway.
PoseFrame sway(PoseFrame p, std::int64_t t) {
    return synth::shifted(p, (t / kStep) % 2 ? 4.0f : -4.0f, 0.0f);
}
// Normal blinking: 150 ms every 4 s.
PoseFrame blink(PoseFrame p, std::int64_t t) {
    return (t % 4000) < 150 ? synth::with_eyes(p, 0.02f) : p;
}
std::vector<PoseFrame> one(const PoseFrame& p) { return {p}; }
PoseFrame normal(std::int64_t t) { return sway(blink(synth::upright(t), t), t); }

}  // namespace

TEST(Replay, AlertPersonStaysAlert) {
    auto r = play(180000, [](std::int64_t t) { return one(normal(t)); });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
    EXPECT_EQ(r.visited, (std::set<State>{State::Unknown, State::Alert})) << describe(r);
    ASSERT_FALSE(r.events.empty());
    EXPECT_GE(r.events.front().ts_ms, kCalibrationMs);  // nothing is claimed while calibrating
}

TEST(Replay, EyesClosedAndStillBecomesAsleep) {
    auto r = play(40000, [](std::int64_t t) {
        if (t < 10000) return one(normal(t));
        return one(synth::with_eyes(synth::upright(t), 0.0f));
    });
    EXPECT_EQ(r.final_state, State::Asleep) << describe(r);
    const auto at = r.first_entry(State::Asleep);
    EXPECT_GE(at, 10000 + test_config().fsm.asleep_dwell_ms) << describe(r);
    EXPECT_LE(at, 25000) << describe(r);
}

TEST(Replay, AsleepEventCarriesItsEvidence) {
    auto r = play(30000, [](std::int64_t t) {
        if (t < 10000) return one(normal(t));
        return one(synth::with_eyes(synth::upright(t), 0.0f));
    });
    auto it = std::find_if(r.events.begin(), r.events.end(),
                           [](const Event& e) { return e.to == State::Asleep; });
    ASSERT_NE(it, r.events.end()) << describe(r);
    EXPECT_GT(it->metrics.at("eye_closure"), 0.8f);
    EXPECT_GT(it->metrics.at("eyes_closed_ms"), 4000.0f);
    EXPECT_EQ(it->label, "asleep");
}

TEST(Replay, LongBlinksWhileMovingBecomeDrowsyNotAsleep) {
    auto r = play(120000, [](std::int64_t t) {
        PoseFrame p = sway(synth::upright(t), t);
        if (t > 10000 && (t % 4000) < 800) p = synth::with_eyes(p, 0.0f);  // 800 ms closures
        return one(p);
    });
    EXPECT_EQ(r.final_state, State::Drowsy) << describe(r);
    EXPECT_EQ(r.visited.count(State::Asleep), 0u) << describe(r);
}

TEST(Replay, SlumpedPostureBecomesSlumped) {
    auto r = play(90000, [](std::int64_t t) {
        if (t < 10000) return one(normal(t));
        return one(sway(blink(synth::slumped(synth::upright(t)), t), t));
    });
    EXPECT_EQ(r.final_state, State::Slumped) << describe(r);
    EXPECT_GE(r.first_entry(State::Slumped), 10000 + test_config().fsm.slumped_dwell_ms);
}

TEST(Replay, MotionlessPersonBecomesInactive) {
    auto r = play(200000, [](std::int64_t t) {
        if (t < 10000) return one(normal(t));
        return one(blink(synth::upright(t), t));
    });
    EXPECT_EQ(r.final_state, State::Inactive) << describe(r);
    EXPECT_GE(r.first_entry(State::Inactive), 10000 + test_config().fsm.inactive_dwell_ms);
}

TEST(Replay, TypingIsNotInactive) {
    auto r = play(200000, [](std::int64_t t) {
        const float d = (t / kStep) % 2 ? 12.0f : -12.0f;
        PoseFrame p = blink(synth::upright(t), t);
        return one(synth::with_wrists(p, 360 + d, 420, 280 - d, 420));
    });
    EXPECT_EQ(r.visited.count(State::Inactive), 0u) << describe(r);
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, ReadingIsNotSlumped) {
    auto r = play(120000, [](std::int64_t t) {
        if (t < kCalibrationMs + 1000) return one(normal(t));
        return one(sway(blink(synth::head_pitched(synth::upright(t), 0.35f), t), t));
    });
    EXPECT_EQ(r.visited.count(State::Slumped), 0u) << describe(r);
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, LookingAtKeyboardWhileTypingIsAlert) {
    auto r = play(120000, [](std::int64_t t) {
        PoseFrame p = t < kCalibrationMs + 1000 ? synth::upright(t)
                                                : synth::head_pitched(synth::upright(t), 0.3f);
        const float d = (t / kStep) % 2 ? 12.0f : -12.0f;
        return one(synth::with_wrists(blink(p, t), 360 + d, 420, 280 - d, 420));
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
    EXPECT_EQ(r.visited.count(State::Slumped), 0u) << describe(r);
    EXPECT_EQ(r.visited.count(State::Inactive), 0u) << describe(r);
}

TEST(Replay, PersonLeavesBecomesUnknownThenAbsent) {
    auto r = play(60000, [](std::int64_t t) {
        if (t < 15000) return one(normal(t));
        return std::vector<PoseFrame>{};
    });
    EXPECT_EQ(r.final_state, State::Absent) << describe(r);
    const auto absent = r.first_entry(State::Absent);
    EXPECT_GE(absent, 15000 + test_config().fsm.absent_dwell_ms) << describe(r);
    // Unknown comes first, as soon as the person is gone.
    bool unknown_before = false;
    for (const auto& e : r.events) {
        if (e.to == State::Unknown && e.ts_ms >= 15000 && e.ts_ms < absent) unknown_before = true;
    }
    EXPECT_TRUE(unknown_before) << describe(r);
}

TEST(Replay, PersonReturnsAndIsAlertAgain) {
    auto r = play(90000, [](std::int64_t t) {
        if (t >= 15000 && t < 55000) return std::vector<PoseFrame>{};
        return one(normal(t));
    });
    EXPECT_TRUE(r.visited.count(State::Absent)) << describe(r);
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, SecondPersonInBackgroundDoesNotChangeState) {
    auto r = play(120000, [](std::int64_t t) {
        PoseFrame bystander = synth::slumped(synth::upright(t));
        for (auto& k : bystander.kp) {  // smaller, off to the side, motionless, eyes closed
            k.x = k.x * 0.4f + 700;
            k.y = k.y * 0.4f + 50;
        }
        bystander = synth::with_eyes(bystander, 0.0f);
        return std::vector<PoseFrame>{bystander, normal(t)};
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
    EXPECT_EQ(r.visited, (std::set<State>{State::Unknown, State::Alert})) << describe(r);
}

TEST(Replay, LaughingIsNotYawning) {
    auto r = play(120000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        if (t > 5000 && (t % 1000) < 500) p = synth::with_mouth(p, 0.9f);
        return one(p);
    });
    EXPECT_EQ(r.visited.count(State::Drowsy), 0u) << describe(r);
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, RealYawnsAloneAreNotDrowsy) {
    // Yawning is one signal; drowsy needs two.
    auto r = play(200000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        if (t > 5000 && (t % 40000) < 3000) p = synth::with_mouth(p, 0.9f);
        return one(p);
    });
    EXPECT_EQ(r.visited.count(State::Drowsy), 0u) << describe(r);
}

TEST(Replay, DrinkingIsAlert) {
    auto r = play(120000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        if (t > 5000 && (t % 20000) < 4000) {
            p = synth::with_wrists(synth::head_pitched(p, -0.05f), 320, 270, 280, 420);
        }
        return one(p);
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
    EXPECT_EQ(r.visited.size(), 2u) << describe(r);
}

TEST(Replay, MaskHidesMouthButStaysAlert) {
    auto r = play(60000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        for (std::size_t i = 48; i < 68; ++i) p.kp[wb::face(i)].score = 0.05f;
        return one(p);
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, GlassesLowerEyeConfidenceButStayAlert) {
    auto r = play(60000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        for (std::size_t i = 0; i < 12; ++i) p.kp[wb::kEyeA + i].score = 0.5f;
        return one(p);
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, HatHidingEarsStaysAlert) {
    auto r = play(60000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        p.kp[wb::kLeftEar].score = 0.0f;
        p.kp[wb::kRightEar].score = 0.0f;
        return one(p);
    });
    EXPECT_EQ(r.final_state, State::Alert) << describe(r);
}

TEST(Replay, BadImageQualityIsUnknown) {
    AppConfig cfg = test_config();
    Pipeline p{cfg};
    for (std::int64_t t = 0; t <= 20000; t += kStep) {
        auto people = one(normal(t));
        p.process(t, people, t < 10000);
    }
    EXPECT_EQ(p.state(), State::Unknown);
}

TEST(Replay, LowKeypointConfidenceIsUnknownNotAGuess) {
    auto r = play(40000, [](std::int64_t t) {
        PoseFrame p = normal(t);
        if (t > 15000) {
            for (auto& k : p.kp) k.score = 0.2f;  // below min_keypoint_score everywhere
        }
        return one(p);
    });
    EXPECT_NE(r.final_state, State::Alert) << describe(r);
    EXPECT_TRUE(r.final_state == State::Unknown || r.final_state == State::Absent) << describe(r);
}

TEST(Replay, DisplayLabelsComeFromConfig) {
    AppConfig cfg = test_config();
    cfg.labels[State::Slumped] = "sulking";
    auto r = play(
        90000,
        [](std::int64_t t) {
            if (t < 10000) return one(normal(t));
            return one(sway(synth::slumped(synth::upright(t)), t));
        },
        cfg);
    auto it = std::find_if(r.events.begin(), r.events.end(),
                           [](const Event& e) { return e.to == State::Slumped; });
    ASSERT_NE(it, r.events.end()) << describe(r);
    EXPECT_EQ(it->label, "sulking");
}
