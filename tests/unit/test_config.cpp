#include <bcv/core/config.hpp>

#include <gtest/gtest.h>

#include <string>

using bcv::ConfigError;
using bcv::State;

TEST(Config, DefaultsUseMeasuredNames) {
    auto c = bcv::default_config();
    EXPECT_EQ(c.label(State::Slumped), "slumped");
    EXPECT_EQ(c.label(State::Inactive), "inactive");
    EXPECT_EQ(c.label(State::Asleep), "asleep");
    EXPECT_EQ(c.fsm.asleep_dwell_ms, 5000);
}

TEST(Config, EmptyDocumentGivesDefaults) {
    auto c = bcv::parse_config("");
    EXPECT_EQ(c.fsm.slumped_dwell_ms, bcv::FsmConfig{}.slumped_dwell_ms);
    EXPECT_EQ(c.label(State::Drowsy), "drowsy");
}

TEST(Config, OverridesValuesAndLabels) {
    auto c = bcv::parse_config(R"(
fsm:
  asleep_dwell_ms: 1500
  perclos_enter: 0.2
engine:
  yawn_mar: 0.7
calibration:
  duration_ms: 45000
smoothing:
  enabled: false
tracker:
  iou_threshold: 0.5
labels:
  slumped: sulking
  inactive: lazy
)");
    EXPECT_EQ(c.fsm.asleep_dwell_ms, 1500);
    EXPECT_FLOAT_EQ(c.fsm.perclos_enter, 0.2f);
    EXPECT_FLOAT_EQ(c.engine.yawn_mar, 0.7f);
    EXPECT_EQ(c.calibration.duration_ms, 45000);
    EXPECT_FALSE(c.smoothing.enabled);
    EXPECT_FLOAT_EQ(c.tracker.iou_threshold, 0.5f);
    EXPECT_EQ(c.label(State::Slumped), "sulking");
    EXPECT_EQ(c.label(State::Inactive), "lazy");
    EXPECT_EQ(c.label(State::Alert), "alert");
}

TEST(Config, UnknownKeyFailsLoudly) {
    EXPECT_THROW(bcv::parse_config("fsm:\n  asleep_dwel_ms: 10\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsmm:\n  asleep_dwell_ms: 10\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("labels:\n  grumpy: x\n"), ConfigError);
}

TEST(Config, ErrorNamesTheKey) {
    try {
        bcv::parse_config("fsm:\n  asleep_dwel_ms: 10\n");
        FAIL() << "expected ConfigError";
    } catch (const ConfigError& e) {
        EXPECT_NE(std::string(e.what()).find("fsm.asleep_dwel_ms"), std::string::npos) << e.what();
    }
}

TEST(Config, WrongTypeFailsLoudly) {
    EXPECT_THROW(bcv::parse_config("fsm:\n  asleep_dwell_ms: soon\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsm:\n  asleep_dwell_ms: 1.5\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("smoothing:\n  enabled: maybe\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsm: 3\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsm:\n  perclos_enter: [1, 2]\n"), ConfigError);
}

TEST(Config, NegativeDurationFails) {
    EXPECT_THROW(bcv::parse_config("fsm:\n  drowsy_dwell_ms: -1\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("calibration:\n  duration_ms: -5\n"), ConfigError);
}

TEST(Config, OutOfRangeScoreFails) {
    EXPECT_THROW(bcv::parse_config("engine:\n  min_keypoint_score: 1.5\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsm:\n  perclos_enter: .nan\n"), ConfigError);
}

TEST(Config, InvertedHysteresisFails) {
    // Exit must be easier than enter, or the state would flap.
    EXPECT_THROW(bcv::parse_config("fsm:\n  slump_exit: 1.2\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("fsm:\n  inactive_motion_exit: 0.01\n"), ConfigError);
}

TEST(Config, MalformedYamlFails) {
    EXPECT_THROW(bcv::parse_config("fsm: [unclosed\n"), ConfigError);
}

TEST(Config, MissingFileFails) {
    EXPECT_THROW(bcv::load_config("definitely/not/here.yaml"), ConfigError);
}

TEST(Config, ShippedDefaultConfigLoads) {
    auto c = bcv::load_config(std::string(BCV_SOURCE_DIR) + "/config/default.yaml");
    EXPECT_EQ(c.fsm.asleep_dwell_ms, bcv::FsmConfig{}.asleep_dwell_ms);
}

TEST(Config, QualityAndPerceptionSections) {
    auto c = bcv::parse_config(
        "quality:\n  min_brightness: 30\n  min_sharpness: 5\nperception:\n  max_people: 1\n");
    EXPECT_FLOAT_EQ(c.quality.min_brightness, 30.0f);
    EXPECT_FLOAT_EQ(c.quality.min_sharpness, 5.0f);
    EXPECT_EQ(c.perception.max_people, 1);
    EXPECT_THROW(bcv::parse_config("quality:\n  max_brightness: 10\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("perception:\n  max_people: 0\n"), ConfigError);
    EXPECT_THROW(bcv::parse_config("perception:\n  detector_score: 2\n"), ConfigError);
}
