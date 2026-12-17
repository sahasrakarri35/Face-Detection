#include <bcv/features/extract.hpp>

#include <gtest/gtest.h>

#include "synthetic.hpp"

using namespace bcv;

TEST(ExtractFeatures, NeutralPoseHasAllUpperBodyFields) {
    PoseFrame p = synth::upright(0);
    Features f = extract_features(p, nullptr, 0.3f);
    EXPECT_TRUE(f.upper_body_visible);
    ASSERT_TRUE(f.ear.has_value());
    EXPECT_NEAR(*f.ear, synth::kOpenEar, 1e-3f);
    ASSERT_TRUE(f.mar.has_value());
    EXPECT_NEAR(*f.mar, 0.0f, 1e-4f);
    EXPECT_TRUE(f.head_down.has_value());
    EXPECT_TRUE(f.neck.has_value());
    ASSERT_TRUE(f.trunk_deg.has_value());
    EXPECT_NEAR(*f.trunk_deg, 0.0f, 1e-3f);
    EXPECT_FALSE(f.motion.has_value());  // no previous frame
}

TEST(ExtractFeatures, OneEyeOccludedStillGivesEar) {
    PoseFrame p = synth::upright(0);
    for (std::size_t i = 0; i < 6; ++i) p.kp[wb::kEyeA + i].score = 0.0f;
    Features f = extract_features(p, nullptr, 0.3f);
    ASSERT_TRUE(f.ear.has_value());
    EXPECT_NEAR(*f.ear, synth::kOpenEar, 1e-3f);
}

TEST(ExtractFeatures, NoFaceMeansNoEarAndNoUpperBody) {
    PoseFrame p = synth::upright(0);
    for (std::size_t i = 0; i < 68; ++i) p.kp[wb::face(i)].score = 0.0f;
    p.kp[wb::kNose].score = 0.0f;
    Features f = extract_features(p, nullptr, 0.3f);
    EXPECT_FALSE(f.ear.has_value());
    EXPECT_FALSE(f.mar.has_value());
    EXPECT_FALSE(f.upper_body_visible);
}

TEST(ExtractFeatures, MotionUsesPreviousFrame) {
    PoseFrame a = synth::upright(0);
    PoseFrame b = synth::shifted(synth::upright(1000), 10.0f, 0.0f);
    Features f = extract_features(b, &a, 0.3f);
    ASSERT_TRUE(f.motion.has_value());
    EXPECT_GT(*f.motion, 0.0f);
    ASSERT_TRUE(f.hand_motion.has_value());
    EXPECT_GT(*f.hand_motion, 0.0f);
}

TEST(ExtractFeatures, NoHipsFallsBackToShoulderWidthForTorso) {
    PoseFrame a = synth::upright(0);
    a.kp[wb::kLeftHip].score = 0.0f;
    a.kp[wb::kRightHip].score = 0.0f;
    PoseFrame b = synth::shifted(a, 10.0f, 0.0f);
    b.ts_ms = 1000;
    Features f = extract_features(b, &a, 0.3f);
    EXPECT_FALSE(f.trunk_deg.has_value());
    ASSERT_TRUE(f.motion.has_value());
    EXPECT_GT(*f.motion, 0.0f);
}

TEST(ExtractFeatures, ClosedEyesAndOpenMouth) {
    PoseFrame p = synth::with_eyes(synth::upright(0), 0.0f);
    p = synth::with_mouth(p, 0.8f);
    Features f = extract_features(p, nullptr, 0.3f);
    EXPECT_NEAR(*f.ear, 0.0f, 1e-4f);
    EXPECT_NEAR(*f.mar, 0.8f, 1e-3f);
}
