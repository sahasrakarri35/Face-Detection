#include <bcv/features/body.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

using bcv::Keypoint;

namespace {
constexpr float kMin = 0.3f;
const Keypoint kLS{120, 100, 1},
    kRS{80, 100, 1};  // shoulders 40 px apart (image left = right side)
const Keypoint kLH{115, 200, 1}, kRH{85, 200, 1};
const Keypoint kLE{110, 60, 1}, kRE{90, 60, 1};
}  // namespace

TEST(TrunkAngle, UprightIsZero) {
    EXPECT_NEAR(*bcv::trunk_angle_deg(kLS, kRS, kLH, kRH, kMin), 0.0f, 1e-4f);
}

TEST(TrunkAngle, FortyFiveDegreeLean) {
    Keypoint ls{220, 100, 1}, rs{180, 100, 1};  // shoulders shifted 100 right, hips 100 below
    EXPECT_NEAR(*bcv::trunk_angle_deg(ls, rs, kLH, kRH, kMin), 45.0f, 1e-3f);
}

TEST(TrunkAngle, MirroredLeanGivesSameAngle) {
    Keypoint ls{20, 100, 1}, rs{-20, 100, 1};
    EXPECT_NEAR(*bcv::trunk_angle_deg(ls, rs, kLH, kRH, kMin), 45.0f, 1e-3f);
}

TEST(TrunkAngle, ZeroLengthTrunkIsNullopt) {
    EXPECT_FALSE(bcv::trunk_angle_deg(kLS, kRS, kLS, kRS, kMin).has_value());
}

TEST(TrunkAngle, LowConfidenceHipIsNullopt) {
    Keypoint lh = kLH;
    lh.score = 0.1f;
    EXPECT_FALSE(bcv::trunk_angle_deg(kLS, kRS, lh, kRH, kMin).has_value());
}

TEST(ShoulderRoll, LevelIsZero) {
    EXPECT_NEAR(*bcv::shoulder_roll_deg(kLS, kRS, kMin), 0.0f, 1e-4f);
}

TEST(ShoulderRoll, TiltedIsPositiveEitherWay) {
    Keypoint ls{120, 140, 1};
    EXPECT_NEAR(*bcv::shoulder_roll_deg(ls, kRS, kMin), 45.0f, 1e-3f);
    Keypoint rs{80, 140, 1};
    EXPECT_NEAR(*bcv::shoulder_roll_deg(kLS, rs, kMin), 45.0f, 1e-3f);
}

TEST(ShoulderRoll, CoincidentShouldersIsNullopt) {
    EXPECT_FALSE(bcv::shoulder_roll_deg(kLS, kLS, kMin).has_value());
}

TEST(HeadDownRatio, NoseBelowEarsByHalfShoulderWidth) {
    Keypoint nose{100, 80, 1};  // 20 px below ears, shoulder width 40
    EXPECT_NEAR(*bcv::head_down_ratio(nose, kLE, kRE, kLS, kRS, kMin), 0.5f, 1e-5f);
}

TEST(HeadDownRatio, ScaleInvariant) {
    auto s = [](Keypoint k) { return Keypoint{k.x * 3, k.y * 3, k.score}; };
    Keypoint nose{100, 80, 1};
    EXPECT_NEAR(*bcv::head_down_ratio(nose, kLE, kRE, kLS, kRS, kMin),
                *bcv::head_down_ratio(s(nose), s(kLE), s(kRE), s(kLS), s(kRS), kMin), 1e-5f);
}

TEST(HeadDownRatio, ZeroShoulderWidthIsNullopt) {
    Keypoint nose{100, 80, 1};
    EXPECT_FALSE(bcv::head_down_ratio(nose, kLE, kRE, kLS, kLS, kMin).has_value());
}

TEST(HeadDownRatio, NaNIsNullopt) {
    Keypoint nose{100, std::numeric_limits<float>::quiet_NaN(), 1};
    EXPECT_FALSE(bcv::head_down_ratio(nose, kLE, kRE, kLS, kRS, kMin).has_value());
}

TEST(NeckRatio, EarsAboveShoulders) {
    EXPECT_NEAR(*bcv::neck_ratio(kLE, kRE, kLS, kRS, kMin), 1.0f, 1e-5f);  // 40 / 40
}

TEST(NeckRatio, LowConfidenceEarIsNullopt) {
    Keypoint le = kLE;
    le.score = 0.0f;
    EXPECT_FALSE(bcv::neck_ratio(le, kRE, kLS, kRS, kMin).has_value());
}

TEST(HandToPoint, UsesNearestConfidentWrist) {
    Keypoint chin{100, 90, 1};
    Keypoint lw{100, 110, 1};  // 20 px away
    Keypoint rw{100, 190, 1};  // 100 px away
    EXPECT_NEAR(*bcv::hand_to_point_ratio(chin, lw, rw, kLS, kRS, kMin), 0.5f, 1e-5f);
}

TEST(HandToPoint, IgnoresLowConfidenceWrist) {
    Keypoint chin{100, 90, 1};
    Keypoint lw{100, 110, 0.0f};
    Keypoint rw{100, 190, 1};
    EXPECT_NEAR(*bcv::hand_to_point_ratio(chin, lw, rw, kLS, kRS, kMin), 2.5f, 1e-5f);
}

TEST(HandToPoint, NoConfidentWristIsNullopt) {
    Keypoint chin{100, 90, 1};
    Keypoint w{0, 0, 0};
    EXPECT_FALSE(bcv::hand_to_point_ratio(chin, w, w, kLS, kRS, kMin).has_value());
}

TEST(MotionEnergy, StillIsZero) {
    std::vector<Keypoint> a{{0, 0, 1}, {10, 10, 1}};
    EXPECT_NEAR(*bcv::motion_energy(a, a, 33, 100.0f, kMin), 0.0f, 1e-6f);
}

TEST(MotionEnergy, KnownVelocityInTorsoLengthsPerSecond) {
    std::vector<Keypoint> a{{0, 0, 1}, {10, 10, 1}};
    std::vector<Keypoint> b{{30, 40, 1}, {10, 10, 1}};  // first point moves 50 px, second stays
    // mean displacement 25 px over 0.5 s = 50 px/s, torso 100 px -> 0.5 torso/s
    EXPECT_NEAR(*bcv::motion_energy(a, b, 500, 100.0f, kMin), 0.5f, 1e-5f);
}

TEST(MotionEnergy, SkipsPointsNotConfidentInBothFrames) {
    std::vector<Keypoint> a{{0, 0, 1}, {0, 0, 0.0f}};
    std::vector<Keypoint> b{{0, 0, 1}, {500, 500, 1}};
    EXPECT_NEAR(*bcv::motion_energy(a, b, 1000, 100.0f, kMin), 0.0f, 1e-6f);
}

TEST(MotionEnergy, InvalidInputsAreNullopt) {
    std::vector<Keypoint> a{{0, 0, 1}};
    std::vector<Keypoint> none{{0, 0, 0}};
    EXPECT_FALSE(bcv::motion_energy(a, a, 0, 100.0f, kMin).has_value());
    EXPECT_FALSE(bcv::motion_energy(a, a, -5, 100.0f, kMin).has_value());
    EXPECT_FALSE(bcv::motion_energy(a, a, 33, 0.0f, kMin).has_value());
    EXPECT_FALSE(bcv::motion_energy(none, none, 33, 100.0f, kMin).has_value());
    std::vector<Keypoint> two{{0, 0, 1}, {0, 0, 1}};
    EXPECT_FALSE(bcv::motion_energy(a, two, 33, 100.0f, kMin).has_value());  // size mismatch
}
