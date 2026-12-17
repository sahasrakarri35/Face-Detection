#include <bcv/features/face.hpp>

#include <gtest/gtest.h>

#include <array>
#include <limits>

using bcv::Keypoint;

namespace {

// Eye 4 wide, opening h: p1=(0,0) p2=(1,-h/2) p3=(3,-h/2) p4=(4,0) p5=(3,h/2) p6=(1,h/2).
std::array<Keypoint, 6> eye(float h, float scale = 1.0f, float s = 1.0f) {
    std::array<Keypoint, 6> e{
        {{0, 0, s}, {1, -h / 2, s}, {3, -h / 2, s}, {4, 0, s}, {3, h / 2, s}, {1, h / 2, s}}};
    for (auto& k : e) {
        k.x = k.x * scale + 100.0f;
        k.y = k.y * scale + 50.0f;
    }
    return e;
}

std::array<Keypoint, 8> mouth(float h, float s = 1.0f) {
    // 60 left corner, 61..63 upper lip, 64 right corner, 65..67 lower lip (right to left).
    return {{{0, 0, s},
             {1, -h / 2, s},
             {2, -h / 2, s},
             {3, -h / 2, s},
             {4, 0, s},
             {3, h / 2, s},
             {2, h / 2, s},
             {1, h / 2, s}}};
}

}  // namespace

TEST(EyeAspectRatio, KnownGeometry) {
    auto e = eye(2.0f);
    auto ear = bcv::eye_aspect_ratio(e, 0.3f);
    ASSERT_TRUE(ear.has_value());
    EXPECT_NEAR(*ear, (2.0f + 2.0f) / (2.0f * 4.0f), 1e-6f);
}

TEST(EyeAspectRatio, ClosedEyeIsZeroNotNullopt) {
    auto e = eye(0.0f);
    auto ear = bcv::eye_aspect_ratio(e, 0.3f);
    ASSERT_TRUE(ear.has_value());
    EXPECT_NEAR(*ear, 0.0f, 1e-6f);
}

TEST(EyeAspectRatio, ScaleInvariantAcrossResolutions) {
    auto small = eye(1.2f, 1.0f);
    auto big = eye(1.2f, 7.5f);
    EXPECT_NEAR(*bcv::eye_aspect_ratio(small, 0.3f), *bcv::eye_aspect_ratio(big, 0.3f), 1e-5f);
}

TEST(EyeAspectRatio, MirroredInputGivesSameValue) {
    auto e = eye(1.5f);
    auto m = e;
    for (auto& k : m) k.x = -k.x;
    EXPECT_NEAR(*bcv::eye_aspect_ratio(e, 0.3f), *bcv::eye_aspect_ratio(m, 0.3f), 1e-6f);
}

TEST(EyeAspectRatio, LowConfidenceIsNullopt) {
    auto e = eye(2.0f);
    e[2].score = 0.1f;
    EXPECT_FALSE(bcv::eye_aspect_ratio(e, 0.3f).has_value());
}

TEST(EyeAspectRatio, ZeroWidthIsNullopt) {
    std::array<Keypoint, 6> e{};
    for (auto& k : e) k = {5, 5, 1};
    EXPECT_FALSE(bcv::eye_aspect_ratio(e, 0.3f).has_value());
}

TEST(EyeAspectRatio, NaNCoordinateIsNullopt) {
    auto e = eye(2.0f);
    e[1].y = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(bcv::eye_aspect_ratio(e, 0.3f).has_value());
}

TEST(EyeAspectRatio, NaNScoreIsNullopt) {
    auto e = eye(2.0f);
    e[0].score = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(bcv::eye_aspect_ratio(e, 0.3f).has_value());
}

TEST(MouthAspectRatio, KnownGeometry) {
    auto m = mouth(2.0f);
    auto mar = bcv::mouth_aspect_ratio(m, 0.3f);
    ASSERT_TRUE(mar.has_value());
    EXPECT_NEAR(*mar, 2.0f / 4.0f, 1e-6f);
}

TEST(MouthAspectRatio, ClosedMouthIsZero) {
    auto m = mouth(0.0f);
    EXPECT_NEAR(*bcv::mouth_aspect_ratio(m, 0.3f), 0.0f, 1e-6f);
}

TEST(MouthAspectRatio, LowConfidenceIsNullopt) {
    auto m = mouth(2.0f);
    m[6].score = 0.0f;
    EXPECT_FALSE(bcv::mouth_aspect_ratio(m, 0.3f).has_value());
}

TEST(MouthAspectRatio, ZeroWidthIsNullopt) {
    std::array<Keypoint, 8> m{};
    for (auto& k : m) k = {1, 1, 1};
    EXPECT_FALSE(bcv::mouth_aspect_ratio(m, 0.3f).has_value());
}
