#include <bcv/core/types.hpp>

#include <gtest/gtest.h>

#include <string_view>

using bcv::State;

TEST(Types, StateNamesDescribeWhatIsMeasured) {
    EXPECT_EQ(std::string_view{bcv::to_string(State::Unknown)}, "unknown");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Absent)}, "absent");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Alert)}, "alert");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Inactive)}, "inactive");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Slumped)}, "slumped");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Drowsy)}, "drowsy");
    EXPECT_EQ(std::string_view{bcv::to_string(State::Asleep)}, "asleep");
}

TEST(Types, WholebodyLayoutHas133Points) {
    EXPECT_EQ(bcv::kNumKeypoints, 133u);
    EXPECT_EQ(bcv::wb::kFaceBegin, 23u);
    EXPECT_EQ(bcv::wb::kLeftHandBegin, 91u);
    EXPECT_EQ(bcv::wb::kRightHandBegin, 112u);
}
