#include <gtest/gtest.h>

#include "facecore/version.hpp"

TEST(Smoke, VersionIsSet) { EXPECT_STRNE(facecore::version(), ""); }
