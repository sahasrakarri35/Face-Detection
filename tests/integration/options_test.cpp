#include <gtest/gtest.h>

#include "routes.hpp"

namespace {
server::Options parse(std::vector<std::string> args) {
  args.insert(args.begin(), "face_server");
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  return server::parse_args(int(argv.size()), argv.data());
}
}  // namespace

TEST(Options, Defaults) {
  auto o = parse({});
  EXPECT_EQ(o.port, 8080);
  EXPECT_EQ(o.models, "models/");
  EXPECT_EQ(o.db, "data/people.db");
  EXPECT_FLOAT_EQ(o.threshold, 0.363f);
  EXPECT_EQ(o.web, "web/");
  EXPECT_EQ(o.bind, "127.0.0.1");
}

TEST(Options, Overrides) {
  auto o = parse({"--port", "9000", "--models", "m", "--db", "x.db", "--threshold", "0.5",
                  "--web", "w", "--bind", "0.0.0.0"});
  EXPECT_EQ(o.port, 9000);
  EXPECT_EQ(o.models, "m");
  EXPECT_EQ(o.db, "x.db");
  EXPECT_FLOAT_EQ(o.threshold, 0.5f);
  EXPECT_EQ(o.web, "w");
  EXPECT_EQ(o.bind, "0.0.0.0");
}

TEST(OptionsDeathTest, UnknownFlagExits2) {
  EXPECT_EXIT(parse({"--bogus", "1"}), ::testing::ExitedWithCode(2), "usage");
}

TEST(OptionsDeathTest, BadNumberExits2) {
  EXPECT_EXIT(parse({"--port", "abc"}), ::testing::ExitedWithCode(2), "usage");
}

TEST(OptionsDeathTest, MissingValueExits2) {
  EXPECT_EXIT(parse({"--port"}), ::testing::ExitedWithCode(2), "usage");
}
