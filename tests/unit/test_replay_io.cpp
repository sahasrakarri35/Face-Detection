#include <bcv/replay/replay.hpp>

#include <gtest/gtest.h>

#include <sstream>

#include "synthetic.hpp"

using namespace bcv;

TEST(ReplayIo, RoundTrips) {
    ReplayFrame f;
    f.ts_ms = 42;
    f.quality_ok = false;
    f.people.push_back(synth::upright(42));
    ReplayFrame g = parse_replay_line(to_replay_line(f));
    EXPECT_EQ(g.ts_ms, 42);
    EXPECT_FALSE(g.quality_ok);
    ASSERT_EQ(g.people.size(), 1u);
    EXPECT_FLOAT_EQ(g.people[0].kp[wb::kNose].x, f.people[0].kp[wb::kNose].x);
    EXPECT_EQ(g.people[0].ts_ms, 42);
}

TEST(ReplayIo, QualityDefaultsToTrueAndEmptyPeopleIsAllowed) {
    ReplayFrame f = parse_replay_line(R"({"ts_ms": 5, "people": []})");
    EXPECT_TRUE(f.quality_ok);
    EXPECT_TRUE(f.people.empty());
}

TEST(ReplayIo, RejectsWrongKeypointCount) {
    EXPECT_THROW(parse_replay_line(R"({"ts_ms": 0, "people": [{"kp": [[1, 2, 3]]}]})"),
                 ReplayError);
}

TEST(ReplayIo, RejectsMalformedInput) {
    EXPECT_THROW(parse_replay_line("not json"), ReplayError);
    EXPECT_THROW(parse_replay_line(R"({"people": []})"), ReplayError);
    EXPECT_THROW(parse_replay_line(R"({"ts_ms": "soon", "people": []})"), ReplayError);
}

TEST(ReplayIo, ReaderSkipsCommentsAndReportsLineNumbers) {
    std::istringstream in("# header\n\n{\"ts_ms\": 1, \"people\": []}\r\nbroken\n");
    ReplayReader r{in};
    auto f = r.next();
    ASSERT_TRUE(f.has_value());
    EXPECT_EQ(f->ts_ms, 1);
    try {
        r.next();
        FAIL() << "expected ReplayError";
    } catch (const ReplayError& e) {
        EXPECT_NE(std::string(e.what()).find("line 4"), std::string::npos) << e.what();
    }
}

TEST(ReplayIo, ReaderEndsWithNullopt) {
    std::istringstream in("");
    ReplayReader r{in};
    EXPECT_FALSE(r.next().has_value());
}
