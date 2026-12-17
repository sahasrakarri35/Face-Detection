#include <bcv/sinks/jsonl_sink.hpp>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <limits>
#include <sstream>

using namespace bcv;

namespace {
Event sample() {
    Event e;
    e.ts_ms = 1234;
    e.from = State::Alert;
    e.to = State::Slumped;
    e.label = "sulking";
    e.track_id = 3;
    e.metrics = {{"slump", 0.97f}, {"head_down", 0.8f}};
    return e;
}
}  // namespace

TEST(JsonlSink, MatchesSchema) {
    auto j = nlohmann::json::parse(to_json_line(sample()));
    EXPECT_EQ(j.at("ts_ms").get<std::int64_t>(), 1234);
    EXPECT_EQ(j.at("track_id").get<int>(), 3);
    EXPECT_EQ(j.at("from").get<std::string>(), "alert");
    EXPECT_EQ(j.at("state").get<std::string>(), "slumped");
    EXPECT_EQ(j.at("label").get<std::string>(), "sulking");
    EXPECT_NEAR(j.at("metrics").at("slump").get<double>(), 0.97, 1e-6);
    EXPECT_EQ(j.size(), 6u);
}

TEST(JsonlSink, OneObjectPerLine) {
    std::ostringstream os;
    JsonlSink sink{os};
    sink.write(sample());
    sink.write(sample());
    std::istringstream in(os.str());
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        EXPECT_TRUE(nlohmann::json::parse(line).is_object());
        ++n;
    }
    EXPECT_EQ(n, 2);
}

TEST(JsonlSink, EscapesLabels) {
    Event e = sample();
    e.label = "quote\" backslash\\ newline\n tab\t";
    const std::string line = to_json_line(e);
    EXPECT_EQ(line.find('\n'), std::string::npos);
    EXPECT_EQ(nlohmann::json::parse(line).at("label").get<std::string>(), e.label);
}

TEST(JsonlSink, InvalidUtf8IsReplacedNotThrown) {
    Event e = sample();
    e.label = std::string("bad\xff");
    EXPECT_TRUE(nlohmann::json::parse(to_json_line(e)).is_object());
}

TEST(JsonlSink, NonFiniteMetricsAreOmitted) {
    Event e = sample();
    e.metrics["nan"] = std::numeric_limits<float>::quiet_NaN();
    e.metrics["inf"] = std::numeric_limits<float>::infinity();
    auto j = nlohmann::json::parse(to_json_line(e));
    EXPECT_FALSE(j.at("metrics").contains("nan"));
    EXPECT_FALSE(j.at("metrics").contains("inf"));
}

TEST(JsonlSink, UnwritablePathThrows) {
    EXPECT_THROW(JsonlSink::open("no/such/dir/at/all/events.jsonl"), SinkError);
}

TEST(JsonlSink, FailedStreamThrows) {
    std::ostringstream os;
    os.setstate(std::ios::badbit);
    JsonlSink sink{os};
    EXPECT_THROW(sink.write(sample()), SinkError);
}
