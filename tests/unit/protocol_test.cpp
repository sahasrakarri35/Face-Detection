#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "facecore/protocol.hpp"

using namespace facecore;
using nlohmann::json;

TEST(Protocol, ParsesLittleEndianId) {
  std::string msg("\x2A\x00\x00\x00JPEGDATA", 12);
  uint32_t id = 999;
  std::vector<uchar> jpeg;
  ASSERT_TRUE(parse_frame(msg, id, jpeg));
  EXPECT_EQ(id, 42u);
  EXPECT_EQ(std::string(jpeg.begin(), jpeg.end()), "JPEGDATA");
}

TEST(Protocol, ParsesHighBytesOfId) {
  std::string msg("\x01\x02\x03\x04X", 5);
  uint32_t id = 0;
  std::vector<uchar> jpeg;
  ASSERT_TRUE(parse_frame(msg, id, jpeg));
  EXPECT_EQ(id, 0x04030201u);
}

TEST(Protocol, TooShortIsRejected) {
  uint32_t id = 999;
  std::vector<uchar> jpeg;
  EXPECT_FALSE(parse_frame(std::string("\x01\x00", 2), id, jpeg));
  EXPECT_EQ(id, 0u);

  id = 999;
  EXPECT_FALSE(parse_frame(std::string("\x05\x00\x00\x00", 4), id, jpeg));
  EXPECT_EQ(id, 5u);
}

TEST(Protocol, ResultsJsonShape) {
  std::vector<Result> faces{{cv::Rect(10, 20, 30, 40), "Ada", 0.71f}};
  auto j = json::parse(results_json(7, faces));
  EXPECT_EQ(j["frame_id"], 7);
  ASSERT_EQ(j["faces"].size(), 1u);
  const auto& f = j["faces"][0];
  EXPECT_EQ(f["x"], 10);
  EXPECT_EQ(f["y"], 20);
  EXPECT_EQ(f["w"], 30);
  EXPECT_EQ(f["h"], 40);
  EXPECT_EQ(f["name"], "Ada");
  EXPECT_NEAR(f["score"].get<double>(), 0.71, 1e-5);
}

TEST(Protocol, EmptyFacesIsEmptyArray) {
  auto j = json::parse(results_json(1, {}));
  ASSERT_TRUE(j["faces"].is_array());
  EXPECT_TRUE(j["faces"].empty());
}

TEST(Protocol, NameEscapingRoundTrips) {
  const std::string name = u8"Zoë \"Z\" O'Neil";
  std::vector<Result> faces{{cv::Rect(0, 0, 1, 1), name, 0.5f}};
  auto j = json::parse(results_json(1, faces));
  EXPECT_EQ(j["faces"][0]["name"].get<std::string>(), name);
}

TEST(Protocol, BadFrameJson) {
  EXPECT_EQ(json::parse(bad_frame_json(3)), json({{"frame_id", 3}, {"error", "bad_frame"}}));
}

TEST(Protocol, PersonJson) {
  EXPECT_EQ(person_json(Person{5, "Ada", 3}), json({{"id", 5}, {"name", "Ada"}, {"samples", 3}}));
}

TEST(Protocol, CleanName) {
  EXPECT_EQ(clean_name("  Ada  "), std::optional<std::string>("Ada"));
  EXPECT_EQ(clean_name("   "), std::nullopt);
  EXPECT_EQ(clean_name(""), std::nullopt);
  EXPECT_EQ(clean_name(std::string(64, 'a')), std::optional<std::string>(std::string(64, 'a')));
  EXPECT_EQ(clean_name(std::string(65, 'a')), std::nullopt);
}

TEST(Protocol, CleanNameRejectsInvalidUtf8) {
  EXPECT_FALSE(facecore::clean_name("Zo\xEB"));          // Latin-1 byte
  EXPECT_FALSE(facecore::clean_name("Ab\xC3"));          // truncated sequence
  EXPECT_FALSE(facecore::clean_name("\xED\xA0\x80x"));   // UTF-16 surrogate
  EXPECT_FALSE(facecore::clean_name("\xC0\xAF"));        // overlong encoding
  EXPECT_EQ(facecore::clean_name("Zo\xC3\xAB \xF0\x9F\x99\x82"), "Zo\xC3\xAB \xF0\x9F\x99\x82");
}

TEST(Protocol, NameLimitCountsCharactersNotBytes) {
  std::string e64, e65;  // "ë" is 2 bytes in UTF-8
  for (int i = 0; i < 64; ++i) e64 += "\xC3\xAB";
  e65 = e64 + "\xC3\xAB";
  EXPECT_EQ(facecore::clean_name(e64), e64);
  EXPECT_FALSE(facecore::name_too_long(e64));
  EXPECT_FALSE(facecore::clean_name(e65));
  EXPECT_TRUE(facecore::name_too_long(e65));
  EXPECT_TRUE(facecore::name_too_long(std::string(65, 'a')));
  EXPECT_FALSE(facecore::name_too_long("  " + std::string(64, 'a') + "  "));
  EXPECT_FALSE(facecore::name_too_long("   "));
}
