#include "../integration/server_fixture.hpp"

#include <opencv2/imgcodecs.hpp>

using Ws = ServerFixture;

namespace {
cv::Point center(const nlohmann::json& f) {
  return {f["x"].get<int>() + f["w"].get<int>() / 2, f["y"].get<int>() + f["h"].get<int>() / 2};
}
}  // namespace

TEST_F(Ws, RecognizesStream) {
  ASSERT_EQ(post_person("A", {fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg"),
                              fixture_upload("a_3.jpg")}).status, 201);
  ASSERT_EQ(post_person("B", {fixture_upload("b_1.jpg"), fixture_upload("b_2.jpg"),
                              fixture_upload("b_3.jpg")}).status, 201);
  facecore::Detector detector(testpaths::yunet_path());
  WsClient c(ws_url());
  ASSERT_TRUE(c.open);

  const std::vector<std::pair<std::string, std::string>> frames{
      {"a_4.jpg", "A"}, {"b_4.jpg", "B"}, {"c_1.jpg", "Unknown"}, {"noface.jpg", ""}};
  uint32_t id = 1;
  for (const auto& [file, expected] : frames) {
    c.send_frame(id, read_file(testpaths::fixture(file)));
    auto reply = c.next();
    ASSERT_TRUE(reply) << "no reply for " << file;
    EXPECT_EQ((*reply)["frame_id"], id);
    auto faces = (*reply)["faces"];
    if (expected.empty()) {
      EXPECT_TRUE(faces.empty()) << file;
    } else {
      ASSERT_EQ(faces.size(), 1u) << file;
      EXPECT_EQ(faces[0]["name"], expected) << file;
      auto truth = detector.detect(testpaths::load_fixture(file));
      ASSERT_EQ(truth.size(), 1u);
      cv::Point tc = (truth[0].box.tl() + truth[0].box.br()) / 2;
      cv::Point got = center(faces[0]);
      EXPECT_LE(std::abs(got.x - tc.x), 10) << file;
      EXPECT_LE(std::abs(got.y - tc.y), 10) << file;
    }
    ++id;
  }
}

TEST_F(Ws, BadFrameKeepsConnection) {
  ASSERT_EQ(post_person("A", {fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg"),
                              fixture_upload("a_3.jpg")}).status, 201);
  WsClient c(ws_url());
  ASSERT_TRUE(c.open);
  c.send_frame(9, "garbage");
  auto bad = c.next();
  ASSERT_TRUE(bad);
  EXPECT_EQ(*bad, nlohmann::json({{"frame_id", 9}, {"error", "bad_frame"}}));
  c.send_frame(10, read_file(testpaths::fixture("a_4.jpg")));
  auto ok = c.next();
  ASSERT_TRUE(ok);
  EXPECT_EQ((*ok)["frame_id"], 10);
  ASSERT_EQ((*ok)["faces"].size(), 1u);
  EXPECT_EQ((*ok)["faces"][0]["name"], "A");
}

TEST_F(Ws, ShortMessage) {
  WsClient c(ws_url());
  ASSERT_TRUE(c.open);
  c.send_raw(std::string("\x01\x00", 2));
  auto r = c.next();
  ASSERT_TRUE(r);
  EXPECT_EQ(*r, nlohmann::json({{"frame_id", 0}, {"error", "bad_frame"}}));
  EXPECT_FALSE(c.closed);
}

TEST_F(Ws, ForeignOriginIsRefused) {
  WsClient c(ws_url(), {{"Origin", "http://evil.example"}});
  EXPECT_FALSE(c.open);
}

TEST_F(Ws, SameOriginIsAccepted) {
  WsClient c(ws_url(), {{"Origin", base}});
  EXPECT_TRUE(c.open);
}

TEST_F(Ws, OversizedMessageClosesConnection) {
  WsClient c(ws_url());
  ASSERT_TRUE(c.open);
  c.send_frame(1, std::string(5 * 1024 * 1024, 'x'));
  EXPECT_TRUE(c.wait_closed(std::chrono::seconds(10)));
}
