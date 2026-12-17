#include "server_fixture.hpp"

using Api = ServerFixture;

namespace {
std::vector<Upload> a_images() {
  return {fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg"), fixture_upload("a_3.jpg")};
}
}  // namespace

TEST_F(Api, ListStartsEmpty) {
  auto r = get("/api/people");
  EXPECT_EQ(r.status, 200);
  EXPECT_EQ(r.json(), nlohmann::json::array());
}

TEST_F(Api, EnrollAndList) {
  auto r = post_person("A", a_images());
  ASSERT_EQ(r.status, 201) << r.body;
  EXPECT_EQ(r.json()["name"], "A");
  EXPECT_EQ(r.json()["samples"], 3);
  auto list = get("/api/people").json();
  ASSERT_EQ(list.size(), 1u);
  EXPECT_EQ(list[0]["id"], r.json()["id"]);
}

TEST_F(Api, UnicodeNameRoundTrips) {
  const std::string name = u8"Zoë \"Z\" O'Neil";
  ASSERT_EQ(post_person(name, a_images()).status, 201);
  EXPECT_EQ(get("/api/people").json()[0]["name"].get<std::string>(), name);
}

TEST_F(Api, NameIsTrimmed) {
  auto r = post_person("  Ada  ", a_images());
  ASSERT_EQ(r.status, 201);
  EXPECT_EQ(r.json()["name"], "Ada");
}

TEST_F(Api, BlankNameIs400) {
  auto r = post_person("   ", a_images());
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["error"], "name required");
}

TEST_F(Api, TooFewImagesIs400) {
  auto r = post_person("A", {fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg")});
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["error"], "3 to 10 images required");
}

TEST_F(Api, TooManyImagesIs400) {
  std::vector<Upload> many(11, fixture_upload("a_1.jpg"));
  EXPECT_EQ(post_person("A", many).status, 400);
}

TEST_F(Api, NoFaceImageIs400WithIndex) {
  auto r = post_person("A", {fixture_upload("a_1.jpg"), fixture_upload("noface.jpg"),
                             fixture_upload("a_2.jpg")});
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["image_index"], 1);
  EXPECT_EQ(r.json()["error"], "no face found");
  EXPECT_TRUE(get("/api/people").json().empty());
}

TEST_F(Api, MultiFaceImageIs400WithIndex) {
  auto r = post_person("A", {fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg"),
                             fixture_upload("group.jpg")});
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["image_index"], 2);
  EXPECT_EQ(r.json()["error"], "more than one face found");
}

TEST_F(Api, GarbageImageIs400) {
  auto r = post_person("A", {{"x.jpg", "notanimage"}, fixture_upload("a_1.jpg"),
                             fixture_upload("a_2.jpg")});
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["image_index"], 0);
  EXPECT_EQ(r.json()["error"], "image 0 could not be read");
}

TEST_F(Api, NotMultipartIs400) {
  EXPECT_EQ(request("POST", "/api/people", "{}", "application/json").status, 400);
}

TEST_F(Api, DeleteAndMissing) {
  auto id = post_person("A", a_images()).json()["id"].get<int64_t>();
  EXPECT_EQ(del("/api/people/" + std::to_string(id)).status, 204);
  auto again = del("/api/people/" + std::to_string(id));
  EXPECT_EQ(again.status, 404);
  EXPECT_EQ(again.json()["error"], "not found");
}

TEST_F(Api, ServesIndex) {
  auto r = get("/");
  EXPECT_EQ(r.status, 200);
  EXPECT_NE(r.body.find("<video"), std::string::npos);
}
