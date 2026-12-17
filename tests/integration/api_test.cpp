#include "server_fixture.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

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

namespace {
// Stores the photo rotated 90° counter-clockwise and tags it EXIF orientation 6
// ("rotate 90° clockwise to display"), the way phones save portrait shots.
Upload exif_rotated(const std::string& name) {
  cv::Mat img = testpaths::load_fixture(name), turned;
  cv::rotate(img, turned, cv::ROTATE_90_COUNTERCLOCKWISE);
  std::vector<uchar> jpeg;
  cv::imencode(".jpg", turned, jpeg);
  const unsigned char exif[] = {
      0xFF, 0xE1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0,         // APP1, length 34
      'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,             // TIFF header, IFD at 8
      0x01, 0x00,                                               // 1 entry
      0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,  // Orientation=6
      0x00, 0x00, 0x00, 0x00};                                  // no next IFD
  std::string bytes(jpeg.begin(), jpeg.begin() + 2);            // SOI
  bytes.append(reinterpret_cast<const char*>(exif), sizeof(exif));
  bytes.append(jpeg.begin() + 2, jpeg.end());
  return {"rot_" + name, bytes};
}
}  // namespace

TEST_F(Api, ExifRotatedPhotosEnroll) {
  auto r = post_person("A", {exif_rotated("a_1.jpg"), exif_rotated("a_2.jpg"),
                             exif_rotated("a_3.jpg")});
  EXPECT_EQ(r.status, 201) << r.body;
}

TEST_F(Api, InvalidUtf8NameIs400) {
  auto r = post_person("Zo\xEB", a_images());
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(get("/api/people").json().size(), 0u);
}

TEST_F(Api, ForeignOriginPostIs403) {
  auto r = post_person("A", a_images(), {{"Origin", "http://evil.example"}});
  EXPECT_EQ(r.status, 403);
  EXPECT_EQ(get("/api/people").json().size(), 0u);
}

TEST_F(Api, SameOriginPostIsAllowed) {
  auto r = post_person("A", a_images(), {{"Origin", base}});
  EXPECT_EQ(r.status, 201) << r.body;
}

TEST_F(Api, ForeignOriginDeleteIs403) {
  auto id = post_person("A", a_images()).json()["id"].get<int64_t>();
  auto r = del("/api/people/" + std::to_string(id), {{"Origin", "http://evil.example"}});
  EXPECT_EQ(r.status, 403);
  EXPECT_EQ(get("/api/people").json().size(), 1u);
}

TEST_F(Api, OversizedUploadIs413) {
  std::vector<Upload> big{{"big.jpg", std::string(61 * 1024 * 1024, 'x')},
                          fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg")};
  EXPECT_EQ(post_person("A", big).status, 413);
}

TEST_F(Api, LongNameAsksToShorten) {
  auto r = post_person(std::string(65, 'a'), a_images());
  EXPECT_EQ(r.status, 400);
  EXPECT_EQ(r.json()["error"], "Name is too long. Please shorten it to 64 characters or fewer.");
}

TEST_F(Api, ThinImageIs400WithIndex) {
  std::vector<uchar> thin;
  cv::imencode(".jpg", cv::Mat(2000, 1, CV_8UC3, cv::Scalar(90, 120, 200)), thin);
  auto r = post_person("A", {{"thin.jpg", std::string(thin.begin(), thin.end())},
                             fixture_upload("a_1.jpg"), fixture_upload("a_2.jpg")});
  EXPECT_EQ(r.status, 400) << r.body;
  EXPECT_EQ(r.json()["image_index"], 0);
}
