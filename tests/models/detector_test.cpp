#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include "facecore/detector.hpp"
#include "../support/test_paths.hpp"

using facecore::clamp_box;
using facecore::Detector;

TEST(ClampBox, NegativeAndOverflowClamped) {
  EXPECT_EQ(clamp_box({-10, -5, 50, 50}, {40, 40}), cv::Rect(0, 0, 40, 40));
}

TEST(ClampBox, InsideIsUnchanged) {
  EXPECT_EQ(clamp_box({5, 6, 10, 12}, {40, 40}), cv::Rect(5, 6, 10, 12));
}

TEST(ClampBox, FullyOutsideIsEmpty) {
  EXPECT_TRUE(clamp_box({50, 50, 10, 10}, {40, 40}).empty());
}

TEST(Detector, NoFace) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  EXPECT_EQ(d.detect(testpaths::load_fixture("noface.jpg")).size(), 0u);
}

TEST(Detector, SingleFace) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  auto faces = d.detect(testpaths::load_fixture("a_1.jpg"));
  ASSERT_EQ(faces.size(), 1u);
  EXPECT_GE(faces[0].confidence, 0.9f);
}

TEST(Detector, Group) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  EXPECT_EQ(d.detect(testpaths::load_fixture("group.jpg")).size(),
            static_cast<size_t>(testpaths::expected_group_faces()));
}

namespace {
// Scale `img` to fit inside `size` and pad the rest with black.
cv::Mat letterbox(const cv::Mat& img, cv::Size size) {
  double s = std::min(double(size.width) / img.cols, double(size.height) / img.rows);
  cv::Mat scaled;
  cv::resize(img, scaled, {}, s, s);
  cv::Mat out(size, img.type(), cv::Scalar::all(0));
  scaled.copyTo(out(cv::Rect((size.width - scaled.cols) / 2, (size.height - scaled.rows) / 2,
                             scaled.cols, scaled.rows)));
  return out;
}
}  // namespace

TEST(Detector, AnySizeInput) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  cv::Mat a1 = testpaths::load_fixture("a_1.jpg");
  for (cv::Size size : {cv::Size(1280, 720), cv::Size(480, 800)}) {
    cv::Mat img = letterbox(a1, size);
    auto faces = d.detect(img);
    ASSERT_EQ(faces.size(), 1u) << size;
    cv::Rect bounds(0, 0, img.cols, img.rows);
    EXPECT_EQ(faces[0].box & bounds, faces[0].box) << size;
    EXPECT_GT(faces[0].box.area(), 0) << size;
  }
}

TEST(Detector, SameImageAtTwoSizesGivesScaledBox) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  cv::Mat a1 = testpaths::load_fixture("a_1.jpg");
  cv::Mat half;
  cv::resize(a1, half, {}, 0.5, 0.5);
  auto full = d.detect(a1);
  auto small = d.detect(half);
  ASSERT_EQ(full.size(), 1u);
  ASSERT_EQ(small.size(), 1u);
  EXPECT_NEAR(small[0].box.x * 2, full[0].box.x, 8);
  EXPECT_NEAR(small[0].box.width * 2, full[0].box.width, 8);
}

// A face filling most of the frame (someone close to the webcam) must still be
// found, and reported in the original image's coordinates.
TEST(Detector, LargeCloseUpFace) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  cv::Mat img = testpaths::load_fixture("a_4.jpg");
  auto faces = d.detect(img);
  ASSERT_EQ(faces.size(), 1u);
  EXPECT_GT(faces[0].box.width, img.cols / 3);
  cv::Point c = (faces[0].box.tl() + faces[0].box.br()) / 2;
  EXPECT_NEAR(c.x, img.cols / 2, img.cols / 5);
  // Landmarks are in original coordinates too: right eye (cols 4,5) inside the box.
  cv::Point eye(cvRound(faces[0].row.at<float>(4)), cvRound(faces[0].row.at<float>(5)));
  EXPECT_TRUE(faces[0].box.contains(eye));
}

// Bad lighting: the frame at 8% brightness with noise, like a dim room.
TEST(Detector, DimFaceIsFound) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  auto faces = d.detect(testpaths::webcam_frame(testpaths::load_fixture("a_4.jpg"), 170, 0.08));
  EXPECT_EQ(faces.size(), 1u);
}

// Leaning out of frame: about half the face is past the left edge.
TEST(Detector, HalfOutOfFrameFaceIsFound) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  auto faces = d.detect(testpaths::webcam_frame(testpaths::load_fixture("a_4.jpg"), -160, 1.0));
  ASSERT_EQ(faces.size(), 1u);
  EXPECT_EQ(faces[0].box.x, 0);  // clamped at the edge
}

// The lower cut-off must not invent faces in empty or busy scenes.
TEST(Detector, NoFalseFacesInEmptyFrames) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  cv::Mat grey(480, 640, CV_8UC3, cv::Scalar(150, 150, 150)), noise(480, 640, CV_8UC3);
  cv::RNG(3).fill(noise, cv::RNG::UNIFORM, 0, 256);
  EXPECT_TRUE(d.detect(grey).empty());
  EXPECT_TRUE(d.detect(noise).empty());
  EXPECT_TRUE(d.detect(testpaths::load_fixture("noface.jpg")).empty());
  EXPECT_TRUE(d.detect(testpaths::webcam_frame(testpaths::load_fixture("noface.jpg"), 170, 0.08)).empty());
}

// Images too thin to hold a face (a 1-pixel strip) give no faces, not a crash.
TEST(Detector, ThinImagesGiveNoFaces) {
  REQUIRE_MODELS();
  Detector d(testpaths::yunet_path());
  for (const cv::Size& s : {cv::Size(1, 2000), cv::Size(2000, 1), cv::Size(1, 1), cv::Size(3, 900)}) {
    cv::Mat img(s, CV_8UC3, cv::Scalar(90, 120, 200));
    std::vector<facecore::DetectedFace> faces;
    EXPECT_NO_THROW(faces = d.detect(img)) << s;
    EXPECT_TRUE(faces.empty()) << s;
  }
}
