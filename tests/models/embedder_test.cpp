#include <gtest/gtest.h>

#include <cmath>

#include "facecore/detector.hpp"
#include "facecore/embedder.hpp"
#include "facecore/matcher.hpp"
#include "../support/test_paths.hpp"

using namespace facecore;

namespace {
Embedding embed_fixture(const std::string& name) {
  Detector d(testpaths::yunet_path());
  Embedder e(testpaths::sface_path());
  cv::Mat img = testpaths::load_fixture(name);
  auto faces = d.detect(img);
  EXPECT_EQ(faces.size(), 1u) << name;
  if (faces.empty()) return Embedding(128, 0.0f);
  return e.embed(img, faces[0]);
}
}  // namespace

TEST(Embedder, NormalizedLength) {
  REQUIRE_MODELS();
  Embedding v = embed_fixture("a_1.jpg");
  ASSERT_EQ(v.size(), 128u);
  double norm = 0;
  for (float x : v) norm += double(x) * x;
  EXPECT_NEAR(std::sqrt(norm), 1.0, 1e-4);
}

TEST(Embedder, SamePersonAboveThreshold) {
  REQUIRE_MODELS();
  EXPECT_GE(cosine(embed_fixture("a_1.jpg"), embed_fixture("a_4.jpg")), kDefaultThreshold);
  EXPECT_GE(cosine(embed_fixture("b_1.jpg"), embed_fixture("b_4.jpg")), kDefaultThreshold);
}

TEST(Embedder, DifferentPeopleBelowThreshold) {
  REQUIRE_MODELS();
  EXPECT_LT(cosine(embed_fixture("a_1.jpg"), embed_fixture("b_1.jpg")), kDefaultThreshold);
  EXPECT_LT(cosine(embed_fixture("a_1.jpg"), embed_fixture("c_1.jpg")), kDefaultThreshold);
}
