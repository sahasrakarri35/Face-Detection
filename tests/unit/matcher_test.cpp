#include <gtest/gtest.h>

#include <cmath>

#include "facecore/matcher.hpp"

using facecore::best_match;
using facecore::cosine;
using facecore::Embedding;
using facecore::StoredEmbedding;

namespace {

// Unit vector along axis 0.
Embedding axis0() {
  Embedding v(128, 0.0f);
  v[0] = 1.0f;
  return v;
}

// Unit vector whose cosine with axis0() is exactly `c`.
Embedding with_cosine(float c) {
  Embedding v(128, 0.0f);
  v[0] = c;
  v[1] = std::sqrt(1.0f - c * c);
  return v;
}

}  // namespace

TEST(Cosine, IdenticalIsOne) {
  EXPECT_NEAR(cosine(axis0(), axis0()), 1.0f, 1e-5);
}

TEST(Cosine, OrthogonalIsZero) {
  EXPECT_NEAR(cosine(axis0(), with_cosine(0.0f)), 0.0f, 1e-5);
}

TEST(Cosine, ZeroVectorIsZero) {
  EXPECT_EQ(cosine(axis0(), Embedding(128, 0.0f)), 0.0f);
}

TEST(BestMatch, EmptyGalleryUnknown) {
  auto m = best_match(axis0(), {}, 0.363f);
  EXPECT_EQ(m.name, "Unknown");
  EXPECT_EQ(m.person_id, -1);
  EXPECT_EQ(m.score, 0.0f);
}

TEST(BestMatch, AtThresholdIsKnown) {
  std::vector<StoredEmbedding> g{{1, "A", with_cosine(0.363f)}};
  auto m = best_match(axis0(), g, 0.363f);
  EXPECT_EQ(m.name, "A");
  EXPECT_EQ(m.person_id, 1);
  EXPECT_NEAR(m.score, 0.363f, 1e-5);
}

TEST(BestMatch, BelowThresholdUnknown) {
  std::vector<StoredEmbedding> g{{1, "A", with_cosine(0.362f)}};
  auto m = best_match(axis0(), g, 0.363f);
  EXPECT_EQ(m.name, "Unknown");
  EXPECT_EQ(m.person_id, -1);
  EXPECT_NEAR(m.score, 0.362f, 1e-5);
}

TEST(BestMatch, MaxOverPersonEmbeddings) {
  std::vector<StoredEmbedding> g{
      {1, "A", with_cosine(0.1f)},
      {1, "A", with_cosine(0.9f)},
      {2, "B", with_cosine(0.6f)},
  };
  auto m = best_match(axis0(), g, 0.363f);
  EXPECT_EQ(m.name, "A");
  EXPECT_EQ(m.person_id, 1);
  EXPECT_NEAR(m.score, 0.9f, 1e-5);
}
