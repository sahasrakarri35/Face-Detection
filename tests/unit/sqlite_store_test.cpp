#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>

#include "facecore/sqlite_store.hpp"

using namespace facecore;

namespace {
Embedding vec(float seed) {
  Embedding v(128);
  for (size_t i = 0; i < v.size(); ++i) v[i] = seed + 0.001f * float(i);
  return v;
}
}  // namespace

TEST(SqliteStore, AddListRemove) {
  SqliteStore s(":memory:");
  int64_t id = s.add("Ada", {vec(1), vec(2)});
  EXPECT_GT(id, 0);
  auto people = s.list();
  ASSERT_EQ(people.size(), 1u);
  EXPECT_EQ(people[0].id, id);
  EXPECT_EQ(people[0].name, "Ada");
  EXPECT_EQ(people[0].samples, 2);
  EXPECT_TRUE(s.remove(id));
  EXPECT_TRUE(s.list().empty());
  EXPECT_TRUE(s.all_embeddings().empty());
  EXPECT_FALSE(s.remove(id));
}

TEST(SqliteStore, EmbeddingsRoundTrip) {
  SqliteStore s(":memory:");
  Embedding v1 = vec(0.25f);
  int64_t id = s.add("Ada", {v1});
  auto all = s.all_embeddings();
  ASSERT_EQ(all.size(), 1u);
  EXPECT_EQ(all[0].person_id, id);
  EXPECT_EQ(all[0].name, "Ada");
  ASSERT_EQ(all[0].vec.size(), 128u);
  EXPECT_EQ(std::memcmp(all[0].vec.data(), v1.data(), 128 * sizeof(float)), 0);
}

TEST(SqliteStore, DuplicateNamesAllowed) {
  SqliteStore s(":memory:");
  int64_t a = s.add("Sam", {vec(1)});
  int64_t b = s.add("Sam", {vec(2)});
  EXPECT_NE(a, b);
  EXPECT_EQ(s.list().size(), 2u);
}

TEST(SqliteStore, UnicodeNameRoundTrips) {
  SqliteStore s(":memory:");
  const std::string name = u8"Zoë \"Z\" O'Neil";
  s.add(name, {vec(1)});
  EXPECT_EQ(s.list()[0].name, name);
}

TEST(SqliteStore, PersistsToFile) {
  auto dir = std::filesystem::temp_directory_path() / "facecore_store_test";
  std::filesystem::remove_all(dir);
  auto path = (dir / "sub" / "people.db").string();  // parent dirs created by the store
  {
    SqliteStore s(path);
    s.add("Ada", {vec(1)});
  }
  {
    SqliteStore s(path);
    auto people = s.list();
    ASSERT_EQ(people.size(), 1u);
    EXPECT_EQ(people[0].name, "Ada");
  }
  std::filesystem::remove_all(dir);
}
