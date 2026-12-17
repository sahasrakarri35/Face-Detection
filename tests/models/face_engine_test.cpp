#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <thread>

#include <opencv2/imgproc.hpp>

#include "facecore/face_engine.hpp"
#include "facecore/sqlite_store.hpp"
#include "../support/test_paths.hpp"

using namespace facecore;
using testpaths::load_fixture;

namespace {
struct EngineFixture : ::testing::Test {
  void SetUp() override {
    REQUIRE_MODELS();
    store = std::make_unique<SqliteStore>(":memory:");
    engine = std::make_unique<FaceEngine>(Detector(testpaths::yunet_path()),
                                          Embedder(testpaths::sface_path()), *store,
                                          kDefaultThreshold);
  }
  std::vector<cv::Mat> imgs(std::initializer_list<const char*> names) {
    std::vector<cv::Mat> out;
    for (auto n : names) out.push_back(load_fixture(n));
    return out;
  }
  std::unique_ptr<SqliteStore> store;
  std::unique_ptr<FaceEngine> engine;
};
}  // namespace

TEST_F(EngineFixture, EnrollThenRecognize) {
  engine->enroll("A", imgs({"a_1.jpg", "a_2.jpg", "a_3.jpg"}));
  engine->enroll("B", imgs({"b_1.jpg", "b_2.jpg", "b_3.jpg"}));
  auto ra = engine->recognize(load_fixture("a_4.jpg"));
  ASSERT_EQ(ra.size(), 1u);
  EXPECT_EQ(ra[0].name, "A");
  auto rb = engine->recognize(load_fixture("b_4.jpg"));
  ASSERT_EQ(rb.size(), 1u);
  EXPECT_EQ(rb[0].name, "B");
  auto rc = engine->recognize(load_fixture("c_1.jpg"));
  ASSERT_EQ(rc.size(), 1u);
  EXPECT_EQ(rc[0].name, "Unknown");
}

TEST_F(EngineFixture, EnrollReturnsPerson) {
  Person p = engine->enroll("A", imgs({"a_1.jpg", "a_2.jpg", "a_3.jpg"}));
  EXPECT_GT(p.id, 0);
  EXPECT_EQ(p.name, "A");
  EXPECT_EQ(p.samples, 3);
  EXPECT_EQ(engine->list().size(), 1u);
}

TEST_F(EngineFixture, EnrollRejectsNoFace) {
  try {
    engine->enroll("X", imgs({"a_1.jpg", "noface.jpg", "a_2.jpg"}));
    FAIL() << "expected EnrollError";
  } catch (const EnrollError& e) {
    EXPECT_EQ(e.image_index, 1);
    EXPECT_STREQ(e.what(), "no face found");
  }
  EXPECT_TRUE(engine->list().empty());
}

TEST_F(EngineFixture, EnrollRejectsMultiFace) {
  try {
    engine->enroll("X", imgs({"group.jpg", "a_1.jpg", "a_2.jpg"}));
    FAIL() << "expected EnrollError";
  } catch (const EnrollError& e) {
    EXPECT_EQ(e.image_index, 0);
    EXPECT_STREQ(e.what(), "more than one face found");
  }
  EXPECT_TRUE(engine->list().empty());
}

TEST_F(EngineFixture, AcceptsGrayAndBgra) {
  cv::Mat gray, bgra;
  cv::cvtColor(load_fixture("a_1.jpg"), gray, cv::COLOR_BGR2GRAY);
  cv::cvtColor(load_fixture("a_2.jpg"), bgra, cv::COLOR_BGR2BGRA);
  Person p = engine->enroll("A", {gray, bgra, load_fixture("a_3.jpg")});
  EXPECT_EQ(p.samples, 3);
}

TEST_F(EngineFixture, DeleteMakesUnknown) {
  Person p = engine->enroll("A", imgs({"a_1.jpg", "a_2.jpg", "a_3.jpg"}));
  ASSERT_EQ(engine->recognize(load_fixture("a_4.jpg"))[0].name, "A");
  EXPECT_TRUE(engine->remove(p.id));
  auto r = engine->recognize(load_fixture("a_4.jpg"));
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].name, "Unknown");
  EXPECT_FALSE(engine->remove(p.id));
}

TEST_F(EngineFixture, ConcurrentRecognize) {
  engine->enroll("A", imgs({"a_1.jpg", "a_2.jpg", "a_3.jpg"}));
  cv::Mat a4 = load_fixture("a_4.jpg");
  std::atomic<int> wrong{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < 10; ++i) {
        auto r = engine->recognize(a4);
        if (r.size() != 1 || r[0].name != "A") ++wrong;
      }
    });
  }
  engine->enroll("B", imgs({"b_1.jpg", "b_2.jpg", "b_3.jpg"}));
  for (auto& th : threads) th.join();
  EXPECT_EQ(wrong.load(), 0);
}

// People saved before a restart are recognized by a freshly built engine.
TEST(FaceEngineRestart, LoadsExistingPeople) {
  REQUIRE_MODELS();
  auto dir = std::filesystem::temp_directory_path() / "facecore_engine_restart";
  std::filesystem::remove_all(dir);
  auto path = (dir / "people.db").string();
  {
    SqliteStore store(path);
    FaceEngine engine(Detector(testpaths::yunet_path()), Embedder(testpaths::sface_path()), store,
                      kDefaultThreshold);
    engine.enroll("A", {load_fixture("a_1.jpg"), load_fixture("a_2.jpg"), load_fixture("a_3.jpg")});
  }
  {
    SqliteStore store(path);
    FaceEngine engine(Detector(testpaths::yunet_path()), Embedder(testpaths::sface_path()),
                      store, kDefaultThreshold);
    auto r = engine.recognize(load_fixture("a_4.jpg"));
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].name, "A");
  }  // close the database first: Windows can't delete a file that is open
  std::filesystem::remove_all(dir);
}

TEST_F(EngineFixture, RecognizesInDimLightAndAtTheEdge) {
  engine->enroll("A", imgs({"a_1.jpg", "a_2.jpg", "a_3.jpg"}));
  engine->enroll("B", imgs({"b_1.jpg", "b_2.jpg", "b_3.jpg"}));
  const cv::Mat a4 = load_fixture("a_4.jpg");
  for (const auto& frame : {testpaths::webcam_frame(a4, 170, 0.08),
                            testpaths::webcam_frame(a4, -130, 1.0)}) {
    auto r = engine->recognize(frame);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].name, "A");
  }
  auto other = engine->recognize(testpaths::webcam_frame(load_fixture("c_1.jpg"), 170, 0.08));
  ASSERT_EQ(other.size(), 1u);
  EXPECT_EQ(other[0].name, "Unknown");
}
