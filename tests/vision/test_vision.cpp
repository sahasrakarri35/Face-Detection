// Tests for the OpenCV / ONNX Runtime layer. Model-contract tests run against the real weights
// in models/ (scripts/fetch_models.sh) and are skipped when the weights are not present.

#include <bcv/vision/frame_source.hpp>
#include <bcv/vision/onnx_models.hpp>
#include <bcv/vision/quality_gate.hpp>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace bcv;
namespace fs = std::filesystem;

namespace {

cv::Mat textured(int w, int h, int base) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(base, base, base));
    cv::RNG rng(7);
    for (int i = 0; i < 400; ++i) {
        cv::circle(img, {rng.uniform(0, w), rng.uniform(0, h)}, rng.uniform(2, 12),
                   cv::Scalar::all(rng.uniform(std::max(0, base - 60), std::min(255, base + 60))),
                   cv::FILLED);
    }
    return img;
}

std::string models_dir() {
    if (const char* d = std::getenv("BCV_MODELS_DIR")) return d;
    return std::string(BCV_SOURCE_DIR) + "/models";
}

}  // namespace

// ---- quality gate ----

TEST(QualityGate, NormalTexturedFramePasses) {
    QualityGate g{QualityConfig{}};
    auto r = g.check(textured(640, 480, 120), 0);
    EXPECT_TRUE(r.ok) << r.reason << " b=" << r.brightness << " s=" << r.sharpness;
}

TEST(QualityGate, DarkFrameFails) {
    QualityGate g{QualityConfig{}};
    auto r = g.check(textured(640, 480, 10), 0);
    EXPECT_FALSE(r.ok);
    EXPECT_EQ(r.reason, "too dark");
}

TEST(QualityGate, OverexposedFrameFails) {
    QualityGate g{QualityConfig{}};
    cv::Mat white(480, 640, CV_8UC3, cv::Scalar(250, 250, 250));
    EXPECT_EQ(g.check(white, 0).reason, "too bright");
}

TEST(QualityGate, BlurryFrameFails) {
    QualityGate g{QualityConfig{}};
    cv::Mat img = textured(640, 480, 120), blurred;
    cv::GaussianBlur(img, blurred, {0, 0}, 12);
    auto r = g.check(blurred, 0);
    EXPECT_EQ(r.reason, "blurry") << "sharpness " << r.sharpness;
}

TEST(QualityGate, FrozenCameraFailsAfterThreshold) {
    QualityConfig cfg;
    cfg.max_frozen_ms = 1000;
    QualityGate g{cfg};
    cv::Mat img = textured(640, 480, 120);
    EXPECT_TRUE(g.check(img, 0).ok);
    EXPECT_TRUE(g.check(img, 999).ok);
    EXPECT_EQ(g.check(img, 1000).reason, "frozen");
    EXPECT_TRUE(g.check(textured(640, 480, 140), 1100).ok);  // changes again: recovers
}

TEST(QualityGate, ResolutionIndependent) {
    QualityGate a{QualityConfig{}}, b{QualityConfig{}};
    cv::Mat small = textured(640, 480, 120), big;
    cv::resize(small, big, {1280, 960}, 0, 0, cv::INTER_NEAREST);
    EXPECT_NEAR(a.check(small, 0).brightness, b.check(big, 0).brightness, 1.0f);
}

TEST(QualityGate, EmptyFrameFails) {
    QualityGate g{QualityConfig{}};
    EXPECT_EQ(g.check(cv::Mat{}, 0).reason, "empty");
}

// ---- frame source ----

TEST(FrameSource, ParsesDefaultGateway) {
    const std::string route =
        "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\n"
        "eth0\t0000FEA9\t00000000\t0001\t0\t0\t0\t0000FFFF\n"
        "eth0\t00000000\t01001EAC\t0003\t0\t0\t0\t00000000\n";
    auto gw = parse_default_gateway(route);
    ASSERT_TRUE(gw.has_value());
    EXPECT_EQ(*gw, "172.30.0.1");
    EXPECT_FALSE(parse_default_gateway("Iface\tDestination\tGateway\n").has_value());
}

TEST(FrameSource, NonBridgeSourcesPassThrough) {
    EXPECT_EQ(resolve_source("0"), "0");
    EXPECT_EQ(resolve_source("clip.mp4"), "clip.mp4");
    EXPECT_EQ(resolve_source("rtsp://cam/1"), "rtsp://cam/1");
}

TEST(FrameSource, MissingFileThrows) {
    EXPECT_THROW(open_source("/definitely/not/a/video.mp4"), std::runtime_error);
}

TEST(FrameSource, VideoFileGivesMediaTimestamps) {
    const fs::path path = fs::temp_directory_path() / "bcv_test_clip.avi";
    {
        cv::VideoWriter w(path.string(), cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 20.0,
                          {160, 120});
        if (!w.isOpened()) GTEST_SKIP() << "no MJPG writer in this OpenCV build";
        for (int i = 0; i < 10; ++i) w.write(textured(160, 120, 60 + i * 10));
    }
    auto src = open_source(path.string());
    EXPECT_FALSE(src->live());
    int n = 0;
    std::int64_t last = -1;
    while (auto f = src->read()) {
        EXPECT_EQ(f->ts_ms, n * 50);
        EXPECT_GT(f->ts_ms, last);
        last = f->ts_ms;
        ++n;
    }
    EXPECT_EQ(n, 10);
    fs::remove(path);
}

// ---- model contract (real weights) ----

class ModelContract : public ::testing::Test {
protected:
    void SetUp() override {
        det_ = models_dir() + "/yolox-tiny-humanart-416.onnx";
        pose_ = models_dir() + "/rtmw-l-m-256x192.onnx";
        if (!fs::exists(det_) || !fs::exists(pose_)) {
            GTEST_SKIP() << "weights not found in " << models_dir()
                         << " (run scripts/fetch_models.sh)";
        }
    }
    std::string det_, pose_;
};

TEST_F(ModelContract, DetectorTensorsMatchManifest) {
    OnnxPersonDetector d{det_};
    ASSERT_EQ(d.inputs().size(), 1u);
    EXPECT_EQ(d.inputs()[0].name, "input");
    EXPECT_EQ(d.inputs()[0].shape.size(), 4u);
    ASSERT_EQ(d.outputs().size(), 2u);
    EXPECT_EQ(d.outputs()[0].name, "dets");
    EXPECT_EQ(d.outputs()[1].name, "labels");
}

TEST_F(ModelContract, PoseTensorsMatchManifest) {
    OnnxPoseEstimator p{pose_};
    ASSERT_EQ(p.inputs().size(), 1u);
    EXPECT_EQ(p.inputs()[0].name, "input");
    EXPECT_EQ(p.input_height(), 256);
    EXPECT_EQ(p.input_width(), 192);
    ASSERT_EQ(p.outputs().size(), 2u);
    EXPECT_EQ(p.outputs()[0].name, "simcc_x");
    // Keypoint dimension is symbolic in this export (-1); estimate() checks it is 133.
    EXPECT_TRUE(p.outputs()[0].shape[1] == 133 || p.outputs()[0].shape[1] == -1);
    EXPECT_EQ(p.outputs()[0].shape[2], 384);
    EXPECT_EQ(p.outputs()[1].name, "simcc_y");
    EXPECT_EQ(p.outputs()[1].shape[2], 512);
}

TEST_F(ModelContract, BlankImageHasNoPeople) {
    WholebodyEstimator e{det_, pose_, PerceptionConfig{}};
    cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(90, 90, 90));
    EXPECT_TRUE(e.infer(blank, 0).empty());
}

TEST_F(ModelContract, FindsThePersonInTheSampleImage) {
    const std::string sample = models_dir() + "/rtmw-sample.jpg";
    if (!fs::exists(sample)) GTEST_SKIP() << "sample image missing";
    cv::Mat img = cv::imread(sample);
    ASSERT_FALSE(img.empty());
    WholebodyEstimator e{det_, pose_, PerceptionConfig{}};
    auto people = e.infer(img, 0);
    ASSERT_GE(people.size(), 1u);
    const auto& p = people.front();
    int confident = 0;
    for (std::size_t i = 0; i < wb::kBodyCount; ++i) {
        const auto& k = p.kp[i];
        if (k.score >= 0.3f) ++confident;
        EXPECT_GE(k.x, -0.25f * img.cols);
        EXPECT_LE(k.x, 1.25f * img.cols);
    }
    EXPECT_GE(confident, 5) << "too few confident body keypoints";
    // Anatomy sanity: shoulders below the nose when visible and upright.
    if (p.kp[wb::kNose].score > 0.3f && p.kp[wb::kLeftShoulder].score > 0.3f) {
        EXPECT_LT(p.kp[wb::kNose].y, p.kp[wb::kLeftShoulder].y);
    }
}

TEST_F(ModelContract, TrackingFramesReuseThePreviousPose) {
    const std::string sample = models_dir() + "/rtmw-sample.jpg";
    if (!fs::exists(sample)) GTEST_SKIP() << "sample image missing";
    cv::Mat img = cv::imread(sample);
    PerceptionConfig cfg;
    cfg.detect_every_n_frames = 3;
    WholebodyEstimator e{det_, pose_, cfg};
    auto first = e.infer(img, 0);    // detector frame
    auto second = e.infer(img, 33);  // tracking frame: crop from the previous keypoints
    ASSERT_EQ(first.size(), 1u);
    ASSERT_EQ(second.size(), 1u);
    EXPECT_EQ(e.detector_runs(), 1);
    // Same image, so the pose from the keypoint-derived crop should agree closely.
    for (std::size_t i : {wb::kNose, wb::kLeftShoulder, wb::kRightShoulder}) {
        if (first[0].kp[i].score < 0.3f) continue;
        EXPECT_NEAR(first[0].kp[i].x, second[0].kp[i].x, 0.05f * img.cols) << i;
        EXPECT_NEAR(first[0].kp[i].y, second[0].kp[i].y, 0.05f * img.rows) << i;
    }
    e.infer(img, 66);
    e.infer(img, 99);  // frame 3: detector again
    EXPECT_EQ(e.detector_runs(), 2);
}

TEST_F(ModelContract, LosingThePersonForcesDetection) {
    PerceptionConfig cfg;
    cfg.detect_every_n_frames = 100;
    WholebodyEstimator e{det_, pose_, cfg};
    cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(90, 90, 90));
    e.infer(blank, 0);
    e.infer(blank, 33);  // nobody to track: must detect again
    EXPECT_EQ(e.detector_runs(), 2);
}

TEST_F(ModelContract, CorruptModelIsRejected) {
    const fs::path bad = fs::temp_directory_path() / "bcv_bad.onnx";
    std::ofstream(bad) << "not a model";
    EXPECT_THROW(OnnxPoseEstimator{bad.string()}, ModelError);
    fs::remove(bad);
}
