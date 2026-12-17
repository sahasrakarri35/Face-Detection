#include <bcv/perception/crop.hpp>
#include <bcv/perception/detection.hpp>
#include <bcv/perception/simcc.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace bcv;

// ---- crop ----

TEST(Crop, PadsAndKeepsCentre) {
    // 100x200 box, input 192x256 (aspect 0.75). Padded: 125x250. 125 < 250*0.75, so width grows.
    auto t = make_crop(Box{100, 100, 200, 300}, 192, 256);
    EXPECT_FLOAT_EQ(t.cx, 150);
    EXPECT_FLOAT_EQ(t.cy, 200);
    EXPECT_FLOAT_EQ(t.sh, 250);
    EXPECT_FLOAT_EQ(t.sw, 187.5f);
    EXPECT_EQ(t.in_w, 192);
    EXPECT_EQ(t.in_h, 256);
}

TEST(Crop, WideBoxGrowsHeight) {
    auto t = make_crop(Box{0, 0, 300, 100}, 192, 256, 1.0f);
    EXPECT_FLOAT_EQ(t.sw, 300);
    EXPECT_FLOAT_EQ(t.sh, 400);
}

TEST(Crop, AffineMapsCropCornersToInputCorners) {
    auto t = make_crop(Box{100, 100, 200, 300}, 192, 256);
    auto m = crop_affine(t);
    auto apply = [&](float x, float y) {
        return std::pair{m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]};
    };
    auto [x0, y0] = apply(t.cx - t.sw / 2, t.cy - t.sh / 2);
    auto [x1, y1] = apply(t.cx + t.sw / 2, t.cy + t.sh / 2);
    EXPECT_NEAR(x0, 0, 1e-3);
    EXPECT_NEAR(y0, 0, 1e-3);
    EXPECT_NEAR(x1, 192, 1e-3);
    EXPECT_NEAR(y1, 256, 1e-3);
}

TEST(Crop, InputToSourceInvertsAffine) {
    auto t = make_crop(Box{37, 51, 210, 333}, 192, 256);
    auto m = crop_affine(t);
    const float sx = 120.5f, sy = 222.25f;
    Keypoint in{m[0] * sx + m[1] * sy + m[2], m[3] * sx + m[4] * sy + m[5], 0.7f};
    Keypoint back = input_to_source(in, t);
    EXPECT_NEAR(back.x, sx, 1e-3);
    EXPECT_NEAR(back.y, sy, 1e-3);
    EXPECT_FLOAT_EQ(back.score, 0.7f);
}

// ---- simcc ----

TEST(Simcc, ArgmaxDividedBySplitRatio) {
    // 2 keypoints, 8 x-bins, 6 y-bins.
    std::vector<float> x(16, 0.0f), y(12, 0.0f);
    x[5] = 0.9f;      // kp0 x bin 5
    y[2] = 0.8f;      // kp0 y bin 2
    x[8 + 1] = 0.3f;  // kp1 x bin 1
    y[6 + 4] = 0.6f;  // kp1 y bin 4
    auto kp = decode_simcc(x, y, 2, 8, 6, 2.0f);
    ASSERT_EQ(kp.size(), 2u);
    EXPECT_FLOAT_EQ(kp[0].x, 2.5f);
    EXPECT_FLOAT_EQ(kp[0].y, 1.0f);
    EXPECT_FLOAT_EQ(kp[0].score, 0.8f);  // min of the maxima
    EXPECT_FLOAT_EQ(kp[1].x, 0.5f);
    EXPECT_FLOAT_EQ(kp[1].y, 2.0f);
    EXPECT_FLOAT_EQ(kp[1].score, 0.3f);
}

TEST(Simcc, NegativeMaximaGiveZeroScore) {
    std::vector<float> x(4, -1.0f), y(4, -2.0f);
    auto kp = decode_simcc(x, y, 1, 4, 4, 2.0f);
    ASSERT_EQ(kp.size(), 1u);
    EXPECT_FLOAT_EQ(kp[0].score, 0.0f);
}

TEST(Simcc, ShapeMismatchThrows) {
    std::vector<float> x(10), y(12);
    EXPECT_THROW(decode_simcc(x, y, 2, 6, 6, 2.0f), std::invalid_argument);
    EXPECT_THROW(decode_simcc(x, y, 0, 5, 6, 2.0f), std::invalid_argument);
}

// ---- detection ----

TEST(Letterbox, RatioFitsLongSide) {
    auto lb = make_letterbox(640, 480, 416, 416);
    EXPECT_FLOAT_EQ(lb.ratio, 0.65f);
    EXPECT_EQ(lb.in_w, 416);
}

TEST(Nms, SuppressesOverlapsKeepsDistinctAndOtherClasses) {
    std::vector<Detection> d{{{0, 0, 10, 10}, 0.9f, 0},
                             {{1, 1, 11, 11}, 0.8f, 0},
                             {{50, 50, 60, 60}, 0.7f, 0},
                             {{1, 1, 11, 11}, 0.6f, 1}};
    auto out = nms(d, 0.45f);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_FLOAT_EQ(out[0].score, 0.9f);
    EXPECT_FLOAT_EQ(out[1].score, 0.7f);
    EXPECT_EQ(out[2].cls, 1);
}

namespace {
// Raw YOLOX output for a 64x64 input: grids 8x8 (s8), 4x4 (s16), 2x2 (s32) = 84 rows.
std::vector<float> raw_output(int classes) {
    return std::vector<float>(static_cast<std::size_t>(84 * (5 + classes)), 0.0f);
}
}  // namespace

TEST(YoloxRaw, DecodesGridCellThroughLetterbox) {
    const int classes = 2, row = 7;
    auto out = raw_output(classes);
    // Stride-16 grid starts at row 64; cell (gx=1, gy=2) is row 64 + 2*4 + 1 = 73.
    float* r = &out[73 * row];
    r[0] = 0.5f;            // cx = (0.5 + 1) * 16 = 24
    r[1] = 0.25f;           // cy = (0.25 + 2) * 16 = 36
    r[2] = std::log(2.0f);  // w = 2 * 16 = 32
    r[3] = 0.0f;            // h = 16
    r[4] = 0.9f;            // objectness
    r[5] = 0.8f;            // class 0
    r[6] = 0.1f;
    Letterbox lb{0.5f, 64, 64};  // source is twice the input size
    auto d = decode_yolox_raw(out, 84, row, lb, 0.5f, 0);
    ASSERT_EQ(d.size(), 1u);
    EXPECT_NEAR(d[0].score, 0.72f, 1e-6);
    EXPECT_EQ(d[0].cls, 0);
    EXPECT_NEAR(d[0].box.x0, (24 - 16) / 0.5f, 1e-4);
    EXPECT_NEAR(d[0].box.y0, (36 - 8) / 0.5f, 1e-4);
    EXPECT_NEAR(d[0].box.x1, (24 + 16) / 0.5f, 1e-4);
    EXPECT_NEAR(d[0].box.y1, (36 + 8) / 0.5f, 1e-4);
}

TEST(YoloxRaw, ClassFilterAndThreshold) {
    const int row = 7;
    auto out = raw_output(2);
    out[0 * row + 4] = 0.9f;
    out[0 * row + 6] = 0.9f;  // class 1 only
    Letterbox lb{1.0f, 64, 64};
    EXPECT_TRUE(decode_yolox_raw(out, 84, row, lb, 0.5f, 0).empty());
    EXPECT_EQ(decode_yolox_raw(out, 84, row, lb, 0.5f, -1).size(), 1u);
    EXPECT_TRUE(decode_yolox_raw(out, 84, row, lb, 0.95f, -1).empty());
}

TEST(YoloxRaw, WrongRowCountThrows) {
    std::vector<float> out(83 * 6);
    EXPECT_THROW(decode_yolox_raw(out, 83, 6, Letterbox{1.0f, 64, 64}, 0.5f, -1),
                 std::invalid_argument);
}

TEST(YoloxNms, MapsBoxesAndFiltersScore) {
    std::vector<float> out{10, 20, 30, 40, 0.9f, 1, 2, 3, 4, 0.1f};
    auto d = decode_yolox_nms(out, 2, Letterbox{0.5f, 64, 64}, 0.3f);
    ASSERT_EQ(d.size(), 1u);
    EXPECT_FLOAT_EQ(d[0].box.x0, 20);
    EXPECT_FLOAT_EQ(d[0].box.y1, 80);
    EXPECT_FLOAT_EQ(d[0].score, 0.9f);
}
