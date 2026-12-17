#include <bcv/perception/detection.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bcv {

Letterbox make_letterbox(int src_w, int src_h, int in_w, int in_h) {
    Letterbox lb;
    lb.in_w = in_w;
    lb.in_h = in_h;
    lb.ratio = std::min(static_cast<float>(in_w) / static_cast<float>(src_w),
                        static_cast<float>(in_h) / static_cast<float>(src_h));
    return lb;
}

std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold) {
    std::stable_sort(dets.begin(), dets.end(),
                     [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> keep;
    for (const auto& d : dets) {
        const bool suppressed = std::any_of(keep.begin(), keep.end(), [&](const Detection& k) {
            return k.cls == d.cls && iou(k.box, d.box) > iou_threshold;
        });
        if (!suppressed) keep.push_back(d);
    }
    return keep;
}

namespace {
Box unletterbox(float x0, float y0, float x1, float y1, const Letterbox& lb) {
    return {x0 / lb.ratio, y0 / lb.ratio, x1 / lb.ratio, y1 / lb.ratio};
}
}  // namespace

std::vector<Detection> decode_yolox_raw(std::span<const float> out, int rows, int row_len,
                                        const Letterbox& lb, float score_threshold,
                                        int class_filter) {
    const int strides[] = {8, 16, 32};
    int expected = 0;
    for (int s : strides) expected += (lb.in_w / s) * (lb.in_h / s);
    if (row_len < 6 || rows != expected ||
        out.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_len)) {
        throw std::invalid_argument("decode_yolox_raw: output size does not match the grids");
    }
    std::vector<Detection> dets;
    int r = 0;
    for (int s : strides) {
        const int gw = lb.in_w / s, gh = lb.in_h / s;
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx, ++r) {
                const float* p = out.data() + static_cast<std::size_t>(r) * row_len;
                int best = -1;
                float best_score = 0.0f;
                for (int c = 0; c < row_len - 5; ++c) {
                    if (class_filter >= 0 && c != class_filter) continue;
                    const float sc = p[4] * p[5 + c];
                    if (sc > best_score) {
                        best_score = sc;
                        best = c;
                    }
                }
                if (best < 0 || best_score < score_threshold) continue;
                const float cx = (p[0] + static_cast<float>(gx)) * static_cast<float>(s);
                const float cy = (p[1] + static_cast<float>(gy)) * static_cast<float>(s);
                const float w = std::exp(p[2]) * static_cast<float>(s);
                const float h = std::exp(p[3]) * static_cast<float>(s);
                dets.push_back(
                    {unletterbox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, lb), best_score,
                     best});
            }
        }
    }
    return dets;
}

std::vector<Detection> decode_yolox_nms(std::span<const float> out, int rows, const Letterbox& lb,
                                        float score_threshold) {
    if (rows < 0 || out.size() != static_cast<std::size_t>(rows) * 5u) {
        throw std::invalid_argument("decode_yolox_nms: expected rows x 5 values");
    }
    std::vector<Detection> dets;
    for (int r = 0; r < rows; ++r) {
        const float* p = out.data() + static_cast<std::size_t>(r) * 5;
        if (p[4] < score_threshold) continue;
        dets.push_back({unletterbox(p[0], p[1], p[2], p[3], lb), p[4], 0});
    }
    return dets;
}

}  // namespace bcv
