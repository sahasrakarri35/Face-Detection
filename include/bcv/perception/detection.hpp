#pragma once

#include <bcv/tracking/tracker.hpp>

#include <span>
#include <vector>

namespace bcv {

struct Detection {
    Box box;  // source pixels
    float score = 0.0f;
    int cls = 0;
};

// Letterbox used by YOLOX: scale by min(in_w / w, in_h / h), image placed at the top-left,
// padding filled with 114.
struct Letterbox {
    float ratio = 1.0f;
    int in_w = 0, in_h = 0;
};
Letterbox make_letterbox(int src_w, int src_h, int in_w, int in_h);

// Greedy non-maximum suppression, highest score first, per class.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold);

// Decodes a raw YOLOX head: rows of [cx, cy, log w, log h, objectness, class scores...] over
// the stride 8 / 16 / 32 grids of an in_w x in_h input. Boxes are mapped back through the
// letterbox. Keeps rows with objectness * class score >= score_threshold; if class_filter >= 0
// only that class. Throws std::invalid_argument if the row count does not match the grids.
std::vector<Detection> decode_yolox_raw(std::span<const float> out, int rows, int row_len,
                                        const Letterbox& lb, float score_threshold,
                                        int class_filter);

// Decodes a YOLOX export with NMS built in: rows of [x0, y0, x1, y1, score] in input pixels.
std::vector<Detection> decode_yolox_nms(std::span<const float> out, int rows,
                                        const Letterbox& lb, float score_threshold);

}  // namespace bcv
