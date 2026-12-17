#include <bcv/perception/crop.hpp>
#include <bcv/perception/simcc.hpp>
#include <bcv/vision/onnx_models.hpp>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>

namespace bcv {

namespace {

Ort::Env& env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "bcv");
    return e;
}

struct Session {
    Session(const std::string& path, const OnnxOptions& opt) {
        Ort::SessionOptions so;
        if (opt.intra_op_threads > 0) so.SetIntraOpNumThreads(opt.intra_op_threads);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        try {
            session = std::make_unique<Ort::Session>(env(), path.c_str(), so);
        } catch (const Ort::Exception& e) {
            throw ModelError("cannot load model '" + path + "': " + e.what());
        }
        Ort::AllocatorWithDefaultOptions alloc;
        for (std::size_t i = 0; i < session->GetInputCount(); ++i) {
            inputs.push_back({session->GetInputNameAllocated(i, alloc).get(),
                              session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()});
        }
        for (std::size_t i = 0; i < session->GetOutputCount(); ++i) {
            outputs.push_back(
                {session->GetOutputNameAllocated(i, alloc).get(),
                 session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()});
        }
    }

    const TensorInfo& output(const std::string& name, const std::string& model) const {
        for (const auto& o : outputs) {
            if (o.name == name) return o;
        }
        throw ModelError(model + ": missing output '" + name + "'");
    }

    std::vector<Ort::Value> run(std::vector<float>& data, const std::array<std::int64_t, 4>& shape,
                                const std::vector<const char*>& out_names) const {
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(), shape.data(),
                                                        shape.size());
        const char* in_name = inputs[0].name.c_str();
        return session->Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, out_names.data(),
                            out_names.size());
    }

    std::unique_ptr<Ort::Session> session;
    std::vector<TensorInfo> inputs, outputs;
};

// HWC uint8 (3 channels) -> CHW float, optionally (x - mean) / std.
void to_chw(const cv::Mat& img, std::vector<float>& out, const float* mean, const float* stdv) {
    const int h = img.rows, w = img.cols;
    out.resize(static_cast<std::size_t>(3 * h * w));
    for (int y = 0; y < h; ++y) {
        const auto* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = row[x][c];
                if (mean != nullptr) v = (v - mean[c]) / stdv[c];
                out[static_cast<std::size_t>((c * h + y) * w + x)] = v;
            }
        }
    }
}

}  // namespace

// ---------------- detector ----------------

struct OnnxPersonDetector::Impl {
    Impl(const std::string& path, int size, const OnnxOptions& opt) : s(path, opt), size(size) {
        if (s.inputs.size() != 1 || s.inputs[0].shape.size() != 4) {
            throw ModelError("detector: expected one 4-D input");
        }
        if (s.output("dets", "detector").shape.size() != 3) {
            throw ModelError("detector: 'dets' must be [1, N, 5]");
        }
        s.output("labels", "detector");
    }
    Session s;
    int size;
};

OnnxPersonDetector::OnnxPersonDetector(const std::string& path, int input_size, OnnxOptions opt)
    : impl_(std::make_unique<Impl>(path, input_size, opt)) {}
OnnxPersonDetector::~OnnxPersonDetector() = default;
const std::vector<TensorInfo>& OnnxPersonDetector::inputs() const { return impl_->s.inputs; }
const std::vector<TensorInfo>& OnnxPersonDetector::outputs() const { return impl_->s.outputs; }

std::vector<Detection> OnnxPersonDetector::detect(const cv::Mat& bgr, float score_threshold,
                                                  float nms_iou) const {
    const int n = impl_->size;
    const Letterbox lb = make_letterbox(bgr.cols, bgr.rows, n, n);
    cv::Mat resized;
    cv::resize(
        bgr, resized,
        cv::Size(static_cast<int>(bgr.cols * lb.ratio), static_cast<int>(bgr.rows * lb.ratio)), 0,
        0, cv::INTER_LINEAR);
    cv::Mat padded(n, n, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(0, 0, std::min(resized.cols, n), std::min(resized.rows, n))));

    std::vector<float> data;
    to_chw(padded, data, nullptr, nullptr);
    const std::vector<const char*> names{"dets", "labels"};
    auto out = impl_->s.run(data, {1, 3, n, n}, names);

    const auto shape = out[0].GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[2] != 5) throw ModelError("detector: unexpected 'dets' shape");
    const int rows = static_cast<int>(shape[1]);
    const float* dets = out[0].GetTensorData<float>();
    const auto* labels = out[1].GetTensorData<std::int64_t>();

    std::vector<float> person;
    for (int r = 0; r < rows; ++r) {
        if (labels[r] != 0) continue;  // class 0 = person
        person.insert(person.end(), dets + r * 5, dets + r * 5 + 5);
    }
    auto found = decode_yolox_nms(person, static_cast<int>(person.size() / 5), lb, score_threshold);
    for (auto& d : found) {  // clip to the image
        d.box.x0 = std::clamp(d.box.x0, 0.0f, static_cast<float>(bgr.cols));
        d.box.x1 = std::clamp(d.box.x1, 0.0f, static_cast<float>(bgr.cols));
        d.box.y0 = std::clamp(d.box.y0, 0.0f, static_cast<float>(bgr.rows));
        d.box.y1 = std::clamp(d.box.y1, 0.0f, static_cast<float>(bgr.rows));
    }
    return nms(std::move(found), nms_iou);
}

// ---------------- pose ----------------

struct OnnxPoseEstimator::Impl {
    Impl(const std::string& path, const OnnxOptions& opt) : s(path, opt) {
        if (s.inputs.size() != 1 || s.inputs[0].shape.size() != 4) {
            throw ModelError("pose: expected one 4-D input");
        }
        h = static_cast<int>(s.inputs[0].shape[2]);
        w = static_cast<int>(s.inputs[0].shape[3]);
        if (h <= 0 || w <= 0) throw ModelError("pose: input height/width must be fixed");
        const auto& sx = s.output("simcc_x", "pose").shape;
        const auto& sy = s.output("simcc_y", "pose").shape;
        // The keypoint dimension may be symbolic in the export (reported as -1); it is checked
        // against 133 on every real output in estimate(). The bin counts must be fixed.
        const auto k_ok = [](std::int64_t d) {
            return d == -1 || d == static_cast<std::int64_t>(kNumKeypoints);
        };
        if (sx.size() != 3 || sy.size() != 3 || !k_ok(sx[1]) || !k_ok(sy[1]) || sx[2] <= 0 ||
            sy[2] <= 0) {
            throw ModelError("pose: simcc outputs must be [N, 133, bins] with fixed bins");
        }
        wx = static_cast<int>(sx[2]);
        wy = static_cast<int>(sy[2]);
        ratio = static_cast<float>(wx) / static_cast<float>(w);
        if (wy != static_cast<int>(static_cast<float>(h) * ratio)) {
            throw ModelError("pose: simcc_x and simcc_y imply different split ratios");
        }
    }
    Session s;
    int h = 0, w = 0, wx = 0, wy = 0;
    float ratio = 2.0f;
};

OnnxPoseEstimator::OnnxPoseEstimator(const std::string& path, OnnxOptions opt)
    : impl_(std::make_unique<Impl>(path, opt)) {}
OnnxPoseEstimator::~OnnxPoseEstimator() = default;
int OnnxPoseEstimator::input_width() const { return impl_->w; }
int OnnxPoseEstimator::input_height() const { return impl_->h; }
const std::vector<TensorInfo>& OnnxPoseEstimator::inputs() const { return impl_->s.inputs; }
const std::vector<TensorInfo>& OnnxPoseEstimator::outputs() const { return impl_->s.outputs; }

PoseFrame OnnxPoseEstimator::estimate(const cv::Mat& bgr, const Box& box, float padding) const {
    const auto& m = *impl_;
    const CropTransform t = make_crop(box, m.w, m.h, padding);
    const auto a = crop_affine(t);
    const cv::Mat affine = (cv::Mat_<float>(2, 3) << a[0], a[1], a[2], a[3], a[4], a[5]);
    cv::Mat crop, rgb;
    cv::warpAffine(bgr, crop, affine, cv::Size(m.w, m.h), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0, 0, 0));
    cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);

    static constexpr float kMean[3] = {123.675f, 116.28f, 103.53f};
    static constexpr float kStd[3] = {58.395f, 57.12f, 57.375f};
    std::vector<float> data;
    to_chw(rgb, data, kMean, kStd);
    const std::vector<const char*> names{"simcc_x", "simcc_y"};
    auto out = m.s.run(data, {1, 3, m.h, m.w}, names);

    for (const auto& o : out) {
        const auto shape = o.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 3 || shape[0] != 1 ||
            shape[1] != static_cast<std::int64_t>(kNumKeypoints)) {
            throw ModelError("pose: model returned an output that is not [1, 133, bins]");
        }
    }
    const std::size_t nx = kNumKeypoints * static_cast<std::size_t>(m.wx);
    const std::size_t ny = kNumKeypoints * static_cast<std::size_t>(m.wy);
    const auto kps =
        decode_simcc({out[0].GetTensorData<float>(), nx}, {out[1].GetTensorData<float>(), ny},
                     static_cast<int>(kNumKeypoints), m.wx, m.wy, m.ratio);
    PoseFrame p;
    for (std::size_t i = 0; i < kNumKeypoints; ++i) p.kp[i] = input_to_source(kps[i], t);
    return p;
}

// ---------------- combined ----------------

WholebodyEstimator::WholebodyEstimator(const std::string& detector_path,
                                       const std::string& pose_path, const PerceptionConfig& cfg,
                                       OnnxOptions opt)
    : cfg_(cfg), detector_(detector_path, 416, opt), pose_(pose_path, opt) {}

namespace {
constexpr float kTrackScore = 0.3f;
constexpr int kMinTrackPoints = 5;  // confident body keypoints needed to keep tracking

// Box around a pose's confident body keypoints, for cropping the next frame.
std::optional<Box> tracking_box(const PoseFrame& p) {
    PoseFrame body{};
    int n = 0;
    for (std::size_t i = 0; i < wb::kBodyCount; ++i) {
        body.kp[i] = p.kp[i];
        n += p.kp[i].score >= kTrackScore ? 1 : 0;
    }
    if (n < kMinTrackPoints) return std::nullopt;
    return keypoint_box(body, kTrackScore);
}
}  // namespace

std::vector<Box> WholebodyEstimator::person_boxes(const cv::Mat& bgr) {
    const bool due = frames_since_detect_ >= cfg_.detect_every_n_frames - 1;
    std::vector<Box> boxes;
    if (!due && !previous_.empty()) {
        for (const auto& p : previous_) {
            const auto b = tracking_box(p);
            if (!b) {  // lost confidence: fall back to the detector
                boxes.clear();
                break;
            }
            boxes.push_back(*b);
        }
        if (!boxes.empty()) {
            ++frames_since_detect_;
            return boxes;
        }
    }
    auto dets = detector_.detect(bgr, cfg_.detector_score, cfg_.detector_nms_iou);
    ++detector_runs_;
    frames_since_detect_ = 0;
    // Most prominent first: the monitored person is usually the largest one in view.
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.box.area() * a.score > b.box.area() * b.score;
    });
    for (const auto& d : dets) {
        if (static_cast<int>(boxes.size()) >= cfg_.max_people) break;
        if (d.box.area() > 1.0f) boxes.push_back(d.box);
    }
    return boxes;
}

std::vector<PoseFrame> WholebodyEstimator::infer(const cv::Mat& bgr, std::int64_t ts_ms) {
    std::vector<PoseFrame> people;
    for (const auto& box : person_boxes(bgr)) {
        PoseFrame p = pose_.estimate(bgr, box, cfg_.crop_padding);
        p.ts_ms = ts_ms;
        people.push_back(p);
    }
    previous_ = people;
    return people;
}

}  // namespace bcv
