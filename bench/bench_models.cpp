// Times each perception stage on one image: quality gate, detector, pose.
//   bench_models <models dir> <image> [iterations] [threads]
#include <bcv/vision/onnx_models.hpp>
#include <bcv/vision/quality_gate.hpp>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <vector>

namespace {
void time_it(const char* name, int n, const std::function<void()>& f) {
    f();  // warm-up
    std::vector<double> ms;
    for (int i = 0; i < n; ++i) {
        const auto t = std::chrono::steady_clock::now();
        f();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t)
                         .count());
    }
    std::sort(ms.begin(), ms.end());
    std::cout << name << ": median " << ms[ms.size() / 2] << " ms, p95 "
              << ms[static_cast<std::size_t>(0.95 * static_cast<double>(ms.size() - 1))] << " ms\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: bench_models <models dir> <image> [iterations] [threads]\n";
        return 2;
    }
    const std::string dir = argv[1];
    const int n = argc > 3 ? std::atoi(argv[3]) : 20;
    bcv::OnnxOptions opt;
    opt.intra_op_threads = argc > 4 ? std::atoi(argv[4]) : 0;
    cv::Mat img = cv::imread(argv[2]);
    if (img.empty()) return 1;
    cv::resize(img, img, {640, 480});

    bcv::QualityGate gate{bcv::QualityConfig{}};
    const auto q = gate.check(img, 0);
    std::cout << "quality: ok=" << q.ok << " reason='" << q.reason << "' brightness "
              << q.brightness << " sharpness " << q.sharpness << "\n";
    std::int64_t ts = 0;
    time_it("quality gate", n, [&] { gate.check(img, ts += 33); });

    bcv::OnnxPersonDetector det{dir + "/yolox-tiny-humanart-416.onnx", 416, opt};
    std::vector<bcv::Detection> d;
    time_it("detector", n, [&] { d = det.detect(img, 0.5f, 0.45f); });
    std::cout << "  people: " << d.size() << "\n";
    if (d.empty()) return 0;

    bcv::OnnxPoseEstimator pose{dir + "/rtmw-l-m-256x192.onnx", opt};
    time_it("pose (1 person)", n, [&] { pose.estimate(img, d[0].box, 1.25f); });
    return 0;
}
