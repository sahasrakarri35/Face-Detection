#include <bcv/vision/frame_source.hpp>

#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace bcv {

std::optional<std::string> parse_default_gateway(const std::string& text) {
    std::istringstream in(text);
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string iface, dest, gw;
        if (!(row >> iface >> dest >> gw)) continue;
        if (dest != "00000000" || gw.size() != 8) continue;
        unsigned long v = 0;
        try {
            v = std::stoul(gw, nullptr, 16);
        } catch (const std::exception&) {
            continue;
        }
        if (v == 0) continue;
        // Little-endian hex: 0100A8C0 -> 192.168.0.1
        char buf[16];
        std::snprintf(buf, sizeof buf, "%lu.%lu.%lu.%lu", v & 0xff, (v >> 8) & 0xff,
                      (v >> 16) & 0xff, (v >> 24) & 0xff);
        return std::string(buf);
    }
    return std::nullopt;
}

std::string resolve_source(const std::string& uri) {
    if (uri != "bridge" && uri.rfind("bridge:", 0) != 0) return uri;
    const std::string port = uri == "bridge" ? "8090" : uri.substr(7);
    std::ifstream f("/proc/net/route");
    std::stringstream ss;
    ss << f.rdbuf();
    const auto gw = parse_default_gateway(ss.str());
    if (!gw) throw std::runtime_error("bridge: no default gateway found in /proc/net/route");
    return "http://" + *gw + ":" + port + "/stream.mjpg";
}

namespace {

bool is_camera_index(const std::string& s) {
    return !s.empty() && s.size() <= 3 && s.find_first_not_of("0123456789") == std::string::npos;
}

class OpenCvSource : public IFrameSource {
public:
    OpenCvSource(const std::string& uri) : live_(true) {
        if (is_camera_index(uri)) {
            cap_.open(std::stoi(uri));
        } else {
            live_ = uri.find("://") != std::string::npos;
            cap_.open(uri, cv::CAP_FFMPEG);
            if (!cap_.isOpened()) cap_.open(uri);
        }
        if (!cap_.isOpened()) throw std::runtime_error("cannot open video source '" + uri + "'");
        fps_ = cap_.get(cv::CAP_PROP_FPS);
        if (!(fps_ > 1.0 && fps_ < 1000.0)) fps_ = 30.0;
        start_ = std::chrono::steady_clock::now();
    }

    std::optional<Frame> read() override {
        Frame f;
        if (!cap_.read(f.bgr) || f.bgr.empty()) return std::nullopt;
        f.seq = seq_++;
        if (live_) {
            f.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - start_)
                          .count();
        } else {
            // Media time from the frame index: monotonic and independent of decode speed.
            f.ts_ms = static_cast<std::int64_t>(static_cast<double>(f.seq) * 1000.0 / fps_);
        }
        return f;
    }

    bool live() const override { return live_; }

private:
    cv::VideoCapture cap_;
    bool live_;
    double fps_ = 30.0;
    std::uint64_t seq_ = 0;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace

std::unique_ptr<IFrameSource> open_source(const std::string& uri) {
    return std::make_unique<OpenCvSource>(resolve_source(uri));
}

}  // namespace bcv
