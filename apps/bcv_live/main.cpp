// Live behavior monitoring: camera / video / stream -> quality gate -> detector + RTMW pose ->
// tracking, features, temporal scores, FSM -> overlay window + JSONL events.
//
//   bcv_live --source bridge --models models [--config config/default.yaml]
//            [--events events.jsonl] [--no-window] [--max-seconds N] [--threads N]
//
// --source: "bridge" (scripts/webcam_bridge.py on the Windows host, for WSL2), a camera index,
// a video file, or an http:// / rtsp:// URL. Frames are processed in memory and never stored.

#include <bcv/capture/latest_slot.hpp>
#include <bcv/core/config.hpp>
#include <bcv/pipeline.hpp>
#include <bcv/sinks/jsonl_sink.hpp>
#include <bcv/vision/frame_source.hpp>
#include <bcv/vision/onnx_models.hpp>
#include <bcv/vision/overlay.hpp>
#include <bcv/vision/quality_gate.hpp>

#include <opencv2/highgui.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

struct Args {
    std::string source = "bridge";
    std::string models = "models";
    std::string config;
    std::string events;
    bool window = true;
    double max_seconds = 0;
    int threads = 0;
};

int usage() {
    std::cerr << "usage: bcv_live [--source bridge|N|file|url] [--models dir] [--config file]\n"
                 "                [--events out.jsonl] [--no-window] [--max-seconds N] "
                 "[--threads N]\n";
    return 2;
}

std::optional<Args> parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::optional<std::string> {
            if (i + 1 >= argc) return std::nullopt;
            return std::string(argv[++i]);
        };
        if (k == "--no-window") {
            a.window = false;
            continue;
        }
        auto v = val();
        if (!v) return std::nullopt;
        if (k == "--source")
            a.source = *v;
        else if (k == "--models")
            a.models = *v;
        else if (k == "--config")
            a.config = *v;
        else if (k == "--events")
            a.events = *v;
        else if (k == "--max-seconds")
            a.max_seconds = std::atof(v->c_str());
        else if (k == "--threads")
            a.threads = std::atoi(v->c_str());
        else
            return std::nullopt;
    }
    return a;
}

struct Stats {
    std::vector<double> latency_ms;
    std::uint64_t frames = 0, unknown = 0;
    double fps = 0;
    void add(double lat, bool is_unknown) {
        latency_ms.push_back(lat);
        ++frames;
        unknown += is_unknown ? 1 : 0;
    }
    double p95() const {
        if (latency_ms.empty()) return 0;
        auto v = latency_ms;
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(0.95 * static_cast<double>(v.size() - 1))];
    }
};

}  // namespace

int main(int argc, char** argv) {
    const auto args = parse(argc, argv);
    if (!args) return usage();
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    try {
        const bcv::AppConfig cfg =
            args->config.empty() ? bcv::default_config() : bcv::load_config(args->config);
        bcv::OnnxOptions opt;
        opt.intra_op_threads = args->threads > 0 ? args->threads : cfg.perception.intra_op_threads;
        std::cerr << "loading models from " << args->models << " ...\n";
        bcv::WholebodyEstimator estimator(args->models + "/yolox-tiny-humanart-416.onnx",
                                          args->models + "/rtmw-l-m-256x192.onnx", cfg.perception,
                                          opt);
        auto source = bcv::open_source(args->source);
        const bool live = source->live();
        std::cerr << "[CAMERA ACTIVE] source " << bcv::resolve_source(args->source)
                  << (live ? " (live)" : " (file)") << "\n";

        std::optional<bcv::JsonlSink> sink;
        if (!args->events.empty()) sink.emplace(bcv::JsonlSink::open(args->events));

        // Capture thread -> newest-frame slot (live) so inference always sees the latest frame.
        bcv::LatestSlot<bcv::Frame> frames;
        bcv::LatestSlot<cv::Mat> display;
        std::thread capture([&] {
            while (!g_stop) {
                auto f = source->read();
                if (!f) break;
                if (live) {
                    frames.put(std::move(*f));
                } else if (!frames.put_blocking(std::move(*f))) {
                    break;  // files: every frame is processed, none dropped
                }
            }
            frames.close();
        });

        bcv::Pipeline pipeline(cfg);
        bcv::QualityGate gate(cfg.quality);
        Stats stats;
        std::mutex stats_mu;
        const auto t0 = std::chrono::steady_clock::now();

        std::thread worker([&] {
            auto last_report = std::chrono::steady_clock::now();
            std::uint64_t frames_since = 0;
            while (!g_stop) {
                auto f = frames.take(std::chrono::milliseconds(500));
                if (!f) {
                    if (frames.closed()) break;
                    continue;
                }
                const auto start = std::chrono::steady_clock::now();
                const auto q = gate.check(f->bgr, f->ts_ms);
                std::vector<bcv::PoseFrame> people;
                if (q.ok) people = estimator.infer(f->bgr, f->ts_ms);
                const auto event = pipeline.process(f->ts_ms, people, q.ok);
                if (event) {
                    std::cerr << f->ts_ms << " ms: " << bcv::to_string(event->from) << " -> "
                              << event->label << "\n";
                    if (sink) sink->write(*event);
                }
                const auto end = std::chrono::steady_clock::now();
                const double lat = std::chrono::duration<double, std::milli>(end - start).count();
                ++frames_since;
                const double since = std::chrono::duration<double>(end - last_report).count();
                {
                    std::lock_guard lock(stats_mu);
                    stats.add(lat, pipeline.state() == bcv::State::Unknown);
                    if (since >= 2.0) {
                        stats.fps = static_cast<double>(frames_since) / since;
                        frames_since = 0;
                        last_report = end;
                    }
                }

                if (args->window) {
                    bcv::OverlayInfo info;
                    info.people = people;
                    info.state = pipeline.state();
                    info.state_label = cfg.label(info.state);
                    info.quality = q;
                    info.calibration_progress =
                        pipeline.last_output().calibrated ? 1.0f
                        : pipeline.last_output().metrics.count("calibration_progress")
                            ? pipeline.last_output().metrics.at("calibration_progress")
                            : 0.0f;
                    {
                        std::lock_guard lock(stats_mu);
                        info.fps = stats.fps;
                    }
                    info.latency_ms = lat;
                    info.min_score = cfg.engine.min_keypoint_score;
                    if (!people.empty()) info.primary_track = people.front().track_id;
                    cv::Mat img = f->bgr.clone();
                    bcv::draw_overlay(img, info);
                    display.put(std::move(img));
                }
                if (args->max_seconds > 0 &&
                    std::chrono::duration<double>(end - t0).count() >= args->max_seconds) {
                    g_stop = true;
                }
            }
            display.close();
        });

        if (args->window) {
            cv::namedWindow("bcv_live", cv::WINDOW_AUTOSIZE);
            while (!g_stop) {
                if (auto img = display.take(std::chrono::milliseconds(100))) {
                    cv::imshow("bcv_live", *img);
                } else if (display.closed()) {
                    break;
                }
                const int key = cv::waitKey(1);
                if (key == 'q' || key == 27) g_stop = true;
            }
            cv::destroyAllWindows();
        }
        worker.join();
        g_stop = true;
        frames.close();
        capture.join();

        std::lock_guard lock(stats_mu);
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "frames " << stats.frames << ", avg FPS "
                  << (secs > 0 ? static_cast<double>(stats.frames) / secs : 0.0) << ", p95 latency "
                  << stats.p95() << " ms, dropped " << frames.dropped() << ", unknown "
                  << (stats.frames ? 100.0 * static_cast<double>(stats.unknown) /
                                         static_cast<double>(stats.frames)
                                   : 0.0)
                  << "%, final state " << bcv::to_string(pipeline.state()) << "\n";
        std::cerr << "camera released\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "bcv_live: " << e.what() << "\n";
        return 1;
    }
}
