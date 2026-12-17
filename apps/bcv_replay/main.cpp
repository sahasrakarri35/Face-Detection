// Replays a recorded keypoint trace (JSONL) through the pipeline and writes state-change
// events as JSONL. No camera, no model weights.
//
//   bcv_replay --input trace.jsonl [--config config/default.yaml] [--output events.jsonl]

#include <bcv/core/config.hpp>
#include <bcv/pipeline.hpp>
#include <bcv/replay/replay.hpp>
#include <bcv/sinks/jsonl_sink.hpp>

#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

namespace {
int usage() {
    std::cerr << "usage: bcv_replay --input trace.jsonl [--config file.yaml] "
                 "[--output events.jsonl]\n";
    return 2;
}
}  // namespace

int main(int argc, char** argv) {
    std::string input, config, output;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) return usage();
        if (a == "--input") {
            input = argv[++i];
        } else if (a == "--config") {
            config = argv[++i];
        } else if (a == "--output") {
            output = argv[++i];
        } else {
            return usage();
        }
    }
    if (input.empty()) return usage();

    try {
        const bcv::AppConfig cfg =
            config.empty() ? bcv::default_config() : bcv::load_config(config);
        std::ifstream in(input);
        if (!in) {
            std::cerr << "bcv_replay: cannot read '" << input << "'\n";
            return 1;
        }
        std::optional<bcv::JsonlSink> file_sink;
        if (!output.empty()) file_sink.emplace(bcv::JsonlSink::open(output));
        bcv::JsonlSink stdout_sink{std::cout};
        bcv::JsonlSink& sink = file_sink ? *file_sink : stdout_sink;

        bcv::Pipeline pipeline{cfg};
        bcv::ReplayReader reader{in};
        int frames = 0, events = 0;
        while (auto frame = reader.next()) {
            ++frames;
            if (auto e = pipeline.process(frame->ts_ms, frame->people, frame->quality_ok)) {
                sink.write(*e);
                ++events;
            }
        }
        std::cerr << "bcv_replay: " << frames << " frames, " << events << " events, final state "
                  << bcv::to_string(pipeline.state()) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "bcv_replay: " << e.what() << "\n";
        return 1;
    }
}
