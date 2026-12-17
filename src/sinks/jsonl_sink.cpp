#include <bcv/sinks/jsonl_sink.hpp>

#include <nlohmann/json.hpp>

#include <cmath>

namespace bcv {

std::string to_json_line(const Event& e) {
    nlohmann::json j;
    j["ts_ms"] = e.ts_ms;
    j["track_id"] = e.track_id;
    j["from"] = to_string(e.from);
    j["state"] = to_string(e.to);
    j["label"] = e.label;
    nlohmann::json m = nlohmann::json::object();
    for (const auto& [k, v] : e.metrics) {
        if (std::isfinite(v)) m[k] = v;  // JSON has no NaN / Inf
    }
    j["metrics"] = std::move(m);
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

JsonlSink::JsonlSink(std::unique_ptr<std::ofstream> file)
    : file_(std::move(file)), out_(file_.get()) {}

JsonlSink JsonlSink::open(const std::string& path) {
    auto f = std::make_unique<std::ofstream>(path, std::ios::app);
    if (!*f) throw SinkError("cannot open '" + path + "' for writing");
    return JsonlSink(std::move(f));
}

void JsonlSink::write(const Event& e) {
    *out_ << to_json_line(e) << '\n';
    out_->flush();
    if (!*out_) throw SinkError("write failed");
}

}  // namespace bcv
