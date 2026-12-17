#include <bcv/replay/replay.hpp>

#include <nlohmann/json.hpp>

namespace bcv {

using nlohmann::json;

ReplayFrame parse_replay_line(const std::string& line) {
    json j;
    try {
        j = json::parse(line);
    } catch (const json::exception& e) {
        throw ReplayError(std::string("invalid JSON: ") + e.what());
    }
    try {
        ReplayFrame f;
        f.ts_ms = j.at("ts_ms").get<std::int64_t>();
        if (j.contains("quality_ok")) f.quality_ok = j.at("quality_ok").get<bool>();
        for (const auto& person : j.at("people")) {
            const auto& kp = person.at("kp");
            if (!kp.is_array() || kp.size() != kNumKeypoints) {
                throw ReplayError("each person needs exactly 133 keypoints");
            }
            PoseFrame p;
            p.ts_ms = f.ts_ms;
            for (std::size_t i = 0; i < kNumKeypoints; ++i) {
                const auto& k = kp[i];
                if (!k.is_array() || k.size() != 3)
                    throw ReplayError("keypoint must be [x, y, score]");
                p.kp[i] = {k[0].get<float>(), k[1].get<float>(), k[2].get<float>()};
            }
            f.people.push_back(p);
        }
        return f;
    } catch (const json::exception& e) {
        throw ReplayError(std::string("bad frame: ") + e.what());
    }
}

std::string to_replay_line(const ReplayFrame& f) {
    json j;
    j["ts_ms"] = f.ts_ms;
    j["quality_ok"] = f.quality_ok;
    j["people"] = json::array();
    for (const auto& p : f.people) {
        json kp = json::array();
        for (const auto& k : p.kp) kp.push_back({k.x, k.y, k.score});
        j["people"].push_back({{"kp", kp}});
    }
    return j.dump();
}

std::optional<ReplayFrame> ReplayReader::next() {
    std::string line;
    while (std::getline(in_, line)) {
        ++line_no_;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        try {
            return parse_replay_line(line);
        } catch (const ReplayError& e) {
            throw ReplayError("line " + std::to_string(line_no_) + ": " + e.what());
        }
    }
    return std::nullopt;
}

}  // namespace bcv
