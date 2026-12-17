#pragma once

#include <bcv/core/types.hpp>

#include <cstdint>
#include <istream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace bcv {

// Recorded keypoint traces, one JSON object per line:
// {"ts_ms": 0, "quality_ok": true, "people": [{"kp": [[x, y, score], ... 133 entries]}]}
// "quality_ok" is optional (default true). Blank lines and lines starting with '#' are skipped.
struct ReplayFrame {
    std::int64_t ts_ms = 0;
    bool quality_ok = true;
    std::vector<PoseFrame> people;
};

class ReplayError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

ReplayFrame parse_replay_line(const std::string& line);
std::string to_replay_line(const ReplayFrame& f);

class ReplayReader {
public:
    explicit ReplayReader(std::istream& in) : in_(in) {}
    // Next frame, or nullopt at end of input. Throws ReplayError naming the line number.
    std::optional<ReplayFrame> next();

private:
    std::istream& in_;
    int line_no_ = 0;
};

}  // namespace bcv
