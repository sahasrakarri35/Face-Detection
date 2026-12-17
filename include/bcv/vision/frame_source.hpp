#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace bcv {

struct Frame {
    std::int64_t ts_ms = 0;  // capture time: steady clock for live sources, media time for files
    std::uint64_t seq = 0;
    cv::Mat bgr;
};

class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    // Next frame, or nullopt at end of stream / when the camera stops delivering.
    virtual std::optional<Frame> read() = 0;
    // Live sources drop frames under load; files are processed frame by frame.
    virtual bool live() const = 0;
};

// Default IPv4 gateway from the text of /proc/net/route, as dotted quad. In WSL2 (NAT mode)
// this is the Windows host, where scripts/webcam_bridge.py listens.
std::optional<std::string> parse_default_gateway(const std::string& proc_net_route);

// Resolves a --source argument: "bridge" -> http://<gateway>:8090/stream.mjpg, "bridge:PORT"
// likewise; anything else unchanged.
std::string resolve_source(const std::string& uri);

// Opens a camera index ("0"), a video file, or a stream URL (http://, rtsp://).
// Throws std::runtime_error if it cannot be opened.
std::unique_ptr<IFrameSource> open_source(const std::string& uri);

}  // namespace bcv
