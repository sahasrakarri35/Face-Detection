#pragma once
// Wire formats shared by the REST and WebSocket endpoints.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "facecore/types.hpp"

namespace facecore {

// msg = 4-byte little-endian frame_id + JPEG bytes. Returns false if there is
// no payload; frame_id is still set when at least 4 bytes are present, else 0.
bool parse_frame(const std::string& msg, uint32_t& frame_id, std::vector<uchar>& jpeg);

std::string results_json(uint32_t frame_id, const std::vector<Result>& faces);
std::string bad_frame_json(uint32_t frame_id);
nlohmann::json person_json(const Person& p);

// Trimmed name, or nullopt if empty after trimming or longer than 64 bytes.
std::optional<std::string> clean_name(const std::string& raw);

// Longest name allowed, in characters (Unicode code points), after trimming.
constexpr size_t kMaxNameChars = 64;

// True when the trimmed name has more than kMaxNameChars characters, so the
// caller can ask the user to shorten it rather than say a name is missing.
bool name_too_long(const std::string& raw);

}  // namespace facecore
