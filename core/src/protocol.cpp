#include "facecore/protocol.hpp"

#include <cctype>

namespace facecore {

namespace {
constexpr size_t kHeaderBytes = 4;
constexpr size_t kMaxNameBytes = 64;
}  // namespace

bool parse_frame(const std::string& msg, uint32_t& frame_id, std::vector<uchar>& jpeg) {
  frame_id = 0;
  if (msg.size() < kHeaderBytes) return false;
  for (size_t i = 0; i < kHeaderBytes; ++i) {
    frame_id |= uint32_t(static_cast<unsigned char>(msg[i])) << (8 * i);
  }
  if (msg.size() == kHeaderBytes) return false;
  jpeg.assign(msg.begin() + kHeaderBytes, msg.end());
  return true;
}

std::string results_json(uint32_t frame_id, const std::vector<Result>& faces) {
  nlohmann::json list = nlohmann::json::array();
  for (const auto& f : faces) {
    list.push_back({{"x", f.box.x},
                    {"y", f.box.y},
                    {"w", f.box.width},
                    {"h", f.box.height},
                    {"name", f.name},
                    {"score", f.score}});
  }
  return nlohmann::json{{"frame_id", frame_id}, {"faces", list}}.dump();
}

std::string bad_frame_json(uint32_t frame_id) {
  return nlohmann::json{{"frame_id", frame_id}, {"error", "bad_frame"}}.dump();
}

nlohmann::json person_json(const Person& p) {
  return {{"id", p.id}, {"name", p.name}, {"samples", p.samples}};
}

std::optional<std::string> clean_name(const std::string& raw) {
  auto is_space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
  size_t start = 0, end = raw.size();
  while (start < end && is_space(raw[start])) ++start;
  while (end > start && is_space(raw[end - 1])) --end;
  if (start == end || end - start > kMaxNameBytes) return std::nullopt;
  return raw.substr(start, end - start);
}

}  // namespace facecore
