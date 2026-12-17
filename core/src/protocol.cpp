#include "facecore/protocol.hpp"

#include <cstdint>
#include <cctype>

namespace facecore {

namespace {
constexpr size_t kHeaderBytes = 4;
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

namespace {
// Strict UTF-8: rejects stray bytes, truncated and overlong sequences,
// surrogates and code points above U+10FFFF. nlohmann::json refuses to
// serialize anything else, so such a name could never be listed again.
bool valid_utf8(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    size_t len;
    uint32_t cp;
    if (c < 0x80) { ++i; continue; }
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else return false;
    if (i + len > s.size()) return false;
    for (size_t k = 1; k < len; ++k) {
      const auto cc = static_cast<unsigned char>(s[i + k]);
      if ((cc & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (cc & 0x3F);
    }
    static constexpr uint32_t kMin[] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < kMin[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += len;
  }
  return true;
}
}  // namespace

namespace {
std::string trimmed(const std::string& raw) {
  auto is_space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
  size_t start = 0, end = raw.size();
  while (start < end && is_space(raw[start])) ++start;
  while (end > start && is_space(raw[end - 1])) --end;
  return raw.substr(start, end - start);
}

// Characters = UTF-8 lead bytes (every byte that isn't a 10xxxxxx continuation).
size_t char_count(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}
}  // namespace

bool name_too_long(const std::string& raw) { return char_count(trimmed(raw)) > kMaxNameChars; }

std::optional<std::string> clean_name(const std::string& raw) {
  std::string name = trimmed(raw);
  if (name.empty() || !valid_utf8(name) || char_count(name) > kMaxNameChars) return std::nullopt;
  return name;
}

}  // namespace facecore
