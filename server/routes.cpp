#include "routes.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "facecore/protocol.hpp"

namespace server {

namespace {

constexpr size_t kMinImages = 3;
constexpr size_t kMaxImages = 10;
constexpr size_t kMaxUploadBytes = 60u * 1024 * 1024;  // 10 large phone photos
constexpr uint64_t kMaxFrameBytes = 4u * 1024 * 1024;  // a 640x480 JPEG is ~50 KB

crow::response json_response(int code, const nlohmann::json& body) {
  crow::response res(code, body.dump());
  res.set_header("Content-Type", "application/json");
  return res;
}

crow::response error_response(int code, const std::string& message) {
  return json_response(code, {{"error", message}});
}

crow::response image_error(int code, const std::string& message, int index) {
  return json_response(code, {{"error", message}, {"image_index", index}});
}

bool is_multipart(const crow::request& req) {
  return req.get_header_value("Content-Type").rfind("multipart/form-data", 0) == 0;
}

// Browsers send Origin on cross-site requests. Requests without one come from
// non-browser clients (curl, tests) and are allowed; requests from another
// site's page are refused so it can't add, delete or watch through this server.
bool same_origin(const crow::request& req) {
  const std::string origin = req.get_header_value("Origin");
  if (origin.empty()) return true;
  // Compare host[:port] only; the scheme varies (http, https, or ws from
  // non-browser WebSocket clients) but another site always has another host.
  const auto sep = origin.find("://");
  if (sep == std::string::npos) return false;
  return origin.substr(sep + 3) == req.get_header_value("Host");
}

[[noreturn]] void usage_and_exit(const char* bad) {
  std::fprintf(stderr,
               "unrecognized or invalid argument: %s\n"
               "usage: face_server [--port N] [--models DIR] [--db FILE] [--threshold F] "
               "[--web DIR] [--bind ADDR]\n",
               bad);
  std::exit(2);
}

crow::response list_people(facecore::FaceEngine& engine) {
  nlohmann::json out = nlohmann::json::array();
  for (const auto& p : engine.list()) out.push_back(facecore::person_json(p));
  return json_response(200, out);
}

crow::response add_person(facecore::FaceEngine& engine, const crow::request& req) {
  if (!same_origin(req)) return error_response(403, "cross-site request refused");
  if (req.body.size() > kMaxUploadBytes) return error_response(413, "upload too large");
  if (!is_multipart(req)) return error_response(400, "multipart/form-data required");
  crow::multipart::message form(req);

  // Walk parts in the order they were sent, so image indexes match the upload.
  std::string raw_name;
  std::vector<cv::Mat> images;
  for (const auto& part : form.parts) {
    const auto& params = part.get_header_object("Content-Disposition").params;
    const auto field_it = params.find("name");
    const std::string field = field_it == params.end() ? "" : field_it->second;
    if (field == "name") {
      raw_name = part.body;
    } else if (field == "images") {
      images.push_back(cv::imdecode(std::vector<uchar>(part.body.begin(), part.body.end()),
                                    cv::IMREAD_COLOR));  // applies EXIF rotation
    }
  }
  if (facecore::name_too_long(raw_name)) {
    return error_response(400, "Name is too long. Please shorten it to 64 characters or fewer.");
  }
  auto name = facecore::clean_name(raw_name);
  if (!name) return error_response(400, "name required");

  if (images.size() < kMinImages || images.size() > kMaxImages) {
    return error_response(400, "3 to 10 images required");
  }
  for (size_t i = 0; i < images.size(); ++i) {
    if (images[i].empty()) {
      return image_error(400, "image " + std::to_string(i) + " could not be read", int(i));
    }
  }

  try {
    return json_response(201, facecore::person_json(engine.enroll(*name, images)));
  } catch (const facecore::EnrollError& e) {
    // Crow 1.2 cannot send 422 (it rewrites unknown codes to 500), so photo
    // content problems are 400 too; the body says which photo and why.
    return image_error(400, e.what(), e.image_index);
  }
}

// One binary message = 4-byte little-endian frame_id + JPEG. Always answers
// with JSON; a bad frame gets an error reply and the connection stays open.
std::string recognize_frame(facecore::FaceEngine& engine, const std::string& message) {
  uint32_t frame_id = 0;
  std::vector<uchar> jpeg;
  if (!facecore::parse_frame(message, frame_id, jpeg)) return facecore::bad_frame_json(frame_id);
  try {
    cv::Mat frame = cv::imdecode(jpeg, cv::IMREAD_COLOR);
    if (frame.empty()) return facecore::bad_frame_json(frame_id);
    return facecore::results_json(frame_id, engine.recognize(frame));
  } catch (const std::exception& e) {
    // An exception escaping onmessage would stall this connection for good.
    CROW_LOG_WARNING << "frame " << frame_id << " failed: " << e.what();
    return facecore::bad_frame_json(frame_id);
  }
}

crow::response serve_file(const std::string& web_dir, const std::string& path) {
  if (path.find("..") != std::string::npos) return crow::response(404);
  const std::string full = web_dir + "/" + path;
  if (!std::filesystem::is_regular_file(full)) return crow::response(404);
  crow::response res;
  res.set_static_file_info_unsafe(full);
  return res;
}

}  // namespace

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) usage_and_exit(argv[i]);
    const char* value = argv[++i];
    try {
      if (flag == "--port") o.port = std::stoi(value);
      else if (flag == "--models") o.models = value;
      else if (flag == "--db") o.db = value;
      else if (flag == "--threshold") o.threshold = std::stof(value);
      else if (flag == "--web") o.web = value;
      else if (flag == "--bind") o.bind = value;
      else usage_and_exit(flag.c_str());
    } catch (const std::logic_error&) {  // stoi / stof failures
      usage_and_exit(value);
    }
  }
  return o;
}

void register_routes(App& app, facecore::FaceEngine& engine, const std::string& web_dir) {
  CROW_ROUTE(app, "/api/people").methods(crow::HTTPMethod::Get)([&engine] {
    return list_people(engine);
  });

  CROW_ROUTE(app, "/api/people")
      .methods(crow::HTTPMethod::Post)([&engine](const crow::request& req) {
        return add_person(engine, req);
      });

  CROW_ROUTE(app, "/api/people/<int>")
      .methods(crow::HTTPMethod::Delete)([&engine](const crow::request& req, int64_t id) {
        if (!same_origin(req)) return error_response(403, "cross-site request refused");
        if (!engine.remove(id)) return error_response(404, "not found");
        return crow::response(204);
      });

  CROW_WEBSOCKET_ROUTE(app, "/ws/recognize")
      .max_payload(kMaxFrameBytes)
      .onaccept([](const crow::request& req, void**) { return same_origin(req); })
      .onmessage([&engine](crow::websocket::connection& conn, const std::string& data,
                           bool is_binary) {
        if (!is_binary) return;  // text messages are not part of the protocol
        // max_payload caps single frames; this catches fragmented messages.
        if (data.size() > kMaxFrameBytes) return conn.close("frame too large");
        conn.send_text(recognize_frame(engine, data));
      });

  CROW_ROUTE(app, "/")([web_dir] { return serve_file(web_dir, "index.html"); });
  CROW_ROUTE(app, "/<path>")([web_dir](const std::string& path) {
    return serve_file(web_dir, path);
  });
}

}  // namespace server
