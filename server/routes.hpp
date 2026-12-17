#pragma once
// HTTP and WebSocket routes of the face server, kept apart from main() so the
// integration tests can run the real app in-process.
#include <string>

#include <crow.h>

#include "facecore/face_engine.hpp"

namespace server {

using App = crow::SimpleApp;

struct Options {
  int port = 8080;
  std::string models = "models/";
  std::string db = "data/people.db";
  float threshold = 0.363f;
  std::string web = "web/";
  std::string bind = "127.0.0.1";  // local only unless --bind says otherwise
};

// Parses --port --models --db --threshold --web --bind. Unknown flags or bad values
// print usage and exit with code 2.
Options parse_args(int argc, char** argv);

void register_routes(App& app, facecore::FaceEngine& engine, const std::string& web_dir);

}  // namespace server
