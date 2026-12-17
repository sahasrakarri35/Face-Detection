// face_server: serves web/ and recognizes faces in webcam frames.
#include <cstdio>
#include <exception>
#include <filesystem>

#include "facecore/face_engine.hpp"
#include "facecore/sqlite_store.hpp"
#include "facecore/version.hpp"
#include "routes.hpp"

int main(int argc, char** argv) {
  const server::Options opts = server::parse_args(argc, argv);
  const std::string yunet = opts.models + "/face_detection_yunet_2023mar.onnx";
  const std::string sface = opts.models + "/face_recognition_sface_2021dec.onnx";
  for (const auto& path : {yunet, sface}) {
    if (!std::filesystem::exists(path)) {
      std::fprintf(stderr, "missing model %s - run: python3 scripts/download_models.py\n",
                   path.c_str());
      return 1;
    }
  }

  try {
    facecore::SqliteStore store(opts.db);
    facecore::FaceEngine engine(facecore::Detector(yunet), facecore::Embedder(sface), store,
                                opts.threshold);
    server::App app;
    app.loglevel(crow::LogLevel::Warning);
    server::register_routes(app, engine, opts.web);
    std::printf("face_server %s on http://localhost:%d (listening on %s) (threshold %.3f, db %s)\n",
                facecore::version(), opts.port, opts.bind.c_str(), opts.threshold, opts.db.c_str());
    std::fflush(stdout);
    app.bindaddr(opts.bind).port(static_cast<uint16_t>(opts.port)).multithreaded().run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "face_server: %s\n", e.what());
    return 1;
  }
  return 0;
}
