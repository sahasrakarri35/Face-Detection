#pragma once
// Runs the real Crow app in-process on a free port, with an in-memory store,
// and gives tests small HTTP / multipart / WebSocket helpers.
#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>

#include <ixwebsocket/IXHttpClient.h>
#include <ixwebsocket/IXNetSystem.h>
#include <ixwebsocket/IXWebSocket.h>
#include <nlohmann/json.hpp>

#include "facecore/face_engine.hpp"
#include "facecore/sqlite_store.hpp"
#include "routes.hpp"
#include "../support/test_paths.hpp"

struct Upload {
  std::string filename;
  std::string bytes;
};

inline std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

inline Upload fixture_upload(const std::string& name) {
  return {name, read_file(testpaths::fixture(name))};
}

struct ServerFixture : ::testing::Test {
  void SetUp() override {
    REQUIRE_MODELS();
    ix::initNetSystem();
    web_dir = (std::filesystem::temp_directory_path() / "facecore_web_test").string();
    std::filesystem::create_directories(web_dir);
    std::ofstream(web_dir + "/index.html") << "<html><body><video id=v></video></body></html>";

    store = std::make_unique<facecore::SqliteStore>(":memory:");
    engine = std::make_unique<facecore::FaceEngine>(
        facecore::Detector(testpaths::yunet_path()), facecore::Embedder(testpaths::sface_path()),
        *store, facecore::kDefaultThreshold);
    app = std::make_unique<server::App>();
    app->loglevel(crow::LogLevel::Warning);
    server::register_routes(*app, *engine, web_dir);
    running = app->port(0).multithreaded().run_async();
    app->wait_for_server_start();
    base = "http://127.0.0.1:" + std::to_string(app->port());
  }

  void TearDown() override {
    if (app) {
      app->stop();
      running.wait();
    }
  }

  struct Resp {
    int status;
    std::string body;
    nlohmann::json json() const { return nlohmann::json::parse(body); }
  };

  Resp request(const std::string& method, const std::string& path, const std::string& body = "",
               const std::string& content_type = "",
               const std::map<std::string, std::string>& headers = {}) {
    ix::HttpClient client;
    auto args = client.createRequest();
    args->connectTimeout = 5;
    args->transferTimeout = 30;
    if (!content_type.empty()) args->extraHeaders["Content-Type"] = content_type;
    for (const auto& [k, v] : headers) args->extraHeaders[k] = v;
    auto r = client.request(base + path, method, body, args);
    return {r->statusCode, r->body};
  }

  Resp get(const std::string& path) { return request("GET", path); }
  Resp del(const std::string& path, const std::map<std::string, std::string>& headers = {}) {
    return request("DELETE", path, "", "", headers);
  }

  Resp post_person(const std::string& name, const std::vector<Upload>& images,
                   const std::map<std::string, std::string>& headers = {}) {
    const std::string b = "----facecoreBoundary7MA4YWxk";
    std::string body;
    body += "--" + b + "\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n" + name + "\r\n";
    for (const auto& img : images) {
      body += "--" + b + "\r\nContent-Disposition: form-data; name=\"images\"; filename=\"" +
              img.filename + "\"\r\nContent-Type: image/jpeg\r\n\r\n" + img.bytes + "\r\n";
    }
    body += "--" + b + "--\r\n";
    return request("POST", "/api/people", body, "multipart/form-data; boundary=" + b, headers);
  }

  // Minimal blocking WebSocket client for /ws/recognize.
  struct WsClient {
    explicit WsClient(const std::string& url, const ix::WebSocketHttpHeaders& headers = {}) {
      ws.setUrl(url);
      ws.setExtraHeaders(headers);
      ws.disableAutomaticReconnection();
      ws.setOnMessageCallback([this](const ix::WebSocketMessagePtr& m) {
        std::lock_guard<std::mutex> lk(mu);
        if (m->type == ix::WebSocketMessageType::Open) open = true;
        if (m->type == ix::WebSocketMessageType::Close) closed = true;
        if (m->type == ix::WebSocketMessageType::Message) inbox.push_back(m->str);
        cv.notify_all();
      });
      ws.start();
      std::unique_lock<std::mutex> lk(mu);
      cv.wait_for(lk, std::chrono::seconds(5), [this] { return open; });
    }
    ~WsClient() { ws.stop(); }

    void send_frame(uint32_t id, const std::string& payload) {
      std::string msg(4, '\0');
      for (int i = 0; i < 4; ++i) msg[i] = char((id >> (8 * i)) & 0xFF);
      ws.sendBinary(msg + payload);
    }
    void send_raw(const std::string& bytes) { ws.sendBinary(bytes); }

    bool wait_closed(std::chrono::seconds timeout) {
      std::unique_lock<std::mutex> lk(mu);
      return cv.wait_for(lk, timeout, [this] { return closed; });
    }

    std::optional<nlohmann::json> next(std::chrono::seconds timeout = std::chrono::seconds(15)) {
      std::unique_lock<std::mutex> lk(mu);
      if (!cv.wait_for(lk, timeout, [this] { return !inbox.empty(); })) return std::nullopt;
      auto s = inbox.front();
      inbox.pop_front();
      return nlohmann::json::parse(s);
    }

    ix::WebSocket ws;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> inbox;
    bool open = false;
    bool closed = false;
  };

  std::string ws_url() const {
    return "ws://127.0.0.1:" + std::to_string(app->port()) + "/ws/recognize";
  }

  std::string web_dir;
  std::string base;
  std::unique_ptr<facecore::SqliteStore> store;
  std::unique_ptr<facecore::FaceEngine> engine;
  std::unique_ptr<server::App> app;
  std::future<void> running;
};
