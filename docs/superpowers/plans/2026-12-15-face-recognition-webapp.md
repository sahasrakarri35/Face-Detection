# Face Recognition Web App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A localhost web page that streams your webcam to a C++ server, which finds faces, recognizes enrolled people, and sends back boxes and names. The page draws them live.

**Architecture:**
- `facecore` is a static C++ library with no web code. It holds:
  - Detector (YuNet)
  - Embedder (SFace)
  - Matcher (cosine)
  - PeopleStore (SQLite)
  - FaceEngine, which composes them
- `face_server` (Crow) exposes REST `/api/people`, WebSocket `/ws/recognize`, and serves `web/`.
- `web/` is plain HTML/JS. It sends one JPEG frame at a time and draws the replies on a canvas overlay.

**Tech Stack:** C++17, CMake ≥3.21 with presets, vcpkg manifest mode. Libraries:
- OpenCV 4.8+ (`dnn`, `objdetect`)
- Crow
- SQLite3 (C API)
- nlohmann-json
- GoogleTest
- IXWebSocket, used only in tests as the HTTP and WS client

The frontend is plain HTML/JS. CI is GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-15-face-recognition-webapp-design.md`

## Global Constraints

- C++17, and all vision runs in C++. No face detection or recognition in JS or Python.
- OpenCV 4.8+, using `cv::FaceDetectorYN` and `cv::FaceRecognizerSF`. No MediaPipe.
- Models: `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` from opencv_zoo. They are downloaded into `models/` (gitignored) with a SHA-256 check, never committed.
- Detector settings: confidence threshold 0.9, NMS threshold 0.3, input size set per frame.
- Matching: default cosine threshold **0.363**, settable with `--threshold`. A person's score is the max over their embeddings. Below the threshold → name `"Unknown"`.
- Store only names and 128-float embeddings. No raw photos. The DB lives at `data/people.db`, which is gitignored.
- Enrollment takes 3–10 images, each with exactly one face.
- Server defaults: `--port 8080 --models models/ --db data/people.db --threshold 0.363`.
- WS frame format: 4-byte little-endian `frame_id`, then JPEG bytes. Reply: `{"frame_id":n,"faces":[{"x","y","w","h","name","score"}]}`. A frame that fails to decode gets `{"frame_id":n,"error":"bad_frame"}` and the connection stays open.
- Frontend: 640×480, JPEG quality 0.7, one frame in flight. Green box for known faces, amber for "Unknown".
- Test fixtures are openly licensed Wikimedia Commons photos of public figures, credited in `tests/fixtures/LICENSE.md`. Never private people's photos.
- No test needs a webcam, a GUI, or a manual step.

## Review Focus

1. **Frames of any size.** A 1280×720 or portrait image must give correct boxes, not boxes scaled for 640×480. The Detector calls `setInputSize` per call (test in Task 3).
2. **Uploads that aren't 3-channel JPEG.** PNG with alpha, or grayscale, should enroll normally after conversion to BGR (test in Task 4).
3. **Deleting a person while the page is streaming.** Their face becomes "Unknown" on the next frame, with no crash and no stale name (test in Task 4).
4. **Names with quotes or non-ASCII characters** (`Zoë "Z" O'Neil`) must round-trip through the API and WS JSON intact. Blank or whitespace-only names → 400 (tests in Tasks 5 and 2).
5. **Faces partly outside the frame.** Boxes are clamped to image bounds, never negative or overflowing (test in Task 3).

---

### Task 0: Toolchain and project skeleton

**Files:**
- Create: `CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json`, `.gitignore`, `core/CMakeLists.txt`, `server/CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/unit/smoke_test.cpp`, `core/src/version.cpp`, `core/include/facecore/version.hpp`

**Interfaces:**
- Produces:
  - CMake targets `facecore` (static lib), `face_server` (exe), `unit_tests` (GoogleTest).
  - Preset `default`, which builds to `build/` with vcpkg's toolchain from `$env:VCPKG_ROOT`.
  - `const char* facecore::version()`.

- [ ] **Step 1: Install the toolchain on Windows** (document the same commands in the README later)

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Kitware.CMake
git clone https://github.com/microsoft/vcpkg C:\dev\vcpkg; C:\dev\vcpkg\bootstrap-vcpkg.bat
[Environment]::SetEnvironmentVariable("VCPKG_ROOT","C:\dev\vcpkg","User")
```

Verify that `cmake --version` prints ≥3.21 and that `$env:VCPKG_ROOT\vcpkg.exe version` runs (in a new terminal).

- [ ] **Step 2: Write `vcpkg.json`, the CMake files and the presets**
  - vcpkg.json dependencies: `opencv4` (features `dnn`, `jpeg`, `png`), `crow`, `sqlite3`, `nlohmann-json`, `gtest`, `ixwebsocket`.
  - `.gitignore`: `build/`, `models/`, `data/`, `*.db`.
  - `enable_testing()` plus `gtest_discover_tests`.

- [ ] **Step 3: Write `tests/unit/smoke_test.cpp`**

```cpp
TEST(Smoke, VersionIsSet) { EXPECT_STRNE(facecore::version(), ""); }
```

- [ ] **Step 4: Build and run**

Run: `cmake --preset default; cmake --build --preset default; ctest --preset default`
Expected: the first configure takes a while (vcpkg builds OpenCV). Then `100% tests passed, 0 tests failed out of 1`.

- [ ] **Step 5: Commit** `build: CMake + vcpkg skeleton with smoke test`

---

### Task 1: Matcher and core types

**Files:**
- Create: `core/include/facecore/types.hpp`, `core/include/facecore/matcher.hpp`, `core/src/matcher.cpp`
- Test: `tests/unit/matcher_test.cpp`

**Interfaces:**
- Produces (`namespace facecore`):
  - `using Embedding = std::vector<float>;` (length 128, L2-normalized)
  - `struct Person { int64_t id; std::string name; int samples; };`
  - `struct StoredEmbedding { int64_t person_id; std::string name; Embedding vec; };`
  - `struct Match { int64_t person_id; std::string name; float score; };` For Unknown: `person_id = -1`, `name = "Unknown"`, and `score` is the best score seen (0 if the store is empty).
  - `struct Result { cv::Rect box; std::string name; float score; };`
  - `constexpr float kDefaultThreshold = 0.363f;`
  - `float cosine(const Embedding& a, const Embedding& b);`
  - `Match best_match(const Embedding& probe, const std::vector<StoredEmbedding>& gallery, float threshold);`

- [ ] **Step 1: Write the failing tests**

```cpp
TEST(Cosine, IdenticalIsOne)      { EXPECT_NEAR(cosine(e1, e1), 1.0f, 1e-5); }
TEST(Cosine, OrthogonalIsZero)    { EXPECT_NEAR(cosine(e1, e2), 0.0f, 1e-5); }
TEST(BestMatch, EmptyGalleryUnknown) { auto m = best_match(e1, {}, 0.363f); EXPECT_EQ(m.name, "Unknown"); EXPECT_EQ(m.person_id, -1); EXPECT_EQ(m.score, 0.0f); }
TEST(BestMatch, AtThresholdIsKnown)  // gallery vec with cosine exactly 0.363 to probe → name "A"
TEST(BestMatch, BelowThresholdUnknown) // cosine 0.362 → "Unknown", score ≈ 0.362
TEST(BestMatch, MaxOverPersonEmbeddings) // A has [far, near], B has [medium] → "A" with score of near
```

Build the vectors with small helper functions that construct normalized 128-d vectors with a chosen cosine.

- [ ] **Step 2: Run them and see them fail.** Run `ctest --preset default -R Matcher|Cosine|BestMatch`. Expected: the build fails because `cosine` isn't declared.

- [ ] **Step 3: Implement `cosine` and `best_match` in `core/src/matcher.cpp`.** `cosine` is a dot product divided by the product of the norms. Guard against a zero norm by returning 0.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `core: matcher with cosine threshold`

---

### Task 2: Wire protocol (JSON and frame header)

**Files:**
- Create: `core/include/facecore/protocol.hpp`, `core/src/protocol.cpp`
- Test: `tests/unit/protocol_test.cpp`

**Interfaces:**
- Consumes: `Result`, `Person` (Task 1).
- Produces:
  - `bool parse_frame(const std::string& msg, uint32_t& frame_id, std::vector<uchar>& jpeg);` Returns false if `msg.size() <= 4`. When it returns false, it still sets `frame_id` if at least 4 bytes are present, else sets it to 0.
  - `std::string results_json(uint32_t frame_id, const std::vector<Result>& faces);`
  - `std::string bad_frame_json(uint32_t frame_id);`
  - `nlohmann::json person_json(const Person& p);` gives `{"id","name","samples"}`.
  - `std::optional<std::string> clean_name(const std::string& raw);` Trims whitespace and returns nullopt if the result is empty or longer than 64 bytes.

- [ ] **Step 1: Write the failing tests**

```cpp
TEST(Protocol, ParsesLittleEndianId) // bytes 0x2A,0,0,0 + "JPEGDATA" → id 42, jpeg == "JPEGDATA"
TEST(Protocol, TooShortIsRejected)   // "\x01\x00" → false; "\x05\x00\x00\x00" (no payload) → false, frame_id == 5
TEST(Protocol, ResultsJsonShape)     // parse output: frame_id==7, faces[0] has x,y,w,h,name,score with given values
TEST(Protocol, NameEscapingRoundTrips) // name = u8"Zoë \"Z\" O'Neil" → json::parse(out)["faces"][0]["name"] == same string
TEST(Protocol, BadFrameJson)         // == {"frame_id":3,"error":"bad_frame"}
TEST(Protocol, CleanName)            // "  Ada  " → "Ada"; "   " → nullopt; 65×'a' → nullopt
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement with nlohmann-json.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** `core: JSON/frame protocol`

---

### Task 3: Models, fixtures, Detector and Embedder

**Files:**
- Create: `scripts/download_models.py` (Python 3 stdlib only, checks SHA-256, with values taken from opencv_zoo for the two files), `core/include/facecore/detector.hpp`, `core/src/detector.cpp`, `core/include/facecore/embedder.hpp`, `core/src/embedder.cpp`
- Create: `tests/fixtures/` with `a_1.jpg`…`a_4.jpg`, `b_1.jpg`…`b_4.jpg`, `c_1.jpg`, `group.jpg`, `noface.jpg`, `expected.json` (`{"group_faces": N}`), `LICENSE.md`
- Test: `tests/models/detector_test.cpp`, `tests/models/embedder_test.cpp` → executable `model_tests`

**Interfaces:**
- Produces:
  - `struct DetectedFace { cv::Rect box; cv::Mat row; float confidence; };` `row` is the 1×15 CV_32F YuNet output that `alignCrop` needs.
  - `class Detector { public: explicit Detector(const std::string& onnx_path); std::vector<DetectedFace> detect(const cv::Mat& bgr); };` Settings are 0.9 / 0.3, input size is set per call, and `box` is clamped to the image.
  - `cv::Rect clamp_box(const cv::Rect& r, const cv::Size& img);`, a free function so it can be unit-tested.
  - `class Embedder { public: explicit Embedder(const std::string& onnx_path); Embedding embed(const cv::Mat& bgr, const DetectedFace& f); };` Returns 128 floats, L2-normalized.
  - `std::string models_dir_for_tests();` Reads env `FACECORE_MODELS`, defaulting to `<repo>/models`. If the files are missing, a test calls `GTEST_SKIP()`, unless env `FACECORE_REQUIRE_MODELS=1`, in which case it calls `FAIL()`.

- [ ] **Step 1: Write and run `python scripts/download_models.py`.** Expected: both files are in `models/` and the script prints `OK` for each SHA-256.

- [ ] **Step 2: Collect the fixtures.**
  - Use Wikimedia Commons, with CC-BY, CC-BY-SA or public-domain licenses only.
  - Person A: 4 clear photos, mostly frontal. Person B: 4 photos. Person C: 1 photo. Plus a group photo and a photo with no faces.
  - Resize to a long side ≤ 800 px.
  - For each file, `LICENSE.md` lists the filename, Commons URL, author and license.
  - Pick A and B photos for which the threshold tests in Step 3 pass. If a pair fails, swap the photo rather than changing the threshold.

- [ ] **Step 3: Write the failing tests**

```cpp
TEST(ClampBox, NegativeAndOverflowClamped) // clamp_box({-10,-5,50,50},{40,40}) == cv::Rect(0,0,40,40)
TEST(Detector, NoFace)          // noface.jpg → 0
TEST(Detector, SingleFace)      // a_1.jpg → 1, confidence ≥ 0.9
TEST(Detector, Group)           // group.jpg → expected.json group_faces
TEST(Detector, AnySizeInput)    // a_1 resized to 1280×720 (letterboxed) and to portrait 480×800 → 1 face each, box inside image
TEST(Embedder, NormalizedLength)     // size()==128, norm ≈ 1
TEST(Embedder, SamePersonAboveThreshold)   // cosine(a_1, a_4) ≥ 0.363 and cosine(b_1, b_4) ≥ 0.363
TEST(Embedder, DifferentPeopleBelowThreshold) // cosine(a_1, b_1) < 0.363, cosine(a_1, c_1) < 0.363
```

- [ ] **Step 4: Run them and see them fail.** Run `ctest --preset default -R Detector|Embedder|ClampBox`.
- [ ] **Step 5: Implement.** Use `cv::FaceDetectorYN::create(path, "", {320,320}, 0.9f, 0.3f)` and `setInputSize(img.size())` on each `detect`. Use `cv::FaceRecognizerSF::create(path, "")`, then `alignCrop`, then `feature`, then normalize.
- [ ] **Step 6: Run the tests with `FACECORE_REQUIRE_MODELS=1`.** Expected: all pass, none skipped.
- [ ] **Step 7: Commit** `core: YuNet detector, SFace embedder, licensed fixtures`

---

### Task 4: SqliteStore and FaceEngine

**Files:**
- Create: `core/include/facecore/people_store.hpp` (interface), `core/include/facecore/sqlite_store.hpp`, `core/src/sqlite_store.cpp`, `core/include/facecore/face_engine.hpp`, `core/src/face_engine.cpp`
- Test: `tests/unit/sqlite_store_test.cpp`, `tests/models/face_engine_test.cpp`

**Interfaces:**
- Consumes: Tasks 1 and 3.
- Produces:
  - `class PeopleStore { public: virtual ~PeopleStore() = default; virtual int64_t add(const std::string& name, const std::vector<Embedding>& embs) = 0; virtual std::vector<Person> list() = 0; virtual bool remove(int64_t id) = 0; virtual std::vector<StoredEmbedding> all_embeddings() = 0; };`
  - `class SqliteStore : public PeopleStore { public: explicit SqliteStore(const std::string& path); };`
    - `":memory:"` is allowed. The constructor creates the parent directory for file paths.
    - Schema: `people(id INTEGER PRIMARY KEY, name TEXT NOT NULL)` and `embeddings(id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES people(id) ON DELETE CASCADE, vec BLOB NOT NULL)`, with `PRAGMA foreign_keys=ON`.
    - A blob is 128 × float32 little-endian.
    - `add` runs in a single transaction.
  - `struct EnrollError : std::runtime_error { int image_index; };` `image_index` is 0-based. A message such as `"no face found"` or `"more than one face found"`.
  - `class FaceEngine { public: FaceEngine(Detector d, Embedder e, PeopleStore& store, float threshold); std::vector<Result> recognize(const cv::Mat& bgr); Person enroll(const std::string& name, const std::vector<cv::Mat>& images); bool remove(int64_t id); std::vector<Person> list(); };`
    - The engine holds a `std::shared_mutex` and caches `all_embeddings()`. `recognize` takes a shared lock. `enroll` and `remove` take an exclusive lock and refresh the cache.
    - Input images are converted to 3-channel BGR first: gray → BGR, BGRA → BGR.
    - OpenCV DNN `Net` isn't safe to call from several threads at once, so the detector and embedder calls are serialized with their own `std::mutex`.

- [ ] **Step 1: Write the failing store tests (no models needed)**

```cpp
TEST(SqliteStore, AddListRemove) // add("Ada",{v1,v2}) → id>0; list()=={id,"Ada",2}; remove(id)==true; list() empty; remove(id)==false
TEST(SqliteStore, EmbeddingsRoundTrip) // all_embeddings()[0].vec == v1 bitwise, name "Ada"
TEST(SqliteStore, DuplicateNamesAllowed) // two "Sam" → two distinct ids
TEST(SqliteStore, PersistsToFile) // temp file path: add, destroy, reopen → list() has 1
```

- [ ] **Step 2: Write the failing engine tests (model tests)**

```cpp
TEST(FaceEngine, EnrollThenRecognize)   // enroll("A",{a_1,a_2,a_3}), enroll("B",{b_1,b_2,b_3}); recognize(a_4) → 1 result named "A"; recognize(b_4) → "B"; recognize(c_1) → "Unknown"
TEST(FaceEngine, EnrollRejectsNoFace)   // enroll("X",{a_1,noface,a_2}) throws EnrollError with image_index==1, store unchanged
TEST(FaceEngine, EnrollRejectsMultiFace) // group.jpg at index 0 → image_index==0
TEST(FaceEngine, AcceptsGrayAndBgra)    // a_1 as gray, a_2 as BGRA, a_3 normal → enroll succeeds, samples==3
TEST(FaceEngine, DeleteMakesUnknown)    // enroll A, remove(id) → recognize(a_4)[0].name == "Unknown"
TEST(FaceEngine, ConcurrentRecognize)   // 4 threads × 10 recognize(a_4) while main thread enrolls B → no crash, every result named "A"
```

- [ ] **Step 3: Run them and see them fail.** Then implement SqliteStore and run its tests until they pass. Then implement FaceEngine and run its tests until they pass.
- [ ] **Step 4: Commit** `core: SQLite people store and FaceEngine`

---

### Task 5: Server, REST API and integration tests

**Files:**
- Create: `server/routes.hpp`, `server/routes.cpp`, `server/main.cpp`
- Test: `tests/integration/api_test.cpp` (executable `integration_tests`, which needs the models)

**Interfaces:**
- Consumes: FaceEngine and the protocol helpers.
- Produces:
  - `using App = crow::SimpleApp;`
  - `void register_routes(App& app, facecore::FaceEngine& engine, const std::string& web_dir);` This is also where Task 6 adds the WS route.
  - `struct Options { int port = 8080; std::string models = "models/"; std::string db = "data/people.db"; float threshold = 0.363f; std::string web = "web/"; };` and `Options parse_args(int argc, char** argv);` Flags are `--port --models --db --threshold --web`. An unknown flag prints usage and exits with code 2.
  - Routes:
    - `GET /api/people` → 200 with a JSON array of `person_json`.
    - `POST /api/people` takes multipart `name` and repeated `images`.
      - 400 `{"error":"name required"}` if `clean_name` fails.
      - 400 `{"error":"3 to 10 images required"}` if the image count is out of range.
      - 400 `{"error":"image N could not be read","image_index":N}` if decoding fails.
      - 422 `{"error":<EnrollError msg>,"image_index":N}` from FaceEngine.
      - 201 `person_json`.
    - `DELETE /api/people/<int>` → 204, or 404 `{"error":"not found"}`.
    - `GET /` and static files from `web_dir`.

- [ ] **Step 1: Write the failing integration tests.** The fixture starts the app with `run_async()` on a free port, calls `wait_for_server_start()`, and uses `SqliteStore(":memory:")`. The client is `ix::HTTPClient`, with a small helper that builds multipart bodies.

```cpp
TEST(Api, ListStartsEmpty)          // GET → 200, []
TEST(Api, EnrollAndList)            // POST name=A, a_1..a_3 → 201 {name:"A",samples:3}; GET → 1 item
TEST(Api, UnicodeNameRoundTrips)    // name u8"Zoë \"Z\" O'Neil" → GET returns identical name
TEST(Api, BlankNameIs400)           // name "   " → 400
TEST(Api, TooFewImagesIs400)        // 2 images → 400
TEST(Api, NoFaceImageIs422)         // a_1, noface, a_2 → 422, image_index 1
TEST(Api, GarbageImageIs400)        // bytes "notanimage" as image 0 → 400, image_index 0
TEST(Api, DeleteAndMissing)         // DELETE id → 204; again → 404
TEST(Api, ServesIndex)              // GET / → 200, body contains "<video" (uses a temp web_dir holding a stub index.html)
```

- [ ] **Step 2: Run them and see them fail.** Then implement `routes.cpp` and `main.cpp` (`main` builds Options → Detector/Embedder/SqliteStore → FaceEngine → `register_routes` → `app.port(o.port).multithreaded().run()`). Run the tests again and see them pass.
- [ ] **Step 3: Manual smoke test.** `build\server\face_server.exe` starts, and `curl http://localhost:8080/api/people` gives `[]`.
- [ ] **Step 4: Commit** `server: REST people API`

---

### Task 6: WebSocket recognition and end-to-end test

**Files:**
- Modify: `server/routes.cpp` (add `/ws/recognize`)
- Test: `tests/e2e/ws_test.cpp` (built into `integration_tests`)

**Interfaces:**
- Consumes: `parse_frame`, `results_json`, `bad_frame_json`, `FaceEngine::recognize`.
- Produces: the WS route `/ws/recognize`. On a binary message: parse → `cv::imdecode` → recognize → send text. A parse or decode failure → `bad_frame_json`. Text messages are ignored.

- [ ] **Step 1: Write the failing tests.** The client is `ix::WebSocket`. Enroll A and B through the API first.

```cpp
TEST(Ws, RecognizesStream)     // send frames a_4 (id 1), b_4 (id 2), c_1 (id 3), noface (id 4) in order, awaiting each reply →
                               // replies have frame_id 1..4; names "A","B","Unknown"; id 4 faces == []
                               // and each box centre lies within the box Detector reports for that image ±10px
TEST(Ws, BadFrameKeepsConnection) // send id 9 + "garbage" → {"frame_id":9,"error":"bad_frame"}; then a_4 as id 10 → name "A"
TEST(Ws, ShortMessage)         // 2-byte message → {"frame_id":0,"error":"bad_frame"}, connection still open
```

- [ ] **Step 2: Run them and see them fail.** Implement, then run again and see them pass.
- [ ] **Step 3: Commit** `server: WebSocket recognition with e2e tests`

---

### Task 7: Web frontend

**Files:**
- Create: `web/index.html`, `web/app.js`, `web/style.css`, `docs/manual-test.md`

**Interfaces:**
- Consumes: the REST and WS contracts from Tasks 5 and 6.

- [ ] **Step 1: Build the page.**
  - Layout: video (640×480) with an absolutely positioned overlay canvas on the left, and a People panel on the right.
  - Status line: connection state and FPS (round-trips per second, averaged over 1 s).
- [ ] **Step 2: Build the frame loop in `app.js`.**
  - Draw the video to a hidden 640×480 canvas, then `toBlob('image/jpeg', 0.7)`, then send `Uint32(frame_id, little-endian) + JPEG` as an ArrayBuffer.
  - Send the next frame only after the reply for the current `frame_id` arrives (or after a 2 s timeout).
  - Draw a green `#22c55e` box with the name and score for known faces, and an amber `#f59e0b` box with "Unknown" otherwise. Scale boxes from 640×480 to the displayed size.
  - On close: show "Reconnecting…" and retry after 0.5 s, 1 s, 2 s and 4 s (capped).
  - If `getUserMedia` is denied: a message explaining how to allow camera access for localhost.
- [ ] **Step 3: Build the People panel.**
  - The list comes from `GET /api/people`, with a delete button per person (confirm first).
  - "Add person" has a name field, "Capture snapshot" (up to 5, shown as thumbnails, each removable) and a file picker.
  - "Save" posts multipart, then refreshes the list. Server errors show inline (for example "Photo 2: no face found", using `image_index + 1`).
- [ ] **Step 4: Write `docs/manual-test.md`** as a checklist:
  - The camera prompt appears.
  - Enroll yourself with 5 snapshots, and your name box appears.
  - A second person shows "Unknown".
  - Delete yourself, and your box shows "Unknown" within 1 s.
  - Stop the server, and the page shows "Reconnecting…". Restart it, and the page resumes.
  - Deny the camera, and the help message appears.
  - Leave it running for 2 minutes, and the lag doesn't grow.
- [ ] **Step 5: Run through the checklist yourself** with `face_server` running, at `http://localhost:8080`.
- [ ] **Step 6: Commit** `web: live webcam page with people panel`

---

### Task 8: CI, architecture doc and README

**Files:**
- Create: `.github/workflows/ci.yml`, `docs/architecture.md`
- Modify: `README.md`

- [ ] **Step 1: Write `ci.yml`.**
  - Matrix of `ubuntu-latest` and `windows-latest`. Use `lukka/run-vcpkg` with the binary cache, and cache `models/` keyed on the script hash.
  - Steps: `python scripts/download_models.py`, `cmake --preset default`, `cmake --build --preset default`, then `ctest --preset default --output-on-failure` with `FACECORE_REQUIRE_MODELS=1`.
  - Add a Linux preset or condition if MSVC-specific settings are needed.
- [ ] **Step 2: Push the branch and check CI.** Expected: both jobs green, with 0 skipped tests in the log.
- [ ] **Step 3: Write `docs/architecture.md`.** A Mermaid component diagram (browser, Crow routes, FaceEngine, Detector/Embedder/Matcher, SqliteStore) and a sequence diagram for one frame. Also cover the threading and locking notes, the privacy choice (embeddings only), and why OpenCV is used without MediaPipe.
- [ ] **Step 4: Write the README.** Include:
  - The CI badge and a one-line pitch.
  - A placeholder for the demo GIF, which the owner records.
  - The architecture diagram, or a link to it.
  - Windows setup from Task 0 Step 1, plus the Linux equivalent.
  - Build, run and test commands.
  - The API summary.
  - Fixture credits (a link to `tests/fixtures/LICENSE.md`) and model licenses (Apache-2.0).
- [ ] **Step 5: Commit** `docs: README, architecture, CI`
