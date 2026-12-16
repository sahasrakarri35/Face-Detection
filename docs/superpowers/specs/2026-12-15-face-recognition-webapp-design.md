# Face Recognition Web App: Design

Date: 2026-12-15
Status: draft, awaiting owner approval

## Intent

This is a portfolio project for the owner's GitHub (`sahasrakarri35/Face-Detection`). The app is a web page that opens your webcam. Every face in view gets a live box with the person's name, or "Unknown". You add people from the same page. The point is to show C++ computer-vision skill inside a clean, well-tested, full-stack design. That means a visitor to the repo should see three things:

1. A working demo (a GIF in the README).
2. A clear architecture.
3. Tests that actually run, in CI.

## Goals

- **Live labeling.** On localhost, boxes and names update at roughly 10 frames per second or better on a normal laptop CPU.
- **Enrollment from the page.** You type a name and capture 3–5 snapshots from the webcam (or upload photos), and the person is saved. You can list and delete people.
- **Unknown faces.** A face that doesn't match anyone well enough is labeled "Unknown".
- **All face work in C++.** Finding faces, computing face fingerprints and matching all run in the C++ server. The browser only captures frames and draws.
- **Visible architecture.** There's an architecture section in the README with a diagram, plus `docs/architecture.md`.
- **Automated tests at three levels.** Unit tests for the core, integration tests for the people store and the HTTP/WebSocket API, and an end-to-end test that streams real image frames through the server. CI runs them all on every push.
- **One documented build.** A fresh clone builds and runs by following the README.

## Non-goals

- User accounts, login, or multi-tenant use.
- Cloud deployment or scaling. It runs locally.
- GPU acceleration.
- Liveness or anti-spoofing checks (someone holding up a photo will be recognized).
- Mobile apps.
- MediaPipe.

## Anti-goals (failure even if it "works")

- Face detection or recognition done in JavaScript or Python. That defeats the portfolio point.
- Tests that need a real webcam, a GUI, or manual steps to pass.
- Real people's personal photos or face data committed to the public repo. This includes the owner's own photos and the runtime database.
- A demo that freezes or builds up lag over time, for example from a frame backlog.

## Constraints

- **Development machine:** Windows 11. It currently has Python 3 and git, but no C++ compiler, CMake, vcpkg or OpenCV. Toolchain setup is part of the work and must be documented in the README.
- **CI:** GitHub Actions.
- **Language:** C++17.
- **Libraries:** OpenCV 4.8+ with the `dnn` and `objdetect` modules (for `cv::FaceDetectorYN` and `cv::FaceRecognizerSF`).
- **Models:** from opencv_zoo, Apache-2.0.
  - YuNet `face_detection_yunet_2023mar.onnx` (~230 KB).
  - SFace `face_recognition_sface_2021dec.onnx` (~37 MB).
  - A script or CMake step downloads them and checks their SHA-256. They are not committed.
- **Browser:** must use `getUserMedia`, so the page is served from `http://localhost` (a secure context).

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Browser captures webcam frames and sends JPEGs over a WebSocket. The C++ server detects, recognizes and replies with JSON boxes and names. The browser draws on a canvas overlay. | Keeps all vision in C++, has clean testable layers, and works with any camera. Costs network bandwidth per frame, which is fine on localhost. |
| B | The C++ server opens the camera itself and streams MJPEG to the page. | Simplest, but the camera must be on the server machine. Visitors can't try it from their own browser, and it's harder to test. |
| C | Browser detects faces (MediaPipe JS) and C++ only recognizes crops. | Smoothest video, but moves detection out of C++ and shrinks the C++ part to fingerprint matching. |

The owner picked **A**, for the portfolio reason above. The owner also confirmed it should be a web page with a live webcam.

## Architecture

```
┌──────────── Browser (web/) ────────────┐        ┌──────────────── C++ server (Crow) ────────────────┐
│ <video> webcam → canvas → JPEG blob    │ WS bin │ /ws/recognize                                     │
│   one frame in flight at a time        │ ─────▶ │   decode JPEG → FaceEngine.recognize(frame)        │
│ overlay canvas draws boxes + names     │ ◀───── │   → JSON {frame_id, faces:[{box,name,score}]}      │
│                                        │  JSON  │                                                   │
│ People panel: list / add / delete      │  REST  │ /api/people  GET | POST | DELETE /{id}            │
└────────────────────────────────────────┘ ◀────▶ │ static files: web/                                │
                                                   └───────────────┬───────────────────────────────────┘
                                                                   │
                         ┌─────────────────── facecore (static library, no web code) ─────────────────┐
                         │ Detector   – wraps cv::FaceDetectorYN (YuNet): image → face boxes+landmarks │
                         │ Embedder   – wraps cv::FaceRecognizerSF (SFace): align+crop → 128-d vector  │
                         │ Matcher    – cosine similarity vs. stored vectors, threshold → name/Unknown │
                         │ PeopleStore (interface) ── SqliteStore (people, embeddings tables)          │
                         │ FaceEngine – composes the above; the only thing the server calls           │
                         └────────────────────────────────────────────────────────────────────────────┘
```

### Repository layout

```
CMakeLists.txt, vcpkg.json, CMakePresets.json
core/      include/facecore/*.hpp, src/*.cpp      → static lib "facecore"
server/    main.cpp, routes.cpp/.hpp              → executable "face_server"
web/       index.html, app.js, style.css          (plain HTML/JS, no framework, no build step)
models/    (gitignored) filled by scripts/download_models.(ps1|py)
tests/     unit/, integration/, e2e/, fixtures/
docs/      architecture.md, superpowers/specs/
.github/workflows/ci.yml
```

### Core behavior

- **Detector.** Runs YuNet on a BGR `cv::Mat` and returns boxes, landmarks and confidence.
  - Confidence threshold: 0.9. NMS: 0.3.
  - The input size is set from each frame's size.
- **Embedder.** Calls `alignCrop` using YuNet's landmarks, then `feature`, and returns an L2-normalized 128-float vector.
- **Matcher.**
  - Computes cosine similarity against every stored embedding.
  - A person's score is the best score among their embeddings.
  - The top person wins if their score is at least the threshold, else the face is "Unknown".
  - The threshold defaults to **0.363**, OpenCV's published SFace cosine threshold, and can be set by command-line flag.
  - The response always includes the score.
- **PeopleStore.** An interface with `add(name, embeddings) → id`, `list()`, `remove(id)` and `allEmbeddings()`.
  - It's backed by SQLite, in a `data/people.db` file that is gitignored.
  - It stores only names and embeddings. **No raw photos are kept.** That's better for privacy and makes the DB tiny.
  - An in-memory SQLite (`:memory:`) is used in tests.
  - Matching loads embeddings into memory and refreshes after each add or delete.
- **FaceEngine.** `recognize(Mat) → vector<Result{Rect box, string name, float score}>`.
  - Also `enroll(name, vector<Mat>)`. It checks that each image contains **exactly one** face, otherwise it fails and says which image was the problem.
  - Thread-safe for concurrent recognize calls. Add and delete take a write lock.

### API

- **`GET /api/people`** returns `[{id, name, samples}]`.
- **`POST /api/people`** takes a multipart form with `name` and `images[]` (3–10 JPEG/PNG files).
  - Success: `201 {id, name, samples}`.
  - Missing name, or fewer than 3 images: `400`.
  - An image without exactly one face: `422 {error, image_index}`.
  - Duplicate names are allowed, since two people can share a name. The UI shows the samples count.
- **`DELETE /api/people/{id}`** returns `204`, or `404` if there's no such person.
- **`WS /ws/recognize`**
  - The client sends a binary message: a 4-byte little-endian `frame_id` followed by JPEG bytes.
  - The server replies with text JSON: `{"frame_id":n,"faces":[{"x":..,"y":..,"w":..,"h":..,"name":"..","score":0.71}]}`.
  - A frame that fails to decode gets `{"frame_id":n,"error":"bad_frame"}`, and the connection stays open.
- **`GET /`** serves the `web/` static files.

### Frontend behavior

- The page asks for camera permission and shows the video at 640×480.
- It sends a JPEG at quality ~0.7 and **waits for the reply before sending the next frame**. That keeps one frame in flight, so lag can't pile up.
- The overlay canvas draws a green box with the name for known faces and an amber box with "Unknown" for unknown faces. The score is shown small next to the name.
- A small FPS counter shows round-trips per second.
- **People panel:**
  - Shows the list of people with a delete button for each.
  - "Add person" asks for a name, then offers "Capture snapshot" (takes up to 5 frames from the live video) or a file upload. "Save" posts to the API, and any errors (like "photo 2 has no face") show inline.
- If the WebSocket drops, the page shows "Reconnecting…" and retries with backoff.
- If camera permission is denied, the page explains how to allow it.

### Running

- `face_server --port 8080 --models models/ --db data/people.db --threshold 0.363`.
- The defaults are those values, so `face_server` with no flags works from the repo root.

## Testing

- **Unit tests (GoogleTest, `tests/unit`).**
  - Matcher math: identical vectors, orthogonal vectors, the threshold boundary, an empty store giving Unknown, and best-of-several embeddings.
  - SqliteStore CRUD against `:memory:`.
  - JSON serialization of results.
  - Parsing of the WS frame header.
- **Model tests (need the downloaded models).**
  - The Detector finds the right number of faces in fixture images, including 0, 1 and several faces.
  - Two photos of the same person score at or above the threshold, and photos of different people score below it.
- **Integration tests.** Start the Crow app in-process on a free port and use a real HTTP/WebSocket client.
  - Enroll person A from fixtures, then list them.
  - Check the error paths: 400 and 422.
  - Delete a person, and check the 404 for one that doesn't exist.
- **End-to-end test.** Enroll A and B, then stream a few fixture frames over the WebSocket. Check that each frame comes back with the right names and roughly the right box positions. Also check that a bad frame gets `bad_frame` and the connection survives.
- **Frontend.** There are no browser-automation tests, to keep the toolchain light. Instead, `docs/manual-test.md` has a short manual checklist. Any pure JS helper (for example, scaling boxes to the canvas size) lives in a small module and gets tested in the same way only if Node turns out to be available. That's the builder's call.
- **Fixtures (owner decided).** About 8–12 openly licensed photos of public figures from Wikimedia Commons (CC-BY, CC-BY-SA or public domain). They cover:
  - at least 3 photos each of two different people (A and B), for enrollment and for the same-person / different-person tests;
  - one photo of someone who is neither A nor B, for the Unknown case;
  - one group photo with several faces;
  - one image with no faces.

  `tests/fixtures/LICENSE.md` lists the source URL, author and license for each file. Never the owner's or other private people's photos.
- **CI.** GitHub Actions on `ubuntu-latest` and `windows-latest` with a vcpkg cache. It downloads the models (cached), builds, and runs `ctest`. The README shows a badge.

## Decided by the owner

- A web page with a live webcam, for their portfolio.
- Approach A.
- C++ with OpenCV. MediaPipe only "if required", and it isn't.
- Test fixtures may be openly licensed photos of public figures.

## Builder's calls (made in this doc; the owner can override)

- Crow for HTTP and WebSocket. SQLite through its C API or a thin wrapper. GoogleTest. vcpkg manifest mode with CMake presets. Plain HTML/JS frontend.
- YuNet with SFace, a cosine threshold of 0.363, and storing embeddings only.
- One frame in flight, 640×480 capture, JPEG quality 0.7.
- CI on both Linux and Windows.

## Left to the builder

- The exact class and file names inside `core/`, and the error-type design.
- The HTTP/WS client used in integration tests.
- The README wording and the demo GIF, which the owner records once it's running.
- Visual styling of the page, as long as it's clean and readable.
