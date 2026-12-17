# Architecture

The browser only captures video and draws boxes. Everything else (finding
faces, telling people apart and storing who is known) runs in one C++ process.

## Components

```mermaid
flowchart LR
  subgraph Browser["Browser (web/)"]
    cam["Webcam<br/>getUserMedia"] --> loop["app.js frame loop<br/>640x480 JPEG, 1 in flight"]
    loop --> overlay["Canvas overlay<br/>boxes + names"]
    panel["People panel<br/>add / delete"]
  end

  subgraph Server["face_server (C++17)"]
    ws["Crow WebSocket<br/>/ws/recognize"]
    rest["Crow REST<br/>/api/people"]
    static["Static files<br/>/ , /app.js ..."]
    engine["FaceEngine"]
    det["Detector<br/>YuNet (cv::FaceDetectorYN)"]
    emb["Embedder<br/>SFace (cv::FaceRecognizerSF)"]
    match["Matcher<br/>cosine, threshold 0.363"]
    store[("SqliteStore<br/>people + embeddings")]
  end

  loop -- "binary: frame_id + JPEG" --> ws
  ws -- "JSON: boxes, names, scores" --> overlay
  panel -- "multipart photos / DELETE" --> rest
  ws --> engine
  rest --> engine
  engine --> det --> emb --> match
  engine <--> store
```

| Part | Where | Job |
|---|---|---|
| `facecore` library | `core/` | Detection, embedding, matching, storage. No HTTP. |
| `face_server` | `server/` | Crow routes plus `main()` that wires the engine together. |
| Web page | `web/` | Plain HTML/CSS/JS, no build step. |
| Tests | `tests/` | Unit (no models), model tests (real ONNX models), integration and e2e (in-process server). |

## One frame

```mermaid
sequenceDiagram
  participant B as Browser
  participant W as /ws/recognize
  participant E as FaceEngine
  participant D as Detector
  participant M as Embedder + Matcher
  B->>W: [frame_id u32 LE][JPEG bytes]
  W->>W: parse_frame, imdecode
  W->>E: recognize(frame)
  E->>D: detect (downscaled to <= 640 px)
  D-->>E: boxes + 5 landmarks
  E->>M: align, 128-d embedding, best cosine match
  M-->>E: name or "Unknown", score
  E-->>W: results
  W-->>B: {"frame_id":n,"faces":[{x,y,w,h,name,score}]}
  Note over B: draw boxes, then send the next frame
```

The page keeps at most one frame in flight, so a slow machine lowers the
frame rate instead of building a queue. If no reply arrives in 5 s the page
reconnects rather than sending more frames on top of a stuck one, so a
server that falls behind is never handed a growing backlog. A frame that
cannot be decoded gets `{"frame_id":n,"error":"bad_frame"}` and the
connection stays open.

## Threading and locking

Crow runs a thread pool (`multithreaded()`), so several requests can reach
`FaceEngine` at once.

- **`net_mutex_`** serializes the two OpenCV DNN nets. They hold per-call
  state and are not safe to run concurrently.
- **`std::shared_mutex`** guards the in-memory gallery and the store.
  Matching a frame takes a shared lock, so many frames can match at once.
  Adding or deleting a person takes the exclusive lock, writes SQLite, and
  reloads the gallery before releasing it, so a frame never sees a
  half-updated list.
- Detection and embedding for a new person happen before the exclusive
  lock is taken, so enrolling never blocks recognition for long.

## Privacy

Only names and 128-number face embeddings are stored (`data/people.db`).
Photos sent to `/api/people` and webcam frames are processed in memory and
dropped. An embedding can't be turned back into a photo. Deleting a person
deletes their embeddings (`ON DELETE CASCADE`).

## Why OpenCV and no MediaPipe

OpenCV 4.8+ ships both models this app needs as first-class APIs:
`FaceDetectorYN` (YuNet) for detection with landmarks, and
`FaceRecognizerSF` (SFace) for alignment and embeddings. MediaPipe's C++
API detects faces but doesn't recognize who they are. It would also add a
Bazel build next to CMake and a second inference runtime for no gain.
Both models are small (about 0.2 MB and 37 MB), Apache-2.0, and run on the CPU.

## Matching rule

Embeddings are L2-normalized. A face matches the known person with the
highest cosine similarity when that similarity is at least **0.363**, SFace's
published threshold (`--threshold` overrides it). Otherwise the face is
"Unknown". Each person needs 3 to 10 photos, and each photo must contain
exactly one face.
