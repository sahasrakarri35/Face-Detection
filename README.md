# Face Recognition Web App

[![CI](https://github.com/sahasrakarri35/Face-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/sahasrakarri35/Face-Detection/actions/workflows/ci.yml)

Live face recognition in the browser, powered by a C++17 server: point your
webcam at someone you've added and a green box with their name follows their
face; anyone else gets an amber **Unknown** box.

<!-- Demo GIF: record the page, save it as docs/demo.gif, then uncomment the next line.
![Demo](docs/demo.gif)
-->

- **C++ does the work.** OpenCV's YuNet finds faces, SFace turns each face into a
  128-number embedding, and a cosine match against SQLite names it.
- **Streaming.** The page sends JPEG frames over a WebSocket, one at a time,
  and draws the boxes the server returns.
- **Private by design.** Only names and embeddings are stored, never photos.
- **Tested.** 77 GoogleTest cases cover unit logic, the real models, and the REST
  and WebSocket API end to end.

## How it works

```mermaid
flowchart LR
  cam[Webcam page] -- "frame_id + JPEG (WebSocket)" --> srv[Crow server]
  srv --> det[YuNet detect] --> emb[SFace embed] --> m[Cosine match]
  m <--> db[(SQLite: names + embeddings)]
  srv -- "boxes + names (JSON)" --> cam
  panel[People panel] -- "REST /api/people" --> srv
```

Details (sequence diagram, locking, privacy, why no MediaPipe) are in
[docs/architecture.md](docs/architecture.md).

## Build

You need CMake 3.21+, a C++17 compiler, Python 3 and
[vcpkg](https://github.com/microsoft/vcpkg). vcpkg builds OpenCV, Crow, SQLite,
nlohmann-json, GoogleTest and IXWebSocket from `vcpkg.json` on the first configure,
which takes 20–40 minutes once and is cached after that.

### Windows

```powershell
winget install --id Microsoft.VisualStudio.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Kitware.CMake
git clone https://github.com/microsoft/vcpkg C:\dev\vcpkg; C:\dev\vcpkg\bootstrap-vcpkg.bat
[Environment]::SetEnvironmentVariable("VCPKG_ROOT","C:\dev\vcpkg","User")
```

Open a new terminal, then build with the `default` preset as shown below.

> **Smart App Control:** if Windows Smart App Control is on, it may block the
> tools vcpkg downloads and the binaries you build. In that case, build
> under WSL instead (next section). It works the same, and the browser on
> Windows reaches the server at `http://localhost:8080`.

### Linux / WSL (Ubuntu)

```bash
sudo apt install build-essential cmake ninja-build pkg-config git curl zip unzip tar python3
git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh
export VCPKG_ROOT=~/vcpkg   # add to ~/.bashrc
```

Using your system's own libraries is also possible (`--preset system`, which looks in
`/usr` and `~/.local`). It needs OpenCV 4.8+ (`libopencv-dev` on Ubuntu 25.04+),
`libsqlite3-dev`, `nlohmann-json3-dev`, `libgtest-dev`, `libasio-dev`, and
[Crow](https://github.com/CrowCpp/Crow) v1.2 and
[IXWebSocket](https://github.com/machinezone/IXWebSocket) built from source.

### Build, test, run

```bash
python3 scripts/download_models.py     # fetches YuNet + SFace into models/ (SHA-256 checked)
                                       # on Windows: python scripts/download_models.py
cmake --preset default
cmake --build --preset default
ctest --preset default                 # 77 tests
```

Run from the repo root so the server finds `models/` and `web/`:

```bash
./build/server/face_server                      # Linux / WSL
.\build\server\Release\face_server.exe          # Windows
```

> **WSL with the repo on the Windows drive (`/mnt/c/...`):** SQLite can't lock
> files there ("database is locked"), so keep the database in WSL's own
> filesystem: `./build/server/face_server --db ~/face-data/people.db`.

Open <http://localhost:8080>, allow the camera, then use **Add person** to save
3–10 photos of someone (snapshots or uploads). Each photo must show only their
face.

| Flag | Default | |
|---|---|---|
| `--port N` | `8080` | HTTP and WebSocket port |
| `--models DIR` | `models/` | Where the ONNX models are |
| `--db FILE` | `data/people.db` | SQLite file (created if missing) |
| `--threshold F` | `0.363` | Cosine similarity needed to name a face |
| `--web DIR` | `web/` | Static files |
| `--bind ADDR` | `127.0.0.1` | Listen address; only this machine by default (`0.0.0.0` opens it to your network) |

A manual browser checklist is in [docs/manual-test.md](docs/manual-test.md).

## API

| Method | Path | Body | Success | Errors |
|---|---|---|---|---|
| `GET` | `/api/people` | | `200` `[{"id","name","samples"}]` | |
| `POST` | `/api/people` | multipart: `name` + 3–10 `images` | `201` person | `400` `{"error","image_index"?}`, e.g. `"no face found"` / `"more than one face found"` |
| `DELETE` | `/api/people/{id}` | | `204` | `404` |
| WS | `/ws/recognize` | binary: `frame_id` (u32 little-endian) + JPEG (max 4 MB) | text: `{"frame_id","faces":[{"x","y","w","h","name","score"}]}` | `{"frame_id","error":"bad_frame"}` (connection stays open) |

Requests from another website's page (a browser `Origin` that isn't this
server) get `403`, and WebSocket connections from them are refused.

## Project layout

```
core/     facecore library: detector, embedder, matcher, SQLite store, FaceEngine
server/   Crow routes and main()
web/      the webcam page (plain HTML/CSS/JS)
tests/    unit, model, integration and e2e tests, plus image fixtures
scripts/  model download and fixture fetch scripts
docs/     architecture, manual test checklist, design and plan
```

## Credits

- Face models from [OpenCV Zoo](https://github.com/opencv/opencv_zoo):
  YuNet (`face_detection_yunet_2023mar`) and SFace (`face_recognition_sface_2021dec`),
  both Apache-2.0.
- Test photos come from Wikimedia Commons and are public domain or CC BY. Authors and
  licenses are listed in [tests/fixtures/LICENSE.md](tests/fixtures/LICENSE.md).
- Libraries: [OpenCV](https://opencv.org), [Crow](https://crowcpp.org),
  [SQLite](https://sqlite.org), [nlohmann/json](https://github.com/nlohmann/json),
  [GoogleTest](https://github.com/google/googletest),
  [IXWebSocket](https://github.com/machinezone/IXWebSocket).
