# Face-Detection: webcam behavior monitoring (C++)

A real-time C++20 pipeline that estimates **drowsiness, sleep, slumped posture, inactivity and
absence** from whole-body keypoints (face + body + hands) over time.

Core rule: models produce keypoints, pure functions produce metrics, and a temporal state machine
produces states. No state is ever decided from a single frame or from the face alone.

> **Status.** The deterministic core (features, temporal windows, calibration, fusion and state
> machine, tracking, smoothing, config, JSONL events, replay) is implemented and tested. The
> **live webcam path is not implemented yet**: capture, the image quality gate and the ONNX pose
> estimator adapter (RTMW whole-body) are the next step. Today you run the system on recorded
> keypoint traces with `bcv_replay`.

## States

| State | Meaning (what is measured) | Main evidence |
|---|---|---|
| `unknown` | Not enough evidence; never a guess | Calibrating, bad image, low keypoint confidence, timestamp gap |
| `absent` | Nobody in view for `absent_dwell_ms` | No tracked person |
| `alert` | None of the below | |
| `inactive` | Body **and** hands nearly still, sustained | Motion energy, hand activity |
| `slumped` | Trunk/neck collapse **and** head down, sustained | Neck shortening / trunk angle vs. baseline, head-down ratio |
| `drowsy` | At least two drowsiness signals | PERCLOS, yawns, nods, long blinks, microsleeps |
| `asleep` | Eyes closed **and** body still, sustained; or (eyes hidden) head drop + slump + stillness | Eye closure, motion |

Priority when several apply: asleep > drowsy > slumped > inactive > alert. Each state has enter
and exit thresholds (hysteresis) and a dwell time. Every event carries the metric values that
caused it.

## Architecture

```
 keypoints (replay today; webcam + ONNX next)
      |
 [4] Tracking      IoU tracker, sticky primary person, One-Euro smoothing    src/tracking
 [5] Features      EAR, MAR, trunk angle, head-down, neck ratio, motion      src/features (pure)
 [6] Temporal      time-weighted windows, per-person calibration, events    src/temporal
 [7] Fusion + FSM  scores 0..1, hysteresis, dwell, Unknown                   src/fusion
 [8] Sinks         JSONL events                                              src/sinks
```

Stages 4-8 are single-threaded and deterministic: all time comes from frame timestamps, so tests
never sleep and irregular frame rates are handled.

## Build

Requirements: CMake >= 3.25, Ninja, a C++20 compiler (GCC 11+, Clang 14+, MSVC 19.3x+).
Dependencies (yaml-cpp, nlohmann/json, GoogleTest) are fetched at configure time, pinned by tag.

```bash
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
```

Other presets: `release`, `asan` (ASan + UBSan), `coverage` (gcov, GCC/Clang).

On Windows, from any shell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 -BuildDir $env:TEMP\bcv-dev
```

`-BuildDir` keeps paths under MSVC's 260-character limit when the checkout path is long.
If Windows **Smart App Control** is on, it blocks locally built unsigned test binaries; use
`-BuildOnly` and rely on CI to run the tests.

## Run (replay)

```bash
build/dev/bcv_replay --input trace.jsonl --config config/default.yaml --output events.jsonl
```

Input, one frame per line (COCO-WholeBody order, 133 keypoints, pixel coordinates):

```json
{"ts_ms": 0, "quality_ok": true, "people": [{"kp": [[x, y, score], ...]}]}
```

Output, one event per state change:

```json
{"ts_ms":41200,"track_id":1,"from":"alert","state":"slumped","label":"slumped","metrics":{"slump":0.98,"head_down":0.91,"neck_drop":0.31,...}}
```

## Configure

All thresholds live in [`config/default.yaml`](config/default.yaml). The loader is strict:
unknown keys, wrong types, negative durations, out-of-range scores and inverted hysteresis all
fail with an error naming the key.

Posture thresholds are relative to a per-person baseline taken from the first
`calibration.duration_ms` (30 s) of normal sitting. The state is `unknown` during calibration.

## Tests

| Level | Covers |
|---|---|
| Unit: features | known geometry, zero-length vectors, NaN, low confidence, mirrored input, scale invariance |
| Unit: temporal | empty window, irregular FPS, timestamp gaps, exact boundary, interrupted calibration, blink/yawn/nod detectors |
| Unit: FSM | every state, both sides of thresholds, hysteresis, dwell boundaries, flicker rejection, Unknown entry/exit, gaps |
| Unit: config | missing file, wrong type, negative duration, unknown key, malformed YAML |
| Unit: sinks / replay IO | JSON schema, escaping, invalid UTF-8, unwritable path, malformed traces |
| Replay scenarios | alert, asleep, drowsy, slumped, inactive, person leaves/returns, two people, and negatives: reading, typing, looking at the keyboard, laughing, yawning alone, drinking, mask, glasses, hat |

CI (GitHub Actions) runs the suite on Ubuntu and macOS, an ASan + UBSan build, line-coverage gates
(>= 90% for features/temporal/fusion, >= 80% overall) and clang-format.

## Known limitations

- **No live camera path yet.** Capture, quality gate and the ONNX pose adapter are not written.
  Models (e.g. RTMW whole-body, YuNet) must be chosen, license-checked, pinned with checksums in
  `models/manifest.json` and their real tensor shapes inspected before the adapter is written.
- **Synthetic tests are not evidence of real-world accuracy.** All scenario tests use generated
  keypoints. Thresholds have not been tuned or validated on real recordings, and no per-state
  precision/recall has been measured yet.
- Head pitch is a 2-D proxy (nose drop relative to the ear line, in shoulder widths), not a 3-D
  head pose. Forward-head posture and recline need a side view and are not implemented.
- Desk webcams often do not see the hips; slump then relies on neck shortening and head-down.
- Phone use, off-task gaze, arms-crossed, fall detection and sedentary-duration metrics from the
  design catalogue are not implemented.
- One monitored person at a time (the primary track); others are tracked but ignored.

## Privacy and legal

- The outputs describe posture and activity. "Sulking" and "lazy" are judgments about mood and
  character that this system does not measure. Display labels can be mapped in config, but keep
  the measured names in anything that is stored or acted on.
- The **EU AI Act, Art. 5(1)(f)** prohibits emotion-recognition systems in workplaces and schools
  except for medical or safety reasons. **GDPR** and **Illinois BIPA** impose consent and notice
  requirements for camera and biometric data. Get legal review before any employee- or
  student-facing deployment.
- Intended defaults: on-device processing only, no frame storage, no face recognition or identity
  matching, and a visible "camera active" indicator in the live app.
