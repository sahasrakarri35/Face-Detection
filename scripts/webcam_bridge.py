"""Windows webcam -> MJPEG over HTTP, for bcv_live running inside WSL2.

WSL2 cannot open a Windows webcam directly, so this script reads the camera with OpenCV on
Windows and serves the newest frame as an MJPEG stream that bcv_live opens like a video URL.

    py -m pip install opencv-python
    py scripts/webcam_bridge.py                 # camera 0, WSL adapter address, port 8090
    py scripts/webcam_bridge.py --synthetic     # moving test pattern, no camera
    py scripts/webcam_bridge.py --image p.jpg   # a still image with sensor-like noise

Privacy: by default the server binds only to the Windows side of the WSL virtual network
adapter, so it is not reachable from your LAN. Frames are never written to disk. The camera is
released when the script exits (Ctrl+C).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BOUNDARY = b"bcvframe"


def wsl_adapter_address() -> str | None:
    """IPv4 address of the Windows side of the WSL virtual adapter, if there is one."""
    cmd = [
        "powershell", "-NoProfile", "-Command",
        "(Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias 'vEthernet (WSL*)' "
        "-ErrorAction SilentlyContinue | Select-Object -First 1).IPAddress",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


class LatestFrame:
    """Holds the newest JPEG; readers block until a newer one arrives."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self.closed = False

    def put(self, jpeg: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._cond.notify_all()

    def wait_newer(self, seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > seq or self.closed, timeout)
            return self._seq, self._jpeg

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()


def synthetic_frames(width: int, height: int):
    t0 = time.monotonic()
    while True:
        t = time.monotonic() - t0
        img = np.full((height, width, 3), 40, np.uint8)
        x = int((np.sin(t) * 0.4 + 0.5) * width)
        cv2.circle(img, (x, height // 2), 40, (0, 200, 255), -1)
        cv2.putText(img, f"bcv synthetic {t:6.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        yield True, img
        time.sleep(1 / 30)


def image_frames(path: str, width: int, height: int):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read image {path}")
    img = cv2.resize(img, (width, height))
    rng = np.random.default_rng(0)
    while True:
        # Sensor-like noise so the frame is not byte-identical (the quality gate flags frozen video).
        noise = rng.integers(-3, 4, img.shape, dtype=np.int16)
        yield True, np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        time.sleep(1 / 30)


def camera_frames(index: int, width: int, height: int, fps: int):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {index} (is another app using it?)")
    try:
        while True:
            yield cap.read()
    finally:
        cap.release()


def capture_loop(frames, latest: LatestFrame, quality: int) -> None:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    failures = 0
    for ok, img in frames:
        if latest.closed:
            break
        if not ok or img is None:
            failures += 1
            if failures > 50:
                print("camera stopped delivering frames", file=sys.stderr)
                break
            time.sleep(0.02)
            continue
        failures = 0
        ok, buf = cv2.imencode(".jpg", img, params)
        if ok:
            latest.put(buf.tobytes())
    latest.close()


def make_handler(latest: LatestFrame):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per client instead
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200 if not latest.closed else 503)
                self.end_headers()
                self.wfile.write(b"ok\n" if not latest.closed else b"closed\n")
                return
            if self.path != "/stream.mjpg":
                self.send_error(404)
                return
            print(f"client connected: {self.client_address[0]}")
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while not latest.closed:
                    seq, jpeg = latest.wait_newer(seq)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                     + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            print(f"client disconnected: {self.client_address[0]}")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--host", help="bind address (default: the WSL adapter address)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--synthetic", action="store_true", help="test pattern instead of a camera")
    ap.add_argument("--image", help="stream a still image instead of a camera (testing)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    host = args.host or wsl_adapter_address()
    if not host:
        print("could not find the WSL adapter address; pass --host explicitly", file=sys.stderr)
        return 1

    latest = LatestFrame()
    if args.image:
        frames = image_frames(args.image, args.width, args.height)
    elif args.synthetic:
        frames = synthetic_frames(args.width, args.height)
    else:
        frames = camera_frames(args.camera, args.width, args.height, args.fps)
    threading.Thread(target=capture_loop, args=(frames, latest, args.quality),
                     daemon=True).start()

    server = ThreadingHTTPServer((host, args.port), make_handler(latest))
    server.daemon_threads = True
    source = (f"image {args.image}" if args.image else
              "synthetic pattern" if args.synthetic else f"camera {args.camera}")
    print(f"[CAMERA ACTIVE] streaming {source} at http://{host}:{args.port}/stream.mjpg "
          "(Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        latest.close()
        server.server_close()
        print("camera released")
    return 0


if __name__ == "__main__":
    sys.exit(main())
