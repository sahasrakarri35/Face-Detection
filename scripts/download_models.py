#!/usr/bin/env python3
"""Download the YuNet and SFace ONNX models from opencv_zoo into models/.

Each file is checked against the SHA-256 published in opencv_zoo's Git LFS
pointers. Files already present with the right hash are left alone.

Usage: python3 scripts/download_models.py [target_dir]
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "models"
    target.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, (url, expected) in MODELS.items():
        dest = target / name
        if not (dest.exists() and sha256(dest) == expected):
            print(f"Downloading {name} ...", flush=True)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
        actual = sha256(dest)
        if actual == expected:
            print(f"OK {name}")
        else:
            print(f"BAD HASH {name}: expected {expected}, got {actual}")
            dest.unlink()
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
