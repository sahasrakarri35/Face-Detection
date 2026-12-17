#!/usr/bin/env bash
# Downloads the models listed in models/manifest.json, verifies each archive's sha256 and
# extracts the ONNX file into models/. Re-running skips files that are already present.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - <<'PY'
import hashlib, json, os, sys, urllib.request, zipfile

manifest = json.load(open("models/manifest.json"))
os.makedirs("models/.cache", exist_ok=True)
for m in manifest["models"]:
    dest = os.path.join("models", m["file"])
    if os.path.exists(dest):
        print(f"ok      {dest}")
        continue
    archive = os.path.join("models/.cache", m["url"].rsplit("/", 1)[1])
    if not os.path.exists(archive):
        print(f"fetch   {m['url']}")
        urllib.request.urlretrieve(m["url"], archive + ".part")
        os.replace(archive + ".part", archive)
    h = hashlib.sha256()
    with open(archive, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != m["sha256"]:
        os.remove(archive)
        sys.exit(f"sha256 mismatch for {archive}: got {h.hexdigest()}, expected {m['sha256']}")
    with zipfile.ZipFile(archive) as z, z.open(m["archive_member"]) as src, open(dest + ".part", "wb") as out:
        out.write(src.read())
    os.replace(dest + ".part", dest)
    with zipfile.ZipFile(archive) as z:
        for member, name in m.get("extras", {}).items():
            with z.open(member) as src, open(os.path.join("models", name), "wb") as out:
                out.write(src.read())
    print(f"ready   {dest}")
PY
