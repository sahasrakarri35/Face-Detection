#!/usr/bin/env python3
"""Fetch the test fixture photos from Wikimedia Commons and write their credits.

Downloads an 800 px wide rendition of each file into tests/fixtures/ and
regenerates tests/fixtures/LICENSE.md from Commons metadata. Only public
domain or CC BY / CC BY-SA files are accepted. The fixtures are committed,
so this script only needs re-running to change them.

Usage: python scripts/fetch_fixtures.py
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "face-detection-fixture-fetcher/0.1"}
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

# fixture name -> Commons file title
FIXTURES = {
    # Person A: Barack Obama
    "a_1.jpg": "File:President Barack Obama.jpg",
    "a_2.jpg": "File:Official portrait of Barack Obama.jpg",
    "a_3.jpg": "File:President-elect Barack Obama, headshot.jpg",
    "a_4.jpg": "File:Barack Obama Senate portrait crop.jpg",
    # Person B: Joe Biden
    "b_1.jpg": "File:Joe Biden presidential portrait.jpg",
    "b_2.jpg": "File:Joe Biden official portrait 2013.jpg",
    "b_3.jpg": "File:Joe Biden official portrait crop.jpg",
    "b_4.jpg": "File:Joe Biden portrait 2021.jpg",
    # Person C (neither A nor B): Kamala Harris
    "c_1.jpg": "File:Kamala Harris Vice Presidential Portrait.jpg",
    # Several faces: Apollo 11 crew
    "group.jpg": "File:Apollo 11 Crew.jpg",
    # No faces
    "noface.jpg": "File:The Earth seen from Apollo 17.jpg",
}

ALLOWED = re.compile(r"^(public domain|cc[- ]by(-sa)? [0-9.]+)$", re.I)


def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(6):
        try:
            return urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("unreachable")


def info(title: str) -> dict:
    q = urllib.parse.urlencode({
        "action": "query", "format": "json", "titles": title, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 800,
    })
    data = json.loads(get("https://commons.wikimedia.org/w/api.php?" + q))
    page = next(iter(data["query"]["pages"].values()))
    return page["imageinfo"][0]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, title in FIXTURES.items():
        ii = info(title)
        md = ii["extmetadata"]
        lic = strip_tags(md.get("LicenseShortName", {}).get("value", ""))
        if not ALLOWED.match(lic):
            print(f"REJECT {name}: license {lic!r}")
            return 1
        author = strip_tags(md.get("Artist", {}).get("value", "unknown"))
        (OUT / name).write_bytes(get(ii["thumburl"]))
        rows.append((name, ii["descriptionurl"], author, lic))
        print(f"OK {name} ({lic})")
        time.sleep(3)

    lines = [
        "# Test fixture credits",
        "",
        "Photos of public figures from Wikimedia Commons, downscaled to 800 px wide",
        "by `scripts/fetch_fixtures.py`. Each is public domain or under the license shown.",
        "",
        "| File | Source | Author | License |",
        "|---|---|---|---|",
    ]
    lines += [f"| {n} | {u} | {a.replace('|', '/')} | {l} |" for n, u, a, l in rows]
    (OUT / "LICENSE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
