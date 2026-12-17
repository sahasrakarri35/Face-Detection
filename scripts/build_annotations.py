"""Turn compiler errors in a build log into GitHub Actions error annotations."""
import re
import sys

PAT = re.compile(r"^(?P<file>[^\s:][^:]*):(?P<line>\d+):(?:(?P<col>\d+):)? (?:fatal )?error: (?P<msg>.*)$")

def main(path: str) -> int:
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    n = 0
    for i, line in enumerate(lines):
        m = PAT.match(line)
        if not m:
            continue
        ctx = "%0A".join(l.replace("%", "%25") for l in lines[i + 1:i + 6])
        f = m.group("file").split("Face-Detection/Face-Detection/")[-1]
        print(f"::error file={f},line={m.group('line')},title=compile::{m.group('msg').replace('%', '%25')}%0A{ctx}")
        n += 1
        if n >= 40:
            break
    if n == 0:
        tail = "%0A".join(l.replace("%", "%25") for l in lines[-40:])
        print(f"::error title=build log tail::{tail}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
