"""Report clang-format diffs as annotations. GitHub shows at most 10 errors per step, so the
workflow calls this once per shard: format_annotations.py <shard> <shards> files..."""
import subprocess
import sys

def main() -> int:
    shard, shards = int(sys.argv[1]), int(sys.argv[2])
    files = sorted(sys.argv[3:])[shard::shards]
    bad = 0
    for f in files:
        src = open(f, encoding="utf-8").read()
        out = subprocess.run(["clang-format", f], capture_output=True, text=True, check=True).stdout
        if out == src:
            continue
        bad += 1
        diff = subprocess.run(["diff", "-U0", f, "-"], input=out, capture_output=True, text=True).stdout
        body = "\n".join(diff.splitlines()[2:])[:60000]
        body = body.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::error file={f},title=clang-format::{body}")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
