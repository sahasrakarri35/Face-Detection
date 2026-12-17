"""Run gcovr and enforce line coverage: >=90% for features/temporal/fusion, >=80% overall."""
import json
import subprocess
import sys

def main(build_dir: str) -> int:
    report = subprocess.run(
        ["gcovr", "-r", ".", "--object-directory", build_dir, "--filter", "src/",
         "--json-summary", "-", "--json-summary-pretty"],
        check=True, capture_output=True, text=True).stdout
    data = json.loads(report)
    groups = {"src/features/": [0, 0], "src/temporal/": [0, 0], "src/fusion/": [0, 0]}
    for f in data["files"]:
        for prefix, acc in groups.items():
            if f["filename"].startswith(prefix):
                acc[0] += f["line_covered"]
                acc[1] += f["line_total"]
    ok = True
    total = data["line_percent"]
    print(f"overall: {total:.1f}%")
    if total < 80.0:
        print(f"::error title=coverage::overall line coverage {total:.1f}% < 80%")
        ok = False
    for prefix, (cov, tot) in groups.items():
        pct = 100.0 * cov / tot if tot else 100.0
        print(f"{prefix}: {pct:.1f}%")
        if pct < 90.0:
            print(f"::error title=coverage::{prefix} line coverage {pct:.1f}% < 90%")
            ok = False
    for f in data["files"]:
        print(f"  {f['filename']}: {f['line_percent']:.1f}%")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
