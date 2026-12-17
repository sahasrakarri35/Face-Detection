"""Turn a ctest JUnit report into GitHub Actions error annotations."""
import sys
import xml.etree.ElementTree as ET

def main(path: str) -> int:
    root = ET.parse(path).getroot()
    failed = 0
    for case in root.iter("testcase"):
        for tag in ("failure", "error"):
            node = case.find(tag)
            if node is None:
                continue
            failed += 1
            text = (node.get("message") or "") + "\n" + (node.text or "")
            out = case.find("system-out")
            if out is not None and out.text:
                text += "\n" + out.text
            msg = text.strip().replace("%", "%25").replace("\r", "").replace("\n", "%0A")
            print(f"::error title={case.get('name')}::{msg[:3000]}")
    print(f"{failed} failing test(s)")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
