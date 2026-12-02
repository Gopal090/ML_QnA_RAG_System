"""Download the knowledge-base book into data/.

The book is 'Dive into Deep Learning' (Zhang, Lipton, Li, Smola), released under
CC BY-SA 4.0: https://github.com/d2l-ai/d2l-en/blob/master/LICENSE
The PDF is deliberately NOT stored in this repository; run this script to fetch it.
"""

import sys
import urllib.request
from pathlib import Path

URL = "https://d2l.ai/d2l-en.pdf"
DEST = Path(__file__).resolve().parents[1] / "data" / "d2l-en.pdf"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 10_000_000:
        print(f"Already downloaded: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return 0

    print(f"Downloading {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(DEST, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)

    with open(DEST, "rb") as f:
        if f.read(5) != b"%PDF-":
            DEST.unlink()
            print("Download did not return a PDF.", file=sys.stderr)
            return 1
    print(f"Saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
