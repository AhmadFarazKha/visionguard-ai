"""Download the openly licensed Pexels sample photos used in the demo.

All photos are under the Pexels License (free to use, attribution appreciated):
https://www.pexels.com/license/  —  see assets/samples/SOURCES.md for credits.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

SAMPLES = {
    "site_workers_ppe.jpg": 10202856,    # workers in hard hats + vests
    "engineers_site.jpg": 8961007,       # two engineers in hard hats (one vest)
    "workers_roof.jpg": 4956920,         # group in safety gear on a structure
    "site_workers_no_ppe.jpg": 16633215,  # workers without PPE
    "workers_bricklaying.jpg": 12095723,  # bricklaying, no hard hats/vests
}
DEST_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"


def main() -> int:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for filename, photo_id in SAMPLES.items():
        dest = DEST_DIR / filename
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"Already present: {filename}")
            continue
        url = (f"https://images.pexels.com/photos/{photo_id}/"
               f"pexels-photo-{photo_id}.jpeg?auto=compress&cs=tinysrgb&w=1280")
        print(f"Downloading {filename} (Pexels photo {photo_id})")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "VisionGuardAI/1.0"})
            with urllib.request.urlopen(request) as response, dest.open("wb") as fh:
                while chunk := response.read(1024 * 256):
                    fh.write(chunk)
            print(f"  saved {dest.stat().st_size / 1024:.0f} KB")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures += 1
            print(f"  FAILED: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
