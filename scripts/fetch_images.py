"""Download the sample images used for tests and results into ../images.

Every image here is public domain, CC0, or MIT-licensed, so they are safe to
commit. Sources and licences are listed below and in images/SOURCES.md.

Usage:  python scripts/fetch_images.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"

SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data"
UPSTREAM = "https://raw.githubusercontent.com/freshleafmedia/autofocus/master/tests/assets"

# filename -> (url, licence / credit)
IMAGES: dict[str, tuple[str, str]] = {
    # Test images from the original PHP project (MIT licence, Freshleaf Media)
    "owl.jpg":       (f"{UPSTREAM}/owl.jpg",   "MIT, from freshleafmedia/autofocus test suite"),
    "bench.jpg":     (f"{UPSTREAM}/bench.jpg", "MIT, from freshleafmedia/autofocus test suite"),
    "bike.jpg":      (f"{UPSTREAM}/bike.jpg",  "MIT, from freshleafmedia/autofocus test suite"),
    # scikit-image sample data (v0.22.0)
    "astronaut.png": (f"{SKIMAGE}/astronaut.png", "Public domain, NASA (Eileen Collins)"),
    "camera.png":    (f"{SKIMAGE}/camera.png",    "CC0, photographer Lav Varshney"),
    "chelsea.png":   (f"{SKIMAGE}/chelsea.png",   "CC0, photographer Stefan van der Walt"),
    "coffee.png":    (f"{SKIMAGE}/coffee.png",    "CC0, photographer Rachel Michetti"),
    "rocket.jpg":    (f"{SKIMAGE}/rocket.jpg",    "Public domain, SpaceX (DSCOVR launch)"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    IMAGES_DIR.mkdir(exist_ok=True)
    failed = 0
    for name, (url, credit) in IMAGES.items():
        dest = IMAGES_DIR / name
        if dest.exists() and not args.force:
            print(f"skip   {name} (exists)")
            continue
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                dest.write_bytes(resp.read())
            print(f"ok     {name}  [{credit}]")
        except Exception as e:  # noqa: BLE001 - report and continue with the rest
            failed += 1
            print(f"FAILED {name}: {e}", file=sys.stderr)

    lines = ["# Image sources", "", "| File | Licence / credit | Source |", "|---|---|---|"]
    lines += [f"| `{n}` | {c} | {u} |" for n, (u, c) in IMAGES.items()]
    (IMAGES_DIR / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
