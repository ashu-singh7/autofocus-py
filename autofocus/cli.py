from __future__ import annotations

import argparse

import cv2

from .detector import FocalPointDetector, crop_to_focus


def _size(value: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like WIDTHxHEIGHT, e.g. 300x300")
    if w < 1 or h < 1:
        raise argparse.ArgumentTypeError("width and height must be positive")
    return w, h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autofocus", description="Find the focal point of an image.")
    ap.add_argument("image")
    ap.add_argument("--segment-size", type=int, default=20)
    ap.add_argument("--debug", metavar="OUT.jpg", help="write heat-map debug image")
    ap.add_argument("--crop", nargs=2, metavar=("WxH", "OUT.jpg"),
                    help="write a WxH crop centred on the focal point")
    args = ap.parse_args(argv)

    crop_size = None
    if args.crop:
        try:
            crop_size = _size(args.crop[0])
        except argparse.ArgumentTypeError as e:
            ap.error(str(e))

    img = cv2.imread(args.image)
    if img is None:
        ap.error(f"could not read {args.image}")

    det = FocalPointDetector(args.segment_size)
    p = det.get_point(img)
    print(f"x={p.x} y={p.y}")

    if args.debug:
        cv2.imwrite(args.debug, det.debug(img))
        print(f"debug image -> {args.debug}")

    if crop_size:
        w, h = crop_size
        cv2.imwrite(args.crop[1], crop_to_focus(img, p, w, h))
        print(f"crop -> {args.crop[1]}")

    return 0
