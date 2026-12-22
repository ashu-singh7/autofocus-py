from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from autofocus import FocalPointDetector, Point, crop_to_focus
from autofocus.cli import main as cli_main

IMAGES = Path(__file__).resolve().parent.parent / "images"


def load(name: str) -> np.ndarray:
    path = IMAGES / name
    if not path.exists():
        pytest.skip(f"{name} missing - run scripts/fetch_images.py")
    img = cv2.imread(str(path))
    assert img is not None
    return img


# Expected points for this port. They are within roughly one segment of the PHP
# library's expectations (owl 178,325 / bench 283,157 / bike 262,178); the
# difference comes from Sobel vs ImageMagick edgeImage and the grid step fix.
@pytest.mark.parametrize("name, expected", [
    ("owl.jpg", Point(170, 330)),
    ("bench.jpg", Point(290, 150)),
    ("bike.jpg", Point(270, 150)),
    ("chelsea.png", Point(170, 150)),
    ("rocket.jpg", Point(330, 210)),
])
def test_focal_point_regression(name: str, expected: Point) -> None:
    p = FocalPointDetector().get_point(load(name))
    # Allow one segment of drift for differences between OpenCV builds.
    assert abs(p.x - expected.x) <= 20 and abs(p.y - expected.y) <= 20, p


def test_segments_tile_whole_image_without_gaps() -> None:
    img = load("owl.jpg")
    h, w = img.shape[:2]
    segments = FocalPointDetector(segment_size=23).get_segments(img)  # 23 doesn't divide evenly
    covered = np.zeros((h, w), np.uint8)
    for s in segments:
        covered[s.y:s.y + s.h, s.x:s.x + s.w] += 1
    assert (covered == 1).all()


def test_segments_sorted_best_first() -> None:
    segments = FocalPointDetector().get_segments(load("bench.jpg"))
    scores = [s.intensity for s in segments]
    assert scores == sorted(scores, reverse=True)


def test_point_inside_image_for_odd_sizes() -> None:
    rng = np.random.default_rng(0)
    for h, w in [(1, 1), (7, 13), (41, 19), (100, 3)]:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        p = FocalPointDetector().get_point(img)
        assert 0 <= p.x < w and 0 <= p.y < h


def test_greyscale_and_bgra_inputs_match_bgr() -> None:
    bgr = load("chelsea.png")
    det = FocalPointDetector()
    expected = det.get_point(bgr)
    assert det.get_point(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) == expected
    assert det.get_point(cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)) == expected


def test_finds_the_only_detail_in_a_flat_image() -> None:
    # A dense checkerboard patch (lots of edges) off-centre on a flat background.
    # Note: a single solid square is NOT enough - its thin outline loses to the
    # centre bias, which is the algorithm working as designed.
    img = np.full((300, 400, 3), 128, np.uint8)
    yy, xx = np.mgrid[0:60, 0:60]
    img[50:110, 240:300] = (((yy // 4 + xx // 4) % 2) * 255)[..., None]
    p = FocalPointDetector().get_point(img)
    assert 240 <= p.x < 300 and 50 <= p.y < 110, p


def test_debug_returns_bgr_image_of_same_size() -> None:
    img = load("owl.jpg")
    out = FocalPointDetector().debug(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_invalid_segment_size() -> None:
    with pytest.raises(ValueError):
        FocalPointDetector(segment_size=0)


@pytest.mark.parametrize("point", [Point(0, 0), Point(499, 333), Point(250, 167)])
def test_crop_to_focus_keeps_size_and_stays_inside(point: Point) -> None:
    img = np.zeros((334, 500, 3), np.uint8)
    assert crop_to_focus(img, point, 200, 100).shape == (100, 200, 3)


def test_crop_to_focus_centres_on_point() -> None:
    img = np.arange(100 * 100, dtype=np.int32).reshape(100, 100)
    crop = crop_to_focus(img, Point(50, 40), 10, 10)
    assert crop[5, 5] == img[40, 50]


def test_crop_larger_than_image_returns_whole_image() -> None:
    img = np.zeros((50, 80, 3), np.uint8)
    assert crop_to_focus(img, Point(10, 10), 500, 500).shape == img.shape


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = IMAGES / "owl.jpg"
    if not src.exists():
        pytest.skip("owl.jpg missing")
    debug, crop = tmp_path / "debug.jpg", tmp_path / "crop.jpg"
    assert cli_main([str(src), "--debug", str(debug), "--crop", "120x80", str(crop)]) == 0
    assert capsys.readouterr().out.startswith("x=")
    assert cv2.imread(str(debug)) is not None
    assert cv2.imread(str(crop)).shape[:2] == (80, 120)
