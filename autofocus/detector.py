"""
Python port of freshleafmedia/autofocus (FocalPointDetector + Image).

Pipeline (same as the PHP version):
  1. greyscale
  2. light Gaussian blur + edge detection
  3. vignette (pushes focus towards the centre)
  4. split into segment_size x segment_size cells
  5. score = 0.85 * mean edge intensity + 0.15 * centre factor
  6. return midpoint of the highest-scoring cell
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Point:
    x: int
    y: int

    def __str__(self) -> str:
        return f"({self.x}, {self.y})"


@dataclass(frozen=True)
class Segment:
    x: int
    y: int
    w: int
    h: int
    intensity: float

    def mid_point(self) -> Point:
        return Point(self.x + self.w // 2, self.y + self.h // 2)


class FocalPointDetector:
    def __init__(self, segment_size: int = 20):
        if segment_size < 1:
            raise ValueError("segment_size must be >= 1")
        self.segment_size = segment_size

    # ---- public API -------------------------------------------------------

    def get_point(self, image: np.ndarray) -> Point:
        """Return the focal point of a BGR (or greyscale) image."""
        return self.get_segments(image)[0].mid_point()

    def get_segments(self, image: np.ndarray) -> list[Segment]:
        """Return every scored segment, highest intensity first."""
        segments, _ = self._analyse(image)
        return sorted(segments, key=lambda s: s.intensity, reverse=True)

    def debug(self, image: np.ndarray) -> np.ndarray:
        """Return the processed edge image with heat map + grid drawn on it."""
        segments, processed = self._analyse(image)
        out = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

        best = max(segments, key=lambda s: s.intensity)
        lo = min(s.intensity for s in segments)
        rng = (best.intensity + 0.2) - lo

        overlay = out.copy()
        for s in segments:
            p1, p2 = (s.x, s.y), (s.x + s.w - 1, s.y + s.h - 1)
            if s is best:
                cv2.rectangle(overlay, p1, p2, (0, 255, 0), -1)
            else:
                a = (s.intensity - lo) / rng
                roi = overlay[s.y:s.y + s.h, s.x:s.x + s.w]
                red = np.zeros_like(roi)
                red[:] = (0, 0, 255)
                # Assign back explicitly: roi is a non-contiguous view, so
                # passing it as dst= may write into a temporary copy instead.
                overlay[s.y:s.y + s.h, s.x:s.x + s.w] = cv2.addWeighted(red, a, roi, 1 - a, 0)
            cv2.rectangle(overlay, p1, p2, (0, 160, 0), 1)
        return cv2.addWeighted(overlay, 0.6, out, 0.4, 0)

    # ---- pipeline ---------------------------------------------------------

    def _analyse(self, image: np.ndarray) -> tuple[list[Segment], np.ndarray]:
        grey = self._greyscale(image)
        edges = self._detect_edges(grey)
        vignetted = self._centralise_focus(edges)
        return self._make_segments(vignetted), vignetted

    @staticmethod
    def _greyscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _detect_edges(grey: np.ndarray) -> np.ndarray:
        # PHP: gaussianBlurImage(1, 2) -> radius 1, sigma 2 => 3x3 kernel
        blurred = cv2.GaussianBlur(grey, (3, 3), 2)
        # PHP: edgeImage(1). Sobel gradient magnitude is the closest common equivalent.
        gx = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
        return cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                               cv2.convertScaleAbs(gy), 0.5, 0)

    @staticmethod
    def _centralise_focus(img: np.ndarray) -> np.ndarray:
        # PHP: vignetteImage(150, 150, w/10, h/10) on a black background:
        # a white ellipse inset by w/10, h/10, blurred with sigma 150, multiplied in.
        h, w = img.shape
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2),
                    (max(w // 2 - w // 10, 1), max(h // 2 - h // 10, 1)),
                    0, 0, 360, 255, -1)
        # Blur at quarter size (sigma 150 is wide), then scale back up.
        small = cv2.resize(mask, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 150 / 4)
        mask = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(img, mask, scale=1 / 255)

    def _make_segments(self, img: np.ndarray) -> list[Segment]:
        h, w = img.shape
        s = self.segment_size
        norm = img.astype(np.float32) / 255.0

        # Integral image -> mean of any cell in O(1)
        ii = cv2.integral(norm)

        segments: list[Segment] = []
        for x in range(0, w, s):          # PHP steps s+1 (bug); we step s
            for y in range(0, h, s):
                cw, ch = min(w - x, s), min(h - y, s)
                total = ii[y + ch, x + cw] - ii[y, x + cw] - ii[y + ch, x] + ii[y, x]
                mean = total / (cw * ch)

                focus = self._factor(x + s // 2, y + s // 2, w, h) * 0.15
                focus += mean * 0.85
                segments.append(Segment(x, y, cw, ch, float(focus * 5)))
        return segments

    @staticmethod
    def _factor(x: int, y: int, w: int, h: int) -> float:
        fx = abs(x - w / 2) / (w / 2) / 2
        fy = abs(y - h / 2) / (h / 2) / 2
        return 1 - (fx + fy)


def crop_to_focus(image: np.ndarray, point: Point, width: int, height: int) -> np.ndarray:
    """Crop ``width`` x ``height`` centred on ``point``, shifted to stay inside the image.

    If the requested size is larger than the image in a dimension, the full
    extent of that dimension is returned.
    """
    ih, iw = image.shape[:2]
    width, height = min(width, iw), min(height, ih)
    x0 = min(max(point.x - width // 2, 0), iw - width)
    y0 = min(max(point.y - height // 2, 0), ih - height)
    return image[y0:y0 + height, x0:x0 + width]
