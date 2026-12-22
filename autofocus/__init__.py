"""Automatic image focal point detection (Python port of freshleafmedia/autofocus)."""
from .detector import FocalPointDetector, Point, Segment, crop_to_focus

__all__ = ["FocalPointDetector", "Point", "Segment", "crop_to_focus"]
__version__ = "0.1.0"
