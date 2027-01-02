"""How far away the hand is, from one ordinary camera.

A thing twice as far away looks half as big. Adult palms have much the same proportions, so
each palm bone gives its own answer. A bone that leans away looks short and so claims to be
too far: the nearest answer comes from the bone lying flattest, and that one is used.

solvePnP with the network's 3-D hand was tried first and was three times less steady.
The lens is not measured, so a common 62 degree webcam view is assumed: read the answer as
"about 45 cm", not as a ruler.
"""
from __future__ import annotations

import numpy as np

VIEW = np.radians(62)
BONES = [(0, 9, 9.3), (0, 5, 9.0), (0, 17, 8.2), (5, 17, 6.3)]  # joints and a typical length in cm


def distance(points: np.ndarray, width: int) -> float:
    """Centimetres from the camera to the palm."""
    focal = width / 2 / np.tan(VIEW / 2)
    return float(min(focal * cm / (np.hypot(*(points[a] - points[b])) + 1e-3) for a, b, cm in BONES))
