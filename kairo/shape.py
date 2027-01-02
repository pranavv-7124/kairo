"""Read a hand the classic way: colour, outline, hull and the gaps between fingers.

No neural network here. Fixed skin-colour ranges fail on many skin tones and lamps, so this
learns two things from the live picture: the colours of the player's palm, and the colours
right around the hand. A pixel counts as hand when it fits the first better than the second.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PALM = [0, 1, 5, 9, 13, 17]
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]


@dataclass
class Shape:
    outline: np.ndarray
    hull: np.ndarray
    gaps: list = field(default_factory=list)  # deepest point between two fingers
    centre: tuple = (0.0, 0.0)
    radius: float = 0.0
    fingers: int = 0
    filled: float = 0.0  # share of the hull that is hand


class ShapeReader:
    BINS, RANGES = [16, 48, 48], [0, 256, 0, 256, 0, 256]

    def __init__(self):
        self.hand: np.ndarray | None = None
        self.around: np.ndarray | None = None

    def _colours(self, ycc: np.ndarray, mask: np.ndarray) -> np.ndarray:
        seen = cv2.calcHist([ycc], [0, 1, 2], mask, self.BINS, self.RANGES).astype(np.float32)
        for axis in range(3):  # blur, so that neighbouring shades count a little too
            seen = seen + 0.5 * (np.roll(seen, 1, axis) + np.roll(seen, -1, axis))
        return seen / max(seen.sum(), 1)

    def learn_colour(self, frame: np.ndarray, points: np.ndarray, rate: float = 0.15) -> None:
        ycc = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
        reach = float(np.hypot(*(points[9] - points[0])))
        hand = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(hand, cv2.convexHull(points[PALM].astype(np.int32)), 255)
        for chain in FINGERS:
            cv2.polylines(hand, [points[chain].astype(np.int32)], False, 255, max(int(reach * 0.07), 2))
        if cv2.countNonZero(hand) < 60:
            return
        near = np.zeros_like(hand)
        cv2.fillConvexPoly(near, cv2.convexHull(points.astype(np.int32)), 255)
        for chain in FINGERS:
            cv2.polylines(near, [points[chain].astype(np.int32)], False, 255, max(int(reach * 0.42), 6))
        forearm = np.stack([points[0], points[0] * 2.6 - points[9] * 1.6]).astype(np.int32)
        cv2.polylines(near, [forearm], False, 255, max(int(reach * 1.0), 8))  # skin too, so not background
        ring = cv2.dilate(near, None, iterations=max(int(reach * 0.3), 4))
        ring[near > 0] = 0
        new = self._colours(ycc, hand), self._colours(ycc, ring)
        if self.hand is None:
            self.hand, self.around = new
        else:
            self.hand = (1 - rate) * self.hand + rate * new[0]
            self.around = (1 - rate) * self.around + rate * new[1]

    def mask(self, frame: np.ndarray) -> np.ndarray:
        ycc = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
        if self.hand is None:
            skin = cv2.inRange(ycc, (30, 135, 85), (255, 180, 135))
        else:
            fits = self.hand / (self.hand + self.around + 2e-6)
            y, cr, cb = (ycc[..., i].astype(np.int32) * n // 256 for i, n in enumerate(self.BINS))
            skin = cv2.GaussianBlur(fits[y, cr, cb], (5, 5), 0)
            skin = (skin > 0.5).astype(np.uint8) * 255
        round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, round_)
        return cv2.morphologyEx(skin, cv2.MORPH_CLOSE, round_)

    @staticmethod
    def near(points: np.ndarray, size: tuple, origin: np.ndarray) -> np.ndarray:
        """Where this hand can be at all. Colour cannot tell a hand from the face behind it, but the joints can."""
        at = points - origin
        span = float(max(np.hypot(*(points[9] - points[0])), 1.1 * np.hypot(*(points[5] - points[17]))))
        room = np.zeros(size, np.uint8)
        palm = cv2.convexHull(at[PALM].astype(np.int32))
        cv2.fillConvexPoly(room, palm, 255)
        cv2.polylines(room, [palm], True, 255, max(int(span * 0.34), 3))
        for chain in FINGERS:
            cv2.polylines(room, [at[chain].astype(np.int32)], False, 255, max(int(span * 0.36), 3))
        return room

    def read(self, frame: np.ndarray, points: np.ndarray) -> Shape | None:
        """Look only inside the hand's own region, cut off below the wrist."""
        h, w = frame.shape[:2]
        reach = float(np.hypot(*(points[9] - points[0])))
        low = np.maximum(points.min(0) - 0.35 * reach, 0).astype(int)
        high = np.minimum(points.max(0) + 0.35 * reach, (w, h)).astype(int)
        if (high - low).min() < 24:
            return None
        part = self.mask(frame[low[1] : high[1], low[0] : high[0]])
        up = (points[9] - points[0]) / max(reach, 1)
        ys, xs = np.mgrid[low[1] : high[1], low[0] : high[0]]
        along = (xs - points[0][0]) * up[0] + (ys - points[0][1]) * up[1]
        part[along < -0.12 * reach] = 0
        part &= self.near(points, part.shape, low)
        outlines, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not outlines:
            return None
        outline = max(outlines, key=cv2.contourArea)
        area = cv2.contourArea(outline)
        if area < 0.25 * reach * reach or len(outline) < 8:
            return None
        outline = cv2.approxPolyDP(outline, 1.2, True)
        solid = np.zeros_like(part)
        cv2.drawContours(solid, [outline], -1, 255, -1)
        _, radius, _, centre = cv2.minMaxLoc(cv2.distanceTransform(solid, cv2.DIST_L2, 5))
        hull_at = cv2.convexHull(outline, returnPoints=False)
        hull = outline[hull_at[:, 0]]
        gaps = []
        try:
            dips = cv2.convexityDefects(outline, np.sort(hull_at, axis=0)[::-1])
        except cv2.error:
            dips = None
        for start, end, far, depth in dips.reshape(-1, 4) if dips is not None else []:
            a, b, c = (outline[i].reshape(2).astype(np.float32) for i in (start, end, far))
            one, two = a - c, b - c
            cosine = float(one @ two / (np.linalg.norm(one) * np.linalg.norm(two) + 1e-6))
            if depth / 256 > 0.45 * radius and cosine > -0.1:  # deep, and narrower than about 95 degrees
                gaps.append(c + low)
        furthest = float(np.linalg.norm(outline.reshape(-1, 2) - centre, axis=1).max())
        fingers = len(gaps) + 1 if gaps else int(furthest > 2.35 * radius)
        return Shape(
            (outline.reshape(-1, 2) + low).astype(np.float32),
            (hull.reshape(-1, 2) + low).astype(np.float32),
            gaps,
            (float(centre[0] + low[0]), float(centre[1] + low[1])),
            float(radius),
            min(fingers, 5),
            float(area / max(cv2.contourArea(hull), 1)),
        )
