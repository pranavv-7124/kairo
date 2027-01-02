"""Find hands and their 21 joints with OpenCV's own neural network runner.

Two networks work as a pair. The palm detector scans the whole frame and is slow.
The joint network looks at one small, upright crop and is fast. Once a hand is found,
its own joints say where to crop next, so the slow detector only runs when needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"

PALM_SIZE, HAND_SIZE = 192, 224
STEADY = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]  # joints that stay put when fingers curl


@dataclass
class Hand:
    points: np.ndarray  # 21 x 2, pixels in the frame
    score: float
    right: float  # 1 means a right hand, 0 a left one
    key: int = 0  # stays the same while this hand is followed


@dataclass
class Track:
    box: tuple
    key: int
    lost: int = 0
    push: np.ndarray | None = None  # how the box moved last frame


def brighten(frame: np.ndarray) -> np.ndarray:
    """Lift a dark picture so that the networks see a hand. Bright pictures pass untouched."""
    level = float(frame[::8, ::8].mean())
    if level > 70:
        return frame
    power = np.clip(np.log(95 / 255) / np.log(max(level, 4) / 255), 0.35, 1)
    curve = (255 * (np.arange(256) / 255) ** power).astype(np.uint8)
    return cv2.LUT(frame, curve)


def anchors() -> np.ndarray:
    """Centres of the 2016 places where the palm detector can report a palm."""
    spots = []
    for stride, per_cell in ((8, 2), (16, 6)):
        cells = PALM_SIZE // stride
        ys, xs = np.mgrid[:cells, :cells]
        grid = np.stack([(xs + 0.5) / cells, (ys + 0.5) / cells], -1).reshape(-1, 2)
        spots.append(np.repeat(grid, per_cell, axis=0))
    return np.concatenate(spots).astype(np.float32)


def box_from(points: np.ndarray, base: np.ndarray, middle: np.ndarray, grow: float, lift: float):
    """A square around the points, turned so that the fingers point up."""
    up = middle - base
    angle = np.arctan2(up[0], -up[1])
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, s], [-s, c]], np.float32)  # frame to upright
    upright = points @ turn.T
    low, high = upright.min(0), upright.max(0)
    size = float((high - low).max())
    centre = (low + high) / 2 + np.array([0, -lift * size], np.float32)
    return centre @ turn, size * grow, angle


class HandTracker:
    GRACE = 8  # frames to keep looking where a hand was last seen

    def __init__(self, most: int = 2, find_above: float = 0.5, trust: float = 0.6, keep_above: float = 0.35):
        self.palm = cv2.dnn.readNetFromTFLite(str(MODELS / "palm_detection_full.tflite"))
        self.hand = cv2.dnn.readNetFromTFLite(str(MODELS / "hand_landmark_full.tflite"))
        self.anchors = anchors()
        self.most, self.find_above = most, find_above
        self.trust, self.keep_above = trust, keep_above  # a new hand must convince, a known one only must not vanish
        self.next_key, self.looks = 1, 0
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.known: set[int] = set()
        self.since_scan = 99

    def find_palms(self, frame: np.ndarray) -> list:
        h, w = frame.shape[:2]
        scale = PALM_SIZE / max(h, w)
        small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        top, left = (PALM_SIZE - small.shape[0]) // 2, (PALM_SIZE - small.shape[1]) // 2
        canvas = np.zeros((PALM_SIZE, PALM_SIZE, 3), np.uint8)
        canvas[top : top + small.shape[0], left : left + small.shape[1]] = small
        self.palm.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        shape, score = self.palm.forward(["Identity", "Identity_1"])
        shape, score = shape.reshape(-1, 18), score.reshape(-1)
        score = 1 / (1 + np.exp(-np.clip(score, -60, 60)))
        keep = score > self.find_above
        if not keep.any():
            return []
        shape, score, spot = shape[keep] / PALM_SIZE, score[keep], self.anchors[keep]
        centre, size = shape[:, :2] + spot, shape[:, 2:4]
        rects = np.concatenate([centre - size / 2, size], 1)
        chosen = cv2.dnn.NMSBoxes((rects * 1000).tolist(), score.tolist(), self.find_above, 0.3)
        found = []
        for i in np.array(chosen).reshape(-1)[: self.most]:
            def to_frame(p):
                return (p * PALM_SIZE - (left, top)) / scale

            corners = to_frame(np.array([rects[i, :2], rects[i, :2] + rects[i, 2:]], np.float32))
            marks = to_frame(shape[i, 4:].reshape(7, 2) + spot[i])
            (x0, y0), (x1, y1) = corners
            square = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            centre_, size_, angle = box_from(square, marks[0], marks[2], 1, 0)
            side = max(x1 - x0, y1 - y0)
            up = np.array([np.sin(angle), -np.cos(angle)])
            found.append((corners.mean(0) + up * side * 0.5, side * 2.6, angle))
        return found

    def read_joints(self, frame: np.ndarray, box, least: float) -> Hand | None:
        self.looks += 1
        centre, size, angle = box
        half = size / 2
        right = np.array([np.cos(angle), np.sin(angle)]) * half
        up = np.array([np.sin(angle), -np.cos(angle)]) * half
        corners = np.array([centre - right + up, centre + right + up, centre - right - up], np.float32)
        flat = np.array([[0, 0], [HAND_SIZE, 0], [0, HAND_SIZE]], np.float32)
        crop = cv2.warpAffine(frame, cv2.getAffineTransform(corners, flat), (HAND_SIZE, HAND_SIZE))
        self.hand.setInput(cv2.dnn.blobFromImage(crop, 1 / 255, swapRB=True))
        joints, score, side = self.hand.forward(["Identity", "Identity_1", "Identity_2"])
        joints, score, side = joints.reshape(21, 3), float(score[0, 0]), float(side[0, 0])
        if score < least:
            return None
        back = cv2.getAffineTransform(flat, corners)
        points = joints[:, :2] @ back[:, :2].T + back[:, 2]
        return Hand(points.astype(np.float32), score, side)

    def welcome(self, box) -> None:
        """Decide whether a palm is a hand already followed, one that slipped away, or a new one."""
        def gap(t):
            return np.hypot(*(box[0] - t.box[0])) / max(t.box[1], box[1])

        if any(t.lost <= 0 and gap(t) < 0.35 for t in self.tracks):
            return
        # a fast hand can jump far between two frames of a slow camera: it is still the same hand
        slipped = sorted((t for t in self.tracks if t.lost > 0 and gap(t) < 2.5), key=gap)
        if slipped:
            slipped[0].box, slipped[0].lost = box, -1
        else:
            self.tracks.append(Track(box, self.next_key, lost=-1))
            self.next_key += 1

    def look_again(self, frame: np.ndarray, track: Track) -> Hand | None:
        """A known hand slipped away: try a wider crop, then where it was heading, then turned."""
        centre, size, angle = track.box
        push = track.push if track.push is not None else np.zeros(2, np.float32)
        tries = [(centre, size * 1.3, angle), (centre + push, size * 1.15, angle), (centre, size * 1.1, angle + 0.6), (centre, size * 1.1, angle - 0.6)]
        # one extra look per frame keeps the cost flat, and every idea gets its turn
        return self.read_joints(frame, tries[track.lost % len(tries)], self.trust)

    def __call__(self, frame: np.ndarray) -> list[Hand]:
        frame = brighten(frame)
        self.since_scan += 1
        self.looks = 0  # network runs in this frame: above one per hand, or a palm search, means extra work
        seen = sum(t.lost == 0 for t in self.tracks)
        missing = any(t.lost > 0 for t in self.tracks)
        if seen < self.most and self.since_scan > (1 if not seen else 3 if missing else 12):
            self.since_scan = 0
            self.looks += 9
            for box in self.find_palms(frame):
                self.welcome(box)
        hands, kept = [], []
        for track in sorted(self.tracks, key=lambda t: t.lost):
            if len(hands) == self.most:
                break
            hand = None
            if track.lost <= 0:
                hand = self.read_joints(frame, track.box, self.trust if track.lost < 0 else self.keep_above)
            if hand is None and track.lost >= 0:
                hand = self.look_again(frame, track)
            for _ in range(2 if track.lost and hand is not None else 0):
                # a first crop is rough: settle now, or the hand seems to grow for five frames
                box = box_from(hand.points[STEADY], hand.points[0], hand.points[9], 2.0, 0.1)
                hand = self.read_joints(frame, box, self.keep_above) or hand
            if hand is not None and any(np.hypot(*(hand.points[9] - h.points[9])) < 0.2 * track.box[1] for h in hands):
                continue  # two boxes slid onto the same hand
            if hand is None:
                track.lost = max(track.lost, 0) + 1
                if track.lost <= self.GRACE and track.key in self.known:
                    kept.append(track)
                continue
            box = box_from(hand.points[STEADY], hand.points[0], hand.points[9], 2.0, 0.1)
            track.push = box[0] - track.box[0] if track.lost == 0 else None
            track.box, track.lost, hand.key = box, 0, track.key
            self.known.add(track.key)
            hands.append(hand)
            kept.append(track)
        self.tracks = kept
        self.known &= {t.key for t in kept}
        return hands
