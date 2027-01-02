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
    def __init__(self, most: int = 2, find_above: float = 0.5, keep_above: float = 0.6):
        self.palm = cv2.dnn.readNetFromTFLite(str(MODELS / "palm_detection_full.tflite"))
        self.hand = cv2.dnn.readNetFromTFLite(str(MODELS / "hand_landmark_full.tflite"))
        self.anchors = anchors()
        self.most, self.find_above, self.keep_above = most, find_above, keep_above
        self.boxes: list = []
        self.since_scan = 99

    def reset(self) -> None:
        self.boxes, self.since_scan = [], 99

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

    def read_joints(self, frame: np.ndarray, box) -> Hand | None:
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
        if score < self.keep_above:
            return None
        back = cv2.getAffineTransform(flat, corners)
        points = joints[:, :2] @ back[:, :2].T + back[:, 2]
        return Hand(points.astype(np.float32), score, side)

    def __call__(self, frame: np.ndarray) -> list[Hand]:
        self.since_scan += 1
        if len(self.boxes) < self.most and (not self.boxes or self.since_scan > 12):
            self.since_scan = 0
            for box in self.find_palms(frame):
                if all(np.hypot(*(box[0] - b[0])) > 0.35 * b[1] for b in self.boxes):
                    self.boxes.append(box)
        hands, boxes = [], []
        for box in self.boxes[: self.most]:
            hand = self.read_joints(frame, box)
            if hand is None:
                continue
            middle = hand.points[9]
            if any(np.hypot(*(middle - h.points[9])) < 0.2 * box[1] for h in hands):
                continue  # two boxes slid onto the same hand
            hands.append(hand)
            boxes.append(box_from(hand.points[STEADY], hand.points[0], middle, 2.0, 0.1))
        self.boxes = boxes
        return hands
