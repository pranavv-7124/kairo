"""Dense optical flow: which way every part of the picture is moving."""
from __future__ import annotations

import cv2
import numpy as np


class MotionReader:
    def __init__(self, width: int = 160, step: int = 10):
        self.width, self.step = width, step
        self.before: np.ndarray | None = None

    def __call__(self, frame: np.ndarray) -> list:
        """Arrows as [x, y, dx, dy], each a share of the frame's size."""
        h, w = frame.shape[:2]
        size = (self.width, round(self.width * h / w))
        now = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        before, self.before = self.before, now
        if before is None or before.shape != now.shape:
            return []
        flow = cv2.calcOpticalFlowFarneback(before, now, None, 0.5, 2, 13, 2, 5, 1.1, 0)
        flow = cv2.blur(flow, (self.step, self.step))
        arrows = []
        for y in range(self.step // 2, size[1], self.step):
            for x in range(self.step // 2, size[0], self.step):
                dx, dy = flow[y, x]
                if dx * dx + dy * dy > 0.35:
                    arrows.append([x / size[0], y / size[1], float(dx) / size[0], float(dy) / size[1]])
        return arrows
