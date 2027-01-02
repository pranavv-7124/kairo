"""Take the shake out of the joints without making them late.

A One Euro filter: when a joint barely moves it is smoothed hard, and when it moves fast the
smoothing lets go, so a quick hand is not dragged behind.
"""
from __future__ import annotations

import numpy as np


class Steady:
    def __init__(self, calm: float = 0.9, follow: float = 6.0, speed_cut: float = 1.2, shake: float = 0.3):
        self.calm, self.follow, self.speed_cut, self.shake = calm, follow, speed_cut, shake
        self.at, self.x, self.speed = None, None, None

    @staticmethod
    def blend(cut, gap):
        turn = 2 * np.pi * cut * gap
        return turn / (turn + 1)

    def __call__(self, now: float, points: np.ndarray, size: float) -> np.ndarray:
        """Points in pixels. Speed is judged in hand lengths, so near and far hands behave alike."""
        if self.at is None or now - self.at > 0.4 or now <= self.at:
            self.at, self.x, self.speed = now, points.copy(), np.zeros_like(points)
            return points
        gap, self.at = now - self.at, now
        speed = (points - self.x) / gap / size
        self.speed += self.blend(self.speed_cut, gap) * (speed - self.speed)
        # the whole hand's speed counts too, so the fingers never separate from the palm
        fast = np.maximum(np.abs(self.speed), np.abs(self.speed.mean(0)))
        fast = np.maximum(fast - self.shake, 0)  # shake is not speed
        self.x += self.blend(self.calm + self.follow * fast, gap) * (points - self.x)
        return self.x.copy()
