"""Moving gestures: swipes, circles, waves, push, pull, grab and release.

The last 1.6 seconds of one hand become a small table (32 moments x 11 numbers) that does not
depend on where the hand is, how big it looks or how fast the camera runs. A small network
reads the table. Trained in train/, run here with plain numpy.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fingers import hand_size

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "moves.npz"
STEPS, SPAN = 32, 1.6
NAMES = ["none", "swipe-left", "swipe-right", "swipe-up", "swipe-down", "clockwise", "anticlockwise",
         "wave", "push", "pull", "grab", "release"]
LEAVING = {4, 8, 9, 10, 11}  # what a hand seems to do when the picture's edge cuts it off
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 8: 9, 9: 8, 10: 11, 11: 10}


def frame_numbers(points: np.ndarray, out: np.ndarray) -> np.ndarray:
    """(n, 21, 2) joints in pixels and (n, 5) fingers to (n, 10) raw numbers."""
    palm = points[:, [0, 5, 17]].mean(1)
    return np.concatenate([palm, points[:, 8] - palm, np.log(hand_size(points))[:, None], out], 1)


def table(times: np.ndarray, raw: np.ndarray, now: float) -> np.ndarray:
    """Uneven camera frames to an even, place-free and size-free table."""
    want = now - SPAN + SPAN / STEPS * np.arange(1, STEPS + 1)
    keep = (times > now - SPAN - 0.3) & (times <= now + 1e-6)
    times, raw = times[keep], raw[keep]
    out = np.zeros((STEPS, 11), np.float32)
    if len(times) < 3:
        return out
    here = want >= times[0] - 1e-6
    i = np.clip(np.searchsorted(times, want), 1, len(times) - 1)
    u = np.clip((want - times[i - 1]) / np.maximum(times[i] - times[i - 1], 1e-6), 0, 1)[:, None]
    even = raw[i - 1] * (1 - u) + raw[i] * u
    middle = np.median(even[here, 4]) if here.any() else raw[-1, 4]
    size = np.exp(middle)
    out[:, 0:2] = (even[:, 0:2] - raw[-1, 0:2]) / size
    out[:, 2:4] = even[:, 2:4] / size
    out[:, 4] = (even[:, 4] - middle) * 3
    out[:, 5:10] = even[:, 5:10]
    out[:, 10] = 1
    out[~here] = 0
    return np.clip(out, -8, 8)


def fingertip_span(seen: np.ndarray) -> float:
    """How far the index fingertip travelled across in the last 0.9 seconds, in hand lengths."""
    late = seen[-18:][seen[-18:, 10] > 0]
    return float(np.ptp(late[:, 0:2] + late[:, 2:4], axis=0).max()) if len(late) else 0.0


class MoveNet:
    def __init__(self, file: Path = WEIGHTS):
        with np.load(file) as w:
            self.w = {k: w[k].astype(np.float32) / (1 if k[0] == "b" else 127) * (1 if k[0] == "b" else w["s" + k[1]]) for k in w.files if k[0] in "wb"}

    @staticmethod
    def slide(x: np.ndarray, w: np.ndarray, b: np.ndarray, step: int) -> np.ndarray:
        """A 1-D convolution along time. w is (kernel, in, out)."""
        pad = len(w) // 2
        x = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(x, len(w), axis=1)[:, ::step]  # n, t, in, k
        return np.maximum(np.tensordot(windows, w, axes=([3, 2], [0, 1])) + b, 0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(n, 32, 11) tables to (n, 12) chances."""
        w = self.w
        for i, step in ((1, 1), (2, 2), (3, 2)):
            x = self.slide(x, w[f"w{i}"], w[f"b{i}"], step)
        x = np.maximum(x.reshape(len(x), -1) @ w["w4"] + w["b4"], 0) @ w["w5"] + w["b5"]
        x = np.exp(x - x.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)


@dataclass
class Move:
    name: str
    sure: float


class MoveReader:
    """Turns a stream of chances for one hand into single, clean events."""

    SURE, LOW = 0.85, 0.4
    SETTLE = 0.15  # seconds a new hand needs before its joints can be trusted

    def __init__(self, net: MoveNet):
        self.net = net
        self.times, self.raw = deque(maxlen=160), deque(maxlen=160)
        self.reset()

    def reset(self) -> None:
        self.born, self.cut, self.out = None, -9.0, None
        self.times.clear()
        self.raw.clear()
        self.held, self.last, self.last_at, self.streak, self.asked = 0, 0, -9.0, (0, 0), -9.0

    def add(self, now: float, points: np.ndarray, out: np.ndarray, inside: bool = True) -> Move | None:
        if self.times and now - self.times[-1] > 0.5:
            self.reset()
        self.cut, self.out = self.cut if inside else now, out[1:]
        self.born = now if self.born is None else self.born
        if now - self.born < self.SETTLE:
            return None
        self.times.append(now)
        self.raw.append(frame_numbers(points[None], out[None])[0])
        if now - self.asked < 0.03 or now - self.times[0] < 0.25:
            return None
        self.asked = now
        seen = table(np.array(self.times), np.array(self.raw), now)
        return self.decide(now, self.net(seen[None])[0], fingertip_span(seen))

    def decide(self, now: float, chance: np.ndarray, span: float = 9.0) -> Move | None:
        if self.held and chance[self.held] < self.LOW:
            self.held = 0
        best = int(chance.argmax())
        self.streak = (best, self.streak[1] + 1 if best == self.streak[0] else 1)
        if not best or best == self.held or chance[best] < self.SURE or (self.streak[1] < 2 and chance[best] < 0.93):
            return None
        if now - self.cut < 0.5 and best in LEAVING:
            return None
        if NAMES[best] == "grab" and self.out is not None and self.out.max() > 0.85:
            return None  # some fingers closed, but one still points: a pose, not a grab
        if NAMES[best] == "release" and self.out is not None and self.out.min() < 0.15:
            return None
        if best in (5, 6) and span < 0.4:
            return None  # a trembling hand, not a circle
        wait = 0.8 if best < 10 and OPPOSITE.get(best) == self.last else 0.25  # the hand coming back is not a new move
        if now - self.last_at < wait:
            return None
        self.held, self.last, self.last_at = best, best, now
        return Move(NAMES[best], float(chance[best]))
