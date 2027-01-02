"""One frame in, everything Kairo can see out."""
from __future__ import annotations

import re
import time
from collections import deque
from pathlib import Path

import numpy as np

from .cores import Cores
from .distance import distance
from .fingers import hand_size
from .gestures import GestureMemory, by_rules, features, straight, bends
from .hands import HandTracker
from .motion import MotionReader
from .moves import MoveNet, MoveReader
from .shape import ShapeReader
from .steady import Steady

DATA = Path(__file__).resolve().parent.parent / "data" / "gestures.npz"
TAKE = 45  # examples in one recording


def inside(points: np.ndarray, speed: np.ndarray, w: int, h: int, margin: float = 0.05) -> bool:
    """Is the palm clear of the picture's edge, and will it still be in a moment?"""
    x, y = points[[0, 5, 17]].mean(0) + speed * 0.15
    return bool(margin * w < x < (1 - margin) * w and margin * h < y < (1 - margin) * h)


class Followed:
    """What is remembered about one hand from frame to frame."""

    def __init__(self, net: MoveNet):
        self.steady, self.moves, self.far, self.seen = Steady(), MoveReader(net), None, 0.0
        self.palm = None

    def speed(self, now: float, points: np.ndarray) -> np.ndarray:
        """How fast the palm is going, in pixels a second. Called once a frame, before `seen` is set."""
        palm, before = points[[0, 5, 17]].mean(0), self.palm
        self.palm = palm
        return (palm - before) / max(now - self.seen, 1e-3) if before is not None else np.zeros(2, np.float32)


class Pipeline:
    def __init__(self, memory: Path = DATA):
        self.tracker, self.shape, self.motion = HandTracker(), ShapeReader(), MotionReader()
        self.memory = GestureMemory(memory)
        self.net, self.followed = MoveNet(), {}
        self.cores = Cores()
        self.layers = {"shape", "motion"}
        self.teaching: tuple[str, list] | None = None
        self.compare = deque(maxlen=300)
        self.frames = 0

    def teach(self, name: str) -> str:
        name = re.sub(r"[^a-z0-9 _-]", "", name.lower()).strip()[:20]
        if name:
            self.teaching = (name, [])
        return name

    def __call__(self, frame: np.ndarray, now: float | None = None) -> dict:
        now = time.perf_counter() if now is None else now
        h, w = frame.shape[:2]
        scale = np.array([w, h], np.float32)
        ms, seen, moved = {}, [], []
        self.frames += 1

        start = time.perf_counter()
        hands = self.tracker(frame)
        ms["network"] = (time.perf_counter() - start) * 1000
        if hands and self.tracker.looks == len(hands):
            self.cores.took(ms["network"] / len(hands))

        classic = moving = 0.0
        self.followed = {k: f for k, f in self.followed.items() if now - f.seen < 1}
        for hand in hands:
            start = time.perf_counter()
            mine = self.followed.setdefault(hand.key, Followed(self.net))
            speed = mine.speed(now, hand.points)
            mine.seen = now
            size = float(hand_size(hand.points[None])[0])
            out = straight(hand.points)
            move = mine.moves.add(now, hand.points, np.array(out, np.float32), inside(hand.points, speed, w, h))  # the raw joints: nothing smoothed away
            if move:
                moved.append({"key": hand.key, "name": move.name, "sure": round(move.sure, 2), "at": (hand.points[9] / scale).round(4).tolist()})
            far = distance(hand.points, w)
            mine.far = far if mine.far is None else mine.far + 0.35 * (far - mine.far)
            hand.points = mine.steady(now, hand.points, size)
            moving += (time.perf_counter() - start) * 1000
            sample = features(hand.points, hand.right > 0.5)
            rule, learned = by_rules(hand.points, out), self.memory.decide(sample)
            said = learned if learned.name and learned.sure > 0.55 else rule
            item = {
                "points": (hand.points / scale).round(4).tolist(),
                "score": round(hand.score, 2),
                "key": hand.key,
                "far": round(mine.far),
                "side": "right" if hand.right > 0.5 else "left",
                "gesture": said.name,
                "sure": round(said.sure, 2),
                "why": said.why,
                "taught": said.taught,
                "straight": [round(v, 2) for v in out],
                "bends": bends(hand.points).round().astype(int).tolist(),
            }
            if "shape" in self.layers:
                start = time.perf_counter()
                if self.frames % 6 == 0 or self.shape.hand is None:
                    self.shape.learn_colour(frame, hand.points)
                found = self.shape.read(frame, hand.points)
                classic += (time.perf_counter() - start) * 1000
                if found:
                    fingers = sum(v > 0.5 for v in out)
                    self.compare.append(found.fingers == fingers)
                    item["shape"] = {
                        "outline": (found.outline / scale).round(4).tolist(),
                        "hull": (found.hull / scale).round(4).tolist(),
                        "gaps": [(g / scale).round(4).tolist() for g in found.gaps],
                        "palm": [found.centre[0] / w, found.centre[1] / h, found.radius / w],
                        "fingers": found.fingers,
                        "joints_say": int(fingers),
                    }
            seen.append(item)
            if self.teaching and hand is hands[0]:
                self.teaching[1].append(sample)
        if "shape" in self.layers:
            ms["classic"] = classic

        arrows = []
        if "motion" in self.layers:
            start = time.perf_counter()
            arrows = [[round(v, 4) for v in a] for a in self.motion(frame)]
            ms["motion"] = (time.perf_counter() - start) * 1000

        ms["moves"] = moving
        reply = {"hands": seen, "moves": moved, "motion": arrows, "ms": {k: round(v, 1) for k, v in ms.items()}}
        if len(self.compare) >= 30:
            reply["agree"] = round(sum(self.compare) / len(self.compare), 2)
        if self.teaching:
            name, take = self.teaching
            reply["teaching"] = {"name": name, "done": round(len(take) / TAKE, 2)}
            if len(take) >= TAKE:
                self.memory.add(name, np.stack(take))
                self.teaching = None
                reply["learned"] = {n: len(t) for n, t in self.memory.takes.items()}
        return reply
