"""One frame in, everything Kairo can see out."""
from __future__ import annotations

import re
import time
from collections import deque
from pathlib import Path

import numpy as np

from .gestures import GestureMemory, by_rules, features, straight, bends
from .hands import HandTracker
from .motion import MotionReader
from .shape import ShapeReader

DATA = Path(__file__).resolve().parent.parent / "data" / "gestures.npz"
TAKE = 45  # examples in one recording


class Pipeline:
    def __init__(self, memory: Path = DATA):
        self.tracker, self.shape, self.motion = HandTracker(), ShapeReader(), MotionReader()
        self.memory = GestureMemory(memory)
        self.layers = {"shape", "motion"}
        self.teaching: tuple[str, list] | None = None
        self.compare = deque(maxlen=300)
        self.frames = 0

    def teach(self, name: str) -> str:
        name = re.sub(r"[^a-z0-9 _-]", "", name.lower()).strip()[:20]
        if name:
            self.teaching = (name, [])
        return name

    def __call__(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]
        scale = np.array([w, h], np.float32)
        ms, seen = {}, []
        self.frames += 1

        start = time.perf_counter()
        hands = self.tracker(frame)
        ms["network"] = (time.perf_counter() - start) * 1000

        classic = 0.0
        for hand in hands:
            sample = features(hand.points, hand.right > 0.5)
            rule, learned = by_rules(hand.points), self.memory.decide(sample)
            said = learned if learned.name and learned.sure > 0.55 else rule
            out = straight(hand.points)
            item = {
                "points": (hand.points / scale).round(4).tolist(),
                "score": round(hand.score, 2),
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

        reply = {"hands": seen, "motion": arrows, "ms": {k: round(v, 1) for k, v in ms.items()}}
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
