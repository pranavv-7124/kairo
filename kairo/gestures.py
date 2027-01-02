"""Turn 21 joints into a decision, and learn new gestures from a few seconds of example.

Built-in gestures use readable rules about which fingers are straight. Taught gestures use
nearest neighbours: a new hand is compared with the examples recorded for each name. That
learns instantly, works with little data, and can say "I don't know".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NAMES = ["thumb", "index", "middle", "ring", "little"]
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
RULES = {"0000": "fist", "1111": "open", "1000": "point", "1100": "peace", "1001": "horns", "0001": "shaka"}


@dataclass
class Decision:
    name: str
    sure: float
    why: list = field(default_factory=list)
    taught: bool = False


def upright(points: np.ndarray, right: bool) -> np.ndarray:
    """The same hand with its place, size, turn and left/right side taken away."""
    p = points - points[0]
    size = np.hypot(*p[9]) or 1.0
    angle = np.arctan2(p[9][0], -p[9][1])
    c, s = np.cos(angle), np.sin(angle)
    p = p @ np.array([[c, s], [-s, c]], np.float32).T / size
    return p if right else p * (-1, 1)


def bends(points: np.ndarray) -> np.ndarray:
    """Degrees at the two outer knuckles of each finger. 180 is straight."""
    out = []
    for chain in CHAINS:
        for a, b, c in zip(chain[1:], chain[2:], chain[3:]):
            u, v = points[a] - points[b], points[c] - points[b]
            cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
            out.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return np.array(out, np.float32)


def features(points: np.ndarray, right: bool) -> np.ndarray:
    p = upright(points, right)
    tips = p[[4, 8, 12, 16, 20]]
    spread = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    return np.concatenate([p[1:].ravel(), bends(points) / 90, spread]).astype(np.float32)


def straight(points: np.ndarray) -> list[float]:
    """How straight each finger is, from 0 (curled in) to 1 (fully out)."""
    size = np.hypot(*(points[9] - points[0])) or 1.0
    out = []
    thumb = (np.hypot(*(points[4] - points[17])) / (np.hypot(*(points[3] - points[17])) + 1e-6) - 1.0) * 6
    out.append(float(np.clip(thumb, 0, 1)) if np.hypot(*(points[4] - points[5])) > 0.4 * size else 0.0)
    for chain in CHAINS[1:]:
        ratio = np.hypot(*(points[chain[4]] - points[0])) / (np.hypot(*(points[chain[2]] - points[0])) + 1e-6)
        out.append(float(np.clip((ratio - 0.92) / 0.4, 0, 1)))
    return out


def by_rules(points: np.ndarray) -> Decision:
    out = straight(points)
    size = np.hypot(*(points[9] - points[0])) or 1.0
    pinch = np.hypot(*(points[4] - points[8])) / size
    if pinch < 0.3 and out[1] > 0.15 and max(out[2:]) > 0.5:
        return Decision("pinch", float(np.clip(1.3 - pinch * 2, 0.5, 0.99)), ["thumb and index tips touch"])
    name = RULES.get("".join(str(int(v > 0.5)) for v in out[1:]), "")
    sure = float(np.prod([0.5 + abs(v - 0.5) for v in out[1:]]))
    reasons = [f"{n} {'out' if v > 0.5 else 'in'}" for n, v in zip(NAMES[1:], out[1:])]
    return Decision(name, sure if name else 0.0, reasons)


class GestureMemory:
    """Examples, grouped by gesture and by take, kept in one file on this computer."""

    def __init__(self, file: Path):
        self.file = file
        self.takes: dict[str, list[np.ndarray]] = {}
        if file.exists():
            with np.load(file, allow_pickle=False) as saved:
                for key in sorted(saved.files, key=lambda k: int(k.split("|")[0])):
                    self.takes.setdefault(key.split("|", 1)[1], []).append(saved[key])
        self._index()

    def _index(self) -> None:
        self.names = list(self.takes)
        self.limit = 0.0
        if not self.names:
            return
        self.x = np.concatenate([t for n in self.names for t in self.takes[n]])
        self.y = np.concatenate([np.full(len(t), i) for i, n in enumerate(self.names) for t in self.takes[n]])
        self.limit = self._usual_gap(self.x, self.y)

    @staticmethod
    def _usual_gap(x: np.ndarray, y: np.ndarray) -> float:
        """How far apart two examples of one gesture normally are."""
        gaps = []
        for label in np.unique(y):
            own = x[y == label][::3]
            far = np.linalg.norm(own[:, None] - own[None], axis=2)
            gaps.append(np.percentile(far, 90))
        return float(max(np.median(gaps) * 1.5, 1.1))

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        flat = [(n, t) for n in self.takes for t in self.takes[n]]
        np.savez_compressed(self.file, **{f"{i}|{n}": t for i, (n, t) in enumerate(flat)})
        self._index()

    def add(self, name: str, take: np.ndarray) -> None:
        self.takes.setdefault(name, []).append(np.asarray(take, np.float32))
        self._save()

    def forget(self, name: str) -> None:
        if self.takes.pop(name, None) is not None:
            if self.takes:
                self._save()
            else:
                self.file.unlink(missing_ok=True)
                self._index()

    @staticmethod
    def vote(x, y, names, limit, sample, k=7) -> Decision:
        far = np.linalg.norm(x - sample, axis=1)
        near = np.argsort(far)[:k]
        if far[near[0]] > limit:
            return Decision("", 0.0, ["unlike anything taught"], True)
        weight = 1 / (far[near] + 0.05)
        score = np.bincount(y[near], weight, minlength=len(names))
        best = int(score.argmax())
        closeness = float(np.clip(1.25 - 0.5 * far[near[0]] / limit, 0, 1))
        votes = int((y[near] == best).sum())
        return Decision(names[best], float(score[best] / score.sum()) * closeness, [f"{votes} of {len(near)} closest examples"], True)

    def decide(self, sample: np.ndarray) -> Decision:
        if not self.names:
            return Decision("", 0.0, [], True)
        return self.vote(self.x, self.y, self.names, self.limit, sample)

    def test(self) -> dict | None:
        """Hide one whole take at a time and see whether the others recognise it.

        Frames from the same take look almost alike, so splitting by frame would flatter
        the result. Splitting by take asks the honest question.
        """
        names = [n for n in self.names if len(self.takes[n]) > 1]
        if len(names) < 2:
            return None
        table = np.zeros((len(names), len(names) + 1), int)  # last column: not sure
        for row, name in enumerate(names):
            for held in range(len(self.takes[name])):
                rest = [(i, t) for i, n in enumerate(names) for j, t in enumerate(self.takes[n]) if (n, j) != (name, held)]
                x = np.concatenate([t for _, t in rest])
                y = np.concatenate([np.full(len(t), i) for i, t in rest])
                limit = self._usual_gap(x, y)
                for sample in self.takes[name][held]:
                    said = self.vote(x, y, names, limit, sample).name
                    table[row, names.index(said) if said else -1] += 1
        right = int(np.trace(table[:, :-1]))
        return {"names": names, "table": table.tolist(), "right": right, "total": int(table.sum())}
