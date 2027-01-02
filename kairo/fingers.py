"""Which fingers are out, learned from 4,787 real hands instead of one hand-set limit.

Every finger is measured the same way and read by the same tiny network, so what it learned
from open, closed and pointing hands carries over to any other mix of fingers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "fingers.npz"
FINGERS = ([5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20])


def length(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v**2).sum(-1)) + 1e-6


def hand_size(p: np.ndarray) -> np.ndarray:
    """Wrist to middle knuckle, or the palm's width when the hand leans away."""
    return np.maximum(length(p[..., 9, :] - p[..., 0, :]), 1.1 * length(p[..., 5, :] - p[..., 17, :]))


def measures(p: np.ndarray) -> np.ndarray:
    """(n, 21, 2) joints to (n, 4, 8) numbers: lengths as shares of the hand, and bends."""
    wrist, size, out = p[:, 0], hand_size(p), []

    def cosine(u, v):
        return (u * v).sum(-1) / (length(u) * length(v))

    for chain in FINGERS:
        base, a, b, tip = (p[:, i] for i in chain)
        out.append(np.stack([
            length(tip - wrist) / length(a - wrist) - 1, length(tip - base) / size, length(a - base) / size,
            cosine(a - base, b - a), cosine(b - a, tip - b), cosine(a - base, tip - a),
            length(tip - wrist) / length(base - wrist) - 1, length(tip - a) / size], -1))
    return np.stack(out, 1)


class FingerReader:
    def __init__(self, file: Path = WEIGHTS):
        with np.load(file) as w:
            self.w = {k: w[k].astype(np.float32) for k in w.files}

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """(n, 21, 2) joints to (n, 5): how far out the thumb and each finger are, 0 to 1."""
        w, p = self.w, np.asarray(p, np.float32)
        x = (measures(p) - w["mean"]) / w["spread"]
        four = 1 / (1 + np.exp(-np.clip(np.tanh(x @ w["a"] + w["b"]) @ w["c"] + w["d"], -30, 30)))
        reach = (length(p[:, 4] - p[:, 17]) / length(p[:, 3] - p[:, 17]) - 1) * 6
        thumb = np.where(length(p[:, 4] - p[:, 5]) > 0.4 * length(p[:, 9] - p[:, 0]), np.clip(reach, 0, 1), 0)
        return np.concatenate([thumb[:, None], four], 1).astype(np.float32)
