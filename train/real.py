"""Real recordings, fetched once from an Apache 2.0 project by Kazuhito Takahashi and Nikita Kiselov.

https://github.com/kinivi/hand-gesture-recognition-mediapipe
"""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

HERE = Path(__file__).resolve().parent / "data"
SOURCE = "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/main/model/"


def load(name: str, folder: str) -> np.ndarray:
    file = HERE / name
    if not file.exists():
        HERE.mkdir(exist_ok=True)
        urlretrieve(SOURCE + folder + name, file)
    return np.loadtxt(file, delimiter=",")


def hands():
    """4,787 real hands: joints, kind (open, closed, pointing, ok) and which fifth of the recording."""
    d = load("keypoint.csv", "keypoint_classifier/")
    kind, part = d[:, 0].astype(int), np.zeros(len(d), int)
    for k in range(4):
        own = np.flatnonzero(kind == k)
        part[own] = np.arange(len(own)) * 5 // len(own)
    return d[:, 1:].reshape(-1, 21, 2).astype(np.float32), kind, part


def paths():
    """5,296 real fingertip paths of 16 points, as shares of a 960 x 540 picture.
    Kinds: still, clockwise, counter-clockwise, moving."""
    d = load("point_history.csv", "point_history_classifier/")
    return d[:, 1:].reshape(-1, 16, 2) * (960, 540), d[:, 0].astype(int)
