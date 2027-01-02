"""The same eyes without a browser: a plain OpenCV window. Q closes it."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .gestures import CHAINS
from .pipeline import Pipeline

INK, PAPER, HOT, COOL = (12, 10, 10), (240, 243, 246), (38, 90, 255), (210, 190, 40)


def label(frame, text, at, colour=PAPER, size=0.7):
    cv2.putText(frame, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, INK, 5, cv2.LINE_AA)
    cv2.putText(frame, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)


def draw(frame: np.ndarray, seen: dict) -> np.ndarray:
    h, w = frame.shape[:2]

    def px(points):
        return (np.array(points, np.float32).reshape(-1, 2) * (w, h)).astype(np.int32)

    for x, y, dx, dy in seen["motion"]:
        a, b = px([[x, y], [x + dx * 3, y + dy * 3]])
        cv2.arrowedLine(frame, tuple(map(int, a)), tuple(map(int, b)), COOL, 1, cv2.LINE_AA, tipLength=0.3)
    for hand in seen["hands"]:
        points = px(hand["points"])
        if "shape" in hand:
            cv2.polylines(frame, [px(hand["shape"]["outline"])], True, PAPER, 2, cv2.LINE_AA)
            cv2.polylines(frame, [px(hand["shape"]["hull"])], True, COOL, 1, cv2.LINE_AA)
            for gap in hand["shape"]["gaps"]:
                cv2.circle(frame, tuple(map(int, px(gap)[0])), 7, COOL, 2, cv2.LINE_AA)
        for chain in CHAINS:
            cv2.polylines(frame, [points[chain]], False, HOT, 2, cv2.LINE_AA)
        for p in points:
            cv2.circle(frame, tuple(map(int, p)), 4, PAPER, -1, cv2.LINE_AA)
        at = (int(points[:, 0].min()), max(int(points[:, 1].min()) - 34, 26))
        label(frame, f"{hand['gesture'] or 'not sure'} {hand['sure']:.0%}", at, size=0.9)
        label(frame, f"{', '.join(hand['why'])}, {hand['far']} cm", (at[0], at[1] + 22), size=0.5)
    return frame


def run(source=0) -> None:
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise SystemExit("No camera found. Close other apps that use it, then try again.")
    eyes, rate, before = Pipeline(), 0.0, time.perf_counter()
    last, last_at = "", -9.0
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        seen = eyes(frame)
        picture = draw(frame, seen)
        now = time.perf_counter()
        for move in seen["moves"]:
            last, last_at = f"{move['name'].replace('-', ' ')} {move['sure']:.0%}", now
        if now - last_at < 1.2:
            label(picture, last, (14, 74), HOT, 1.2)
        rate, before = 0.9 * rate + 0.1 / max(now - before, 1e-3), now
        label(picture, f"{rate:.0f} fps", (14, 30))
        cv2.imshow("Kairo", picture)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    camera.release()
    cv2.destroyAllWindows()
