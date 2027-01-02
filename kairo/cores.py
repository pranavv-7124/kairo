"""Find out how many processor cores make the vision fastest on this computer, right now.

More is not always better: the browser draws at the same time, and when both want every core
they wait for each other. So a few choices are timed on real frames and the quickest is kept.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


class Cores:
    TRY, AGAIN = 10, 900  # frames per choice, and frames until the next round

    def __init__(self, total: int | None = None):
        total = total or os.cpu_count() or 2
        self.choices = sorted({n for n in (1, 2, 3, 4, 6, total // 2, total) if 1 <= n <= total})
        self.best = min(4, max(1, total // 2))
        self.times: dict[int, list[float]] = {}
        self.wait = 20  # let things settle first
        cv2.setNumThreads(self.best)

    def took(self, ms: float) -> None:
        """Report the time of one ordinary frame: one hand read, nothing special."""
        if self.wait > 0:
            self.wait -= 1
            if not self.wait:
                self.times = {n: [] for n in self.choices}
                cv2.setNumThreads(self.choices[0])
            return
        now = next(n for n in self.choices if len(self.times[n]) < self.TRY)
        self.times[now].append(ms)
        left = [n for n in self.choices if len(self.times[n]) < self.TRY]
        if left:
            cv2.setNumThreads(left[0])
            return
        # the first few frames after a change are slower, so they do not count
        self.best = min(self.choices, key=lambda n: float(np.median(self.times[n][3:])))
        cv2.setNumThreads(self.best)
        self.wait = self.AGAIN


def go_first() -> None:
    """Ask Windows to run Kairo slightly ahead of background programs. Nothing to do elsewhere."""
    if sys.platform == "win32":
        import ctypes

        above_normal = 0x8000
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), above_normal)
