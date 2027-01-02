"""Invent camera recordings of one moving hand, with the faults real ones have.

Hand shapes are real. Movement is generated: every stream strings together gestures,
returns, drifting, fidgeting and half-finished moves, then is seen through a bad camera
(uneven 8-32 frames a second, shake, lag, lost frames, jumps). Each moment gets a label.
"""
import numpy as np

from kairo.fingers import FingerReader
from kairo.gestures import upright
from kairo.moves import NAMES, frame_numbers, table

from .real import hands

RATE = 60
ID = {n: i for i, n in enumerate(NAMES)}
SKIP = -1  # a moment too unclear to teach or to mark


class Shapes:
    def __init__(self, test: bool):
        points, kind, part = hands()
        keep = (part == 4) if test else (part != 4)
        points, kind = points[keep], kind[keep]
        out = FingerReader()(points)[:, 1:] > 0.5
        want = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], bool)[kind]
        good = (out == want).all(1) | (kind == 3)
        # keep hands seen roughly flat-on: the lean is added later, on purpose
        up = np.stack([upright(p, True) for p in points]).astype(np.float32)
        good &= (np.abs(up).max((1, 2)) < 3.2)
        self.kinds = [up[good & (kind == k)] for k in range(4)]
        self.kinds = [np.where((u[:, 5:6, :1] > u[:, 17:18, :1]), u * (-1, 1), u) for u in self.kinds]

    def pick(self, rng, k):
        return self.kinds[k][rng.integers(len(self.kinds[k]))]


def ease(n, rng):
    """0 to 1 in n steps, slow-fast-slow, with an uneven peak like a real arm."""
    u = np.linspace(0, 1, max(n, 2)) ** rng.uniform(0.75, 1.35)
    return u * u * u * (10 + u * (6 * u - 15))


class Stream:
    def __init__(self, rng, shapes, seconds=14.0):
        self.rng, self.shapes = rng, shapes
        self.n = int(seconds * RATE)
        self.x, self.y = [0.0], [0.0]        # in hand lengths
        self.z, self.open, self.lean = [0.0], [1.0], [0.0]  # log size, 1 open to 0 fist, sideways lean
        self.fx, self.fy = [0.0], [0.0]      # the fingertip's own travel, on top of the palm's
        self.label, self.need = [0], [0]     # need: the moment from which the camera must have watched
        self.base = 1.0  # how open the hand is between moves

    def put(self, x=None, y=None, z=None, open_=None, lean=None, label=0, fx=None, fy=None):
        m = max(len(v) for v in (x, y, z, open_, lean) if v is not None)
        for old, new in ((self.x, x), (self.y, y), (self.z, z), (self.open, open_), (self.lean, lean)):
            old.extend(new if new is not None else [old[-1]] * m)
        for old, new in ((self.fx, fx), (self.fy, fy)):
            old.extend(new if new is not None else np.linspace(old[-1], 0, m))
        self.label.extend([label] * m)
        self.need.extend([len(self.need)] * m)

    def done(self, name, n, early=0.15, late=0.38):
        """Label the last n frames as a move: unclear while it forms, the name once it is made."""
        lab, k = self.label, max(1, int(n * early))
        start = len(lab) - n
        for i in range(start + int(n * 0.45), len(lab) - k):
            lab[i] = SKIP
        for i in range(len(lab) - k, len(lab)):
            lab[i] = ID[name]
        for i in range(start, len(lab)):
            self.need[i] = start + int(n * 0.1)
        self.tail = (ID[name], int(late * RATE))

    def finish(self):
        """After a move the name stays true for a moment, then fades."""
        name, left = self.tail
        watch = self.need[self.mark - 1]
        for i in range(self.mark, min(self.mark + left + int(0.15 * RATE), len(self.label))):
            if self.label[i] == 0:
                self.label[i] = name if i < self.mark + left else SKIP
                self.need[i] = watch

    # ---- things that are gestures
    def swipe(self, name):
        r = self.rng
        way = {"swipe-left": np.pi, "swipe-right": 0, "swipe-up": -np.pi / 2, "swipe-down": np.pi / 2}[name] + np.clip(r.normal(0, 0.16), -0.42, 0.42)
        reach, n = r.uniform(1.5, 6), int(r.uniform(0.14, 0.55) * RATE)
        if reach / n * RATE < 4.5:
            n = int(reach / 4.5 * RATE)
        u, bow = ease(n, r), r.normal(0, 0.12) * reach
        a, b = u * reach, np.sin(np.pi * u) * bow
        side = r.normal(0, 0.5) if "left" in name or "right" in name else 0
        self.put(self.x[-1] + a * np.cos(way) - b * np.sin(way), self.y[-1] + a * np.sin(way) + b * np.cos(way),
                 self.z[-1] + u * r.normal(0, 0.08), lean=self.lean[-1] + side * np.sin(np.pi * u))
        self.done(name, n)
        return way, reach

    def circle(self, name):
        r = self.rng
        sign = 1 if name == "clockwise" else -1
        turns = r.choice([r.uniform(1.0, 1.25), r.uniform(1.25, 3)])
        pace = r.uniform(0.4, 1.25)
        n = int(turns * pace * RATE)
        R, flat, tilt, start = np.exp(r.uniform(np.log(0.2), np.log(1.8))), r.uniform(0.65, 1), r.uniform(0, np.pi), r.uniform(0, 2 * np.pi)
        u = np.linspace(0, 1, n)
        u = u + 0.06 * np.sin(2 * np.pi * u * r.integers(1, 4) + r.uniform(0, 6)) / 3
        t = start + sign * 2 * np.pi * turns * u
        gx, gy = R * np.cos(t), R * flat * np.sin(t)
        gx, gy = gx * np.cos(tilt) - gy * np.sin(tilt), gx * np.sin(tilt) + gy * np.cos(tilt)
        drift = r.normal(0, 0.4, 2)
        size = len(self.label)
        # small circles are often drawn by the finger while the palm hardly moves
        palm = r.uniform(0.15, 1) if R < 0.7 and r.random() < 0.6 else 1
        gx, gy = gx - gx[0], gy - gy[0]
        self.put(self.x[-1] + gx * palm + drift[0] * u, self.y[-1] + gy * palm + drift[1] * u, fx=gx * (1 - palm), fy=gy * (1 - palm))
        full = int(n * 0.92 / turns)
        for i in range(n):
            self.need[size + i] = size + max(0, i - full)
            self.label[size + i] = ID[name] if i >= full else SKIP if i > full * 0.5 else 0
        self.tail = (ID[name], int(0.25 * RATE))

    def wave(self, name="wave"):
        r = self.rng
        swings, pace, wide = r.integers(4, 9), r.uniform(0.13, 0.32), r.uniform(0.45, 2)
        n = int(swings * pace * RATE)
        t = np.linspace(0, swings * np.pi, n)
        grow = np.minimum(1, np.linspace(0.6, 2, n)) * r.uniform(0.85, 1)
        w = np.sin(t) * wide / 2 * grow
        size = len(self.label)
        self.put(self.x[-1] + w, self.y[-1] + np.abs(w) * r.uniform(0, 0.25) + r.normal(0, 0.25) * np.linspace(0, 1, n), lean=self.lean[-1] + np.sin(t) * r.uniform(0, 0.35))
        full = int(n * 3.1 / swings)
        for i in range(n):
            self.need[size + i] = size + max(0, i - full)
            self.label[size + i] = ID[name] if i >= full else SKIP if i > full * 0.55 else 0
        self.tail = (ID[name], int(0.2 * RATE))

    def near(self, name):
        r = self.rng
        n, grow = int(r.uniform(0.2, 0.75) * RATE), r.uniform(0.3, 0.9) * (1 if name == "push" else -1)
        u = ease(n, r)
        self.put(self.x[-1] + u * r.normal(0, 0.3), self.y[-1] + u * r.normal(0, 0.35), self.z[-1] + u * grow)
        self.done(name, n)

    def grip(self, name):
        r = self.rng
        end, n = (r.uniform(0, 0.08), 0) if name == "grab" else (r.uniform(0.92, 1), 0)
        n = int(r.uniform(0.08, 0.45) * RATE)
        u = ease(n, r)
        self.put(self.x[-1] + u * r.normal(0, 0.25), self.y[-1] + u * r.normal(0, 0.25), open_=self.open[-1] + u * (end - self.open[-1]))
        self.done(name, n)
        self.base = end

    # ---- things that are not
    def still(self, lo=0.25, hi=1.4):
        n = int(self.rng.uniform(lo, hi) * RATE)
        k = np.cumsum(self.rng.normal(0, 0.004, (2, n)), 1)
        self.put(self.x[-1] + k[0], self.y[-1] + k[1])

    def drift(self):
        """Going somewhere, without hurry."""
        r = self.rng
        reach, n = r.uniform(0.5, 5), 0
        n = int(reach / r.uniform(0.6, 2.6) * RATE)
        u, way = ease(n, r), r.uniform(0, 2 * np.pi)
        self.put(self.x[-1] + u * reach * np.cos(way), self.y[-1] + u * reach * np.sin(way), self.z[-1] + u * r.normal(0, 0.12))

    def small(self):
        """A quick twitch, too short to mean anything."""
        r = self.rng
        n, reach, way = int(r.uniform(0.1, 0.3) * RATE), r.uniform(0.1, 0.8), r.uniform(0, 2 * np.pi)
        u = ease(n, r)
        self.put(self.x[-1] + u * reach * np.cos(way), self.y[-1] + u * reach * np.sin(way))

    def slant(self):
        """Fast but diagonal: neither left-right nor up-down."""
        r = self.rng
        n, reach, way = int(r.uniform(0.2, 0.55) * RATE), r.uniform(1.5, 4), np.pi / 4 + r.integers(4) * np.pi / 2 + r.normal(0, 0.06)
        u = ease(n, r)
        self.put(self.x[-1] + u * reach * np.cos(way), self.y[-1] + u * reach * np.sin(way))

    def arc(self):
        """Half a circle, then it stops."""
        r = self.rng
        turn, R, start = r.uniform(0.2, 0.58) * 2 * np.pi * r.choice([-1, 1]), r.uniform(0.3, 1.2), r.uniform(0, 2 * np.pi)
        n = int(abs(turn) / 2 / np.pi * r.uniform(0.6, 1.5) * RATE)
        t = start + ease(n, r) * turn
        # wide fast arcs look like swipes, so those are left unmarked
        self.put(self.x[-1] + R * (np.cos(t) - np.cos(start)), self.y[-1] + R * (np.sin(t) - np.sin(start)), label=SKIP if R > 0.7 else 0)

    def talk(self):
        """Hands moving while someone talks."""
        r = self.rng
        n = int(r.uniform(0.8, 2.6) * RATE)
        t, x, y, z = np.arange(n) / RATE, 0, 0, 0
        for _ in range(3):
            f = r.uniform(0.2, 1.3)
            big = r.uniform(0.1, 0.5) / f**0.7
            a, b = r.uniform(0, 6, 2)
            x, y = x + big * (np.sin(6.28 * f * t + a) - np.sin(a)), y + big * (np.sin(6.28 * f * t * r.uniform(0.7, 1.4) + b) - np.sin(b))
            z = z + 0.06 * (np.sin(6.28 * f * t + b) - np.sin(b))
        o = np.clip(self.open[-1] + 0.12 * np.sin(6.28 * r.uniform(0.3, 1) * t), 0, 1)
        o += (self.open[-1] - o[0]) * np.exp(-t * 8)
        self.put(self.x[-1] + x, self.y[-1] + y, self.z[-1] + z, open_=o, lean=self.lean[-1] * np.exp(-t) + 0.3 * np.sin(2 * t) * r.normal())

    def half_grip(self):
        """Fingers relax or tighten a little."""
        r = self.rng
        n, to = int(r.uniform(0.2, 0.9) * RATE), np.clip(self.open[-1] + r.choice([-1, 1]) * r.uniform(0.1, 0.35), 0, 1)
        self.put(open_=self.open[-1] + ease(n, r) * (to - self.open[-1]))

    def slow_grip(self):
        r, to = self.rng, 0.0 if self.open[-1] > 0.5 else 1.0
        n = int(r.uniform(1.6, 2.6) * RATE)
        self.put(open_=self.open[-1] + ease(n, r) * (to - self.open[-1]))

    def build(self, only=None):
        r = self.rng
        if r.random() < 0.4:
            self.open[-1] = r.uniform(0, 0.1)
        self.still(0.1, 1.6)
        self.events = []
        quiet = [self.still, self.drift, self.small, self.slant, self.arc, self.talk, self.half_grip, self.slow_grip]
        while len(self.x) < self.n:
            self.mark = None
            if r.random() < (0.55 if only is None else 0.0):
                can = [n for n in NAMES[1:] if not (n == "grab" and self.open[-1] < 0.8) and not (n == "release" and self.open[-1] > 0.2)]
                if abs(self.z[-1]) > 0.45:
                    can.remove("push" if self.z[-1] > 0 else "pull")
                weight = np.array([{"grab": 4, "release": 5, "push": 1.3, "pull": 1.3, "wave": 0.6}.get(n, 0.8 if "clock" in n else 1.2) for n in can])
                name = can[r.choice(len(can), p=weight / weight.sum())]
                begin = len(self.label)
                back = None
                if name.startswith("swipe"):
                    back = self.swipe(name)
                elif "clockwise" in name:
                    self.circle(name)
                elif name == "wave":
                    self.wave()
                elif name in ("push", "pull"):
                    self.near(name)
                else:
                    self.grip(name)
                self.mark = len(self.label)
                self.events.append((name, begin, self.mark))
                if r.random() < 0.75:
                    self.still(0.08, 0.8)
                if back and r.random() < 0.5:  # the hand comes back, slower
                    way, reach = back
                    n = int(reach / r.uniform(1.0, 3.2) * RATE)
                    u = ease(n, r) * reach * r.uniform(0.6, 1)
                    self.put(self.x[-1] - u * np.cos(way), self.y[-1] - u * np.sin(way))
                elif name in ("push", "pull") and r.random() < 0.6:
                    n = int(r.uniform(1.0, 1.8) * RATE)
                    self.put(z=self.z[-1] * (1 - ease(n, r)))
                self.finish()
            else:
                quiet[r.choice(len(quiet), p=[0.16, 0.2, 0.12, 0.09, 0.1, 0.2, 0.07, 0.06])]()
        return self

    def seen(self, hard=1.0):
        """What a webcam and a hand tracker would report."""
        r = self.rng
        x, y, z, o, lean = (np.array(v) for v in (self.x, self.y, self.z, self.open, self.lean))
        fx, fy = np.array(self.fx), np.array(self.fy)
        lab, total = np.array(self.label), len(self.x) / RATE
        fps = r.uniform(8, 32)
        gaps = np.maximum(r.normal(1 / fps, 0.12 / fps, int(total * fps * 1.3)), 0.012)
        slow = r.random(len(gaps)) < 0.02 * hard
        gaps[slow] += r.uniform(0.05, 0.25, slow.sum())
        t = np.cumsum(gaps)
        t = t[t < total - 0.05]
        if r.random() < 0.3:  # the hand comes into view part-way
            t = t[t > r.uniform(0, 2)]
        i = (t * RATE).astype(int)
        # blend between two real hand shapes as the hand opens and closes
        a = self.shapes.pick(r, 0 if r.random() < 0.85 else 3)
        b = self.shapes.pick(r, 1)
        if r.random() < 0.3 and not any(e[0] in ("grab", "release") for e in self.events):
            a = b = self.shapes.pick(r, 2)  # a pointing hand all the way
        m = o[i][:, None, None]
        p = a * m + b * (1 - m)
        angle = r.normal(0, 0.45) + 0.12 * np.sin(t * r.uniform(0.5, 2) + r.uniform(0, 6)) + lean[i] * 0.5
        p = p * np.stack([np.cos(lean[i] + r.normal(0, 0.25)), np.cos(np.full(len(t), r.normal(0, 0.3)))], -1)[:, None]
        if r.random() < 0.5:
            p = p * (-1, 1)
        c, s = np.cos(angle), np.sin(angle)
        p = np.einsum("nij,nkj->nki", np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], 1), p)
        share = np.array([0.2, 0.5, 0.8, 1.0])
        p[:, 5:9, 0] += fx[i][:, None] * share
        p[:, 5:9, 1] += fy[i][:, None] * share
        size = r.uniform(28, 170)
        px = size * np.exp(z[i])
        shake = r.choice([0.008, 0.02, 0.045], p=[0.4, 0.4, 0.2]) * hard
        noise = r.normal(0, shake, p.shape) + r.normal(0, shake * 0.8, (len(t), 1, 2))
        p = (p + noise) * px[:, None, None] + np.stack([x[i], y[i]], -1)[:, None] * size
        out = np.zeros(len(t), bool)
        if r.random() < 0.35 * hard:  # single wrong frames
            bad = r.random(len(t)) < 0.02
            p[bad] += r.normal(0, 0.5, (bad.sum(), 21, 2)) * px[bad, None, None]
        if r.random() < 0.5:  # fast hands are lost for a few frames
            speed = np.hypot(np.gradient(x), np.gradient(y))[i] * RATE
            out |= (speed > 6) & (r.random(len(t)) < 0.3)
        out |= r.random(len(t)) < 0.01 * hard
        keep = ~out
        return t[keep], p[keep].astype(np.float32), lab, total


READER = None


def windows(seed, streams, test=False, per=22):
    """Tables and their labels from freshly invented streams."""
    global READER
    READER = READER or FingerReader()
    rng = np.random.default_rng(seed)
    shapes = Shapes(test)
    xs, ys = [], []
    for _ in range(streams):
        s = Stream(rng, shapes).build()
        t, p, lab, total = s.seen()
        if len(t) < 10:
            continue
        raw = frame_numbers(p, READER(p))
        when = rng.choice(t[5:], min(per * 3, len(t) - 5), replace=False)
        at = (when * RATE).astype(int)
        mark = lab[at]
        # sometimes the hand has only just come into view
        cut = np.where(rng.random(len(when)) < 0.35, when - rng.uniform(0.35, 1.6, len(when)), 0)
        ok = (mark >= 0) & ((mark == 0) | (np.array(s.need)[at] / RATE >= cut - 0.03))
        when, mark, cut = when[ok], mark[ok], cut[ok]
        pick = np.concatenate([np.flatnonzero(mark == k)[: per // 2 if k == 0 else 5] for k in range(len(NAMES))])
        for j in pick:
            seen = t >= cut[j]
            xs.append(table(t[seen], raw[seen], when[j]))
            ys.append(mark[j])
    return np.stack(xs).astype(np.float16), np.array(ys, np.int8)
