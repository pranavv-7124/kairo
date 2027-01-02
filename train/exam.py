"""Three exams for the moving-gesture network. Run: python -m train.exam [weights.npz]"""
import sys

import numpy as np

from kairo.fingers import FingerReader
from kairo.moves import NAMES, MoveNet, MoveReader, frame_numbers, table

from .make import Shapes, Stream
from .real import hands, paths


def streams(net, fingers, count=400, seed=77_000_000):
    """Live play: how many moves are caught, mixed up or imagined, with hands it never saw."""
    rng, shapes = np.random.default_rng(seed), Shapes(True)
    got, wrong, missed, extra, quiet = {n: 0 for n in NAMES}, {n: 0 for n in NAMES}, {n: 0 for n in NAMES}, {n: 0 for n in NAMES}, 0.0
    lag = []
    for _ in range(count):
        s = Stream(rng, shapes).build()
        t, p, _, total = s.seen()
        out = fingers(p)
        reader, said = MoveReader(net), []
        for a, b, c in zip(t, p, out):
            m = reader.add(a, b, c)
            if m:
                said.append((a, m.name))
        used = set()
        for name, begin, end in s.events:
            begin, end = begin / 60, end / 60
            if begin < t[0] or end > total - 0.5:
                continue
            near = [i for i, (a, _) in enumerate(said) if begin + 0.1 < a < end + 0.6 and i not in used]
            hit = [i for i in near if said[i][1] == name]
            if hit:
                used.add(hit[0])
                got[name] += 1
                lag.append(said[hit[0]][0] - end)
            elif near:
                wrong[name] += 1
            else:
                missed[name] += 1
        known = [(b / 60, e / 60 + 0.6) for _, b, e in s.events]
        for i, (a, name) in enumerate(said):
            if i not in used and not any(b < a < e for b, e in known):
                extra[name] += 1
        quiet += total
    total = sum(got.values()) + sum(wrong.values()) + sum(missed.values())
    print(f"Live streams: {total} moves, {sum(got.values()) / total:.1%} right, {sum(wrong.values()) / total:.1%} mixed up, {sum(missed.values()) / total:.1%} missed, "
          f"{sum(extra.values()) / quiet * 60:.2f} imagined per minute, usual delay {np.median([v for v in lag if v > 0]) * 1000:.0f} ms")
    for n in NAMES[1:]:
        k = got[n] + wrong[n] + missed[n]
        print(f"   {n:14}{got[n] / k:6.1%} of {k:4}   imagined {extra[n]}")


def turned(path):
    d = np.diff(path, axis=0)
    d = d[np.hypot(*d.T) > 1.5]
    if len(d) < 4:
        return 0
    a = np.arctan2(d[:, 1], d[:, 0])
    return np.degrees(((np.diff(a) + np.pi) % (2 * np.pi) - np.pi).sum())


def real(net, fingers):
    """Real fingertips. The recordings hold no clock and no hand size, so several are tried."""
    path, kind = paths()
    points, k, _ = hands()
    from kairo.fingers import hand_size
    point = points[k == 2]
    point = point / hand_size(point)[:, None, None]
    good = fingers(point)[:, 1:] > 0.5
    point = point[(good == [True, False, False, False]).all(1)]
    rng = np.random.default_rng(5)
    angle = np.array([turned(q) for q in path])
    span = path[:, -1] - path[:, 0]
    along = np.hypot(*span.T)
    way = np.degrees(np.arctan2(span[:, 1], span[:, 0]))
    for fps in (15, 20, 25):
        for size in (80, 110):
            x = []
            for q in path:
                h = point[rng.integers(len(point))] * size
                p = np.stack([h - h[8] + a for a in q]).astype(np.float32)
                t = np.arange(16) / fps
                x.append(table(t, frame_numbers(p, fingers(p)), t[-1]))
            c = net(np.stack(x))
            said = np.where(c.max(1) > MoveReader.SURE, c.argmax(1), 0)
            still, cw, cc = kind == 0, (kind == 1) & (angle > 330), (kind == 2) & (angle < -330)
            speed = along / size / (15 / fps)
            row = [f"still quiet {(said[still] == 0).mean():.1%}", f"clockwise {(said[cw] == 5).mean():.1%} of {cw.sum()} (backwards {(said[cw] == 6).mean():.1%})",
                   f"anticlockwise {(said[cc] == 6).mean():.1%} of {cc.sum()} (backwards {(said[cc] == 5).mean():.1%})"]
            fast = (kind == 3) & (along / size > 1.7) & (speed > 4.5)
            right = tot = opposite = 0
            for name, deg in ((1, 180), (2, 0), (3, -90), (4, 90)):
                off = np.abs((way - deg + 180) % 360 - 180)
                pick = fast & (off < 25)
                tot += pick.sum(); right += (said[pick] == name).sum(); opposite += ((said[pick] > 0) & (said[pick] != name)).sum()
            row.append(f"quick straight moves named as the right swipe {right}/{tot}, wrong name {opposite}")
            print(f"Real fingertips at {fps} fps, {size} px hand: " + ", ".join(row))


if __name__ == "__main__":
    from pathlib import Path
    from kairo.moves import WEIGHTS
    net, fingers = MoveNet(Path(sys.argv[1]) if len(sys.argv) > 1 else WEIGHTS), FingerReader()
    streams(net, fingers)
    real(net, fingers)
