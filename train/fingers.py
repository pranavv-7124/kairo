"""Train the finger reader on real hands. Run: python -m train.fingers"""
import numpy as np

from kairo.fingers import WEIGHTS, FingerReader, hand_size, measures
from train.real import hands

WANT = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0], [-1, 1, 1, 1]])  # open, closed, pointing, ok


def worse(points, want, seed=0):
    """The same real hands again, shaken and leaned away from the camera."""
    rng, sets = np.random.default_rng(seed), [(points, want)]
    size = hand_size(points)[:, None, None]
    for shake in (0.02, 0.04, 0.07, 0.07):
        turn = rng.uniform(0, np.pi, len(points))
        c, s = np.cos(turn), np.sin(turn)
        spin = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], 1)
        flat = np.stack([rng.uniform(0.5, 1, len(points)), np.ones(len(points))], -1)[:, None]
        sets.append(((points @ spin * flat + rng.normal(0, shake, points.shape) * size).astype(np.float32), want))
    return np.concatenate([a for a, _ in sets]), np.concatenate([b for _, b in sets])


def learn(points, want):
    points, want = worse(points, want)
    x, known = measures(points), want >= 0
    return fit(x[known], want[known].astype(float))


def fit(x, y, seed=0, hidden=16, steps=8000):
    rng = np.random.default_rng(seed)
    mean, spread = x.mean(0), x.std(0)
    x = (x - mean) / spread
    p = [rng.normal(0, 0.4, (x.shape[1], hidden)), np.zeros(hidden), rng.normal(0, 0.3, hidden), np.zeros(1)]
    m, v = [0 * q for q in p], [0 * q for q in p]
    for k in range(1, steps + 1):
        pick = rng.integers(0, len(x), 512)
        a, t = x[pick] + rng.normal(0, 0.05, (512, x.shape[1])), y[pick]
        h = np.tanh(a @ p[0] + p[1])
        e = (1 / (1 + np.exp(-(h @ p[2] + p[3]))) - t) / 512
        back = e[:, None] * p[2] * (1 - h * h)
        for i, g in enumerate([a.T @ back + 1e-4 * p[0], back.sum(0), h.T @ e + 1e-4 * p[2], e.sum(keepdims=True)]):
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g * g
            p[i] -= 0.01 * (1 - k / steps) * (m[i] / (1 - 0.9**k)) / (np.sqrt(v[i] / (1 - 0.999**k)) + 1e-8)
    return dict(mean=mean, spread=spread, a=p[0], b=p[1], c=p[2], d=p[3])


def main():
    points, kind, part = hands()
    want = WANT[kind]
    right = np.zeros((4, 2), int)
    for held in range(5):  # whole stretches of recording are held out, never single frames
        train, test = part != held, part == held
        np.savez(WEIGHTS, **learn(points[train], want[train]))
        said = FingerReader()(points[test])[:, 1:] > 0.5
        good = ((said == want[test]) | (want[test] < 0)).all(1)
        for k in range(4):
            right[k] += [good[kind[test] == k].sum(), (kind[test] == k).sum()]
    for name, (a, b) in zip(["open", "closed", "pointing", "ok sign"], right):
        print(f"{name:9} {a / b:6.1%} of {b} unseen real hands")
    np.savez(WEIGHTS, **{k: v.astype(np.float32) for k, v in learn(points, want).items()})


if __name__ == "__main__":
    main()
