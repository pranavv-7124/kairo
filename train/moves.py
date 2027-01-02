"""Train the moving-gesture network. Needs: pip install jax. Run: python -m train.moves"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from kairo.moves import NAMES, WEIGHTS

from .make import windows

SHAPES = {"w1": (5, 11, 40), "w2": (5, 40, 56), "w3": (3, 56, 64), "w4": (512, 56), "w5": (56, len(NAMES))}


def job(a):
    return windows(*a)


def invent(pool, streams, start, test=False, chunk=250):
    parts = pool.map(job, [(start + i, chunk, test) for i in range(streams // chunk)], chunksize=1)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--streams", type=int, default=120_000)
    ask.add_argument("--steps", type=int, default=36_000)
    ask.add_argument("--out", default=str(WEIGHTS))
    a = ask.parse_args()
    begin = time.time()
    with Pool(2) as pool:
        x, y = invent(pool, a.streams, 1000)
        tx, ty = invent(pool, 6000, 9_000_000, True)
    print(f"{len(x):,} examples to learn from, {len(tx):,} with unseen hands to check. {time.time() - begin:.0f} s", flush=True)
    print(dict(zip(NAMES, np.bincount(y, minlength=len(NAMES)).tolist())), flush=True)

    import jax
    import jax.numpy as jnp

    def forward(w, x, key=None):
        for i, step in ((1, 1), (2, 2), (3, 2)):
            k = w[f"w{i}"]
            pad = k.shape[0] // 2
            x = jax.lax.conv_general_dilated(x, k, (step,), [(pad, pad)], dimension_numbers=("NWC", "WIO", "NWC")) + w[f"b{i}"]
            x = jax.nn.relu(x)
        x = x.reshape(len(x), -1)
        if key is not None:
            x = x * jax.random.bernoulli(key, 0.8, x.shape) / 0.8
        return jax.nn.relu(x @ w["w4"] + w["b4"]) @ w["w5"] + w["b5"]

    rng, w = np.random.default_rng(0), {}
    for k, s in SHAPES.items():
        w[k] = jnp.array(rng.normal(0, np.sqrt(2 / np.prod(s[:-1])), s), jnp.float32)
        w["b" + k[1]] = jnp.zeros(s[-1])

    def loss(w, x, y, key):
        want = jax.nn.one_hot(y, len(NAMES)) * 0.96 + 0.04 / len(NAMES)
        return -(want * jax.nn.log_softmax(forward(w, x, key))).sum(1).mean()

    @jax.jit
    def step(w, m, v, mean, x, y, key, n):
        g = jax.grad(loss)(w, x, y, key)
        rate = 2e-3 * jnp.minimum(1, n / 500) * 0.5 * (1 + jnp.cos(jnp.pi * n / a.steps))
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
        w = jax.tree.map(lambda w, m, v: w - rate * ((m / (1 - 0.9**n)) / (jnp.sqrt(v / (1 - 0.999**n)) + 1e-8) + 0.005 * w), w, m, v)
        return w, m, v, jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b, mean, w)

    look = jax.jit(forward)
    groups = [np.flatnonzero(y == k) for k in range(len(NAMES))]
    share = np.array([330] + [33] * 11)  # almost half of every batch is "nothing happened"
    m = v = jax.tree.map(jnp.zeros_like, w)
    mean, key = w, jax.random.PRNGKey(0)
    for n in range(1, a.steps + 1):
        pick = np.concatenate([g[rng.integers(0, len(g), c)] for g, c in zip(groups, share)])
        key, k = jax.random.split(key)
        w, m, v, mean = step(w, m, v, mean, x[pick].astype(np.float32), y[pick].astype(np.int32), k, n)
        if n % 3000 == 0 or n == a.steps:
            said = np.concatenate([np.asarray(look(mean, tx[i : i + 4096].astype(np.float32))).argmax(1) for i in range(0, len(tx), 4096)])
            each = [float((said[ty == k] == k).mean()) for k in range(len(NAMES))]
            print(f"step {n:6} unseen hands {np.mean(said == ty):.3%}  weakest {NAMES[int(np.argmin(each))]} {min(each):.1%}  {time.time() - begin:.0f} s", flush=True)
            save = {}
            for k, q in mean.items():
                q = np.asarray(q)
                if k[0] == "w":
                    top = np.abs(q).max()
                    save[k], save["s" + k[1]] = np.round(q / top * 127).astype(np.int8), np.float32(top)
                else:
                    save[k] = q.astype(np.float32)
            np.savez_compressed(a.out, **save)
    print(dict(zip(NAMES, [round(e, 3) for e in each])))


if __name__ == "__main__":
    main()
