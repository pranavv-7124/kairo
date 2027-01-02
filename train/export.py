"""Copy the trained weights into the page, so that it can read moves without Python.
Run after training: python -m train.export"""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

from kairo.fingers import WEIGHTS as FINGERS
from kairo.moves import WEIGHTS as MOVES

PAGE = Path(__file__).resolve().parent.parent / "index.html"


def pack(a, scale=None):
    a = np.asarray(a)
    a = a if a.dtype == np.int8 else a.astype("<f4")
    item = {"s": list(a.shape), "d": base64.b64encode(a.tobytes()).decode()}
    return item if scale is None else {**item, "q": float(scale)}


def main(page=PAGE, moves=MOVES):
    out = {}
    with np.load(FINGERS) as w:
        out |= {"f_" + k: pack(w[k]) for k in w.files}
    with np.load(moves) as w:
        out |= {k: pack(w[k], w["s" + k[1]] if k[0] == "w" else None) for k in w.files if k[0] in "wb"}
    text = "<script>/*brain*/window.KAIRO_BRAIN=" + json.dumps(out, separators=(",", ":")) + "</script>"
    page = Path(page)
    new, n = re.subn(r"<script>/\*brain\*/.*?</script>", lambda _: text, page.read_text("utf-8"), flags=re.S)
    assert n == 1, "the page has no place for the weights"
    page.write_text(new, "utf-8", newline="\n")
    print(f"{len(text) / 1024:.0f} KB of weights in {page.name}")


if __name__ == "__main__":
    main(*sys.argv[1:])
