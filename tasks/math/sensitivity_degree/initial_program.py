# EVOLVE-BLOCK-START
import os
import time

import numpy as np
from sciel.population import population
from sciel.task import asset, keep

b = asset("boolean")


def candidate():
    """
    A Boolean function f on n <= 24 bits with max sensitivity s and real degree d, log s / log d as large as possible.

    Returns:
        {"n": n, "truth_table": ...}: b.make(tt) for a 0/1 array tt of length 2^n, bit i of the index is variable i.
    """
    deadline = time.time() + 0.4 * float(os.environ.get("SCIEL_STAGE_SECONDS", "30"))
    g = b.nae(3)
    views = [p for p in population() if p.get("output")]
    if not views:
        best = b.make(b.compose(g, [g, g, np.array([0, 1], dtype=np.uint8)]))
        keep(best)
        return best
    parent = b.load(next((p for p in views if p["parent"]), views[0])["output"])
    gadgets = [np.array([0, 1], dtype=np.uint8), g]
    if b.nvars(parent) <= 12:
        gadgets.append(parent)
    rng = np.random.default_rng(int(time.time() * 1e6) % 2**32)
    best, value = None, -1.0
    while time.time() < deadline:
        k = int(rng.integers(2, 6))
        w = rng.integers(0, 2, k + 1).astype(np.uint8)
        w[0], w[1] = 0, 1
        outer = b.from_weights(k, w)
        inners = [gadgets[int(rng.integers(len(gadgets)))] for _ in range(k)]
        if sum(b.nvars(x) for x in inners) > 16:
            continue
        tt = b.compose(outer, inners)
        n, d, s, e = b.score(tt)
        if d >= 2 and e > value:
            best, value = b.make(tt), e
            keep(best)
    return best if best is not None else b.make(parent)


# EVOLVE-BLOCK-END
