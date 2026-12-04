# EVOLVE-BLOCK-START
import os
import time

import numpy as np
from sciel.task import asset, keep

bergman = asset("bergman")
shapes = asset("shapes")


def _pair(factors, k):
    """f = N psi and g = s z D psi for N / D a product of Blaschke-type factors (zeros w at exponents n), psi the
    best weight of degree k, and s just below sqrt of the best ratio, so ||f|| > ||g|| and |f| < |g| on |z| = 1."""
    num, den = np.array([1.0]), np.array([1.0])
    for zeros, n in factors:
        a, b = shapes.blaschke(zeros, n)
        num, den = shapes.multiply(num, a), shapes.multiply(den, b)
    den = shapes.multiply([0.0, 1.0], den)
    if len(den) + k > bergman.MAX_DEGREE + 1:
        return None
    ratio, psi = shapes.best_weight(num, den, k)
    if not np.isfinite(ratio) or ratio <= 1 + 1e-9:
        return None
    f, g = shapes.scaled(shapes.multiply(num, psi), shapes.multiply(den, psi), np.sqrt(ratio) * (1 - 1e-9))
    return shapes.certified(f, g)


def korenblum_pair() -> tuple:
    """
    Construct real polynomials f, g and c in (0, 1) with |f| <= |g| on c < |z| < 1 and ||f|| > ||g|| in the Bergman
    space, proving Korenblum's constant is below c; the smaller c the better.

    Returns:
        (c, f, g): c a float, f and g coefficient lists (constant term first) of ints, floats or Fractions.
    """
    deadline = time.time() + 0.6 * float(os.environ.get("SCIEL_STAGE_SECONDS", "30"))
    best = shapes.simple()
    keep(best)
    rng = np.random.default_rng(int(time.time() * 1e6) % 2**32)
    while time.time() < deadline:
        factors = []
        for _ in range(int(rng.integers(1, 3))):
            w = complex(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6) * (rng.random() < 0.3))
            factors.append(([w], int(rng.integers(1, 4))))
        found = _pair(factors, int(rng.integers(0, 12)))
        if found is not None and found[0] < best[0]:
            best = found
            keep(best)
    return best


# EVOLVE-BLOCK-END
