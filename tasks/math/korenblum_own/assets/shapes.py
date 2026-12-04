"""Building blocks for pairs (f, g): from sciel.task import asset; shapes = asset("shapes").

All polynomials are real coefficient lists in binary64, constant term first; binary64 values are exact rationals, so
a pair built here is scored exactly as returned. ||p||^2 = sum p_n^2 / (n + 1).
"""

from fractions import Fraction

import numpy as np
from scipy.linalg import eigh

from sciel.task import asset

bergman = asset("bergman")


def multiply(*ps) -> np.ndarray:
    """Product of coefficient lists."""
    out = np.array([1.0])
    for p in ps:
        out = np.convolve(out, np.asarray(p, dtype=float))
    return out


def exact_multiply(*ps) -> list:
    """Product of coefficient lists in exact rationals: keeps |N psi| = |D psi| on |z| = 1 exactly when |N| = |D|
    there, which binary64 products lose to rounding."""
    out = [Fraction(1)]
    for p in ps:
        q = [Fraction(float(x)) if not isinstance(x, (int, Fraction)) else Fraction(x) for x in p]
        new = [Fraction(0)] * (len(out) + len(q) - 1)
        for i, x in enumerate(out):
            if x:
                for j, y in enumerate(q):
                    new[i + j] += x * y
        out = new
    return out


def power(p, k) -> np.ndarray:
    """p^k."""
    return multiply(*([p] * int(k))) if k > 0 else np.array([1.0])


def spread(p, n) -> np.ndarray:
    """p(z^n)."""
    out = np.zeros((len(p) - 1) * n + 1)
    out[::n] = np.asarray(p, dtype=float)
    return out


def from_zeros(zeros, n=1) -> np.ndarray:
    """prod (z^n - w) over zeros w; a complex w brings its conjugate, so the coefficients stay real."""
    out = np.array([1.0])
    for w in zeros:
        w = complex(w)
        if abs(w.imag) > 0:
            out = np.convolve(out, spread([abs(w) ** 2, -2 * w.real, 1.0], n))
        else:
            out = np.convolve(out, spread([-w.real, 1.0], n))
    return out


def blaschke(zeros, n=1) -> tuple:
    """(N, D) with N / D = prod (z^n - w) / (1 - conj(w) z^n), unimodular on |z| = 1 for |w| < 1: N is from_zeros and
    D its reversal, so |N| = |D| on the unit circle exactly."""
    num = from_zeros(zeros, n)
    return num, num[::-1].copy()


def series_inverse(p, k) -> np.ndarray:
    """The first k + 1 Taylor coefficients of 1 / p (p[0] != 0): an outer factor when p has no zeros in the disk."""
    p = np.asarray(p, dtype=float)
    out = np.zeros(k + 1)
    for j in range(k + 1):
        m = min(j, len(p) - 1)
        out[j] = ((1.0 if j == 0 else 0.0) - float(np.dot(p[1:m + 1], out[j - 1::-1][:m]))) / p[0]
    return out


def gram(p, k, step=1) -> np.ndarray:
    """Bergman Gram matrix of p z^(step j), j = 0..k."""
    p = np.asarray(p, dtype=float)
    size = len(p) + step * k
    rows = np.zeros((k + 1, size))
    for j in range(k + 1):
        rows[j, step * j:step * j + len(p)] = p
    return (rows / np.arange(1, size + 1)) @ rows.T


def best_weight(num, den, k, step=1) -> tuple:
    """(ratio, psi): psi(z) = sum psi_j z^(step j), j <= k, maximizing ||num psi||^2 / ||den psi||^2, a generalized
    eigenproblem on the two Gram matrices. With |num| <= |den| on the annulus, ratio > 1 means the pair
    (num psi, den psi) has ||f|| > ||g||."""
    a, b = gram(num, k, step), gram(den, k, step)
    values, vectors = eigh(a, b + 1e-300 * np.eye(k + 1))
    psi = vectors[:, -1]
    return float(values[-1]), spread(psi / np.max(np.abs(psi)), step)


def norm2(p) -> float:
    """||p||^2 in floating point."""
    return bergman.norm2_float(p)


def scaled(f, g, factor) -> tuple:
    """(f, factor g) with factor rounded to binary64."""
    return np.asarray(f, dtype=float), float(factor) * np.asarray(g, dtype=float)


def certified(f, g, margin=1e-10):
    """(c, f, g) with c = bergman.smallest_c(f, g, margin) after the evaluator's exact check, or None. Fractions
    stay exact; anything else is read as binary64."""
    f, g = [x if isinstance(x, Fraction) else float(x) for x in f], [x if isinstance(x, Fraction) else float(x) for x in g]
    if bergman.gap(f, g) <= 0:
        return None
    c = bergman.smallest_c(f, g, margin)
    if c is None:
        return None
    try:
        bergman.check(c, f, g)
    except ValueError:
        return None
    return c, f, g


def simple(scale=1.4142) -> tuple:
    """Our plain start: f = 1, g = scale z. ||f||^2 = 1 > ||g||^2 = scale^2 / 2 for scale < sqrt 2, and |f| <= |g|
    exactly for |z| >= 1 / scale; c = (1 + 1e-9) / scale leaves the certified check its strict margin."""
    return (1 + 1e-9) / scale, [1.0], [0.0, float(scale)]
