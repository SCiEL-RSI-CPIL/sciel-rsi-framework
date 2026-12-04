"""Exact tools for Boolean functions f: {0,1}^n -> {0,1} given as truth tables: tt[x] = f(x), bit i of the index x
is variable i. Degree is the real degree of the multilinear polynomial (an integer Moebius transform), sensitivity is
the maximum over all 2^n points of the number of sensitive bits."""

import base64
import math
import zlib

import numpy as np

MAX_N = 24


def popcounts(n):
    """Hamming weights of 0..2^n - 1 as uint8."""
    w = np.zeros(1 << n, dtype=np.uint8)
    for i in range(n):
        w[1 << i:2 << i] = w[:1 << i] + 1
    return w


def table(candidate):
    """The uint8 truth table and n of {"n": n, "truth_table": ...}: a 0/1 array or list of length 2^n, a hex string of
    length 2^n / 4 (nibble k holds bits 4k..4k+3, least significant first), or the packed string of pack()."""
    if not isinstance(candidate, dict) or "n" not in candidate or "truth_table" not in candidate:
        raise ValueError('candidate must be {"n": n, "truth_table": ...}')
    n = int(candidate["n"])
    if not 2 <= n <= MAX_N:
        raise ValueError(f"n must be between 2 and {MAX_N}")
    t = candidate["truth_table"]
    if isinstance(t, str) and t.startswith("z:"):
        bits = np.frombuffer(zlib.decompress(base64.b64decode(t[2:])), dtype=np.uint8)
        tt = np.unpackbits(bits, bitorder="little")[:1 << n]
    elif isinstance(t, str):
        if len(t) * 4 != 1 << n:
            raise ValueError("hex truth table must have 2^n / 4 digits")
        lut = np.full(256, 255, dtype=np.uint8)
        for k, ch in enumerate("0123456789abcdef"):
            lut[ord(ch)] = lut[ord(ch.upper())] = k
        val = lut[np.frombuffer(t.encode("latin-1"), dtype=np.uint8)]
        if (val > 15).any():
            raise ValueError("truth table is not hex")
        tt = ((val[:, None] >> np.arange(4, dtype=np.uint8)) & 1).astype(np.uint8).ravel()
    else:
        tt = np.asarray(t).ravel()
        if tt.size and not np.isin(tt, (0, 1)).all():
            raise ValueError("truth table entries must be 0 or 1")
        tt = tt.astype(np.uint8)
    if tt.size != 1 << n:
        raise ValueError("truth table must have 2^n entries")
    return np.ascontiguousarray(tt, dtype=np.uint8), n


def nvars(tt):
    """n with len(tt) = 2^n."""
    n = len(tt).bit_length() - 1
    if len(tt) != 1 << n:
        raise ValueError("length is not a power of two")
    return n


def moebius(tt, n=None):
    """Integer coefficients c[S] of f = sum_S c[S] prod_{i in S} x_i (int32 is exact: |c[S]| <= 2^(|S| - 1))."""
    n = nvars(tt) if n is None else n
    c = np.asarray(tt, dtype=np.int32).copy()
    for i in range(n):
        v = c.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return c


def degree(tt, n=None):
    """Exact real degree: the largest |S| with a nonzero Moebius (equivalently Fourier) coefficient."""
    n = nvars(tt) if n is None else n
    c = moebius(tt, n)
    nz = c != 0
    return int(popcounts(n)[nz].max()) if nz.any() else 0


def sensitivities(tt, n=None):
    """Number of sensitive bits at every point, as uint8 of length 2^n."""
    n = nvars(tt) if n is None else n
    tt = np.asarray(tt, dtype=np.uint8)
    cnt = np.zeros(1 << n, dtype=np.uint8)
    for i in range(n):
        v = tt.reshape(-1, 2, 1 << i)
        d = v[:, 0, :] ^ v[:, 1, :]
        w = cnt.reshape(-1, 2, 1 << i)
        w[:, 0, :] += d
        w[:, 1, :] += d
    return cnt


def sensitivity(tt, n=None):
    """Max sensitivity s(f)."""
    return int(sensitivities(tt, n).max())


def sensitivity_at(tt, n, x):
    """Number of bits of x whose flip changes f."""
    return int(sum(int(tt[x]) != int(tt[x ^ (1 << i)]) for i in range(n)))


def full_sensitivity_points(tt, n=None):
    """Indices x at which all n bits are sensitive."""
    n = nvars(tt) if n is None else n
    return np.flatnonzero(sensitivities(tt, n) == n)


def from_weights(n, values):
    """The symmetric function f(x) = values[|x|], values of length n + 1."""
    values = np.asarray(values, dtype=np.uint8)
    if len(values) != n + 1:
        raise ValueError("values must have n + 1 entries")
    return values[popcounts(n)]


def from_block_weights(sizes, value):
    """f(x) = value(w) with w the tuple of Hamming weights of consecutive blocks of the given sizes; value is a
    callable or an array of shape (sizes[0] + 1, ...)."""
    n = sum(sizes)
    x = np.arange(1 << n, dtype=np.int64)
    ws, off = [], 0
    for m in sizes:
        ws.append(popcounts(m)[(x >> off) & ((1 << m) - 1)].astype(np.int64))
        off += m
    if callable(value):
        grid = np.zeros([m + 1 for m in sizes], dtype=np.uint8)
        for idx in np.ndindex(*grid.shape):
            grid[idx] = int(value(idx)) & 1
    else:
        grid = np.asarray(value, dtype=np.uint8)
    return grid[tuple(ws)].astype(np.uint8)


def compose(outer, inners):
    """outer(inner_1(block 1), ..., inner_k(block k)) on disjoint consecutive blocks; outer is a truth table on k bits,
    inners a list of k truth tables (a single bit is [0, 1])."""
    k = nvars(outer)
    if len(inners) != k:
        raise ValueError("one inner function per outer input")
    sizes = [nvars(np.asarray(g)) for g in inners]
    n = sum(sizes)
    if n > MAX_N:
        raise ValueError(f"composition has more than {MAX_N} variables")
    x = np.arange(1 << n, dtype=np.int64)
    idx = np.zeros(1 << n, dtype=np.int64)
    off = 0
    for j, (g, m) in enumerate(zip(inners, sizes)):
        idx |= np.asarray(g, dtype=np.int64)[(x >> off) & ((1 << m) - 1)] << j
        off += m
    return np.asarray(outer, dtype=np.uint8)[idx]


def shift(tt, a):
    """x -> f(x xor a): same degree and sensitivity."""
    return np.asarray(tt, dtype=np.uint8)[np.arange(len(tt)) ^ a]


def negate(tt):
    """1 - f: same degree and sensitivity."""
    return (1 - np.asarray(tt, dtype=np.uint8)).astype(np.uint8)


def nae(m):
    """Not-all-equal on m bits."""
    return from_weights(m, [0] + [1] * (m - 1) + [0])


def exponent(s, d):
    """log s / log d as a float (d >= 2)."""
    return math.log(s) / math.log(d)


def score(tt, n=None):
    """(n, degree, sensitivity, exponent) of a truth table."""
    n = nvars(tt) if n is None else n
    d = degree(tt, n)
    s = sensitivity(tt, n)
    return n, d, s, (exponent(s, d) if d >= 2 and s >= 1 else 0.0)


def pack(tt):
    """Compact string of a truth table, accepted by table() and load()."""
    bits = np.packbits(np.asarray(tt, dtype=np.uint8), bitorder="little")
    return "z:" + base64.b64encode(zlib.compress(bits.tobytes(), 9)).decode()


def make(tt):
    """Candidate dict of a truth table."""
    return {"n": nvars(tt), "truth_table": pack(tt)}


def load(output):
    """Truth table of a candidate dict or of an evaluator output."""
    return table({"n": output["n"], "truth_table": output["truth_table"]})[0]
