"""Exact tools for Tao's constant 5b (Erdős #757): (4,5)-sets of integers and their largest Sidon subsets.

A (4,5)-set is a finite set of reals in which every four elements determine at least five distinct differences; integers
lose nothing (scale a rational set, perturb a real one generically). A Sidon set has all pairwise sums distinct. In a
(4,5)-set every equal pair of differences is a 3-term progression a, b, c, no two progressions share two points and no
four elements satisfy a + d = b + c, so a subset is Sidon exactly when it holds no 3-term progression; the largest one
is found by an exact branch and bound for a minimum transversal of the progression hypergraph (sidon.c).
"""

import ctypes
from fractions import Fraction
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "libsidon.so"
MAX_POINTS = 200
MAX_MEMBERS = 8


@lru_cache(maxsize=1)
def _lib():
    if not LIB.exists() or LIB.stat().st_mtime < (HERE / "sidon.c").stat().st_mtime:
        nix = Path.home() / "sciel-workspace/.nix/gcc/bin/gcc"
        cc = os.environ.get("CC") or (str(nix) if nix.exists() else shutil.which("cc") or "gcc")
        tmp = str(LIB) + ".%d.tmp" % os.getpid()
        subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", tmp, str(HERE / "sidon.c")], check=True)
        os.replace(tmp, LIB)
    lib = ctypes.CDLL(str(LIB))
    ip = ctypes.POINTER(ctypes.c_int)
    lib.sidon_transversal.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip, ctypes.c_int, ctypes.c_longlong,
                                      ctypes.POINTER(ctypes.c_ubyte)]
    lib.sidon_transversal.restype = ctypes.c_longlong
    lib.sidon_best.restype = ctypes.c_int
    return lib


def clean(S, limit=MAX_POINTS):
    """The set as a sorted tuple of distinct Python ints; raises ValueError otherwise."""
    if isinstance(S, dict) and "set" in S:
        S = S["set"]
    if not isinstance(S, (list, tuple)) or not 1 <= len(S) <= limit:
        raise ValueError("a set is a list of 1 to %d integers" % limit)
    out = []
    for x in S:
        if isinstance(x, bool) or not isinstance(x, int):
            if isinstance(x, str) and x.lstrip("-").isdigit():
                x = int(x)
            else:
                raise ValueError("elements must be integers")
        out.append(int(x))
    if len(set(out)) != len(out):
        raise ValueError("repeated element")
    return tuple(sorted(out))


def differences(S):
    """{d: [(i, j), ...]} over index pairs i < j of the sorted set with S[j] - S[i] = d."""
    S = clean(S, 10 ** 6)
    out = {}
    for j in range(len(S)):
        for i in range(j):
            out.setdefault(S[j] - S[i], []).append((i, j))
    return out


def relations(S):
    """Index tuples of the sorted set that break the Sidon property: 3-term progressions (i, j, k) with S[i] + S[k] =
    2 S[j] and quadruples (i, j, k, l) with S[i] + S[l] = S[j] + S[k]."""
    seen = set()
    for pairs in differences(S).values():
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                (i, j), (k, l) = pairs[a], pairs[b]
                if j == k or l == i:
                    seen.add(tuple(sorted({i, j, k, l})))
                else:
                    seen.add(tuple(sorted((i, j, k, l))))
    return sorted(seen)


def check_45(S):
    """The sorted set and its 3-term progressions as index triples; raises ValueError naming four elements with at most
    four distinct differences when S is not a (4,5)-set."""
    S = clean(S)
    triples = []
    for d, pairs in differences(S).items():
        if len(pairs) > 2:
            raise ValueError("difference %d repeats three times" % d)
        if len(pairs) == 2:
            (i, j), (k, l) = pairs
            if j != k and l != i:
                raise ValueError("elements %s have at most four differences" % sorted({S[i], S[j], S[k], S[l]}))
            triples.append(tuple(sorted({i, j, k, l})))
    owner = {}
    for t in triples:
        for p in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2])):
            if p in owner:
                pts = sorted({S[x] for x in owner[p] + t})
                raise ValueError("progressions share two points: elements %s have at most four differences" % pts)
            owner[p] = t
    return S, sorted(triples)


def is_45_set(S):
    """True when every four elements of S determine at least five distinct differences."""
    try:
        check_45(S)
        return True
    except ValueError:
        return False


def is_sidon(S):
    """True when all pairwise sums a + b (a <= b) of S are distinct."""
    S = clean(S, 10 ** 6)
    sums = set()
    for j in range(len(S)):
        for i in range(j + 1):
            s = S[i] + S[j]
            if s in sums:
                return False
            sums.add(s)
    return True


def _components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        for v in e[1:]:
            parent[find(v)] = find(e[0])
    groups = {}
    for e in edges:
        groups.setdefault(find(e[0]), []).append(e)
    return list(groups.values())


def _greedy(edges):
    chosen, live = set(), list(edges)
    while live:
        count = {}
        for e in live:
            for v in e:
                count[v] = count.get(v, 0) + 1
        v = max(count, key=lambda x: (count[x], -x))
        chosen.add(v)
        live = [e for e in live if v not in e]
    return chosen


def elimination_order(edges):
    """(order, width): a min-fill elimination order of the vertices of the edges and its induced width."""
    adj = {}
    for e in edges:
        for v in e:
            adj.setdefault(v, set()).update(u for u in e if u != v)
    order, width = [], 0
    while adj:
        def fill(v):
            nb = list(adj[v])
            return sum(1 for i in range(len(nb)) for j in range(i) if nb[j] not in adj[nb[i]])
        v = min(adj, key=lambda x: (fill(x), len(adj[x]), x))
        nb = adj.pop(v)
        width = max(width, len(nb))
        for u in nb:
            adj[u].discard(v)
            adj[u].update(w for w in nb if w != u)
        order.append(v)
    return order, width


def _eliminate(edges, order):
    big = 1 << 20
    factors = []
    for e in edges:
        t = np.zeros((2,) * len(e), dtype=np.int64)
        t[(0,) * len(e)] = big
        factors.append((tuple(e), t))
    for v in order:
        factors.append(((v,), np.array([0, 1], dtype=np.int64)))
    trail = []
    for v in order:
        bucket = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        scope = sorted({u for f in bucket for u in f[0]})
        total = np.zeros((2,) * len(scope), dtype=np.int64)
        for fv, t in bucket:
            perm = sorted(range(len(fv)), key=lambda i: scope.index(fv[i]))
            shape = [2 if u in fv else 1 for u in scope]
            total = total + np.transpose(t, perm).reshape(shape)
        total = np.minimum(total, big)
        axis = scope.index(v)
        trail.append((v, scope, total))
        factors.append((tuple(u for u in scope if u != v), total.min(axis=axis)))
    pick = set()
    value = {}
    for v, scope, total in reversed(trail):
        idx = tuple(slice(None) if u == v else value[u] for u in scope)
        value[v] = int(np.argmin(total[idx]))
        if value[v]:
            pick.add(v)
    return pick


def min_transversal(n, edges, limit=0, max_width=20):
    """A smallest vertex set meeting every edge (tuples of 2 to 4 indices below n), exact, solved per connected
    component: by variable elimination along a min-fill order when its width is at most max_width, else by branch and
    bound (sidon.c); limit > 0 caps branch-and-bound nodes per component (ValueError when hit)."""
    out = set()
    for comp in _components(n, edges):
        order, width = elimination_order(comp)
        if width <= max_width:
            pick = _eliminate(comp, order)
            if not all(any(v in pick for v in e) for e in comp):
                raise ValueError("transversal search failed")
            out |= pick
            continue
        verts = sorted({v for e in comp for v in e})
        index = {v: i for i, v in enumerate(verts)}
        upper = _greedy(comp)
        flat = (ctypes.c_int * (4 * len(comp)))()
        sizes = (ctypes.c_int * len(comp))()
        for a, e in enumerate(comp):
            sizes[a] = len(e)
            for b, v in enumerate(e):
                flat[4 * a + b] = index[v]
        res = (ctypes.c_ubyte * len(verts))()
        nodes = _lib().sidon_transversal(len(verts), len(comp), flat, sizes, len(upper), int(limit), res)
        if nodes < 0:
            raise ValueError("branch and bound node limit reached")
        pick = {verts[i] for i in range(len(verts)) if res[i]}
        if not all(any(v in pick for v in e) for e in comp) or len(pick) > len(upper):
            raise ValueError("transversal search failed")
        out |= pick
    return out


def largest_sidon(S, limit=0):
    """(size, witness): the exact size of a largest Sidon subset of S and one such subset as a sorted list."""
    S = clean(S)
    cut = min_transversal(len(S), relations(S), limit)
    witness = [S[i] for i in range(len(S)) if i not in cut]
    return len(witness), witness


def ratio(S):
    """h(S) / |S| as an exact Fraction, h the largest Sidon subset; S must be a (4,5)-set."""
    S, _ = check_45(S)
    return Fraction(largest_sidon(S)[0], len(S))


def affine(S, lam, t=0):
    """{lam x + t}: lam a nonzero int or Fraction; the image must be integral."""
    out = []
    for x in S:
        y = Fraction(lam) * x + t
        if y.denominator != 1:
            raise ValueError("affine image is not integral")
        out.append(int(y))
    return sorted(out)


def substitute(base, maps, S):
    """base together with the images of S under each (lam, t) in maps: one step of a self-similar family."""
    out = set(base)
    for lam, t in maps:
        out.update(affine(S, lam, t))
    return sorted(out)


def family(base, maps, start=None, steps=5):
    """[S_0, ..., S_steps] with S_0 = start (default base) and S_{k+1} = substitute(base, maps, S_k)."""
    S = sorted(start if start is not None else base)
    out = [S]
    for _ in range(steps):
        S = substitute(base, maps, S)
        out.append(S)
    return out


def affine_copy(small, big):
    """(lam, t) with lam * small + t contained in big (lam a nonzero Fraction), or None."""
    small, big = clean(small, 10 ** 6), clean(big, 10 ** 6)
    if len(small) > len(big):
        return None
    if len(small) == 1:
        return Fraction(1), big[0] - small[0]
    have = set(big)
    x0, x1 = small[0], small[-1]
    span = x1 - x0
    for y0 in big:
        for y1 in big:
            if y1 == y0:
                continue
            lam = Fraction(y1 - y0, span)
            t = y0 - lam * x0
            if all((lam * x + t) in have for x in small):
                return lam, int(t) if t.denominator == 1 else t
    return None


def members(candidate):
    """The ladder of a candidate: {"members": [set, ...]} or a single set, each set a list of ints."""
    if isinstance(candidate, dict) and "members" in candidate:
        ladder = candidate["members"]
    else:
        ladder = [candidate]
    if not isinstance(ladder, list) or not 1 <= len(ladder) <= MAX_MEMBERS:
        raise ValueError("members must be a list of 1 to %d sets" % MAX_MEMBERS)
    return [clean(S) for S in ladder]


def load(output):
    """A candidate from an evaluated output (its ladder of sets)."""
    return {"members": [[int(x) for x in S] for S in output["members"]]}
