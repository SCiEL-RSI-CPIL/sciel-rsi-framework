"""Exact lower bounds on the asymptotic competitive ratio of online bin packing from an adversary tree.

An adversary is {"root": node, "levels": m}. A node is a batch of identical items:
  {"name": str, "size": size, "count": count, "split": bool, "cuts": [...], "children": [node, ...]}
The input may stop after any node; after a node the adversary continues with any one of its children, chosen after
seeing the packing. count is items per unit N: a rational, or {"c": rational, "n": {split_name: coeff}} adding
coeff times the number of bins opened by that split ancestor (its large items). The root count is a positive rational.

size is a rational ('p/q', int, Fraction) or {"r": rational, "e": [c1, ..., cm], "g": {split: c}, "L": {split: c}}:
r + sum c_i e_i + sum c gamma_v + sum c Lambda_v, where e_1 >> e_2 >> ... >> e_m > 0 are fixed infinitesimals and
gamma_v, Lambda_v belong to a split ancestor v. A split node presents its items adaptively (Balogh et al., Theorem 1
of arXiv 1807.05554): an item that opens a bin is large, size + offset >= Lambda_v; any other is small, size + offset
in (0, gamma_v]; Lambda_v >> gamma_v, all far below every e_i and below any earlier split's levels. cuts are values of
the split's bin count n_v where the analysis is cut into pieces.

The bound is the least R such that some fractional online packing keeps ALG <= R OPT at every stop, solved by column
generation over bin plans (a bin's contents along every branch) with OPT bounded above by exact packings made affine in
the split counts. certify() returns an exact rational R with a verified Lagrangian certificate: every bin plan is
priced exactly by dynamic programming over lexicographic sizes.
"""

from fractions import Fraction
from bisect import bisect_right
import math
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

MAX_NODES = 40
MAX_DEPTH = 14
MAX_LEVELS = 6
MAX_PIECES = 64
MIN_SIZE = Fraction(1, 4000)
REFERENCE = 1.5427809064729


def q(v):
    """An exact rational from int, Fraction or 'p/q'; binary64 is refused."""
    if isinstance(v, bool) or isinstance(v, float):
        raise ValueError("sizes and counts must be exact: int, Fraction or 'p/q'")
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, str):
        return Fraction(v.strip())
    if hasattr(v, "numerator") and hasattr(v, "denominator"):
        return Fraction(int(v.numerator), int(v.denominator))
    raise ValueError(f"not an exact number: {v!r}")


class Tree:
    """A parsed adversary: nodes in depth-first order with exact lexicographic sizes."""

    def __init__(self, adv):
        if not isinstance(adv, dict) or "root" not in adv:
            raise ValueError("adversary must be a dict with a root node")
        self.m = int(adv.get("levels", 1))
        if not 0 <= self.m <= MAX_LEVELS:
            raise ValueError("levels must be in 0..6")
        self.nodes, self.parent, self.children, self.depth = [], [], [], []
        self.raw = []
        self._walk(adv["root"], -1, 0)
        n = len(self.nodes)
        self.index = {}
        for i, name in enumerate(self.nodes):
            if name in self.index:
                raise ValueError(f"duplicate node name {name}")
            self.index[name] = i
        self.split = [bool(r.get("split", False)) for r in self.raw]
        self.anc = []
        for i in range(n):
            a, j = [], i
            while j >= 0:
                a.append(j)
                j = self.parent[j]
            self.anc.append(a[::-1])
        self.splits = sorted([i for i in range(n) if self.split[i]], key=lambda i: (self.depth[i], i))
        self.levels = [("1",)] + [("e", k) for k in range(self.m)]
        for v in self.splits:
            self.levels += [("O", v), ("L", v), ("g", v), ("z", v)]
        self.lpos = {lv: k for k, lv in enumerate(self.levels)}
        self.base = [self._form(r.get("size"), i) for i, r in enumerate(self.raw)]
        self.count = [self._count(r.get("count", 1), i) for i, r in enumerate(self.raw)]
        if self.count[0][1]:
            raise ValueError("the root count must be a constant")
        if self.count[0][0] <= 0:
            raise ValueError("the root count must be positive")
        self.lo, self.hi, self.lo_first, self.types = [], [], [], []
        for i in range(n):
            b = self.base[i]
            if self.split[i]:
                small_lo = self._add(b, {("z", i): Fraction(1)})
                small_hi = self._add(b, {("g", i): Fraction(1)})
                large_lo = self._add(b, {("L", i): Fraction(1)})
                large_hi = self._add(b, {("O", i): Fraction(1)})
                self.lo.append(small_lo)
                self.lo_first.append(large_lo)
                self.types.append([(i, "L", large_lo, large_hi), (i, "S", small_lo, small_hi)])
            else:
                self.lo.append(b)
                self.lo_first.append(b)
                self.types.append([(i, "", b, b)])
        for i in range(n):
            for _, _, lo, hi in self.types[i]:
                if lo.get(("1",), 0) < MIN_SIZE:
                    raise ValueError(f"node {self.nodes[i]}: sizes must be at least 1/4000")
                if not self._lex_pos(lo):
                    raise ValueError(f"node {self.nodes[i]}: size must be positive")
                if self._lex_pos(self._add(hi, {("1",): Fraction(-1)})):
                    raise ValueError(f"node {self.nodes[i]}: size must be at most 1")
        self.cmin, self.cmax = [None] * n, [None] * n
        self.nrange = {}
        for i in range(n):
            self.cmin[i], self.cmax[i] = self._crange(i, self.nrange)
            if self.cmin[i] < 0:
                raise ValueError(f"node {self.nodes[i]}: count can be negative")
            if self.split[i]:
                self.nrange[i] = (Fraction(0), self.cmax[i])
        self.cuts = {}
        for v in self.splits:
            cs = sorted({q(c) for c in self.raw[v].get("cuts", []) or []})
            lo, hi = self.nrange[v]
            self.cuts[v] = [c for c in cs if lo < c < hi]
        pieces = 1
        for v in self.splits:
            pieces *= len(self.cuts[v]) + 1
        if pieces > MAX_PIECES:
            raise ValueError("at most 64 pieces")
        self._encode()

    def _walk(self, node, parent, depth):
        if not isinstance(node, dict):
            raise ValueError("a node must be a dict")
        if len(self.nodes) >= MAX_NODES:
            raise ValueError("at most 40 nodes")
        if depth >= MAX_DEPTH:
            raise ValueError("at most 14 batches on a path")
        i = len(self.nodes)
        self.nodes.append(str(node.get("name", f"n{i}")))
        self.raw.append(node)
        self.parent.append(parent)
        self.children.append([])
        self.depth.append(depth)
        if parent >= 0:
            self.children[parent].append(i)
        kids = node.get("children", []) or []
        if not isinstance(kids, (list, tuple)):
            raise ValueError("children must be a list")
        for c in kids:
            self._walk(c, i, depth + 1)

    def _ref(self, name, i):
        if name not in self.index:
            raise ValueError(f"unknown split {name}")
        v = self.index[name]
        if not self.split[v] or v == i or v not in self.anc[i]:
            raise ValueError(f"node {self.nodes[i]} may refer only to split ancestors, not {name}")
        return v

    def _form(self, s, i):
        if isinstance(s, dict):
            f = {("1",): q(s.get("r", 0))}
            e = s.get("e", []) or []
            if len(e) > self.m:
                raise ValueError("more e coefficients than levels")
            for k, c in enumerate(e):
                f[("e", k)] = q(c)
            for key, tag in (("g", "g"), ("L", "L")):
                for name, c in (s.get(key, {}) or {}).items():
                    f[(tag, self._ref(name, i))] = q(c)
            return {k: v for k, v in f.items() if v != 0}
        return {("1",): q(s)}

    def _count(self, c, i):
        if isinstance(c, dict):
            kap = {}
            for name, k in (c.get("n", {}) or {}).items():
                kap[self._ref(name, i)] = q(k)
            return q(c.get("c", 0)), {v: k for v, k in kap.items() if k != 0}
        return q(c), {}

    def _crange(self, i, nrange):
        c0, kap = self.count[i]
        lo = hi = c0
        for v, k in kap.items():
            a, b = nrange[v]
            lo += min(k * a, k * b)
            hi += max(k * a, k * b)
        return lo, hi

    @staticmethod
    def _add(a, b):
        f = dict(a)
        for k, v in b.items():
            f[k] = f.get(k, 0) + v
        return {k: v for k, v in f.items() if v != 0}

    def _lex_pos(self, f):
        for lv in self.levels:
            c = f.get(lv, 0)
            if c:
                return c > 0
        return False

    def _encode(self):
        forms = [f for ts in self.types for t in ts for f in (t[2], t[3])]
        den = 1
        for f in forms:
            for c in f.values():
                den = den * c.denominator // math.gcd(den, c.denominator)
        self.D = den
        cmax = den
        for f in forms:
            for c in f.values():
                cmax = max(cmax, abs(int(c * den)))
        kmax = int(1 / MIN_SIZE) + 2
        self.B = 1 << ((4 * kmax * cmax * (len(self.nodes) + 2)).bit_length() + 2)
        L = len(self.levels)

        def enc(f):
            x = 0
            for k, lv in enumerate(self.levels):
                c = f.get(lv, 0)
                if c:
                    x += int(c * den) * self.B ** (L - 1 - k)
            return x

        self.enc = enc
        self.CAP = enc({("1",): Fraction(1)})
        self.ilo = [enc(f) for f in self.lo]
        self.ilo_first = [enc(f) for f in self.lo_first]

    def path(self, s):
        return self.anc[s]

    def subtree(self, v):
        out, st = [], [v]
        while st:
            x = st.pop()
            out.append(x)
            st.extend(self.children[x])
        return out


def _pareto(cands):
    cands.sort(key=lambda r: (r[0], r[1]))
    out, best = [], None
    for r in cands:
        if best is None or r[1] < best:
            out.append(r)
            best = r[1]
    return out


def _at(fun, keys, c):
    j = bisect_right(keys, c) - 1
    return fun[j]


class Pricer:
    """Bin-plan pricing: for item costs a_w, F_w(cap) = min over items added at w and below of their total cost, as
    step functions of the remaining capacity (exact when the costs are Fractions)."""

    def __init__(self, tree, a):
        self.t, self.a = tree, a
        self.F, self.Fk, self.H, self.Hk = {}, {}, {}, {}
        order = sorted(range(len(tree.nodes)), key=lambda i: -tree.depth[i])
        for w in order:
            self._build(w)

    def _build(self, w):
        t = self.t
        kids = t.children[w]
        if not kids:
            H = [(0, 0)]
        else:
            th = sorted({r[0] for u in kids for r in self.F[u]})
            H = []
            for c in th:
                val = 0
                for u in kids:
                    val += _at(self.F[u], self.Fk[u], c)[1]
                H.append((c, val))
            H = _pareto(H)
        self.H[w] = H
        self.Hk[w] = [r[0] for r in H]
        a, lo, CAP = self.a[w], t.ilo[w], t.CAP
        if a >= 0:
            F = [(c, v, 0) for c, v in H]
        else:
            cands = []
            for c, v in H:
                k = 0
                while c <= CAP:
                    cands.append((c, v, k))
                    c += lo
                    v += a
                    k += 1
            F = _pareto(cands)
        self.F[w] = F
        self.Fk[w] = [r[0] for r in F]

    def best_open(self, v):
        """(min item cost of a bin opened at v, its contents {node: items})."""
        t = self.t
        a, CAP = self.a[v], t.CAP
        best = None
        for c, h in self.H[v]:
            c = c + t.ilo_first[v]
            val = h + a
            k = 1
            while c <= CAP:
                if best is None or val < best[0]:
                    best = (val, k, c)
                c += t.ilo[v]
                val += a
                k += 1
        if best is None:
            return None
        val, k, used = best
        plan = {v: k}
        cap = CAP - t.ilo_first[v] - (k - 1) * t.ilo[v]
        for u in t.children[v]:
            self._fill(u, cap, plan)
        return val, plan

    def _fill(self, w, cap, plan):
        r = _at(self.F[w], self.Fk[w], cap)
        k = r[2]
        if k:
            plan[w] = plan.get(w, 0) + k
        cap -= k * self.t.ilo[w]
        for u in self.t.children[w]:
            self._fill(u, cap, plan)


def _knap_types(tree, s):
    return [ty for w in tree.path(s) for ty in tree.types[w]]


class ConfigLP:
    """Fractional OPT of a stop: a covering LP over bin configurations of the item types on its path."""

    def __init__(self, tree, s):
        self.t = tree
        self.types = _knap_types(tree, s)
        self.size = [tree.enc(ty[3]) for ty in self.types]

    def _price(self, pi):
        best, cur = [None], [0] * len(self.size)
        order = sorted(range(len(self.size)), key=lambda j: -self.size[j])
        CAP = self.t.CAP
        smin = [min(self.size[j] for j in order[k:]) for k in range(len(order))] + [None]
        ratio = [max(pi[j] / max(self.size[j], 1) for j in order[k:]) for k in range(len(order))] + [0]

        def rec(k, cap, val):
            if best[0] is not None and val + max(ratio[k], 0) * cap <= best[0][0] + 1e-15:
                return
            if k == len(order):
                if best[0] is None or val > best[0][0]:
                    best[0] = (val, list(cur))
                return
            j = order[k]
            mx = cap // self.size[j] if pi[j] > 0 else 0
            for c in range(int(mx), -1, -1):
                cur[j] = c
                rec(k + 1, cap - c * self.size[j], val + c * pi[j])
            cur[j] = 0

        rec(0, CAP, 0.0)
        return best[0]

    def solve(self, demand):
        """An exact upper bound on OPT for these demands (Fractions) and its packing."""
        n = len(self.types)
        need = [j for j in range(n) if demand[j] > 0]
        if not need:
            return Fraction(0), []
        cols = []
        for j in need:
            cfg = [0] * n
            cfg[j] = int(self.t.CAP // self.size[j])
            cols.append(cfg)
        d = np.array([float(demand[j]) for j in need])
        for _ in range(400):
            A = np.array([[c[j] for c in cols] for j in need], dtype=float)
            res = linprog(np.ones(len(cols)), A_ub=-A, b_ub=-d, bounds=(0, None), method="highs")
            if res.status != 0:
                raise ValueError("configuration LP failed")
            pi = np.zeros(n)
            pi[need] = -res.ineqlin.marginals
            val, cfg = self._price(list(pi))
            if val <= 1 + 1e-10 or cfg in cols:
                break
            cols.append(cfg)
        y = [Fraction(v).limit_denominator(10 ** 12) if v > 1e-13 else Fraction(0) for v in res.x]
        cover = [sum(y[k] * cols[k][j] for k in range(len(cols))) for j in range(n)]
        if any(cover[j] <= 0 for j in need):
            raise ValueError("configuration LP left a type uncovered")
        scale = max(Fraction(1), max(demand[j] / cover[j] for j in need))
        y = [v * scale for v in y]
        return sum(y), [(cols[k], y[k]) for k in range(len(cols)) if y[k] > 0]


class Bound:
    """Column generation for one piece of the split counts."""

    def __init__(self, tree, box):
        self.t, self.box = tree, box
        self.U = {s: self._affine_opt(s) for s in range(len(tree.nodes))}
        self.T = Fraction(0)
        for w in range(len(tree.nodes)):
            c0, kap = tree.count[w]
            self.T += c0 + sum(max(k * box[v][0], k * box[v][1]) for v, k in kap.items())
        self.cols, self.keys = [], set()
        for v in range(len(tree.nodes)):
            self._add_col(v, {v: 1})

    def _affine_opt(self, s):
        t = self.t
        sp = [v for v in t.path(s) if t.split[v]]
        lp = ConfigLP(t, s)
        verts, vals = [], []
        for bits in range(1 << len(sp)):
            sig = {v: self.box[v][(bits >> k) & 1] for k, v in enumerate(sp)}
            dem = []
            for w in t.path(s):
                c0, kap = t.count[w]
                cnt = c0 + sum(k * sig[v] for v, k in kap.items())
                if t.split[w]:
                    dem += [sig[w], cnt - sig[w]]
                else:
                    dem.append(cnt)
            val, _ = lp.solve(dem)
            verts.append(sig)
            vals.append(val)
        if not sp:
            return vals[0], {}
        if len(sp) == 1:
            v = sp[0]
            a, b = self.box[v]
            if a == b:
                return max(vals), {}
            beta = (vals[1] - vals[0]) / (b - a)
            return vals[0] - beta * a, {v: beta}
        k = len(sp)
        A = np.array([[1.0] + [float(sg[v]) for v in sp] for sg in verts])
        res = linprog(A.sum(axis=0), A_ub=-A, b_ub=-np.array([float(x) for x in vals]),
                      bounds=[(None, None)] * (k + 1), method="highs")
        coef = [Fraction(x).limit_denominator(10 ** 12) for x in res.x]
        beta = {v: coef[j + 1] for j, v in enumerate(sp)}
        alpha = coef[0]
        gap = max(vals[i] - alpha - sum(beta[v] * verts[i][v] for v in sp) for i in range(len(verts)))
        return alpha + max(gap, Fraction(0)), beta

    def _add_col(self, v, plan):
        key = (v, tuple(sorted(plan.items())))
        if key in self.keys:
            return False
        self.keys.add(key)
        self.cols.append((v, dict(plan)))
        return True

    def _rows(self, R):
        t = self.t
        n = len(t.nodes)
        eq_r, eq_c, eq_v, ub_r, ub_c, ub_v = [], [], [], [], [], []
        for j, (v, plan) in enumerate(self.cols):
            for w, k in plan.items():
                eq_r.append(w); eq_c.append(j); eq_v.append(k)
            for w in range(n):
                kap = t.count[w][1].get(v)
                if kap:
                    eq_r.append(w); eq_c.append(j); eq_v.append(-kap)
            for s in t.subtree(v):
                ub_r.append(s); ub_c.append(j); ub_v.append(1)
            for s in range(n):
                b = self.U[s][1].get(v)
                if b:
                    ub_r.append(s); ub_c.append(j); ub_v.append(-R * b)
            if t.split[v]:
                p = t.splits.index(v)
                ub_r.append(n + 2 * p); ub_c.append(j); ub_v.append(1)
                ub_r.append(n + 2 * p + 1); ub_c.append(j); ub_v.append(-1)
        b_eq = [t.count[w][0] for w in range(n)]
        b_ub = [R * self.U[s][0] for s in range(n)]
        for v in t.splits:
            b_ub += [self.box[v][1], -self.box[v][0]]
        return (eq_r, eq_c, eq_v), (ub_r, ub_c, ub_v), b_eq, b_ub

    def solve(self, R, deadline):
        """Float column generation at ratio R: (t*, duals y, z)."""
        t = self.t
        n = len(t.nodes)
        nub = n + 2 * len(t.splits)
        M = 1000.0
        while True:
            (er, ec, ev), (ur, uc, uv), b_eq, b_ub = self._rows(R)
            nc = len(self.cols)
            er2 = er + list(range(n)) + list(range(n))
            ec2 = ec + [nc + 1 + w for w in range(n)] + [nc + 1 + n + w for w in range(n)]
            ev2 = [float(x) for x in ev] + [1.0] * n + [-1.0] * n
            ur2 = ur + list(range(n))
            uc2 = uc + [nc] * n
            uv2 = [float(x) for x in uv] + [-1.0] * n
            ncol = nc + 1 + 2 * n
            A_eq = coo_matrix((ev2, (er2, ec2)), shape=(n, ncol)).tocsr()
            A_ub = coo_matrix((uv2, (ur2, uc2)), shape=(nub, ncol)).tocsr()
            c = np.zeros(ncol)
            c[nc] = 1.0
            c[nc + 1:] = M
            bounds = [(0, None)] * nc + [(None, None)] + [(0, None)] * (2 * n)
            res = linprog(c, A_ub=A_ub, b_ub=np.array([float(x) for x in b_ub]), A_eq=A_eq,
                          b_eq=np.array([float(x) for x in b_eq]), bounds=bounds, method="highs")
            if res.status != 0:
                raise ValueError(f"LP failed: {res.message}")
            y = res.eqlin.marginals
            z = -res.ineqlin.marginals
            added = 0
            pr = Pricer(t, [-float(y[w]) for w in range(n)])
            for v in range(n):
                r = pr.best_open(v)
                if r is None:
                    continue
                rc = self._bconst(v, R, y, z, float) + r[0]
                if rc < -1e-9 and self._add_col(v, r[1]):
                    added += 1
            if not added:
                return res.fun, res.x[nc], y, z, res
            if time.time() > deadline:
                raise TimeoutError("column generation ran out of time")

    def _bconst(self, v, R, y, z, cast):
        t = self.t
        n = len(t.nodes)
        out = sum(z[s] for s in t.subtree(v))
        for s in range(n):
            b = self.U[s][1].get(v)
            if b:
                out -= cast(R) * cast(b) * z[s]
        if t.split[v]:
            p = t.splits.index(v)
            out += z[n + 2 * p] - z[n + 2 * p + 1]
        for w in range(n):
            kap = t.count[w][1].get(v)
            if kap:
                out += y[w] * cast(kap)
        return out

    def slope(self, R, res, z):
        """d t*/dR at the optimum: minus sum_s z_s U_s(x)."""
        t = self.t
        x = res.x[:len(self.cols)]
        nv = {v: 0.0 for v in t.splits}
        for j, (v, _) in enumerate(self.cols):
            if v in nv:
                nv[v] += x[j]
        tot = 0.0
        for s in range(len(t.nodes)):
            a, b = self.U[s]
            tot += z[s] * (float(a) + sum(float(bb) * nv[v] for v, bb in b.items()))
        return -tot

    def ratio(self, deadline, R0=1.5):
        lo, hi, R = 0.0, 1.7, R0
        for _ in range(80):
            tval, _, y, z, res = self.solve(R, deadline)
            if tval > 0:
                lo = R
            else:
                hi = R
            if abs(tval) < 1e-13:
                return R
            if hi - lo < 1e-13:
                break
            sl = self.slope(R, res, z)
            Rn = R - tval / sl if sl < 0 else None
            R = Rn if Rn is not None and lo < Rn < hi else (lo + hi) / 2
        return lo

    def certify(self, R, deadline):
        """An exact lower bound on t*(R); positive means no online algorithm beats ratio R on this piece."""
        t = self.t
        n = len(t.nodes)
        _, _, y, z, _ = self.solve(float(R), deadline)
        yq = [Fraction(float(v)).limit_denominator(1 << 40) for v in y]
        zq = [max(Fraction(0), Fraction(float(v)).limit_denominator(1 << 40)) for v in z]
        tot = sum(zq[:n])
        if tot <= 0:
            return Fraction(-1)
        zq = [v / tot for v in zq[:n]] + zq[n:]
        b_eq = [t.count[w][0] for w in range(n)]
        b_ub = [R * self.U[s][0] for s in range(n)]
        for v in t.splits:
            b_ub += [self.box[v][1], -self.box[v][0]]
        const = sum(yq[w] * b_eq[w] for w in range(n)) - sum(zq[r] * b_ub[r] for r in range(len(b_ub)))
        bconst = [self._bconst(v, R, yq, zq, Fraction) for v in range(n)]
        delta = Fraction(0)
        for _ in range(50):
            if time.time() > deadline:
                raise TimeoutError("certification ran out of time")
            pr = Pricer(t, [-yq[w] + delta for w in range(n)])
            best = None
            for v in range(n):
                r = pr.best_open(v)
                if r is None:
                    continue
                val = bconst[v] + r[0]
                size = sum(r[1].values())
                if best is None or val < best[0]:
                    best = (val, size)
            if best is None or best[0] >= 0:
                break
            delta -= best[0] / best[1]
        else:
            return Fraction(-1)
        return const - delta * self.T


def pieces(tree):
    """The boxes of split counts the analysis is cut into."""
    boxes = [{}]
    for v in tree.splits:
        lo, hi = tree.nrange[v]
        pts = [lo] + tree.cuts[v] + [hi]
        boxes = [{**b, v: (pts[k], pts[k + 1])} for b in boxes for k in range(len(pts) - 1)]
    return boxes


def bound(adv, seconds=600.0):
    """The float lower bound of an adversary (min over pieces), no certificate. Fast enough to search with."""
    tree = adv if isinstance(adv, Tree) else Tree(adv)
    deadline = time.time() + seconds
    return min(Bound(tree, box).ratio(deadline) for box in pieces(tree))


def certify(adv, seconds=600.0):
    """(exact Fraction R, float estimate): R is a proved lower bound on the asymptotic competitive ratio."""
    tree = adv if isinstance(adv, Tree) else Tree(adv)
    deadline = time.time() + seconds
    best_q, best_f = None, None
    for box in pieces(tree):
        b = Bound(tree, box)
        rf = b.ratio(deadline)
        got = None
        for back in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
            Rq = Fraction(math.floor((rf - back) * 10 ** 12), 10 ** 12)
            if Rq <= 0:
                break
            if b.certify(Rq, deadline) > 0:
                got = Rq
                break
        if got is None:
            got = Fraction(1)
        best_q = got if best_q is None else min(best_q, got)
        best_f = rf if best_f is None else min(best_f, rf)
    return best_q, best_f


def patterns(sizes, maximal=True):
    """All multisets (as count tuples) of exact sizes with total at most 1; only maximal ones by default."""
    s = [q(x) for x in sizes]
    out, cur = [], [0] * len(s)

    def rec(k, room):
        if k == len(s):
            if not maximal or all(room < x for x in s):
                out.append(tuple(cur))
            return
        for c in range(int(room // s[k]), -1, -1):
            cur[k] = c
            rec(k + 1, room - c * s[k])
        cur[k] = 0

    rec(0, Fraction(1))
    return out


def chain(sizes, eps_levels=1):
    """A chain adversary from (size, count) pairs presented in order, sizes as accepted by the tree."""
    root = None
    for k, (size, count) in enumerate(reversed(list(sizes))):
        node = {"name": f"b{len(sizes) - 1 - k}", "size": size, "count": count, "children": [root] if root else []}
        root = node
    return {"levels": eps_levels, "root": root}


def opt(adv, stop):
    """Exact fractional OPT upper bound and packing at a stop of a split-free adversary."""
    tree = adv if isinstance(adv, Tree) else Tree(adv)
    s = tree.index[stop]
    lp = ConfigLP(tree, s)
    dem = [tree.count[w][0] for w in tree.path(s)]
    return lp.solve(dem)


def dump(adv):
    """The adversary as plain JSON: every number an exact string."""

    def norm(x):
        if isinstance(x, dict):
            return {str(k): norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        if isinstance(x, bool) or x is None:
            return x
        if isinstance(x, str):
            return str(q(x)) if x.strip().lstrip("-").replace("/", "").isdigit() else x
        return str(q(x))

    return norm(adv)


def yao(levels=1):
    """A plain own start: the chain 1/7+e, 1/3+e, 1/2+e, one batch each, bound 3/2."""
    return chain([({"r": "1/7", "e": [1]}, 1), ({"r": "1/3", "e": [1]}, 1), ({"r": "1/2", "e": [1]}, 1)], levels)
