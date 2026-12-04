"""The law of growth of a ladder of (4,5)-sets: the exact slope of largest-Sidon size against set size.

A self-similar family S_{k+1} = O u phi_1(S_k) u ... has |S_k| and h(S_k) both affine in the same growth term, so the
points (|S_k|, h(S_k)) lie on one line and h/|S| tends to its slope. The slope is credited only when the ladder shows
that law exactly and the limit is plausible; it still needs an induction proof to become a bound.
"""

from fractions import Fraction

LOWER = Fraction(9001, 17000)


def slope(points):
    """The exact common slope of (n, h) points on one line, or None when they are not collinear."""
    (n0, h0), (n1, h1) = points[0], points[1]
    s = Fraction(h1 - h0, n1 - n0)
    if any(h - h0 != s * (n - n0) for n, h in points[2:]):
        return None
    return s


def family(points, nested):
    """(family ratio, slope or None, reason) for (n, h) pairs in ladder order, nested[i] telling whether member i + 1
    holds an affine copy of member i. The slope earns credit only with at least four members, sizes increasing, ratios
    h/n not increasing, the largest size at least three times the smallest, every member holding an affine copy of the
    one before, the points exactly collinear and the slope not below the proven lower bound 9001/17000 (a smaller limit
    is impossible). The family ratio is then the slope, never below the largest ratio minus the drop the ladder shows
    and never above the largest member's own ratio; otherwise it is the largest member's ratio."""
    last = Fraction(points[-1][1], points[-1][0])
    if len(points) < 4:
        return last, None, "fewer than four members"
    n = [p[0] for p in points]
    r = [Fraction(p[1], p[0]) for p in points]
    if any(b <= a for a, b in zip(n, n[1:])):
        return last, None, "sizes not increasing"
    if any(b > a for a, b in zip(r, r[1:])):
        return last, None, "ratios increase"
    if n[-1] < 3 * n[0]:
        return last, None, "largest member under three times the smallest"
    if not all(nested):
        return last, None, "a member holds no affine copy of the one before"
    s = slope(points)
    if s is None:
        return last, None, "points not collinear"
    if s < LOWER:
        return last, s, "slope below the proven lower bound"
    floor = last - (r[0] - last)
    return min(last, max(s, floor)), s, "law"
