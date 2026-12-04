"""Evaluator for Tao's degree-sensitivity exponent C_37a from below; smoke/full/confirm on the sciel contract.

C_37a is the sup of log s(f) / log deg(f) over all Boolean functions f with deg(f) > 1, s(f) the max sensitivity over
all points and deg(f) the real degree of its multilinear polynomial. A candidate is one truth table on n <= 24 bits;
both quantities are exact integers (assets/boolean.py: integer Moebius transform, sensitivity at all 2^n points), so its
exponent is a certified lower bound on C_37a. The score is that exponent over log_3 6, Kushilevitz's function powered
(HKP2011), the best known.
"""

from sciel.candidate_modules import load_candidate
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import uuid

import mpmath
import numpy as np

_b = load_candidate(str(Path(__file__).resolve().parent / "assets" / "boolean.py"), "boolean")

_BEHAVIOR_ZERO = {"b_dispersion": 0.0, "b_boundary_frac": 0.0, "b_contact": 0.0,
                  "b_offset": 0.0, "b_concentration": 0.0, "b_structure": 0.0}


def _down(x):
    """A float no larger than the mpf x."""
    v = float(x)
    return v if mpmath.mpf(v) <= x else math.nextafter(v, -math.inf)


def _power_of(a, base):
    """m with a = base^m, else None."""
    m = 0
    while a > 1 and a % base == 0:
        a //= base
        m += 1
    return m if a == 1 else None


def _ratio(s, d):
    """(log s / log d) / log_3 6 at 50 digits, exactly 1 when (s, d) = (6^m, 3^m); returns (ratio, exponent digits,
    sign of the gap to the record)."""
    with mpmath.workdps(60):
        e = mpmath.log(s) / mpmath.log(d)
        r = e * mpmath.log(3) / mpmath.log(6)
        m = _power_of(s, 6)
        if m is not None and m >= 1 and d == 3 ** m:
            return 1.0, mpmath.nstr(e, 40, strip_zeros=False), 0
        return _down(r), mpmath.nstr(e, 40, strip_zeros=False), (1 if r > 1 else -1)


def _behavior(tt, n, d, s, sens, coef):
    """Six bounded descriptors: n over 24, density of ones, log2 of the number of points of max sensitivity over n,
    degree over n, share of top-degree terms among the nonzero Moebius terms, and s over n. Never raises."""
    try:
        nz = coef != 0
        pc = _b.popcounts(n)[nz]
        out = {"b_dispersion": n / _b.MAX_N, "b_boundary_frac": float(tt.mean()),
               "b_contact": math.log2(int((sens == s).sum())) / n, "b_offset": d / n,
               "b_concentration": float((pc == d).mean()), "b_structure": s / n}
        return {k: (min(max(float(v), 0.0), 1.0) if math.isfinite(v) else 0.0) for k, v in out.items()}
    except (ValueError, ZeroDivisionError, IndexError, TypeError):
        return dict(_BEHAVIOR_ZERO)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _evaluate(program_path, stage):
    source_sha = _source_hash(program_path)
    evaluator_sha = _source_hash(__file__)
    invocation_id = uuid.uuid4().hex
    program = load_candidate(program_path, "program_" + stage)
    if not hasattr(program, "candidate"):
        raise AttributeError("missing candidate")
    start_time = time.time()
    raw = program.candidate()
    eval_time = time.time() - start_time
    tt, n = _b.table(raw)
    coef = _b.moebius(tt, n)
    nz = coef != 0
    d = int(_b.popcounts(n)[nz].max()) if nz.any() else 0
    if d < 2:
        raise ValueError(f"degree {d}: the constant needs deg(f) > 1")
    sens = _b.sensitivities(tt, n)
    s = int(sens.max())
    x = int(np.flatnonzero(sens == s)[0])
    if _b.sensitivity_at(tt, n, x) != s:
        raise ValueError("sensitivity check failed")
    combined, digits, gap = _ratio(s, d)
    exponent = _b.exponent(s, d)
    cases = {"lower_bound": exponent, "combined_score": combined, "validity": 1.0, "n": float(n), "degree": float(d),
             "sensitivity": float(s), "exponent": exponent, "beats_record": 1.0 if gap > 0 else 0.0,
             "fully_sensitive": 1.0 if s == n else 0.0}
    cases.update(_behavior(tt, n, d, s, sens, coef))
    output = {**_b.make(tt), "degree": d, "sensitivity": s, "point": x, "exponent": digits}
    witness = {"schema": "sciel-full-output/1", "source_sha256": source_sha, "evaluator_sha256": evaluator_sha,
               "invocation_id": invocation_id, "stage": stage, "confirmation": None, "input_sha256": None,
               "seed_sha256": None, "output": output}
    artifacts = {"eval_time": f"{eval_time:.4f}", "exponent": digits, "n": str(n), "degree": str(d),
                 "sensitivity": str(s), "point": str(x), "full_output": _canonical(witness)}
    if source_sha != _source_hash(program_path) or evaluator_sha != _source_hash(__file__):
        raise ValueError("source or evaluator changed during invocation")
    return {"ok": True, "score": combined, "cases": cases, "artifacts": artifacts}


def smoke(program_path):
    try:
        return _evaluate(program_path, "smoke")
    except Exception as e:
        return _fail(str(e))


def full(program_path):
    try:
        return _evaluate(program_path, "full")
    except Exception as e:
        return _fail(str(e))


def confirm(program_path, n=3):
    """Re-run the program n times and keep the worst result; a record should survive its own repetition."""
    n = max(1, int(n or 1))
    runs = [full(program_path) for _ in range(n)]
    failures = [r for r in runs if not r.get("ok")]
    selected = (next(i for i, result in enumerate(runs) if not result.get("ok"))
                if failures else min(range(n), key=lambda i: runs[i]["score"]))
    worst = dict(runs[selected])
    worst["cases"] = {**worst["cases"], "n_trials": float(n)}
    worst["artifacts"] = dict(worst.get("artifacts", {}))
    selection = {"trials": n, "selected_trial": selected, "selection": "first_failure_else_lowest_score"}
    worst["artifacts"]["confirmation_selection"] = _canonical(selection)
    if "full_output" in worst["artifacts"]:
        witness = json.loads(worst["artifacts"]["full_output"])
        witness["confirmation"] = selection
        worst["artifacts"]["full_output"] = _canonical(witness)
    return worst


def _fail(msg):
    return {"ok": False, "score": 0.0,
            "cases": {"combined_score": 0.0, "lower_bound": 0.0, "validity": 0.0, "n": 0.0, "degree": 0.0,
                      "sensitivity": 0.0, "exponent": 0.0, "beats_record": 0.0, "fully_sensitive": 0.0,
                      **_BEHAVIOR_ZERO},
            "artifacts": {"error": msg, "traceback": traceback.format_exc()[:2000]}}
