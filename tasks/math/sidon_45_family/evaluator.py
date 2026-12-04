"""Evaluator for Tao's constant 5b (Erdős #757) from above: (4,5)-sets with a small largest Sidon subset; smoke/full/
confirm on the sciel contract.

C_5b is the largest c such that every (4,5)-set of n reals (every four elements determine at least five distinct
differences) holds a Sidon subset of size c n, so C_5b = inf h(A)/|A| with h the largest Sidon subset. A candidate is a
ladder {"members": [set, ...]} of integer (4,5)-sets of a family, or one set. Every member is checked exactly and its
h computed exactly (assets/sidon.py); the search score reads the ladder by its law of growth (assets/law.py): the
exact slope of h against |S|, the limit of h/|S| for a self-similar family, credited only under the safeguards there.
"""

from sciel.candidate_modules import load_candidate
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import uuid

_sidon = load_candidate(str(Path(__file__).resolve().parent / "assets" / "sidon.py"), "sidon")
_law = load_candidate(str(Path(__file__).resolve().parent / "assets" / "law.py"), "law")

REFERENCE = Fraction(5, 9)
_BEHAVIOR_ZERO = {"b_dispersion": 0.0, "b_boundary_frac": 0.0, "b_contact": 0.0,
                  "b_offset": 0.0, "b_concentration": 0.0, "b_structure": 0.0}


def _behavior(n, triples, h, nested):
    """Six bounded descriptors of the largest member: progressions per point, the share of points on no progression,
    the most progressions through one point over 6, its size over the cap, its Sidon deficit 2 (1 - h/n), and the share
    of consecutive members nested by an affine copy. Never raises."""
    try:
        deg = [0] * n
        for t in triples:
            for v in t:
                deg[v] += 1
        out = {"b_dispersion": len(triples) / n, "b_boundary_frac": sum(d == 0 for d in deg) / n,
               "b_contact": max(deg) / 6, "b_offset": n / _sidon.MAX_POINTS, "b_concentration": 2 * (1 - h / n),
               "b_structure": (sum(nested) / len(nested)) if nested else 0.0}
        return {k: (min(max(float(x), 0.0), 1.0) if math.isfinite(x) else 0.0) for k, x in out.items()}
    except (ValueError, ZeroDivisionError, TypeError):
        return dict(_BEHAVIOR_ZERO)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _down(q):
    x = float(q)
    return math.nextafter(x, -math.inf) if Fraction(x) > q else x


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
    ladder = _sidon.members(raw)
    start_time = time.time()
    measured = []
    for S in ladder:
        S, triples = _sidon.check_45(S)
        h, witness = _sidon.largest_sidon(S)
        if not _sidon.is_sidon(witness) or not set(witness) <= set(S) or len(witness) != h:
            raise ValueError("Sidon witness failed its check")
        measured.append((len(S), h, S, triples))
    nested = [_sidon.affine_copy(a[2], b[2]) is not None for a, b in zip(measured, measured[1:])]
    fam, s, reason = _law.family([(m[0], m[1]) for m in measured], nested)
    n, h, S, triples = max(measured, key=lambda m: m[0])
    ratio = Fraction(h, n)
    score_time = time.time() - start_time
    combined = _down(REFERENCE / fam)
    cases = {"family_ratio": _down(fam), "inverse_ratio": _down(1 / fam), "combined_score": combined,
             "ratio": _down(ratio), "slope": _down(s) if s is not None else 0.0, "law": float(reason == "law"),
             "members": float(len(measured)), "largest_size": float(n), "sidon_size": float(h),
             "progressions": float(len(triples)), "validity": 1.0}
    cases.update(_behavior(n, triples, h, nested))
    witness = {"schema": "sciel-full-output/1", "source_sha256": source_sha, "evaluator_sha256": evaluator_sha,
               "invocation_id": invocation_id, "stage": stage, "confirmation": None, "input_sha256": None,
               "seed_sha256": None,
               "output": {"members": [list(m[2]) for m in measured], "family_ratio": str(fam),
                          "slope": str(s) if s is not None else None, "law": reason,
                          "ladder": [{"size": m[0], "sidon": m[1], "ratio": str(Fraction(m[1], m[0]))}
                                     for m in measured], "nested": nested}}
    artifacts = {"eval_time": f"{eval_time:.4f}", "score_time": f"{score_time:.4f}", "family_ratio": str(fam),
                 "slope": str(s), "law": reason, "ratio": str(ratio), "full_output": _canonical(witness)}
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
            "cases": {"family_ratio": 0.0, "inverse_ratio": 0.0, "combined_score": 0.0, "ratio": 0.0, "slope": 0.0,
                      "law": 0.0, "members": 0.0, "largest_size": 0.0, "sidon_size": 0.0, "progressions": 0.0,
                      "validity": 0.0, **_BEHAVIOR_ZERO},
            "artifacts": {"error": msg, "traceback": traceback.format_exc()[:2000]}}
