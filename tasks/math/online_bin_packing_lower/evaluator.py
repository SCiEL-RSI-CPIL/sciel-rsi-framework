"""Evaluator for Tao's constant 94a from below, the asymptotic competitive ratio of online bin packing; smoke/full/
confirm on the sciel contract.

The candidate is an adversary: a tree of batches of identical items (exact rational sizes plus fixed infinitesimals),
stoppable after any batch, branching after a batch on the packing seen, with adaptive batches whose items opening a
bin come out larger than the others and later counts linear in the bins those batches opened (assets/obp.py). Its
lower bound R is the least ratio some fractional online packing keeps at every stop, OPT bounded above by exact
packings. R is certified exactly: a rational Lagrangian certificate whose every column, every bin plan of every online
algorithm, is priced by an exact dynamic program over lexicographic sizes; a certified R is a theorem that no online
algorithm has asymptotic competitive ratio below R.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

from sciel.candidate_modules import load_candidate
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import uuid

_obp = load_candidate(str(Path(__file__).resolve().parent / "assets" / "obp.py"), "obp")

REFERENCE = (1363 - math.sqrt(1387369)) / 120
CERTIFY_SECONDS = 300.0
_BEHAVIOR_ZERO = {"b_dispersion": 0.0, "b_boundary_frac": 0.0, "b_contact": 0.0,
                  "b_offset": 0.0, "b_concentration": 0.0, "b_structure": 0.0}


def _behavior(tree):
    """Six bounded descriptors: the smallest item scale (log 1/size over log 4000), the share of adaptive batches,
    the share of stops that are leaves (branching), the deepest path over 14, the share of batches whose count
    depends on earlier play, and the node count over 40. Never raises."""
    try:
        n = len(tree.nodes)
        small = min(float(f[("1",)]) for f in tree.lo)
        out = {"b_dispersion": math.log(1 / small) / math.log(4000),
               "b_boundary_frac": len(tree.splits) / n,
               "b_contact": sum(1 for c in tree.children if not c) / n,
               "b_offset": (max(tree.depth) + 1) / _obp.MAX_DEPTH,
               "b_concentration": sum(1 for c in tree.count if c[1]) / n,
               "b_structure": n / _obp.MAX_NODES}
        return {k: (min(max(float(x), 0.0), 1.0) if math.isfinite(x) else 0.0) for k, x in out.items()}
    except (ValueError, ZeroDivisionError, TypeError, KeyError):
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
    if not hasattr(program, "adversary"):
        raise AttributeError("missing adversary")
    start_time = time.time()
    raw = program.adversary()
    eval_time = time.time() - start_time
    adv = _obp.dump(raw)
    tree = _obp.Tree(adv)
    t0 = time.time()
    exact, estimate = _obp.certify(tree, CERTIFY_SECONDS)
    score_time = time.time() - t0
    value = exact.numerator / exact.denominator
    combined = float(math.nextafter(value / REFERENCE, -math.inf))
    cases = {"lower_bound": value, "lp_estimate": float(estimate), "combined_score": combined, "validity": 1.0,
             "nodes": float(len(tree.nodes)), "splits": float(len(tree.splits)),
             "pieces": float(len(_obp.pieces(tree))), "depth": float(max(tree.depth) + 1)}
    cases.update(_behavior(tree))
    witness = {"schema": "sciel-full-output/1", "source_sha256": source_sha, "evaluator_sha256": evaluator_sha,
               "invocation_id": invocation_id, "stage": stage, "confirmation": None, "input_sha256": None,
               "seed_sha256": None,
               "output": {"adversary": adv, "lower_bound": f"{exact.numerator}/{exact.denominator}",
                          "lp_estimate": repr(float(estimate))}}
    artifacts = {"eval_time": f"{eval_time:.4f}", "score_time": f"{score_time:.4f}",
                 "lower_bound": f"{exact.numerator}/{exact.denominator}", "full_output": _canonical(witness)}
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
            "cases": {"combined_score": 0.0, "lower_bound": 0.0, "lp_estimate": 0.0, "validity": 0.0, "nodes": 0.0,
                      "splits": 0.0, "pieces": 0.0, "depth": 0.0, **_BEHAVIOR_ZERO},
            "artifacts": {"error": msg, "traceback": traceback.format_exc()[:2000]}}
