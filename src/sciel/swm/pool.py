"""Decision rows of earlier runs, for the world model to train on beside its own: each settled lineage row of another
run's checkpoint with the source and cases of the program it was decided from. The gate still judges the model on
this run's held-out islands, so pooled rows can only help it pass by forecasting this run better."""

from __future__ import annotations

import ast
import glob
import json
import os
from types import SimpleNamespace


def _cases(value) -> dict:
    if isinstance(value, dict):
        return value
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else {}
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _checkpoints(paths) -> list:
    found = []
    for path in paths:
        path = os.path.expanduser(path)
        for match in sorted(glob.glob(path)):
            if os.path.isdir(match):
                found.extend(sorted(glob.glob(os.path.join(match, "**", "checkpoint.json"), recursive=True)))
            elif match.endswith(".json"):
                found.append(match)
    return list(dict.fromkeys(found))


def load(paths, decisions, exclude: str | None = None) -> list:
    """Settled lineage rows of `decisions` from the checkpoints under `paths`, other than the run in `exclude`."""
    rows = []
    skip = os.path.realpath(exclude) if exclude else None
    for run, path in enumerate(_checkpoints(paths)):
        if skip and os.path.realpath(os.path.dirname(path)) == skip:
            continue
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        programs = {p["id"]: p for p in data.get("db", {}).get("programs", []) if p.get("id") and p.get("code")}
        ledger = data.get("ledger") or {}
        for r in ledger.get("rows", []):
            program = programs.get(r.get("state"))
            if (program is None or r.get("scope") != "lineage" or r.get("decision") not in decisions
                    or r.get("outcome") is None or len(r.get("distribution") or {}) < 2):
                continue
            rows.append(SimpleNamespace(
                decision=r["decision"], choice=str(r["choice"]), context=r["context"], island=1000 + run,
                iteration=int(r["iteration"]), propensity=float(r["propensity"]), reward=float(r.get("reward", 0.0)),
                gain=float(r.get("gain", 0.0)), shaped=float(r.get("shaped", 0.0)), state=f"pool:{run}:{r['state']}",
                child=None, population=None, code=program["code"], cases=_cases(program.get("cases"))))
    return rows
