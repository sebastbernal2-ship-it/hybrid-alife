"""Analyze a completed independent-target run; incomplete runs are rejected."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ARMS = ("B", "E", "F", "E-null")
SETS = ("initial", *ARMS)
DIAGONALS = range(4)
ROTATIONS = (-60.0, 60.0)
TRAIN_SEEDS = list(range(10000, 10064))
EVAL_SEEDS = list(range(20000, 20064))


def _lower(values, confidence=0.975):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("need at least two finite per-seed values")
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "lower_one_sided": mean - float(t.ppf(confidence, len(values) - 1)) * se}


def _trial_score(row: dict, path: Path) -> tuple[np.ndarray, float]:
    step_scores = np.asarray(row["step_scores"], dtype=float)
    speed = float(row["max_lattice_speed"])
    score = float(row["score"])
    if (
        step_scores.shape != (12,)
        or not np.isfinite(step_scores).all()
        or not np.isfinite(speed)
        or speed > 0.30
        or not np.isfinite(score)
        or abs(score - float(step_scores.mean())) > 1e-6
    ):
        raise ValueError(f"invalid scores in {path}")
    return step_scores, score


def analyze(root: Path, eval_seeds: list[int]) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("smoke") is not False:
        raise ValueError("smoke or unmarked manifest cannot produce a gate verdict")
    if manifest.get("train_seeds") != TRAIN_SEEDS or manifest.get("eval_seeds") != EVAL_SEEDS:
        raise ValueError("manifest does not contain the complete preregistered seed pairs")
    if manifest.get("dirty_tree") is True:
        raise ValueError("dirty-tree run cannot produce a gate verdict")
    if eval_seeds != EVAL_SEEDS:
        raise ValueError("analysis requires the complete preregistered evaluation seed set")
    rows = []
    for seed in eval_seeds:
        marker = root / "seeds" / f"{seed}.json"
        if not marker.exists():
            raise ValueError(f"incomplete run: missing {marker}")
        meta = json.loads(marker.read_text())
        if (
            not meta.get("complete")
            or meta.get("git_sha") != manifest["git_sha"]
            or meta.get("train_seed") != TRAIN_SEEDS[seed - 20000]
            or meta.get("eval_seed") != seed
        ):
            raise ValueError(f"incomplete or mismatched seed marker {seed}")
        trials = {}
        for fluid in ("B", "E", "F"):
            for genome_set in SETS:
                for di in DIAGONALS:
                    values = []
                    for rotation in ROTATIONS:
                        path = (
                            root
                            / "trials"
                            / f"{seed}_{fluid}_{genome_set}_{di}_{rotation:+.0f}.json"
                        )
                        if not path.exists():
                            raise ValueError(f"incomplete run: missing {path}")
                        row = json.loads(path.read_text())
                        _, score = _trial_score(row, path)
                        values.append(score)
                    trials[(fluid, genome_set, di)] = float(np.mean(values))
        primary_by_direction = [
            trials[("E", "E", d)] - max(trials[("E", "initial", d)], trials[("E", "E-null", d)])
            for d in DIAGONALS
        ]
        e_worst = min(trials[("E", "E", d)] for d in DIAGONALS)
        b_worst = min(trials[("E", "B", d)] for d in DIAGONALS)
        controls = {}
        for policy in ("oracle", "fixed", "anchor"):
            scores = []
            for di in DIAGONALS:
                p = root / "trials" / f"{seed}_B_control_{policy}_{di}.json"
                if not p.exists():
                    raise ValueError(f"incomplete run: missing {p}")
                control = json.loads(p.read_text())
                control_trials = control["trials"]
                if (
                    len(control_trials) != 2
                    or not np.isfinite(float(control["score"]))
                ):
                    raise ValueError(f"invalid control data in {p}")
                for trial in control_trials:
                    _trial_score(trial, p)
                scores.append(float(control["score"]))
            if policy == "oracle" and min(scores) < 0.999:
                raise ValueError(f"oracle control below 0.999 for seed {seed}")
            if policy == "fixed" and max(scores) > 0.0:
                raise ValueError(f"fixed control has positive score for seed {seed}")
            if policy == "anchor" and not np.allclose(scores, 0.50, atol=1e-6):
                raise ValueError(f"anchor control differs from 0.50 for seed {seed}")
            controls[policy] = scores
        rows.append(
            {
                "seed": seed,
                "primary": min(primary_by_direction),
                "e_worst": e_worst,
                "e_minus_b_worst": e_worst - b_worst,
                "controls": controls,
                "cross_eval": {
                    f"{s}->{f}": [trials[(f, s, d)] for d in DIAGONALS]
                    for s in SETS
                    for f in ("B", "E", "F")
                },
            }
        )
    primary = _lower([r["primary"] for r in rows])
    secondary = {}
    if primary["lower_one_sided"] > 0.20:
        absolute = _lower([r["e_worst"] for r in rows])
        delta = _lower([r["e_minus_b_worst"] for r in rows])
        secondary = {
            "absolute_e_worst": absolute,
            "e_minus_b_worst": delta,
            "absolute_pass": absolute["lower_one_sided"] > 0.50,
            "b_floor_pass": delta["lower_one_sided"] > -0.08,
        }
    result = {
        "git_sha": manifest["git_sha"],
        "n": len(rows),
        "primary": primary,
        "primary_pass": primary["lower_one_sided"] > 0.20,
        "secondary_fixed_order": secondary,
        "per_seed": rows,
    }
    out = root / "analysis.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-seeds", type=int, nargs="+")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    seeds = args.eval_seeds or manifest["eval_seeds"]
    print(json.dumps(analyze(args.data, seeds), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
