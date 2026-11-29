"""Apply the frozen ecosystem confirmation gate to paired garden JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = {"food_energy_per_founder": 20.0, "steering_toward_food": 0.15}
CONTROLS = ("founders", "mutated_only", "founder_brains_evolved_bodies")
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20_261_129


def analyze(
    records: list[tuple[int, dict, dict]], blocks: tuple[int, int] = (2000, 3000)
) -> dict:
    per_seed = []
    secondary_pass = {control: [] for control in CONTROLS}
    for requested_seed, first, second in records:
        if first.get("train_seed") != requested_seed or second.get("train_seed") != requested_seed:
            raise ValueError(f"garden train_seed does not match requested seed {requested_seed}")
        if first.get("status") == "extinct" or second.get("status") == "extinct":
            per_seed.append({"seed": requested_seed, "pass": False, "extinct": True})
            continue
        if set(first["eval_world_seeds"]) != set(range(blocks[0], blocks[0] + 8)) or set(
            second["eval_world_seeds"]
        ) != set(range(blocks[1], blocks[1] + 8)):
            raise ValueError("garden world IDs do not match the preregistered blocks")
        diffs = {}
        for metric in METRICS:
            a = np.asarray(first["cohorts"]["evolved"][metric]) - np.asarray(
                first["cohorts"]["evolved_food_blind"][metric]
            )
            b = np.asarray(second["cohorts"]["evolved"][metric]) - np.asarray(
                second["cohorts"]["evolved_food_blind"][metric]
            )
            diffs[metric] = float(min(a.mean(), b.mean()))
        passed = all(diffs[m] >= threshold for m, threshold in METRICS.items())
        per_seed.append(
            {"seed": requested_seed, "pass": passed, "margins": diffs, "extinct": False}
        )
        for control in CONTROLS:
            secondary_pass[control].append(
                all(
                    np.mean(g["cohorts"]["evolved"]["food_energy_per_founder"])
                    > np.mean(g["cohorts"][control]["food_energy_per_founder"])
                    for g in (first, second)
                )
            )
    margins = {
        m: np.asarray([0.0 if r.get("extinct") else r["margins"][m] for r in per_seed])
        for m in METRICS
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    lower = {}
    for metric, values in margins.items():
        if len(values) == 0:
            lower[metric] = None
        else:
            draws = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))].mean(
                axis=1
            )
            lower[metric] = float(np.quantile(draws, 0.025))
    passing = sum(r["pass"] for r in per_seed)
    return {
        "seeds": per_seed,
        "passing_seeds": passing,
        "primary_pass": passing >= 9 and all(v is not None and v > 0 for v in lower.values()),
        "bootstrap_lower_95": lower,
        "bootstrap_resamples": BOOTSTRAPS,
        "bootstrap_rng_seed": BOOTSTRAP_SEED,
        "secondary_pass_by_seed": secondary_pass,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/ecosystem_confirm"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5, 15)))
    parser.add_argument("--blocks", type=int, nargs=2, default=(2000, 3000))
    args = parser.parse_args()
    records = []
    for seed in args.seeds:
        run = args.root / f"seed_{seed}"
        first_path = run / f"garden_{args.blocks[0]}_{args.blocks[0] + 7}.json"
        second_path = run / f"garden_{args.blocks[1]}_{args.blocks[1] + 7}.json"
        records.append(
            (
                seed,
                json.loads(first_path.read_text()),
                json.loads(second_path.read_text()),
            )
        )
    result = analyze(records, tuple(args.blocks))
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    return 0 if result["primary_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
