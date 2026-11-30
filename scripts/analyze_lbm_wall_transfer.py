"""Analyze complete clean wall-transfer evaluation data with fixed-sequence gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

SEEDS = list(range(30000, 30064))
SIGNS = (-1, 1)
SETS = ("initial", "E-null", "E", "B")


def lower(values):
    x = np.asarray(values, float)
    if len(x) != 64 or not np.isfinite(x).all():
        raise ValueError("each gate requires 64 finite paired seed values")
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(64))
    return {
        "mean": m,
        "lower_one_sided_97_5": m - float(t.ppf(0.975, 63)) * se,
        "upper_one_sided_97_5": m + float(t.ppf(0.975, 63)) * se,
    }


def analyze(root: Path):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("smoke") is not False or manifest.get("dirty_tree") is not False:
        raise ValueError("smoke or dirty-tree data cannot produce a gate verdict")
    if manifest.get("eval_seeds") != SEEDS:
        raise ValueError("manifest is not the complete preregistered seed set")
    data = {}
    for seed in SEEDS:
        marker = json.loads((root / "seeds" / f"{seed}.json").read_text())
        if (
            not marker.get("complete")
            or marker.get("git_sha") != manifest["git_sha"]
            or marker.get("train_seed") != 10000 + seed - 30000
            or marker.get("eval_seed") != seed
        ):
            raise ValueError(f"incomplete or mixed seed marker {seed}")
        for domain in ("channel", "periodic"):
            for sign in SIGNS:
                for arm in SETS:
                    p = root / "trials" / f"{seed}_{domain}_{sign:+d}_{arm}.json"
                    row = json.loads(p.read_text())
                    steps = np.asarray(row["step_scores"], float)
                    score = float(row["score"])
                    speed = float(row["max_lattice_speed"])
                    substep_speed = float(row["substep_max_lattice_speed"])
                    if (
                        steps.shape != (12,)
                        or not np.isfinite(steps).all()
                        or not np.isfinite(speed)
                        or speed > 0.30
                        or not np.isfinite(substep_speed)
                        or substep_speed > 0.30
                        or not np.isfinite(score)
                        or abs(score - steps.mean()) > 1e-6
                    ):
                        raise ValueError(f"malformed score/speed data in {p}")
                    if (
                        row.get("seed") != seed
                        or row.get("domain") != domain
                        or row.get("sign") != sign
                        or row.get("genome_set") != arm
                    ):
                        raise ValueError(f"trial identity mismatch in {p}")
                    config = row.get("config")
                    expected_world = dict(manifest.get("config", {}).get(domain, {}))
                    if domain == "channel":
                        expected_world["lbm_channel_sign"] = sign
                    elif isinstance(config, dict):
                        expected_world["lbm_peak_speed"] = config.get("profile_speed")
                    if (
                        row.get("git_sha") != manifest.get("git_sha")
                        or row.get("genome_archive_sha256") != manifest.get("provenance", {}).get(
                            "genome_file_hashes", {}
                        ).get(str(10000 + seed - 30000))
                        or not isinstance(config, dict)
                        or config.get("control") != (arm if arm in ("oracle", "fixed", "anchor") else "genome")
                        or config.get("ticks") != 12
                        or not isinstance(config.get("world"), dict)
                        or config["world"] != expected_world
                        or not isinstance(row.get("max_substep_index"), int)
                        or row["max_substep_index"] < -1
                        or not isinstance(row.get("survival"), list)
                        or len(row["survival"]) != 12
                        or not isinstance(row.get("mean_flow"), list)
                        or len(row["mean_flow"]) != 2
                        or not np.isfinite(np.asarray(row["mean_flow"], float)).all()
                    ):
                        raise ValueError(f"trial provenance/shape mismatch in {p}")
                    data[(seed, domain, sign, arm)] = score
    gate1 = [
        min(
            data[s, "channel", d, "E"]
            - max(data[s, "channel", d, "initial"], data[s, "channel", d, "E-null"])
            for d in SIGNS
        )
        for s in SEEDS
    ]
    gate2 = [min(data[s, "channel", d, "E"] for d in SIGNS) for s in SEEDS]
    gate3 = [
        min(data[s, "channel", d, "E"] - data[s, "periodic", d, "E"] for d in SIGNS) for s in SEEDS
    ]
    outcomes = []
    thresholds = (0.20, 0.50, -0.08)
    values = (gate1, gate2, gate3)
    prior = True
    for _index, (name, threshold, vals) in enumerate(
        zip(
            ("relative_advantage", "absolute_alignment", "periodic_loss_bound"),
            thresholds,
            values,
            strict=True,
        )
    ):
        stat = lower(vals)
        reached = prior
        pass_gate = stat["lower_one_sided_97_5"] > threshold
        resolved = reached and stat["upper_one_sided_97_5"] < threshold
        outcomes.append(
            {
                "gate": name,
                "threshold": threshold,
                **stat,
                "reached": reached,
                "status": "descriptive_only"
                if not reached
                else ("pass" if pass_gate else "resolved_shortfall" if resolved else "unresolved"),
            }
        )
        prior = prior and pass_gate
    result = {
        "n": 64,
        "df": 63,
        "gates": outcomes,
        "interpretation": (
            "Only reached gates have confirmatory status; later gates after the first miss "
            "are descriptive_only."
        ),
        "per_seed": {
            str(s): {"gate1": gate1[i], "gate2": gate2[i], "gate3": gate3[i]}
            for i, s in enumerate(SEEDS)
        },
    }
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    print(json.dumps(analyze(p.parse_args().data), indent=2))
