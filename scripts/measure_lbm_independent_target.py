"""Measure frozen embodied genomes against an independent, rotated live-fluid target.

Smoke example: PYTHONPATH=src JAX_PLATFORMS=cpu venv/bin/python \
    scripts/measure_lbm_independent_target.py --out outputs/lbm_independent_target \
    --train-seeds 9990 9991 --eval-seeds 19990 19991 --workers 2 --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax.numpy as jnp
import numpy as np

from hybrid_alife.experiments.latent_law_embodied import (
    embodied_law_config,
    run_embodied_law_pilot,
)
from hybrid_alife.experiments.runner import initialize_sim, step_sim

ROOT = Path(__file__).resolve().parents[1]
CARDINALS = ((0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0))
DIAGONALS = tuple((x / np.sqrt(2), y / np.sqrt(2)) for x, y in ((1, -1), (1, 1), (-1, 1), (-1, -1)))
ROTATIONS = (-60.0, 60.0)
ARMS = ("B", "E", "F", "E-null")
FLUIDS = {
    "B": dict(
        flow_solver="lbm_live",
        lbm_box="periodic",
        lbm_peak_speed=0.25,
        lbm_law_relax_steps=20.0,
        lbm_agent_drag=0.0,
        lbm_agent_coupling="monopole",
    ),
    "E": dict(
        flow_solver="lbm_live",
        lbm_box="periodic",
        lbm_peak_speed=0.25,
        lbm_law_relax_steps=20.0,
        lbm_agent_drag=2.0,
        lbm_agent_coupling="monopole",
    ),
    "F": dict(
        flow_solver="lbm_live",
        lbm_box="periodic",
        lbm_peak_speed=0.25,
        lbm_law_relax_steps=20.0,
        lbm_agent_drag=2.0,
        lbm_agent_coupling="dipole",
    ),
}
PROTOCOL = dict(
    generations=8,
    population=16,
    steps_per_generation=8,
    size=14,
    proprioception=True,
    displacement_reward=5.0,
    mutate_survivors=False,
    linear_policy=False,
    unit_flow_features=True,
    fitness_steps=6,
    rank_replacement=True,
    immigrant_fraction=0.25,
    flow_head=True,
    raw_flow_features=False,
)


def _sha256(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        h.update(name.encode())
        h.update(value.dtype.str.encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.tobytes())
    return h.hexdigest()


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def git_dirty() -> bool:
    return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))


def _valid_vector(values, length: int, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must be a finite vector of length {length}, got {result.shape}")
    return result


def train_genome_set(seed: int, arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    fluid = "E" if arm == "E-null" else arm
    pilot = run_embodied_law_pilot(
        seed=seed,
        directions=CARDINALS,
        world_overrides=FLUIDS[fluid],
        fitness_mode="null_min_alignment" if arm == "E-null" else "min_alignment",
        **PROTOCOL,
    )
    genomes = {k: np.asarray(v) for k, v in pilot["state"].embodied.genomes.items()}
    initial = {k: np.asarray(v) for k, v in pilot["initial_genomes"].items()}
    if not all(np.isfinite(a).all() for a in (*genomes.values(), *initial.values())):
        raise ValueError("nonfinite genome")
    return {
        "arm": arm,
        "seed": seed,
        "genomes": genomes,
        "initial": initial,
        "genome_sha256": _sha256(genomes),
        "initial_sha256": _sha256(initial),
        "training_alignment": np.asarray(pilot["training_alignment"], dtype=float).tolist(),
    }


def _rotate(vector, degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def evaluate_trial(
    seed: int, direction, rotation: float, fluid: str, genomes, policy: str = "genome"
) -> dict:
    if fluid not in FLUIDS:
        raise ValueError(f"unknown fluid {fluid}")
    nominal = _valid_vector(direction, 2, "nominal direction")
    nominal /= np.linalg.norm(nominal)
    reference = _rotate(nominal, rotation) * 0.20
    reference_unit = reference / np.linalg.norm(reference)
    if policy == "oracle":
        control_vector = reference_unit
    elif policy == "fixed":
        control_vector = -nominal
    elif policy == "anchor":
        control_vector = nominal
    else:
        control_vector = None
    if control_vector is not None:
        genomes = {
            "w_flow": np.zeros((16, 2, 2), dtype=np.float32),
            "b_flow": np.broadcast_to(
                np.arctanh(np.clip(control_vector, -0.999, 0.999)), (16, 2)
            ).copy(),
        }
    # Matched initial state for all arms and fluids at the same eval seed/direction/rotation.
    stream_key = f"{seed}:{tuple(np.round(nominal, 8))}:{rotation:+.0f}"
    stream_seed = int.from_bytes(hashlib.sha256(stream_key.encode()).digest()[:4], "little")
    cfg = embodied_law_config(
        stream_seed,
        generations=1,
        population=16,
        steps_per_generation=1,
        size=14,
        proprioception=True,
        unit_flow_features=True,
        flow_head=True,
    )
    from dataclasses import replace

    cfg = replace(
        cfg,
        world=replace(cfg.world, **FLUIDS[fluid]),
        embodied=replace(cfg.embodied, initial_alive_fraction=1.0),
    )
    state = initialize_sim(cfg)
    state.avida = None
    if genomes is not None:
        state.embodied.genomes = {k: jnp.asarray(v) for k, v in genomes.items()}
    lineage = 16
    target = reference_unit * (0.20 * cfg.world.lbm_peak_speed)
    state.lbm = state.lbm.with_uniform_flow(tuple(map(float, target)))
    import jax.numpy as jnp_local

    state.world.flow = jnp_local.asarray(state.lbm.flow())
    expected = np.broadcast_to(reference_unit * 0.20, np.asarray(state.world.flow).shape)
    if not np.allclose(np.asarray(state.world.flow), expected, atol=1e-7):
        raise ValueError("rotated target not present in agent world flow at trial start")
    obs = (
        np.asarray(state.embodied.previous_velocity)
        if state.embodied.previous_velocity is not None
        else None
    )
    if obs is None or not np.isfinite(obs).all():
        raise ValueError("invalid initial policy observations")
    # Trial-specific action controls use the same simulator and fluid coupling.
    scores, max_lattice_speed = [], 0.0
    for _ in range(12):
        state, lineage = step_sim(state, cfg, lineage, allow_reproduction=False)
        commands = np.asarray(state.embodied.last_action[:, :2], dtype=np.float64)
        alive = np.asarray(state.embodied.alive, dtype=bool)
        norms = np.linalg.norm(commands, axis=1)
        cosine = np.divide(
            commands @ reference_unit, norms, out=np.zeros_like(norms), where=norms > 1e-8
        )
        scores.append(float(np.mean(np.where(alive, cosine, 0.0))))
        max_lattice_speed = max(
            max_lattice_speed, float(np.max(np.linalg.norm(state.lbm.velocity(), axis=-1)))
        )
    # The caller persists the complete trial and then aborts, preserving the measured maximum.
    return {
        "seed": seed,
        "direction": nominal.tolist(),
        "rotation_deg": rotation,
        "fluid": fluid,
        "policy": policy,
        "score": float(np.mean(scores)),
        "step_scores": scores,
        "max_lattice_speed": max_lattice_speed,
        "reference": reference.tolist(),
        "nominal": nominal.tolist(),
        "probe_stream_seed": stream_seed,
    }


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _seed_job(args):
    train_seed, eval_seed, out_text, smoke = args
    out = Path(out_text)
    started = time.perf_counter()
    train_path = out / "genomes" / f"train_{train_seed}.pkl"
    if train_path.exists():
        data = pickle.loads(train_path.read_bytes())
    else:
        data = {arm: train_genome_set(train_seed, arm) for arm in ARMS}
        # Freeze and hash before any evaluation.
        for row in data.values():
            row["genome_sha256"] = _sha256(row["genomes"])
        train_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = train_path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(data))
        tmp.replace(train_path)
    dirs = DIAGONALS
    fluids = ("B", "E", "F")
    set_names = ("initial", *ARMS)
    results = []
    for fluid in fluids:
        for genome_name in set_names:
            genomes = (
                data["B"]["initial"] if genome_name == "initial" else data[genome_name]["genomes"]
            )
            for di, direction in enumerate(dirs):
                for rotation in ROTATIONS:
                    key = f"{eval_seed}_{fluid}_{genome_name}_{di}_{rotation:+.0f}.json"
                    path = out / "trials" / key
                    if path.exists():
                        trial = json.loads(path.read_text())
                    else:
                        # Pairing is by same eval seed and same start stream for every arm/fluid.
                        trial = evaluate_trial(eval_seed, direction, rotation, fluid, genomes)
                        trial["genome_set"] = genome_name
                        _atomic_json(path, trial)
                        if trial["max_lattice_speed"] > 0.30:
                            raise ValueError(
                                f"lattice speed {trial['max_lattice_speed']:.6f} exceeds 0.30; "
                                f"recorded {path}"
                            )
                    if trial["max_lattice_speed"] > 0.30:
                        raise ValueError(
                            f"lattice speed {trial['max_lattice_speed']:.6f} exceeds 0.30; "
                            f"recorded {path}"
                        )
                    results.append(trial)
    # Scripted controls score commanded thrust only; their commands and target are
    # fluid-independent, so keep them in B to avoid irrelevant drag-induced failures.
    for di, direction in enumerate(dirs):
        for policy in ("oracle", "fixed", "anchor"):
            path = out / "trials" / f"{eval_seed}_B_control_{policy}_{di}.json"
            if not path.exists():
                trials = [
                    evaluate_trial(eval_seed, direction, rot, "B", None, policy)
                    for rot in ROTATIONS
                ]
                # Anchor nominal score is the mean of +/-60°, analytically 0.5.
                score = float(np.mean([t["score"] for t in trials]))
                _atomic_json(
                    path,
                    {
                        "seed": eval_seed,
                        "policy": policy,
                        "direction": list(direction),
                        "score": score,
                        "trials": trials,
                    },
                )
            control = json.loads(path.read_text())
            if any(t["max_lattice_speed"] > 0.30 for t in control["trials"]):
                raise ValueError(f"control lattice speed exceeds 0.30; recorded {path}")
    elapsed = time.perf_counter() - started
    row = {
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "elapsed_seconds": elapsed,
        "git_sha": git_sha(),
        "genome_hashes": {a: data[a]["genome_sha256"] for a in ARMS},
        "complete": True,
    }
    _atomic_json(out / "seeds" / f"{eval_seed}.json", row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(range(10000, 10064)))
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(20000, 20064)))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or len(args.train_seeds) != len(args.eval_seeds):
        parser.error("workers must be positive and train/eval seed lists must have equal length")
    if len(set(args.train_seeds)) != len(args.train_seeds) or len(set(args.eval_seeds)) != len(
        args.eval_seeds
    ):
        parser.error("train and eval seed lists must not contain duplicates")
    expected_train = list(range(10000, 10064))
    expected_eval = list(range(20000, 20064))
    if args.smoke and (
        set(args.train_seeds) - {9990, 9991} or set(args.eval_seeds) - {19990, 19991}
    ):
        parser.error("--smoke only accepts train seeds 9990-9991 and eval seeds 19990-19991")
    if not args.smoke and (args.train_seeds != expected_train or args.eval_seeds != expected_eval):
        parser.error("non-smoke runs require the preregistered train/eval seed pairs")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "git_sha": git_sha(),
        "dirty_tree": git_dirty(),
        "train_seeds": args.train_seeds,
        "eval_seeds": args.eval_seeds,
        "workers": args.workers,
        "protocol": PROTOCOL,
        "arms": list(ARMS),
        "smoke": args.smoke,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in (
            "git_sha",
            "dirty_tree",
            "train_seeds",
            "eval_seeds",
            "protocol",
            "arms",
            "smoke",
        ):
            if old.get(key) != manifest[key]:
                parser.error(f"cannot resume with mismatched manifest field: {key}")
    else:
        _atomic_json(manifest_path, manifest)
    jobs = [
        (a, b, str(args.out), args.smoke)
        for a, b in zip(args.train_seeds, args.eval_seeds, strict=True)
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(_seed_job, jobs):
            print(json.dumps(row, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
