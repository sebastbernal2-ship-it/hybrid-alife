"""Measure zero-shot frozen-population transfer to a straight live LBM channel."""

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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from measure_lbm_independent_target import (
    ARMS,
    PROTOCOL,
    _sha256,
    embodied_law_config,
)

from hybrid_alife.agents.embodied import observe_embodied
from hybrid_alife.experiments.runner import initialize_sim, step_sim
from hybrid_alife.physics.lbm import LiveLBM

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEEDS = list(range(10000, 10064))
EVAL_SEEDS = list(range(30000, 30064))
SIGNS = (-1, 1)
CHANNEL = dict(
    flow_solver="lbm_live",
    lbm_box="straight_channel",
    lbm_channel_sign=1,
    lbm_peak_speed=0.075,
    lbm_viscosity=0.10,
    lbm_law_relax_steps=0.0,
    lbm_agent_drag=2.0,
    lbm_agent_coupling="monopole",
)
PERIODIC = dict(
    flow_solver="lbm_live",
    lbm_box="periodic",
    lbm_peak_speed=0.075,
    lbm_viscosity=0.10,
    lbm_law_relax_steps=20.0,
    lbm_agent_drag=2.0,
    lbm_agent_coupling="monopole",
)


def _atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _dirty() -> bool:
    return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))


def _stream(seed: int, sign: int) -> int:
    raw = hashlib.sha256(f"wall-transfer:{seed}:{sign}".encode()).digest()[:4]
    return int.from_bytes(raw, "little")


def _trial_config(domain: str, control: str, speed: float, sign: int) -> dict:
    world = dict(CHANNEL if domain == "channel" else PERIODIC)
    if domain == "channel":
        world["lbm_channel_sign"] = sign
    else:
        world["lbm_peak_speed"] = speed
    return {
        "world": world,
        "control": control,
        "profile_speed": None if domain == "channel" else speed,
        "score_enabled": True,
        "ticks": 12,
    }


def _validate_trial(row: dict, *, seed: int, domain: str, sign: int, arm: str,
                    git_sha: str, speed: float, smoke: bool, genome_archive_sha256: str,
                    path: Path) -> None:
    required = {
        "seed", "sign", "domain", "control", "score", "step_scores",
        "max_lattice_speed", "substep_max_lattice_speed", "max_substep_index",
        "wall_contacts", "survival", "mean_flow", "profile_speed",
        "observation_finite", "observation_shape", "trial_stream_seed",
        "action_trace_sha256", "score_enabled", "genome_set", "git_sha", "config",
        "genome_archive_sha256",
    }
    if not isinstance(row, dict) or not required <= row.keys():
        raise ValueError(f"malformed or incomplete trial in {path}")
    if (row["seed"], row["domain"], row["sign"], row["genome_set"]) != (seed, domain, sign, arm):
        raise ValueError(f"resume trial identity mismatch in {path}")
    control = arm if arm in ("oracle", "fixed", "anchor") else "genome"
    expected_config = _trial_config(domain, control, speed, sign)
    if (row["git_sha"] != git_sha or row["config"] != expected_config
            or row["genome_archive_sha256"] != genome_archive_sha256):
        raise ValueError(f"resume trial provenance mismatch in {path}")
    if not isinstance(row["step_scores"], list) or len(row["step_scores"]) != 12:
        raise ValueError(f"malformed score shape in {path}")
    if not isinstance(row["survival"], list) or len(row["survival"]) != 12:
        raise ValueError(f"malformed survival shape in {path}")
    if not isinstance(row["mean_flow"], list) or len(row["mean_flow"]) != 2:
        raise ValueError(f"malformed flow shape in {path}")
    finite_values = [*row["step_scores"], *row["mean_flow"], row["max_lattice_speed"],
                     row["substep_max_lattice_speed"], row["profile_speed"]]
    if row["score"] is not None:
        finite_values.append(row["score"])
    if not np.isfinite(np.asarray(finite_values, float)).all():
        raise ValueError(f"non-finite trial data in {path}")
    if row["max_lattice_speed"] > 0.30 or row["substep_max_lattice_speed"] > 0.30:
        raise ValueError(f"resume trial exceeds the 0.30 lattice-speed guard in {path}")
    if row["observation_finite"] is not True or not isinstance(row["observation_shape"], list):
        raise ValueError(f"malformed observation data in {path}")
    if row["max_substep_index"] < -1 or row["trial_stream_seed"] != _stream(seed, sign):
        raise ValueError(f"malformed substep/seed provenance in {path}")


def _existing_trial(path: Path, **provenance) -> dict | None:
    """Load and validate a resume hit before the caller performs any evaluation."""
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    _validate_trial(row, path=path, **provenance)
    return row


def _mean_flow(lbm) -> np.ndarray:
    return np.asarray(lbm.velocity(), dtype=float).mean(axis=(0, 1))


def _observation(state, cfg) -> np.ndarray:
    """Return the actual policy input tensor, including all configured senses."""
    return np.asarray(
        observe_embodied(
            state.embodied, state.world, cfg.embodied, cfg.world, state.rng
        )
    )


def evaluate(
    seed: int,
    sign: int,
    domain: str,
    genomes: dict | None,
    profile_speed: float | None = None,
    control: str = "genome",
    score_enabled: bool = True,
) -> dict:
    cfg = embodied_law_config(
        _stream(seed, sign),
        generations=1,
        population=16,
        steps_per_generation=1,
        size=14,
        proprioception=True,
        unit_flow_features=True,
        flow_head=True,
    )
    world = (
        dict(CHANNEL, lbm_channel_sign=sign)
        if domain == "channel"
        else dict(PERIODIC, lbm_peak_speed=profile_speed)
    )
    cfg = replace(
        cfg,
        world=replace(cfg.world, **world),
        embodied=replace(cfg.embodied, initial_alive_fraction=1.0),
    )
    if control != "genome":
        # Scripted score controls do not need agent-fluid coupling.
        cfg = replace(cfg, world=replace(cfg.world, lbm_agent_drag=0.0))
    state = initialize_sim(cfg)
    state.avida = None
    if genomes is not None:
        state.embodied.genomes = {k: jnp.asarray(v) for k, v in genomes.items()}
    # Environment initialization clones the same 3000-step agent-free steady channel.
    measured = _mean_flow(state.lbm)
    if domain == "periodic":
        state.lbm = state.lbm.with_uniform_flow((float(sign) * profile_speed, 0.0))
        measured = _mean_flow(state.lbm)
    state.world.flow = jnp.asarray(state.lbm.flow())
    observation_before = _observation(state, cfg).copy()
    ref = np.array([float(sign), 0.0])
    if control != "genome":
        vec = {
            "oracle": ref,
            "fixed": np.array([1.0, 0.0]),
            "anchor": np.array([0.5 * sign, np.sqrt(0.75)]),
        }[control]
        state.embodied.genomes = {
            "w_flow": np.zeros((16, 2, 2), np.float32),
            "b_flow": np.broadcast_to(np.arctanh(np.clip(vec, -0.999, 0.999)), (16, 2)).copy(),
        }
    scores, speeds, substep_speeds, contacts, alive_counts = [], [], [], 0, []
    trace_hash = hashlib.sha256()
    lineage = 16
    for _ in range(12):
        state, lineage = step_sim(state, cfg, lineage, allow_reproduction=False)
        action = np.asarray(state.embodied.last_action[:, :2], float)
        alive = np.asarray(state.embodied.alive, bool)
        trace_hash.update(np.ascontiguousarray(action).tobytes())
        trace_hash.update(np.ascontiguousarray(alive).tobytes())
        norms = np.linalg.norm(action, axis=1)
        cos = np.divide(action @ ref, norms, out=np.zeros_like(norms), where=norms > 1e-8)
        if score_enabled:
            scores.append(float(np.mean(np.where(alive, cos, 0.0))))
        speeds.append(float(np.max(np.linalg.norm(state.lbm.velocity(), axis=-1))))
        substep_speeds.append(float(state.lbm.max_substep_speed))
        alive_counts.append(int(alive.sum()))
        wall_axis = np.asarray(state.embodied.positions)[:, 1]
        contacts += int(np.count_nonzero((wall_axis < 1 / 14) | (wall_axis >= 13 / 14)))
    return {
        "seed": seed,
        "sign": sign,
        "domain": domain,
        "control": control,
        "score": float(np.mean(scores)) if scores else None,
        "step_scores": scores,
        # Preserve the all-substep maximum in the primary recorded maximum too.
        "max_lattice_speed": max(max(speeds), max(substep_speeds)),
        "substep_max_lattice_speed": max(substep_speeds),
        "max_substep_index": int(state.lbm.max_substep_index),
        "wall_contacts": contacts,
        "survival": alive_counts,
        "mean_flow": measured.tolist(),
        "profile_speed": abs(float(measured[0])),
        "observation_finite": bool(np.isfinite(observation_before).all()),
        "observation_shape": list(observation_before.shape),
        "trial_stream_seed": _stream(seed, sign),
        "action_trace_sha256": trace_hash.hexdigest(),
        "score_enabled": score_enabled,
    }


def verify_archive(archive: Path, extracted: Path) -> dict:
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    expected_archive = "a263b96f43d600cee51b0edf4522f7db35d831e67cf3e204098028d68793f6ec"
    if archive_sha != expected_archive:
        raise ValueError(f"archive SHA mismatch: {archive_sha}")
    sums = ROOT / "docs/results/embodied_law_lbm_independent_target/SHA256SUMS"
    expected = dict(
        line.split("  ", 1)[::-1]
        for line in sums.read_text().splitlines()
        if "genomes/train_" in line
    )
    manifest = json.loads((extracted / "manifest.json").read_text())
    if manifest.get("git_sha") != "3e799cc6aee3e64f8df891fadae2d0875576ed46":
        raise ValueError("archived source SHA differs from committed provenance")
    hashes = {}
    for seed in TRAIN_SEEDS:
        path = extracted / "genomes" / f"train_{seed}.pkl"
        rel = f"outputs/lbm_independent_target/genomes/train_{seed}.pkl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected.get(rel) != digest:
            raise ValueError(f"genome file SHA mismatch: {path}")
        data = pickle.loads(path.read_bytes())
        if set(data) != set(ARMS):
            raise ValueError(f"malformed arms in {path}")
        initial = data["B"]["initial_sha256"]
        if any(data[a]["initial_sha256"] != initial for a in ARMS):
            raise ValueError(f"initial set mismatch in {path}")
        for arm in ARMS:
            if _sha256(data[arm]["genomes"]) != data[arm]["genome_sha256"]:
                raise ValueError(f"genome array hash mismatch: {path} {arm}")
        hashes[str(seed)] = digest
    return {
        "archive_sha256": archive_sha,
        "source_sha": manifest["git_sha"],
        "genome_file_hashes": hashes,
    }


def _seed_job(args):
    seed, output, speed, smoke, git_sha, archive_hash = args
    train_seed = TRAIN_SEEDS[seed - 30000] if not smoke else TRAIN_SEEDS[0]
    data = pickle.loads(
        (ROOT / "outputs/lbm_independent_target/genomes" / f"train_{train_seed}.pkl").read_bytes()
    )
    sets = ("oracle", "fixed", "anchor") if smoke else ("initial", "E-null", "E", "B")
    for domain in ("channel", "periodic"):
        for sign in SIGNS:
            for arm in sets:
                if arm in ("oracle", "fixed", "anchor"):
                    genomes = None
                elif arm == "initial":
                    genomes = data["B"]["initial"]
                else:
                    genomes = data[arm]["genomes"]
                path = Path(output) / "trials" / f"{seed}_{domain}_{sign:+d}_{arm}.json"
                row = _existing_trial(
                    path, seed=seed, domain=domain, sign=sign, arm=arm,
                    git_sha=git_sha, speed=speed, smoke=smoke,
                    genome_archive_sha256=archive_hash,
                )
                if row is None:
                    try:
                        row = evaluate(
                            seed, sign, domain, genomes, speed, arm if genomes is None else "genome"
                        )
                    except Exception as exc:
                        _atomic(
                            Path(output) / "failures" / f"{seed}_{domain}_{sign:+d}_{arm}.json",
                            {"seed": seed, "domain": domain, "sign": sign,
                             "genome_set": arm, "error": str(exc)},
                        )
                        raise
                    row["genome_set"] = arm
                    row["git_sha"] = git_sha
                    row["config"] = _trial_config(domain, row["control"], speed, sign)
                    row["genome_archive_sha256"] = archive_hash
                    _atomic(path, row)
                if row["max_lattice_speed"] > 0.30 or row["substep_max_lattice_speed"] > 0.30:
                    raise ValueError(f"stop: lattice speed exceeds 0.30 in {path}")
        if smoke:
            for policy, expected in (("oracle", 1.0), ("fixed", None), ("anchor", 0.5)):
                scores = [
                    json.loads(
                        (
                            Path(output) / "trials" / f"{seed}_{domain}_{sign:+d}_{policy}.json"
                        ).read_text()
                    )["score"]
                    for sign in SIGNS
                ]
                if policy == "oracle" and min(scores) < 0.999:
                    raise ValueError(f"{domain} oracle smoke below 0.999")
                if policy == "fixed" and min(scores) > -0.999:
                    raise ValueError(f"{domain} fixed smoke above -0.999")
                if policy == "anchor" and not np.allclose(scores, expected, atol=1e-6):
                    raise ValueError(f"{domain} anchor smoke differs from 0.50")
            on = evaluate(seed, 1, domain, None, speed, "oracle", True)
            off = evaluate(seed, 1, domain, None, speed, "oracle", False)
            if on["action_trace_sha256"] != off["action_trace_sha256"]:
                raise ValueError(f"{domain} action trace changed when scoring toggled")
            if not on["observation_finite"]:
                raise ValueError(f"{domain} observation isolation smoke failed")
    return {"eval_seed": seed, "train_seed": train_seed, "complete": True}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path("/home/vorte/code/hybrid-alife-archive/lbm_independent_target_3e799cc.tar.gz"),
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.workers != 2:
        p.error("protocol requires exactly two workers")
    provenance = verify_archive(a.archive, ROOT / "outputs/lbm_independent_target")
    git, dirty = _git_sha(), _dirty()
    if not a.smoke and dirty:
        raise ValueError("non-smoke data requires a clean source tree")
    manifest = {
        "git_sha": git,
        "dirty_tree": dirty,
        "smoke": a.smoke,
        "train_seeds": TRAIN_SEEDS,
        "eval_seeds": [31000, 31001] if a.smoke else EVAL_SEEDS,
        "domains": ["channel", "periodic"],
        "signs": list(SIGNS),
        "protocol": PROTOCOL,
        "config": {"channel": CHANNEL, "periodic": PERIODIC, "ticks": 12},
        "provenance": provenance,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    manifest_path = a.out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for key in (
            "git_sha",
            "dirty_tree",
            "smoke",
            "train_seeds",
            "eval_seeds",
            "domains",
            "signs",
            "protocol",
            "config",
            "provenance",
        ):
            if previous.get(key) != manifest[key]:
                raise ValueError(f"cannot resume with mismatched manifest field: {key}")
    else:
        _atomic(manifest_path, manifest)
    # Smoke exercises scoring/physics controls; full study consumes the frozen archived sets.
    seeds = manifest["eval_seeds"]
    blank = LiveLBM.channel(14, 14, nu=0.10, peak_speed=0.075, warm_steps=3000, force_sign=1)
    profile_before = blank.velocity()[:, :, 0].mean(axis=0)
    y = np.arange(1, 13) - 0.5
    analytic = blank.body_force * y * (12 - y) / (2 * 0.10)
    profile_error = float(np.max(np.abs(profile_before[1:13] - analytic)) / 0.075)
    transverse = float(np.max(np.abs(blank.velocity()[:, :, 1])))
    mass0 = float(blank.f.sum())
    blank_after = blank.advance(120)
    mass_drift = abs(float(blank_after.f.sum()) - mass0) / mass0
    profile_drift = float(
        np.max(np.abs(blank_after.velocity()[:, :, 0].mean(axis=0) - profile_before)) / 0.075
    )
    if profile_error >= 0.02 or transverse >= 1e-6 or mass_drift >= 1e-8 or profile_drift >= 1e-5:
        raise ValueError(
            "blank-channel smoke failure: "
            f"profile={profile_error}, transverse={transverse}, "
            f"mass={mass_drift}, drift={profile_drift}"
        )
    speed = abs(float(blank.mean_velocity()[0]))
    _atomic(
        a.out / "smoke_physics.json",
        {
            "profile_relative_error": profile_error,
            "transverse_max": transverse,
            "relative_mass_drift": mass_drift,
            "relative_profile_drift": profile_drift,
            "periodic_match_speed": speed,
        },
    )
    jobs = [(seed, str(a.out), speed, a.smoke, git,
             provenance["genome_file_hashes"][str(TRAIN_SEEDS[0] if a.smoke else TRAIN_SEEDS[seed - 30000])])
            for seed in seeds]
    with mp.get_context("spawn").Pool(2) as pool:
        for result in pool.imap_unordered(_seed_job, jobs):
            result.update(git_sha=git)
            _atomic(a.out / "seeds" / f"{result['eval_seed']}.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
