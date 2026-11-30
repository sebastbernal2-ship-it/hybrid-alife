"""Diagnostic-only wall-speed sweep; deliberately records no policy scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import tarfile
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import jax.numpy as jnp
import numpy as np
from measure_lbm_wall_transfer import _stream, embodied_law_config

from hybrid_alife.experiments.runner import initialize_sim, step_sim
from hybrid_alife.physics import lbm
from hybrid_alife.physics.lbm import LiveLBM

ROOT = Path(__file__).resolve().parents[1]
SETS = ("initial", "E-null", "E", "B")
SIGNS = (-1, 1)
SEEDS = range(31100, 31164)
ARCHIVE_SHA = "a263b96f43d600cee51b0edf4522f7db35d831e67cf3e204098028d68793f6ec"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(archive: Path, dest: Path):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("archive SHA mismatch")
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("/manifest.json") or "/genomes/train_" in member.name:
                tf.extract(member, dest, filter="data")
    return dest / "outputs/lbm_independent_target/genomes"


def run_trial(args):
    seed, sign, domain, arm, genome_file, output, variant = args
    record_path = Path(output) / f"{seed}_{domain}_{sign:+d}_{arm}_{variant}.json"
    if record_path.exists():
        row = json.loads(record_path.read_text())
        expected_identity = {
            "seed": seed,
            "train_seed": 10000 + seed - 31100,
            "sign": sign,
            "domain": domain,
            "genome_set": arm,
            "variant": variant,
        }
        if any(row.get(key) != value for key, value in expected_identity.items()):
            raise ValueError(f"cached trial identity mismatch in {record_path}")
        return row
    dataset = pickle.loads(Path(genome_file).read_bytes())
    genomes = dataset["B"]["initial"] if arm == "initial" else dataset[arm]["genomes"]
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
    world = dict(
        flow_solver="lbm_live",
        lbm_box="straight_channel" if domain == "channel" else "periodic",
        lbm_channel_sign=sign,
        lbm_peak_speed=0.075,
        lbm_viscosity=0.10,
        lbm_law_relax_steps=0.0 if domain == "channel" else 20.0,
        lbm_agent_drag=2.0 if variant != "low_drag" else 0.5,
        lbm_agent_coupling="monopole",
    )
    if variant == "no_wall":
        world.update(lbm_box="periodic", lbm_law_relax_steps=20.0)
    cfg = replace(
        cfg,
        world=replace(cfg.world, **world),
        embodied=replace(cfg.embodied, initial_alive_fraction=1.0),
    )
    state = initialize_sim(cfg)
    state.avida = None
    state.embodied.genomes = {k: jnp.asarray(v) for k, v in genomes.items()}
    if domain == "periodic" or variant == "no_wall":
        state.lbm = state.lbm.with_uniform_flow((float(sign) * 0.0499028, 0.0))
    # Diagnostic-only bypass: retain native evolution, but advance one substep at a time
    # to locate the peak cell and preserve every intermediate field.
    # This bypass is local to this diagnostic process and is restored in finally.
    # States after the first 0.3 exceedance are outside the validated low-Mach regime.
    old_guard = lbm.MAX_LATTICE_SPEED
    lbm.MAX_LATTICE_SPEED = float("inf")
    original = LiveLBM.advance
    samples = []
    tick_holder = {"state": state}

    def sampled_advance(self, steps, force=None):
        cur = self
        for _ in range(steps):
            active_force = force
            if active_force is None:
                active_force = cur.pending_force
            if variant == "cap_overlap" and active_force is not None:
                active_force = np.asarray(active_force).copy()
                mag = np.linalg.norm(active_force, axis=-1)
                active_force *= np.minimum(1.0, 0.02 / np.maximum(mag, 1e-12))[..., None]
            cur = original(cur, 1, active_force)
            vel = cur.velocity()
            speed = np.linalg.norm(vel, axis=-1)
            cell = np.unravel_index(np.argmax(speed), speed.shape)
            h, w = cur.shape
            pos = np.asarray(tick_holder["state"].embodied.positions)
            alive = np.asarray(tick_holder["state"].embodied.alive, bool)
            cells = np.clip(np.floor(pos * [h, w]).astype(int), [0, 0], [h - 1, w - 1])
            overlap = int(np.count_nonzero(alive & np.all(cells == cell, axis=1)))
            distance = (
                min(cell[1], w - 1 - cell[1])
                if domain == "channel" and variant != "no_wall"
                else None
            )
            force_field = (
                self.pending_force if self.pending_force is not None else np.zeros((h, w, 2))
            )
            samples.append(
                dict(
                    substep=cur.substep_count,
                    max_speed=float(speed[cell]),
                    cell=list(cell),
                    wall_distance=distance,
                    density=float(cur.rho.T[cell]),
                    agent_count_at_outer_step_start=overlap,
                    applied_force_at_peak_cell=float(np.linalg.norm(force_field[cell])),
                    agent_relative_speed=None,
                )
            )
        return cur

    LiveLBM.advance = sampled_advance
    try:
        lineage = 16
        for _ in range(12):
            before = np.asarray(state.embodied.positions).copy()
            start_index = len(samples)
            state, lineage = step_sim(state, cfg, lineage, allow_reproduction=False)
            after = np.asarray(state.embodied.positions)
            disp = after - before
            if domain == "channel":
                disp[:, 0] -= np.round(disp[:, 0])
            elif cfg.world.toroidal:
                disp -= np.round(disp)
            rel = (
                disp
                - cfg.embodied.flow_movement_scale
                * np.asarray(state.world.flow)[
                    np.clip((before[:, 0] * 14).astype(int), 0, 13),
                    np.clip((before[:, 1] * 14).astype(int), 0, 13),
                ]
            )
            rel_speed = float(np.max(np.linalg.norm(rel, axis=1) * 14 / cfg.world.lbm_substeps))
            for sample in samples[start_index:]:
                sample["agent_relative_speed"] = rel_speed
            tick_holder["state"] = state
    finally:
        LiveLBM.advance = original
        lbm.MAX_LATTICE_SPEED = old_guard
    row = dict(
        seed=seed,
        train_seed=10000 + seed - 31100,
        sign=sign,
        domain=domain,
        genome_set=arm,
        variant=variant,
        per_substep=samples,
        trial_max_speed=max(x["max_speed"] for x in samples),
    )
    record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = record_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(
            row, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)
        )
        + "\n"
    )
    tmp_path.replace(record_path)
    return row


def load_rows(out, seeds=None):
    allowed = None if seeds is None else set(int(s) for s in seeds)
    return [
        row
        for path in sorted(Path(out).glob("*_baseline.json"))
        if (row := json.loads(path.read_text()))
        and (allowed is None or int(row["seed"]) in allowed)
    ]


def generate_report(out, seeds=None):
    out = Path(out)
    rows = load_rows(out, seeds)
    if not rows:
        raise ValueError(f"no baseline trial records found in {out}")
    selected_seeds = sorted(
        set(int(s) for s in seeds) if seeds is not None else {int(r["seed"]) for r in rows}
    )
    expected_baseline = {
        (seed, domain, sign, genome, "baseline")
        for seed in selected_seeds
        for domain in ("channel", "periodic")
        for sign in SIGNS
        for genome in SETS
    }
    actual_baseline = {
        (int(r["seed"]), r["domain"], int(r["sign"]), r["genome_set"], r["variant"])
        for r in rows
    }
    if actual_baseline != expected_baseline:
        missing = sorted(expected_baseline - actual_baseline)
        unexpected = sorted(actual_baseline - expected_baseline)
        raise ValueError(
            f"baseline record combinations mismatch; missing={missing}, unexpected={unexpected}"
        )
    summary = {}
    for domain in ("channel", "periodic"):
        summary[domain] = {}
        for genome in SETS:
            vals = [
                float(r["trial_max_speed"])
                for r in rows
                if r["domain"] == domain and r["genome_set"] == genome
            ]
            if vals:
                summary[domain][genome] = {
                    "n": int(len(vals)),
                    "min": float(np.min(vals)),
                    "median": float(np.median(vals)),
                    "p95": float(np.quantile(vals, 0.95)),
                    "max": float(np.max(vals)),
                    "exceedance_rate": float(np.mean(np.asarray(vals) > 0.3)),
                }
    worst = sorted(rows, key=lambda r: float(r["trial_max_speed"]), reverse=True)[:3]
    exceedances = [r for r in rows if float(r["trial_max_speed"]) > 0.3]
    ablations = []
    for row in worst:
        for variant in ("no_wall", "cap_overlap", "low_drag"):
            filename = (
                f"{row['seed']}_{row['domain']}_{int(row['sign']):+d}_"
                f"{row['genome_set']}_{variant}.json"
            )
            path = out / filename
            if not path.exists():
                raise ValueError(f"missing expected ablation record {path}")
            ablation = json.loads(path.read_text())
            expected_identity = {
                "seed": int(row["seed"]),
                "train_seed": int(row["train_seed"]),
                "sign": int(row["sign"]),
                "domain": row["domain"],
                "genome_set": row["genome_set"],
                "variant": variant,
            }
            if any(ablation.get(key) != value for key, value in expected_identity.items()):
                raise ValueError(f"cached ablation identity mismatch in {path}")
            ablations.append(ablation)
    (out / "summary.json").write_text(
        json.dumps(dict(distribution=summary, worst=worst, ablations=ablations), indent=2) + "\n"
    )
    lines = [
        "# Wall speed diagnosis",
        "",
        "Diagnostic only; not preregistered. The stopped study and its results remain unchanged.",
        "Distribution p95 uses NumPy's default linear quantile method (type 7).",
        "The 0.3 speed guard is disabled only in this diagnostic to record peaks. States after a "
        "first exceedance are outside the validated low-Mach regime; peaks above 0.3 and ablation "
        "peaks are indicative only, not valid physics.",
        "No policy or alignment scores are reported.",
        "",
        "## Per-domain and genome-set distribution",
        "",
        "| Domain | Genome set | n | min | median | p95 | max | >0.30 rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for domain, groups in summary.items():
        for genome, v in groups.items():
            lines.append(
                "| {} | {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.1%} |".format(
                    str(domain),
                    str(genome),
                    int(v["n"]),
                    float(v["min"]),
                    float(v["median"]),
                    float(v["p95"]),
                    float(v["max"]),
                    float(v["exceedance_rate"]),
                )
            )
    lines += [
        "",
        "## Worst baseline trials",
        "",
        "| Seed | Domain | Sign | Genome set | Peak speed |",
        "|---:|---|---:|---|---:|",
    ]
    for row in worst:
        lines.append(
            "| {} | {} | {:+d} | {} | {:.6f} |".format(
                int(row["seed"]),
                str(row["domain"]),
                int(row["sign"]),
                str(row["genome_set"]),
                float(row["trial_max_speed"]),
            )
        )
    if exceedances:
        first_steps = [
            int(next(x for x in r["per_substep"] if float(x["max_speed"]) > 0.3)["substep"])
            for r in exceedances
        ]
        peaks = [max(r["per_substep"], key=lambda x: float(x["max_speed"])) for r in exceedances]
        locations = [int(x["wall_distance"]) for x in peaks if x["wall_distance"] is not None]
        densities = [float(x["density"]) for x in peaks]
        counts = [
            int(x.get("agent_count_at_outer_step_start", x.get("local_agent_count", 0)))
            for x in peaks
        ]
        facts = (
            f"Facts: {len(exceedances)} of {len(rows)} baseline trials exceeded 0.30, "
            "all in channel/E or channel/B. "
            f"First crossings were at substeps {min(first_steps)}–{max(first_steps)}. "
            f"Peak cells were {min(locations)}–{max(locations)} cells from a wall, "
            f"with density {min(densities):.3f}–{max(densities):.3f}. "
            f"The count captured at outer-step start was {min(counts)}–{max(counts)}. "
            "Periodic controls had no exceedances."
        )
    else:
        facts = "Facts: no baseline trials exceeded 0.30 in the selected records."
    lines += [
        "",
        "## Facts and hypotheses",
        "",
        facts,
        "",
        "Nine ablation records cover three variants on each of three selected worst cases (n=3).",
        "`cap_overlap` is misleading: it caps each cell's force-vector magnitude at 0.02; "
        "it does not cap agent overlap or occupancy.",
        "`no_wall` uses periodic boundaries and initializes uniform flow, confounding the boundary "
        "and initial flow. `low_drag` changes drag from 2.0 to 0.5.",
        "These selected-case interventions are exploratory; they neither isolate a mechanism nor "
        "estimate general effects.",
        "",
        "Hypotheses: force deposition, drag feedback, or boundary flow may contribute. "
        "The ablations do not test overlap or establish a mechanism.",
        "",
        "## Ablations",
        "",
        "| Seed | Domain | Sign | Genome set | Variant | Peak speed |",
        "|---:|---|---:|---|---|---:|",
    ]
    for row in ablations:
        lines.append(
            "| {} | {} | {:+d} | {} | {} | {:.6f} |".format(
                int(row["seed"]),
                str(row["domain"]),
                int(row["sign"]),
                str(row["genome_set"]),
                str(row["variant"]),
                float(row["trial_max_speed"]),
            )
        )
    lines += [
        "",
        "These post hoc diagnostics do not alter the preregistration or stopped study.",
        "Follow-up mechanism tests require a separate preregistered study.",
        "",
    ]
    report = out / "wall_speed_diagnosis.md"
    report.write_text("\n".join(lines))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--archive",
        type=Path,
        default=Path("/home/vorte/code/hybrid-alife-archive/lbm_independent_target_3e799cc.tar.gz"),
    )
    p.add_argument("--out", type=Path, default=ROOT / "outputs/wall_speed")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--skip-ablations", action="store_true")
    a = p.parse_args()
    if a.workers != 2:
        p.error("exactly two workers required")
    if any(s not in SEEDS for s in a.seeds):
        p.error("seeds must be in 31100..31163")
    if a.report_only:
        print(generate_report(a.out, a.seeds))
        return
    with tempfile.TemporaryDirectory(prefix="wallspeed-genomes-") as td:
        genomes_dir = extract(a.archive, Path(td))
        expected = {
            line.split("  ")[1]: line.split("  ")[0]
            for line in (ROOT / "docs/results/embodied_law_lbm_independent_target/SHA256SUMS")
            .read_text()
            .splitlines()
            if "genomes/train_" in line
        }
        for ts in range(10000, 10064):
            f = genomes_dir / f"train_{ts}.pkl"
            if expected.get(f"outputs/lbm_independent_target/genomes/train_{ts}.pkl") != sha(f):
                raise ValueError(f"genome hash mismatch {ts}")
        a.out.mkdir(parents=True, exist_ok=True)
        jobs = [
            (
                s,
                sg,
                d,
                g,
                str(genomes_dir / f"train_{10000 + s - 31100}.pkl"),
                str(a.out),
                "baseline",
            )
            for s in a.seeds
            for d in ("channel", "periodic")
            for sg in SIGNS
            for g in SETS
        ]
        with mp.get_context("spawn").Pool(2) as pool:
            list(pool.imap_unordered(run_trial, jobs))
        if not a.skip_ablations:
            rows = load_rows(a.out, a.seeds)
            worst = sorted(rows, key=lambda r: float(r["trial_max_speed"]), reverse=True)[:3]
            ablations = [
                (
                    r["seed"],
                    r["sign"],
                    r["domain"],
                    r["genome_set"],
                    str(genomes_dir / f"train_{r['train_seed']}.pkl"),
                    str(a.out),
                    v,
                )
                for r in worst
                for v in ("no_wall", "cap_overlap", "low_drag")
            ]
            with mp.get_context("spawn").Pool(2) as pool:
                list(pool.imap_unordered(run_trial, ablations))
    print(generate_report(a.out, a.seeds))


if __name__ == "__main__":
    main()
