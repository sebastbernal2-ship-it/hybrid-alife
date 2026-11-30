"""Experiment runner for hybrid-alife.

Wires the world, embodied branch, Avida branch, evolutionary loop, metrics,
checkpoints, and archives into one coherent generation loop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from rich.console import Console

from hybrid_alife.agents.avida_vm import initialize_avida_population, step_avida_population
from hybrid_alife.agents.embodied import (
    act_embodied,
    apply_embodied_actions,
    apply_reproduction,
    initialize_embodied_population,
    observe_embodied,
)
from hybrid_alife.evolution.archives import MapElitesArchive, NoveltyArchive
from hybrid_alife.evolution.selection import (
    reseed_avida,
    reseed_embodied,
    select_and_mutate_embodied,
)
from hybrid_alife.logging.jsonl import JsonlWriter
from hybrid_alife.metrics.core import collect_full_metrics
from hybrid_alife.metrics.energy_ledger import heat_metrics
from hybrid_alife.metrics.qd import archive_entropy, qd_score
from hybrid_alife.metrics.qd import coverage as qd_coverage
from hybrid_alife.replay.checkpoint import save_checkpoint
from hybrid_alife.types import (
    AvidaConfig,
    EmbodiedConfig,
    EvolutionConfig,
    ExperimentConfig,
    LoggingConfig,
    SimState,
    WorldConfig,
)
from hybrid_alife.world.env import (
    compute_occupancy,
    initialize_world,
    new_live_lbm,
    step_world,
)

console = Console()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(
        seed=raw["seed"],
        run_name=raw["run_name"],
        output_dir=raw["output_dir"],
        world=_coerce_dataclass(WorldConfig, raw["world"]),
        embodied=_coerce_dataclass(EmbodiedConfig, raw["embodied"]),
        avida=_coerce_dataclass(AvidaConfig, raw["avida"]),
        evolution=_coerce_dataclass(EvolutionConfig, raw["evolution"]),
        logging=_coerce_dataclass(LoggingConfig, raw["logging"]),
    )


def _coerce_dataclass(cls: type, raw: dict[str, Any]) -> Any:
    field_info = {f.name: f for f in fields(cls)}
    kwargs = {}
    for name, fld in field_info.items():
        if name in raw:
            kwargs[name] = raw[name]
        elif (
            fld.default is not fld.default_factory
            and fld.default is not getattr(fld, "MISSING", None)
        ):  # type: ignore[attr-defined]
            # leave to default
            pass
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Sim init & step
# ---------------------------------------------------------------------------


def initialize_sim(cfg: ExperimentConfig) -> SimState:
    key = jax.random.PRNGKey(cfg.seed)
    k_world, k_embodied, k_avida, k_next = jax.random.split(key, 4)
    world = initialize_world(cfg.world, k_world)
    embodied = (
        initialize_embodied_population(cfg.embodied, cfg.world, k_embodied)
        if cfg.embodied.enabled
        else None
    )
    avida = initialize_avida_population(cfg.avida, k_avida) if cfg.avida.enabled else None
    lbm = None
    if cfg.world.flow_solver == "lbm_live":
        lbm = new_live_lbm(cfg.world)
        world.flow = jnp.asarray(lbm.flow())
    return SimState(
        generation=0,
        step=0,
        rng=k_next,
        world=world,
        embodied=embodied,
        avida=avida,
        metrics={},
        lbm=lbm,
    )


def agent_force_field(
    state: SimState, cfg: ExperimentConfig, old_positions, alive=None
) -> np.ndarray:
    """Per-cell force density the agents exert on the live fluid, [H, W, 2] (world frame).

    ``alive`` optionally overrides the alive mask (e.g. to isolate one agent); forces are
    additive over agents, so the per-agent fields sum to the full field.
    """
    from hybrid_alife.physics.lbm import agent_dipole_forces, agent_reaction_forces

    world_cfg, emb = cfg.world, state.embodied
    h, w = world_cfg.height, world_cfg.width
    old = np.asarray(old_positions, dtype=np.float64)
    delta = np.asarray(emb.positions, dtype=np.float64) - old
    if world_cfg.lbm_box == "straight_channel":
        delta[:, 0] -= np.round(delta[:, 0])
    elif world_cfg.toroidal:
        delta -= np.round(delta)
    # Remove passive advection (flow_movement_scale * local flow) so only the agent's own
    # swimming slips relative to the fluid.
    ry = np.clip(np.floor(old[:, 0] * h).astype(int), 0, h - 1)
    cx = np.clip(np.floor(old[:, 1] * w).astype(int), 0, w - 1)
    local_flow = np.asarray(state.world.flow)[ry, cx]
    swim = delta - cfg.embodied.flow_movement_scale * local_flow
    cells_per_lbm_step = swim * np.array([h, w]) / world_cfg.lbm_substeps
    radii = (
        np.clip(np.asarray(emb.genomes["body_radius"]), 0.6, 1.8)
        if cfg.embodied.body_morphology and "body_radius" in emb.genomes
        else np.ones(old.shape[0])
    )
    args = (
        np.asarray(emb.positions, dtype=np.float64), cells_per_lbm_step, radii,
        np.asarray(emb.alive if alive is None else alive), state.lbm.mask.T,
        world_cfg.lbm_agent_drag,
    )
    if world_cfg.lbm_agent_coupling == "dipole":
        return agent_dipole_forces(
            *args, world_cfg.lbm_dipole_length,
            (True, False) if world_cfg.lbm_box == "straight_channel" else world_cfg.toroidal,
            world_cfg.lbm_solid_force
        )
    if world_cfg.lbm_agent_coupling == "monopole":
        return agent_reaction_forces(*args, world_cfg.lbm_solid_force)
    raise ValueError(f"unknown lbm_agent_coupling={world_cfg.lbm_agent_coupling!r}")


def _couple_agents_to_fluid(state: SimState, cfg: ExperimentConfig, old_positions) -> None:
    """Queue the agents' Stokes-drag reaction on the live fluid for the next world step."""
    state.lbm = state.lbm.with_pending_force(agent_force_field(state, cfg, old_positions))


def step_sim(
    state: SimState,
    cfg: ExperimentConfig,
    lineage_counter: int,
    *,
    allow_reproduction: bool = True,
    observation_capture: Callable[[jax.Array], None] | None = None,
) -> tuple[SimState, int]:
    """Advance one step.

    ``allow_reproduction=False`` evaluates a frozen policy without genome
    mutation, selection, or replacement births.
    """
    state.rng, k_obs, k_ctrl, k_act, k_repro, k_avida = jax.random.split(state.rng, 6)
    state = step_world(state, cfg.world)

    if state.embodied is not None and cfg.embodied.enabled:
        alive_before = int(state.embodied.alive.sum())
        obs = observe_embodied(state.embodied, state.world, cfg.embodied, cfg.world, k_obs)
        if observation_capture is not None:
            observation_capture(obs)
        actions, embodied = act_embodied(state.embodied, obs, cfg.embodied, k_ctrl)
        old_positions = embodied.positions
        embodied, new_world, repro_gate = apply_embodied_actions(
            embodied, actions, state.world, cfg.embodied, cfg.world, k_act
        )
        state.world = new_world
        if cfg.world.flow_solver == "lbm_live" and cfg.world.lbm_agent_drag > 0.0:
            _couple_agents_to_fluid(state, cfg, old_positions)
        if allow_reproduction:
            # Reproduction mutates child genomes, so frozen-policy evaluation
            # deliberately skips this branch.
            embodied, births = apply_reproduction(
                embodied, repro_gate, cfg.embodied, lineage_counter, k_repro
            )
            lineage_counter += embodied.alive.shape[0]
            alive_after = int(embodied.alive.sum())
            # Deaths = agents that died from energy/hazards during this step.
            # Births raise alive_after, so: deaths = (alive_before + births) - alive_after.
            deaths = max(0, alive_before + int(births) - alive_after)
            state.embodied_births_this_gen += int(births)
            state.embodied_deaths_this_gen += int(deaths)
        state.embodied = embodied
        # Update occupancy on world from new positions for crowd metrics
        state.world.occupancy = compute_occupancy(
            embodied.positions, embodied.alive, cfg.world.height, cfg.world.width
        )

    if state.avida is not None and cfg.avida.enabled:
        # Map each digital organism onto a world cell. When embodied agents
        # exist we wrap their positions around (so each Avida slot picks up
        # an embodied agent's local metabolite/concentration values, which
        # is what couples the two branches). Otherwise fall back to a
        # deterministic embedding so env IO and tasks are still well-defined.
        n_av = state.avida.alive.shape[0]
        if state.embodied is not None and state.embodied.positions.shape[0] > 0:
            n_em = state.embodied.positions.shape[0]
            wrap_idx = jnp.arange(n_av) % n_em
            avida_positions = state.embodied.positions[wrap_idx]
        else:
            grid = jnp.linspace(0.05, 0.95, n_av)
            avida_positions = jnp.stack([grid, grid[::-1]], axis=-1)
        state.avida, lineage_counter = step_avida_population(
            state.avida, state.world, cfg.avida, lineage_counter, k_avida, avida_positions
        )

    state.step += 1
    return state, lineage_counter


def _validate_array(name: str, value: Any, shape: tuple[int, ...] | None = None) -> None:
    array = np.asarray(value)
    if shape is not None and array.shape != shape:
        raise RuntimeError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.isfinite(array).all():
        raise RuntimeError(f"{name} contains non-finite values")


def validate_runtime_invariants(state: SimState, cfg: ExperimentConfig) -> None:
    """Fail fast when a run produces invalid state or breaks its shape contract."""
    if state.generation < 0 or state.step < 0:
        raise RuntimeError("generation and step must be non-negative")
    if int(np.asarray(state.world.time)) != state.step:
        raise RuntimeError(f"world.time {int(np.asarray(state.world.time))} != step {state.step}")

    h, w = cfg.world.height, cfg.world.width
    world_shapes = {
        "world.terrain": (h, w, 4),
        "world.resources": (h, w, cfg.world.resource_channels),
        "world.hazards": (h, w, cfg.world.hazard_channels),
        "world.flow": (h, w, 2),
        "world.curvature": (h, w, 1),
        "world.shear": (h, w, 2),
        "world.shear_grad": (h, w, 2),
        "world.enrichment": (h, w, 1),
        "world.lift": (h, w, 2),
        "world.concentration": (h, w, cfg.world.concentration_channels),
        "world.metabolites": (h, w, cfg.world.metabolite_channels),
        "world.occupancy": (h, w),
    }
    for name, shape in world_shapes.items():
        _validate_array(name, getattr(state.world, name.removeprefix("world.")), shape)
    _validate_array("world.time", state.world.time)

    if state.embodied is not None and cfg.embodied.enabled:
        n = cfg.embodied.population_size
        _validate_array("embodied.positions", state.embodied.positions, (n, 2))
        _validate_array("embodied.energy", state.embodied.energy, (n,))
        _validate_array("embodied.alive", state.embodied.alive, (n,))
        positions = np.asarray(state.embodied.positions)
        if (positions < 0).any() or (positions >= 1).any():
            raise RuntimeError("embodied.positions must stay in [0, 1)")
        for name, value in state.embodied.genomes.items():
            _validate_array(f"embodied.genomes.{name}", value)
            if np.asarray(value).shape[0] != n:
                raise RuntimeError(f"embodied.genomes.{name} has the wrong population size")

    if state.avida is not None and cfg.avida.enabled:
        n = cfg.avida.population_size
        _validate_array("avida.genomes", state.avida.genomes, (n, cfg.avida.max_genome_length))
        _validate_array("avida.genome_lengths", state.avida.genome_lengths, (n,))
        _validate_array("avida.alive", state.avida.alive, (n,))
        _validate_array("avida.merit", state.avida.merit, (n,))


# ---------------------------------------------------------------------------
# Full experiment loop
# ---------------------------------------------------------------------------


def run_experiment(cfg: ExperimentConfig) -> SimState:
    output_dir = Path(cfg.output_dir) / cfg.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    raw_config = _serialize_config(cfg)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(raw_config), encoding="utf-8")

    state = initialize_sim(cfg)
    lineage_counter = (
        (cfg.embodied.population_size if cfg.embodied.enabled else 0)
        + (cfg.avida.population_size if cfg.avida.enabled else 0)
    )

    novelty = NoveltyArchive(capacity=cfg.evolution.novelty_archive_size, k=cfg.evolution.novelty_k)
    map_elites = MapElitesArchive(bins=cfg.evolution.map_elites_bins)

    console.print(f"[bold]Starting run[/bold] {cfg.run_name} -> {output_dir}")

    with JsonlWriter(metrics_path) as writer:
        for generation in range(cfg.evolution.generations):
            state.generation = generation

            for _ in range(cfg.evolution.steps_per_generation):
                state, lineage_counter = step_sim(state, cfg, lineage_counter)
                if state.step % cfg.logging.metrics_every == 0:
                    metrics = collect_full_metrics(state)
                    metrics["embodied_births_per_generation"] = int(
                        state.embodied_births_this_gen
                    )
                    metrics["embodied_deaths_per_generation"] = int(
                        state.embodied_deaths_this_gen
                    )
                    metrics.update(heat_metrics(state))
                    state.metrics = metrics
                    writer.write(metrics)

            validate_runtime_invariants(state, cfg)

            # Snapshot per-generation birth/death counts before reseeding/selection.
            state.metrics = {
                **(state.metrics or {}),
                "embodied_births_per_generation": int(state.embodied_births_this_gen),
                "embodied_deaths_per_generation": int(state.embodied_deaths_this_gen),
            }

            # End-of-generation: archives, selection, reseeding
            if state.embodied is not None:
                bd = np.asarray(state.embodied.behavior_descriptor)
                alive_np = np.asarray(state.embodied.alive)
                alive_bd = bd[alive_np]
                # Use energy as fitness proxy
                fitness_np = np.asarray(state.embodied.energy)
                novelty.add_batch(alive_bd)
                if cfg.evolution.map_elites_enabled:
                    map_elites.update(alive_bd, fitness_np[alive_np])

                # Selection: tournament + mutation revives dead
                state.rng, k_sel = jax.random.split(state.rng)
                import jax.numpy as jnp

                fitness = jnp.asarray(fitness_np)
                state.embodied = select_and_mutate_embodied(
                    state.embodied, fitness, cfg.embodied, cfg.evolution, k_sel
                )
                # Extinction reseeding
                state.rng, k_re = jax.random.split(state.rng)
                if cfg.evolution.reseed_on_extinction:
                    state.embodied = reseed_embodied(
                        state.embodied, fitness, cfg.embodied, cfg.world, k_re
                    )

            if state.avida is not None and cfg.evolution.reseed_on_extinction:
                state.rng, k_av_re = jax.random.split(state.rng)
                state.avida = reseed_avida(
                    state.avida, fraction=0.1, key=k_av_re, energy=cfg.avida.energy_initial
                )

            # Per-generation QD summary (logged even when map_elites disabled
            # so downstream tooling always sees the keys).
            gen_record = {
                "kind": "generation",
                "generation": generation,
                "step": state.step,
                "novelty_archive_size": int(novelty.descriptors.shape[0]),
                "map_elites_coverage": qd_coverage(map_elites),
                "qd_score": qd_score(map_elites),
                "archive_entropy": archive_entropy(map_elites),
            }
            writer.write(gen_record)

            if (generation + 1) % cfg.logging.checkpoint_every_generations == 0:
                save_checkpoint(
                    output_dir / f"checkpoint_gen{generation:05d}.pkl", state, raw_config
                )

            console.print(
                {
                    "generation": generation,
                    "step": state.step,
                    "novelty_archive_size": int(novelty.descriptors.shape[0]),
                    "map_elites_coverage": gen_record["map_elites_coverage"],
                    "qd_score": gen_record["qd_score"],
                    "archive_entropy": gen_record["archive_entropy"],
                    **state.metrics,
                }
            )

            # Reset per-generation counters for the next generation.
            state.embodied_births_this_gen = 0
            state.embodied_deaths_this_gen = 0

    validate_runtime_invariants(state, cfg)

    # Final checkpoint and final archives
    save_checkpoint(output_dir / "checkpoint_final.pkl", state, raw_config)
    np.savez(
        output_dir / "novelty_archive.npz",
        descriptors=novelty.descriptors,
    )
    np.savez(
        output_dir / "map_elites.npz",
        fitness=map_elites.grid_fitness,
        filled=map_elites.grid_filled,
        descriptor=map_elites.grid_descriptor,
    )
    return state


def _serialize_config(cfg: ExperimentConfig) -> dict[str, Any]:
    return {
        "seed": cfg.seed,
        "run_name": cfg.run_name,
        "output_dir": cfg.output_dir,
        "world": {f.name: getattr(cfg.world, f.name) for f in fields(WorldConfig)},
        "embodied": {f.name: getattr(cfg.embodied, f.name) for f in fields(EmbodiedConfig)},
        "avida": {f.name: getattr(cfg.avida, f.name) for f in fields(AvidaConfig)},
        "evolution": {f.name: getattr(cfg.evolution, f.name) for f in fields(EvolutionConfig)},
        "logging": {f.name: getattr(cfg.logging, f.name) for f in fields(LoggingConfig)},
    }
