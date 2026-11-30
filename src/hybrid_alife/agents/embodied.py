"""Embodied recurrent neural agents.

Each agent has a flat-parameter GRU-style controller stored per-agent so that
mutation acts directly on the genome tensors. The architecture is intentionally
simple to keep mutation closed-form, but the controller has gated recurrence
(`use_memory=False` ablation forces it into an MLP).

Observation layout:
  patch  : (2r+1)^2 * patch_channels
  sense  : 9 sixth-sense channels (1 + 2 + 1 + 2 + 2 + 3 -- see sensing.sixth_sense_dim)
  probe  : 2 local flow channels when active probing is enabled
  prop   : 6 + message_size proprioception channels (pos, energy, age, alive, hidden-norm, message)

Action layout (continuous):
  0..1: dx, dy in [-1, 1]
  2:    eat gate
  3:    attack gate
  4:    reproduce gate
  5:    terraform-resource gate
  6:    terraform-hazard gate
  7:    emit-message gate
  8:    active-probe gate when probe_enabled
  8..:  message vector (message_size) when probing is disabled
  9..:  message vector (message_size) when probing is enabled
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hybrid_alife.agents.controller import (
    decode_actions,
    init_controller_params,
    linear_forward,
)
from hybrid_alife.agents.controller import (
    forward as controller_forward,
)
from hybrid_alife.metrics.energy_ledger import book, new_ledger
from hybrid_alife.physics.spheroid_drag import drag_factors
from hybrid_alife.types import (
    EmbodiedConfig,
    EmbodiedPopulationState,
    PRNGKey,
    WorldConfig,
    WorldState,
)
from hybrid_alife.world.compact_senses import COMPACT_SENSE_DIM, compact_observation
from hybrid_alife.world.env import (
    gather_patch,
    hazard_damage,
    positions_to_grid,
    scatter_add_to_grid,
)
from hybrid_alife.world.sensing import sample_sixth_sense, sixth_sense_dim

PATCH_CHANNELS_DEFAULT = (
    4  # terrain
    + 3  # resources (worldcfg default)
    + 2  # hazards
    + 2  # flow
    + 1  # curvature
    + 2  # shear
    + 2  # shear_grad
    + 1  # enrichment
    + 2  # lift
    + 2  # concentration
    + 2  # metabolites
)


def patch_channels(world_cfg: WorldConfig) -> int:
    return (
        4
        + world_cfg.resource_channels
        + world_cfg.hazard_channels
        + 2  # flow
        + 1  # curvature
        + 2  # shear
        + 2  # shear_grad
        + 1  # enrichment
        + 2  # lift
        + world_cfg.concentration_channels
        + world_cfg.metabolite_channels
    )


def embodied_observation_dim(embodied_cfg: EmbodiedConfig, world_cfg: WorldConfig) -> int:
    if embodied_cfg.compact_senses:
        return COMPACT_SENSE_DIM
    patch_side = 2 * embodied_cfg.obs_radius + 1
    patch_size = patch_side * patch_side * patch_channels(world_cfg)
    sense = sixth_sense_dim(world_cfg)
    probe = 2 if embodied_cfg.probe_enabled else 0
    proprio = 6 + embodied_cfg.message_size
    if embodied_cfg.proprioception:
        proprio += 4  # previous velocity (2) + previous thrust (2)
    if embodied_cfg.unit_flow_features:
        proprio += 2  # unit flow estimate
    if embodied_cfg.raw_flow_features:
        proprio += 2  # raw flow estimate
    if embodied_cfg.food_gradient_features:
        proprio += 2  # local food gradient
    return patch_size + sense + probe + proprio


def embodied_action_dim(cfg: EmbodiedConfig) -> int:
    return 8 + int(cfg.probe_enabled) + cfg.message_size


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def _validate_chemical_signaling(cfg: EmbodiedConfig, world_cfg: WorldConfig) -> None:
    """Reject configs where the chemical signal would be silently useless or invalid."""
    if cfg.signal_content and not cfg.chemical_signaling:
        raise ValueError("signal_content needs chemical_signaling=True")
    if not cfg.chemical_signaling:
        return
    if cfg.signal_content:
        if cfg.message_size < world_cfg.concentration_channels - 1:
            raise ValueError("signal_content needs message_size >= concentration_channels - 1")
    if cfg.signal_deposit < 0.0:
        raise ValueError("signal_deposit must be >= 0")
    if not cfg.use_comms:
        raise ValueError("chemical_signaling needs use_comms=True (no emission otherwise)")
    if cfg.blind or "concentration" in _hidden_field_groups(cfg):
        raise ValueError(
            "chemical_signaling needs the concentration field to be observable "
            "(not blind, 'concentration' not in hidden_field_groups)"
        )


def initialize_embodied_population(
    cfg: EmbodiedConfig, world_cfg: WorldConfig, key: PRNGKey
) -> EmbodiedPopulationState:
    """Initialize positions, energies, recurrent state, messages, and genome params."""
    _validate_chemical_signaling(cfg, world_cfg)
    k_pos, k_genome = jax.random.split(key)
    n = cfg.population_size
    positions = jax.random.uniform(k_pos, (n, 2), minval=0.0, maxval=1.0)
    if world_cfg.lbm_box == "straight_channel":
        positions = positions.at[:, 1].set(jnp.clip(
            positions[:, 1], 1.0 / world_cfg.width,
            (world_cfg.width - 1.0) / world_cfg.width - 1e-6))
    frac = float(getattr(cfg, "initial_alive_fraction", 1.0))
    n_alive = max(1, int(round(frac * n)))
    alive = jnp.arange(n) < n_alive
    energy = jnp.where(alive, cfg.initial_energy, 0.0).astype(jnp.float32)
    age = jnp.zeros((n,), dtype=jnp.int32)
    hidden = jnp.zeros((n, cfg.hidden_size), dtype=jnp.float32)
    messages = jnp.zeros((n, cfg.message_size), dtype=jnp.float32)
    genomes = initialize_embodied_genomes(cfg, world_cfg, k_genome)
    lineage_id = jnp.arange(n, dtype=jnp.int32)
    parent_id = -jnp.ones((n,), dtype=jnp.int32)
    lineage_depth = jnp.zeros((n,), dtype=jnp.int32)
    action_dim = embodied_action_dim(cfg)
    last_action = jnp.zeros((n, action_dim), dtype=jnp.float32)
    action_history = jnp.zeros((n, cfg.action_history_len), dtype=jnp.int32)
    previous_velocity = (
        jnp.zeros((n, 2), dtype=jnp.float32) if cfg.proprioception else None
    )
    previous_thrust = (
        jnp.zeros((n, 2), dtype=jnp.float32) if cfg.proprioception else None
    )
    # Spread initial descriptors across [0,1]^2 so MAP-Elites bins get
    # populated before the EMA running mean has time to differentiate
    # agents. The EMA in apply_embodied_actions will then drag each
    # agent toward its realised (speed, eat) signature.
    k_pos, k_bd = jax.random.split(k_pos)
    behavior_descriptor = jax.random.uniform(
        k_bd, (n, 2), minval=0.05, maxval=0.95, dtype=jnp.float32
    )
    return EmbodiedPopulationState(
        positions=positions,
        energy=energy,
        age=age,
        alive=alive,
        hidden=hidden,
        messages=messages,
        genomes=genomes,
        lineage_id=lineage_id,
        parent_id=parent_id,
        lineage_depth=lineage_depth,
        last_action=last_action,
        action_history=action_history,
        behavior_descriptor=behavior_descriptor,
        probe_result=(
            jnp.zeros((n, 2), dtype=jnp.float32) if cfg.probe_enabled else None
        ),
        previous_velocity=previous_velocity,
        previous_thrust=previous_thrust,
        ledger=new_ledger(energy) if cfg.energy_ledger else None,
    )


def _body_genes(cfg: EmbodiedConfig, key: PRNGKey) -> dict[str, jax.Array]:
    if not cfg.body_morphology:
        return {}
    k_radius, k_aspect = jax.random.split(key)
    n = cfg.population_size
    radius = jnp.clip(1.0 + 0.25 * jax.random.normal(k_radius, (n,)), 0.6, 1.8)
    aspect = jnp.clip(1.0 + 0.2 * jax.random.normal(k_aspect, (n,)), 0.7, 1.4)
    return {"body_radius": radius, "body_aspect": aspect}


def initialize_embodied_genomes(
    cfg: EmbodiedConfig, world_cfg: WorldConfig, key: PRNGKey
) -> dict[str, jax.Array]:
    body = _body_genes(cfg, key)
    if cfg.flow_head:
        k_w, _ = jax.random.split(key)
        return {
            "w_flow": 0.1
            * jax.random.normal(k_w, (cfg.population_size, 2, 2)),
            "b_flow": jnp.zeros((cfg.population_size, 2)),
            **body,
        }
    if cfg.linear_policy:
        k_w, _ = jax.random.split(key)
        obs_dim = embodied_observation_dim(cfg, world_cfg)
        action_dim = embodied_action_dim(cfg)
        return {
            "w_linear": 0.1
            * jax.random.normal(k_w, (cfg.population_size, obs_dim, action_dim)),
            "b_linear": jnp.zeros((cfg.population_size, action_dim)),
            **body,
        }
    controller = init_controller_params(
        n=cfg.population_size,
        obs_dim=embodied_observation_dim(cfg, world_cfg),
        action_dim=embodied_action_dim(cfg),
        hidden=cfg.hidden_size,
        key=key,
    )
    if cfg.controller_init_scale != 1.0:
        controller = {k: v * cfg.controller_init_scale for k, v in controller.items()}
    return {**controller, **body}


# ---------------------------------------------------------------------------
# Observation & controller
# ---------------------------------------------------------------------------


_FIELD_GROUP_NAMES = (
    "terrain",
    "resources",
    "hazards",
    "flow",
    "curvature",
    "shear",
    "shear_grad",
    "enrichment",
    "lift",
    "concentration",
    "metabolites",
)


def _hidden_field_groups(cfg: EmbodiedConfig) -> frozenset[str]:
    hidden = frozenset(cfg.hidden_field_groups)
    unknown = hidden.difference((*_FIELD_GROUP_NAMES, "all"))
    if unknown:
        raise ValueError(f"unknown hidden field groups: {sorted(unknown)}")
    return frozenset(_FIELD_GROUP_NAMES if "all" in hidden else hidden)


def build_world_field(
    world: WorldState,
    world_cfg: WorldConfig,
    hidden_field_groups: tuple[str, ...] = (),
    *,
    shuffle_flow_observation: bool = False,
) -> jax.Array:
    """Build the fixed-width patch and zero selected fields without changing dynamics."""
    hidden = frozenset(hidden_field_groups)
    parts = []
    for name in _FIELD_GROUP_NAMES:
        value = getattr(world, name)
        if name == "flow" and shuffle_flow_observation:
            value = jnp.roll(
                value,
                shift=(world_cfg.height // 2, world_cfg.width // 2),
                axis=(0, 1),
            )
        parts.append(jnp.zeros_like(value) if name in hidden or "all" in hidden else value)
    return jnp.concatenate(parts, axis=-1)


def _food_gradient(
    world: WorldState, positions: jax.Array, h: int, w: int, channel: bool = False
) -> jax.Array:
    resources = world.resources[..., 0]
    grid = positions_to_grid(positions, h, w)
    y, x = grid[:, 0], grid[:, 1]
    right_x = jnp.minimum(x + 1, w - 1) if channel else (x + 1) % w
    left_x = jnp.maximum(x - 1, 0) if channel else (x - 1) % w
    right = resources[y, right_x]
    left = resources[y, left_x]
    down = resources[(y + 1) % h, x]
    up = resources[(y - 1) % h, x]
    grad = jnp.stack([right - left, down - up], axis=-1)
    return grad / jnp.maximum(jnp.linalg.norm(grad, axis=-1, keepdims=True), 1e-8)


def observe_embodied(
    pop: EmbodiedPopulationState,
    world: WorldState,
    embodied_cfg: EmbodiedConfig,
    world_cfg: WorldConfig,
    key: PRNGKey,
) -> jax.Array:
    """Build observation tensor [N, obs_dim]."""
    if embodied_cfg.compact_senses:
        return compact_observation(pop, world, embodied_cfg, world_cfg)
    h, w = world_cfg.height, world_cfg.width
    hidden = _hidden_field_groups(embodied_cfg)
    field = build_world_field(
        world,
        world_cfg,
        tuple(hidden),
        shuffle_flow_observation=embodied_cfg.shuffle_flow_observation,
    )
    if embodied_cfg.blind:
        n = pop.positions.shape[0]
        side = 2 * embodied_cfg.obs_radius + 1
        patch_flat = jnp.zeros((n, side * side * patch_channels(world_cfg)), dtype=jnp.float32)
        sense = jnp.zeros((n, sixth_sense_dim(world_cfg)), dtype=jnp.float32)
    else:
        patch_flat = gather_patch(
            field, pop.positions, embodied_cfg.obs_radius, h, w, world_cfg.toroidal,
            world_cfg.lbm_box == "straight_channel"
        )
        sense = sample_sixth_sense(
            world,
            pop.positions,
            pop.alive,
            pop.messages,
            world_cfg,
            embodied_cfg,
            key,
        )

    probe = (
        pop.probe_result
        if embodied_cfg.probe_enabled and pop.probe_result is not None
        else jnp.zeros((pop.positions.shape[0], 2), dtype=jnp.float32)
    )
    proprio_parts = [
        pop.positions,
        pop.energy[:, None],
        pop.age[:, None].astype(jnp.float32),
        pop.alive[:, None].astype(jnp.float32),
        jnp.linalg.norm(pop.hidden, axis=-1, keepdims=True),
        pop.messages if embodied_cfg.use_comms else jnp.zeros_like(pop.messages),
    ]
    if embodied_cfg.proprioception:
        proprio_parts.append(
            jnp.zeros_like(pop.positions)
            if pop.previous_velocity is None
            else pop.previous_velocity
        )
        proprio_parts.append(
            jnp.zeros_like(pop.positions)
            if pop.previous_thrust is None
            else pop.previous_thrust
        )
    if embodied_cfg.unit_flow_features:
        velocity = (
            jnp.zeros_like(pop.positions)
            if pop.previous_velocity is None
            else pop.previous_velocity
        )
        thrust = (
            jnp.zeros_like(pop.positions)
            if pop.previous_thrust is None
            else pop.previous_thrust
        )
        delta = velocity - thrust
        proprio_parts.append(
            delta / jnp.maximum(jnp.linalg.norm(delta, axis=-1, keepdims=True), 1e-8)
        )
    if embodied_cfg.raw_flow_features:
        velocity = (
            jnp.zeros_like(pop.positions)
            if pop.previous_velocity is None
            else pop.previous_velocity
        )
        thrust = (
            jnp.zeros_like(pop.positions)
            if pop.previous_thrust is None
            else pop.previous_thrust
        )
        proprio_parts.append(velocity - thrust)
    if embodied_cfg.food_gradient_features:
        proprio_parts.append(
            _food_gradient(world, pop.positions, h, w, world_cfg.lbm_box == "straight_channel")
        )
    proprio = jnp.concatenate(proprio_parts, axis=-1)
    parts = [patch_flat, sense]
    if embodied_cfg.probe_enabled:
        parts.append(probe)
    parts.append(proprio)
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)


def act_embodied(
    pop: EmbodiedPopulationState,
    obs: jax.Array,
    cfg: EmbodiedConfig,
    key: PRNGKey | None = None,
) -> tuple[jax.Array, EmbodiedPopulationState]:
    """Run controller forward + decode actions.

    Backwards compatible: ``key`` is optional. When ``cfg.stochastic_actions``
    is true a key is required for the Bernoulli sample; otherwise the decode
    is deterministic and the key is unused.
    """
    if cfg.flow_head:
        if cfg.food_gradient_features:
            unit_flow = obs[:, -4:-2]
            food = obs[:, -2:]
        else:
            unit_flow = obs[:, -2:]
            food = None
        raw_move = (
            jnp.einsum("nf,nfa->na", unit_flow, pop.genomes["w_flow"])
            + pop.genomes["b_flow"]
        )
        if food is not None and cfg.food_gradient_gain > 0.0:
            raw_move = raw_move + cfg.food_gradient_gain * food
        raw = jnp.zeros(
            (obs.shape[0], embodied_action_dim(cfg)), dtype=obs.dtype
        ).at[:, 0:2].set(raw_move)
        if cfg.flow_head_eat_gate > 0.0:
            gate = min(max(float(cfg.flow_head_eat_gate), 1e-4), 1.0 - 1e-4)
            eat_logit = jnp.log(gate / (1.0 - gate))
            raw = raw.at[:, 2].set(eat_logit).at[:, 3:8].set(-8.0)
        new_hidden = pop.hidden
    elif cfg.linear_policy:
        raw = linear_forward(pop.genomes, obs)
        new_hidden = pop.hidden
    else:
        raw, new_hidden = controller_forward(
            pop.genomes, obs, pop.hidden, cfg.use_memory
        )
    sample_key = key if key is not None else jax.random.PRNGKey(0)
    actions = decode_actions(raw, cfg, sample_key)
    pop.hidden = new_hidden
    return actions, pop


# ---------------------------------------------------------------------------
# Mutation & reproduction
# ---------------------------------------------------------------------------


def mutate_embodied_genomes(
    genomes: dict[str, jax.Array], cfg: EmbodiedConfig, key: PRNGKey
) -> dict[str, jax.Array]:
    """Elementwise Gaussian perturbation under Bernoulli mask, per-individual."""
    keys = jax.random.split(key, len(genomes))
    out: dict[str, jax.Array] = {}
    for subkey, (name, value) in zip(keys, genomes.items(), strict=True):
        k_mask, k_noise = jax.random.split(subkey)
        mask = jax.random.bernoulli(k_mask, cfg.genome_mutation_prob, value.shape)
        noise = cfg.genome_mutation_std * jax.random.normal(k_noise, value.shape)
        out[name] = value + mask * noise
    return out


# ---------------------------------------------------------------------------
# World-coupled action application
# ---------------------------------------------------------------------------


def apply_embodied_actions(
    pop: EmbodiedPopulationState,
    actions: jax.Array,
    world: WorldState,
    embodied_cfg: EmbodiedConfig,
    world_cfg: WorldConfig,
    key: PRNGKey,
) -> tuple[EmbodiedPopulationState, WorldState, jax.Array]:
    """Apply actions to update positions, energy, lifecycle, world resources, messages.

    Returns (new pop, new world, per-agent action-index for entropy tracking).
    """
    h, w = world_cfg.height, world_cfg.width
    alive_f = pop.alive.astype(jnp.float32)

    # Body size trades eating capacity against metabolic cost when enabled.
    if embodied_cfg.body_morphology:
        body_radius = jnp.clip(
            pop.genomes.get("body_radius", jnp.ones_like(pop.energy)), 0.6, 1.8
        )
        body_factor = 0.5 + 0.5 * body_radius
    else:
        body_radius = jnp.ones_like(pop.energy)
        body_factor = jnp.ones_like(pop.energy)

    move = actions[..., 0:2] * embodied_cfg.move_scale  # default: 5% of world per step
    flow_grid = positions_to_grid(pop.positions, h, w)
    local_flow = world.flow[flow_grid[:, 0], flow_grid[:, 1]]
    probe = (
        actions[..., 8]
        if embodied_cfg.probe_enabled
        else jnp.zeros_like(actions[..., 0])
    )
    probe_result = (
        probe[:, None] * local_flow * embodied_cfg.probe_signal_scale
        if embodied_cfg.probe_enabled
        else None
    )
    body_axis = pop.body_axis
    axial_sq = None  # (drag along - drag across) * (swim speed along the body axis)^2
    if embodied_cfg.stokes_mechanics:
        thrust = move
        move = move / body_radius[:, None]  # Stokes drag: swim speed = thrust / radius
    if embodied_cfg.aspect_drag:
        aspect = jnp.clip(
            pop.genomes.get("body_aspect", jnp.ones_like(pop.energy)), 0.7, 1.4
        )
        along, across = drag_factors(aspect)
        norm = jnp.linalg.norm(thrust, axis=-1, keepdims=True)
        direction = jnp.where(norm > 0.0, thrust / jnp.where(norm > 0.0, norm, 1.0), 0.0)
        if body_axis is None:
            body_axis = jnp.zeros_like(thrust)
        # The body keeps the axis set by its previous thrust; a body without one yet
        # (zero vector) starts aligned with the current thrust.
        has_axis = jnp.linalg.norm(body_axis, axis=-1, keepdims=True) > 0.0
        axis = jnp.where(has_axis, body_axis, direction)
        # v = F_across / (r * across) + F_along / (r * along). Written as the isotropic
        # response plus a correction so that aspect 1 reduces exactly to the radius law.
        iso = move / across[:, None]
        thrust_along = jnp.sum(move * axis, axis=-1, keepdims=True)
        move = iso + (thrust_along * (1.0 / along - 1.0 / across)[:, None]) * axis
        axial_sq = (along - across) * jnp.sum(move * axis, axis=-1) ** 2
        # Then the body turns to follow its thrust (kept when it does not thrust).
        body_axis = jnp.where((norm > 0.0) & pop.alive[:, None], direction, body_axis)
    commanded_move = move
    swim_speed = jnp.linalg.norm(move, axis=-1)
    move = move + embodied_cfg.flow_movement_scale * local_flow
    eat = actions[..., 2]
    attack = actions[..., 3]
    repro = actions[..., 4]
    terra_r = actions[..., 5]
    terra_h = actions[..., 6]
    emit = actions[..., 7]
    msg_start = 8 + int(embodied_cfg.probe_enabled)
    msg_vec = actions[..., msg_start:]

    # Move with toroidal wrap
    new_pos = pop.positions + move * alive_f[:, None]
    if world_cfg.lbm_box == "straight_channel":
        new_pos = new_pos.at[:, 0].set(jnp.mod(new_pos[:, 0], 1.0))
        new_pos = new_pos.at[:, 1].set(jnp.clip(new_pos[:, 1], 1.0 / w, (w - 1.0) / w - 1e-6))
    elif world_cfg.toroidal:
        new_pos = jnp.mod(new_pos, 1.0)
    else:
        new_pos = jnp.clip(new_pos, 0.0, 0.999)

    # Eat: drain resources at cell
    eat_rate = 0.2 * eat * alive_f * body_radius
    grid = positions_to_grid(new_pos, h, w)
    cell_resources = world.resources[grid[:, 0], grid[:, 1]]  # [N, C]
    take_per_channel = cell_resources * eat_rate[:, None]
    thermo = embodied_cfg.thermo_efficiency
    if thermo > 0.0:
        # Conservative eating: agents sharing a cell split what is there instead of
        # each drawing the full amount, so removed mass equals consumed mass. A negative
        # eat gate would otherwise add matter, so it is clamped to zero here.
        take_per_channel = jnp.maximum(take_per_channel, 0.0)
        demand = jnp.zeros_like(world.resources).at[grid[:, 0], grid[:, 1]].add(take_per_channel)
        scale = jnp.minimum(1.0, world.resources / jnp.maximum(demand, 1e-12))
        take_per_channel = take_per_channel * scale[grid[:, 0], grid[:, 1]]
    new_resources = world.resources.at[grid[:, 0], grid[:, 1]].add(-take_per_channel)
    new_resources = jnp.clip(new_resources, 0.0, 1.0)
    eaten_mass = jnp.sum(take_per_channel, axis=-1)
    energy_gained = eaten_mass * 5.0 * (thermo if thermo > 0.0 else 1.0)  # scaling
    intake = energy_gained
    predation_loss = jnp.zeros_like(energy_gained)
    flow_alignment = jnp.maximum(
        jnp.sum(actions[..., 0:2] * local_flow, axis=-1), 0.0
    )
    energy_gained = energy_gained + embodied_cfg.flow_alignment_reward * flow_alignment
    # Displacement reward: the organism's own commanded displacement along the
    # unit law. The free advection term is excluded because it is identical for
    # every organism and would only inflate energy without changing selection.
    unit_flow = local_flow / jnp.maximum(
        jnp.linalg.norm(local_flow, axis=-1, keepdims=True), 1e-8
    )
    displacement = jnp.sum(commanded_move * unit_flow, axis=-1)
    energy_gained = energy_gained + embodied_cfg.displacement_reward * displacement
    external_work = (
        embodied_cfg.flow_alignment_reward * flow_alignment
        + embodied_cfg.displacement_reward * displacement
    )

    # Hazard damage (always applies, gated by attack to "fight"=halve damage)
    haz = hazard_damage(world.hazards, new_pos, pop.alive, h, w)
    damage = haz * (1.0 - 0.5 * attack)

    # Terraform: deposit positive concentration if terra_r, negative if terra_h
    deposit = jnp.zeros((alive_f.shape[0], world.concentration.shape[-1])).at[:, 0].set(
        (terra_r - terra_h) * 0.5 * alive_f
    )
    new_conc = scatter_add_to_grid(world.concentration, new_pos, deposit, pop.alive, h, w)

    # Metabolite deposit proportional to energy expenditure. The deposit
    # scale gates the strength of the embodied -> digital coupling.
    metab_scalar = embodied_cfg.metabolite_deposit_scale * (0.01 + 0.05 * eat) * alive_f
    if thermo > 0.0:
        # Matter closure: the unassimilated fraction of eaten mass becomes waste.
        metab_scalar = (1.0 - thermo) * eaten_mass
    metab = jnp.broadcast_to(
        metab_scalar[:, None], (metab_scalar.shape[0], world_cfg.metabolite_channels)
    )
    if thermo > 0.0:  # one channel only, so mass is not duplicated across channels
        metab = metab * (jnp.arange(world_cfg.metabolite_channels) == 0)[None, :]
    new_metab = scatter_add_to_grid(world.metabolites, new_pos, metab, pop.alive, h, w)

    # Hazard accumulation from attacks (attack deposits hazard locally)
    hazard_scalar = embodied_cfg.hazard_deposit_scale * 0.02 * attack * alive_f
    hazard_dep = jnp.broadcast_to(
        hazard_scalar[:, None], (hazard_scalar.shape[0], world_cfg.hazard_channels)
    )
    new_hazards = scatter_add_to_grid(world.hazards, new_pos, hazard_dep, pop.alive, h, w)
    new_hazards = jnp.clip(new_hazards, 0.0, 1.0)

    # Emit messages (hard-gated by threshold so cheap noise can't keep the
    # channel saturated). The previous behavior is recovered with threshold=0.
    emit_hard = (emit > embodied_cfg.message_gate_threshold).astype(jnp.float32)
    new_msg = pop.messages * 0.5 + emit_hard[:, None] * msg_vec * alive_f[:, None]
    if not embodied_cfg.use_comms:
        new_msg = jnp.zeros_like(new_msg)
    elif embodied_cfg.chemical_signaling:
        pulse = embodied_cfg.signal_deposit * emit_hard * alive_f
        signal = jnp.zeros_like(deposit)
        if embodied_cfg.signal_content:
            n_signal = signal.shape[-1] - 1
            signal = signal.at[:, 1:].set(pulse[:, None] * msg_vec[:, :n_signal])
        else:
            signal = signal.at[:, 1].set(pulse)
        new_conc = scatter_add_to_grid(new_conc, new_pos, signal, pop.alive, h, w)

    # Predation: an attacking organism drains the nearest neighbour inside the
    # predation radius. The transfer is a fraction of the prey's energy.
    if embodied_cfg.predation_rate > 0.0:
        n = pop.alive.shape[0]
        diff = new_pos[:, None, :] - new_pos[None, :, :]
        if world_cfg.toroidal:
            diff = diff - jnp.round(diff)
        dist = jnp.linalg.norm(diff, axis=-1)
        eye = jnp.eye(n, dtype=bool)
        valid = pop.alive[:, None] & pop.alive[None, :] & ~eye
        dist = jnp.where(valid, dist, jnp.inf)
        nearest = jnp.argmin(dist, axis=1)
        in_range = dist[jnp.arange(n), nearest] < embodied_cfg.predation_radius
        attackers = (attack > 0.5) & in_range & pop.alive
        prey = nearest
        transfer = (
            embodied_cfg.predation_rate
            * pop.energy[prey]
            * attackers.astype(jnp.float32)
        )
        transfer_in = embodied_cfg.predation_efficiency * transfer
        predation_loss = transfer - transfer_in
        transfer_out = jnp.zeros((n,), dtype=jnp.float32).at[prey].add(
            jnp.where(attackers, transfer, 0.0)
        )
        energy_gained = energy_gained + transfer_in - transfer_out
        pop.last_attack = attackers
        pop.last_attack_target = prey

    if embodied_cfg.escape_gain > 0.0:
        n = pop.alive.shape[0]
        diff = new_pos[:, None, :] - new_pos[None, :, :]
        if world_cfg.toroidal:
            diff = diff - jnp.round(diff)
        dist = jnp.linalg.norm(diff, axis=-1)
        eye = jnp.eye(n, dtype=bool)
        valid = pop.alive[:, None] & pop.alive[None, :] & ~eye
        dist = jnp.where(valid, dist, jnp.inf)
        nearest = jnp.argmin(dist, axis=1)
        close = dist[jnp.arange(n), nearest] < embodied_cfg.escape_radius
        away = diff[jnp.arange(n), nearest] / jnp.maximum(
            dist[jnp.arange(n), nearest, None], 1e-8
        )
        new_pos = new_pos + (
            embodied_cfg.escape_gain
            * away
            * close[:, None]
            * alive_f[:, None]
        )
        if world_cfg.toroidal:
            new_pos = jnp.mod(new_pos, 1.0)
        else:
            new_pos = jnp.clip(new_pos, 0.0, 0.999)

    # Energy update — explicit per-action cost model. Defaults reproduce the
    # historical scaling for movement/repro and add small overheads for the
    # other gates so behavior diversity has a tangible price.
    if embodied_cfg.stokes_mechanics:
        # Dissipated swimming power = drag * speed^2, relative to the legacy cost at
        # radius 1 and the 0.05 maximum step (so legacy-scale configs stay comparable).
        drag_speed_sq = swim_speed**2
        if embodied_cfg.aspect_drag:  # force . velocity for the anisotropic drag
            drag_speed_sq = across * drag_speed_sq + axial_sq
        move_cost = embodied_cfg.cost_move_scale * body_radius * drag_speed_sq / 0.05
    else:
        move_cost = (
            jnp.linalg.norm(move, axis=-1)
            * embodied_cfg.cost_move_scale
            * body_factor
        )
    action_cost = (
        embodied_cfg.cost_eat * eat
        + embodied_cfg.cost_attack * attack
        + embodied_cfg.cost_reproduce * repro
        + embodied_cfg.cost_terraform * (terra_r + terra_h)
        + embodied_cfg.cost_emit * emit_hard
        + (
            embodied_cfg.probe_cost * probe
            if embodied_cfg.probe_enabled
            else 0.0
        )
    )
    basal = embodied_cfg.basal_metabolic_cost * body_factor
    if embodied_cfg.senescence_cost > 0.0:
        basal = basal + embodied_cfg.senescence_cost * jnp.maximum(
            pop.age - embodied_cfg.senescence_age, 0
        )
    new_energy = (
        pop.energy
        + energy_gained
        - damage
        - move_cost
        - basal
        - action_cost
    ) * alive_f + pop.energy * (1.0 - alive_f)
    ledger = pop.ledger
    if embodied_cfg.energy_ledger:
        if ledger is None:  # resumed from a state saved without a ledger
            ledger = new_ledger(pop.energy)
        ledger = book(
            ledger,
            intake=intake * alive_f,
            external_work=external_work * alive_f,
            predation_loss=predation_loss,
            discarded=pop.energy * (1.0 - alive_f),  # empty slots are reset to zero below
            damage=damage * alive_f,
            costs=(move_cost + basal + action_cost) * alive_f,
        )
    if embodied_cfg.max_energy > 0.0:
        if embodied_cfg.energy_ledger:  # empty slots are already counted as discarded
            over = jnp.maximum(new_energy - embodied_cfg.max_energy, 0.0)
            ledger = book(ledger, cap_loss=over * alive_f)
        new_energy = jnp.minimum(new_energy, embodied_cfg.max_energy)

    # Reproduction is handled in apply_reproduction; here we only zero-out
    # parents' energy cost when triggered.

    # Mark dead (energy<=0)
    new_alive = pop.alive & (new_energy > 0.0)
    if embodied_cfg.energy_ledger:
        # Only dying agents can be below zero here: their unpaid losses are not heat.
        ledger = book(ledger, shortfall=jnp.where(pop.alive, jnp.maximum(-new_energy, 0.0), 0.0))
    new_energy = jnp.where(new_alive, new_energy, 0.0)
    pop.ledger = ledger
    new_age = pop.age + new_alive.astype(jnp.int32)

    # Behavior descriptor: running mean of (mean speed, eat rate)
    speed = jnp.linalg.norm(move, axis=-1)
    bd_speed = 0.95 * pop.behavior_descriptor[:, 0] + 0.05 * speed
    bd_eat = 0.95 * pop.behavior_descriptor[:, 1] + 0.05 * eat
    new_bd = jnp.stack([bd_speed, bd_eat], axis=-1)

    # Action index: argmax over gate-like actions (move-x-pos, move-x-neg, move-y-pos, move-y-neg,
    # eat, attack, repro, terra_r, terra_h, emit)
    scores = jnp.stack(
        [
            jnp.maximum(move[:, 0], 0.0),
            jnp.maximum(-move[:, 0], 0.0),
            jnp.maximum(move[:, 1], 0.0),
            jnp.maximum(-move[:, 1], 0.0),
            eat,
            attack,
            repro,
            terra_r,
            terra_h,
            emit,
            probe,
        ],
        axis=-1,
    )
    action_idx = jnp.argmax(scores, axis=-1).astype(jnp.int32)
    new_history = jnp.concatenate(
        [pop.action_history[:, 1:], action_idx[:, None]], axis=-1
    )

    _ = key
    new_world = WorldState(
        terrain=world.terrain,
        resources=new_resources,
        hazards=new_hazards,
        flow=world.flow,
        curvature=world.curvature,
        shear=world.shear,
        shear_grad=world.shear_grad,
        enrichment=world.enrichment,
        lift=world.lift,
        concentration=new_conc,
        metabolites=new_metab,
        occupancy=world.occupancy,
        time=world.time,
    )

    pop.body_axis = body_axis
    if embodied_cfg.compact_senses:
        pop.last_intake = intake * alive_f
    pop.positions = new_pos
    pop.energy = new_energy
    pop.alive = new_alive
    pop.age = new_age
    pop.messages = new_msg
    pop.last_action = actions
    pop.action_history = new_history
    pop.behavior_descriptor = new_bd
    pop.probe_result = probe_result
    if embodied_cfg.proprioception:
        pop.previous_velocity = move * alive_f[:, None]
        pop.previous_thrust = commanded_move * alive_f[:, None]
    return pop, new_world, repro


def apply_reproduction(
    pop: EmbodiedPopulationState,
    repro_gate: jax.Array,
    cfg: EmbodiedConfig,
    next_lineage_start: int,
    key: PRNGKey,
) -> tuple[EmbodiedPopulationState, int]:
    """Asexual reproduction into the first available dead slots.

    A parent reproduces iff alive, energy >= threshold, and repro_gate exceeds
    ``cfg.repro_gate_threshold``. The parent loses reproduction_energy_cost.
    The child inherits mutated genomes. Returns (pop, num_births).
    """
    n = pop.alive.shape[0]
    gate_thresh = float(getattr(cfg, "repro_gate_threshold", 0.5))
    can_reproduce = (
        pop.alive
        & (pop.energy >= cfg.reproduce_energy_threshold)
        & (repro_gate > gate_thresh)
    )

    dead = ~pop.alive  # [N]
    # Match each reproducing parent to a dead slot greedily.
    parent_idx = jnp.where(can_reproduce, jnp.arange(n), n)  # n = sentinel
    parent_order = jnp.argsort(parent_idx)  # parents first, sentinels last
    dead_idx = jnp.where(dead, jnp.arange(n), n)
    dead_order = jnp.argsort(dead_idx)
    num_matches = jnp.minimum(jnp.sum(can_reproduce), jnp.sum(dead))

    match_range = jnp.arange(n)
    use = match_range < num_matches
    # Unused entries normally point at slot 0, so their "keep the old value" writes can
    # undo a real write to slot 0 (a parent then pays nothing). With the ledger on they
    # point at index n instead: JAX drops out-of-bounds writes (reads are clamped and
    # then discarded by `use`).
    unused = n if cfg.energy_ledger else 0
    parents = jnp.where(use, parent_order, unused)
    children = jnp.where(use, dead_order, unused)

    # Mutate parent's genomes per-slot and write into child slots.
    keys = jax.random.split(key, len(pop.genomes))
    new_genomes: dict[str, jax.Array] = {}
    for subkey, (name, value) in zip(keys, pop.genomes.items(), strict=True):
        k_mask, k_noise = jax.random.split(subkey)
        parent_g = value[parents]
        mask = jax.random.bernoulli(k_mask, cfg.genome_mutation_prob, parent_g.shape)
        noise = cfg.genome_mutation_std * jax.random.normal(k_noise, parent_g.shape)
        child_g = parent_g + mask * noise
        # write only into actual children (use_mask)
        if value.ndim == 3:
            use_b = use[:, None, None]
        elif value.ndim == 2:
            use_b = use[:, None]
        else:
            use_b = use
        # we need to update value[children[i]] when use[i]
        updated = value.at[children].set(jnp.where(use_b, child_g, value[children]))
        new_genomes[name] = updated

    # Update child state arrays
    child_positions = pop.positions[parents]
    new_positions = pop.positions.at[children].set(
        jnp.where(use[:, None], child_positions, pop.positions[children])
    )

    parent_energy_after = pop.energy[parents] - cfg.reproduction_energy_cost
    child_energy = cfg.initial_energy * 0.5
    new_energy = pop.energy
    new_energy = new_energy.at[parents].set(
        jnp.where(use, parent_energy_after, new_energy[parents])
    )
    new_energy = new_energy.at[children].set(
        jnp.where(use, child_energy, new_energy[children])
    )

    new_alive = pop.alive.at[children].set(
        jnp.where(use, jnp.ones_like(use), pop.alive[children])
    )
    new_age = pop.age.at[children].set(
        jnp.where(use, jnp.zeros_like(use, dtype=jnp.int32), pop.age[children])
    )
    new_hidden = pop.hidden.at[children].set(
        jnp.where(use[:, None], jnp.zeros_like(pop.hidden[children]), pop.hidden[children])
    )
    new_messages = pop.messages.at[children].set(
        jnp.where(use[:, None], jnp.zeros_like(pop.messages[children]), pop.messages[children])
    )
    new_probe_result = pop.probe_result
    if pop.probe_result is not None:
        new_probe_result = pop.probe_result.at[children].set(
            jnp.where(
                use[:, None],
                jnp.zeros_like(pop.probe_result[children]),
                pop.probe_result[children],
            )
        )
    new_previous_velocity = pop.previous_velocity
    if pop.previous_velocity is not None:
        new_previous_velocity = pop.previous_velocity.at[children].set(
            jnp.where(
                use[:, None],
                jnp.zeros_like(pop.previous_velocity[children]),
                pop.previous_velocity[children],
            )
        )
    new_previous_thrust = pop.previous_thrust
    if pop.previous_thrust is not None:
        new_previous_thrust = pop.previous_thrust.at[children].set(
            jnp.where(
                use[:, None],
                jnp.zeros_like(pop.previous_thrust[children]),
                pop.previous_thrust[children],
            )
        )

    if pop.body_axis is not None:  # newborns have no axis yet
        pop.body_axis = pop.body_axis.at[children].set(
            jnp.where(use[:, None], 0.0, pop.body_axis[children])
        )

    # Lineage
    new_lineage_ids = next_lineage_start + jnp.arange(n, dtype=jnp.int32)
    new_lineage_id = pop.lineage_id.at[children].set(
        jnp.where(use, new_lineage_ids, pop.lineage_id[children])
    )
    new_parent_id = pop.parent_id.at[children].set(
        jnp.where(use, pop.lineage_id[parents], pop.parent_id[children])
    )
    new_lineage_depth = pop.lineage_depth.at[children].set(
        jnp.where(use, pop.lineage_depth[parents] + 1, pop.lineage_depth[children])
    )

    if cfg.energy_ledger:
        ledger = pop.ledger if pop.ledger is not None else new_ledger(pop.energy)
        born = use.astype(jnp.float32)
        pop.ledger = book(
            ledger,
            # A parent that cannot afford the cost goes negative until the next step,
            # which books the unpaid part as shortfall.
            reproduction_cost=born * cfg.reproduction_energy_cost,
            injected=born * child_energy,
            discarded=born * pop.energy[children],  # overwritten empty-slot energy
        )
    pop.genomes = new_genomes
    pop.positions = new_positions
    pop.energy = new_energy
    pop.alive = new_alive
    pop.age = new_age
    pop.hidden = new_hidden
    pop.messages = new_messages
    pop.probe_result = new_probe_result
    pop.previous_velocity = new_previous_velocity
    pop.previous_thrust = new_previous_thrust
    pop.lineage_id = new_lineage_id
    pop.parent_id = new_parent_id
    pop.lineage_depth = new_lineage_depth
    return pop, int(num_matches)
