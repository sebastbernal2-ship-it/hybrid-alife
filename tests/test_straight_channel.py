import jax.numpy as jnp
import numpy as np

from hybrid_alife.physics.lbm import LiveLBM, agent_reaction_forces, channel_body_force
from hybrid_alife.world.compact_senses import _nearest_cell
from hybrid_alife.world.env import (
    _compute_shear,
    _compute_shear_gradient,
    gather_patch,
)


def _channel(sign=1):
    return LiveLBM.channel(
        14, 14, nu=0.1, peak_speed=0.075, warm_steps=3000, force_sign=sign, channel_mode=True
    )


def test_straight_channel_smoke_profile_and_conservation():
    live = _channel()
    assert np.isclose(live.body_force, 4.1666666667e-4)
    assert np.isclose(channel_body_force(14, 0.1, 0.075), 4.1666666667e-4)
    velocity = live.velocity()
    profile = velocity[:, :, 0].mean(axis=0)
    y = np.arange(1, 13) - 0.5
    analytic = live.body_force * y * (12 - y) / (2 * 0.1)
    assert np.max(np.abs(profile[1:13] - analytic)) / 0.075 < 0.02
    assert np.max(np.abs(velocity[:, :, 1])) < 1e-6
    mass0 = live.f.sum()
    advanced = live.advance(120)
    assert abs(advanced.f.sum() - mass0) / mass0 < 1e-8
    drift = np.max(np.abs(advanced.velocity()[:, :, 0].mean(axis=0) - profile)) / 0.075
    assert drift < 1e-5
    assert advanced.max_substep_index >= 0
    second = advanced.advance(120)
    assert second.max_substep_index >= advanced.max_substep_index
    assert second.substep_count == 3240
    assert advanced.max_substep_speed >= np.max(np.linalg.norm(advanced.velocity(), axis=-1))


def test_straight_channel_signed_force_and_periodic_axis_seam():
    plus, minus = _channel(1), _channel(-1)
    assert np.allclose(plus.velocity()[:, :, 0], -minus.velocity()[:, :, 0], atol=1e-10)
    assert np.allclose(plus.velocity()[0], plus.velocity()[-1], atol=1e-10)


def test_channel_observation_patch_clamps_wall_axis_but_wraps_axial_axis():
    field = jnp.arange(14 * 14, dtype=jnp.float32).reshape(14, 14, 1)
    positions = jnp.asarray([[0.5 / 14, 0.5 / 14]])
    patch = np.asarray(gather_patch(field, positions, 1, 14, 14, True, channel=True)).reshape(3, 3)
    assert np.all(patch[:, 0] == field[jnp.asarray([13, 0, 1]), 1, 0])
    assert np.all(patch[:, 1] == field[jnp.asarray([13, 0, 1]), 1, 0])


def test_channel_compact_sensing_wraps_axially_and_clamps_wall_axis_when_not_toroidal():
    field = jnp.zeros((14, 14), dtype=jnp.float32).at[13, 2].set(1.0)
    positions = jnp.asarray([[0.5 / 14, 2.5 / 14]])
    direction, _ = _nearest_cell(field, positions, 2, toroidal=False, channel=True)
    assert float(direction[0, 0]) < 0.0  # food across periodic axial seam
    wall_only = jnp.zeros((14, 14), dtype=jnp.float32).at[0, 2].set(1.0)
    wall_direction, _ = _nearest_cell(wall_only, positions, 2, toroidal=False, channel=True)
    np.testing.assert_array_equal(wall_direction, 0.0)  # wall cells are never candidates


def test_channel_shear_derivatives_are_axially_translation_equivariant():
    # H != W catches accidental use of the wall-normal dimension as the
    # periodic axis. Axis 0 is axial; axis 1 contains the walls.
    h, w = 9, 13
    flow = jnp.arange(h * w * 2, dtype=jnp.float32).reshape(h, w, 2) ** 0.5

    def derived(value):
        shear = _compute_shear(value, channel=True)
        return shear, _compute_shear_gradient(shear, channel=True)

    base = derived(flow)
    shifted = derived(jnp.roll(flow, 3, axis=0))
    for actual, expected in zip(shifted, base, strict=True):
        np.testing.assert_allclose(actual, jnp.roll(expected, 3, axis=0))


def test_near_wall_agent_force_stays_in_fluid_side():
    solid = np.zeros((14, 14), dtype=np.uint8)
    solid[:, 0] = solid[:, -1] = 1
    force = agent_reaction_forces(
        np.asarray([[0.5, 1.0 / 14.0]]), np.asarray([[0.0, 0.05]]),
        np.asarray([1.0]), np.asarray([True]), solid, 1.0,
    )
    assert force[:, 0].sum() == 0.0
    assert force[:, -1].sum() == 0.0
    assert force[:, 1:-1].sum() > 0.0
