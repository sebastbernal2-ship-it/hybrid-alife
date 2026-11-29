from __future__ import annotations

import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_alife.agents.embodied import embodied_observation_dim
from hybrid_alife.experiments.latent_law_embodied import embodied_law_config
from hybrid_alife.experiments.runner import initialize_sim, step_sim
from scripts.analyze_lbm_independent_target import _trial_score, analyze
from scripts.measure_lbm_independent_target import (
    DIAGONALS,
    FLUIDS,
    _rotate,
    _sha256,
    evaluate_trial,
)


def test_rotated_periodic_equilibrium_and_observation_boundary():
    cfg = embodied_law_config(
        91,
        generations=1,
        population=16,
        steps_per_generation=1,
        size=14,
        proprioception=True,
        unit_flow_features=True,
        flow_head=True,
    )
    cfg = replace(cfg, world=replace(cfg.world, **FLUIDS["E"]))
    state = initialize_sim(cfg)
    direction = np.asarray(DIAGONALS[0])
    target = _rotate(direction, -60) * (0.20 * cfg.world.lbm_peak_speed)
    state.lbm = state.lbm.with_uniform_flow(tuple(target))
    state.world.flow = jnp.asarray(state.lbm.flow())
    np.testing.assert_allclose(
        np.asarray(state.world.flow),
        np.broadcast_to(target / cfg.world.lbm_peak_speed, (14, 14, 2)),
        atol=1e-7,
    )
    free = state.lbm.advance(24, np.zeros((14, 14, 2)))
    np.testing.assert_allclose(free.velocity(), np.broadcast_to(target, (14, 14, 2)), atol=1e-6)
    captured = []
    state, _ = step_sim(
        state,
        cfg,
        16,
        allow_reproduction=False,
        observation_capture=lambda obs: captured.append(np.asarray(obs).copy()),
    )
    assert len(captured) == 1 and np.isfinite(captured[0]).all()
    # Evaluator fields are separate local variables and never enter the policy observation.
    assert captured[0].shape == (16, embodied_observation_dim(cfg.embodied, cfg.world))
    assert FLUIDS["E"]["lbm_law_relax_steps"] == 20.0


def test_independent_reference_and_controls_have_expected_cosines():
    v = np.asarray(DIAGONALS[0])
    assert np.dot(v, _rotate(v, -60)) == pytest.approx(0.5, abs=1e-12)
    assert np.dot(v, _rotate(v, 60)) == pytest.approx(0.5, abs=1e-12)
    assert np.dot(-v, _rotate(v, 60)) < 0
    result = evaluate_trial(19990, v, 60, "B", None, "oracle")
    assert result["score"] >= 0.999


def test_genome_hash_is_stable_and_sensitive():
    a = {"w": np.zeros((2, 2), dtype=np.float32)}
    assert _sha256(a) == _sha256(a)
    b = {"w": np.ones((2, 2), dtype=np.float32)}
    assert _sha256(a) != _sha256(b)


def test_analysis_rejects_incomplete_run(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "git_sha": "abc",
                "smoke": False,
                "dirty_tree": False,
                "train_seeds": list(range(10000, 10064)),
                "eval_seeds": list(range(20000, 20064)),
            }
        )
    )
    with pytest.raises(ValueError, match="incomplete run"):
        analyze(tmp_path, list(range(20000, 20064)))


def test_analysis_refuses_smoke_gate_verdict(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"smoke": True}))
    with pytest.raises(ValueError, match="smoke"):
        analyze(tmp_path, list(range(20000, 20064)))


def test_trial_score_must_match_step_score_mean(tmp_path):
    row = {"step_scores": [0.25] * 12, "score": 0.5, "max_lattice_speed": 0.2}
    with pytest.raises(ValueError, match="invalid scores"):
        _trial_score(row, tmp_path / "trial.json")
    row["score"] = 0.25 + 5e-7
    _, score = _trial_score(row, tmp_path / "trial.json")
    assert score == pytest.approx(0.2500005)
