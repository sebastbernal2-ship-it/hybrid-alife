import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_lbm_wall_transfer import lower
from scripts.measure_lbm_wall_transfer import (
    _existing_trial,
    _sha256,
    _stream,
    _trial_config,
    _validate_trial,
)


def test_seed_streams_are_paired_by_sign_and_seed():
    assert _stream(31000, 1) == _stream(31000, 1)
    assert _stream(31000, 1) != _stream(31000, -1)
    assert _stream(31000, 1) != _stream(31001, 1)


def test_gate_lower_bound_uses_one_sided_975_percent_t():
    result = lower(np.full(64, 0.3))
    assert result["mean"] == pytest.approx(0.3)
    assert result["lower_one_sided_97_5"] == pytest.approx(0.3)


def test_genome_hash_is_order_independent():
    a = {"z": np.array([1], dtype=np.float32), "a": np.array([2], dtype=np.float32)}
    assert _sha256(a) == _sha256(dict(reversed(list(a.items()))))


def test_analyzer_rejects_smoke_or_dirty_data(tmp_path: Path):
    from scripts.analyze_lbm_wall_transfer import analyze

    (tmp_path / "manifest.json").write_text(json.dumps({"smoke": True, "dirty_tree": False}))
    with pytest.raises(ValueError, match="smoke or dirty-tree"):
        analyze(tmp_path)


def test_resume_trial_requires_complete_finite_matching_provenance(tmp_path: Path):
    row = {
        "seed": 31000, "sign": 1, "domain": "channel", "genome_set": "oracle",
        "control": "oracle", "score": 1.0, "step_scores": [1.0] * 12,
        "max_lattice_speed": 0.1, "substep_max_lattice_speed": 0.1,
        "max_substep_index": 45, "wall_contacts": 0, "survival": [16] * 12,
        "mean_flow": [0.05, 0.0], "profile_speed": 0.05,
        "observation_finite": True, "observation_shape": [16, 14],
        "trial_stream_seed": _stream(31000, 1), "action_trace_sha256": "abc",
        "score_enabled": True, "git_sha": "sha",
        "config": _trial_config("channel", "oracle", 0.05, 1),
        "genome_archive_sha256": "archive-sha",
    }
    _validate_trial(row, seed=31000, domain="channel", sign=1, arm="oracle",
                    git_sha="sha", speed=0.05, smoke=True,
                    genome_archive_sha256="archive-sha", path=tmp_path / "trial.json")
    trial_path = tmp_path / "trial.json"
    trial_path.write_text(json.dumps(row))
    assert _existing_trial(
        trial_path, seed=31000, domain="channel", sign=1, arm="oracle", git_sha="sha",
        speed=0.05, smoke=True, genome_archive_sha256="archive-sha",
    ) == row
    assert _existing_trial(
        tmp_path / "missing.json", seed=31000, domain="channel", sign=1, arm="oracle",
        git_sha="sha", speed=0.05, smoke=True, genome_archive_sha256="archive-sha",
    ) is None
    bad = dict(row, git_sha="other")
    with pytest.raises(ValueError, match="provenance mismatch"):
        _validate_trial(bad, seed=31000, domain="channel", sign=1, arm="oracle",
                        git_sha="sha", speed=0.05, smoke=True,
                        genome_archive_sha256="archive-sha", path=tmp_path / "trial.json")
    bad = dict(row, genome_archive_sha256="other")
    with pytest.raises(ValueError, match="provenance mismatch"):
        _validate_trial(bad, seed=31000, domain="channel", sign=1, arm="oracle",
                        git_sha="sha", speed=0.05, smoke=True,
                        genome_archive_sha256="archive-sha", path=tmp_path / "trial.json")
    bad = dict(row, step_scores=[float("nan")] * 12)
    with pytest.raises(ValueError, match="non-finite"):
        _validate_trial(bad, seed=31000, domain="channel", sign=1, arm="oracle",
                        git_sha="sha", speed=0.05, smoke=True,
                        genome_archive_sha256="archive-sha", path=tmp_path / "trial.json")
    bad = dict(row, max_lattice_speed=0.29, substep_max_lattice_speed=0.31)
    with pytest.raises(ValueError, match="0.30 lattice-speed guard"):
        _validate_trial(bad, seed=31000, domain="channel", sign=1, arm="oracle",
                        git_sha="sha", speed=0.05, smoke=True,
                        genome_archive_sha256="archive-sha", path=tmp_path / "trial.json")
