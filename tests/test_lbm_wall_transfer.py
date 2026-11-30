import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_lbm_wall_transfer import lower
from scripts.measure_lbm_wall_transfer import _sha256, _stream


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
