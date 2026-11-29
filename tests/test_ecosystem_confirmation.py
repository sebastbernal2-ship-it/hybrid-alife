from scripts.analyze_ecosystem_confirmation import analyze


def _garden(seed, block, shift=0.0):
    worlds = list(range(block, block + 8))
    values = {
        "food_energy_per_founder": [30.0 + shift] * 8,
        "steering_toward_food": [0.3 + shift / 100] * 8,
    }
    cohorts = {
        name: {metric: ([0.0] * 8 if name != "evolved" else val) for metric, val in values.items()}
        for name in (
            "evolved",
            "evolved_food_blind",
            "founders",
            "mutated_only",
            "founder_brains_evolved_bodies",
        )
    }
    return {"train_seed": seed, "eval_world_seeds": worlds, "cohorts": cohorts}


def test_confirmation_gate_passes_synthetic_paired_data():
    result = analyze([(seed, _garden(seed, 2000), _garden(seed, 3000)) for seed in range(5, 15)])
    assert result["primary_pass"]
    assert result["passing_seeds"] == 10
    assert all(
        result["secondary_pass_by_seed"][name] == [True] * 10
        for name in result["secondary_pass_by_seed"]
    )


def test_confirmation_uses_worse_block_and_bootstrap_lower_bound():
    a, b = _garden(5, 2000), _garden(5, 3000)
    b["cohorts"]["evolved"]["food_energy_per_founder"] = [10.0] * 8
    result = analyze([(5, a, b)] * 10)
    assert not result["primary_pass"]
    assert result["seeds"][0]["margins"]["food_energy_per_founder"] == 10.0


def test_confirmation_rejects_mismatched_train_seed_for_either_garden():
    first, second = _garden(5, 2000), _garden(5, 3000)
    second["train_seed"] = 6
    try:
        analyze([(5, first, second)])
    except ValueError as exc:
        assert "train_seed" in str(exc)
    else:
        raise AssertionError("mismatched garden train_seed was accepted")


def test_confirmation_checks_train_seed_for_extinct_gardens():
    first, second = _garden(5, 2000), _garden(5, 3000)
    first["status"] = "extinct"
    second["train_seed"] = 6
    try:
        analyze([(5, first, second)])
    except ValueError as exc:
        assert "train_seed" in str(exc)
    else:
        raise AssertionError("extinct garden with mismatched train_seed was accepted")


def test_confirmation_rejects_non_extinct_world_id_mismatch():
    first, second = _garden(5, 2000), _garden(5, 3000)
    first["eval_world_seeds"][0] = -1
    try:
        analyze([(5, first, second)])
    except ValueError as exc:
        assert "world IDs" in str(exc)
    else:
        raise AssertionError("garden world ID mismatch was accepted")


def test_confirmation_rejects_short_missing_and_non_finite_metrics():
    for invalid_value in ([1.0] * 7, None, [1.0] * 7 + [float("nan")]):
        first, second = _garden(5, 2000), _garden(5, 3000)
        if invalid_value is None:
            del first["cohorts"]["evolved"]["steering_toward_food"]
        else:
            first["cohorts"]["evolved"]["steering_toward_food"] = invalid_value
        try:
            analyze([(5, first, second, "garden-file.json", "second.json")])
        except ValueError as exc:
            message = str(exc)
            assert "garden-file.json" in message
            assert "steering_toward_food" in message
        else:
            raise AssertionError("invalid cohort metric was accepted")
