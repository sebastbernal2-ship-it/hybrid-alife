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
    result = analyze([(_garden(seed, 2000), _garden(seed, 3000)) for seed in range(5, 15)])
    assert result["primary_pass"]
    assert result["passing_seeds"] == 10
    assert all(
        result["secondary_pass_by_seed"][name] == [True] * 10
        for name in result["secondary_pass_by_seed"]
    )


def test_confirmation_uses_worse_block_and_bootstrap_lower_bound():
    a, b = _garden(5, 2000), _garden(5, 3000)
    b["cohorts"]["evolved"]["food_energy_per_founder"] = [10.0] * 8
    result = analyze([(a, b)] * 10)
    assert not result["primary_pass"]
    assert result["seeds"][0]["margins"]["food_energy_per_founder"] == 10.0
