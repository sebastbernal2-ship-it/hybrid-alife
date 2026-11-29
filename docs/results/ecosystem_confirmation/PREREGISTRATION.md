# Ecosystem confirmation preregistration

Status: frozen before running confirmation seeds 5–14. Thresholds were chosen
after inspecting pilot seeds 0–4; this is disclosed and limits independence.

## Configuration and worlds

Use `configs/ecosystem.yaml` unchanged (SHA-256: `3fe865b19304f2ef66fe6ac3b2ebcf58858d631c75e35d1f002a0bcb6f7f2105`). Train seeds
5 through 14 for 80,000 steps. Evaluate cohort size 100 for 300 steps in paired
common gardens with world IDs 2000–2007 and 3000–3007. A training seed is the
unit of analysis; worlds are paired subsamples, not independent units. Frozen
genomes are resampled with replacement only when a cohort contains fewer than
100 genomes. Extinction is a failure. Do not replace seeds or change thresholds.

## Primary gate

For each seed, in each block, calculate the mean across its eight worlds of
intact evolved minus the same evolved genomes with food inputs cut. For each
metric retain the worse (minimum) block difference. A seed passes only if both
food energy per founder has margin at least 20 and steering cosine
(`steering_toward_food`) has margin at least 0.15. The gate requires at least
9 of 10 seeds to pass and a seed bootstrap 95% percentile lower bound above
zero for each metric. Bootstrap uses 10,000 resamples with replacement and
NumPy RNG seed 20261129. A failed seed is not dropped from the denominator.
Stop the campaign after two seed failures because the gate is unreachable.

## Secondary and descriptive outcomes

For each non-extinct seed and each of founders, depth-matched mutation-only,
and founder brains in evolved bodies, evolved intake passes that comparison
only when its mean food energy per founder is strictly greater in **each** of
the two world blocks. Report per-seed results. Describe survival fraction,
toxin exposure (`share_of_steps_in_hazard`), and all-external-senses-cut
(`evolved_all_blind`) without inferential thresholds.

## Validity and claim boundary

Invalidate the confirmation if food inputs leak into the food-blind cohort or
if cohorts within a block do not share identical world IDs and initialized
worlds. The result concerns these genomes, training procedure, budgets, and
the declared garden worlds only. Passing does not establish general
adaptation, open-ended evolution, cognition, agency, or consciousness;
failing does not establish that selection never produces food-directed
behavior. Because thresholds followed pilot inspection, this is a held-out
seed confirmation under disclosed post-pilot thresholds, not a fully
result-blind preregistration.
