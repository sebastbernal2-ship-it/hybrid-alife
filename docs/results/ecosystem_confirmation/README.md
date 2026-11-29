# Ecosystem confirmation — FAIL

**Verdict: FAIL.** The preregistered primary gate passed for 8/10 training seeds, below the required 9/10. Seed 6 went extinct; seed 14 missed the steering margin. The seed bootstrap lower bounds were positive, but do not override the count gate: food energy per founder **33.9202** (required >0) and steering cosine **0.2328** (required >0). Extinction remains a failure in the denominator. The secondary results and positive mean effects do not rescue the primary gate.

## Primary result

Margins are evolved minus food-blind evolved, averaging eight common-garden worlds within each block; the reported margin is the worse block. Seed 6 has no evaluable margins because its training population went extinct.

| Train seed | Food energy margin | Steering margin | Pass |
| ---: | ---: | ---: | :--- |
| 5 | 76.362 | 0.523 | Yes |
| 6 | — | — | No — extinct |
| 7 | 56.076 | 0.428 | Yes |
| 8 | 66.605 | 0.486 | Yes |
| 9 | 72.186 | 0.455 | Yes |
| 10 | 43.547 | 0.311 | Yes |
| 11 | 33.207 | 0.207 | Yes |
| 12 | 69.357 | 0.465 | Yes |
| 13 | 57.798 | 0.443 | Yes |
| 14 | 21.082 | 0.112 | No — steering below 0.15 |

The primary count is **8/10**. Bootstrap: 10,000 resamples of the ten-seed vector, NumPy RNG seed 20261129, with extinct seed 6 represented as zero margin: lower 95% percentile bounds **33.9202** (food energy) and **0.2328** (steering). This independently reproduces `analysis.json`.

## Secondary and descriptive results

Evolved mean food energy per founder was strictly higher in each block than founders, depth-matched mutation-only, and founder brains in evolved bodies. Each comparison passed for **9/9 non-extinct seeds**; extinct seed 6 is excluded as preregistered. This does not upgrade the failed primary gate.

Means below pool the eight worlds in each of the two blocks for each non-extinct seed (n=9 seeds; descriptive only). Absolute intake is food energy per founder.

| Cohort | Intake / founder | Survival fraction | Steps in hazard | Steering toward food |
| --- | ---: | ---: | ---: | ---: |
| Evolved | 111.127 | 0.868 | 0.0363 | 0.4261 |
| Evolved, food blind | 55.329 | 0.532 | 0.0386 | 0.0431 |
| Evolved, all blind | 52.906 | 0.443 | 0.0350 | 0.0628 |
| Founders | 21.873 | 0.166 | 0.0373 | -0.0073 |
| Depth-matched mutation only | 22.663 | 0.152 | 0.0354 | -0.0031 |
| Founder brains in evolved bodies | 35.186 | 0.289 | 0.0357 | -0.0050 |

## Protocol checks and deviations

- Configuration SHA-256 is `3fe865b19304f2ef66fe6ac3b2ebcf58858d631c75e35d1f002a0bcb6f7f2105`, matching the frozen preregistration.
- For every evaluable seed, both garden files identify the correct `train_seed`, 300 evaluation steps, cohort size 100, and their respective world IDs 2000–2007 and 3000–3007. Every cohort uses the same block world-ID list. Seed 6’s two files mark extinction and skipped evaluation.
- The garden files store common world IDs, not initialized world state snapshots; shared initialization is supported by the evaluator’s use of those IDs, but cannot be bytewise checked from these outputs alone.
- All ten training seeds ran concurrently in one batch. Therefore the preregistered “stop after two seed failures” rule could not trigger early. Seed 6 stopped at step 11,903 on extinction; the other nine ran 80,000 steps. The campaign took about 17 minutes.
- The project records this run at commit `062b506`.

## Seed 6 extinction record

The training summary and [training log](logs/seed_6_train.log) show population still present at step 10,000 (end population 22), then extinct at step 11,903 (end population 0; no founder lineages). Over the final logged interval there were 79 starvation, 36 old-age, 2 hazard, and 0 attack deaths. The training log has no finer-grained event time or single proximate cause; the recorded evidence supports a starvation-dominated population collapse, not a more specific trigger. Both common-garden blocks were skipped.

## Claim boundary

This is a held-out seed confirmation under disclosed post-pilot thresholds for these genomes, training procedure, budgets, and declared garden worlds. The primary evidence fails its preregistered gate. It does not establish that selection never produces food-directed behavior, nor does it support general adaptation, open-ended evolution, cognition, agency, or consciousness.

Compact evidence is included here: raw garden JSONs, per-seed `summary.json`, aggregate `analysis.json`, and the seed 6 training log. Genome pickle files are intentionally omitted.
