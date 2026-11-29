# Independent rotated-target LBM evaluation

Status: **primary passes; secondary 1 fails; no confirmatory claim beyond the primary**.

At run commit `3e799cc6aee3e64f8df891fadae2d0875576ed46`, 64 paired training/evaluation seeds completed. Raw trials were independently regrouped and averaged over the two rotations per held-out direction.

| Gate (paired seed unit) | Mean | One-sided 97.5% lower | Upper | Threshold | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Primary: E-trained minus max(initial, E-null), worst direction | 0.333957 | 0.290611 | 0.377302 | lower > 0.20 | Pass |
| Secondary 1: E-trained absolute worst-direction score in E | 0.450550 | 0.413185 | 0.487915 | lower > 0.50 | Fail; unresolved against threshold (upper < .50 is false) |
| Secondary 2: E-trained minus B-trained worst-direction score in E | 0.001826 | -0.035558 | 0.039210 | lower > -0.08 | Numerically passes, descriptive only; fixed sequence stopped at secondary 1 |

Per-seed primary / secondary-1 / secondary-2 threshold counts are **48/64, 28/64, 45/64**. Secondary 2 cannot be claimed: preregistration says “Only after primary pass, test in fixed order” and names secondary 1 before secondary 2. Its later threshold is not an independent confirmatory claim after secondary 1 fails.

## Descriptive checks

Mean score by genome set × fluid (64 seeds × 4 diagonals × 2 rotations per cell):

| Genome set | B | E | F |
| --- | ---: | ---: | ---: |
| Initial | -0.000852 | 0.026794 | -0.000048 |
| B | 0.570485 | 0.524335 | 0.563836 |
| E | 0.569826 | 0.539772 | 0.562085 |
| F | 0.578731 | 0.530667 | 0.574261 |
| E-null | -0.007088 | 0.026227 | -0.007823 |

| Control | n | Min–max / mean |
| --- | ---: | ---: |
| Oracle | 256 | 1.000 / 1.000 |
| Fixed | 256 | -0.500 / -0.500 |
| Anchor | 256 | 0.500 / 0.500 |

Maximum observed lattice speed across genome trials: **0.289612** (E-trained × E); all are below the 0.30 guard. Per-cell maxima and full cross-evaluation data are in `analysis.json`.

## Integrity and deviations

The manifest records all 64 exact pairs (train 10000–10063 matched in order with eval 20000–20063), disjoint streams, clean tree, non-smoke run, and the stated commit. All 64 seed records are complete and their embedded per-arm genome hashes agree with run log records. Controls were run only in B as preregistered. The pre-confirmation smoke’s controls-only-in-B deviation is therefore **none**; this follows the preregistration, which explicitly restricted scripted controls to B.

Allowed claim: the primary gate supports an improvement in worst-direction independent-target score for the E-trained set over the stronger of initial and E-null, under this small periodic uniform-flow evaluation. The absolute E score gate fails and is unresolved; fixed-sequence secondary 2 is descriptive. This does not establish causal understanding, spatially varying-flow transfer, or improved survival. Limitations include eight held-out directions, short 12-step trials, observable local physical flow, a shared cosine objective/flow-head architecture, and the combination of tracking and survival in the score.

## Reproduction

No training or seed rerun is needed for the archived result. From the repository root:

```bash
python scripts/analyze_lbm_independent_target.py --data outputs/lbm_independent_target
```

Independent raw-trial evidence is preserved here: `analysis.json`, `per_seed.csv`, `manifest.json`, and `SHA256SUMS` (hashes of raw run files). The independent calculation uses the paired t statistic with df=63 and t(0.975)=1.99834054.
