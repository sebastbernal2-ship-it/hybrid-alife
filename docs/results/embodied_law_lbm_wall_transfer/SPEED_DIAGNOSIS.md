# Wall speed diagnosis

Diagnostic only; not preregistered. The stopped study and its results remain unchanged. No policy or alignment scores are reported.

The 0.3 speed guard is disabled only in this diagnostic to record peaks; the override is restored before the diagnostic process continues. Any state after the first exceedance is outside the validated low-Mach regime. Peaks above 0.3 and ablation peaks are indicative only, not valid physics. No claim here relies on post-exceedance values as valid physics.

Only the distribution, worst-trial, and ablation tables are generated from cached records; the audit and interpretation text is hand-written. Distribution p95 uses NumPy's default linear quantile method (`np.quantile(values, 0.95)`, Hyndman–Fan type 7).

## Per-domain and genome-set distribution

| Domain | Genome set | n | min | median | p95 | max | >0.30 rate |
|---|---|---:|---:|---:|---:|---:|---:|
| channel | initial | 128 | 0.076104 | 0.110572 | 0.165485 | 0.245182 | 0.0% |
| channel | E-null | 128 | 0.074602 | 0.106119 | 0.168420 | 0.222069 | 0.0% |
| channel | E | 128 | 0.093569 | 0.186047 | 0.285225 | 0.328008 | 3.9% |
| channel | B | 128 | 0.094094 | 0.180403 | 0.261817 | 0.338142 | 1.6% |
| periodic | initial | 128 | 0.072279 | 0.107155 | 0.142804 | 0.170966 | 0.0% |
| periodic | E-null | 128 | 0.066895 | 0.103795 | 0.140089 | 0.174859 | 0.0% |
| periodic | E | 128 | 0.090427 | 0.139647 | 0.210286 | 0.237389 | 0.0% |
| periodic | B | 128 | 0.084452 | 0.134275 | 0.198565 | 0.228927 | 0.0% |

## Worst baseline trials

| Seed | Domain | Sign | Genome set | Peak speed |
|---:|---|---:|---|---:|
| 31108 | channel | -1 | B | 0.338142 |
| 31132 | channel | +1 | E | 0.328008 |
| 31149 | channel | -1 | E | 0.323862 |

## Facts and hypotheses

Raw-output audit: 7 of 1024 baseline trials exceeded 0.30, all in channel/E or channel/B. First crossings were at substeps 3079–3114. At peak cells, wall distance was 4–6 cells and density 0.943–1.014. The reported count (1–3) is the number of live agents mapped to the peak cell using positions captured at the start of the enclosing outer simulation step, not the exact LBM substep; it is only a coarse coincidence measure. The force magnitude is the norm of the pending force field at the peak cell, applied during that advance, not an independently measured force on an agent. Periodic controls had no exceedances.

There are nine ablation records: three variants on each of the three selected worst baseline trials (n=3 selected cases). The `cap_overlap` label is misleading: it caps each cell's applied force-vector magnitude at 0.02; it does not cap agent overlap or occupancy. The `no_wall` variant switches the channel to periodic boundaries and also initializes uniform flow, so boundary handling is confounded with the initial flow condition. `low_drag` changes drag from 2.0 to 0.5. Their peaks were 0.183–0.233 for `no_wall`, 0.202–0.256 for the force cap, and 0.132–0.139 for lower drag. These selected-case interventions are exploratory and do not isolate a mechanism or estimate general effects. Peak densities were near one and the peak cells several cells from a wall; that weakens direct low-density and wall-adjacency explanations only for these measured peaks. Force-deposition and solid-handling defects remain untested.

Hypotheses only: agent force deposition, drag feedback, or boundary-dependent flow may contribute. The ablations do not test overlap itself and cannot establish which mechanism contributes.

## Ablations

| Seed | Domain | Sign | Genome set | Variant | Peak speed |
|---:|---|---:|---|---|---:|
| 31108 | channel | -1 | B | no_wall | 0.228927 |
| 31108 | channel | -1 | B | cap_overlap (per-cell force cap) | 0.221244 |
| 31108 | channel | -1 | B | low_drag | 0.137461 |
| 31132 | channel | +1 | E | no_wall | 0.232912 |
| 31132 | channel | +1 | E | cap_overlap (per-cell force cap) | 0.255886 |
| 31132 | channel | +1 | E | low_drag | 0.138990 |
| 31149 | channel | -1 | E | no_wall | 0.182811 |
| 31149 | channel | -1 | E | cap_overlap (per-cell force cap) | 0.202043 |
| 31149 | channel | -1 | E | low_drag | 0.131595 |

These post hoc diagnostics do not alter the preregistration or the stopped study. Any follow-up mechanism test requires a separate preregistered study.
