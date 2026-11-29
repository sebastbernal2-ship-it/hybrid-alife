# Independent rotated-target LBM evaluation — preregistration

## Question and claim boundary

Do frozen agents trained under the recorded cardinal embodied-law protocol learn to command thrust aligned with an independently imposed, rotated bulk-flow vector in a live periodic LBM fluid? The evaluator uses an external constant vector and scores commanded thrust; this tests independent-target scoring and directional generalization. It does not by itself establish causal understanding, transfer to spatially varying flow, or improved survival.

## Protocol

The recorded cardinal training protocol is unchanged: 8 generations, population 16, 8 steps/generation, size 14, proprioception and unit-flow features, displacement reward 5, no survivor mutation, nonlinear flow head, fitness horizon 6, rank replacement, immigrant fraction .25. Train four sets: B (drag 0), E (monopole drag 2), F (dipole drag 2), and E-null (E physics with permuted fitness ranks). The initial set is the shared pre-training genome set. Avida is off. Evaluation disables reproduction and mutation; trained genomes are frozen and SHA-256 hashed before evaluation.

Use 64 paired inference units: training seeds 10000–10063 and evaluation seeds 20000–20063, with disjoint RNG streams. For each held-out diagonal, run two 12-step trials with imposed flow rotated -60/+60 degrees, starting at that exact uniform equilibrium at speed .20. Evaluate every genome set (initial, B, E, F, E-null) in B, E, and F fluids with matched starts. Record every trial's maximum lattice speed, including the genome-set × fluid × direction combinations. Abort if any substep exceeds the existing .30 low-Mach guard; never alter or bypass that guard. Incomplete runs are inconclusive.

For live-fluid arms, retain `lbm_law_relax_steps=20`, as in the recorded protocol. `LiveLBM.with_uniform_flow` calls `LiveLBM.uniform`, which initializes the populations at the requested equilibrium and retains `relax_steps`; the relaxation does not overwrite the start condition. During `advance`, it applies `(target - mean_velocity) / relax_steps` only when a target exists and relaxation is positive. It therefore remains a mean-flow restoring force during agent coupling, rather than a startup initializer.

Scripted oracle, fixed, and anchor controls test the score calculation only. Their commands and constant reference do not depend on fluid physics, so run these controls in B (drag 0) only. This avoids introducing irrelevant drag-driven solver failures into the scoring controls. Expected scores: oracle ≥ .999, fixed worst-direction ≤ 0, anchor .50 ± 1e-6.

The score is signed cosine of commanded thrust against the constant rotated vector, averaged over 16 slots and 12 steps; dead or idle slots score zero. The evaluator reference, probe id, rotation, and score are not passed to the policy. The policy observes the ordinary world observation, including unit local flow features; therefore the *nominal training direction* is not separately supplied, but the rotated physical flow itself is observable and is the intended cue. The constant target remains evaluator-only. An agent-free periodic fluid initialized at uniform equilibrium stays uniform; this is checked in the tests without adding a second solver.

## Outcomes and gates

Per seed, primary outcome is the minimum across eight held-out directions of `E-trained-in-E score − max(initial-in-E, E-null-in-E score)`, with each direction averaged over the two rotations. Primary pass requires the one-sided 97.5% paired-t lower bound of the 64-seed mean to exceed +.20. Under the planning assumption SD=.20, power is about 84%; at true effect .275, the assumption is not guaranteed and power is lower if observed SD is larger.

Only after primary pass, test in fixed order: (1) one-sided 97.5% lower bound for mean E-trained worst-direction absolute score > .50; (2) lower bound for mean `(E-trained worst − B-trained worst)`, both measured in E, > −.08. All other outcomes are descriptive. A primary or secondary shortfall is evidence against its threshold only if the corresponding one-sided upper bound is below that threshold; otherwise it is unresolved.

## Stop and validity rules

Before confirmation, reproduce committed official B/E/F minimum-delta results for seed 0 within 1e-5. Verify action traces match with score calculation enabled/disabled, controls meet their expected values, and no evaluator-only fields leak into observations. Reject missing, malformed, or nonfinite data. Retry infrastructure interruptions with the same seed/configuration. Do not reduce n. The full-protocol two-seed smoke took 70.10 seconds per train/eval pair with two workers on this machine (including training and evaluation); 64 pairs project to 37.4 minutes at the same throughput. Use a 60-minute wall cap to allow for startup and machine variance. This is below the approximately 10-hour reporting threshold; it does not justify reducing n.

## Limitations

The target is imposed uniform bulk flow in a small periodic box. The objective penalizes following local wakes when they diverge from the constant reference. The shared cosine objective and flow-head architecture may favor the same representation. The horizon is short. Monopole drag 2 is near the solver stability limit, so any guard crossing is a genuine protocol stop. The score combines directional tracking with survival because dead slots score zero.
