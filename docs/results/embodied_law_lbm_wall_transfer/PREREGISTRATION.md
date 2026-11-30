# Straight live-channel wall-transfer study

## Question and scope

Does the frozen E-trained population retain commanded-thrust alignment in a straight live LBM channel (14×14, periodic on axis 0, walls on axis 1; viscosity 0.10 and peak speed 0.075)? The two axial signs are tested separately. These are familiar cardinal headings from training, not novel directions. The signed axial unit vector set by the channel forcing is fixed before agents enter. Policies receive ordinary local flow and other standard observations; target, sign label, score and evaluator metadata are not policy inputs. Avida, mutation and reproduction are off.

## Design

Use the archived 64 training pairs, seeds 10000–10063, from `lbm_independent_target_3e799cc.tar.gz`. Before evaluation, verify the archive/source SHA, each genome file SHA against committed SHA256SUMS, genome-array hashes against its manifest/run log, and shared initial-genome hashes. This is zero-shot reuse of the same training replicates with fresh evaluation starts. Evaluation seeds 30000–30063 pair in order. Each sign has a distinct stream, shared across arms and domains.

Compare the channel with a fully periodic E-drag control initialized at the measured agent-free channel mean speed. The channel profile is warmed for 3000 substeps without agents, then cloned. Periodic relaxation remains 20. Both domains use monopole drag 2; inherited flow normalization and 12 world ticks × 10 fluid substeps remain unchanged. Evaluate initial, E-null, E-trained, and B-trained genomes.

Each seed/sign/domain score is signed cosine between commanded thrust and target, averaged over 16 slots and 12 ticks; dead or idle slots score zero. Analyze paired per-seed contrasts using a one-sided 97.5% t interval, df=63, in this fixed order:

1. Lower bound > +0.20 for the minimum over signs of channel E minus the stronger same-sign initial/E-null score.
2. Lower bound > +0.50 for channel E's minimum-over-signs absolute score.
3. Lower bound > −0.08 for the minimum over signs of channel E minus paired periodic E. The −0.08 tolerance is a new choice applying the prior study's tolerance scale to this new contrast.

Thresholds +0.20 and +0.50 are inherited from the prior study. After the first miss, later gates are descriptive only. A reached gate with upper bound below its threshold is a resolved shortfall; otherwise it is unresolved. Analyzer output labels later gates `descriptive_only` and does not emit bare `pass=true`.

## Smoke and stop rules

Smoke uses only evaluation seeds 31000–31001. In each domain: oracle ≥0.999; fixed +axis has worst-sign score ≤−0.999; a 60° anchor scores 0.50±1e−6 on an all-alive fixture. Pure scoring controls may run without drag, as in the prior study. Verify action traces are identical with scoring on/off and verify observation isolation. A blank channel must have profile within 2% of analytic peak, transverse flow <1e−6, relative mass drift <1e−8, and profile drift <1e−5 over 120 substeps. Report contacts, survival and per-sign scores. Smoke scores never set gate thresholds.

Stop on smoke failure, nonfinite values, missing/malformed cells, provenance mismatch, or any per-substep lattice speed >0.30 in either domain (lattice guard corresponds to Mach 0.52). Log the failing trial/substep. Retry infrastructure interruptions with identical inputs. Full run uses two workers, a 60-minute cap, no interim looks, and no reduction in n.

Non-smoke runs require exactly all 64 pairs, write each seed/trial atomically, support safe resume, and record git SHA, dirty flag and hashes. Analyzer rejects smoke, dirty, mixed or incomplete data and checks trial score equals mean(step_scores) within 1e−6.

The full design contains 1,024 trial cells (64 seeds × 2 domains × 2 signs × 4 genome sets), or 12,288 world ticks and 122,880 agent-coupled fluid substeps. Channel initialization adds 1,536,000 agent-free warm-up substeps, plus the blank-profile check. A local CPU timing pilot on three repeated evaluations per domain (after first-call JAX compilation) measured medians of 0.309 s/channel trial and 0.280 s/periodic trial. Linear projection with two workers is about 3 minutes; budget 6 minutes for startup and machine variation, with the 60-minute cap as the hard stop. This is an estimate, not a seed run.

## Claims and limitations

Allowed claims: gate 1 tests relative advantage in this channel; gate 2 adds absolute alignment; gate 3 adds bounded loss relative to the matched periodic control. Wall contact, shear and profile are confounded; signs/headings are familiar; horizon is short; evidence is zero-shot alignment only. No survival, causal-understanding or curved-flow claim is supported.
