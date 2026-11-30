# Results

- **Outcome:** STOPPED by preregistered stop rule; no gate evaluated and no pass/fail claim. Commit: `60eec8f8f3542b886b771edeb2cc72d64906bf58` (seeds 30000–30063).
- Full log reports lattice speed `0.301` > `0.30` at substep `3109`; failure artifact `30008_channel_-1_B.json` identifies seed 30008, channel domain, sign −1, genome set B (B-trained). Partial trials were not inspected or analyzed; 134 trial files were present in `outputs/lbm_wall_transfer/trials/` (count only).
- Smoke (seeds 31000–31001): oracle `1.0`, fixed `+1` `1.0` / `−1` `−1.0`, anchor `0.49999998` in both domains/signs; profile relative error `0.0036111`, mass drift `6.67e−15`, profile drift `6.22e−10`, transverse max `3.90e−15`, periodic match speed `0.0499028`.
- The two-seed smoke did not exercise the observed speed stop; that is a fact about the smoke/full runs, not an explanation of the speed excursion. Any drag, viscosity, or peak-speed change requires a new pre-registration and fresh seeds.

## Post-run fixes

These checks/fixes postdate stopped-run commit `60eec8f8f3542b886b771edeb2cc72d64906bf58`.
- Initialization's proxy flow is replaced by warmed LBM flow in the evaluator before its first observation; no first-observation effect on the stopped run.
- `with_uniform_flow` can drop metadata from a warmed channel, but the periodic evaluator starts without warmup; no periodic speed-record warmup was omitted.
- `redistribute` now rejects `straight_channel`, where redistribution wraps both axes; the stopped run used default `drop`, so it was unaffected.
