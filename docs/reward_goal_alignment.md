# Reward trajectory and goal-alignment audit

This study records every post-step reward term alongside physical insertion
metrics. It answers which terms dominate each phase and whether high return is
aligned with task success. It does not infer that a term causally produced a
behavior; that requires reward ablation and retraining.

## Collection and alignment

```bash
python -m script.interpretability.collect_mjlab_reward_trace \
  --run-dir /path/to/source/run \
  --checkpoint model_120.pt \
  --output /path/to/reward_trace.npz \
  --episodes 256 --num-envs 256 --seed 100000
```

Each row is recorded after `env.step(a_t)` and contains total reward, all nine
TacInsert components, root/tip XY and Z, yaw error, penetration, tilt, force,
success, invalid-physics state, episode, step, and a mutually exclusive physical
phase. Terminal metrics are restored from the environment's terminal extras so
automatic reset does not shift the final target.

Phases are assigned in priority order: approach, aligned, first force, half
engagement, engagement, success, and unsafe. Thresholds come from the resolved
training configuration, including insertion depth, XY milestone, and force
limit.

## Analysis

```bash
python -m script.interpretability.analyze_mjlab_reward_trace \
  --trace /path/to/reward_trace.npz \
  --output-dir /path/to/reward_attribution
```

Outputs include:

- formula consistency between total reward and the sum of logged components;
- phase-by-component means and phase-aligned reward curves;
- episode return versus success, final Z, and maximum force;
- episode-detrended, within-episode lag correlations with future Z descent;
- high-return failure episodes as concrete objective-misalignment examples;
- CSV, JSON, and two summary figures.

Correlations never join samples across episode boundaries. High-return failures
are reported as counterexamples, not silently averaged into a global metric.
