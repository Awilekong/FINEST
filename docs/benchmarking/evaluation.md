# Evaluation

Post-training evaluation runs every compatible policy through the same
environment-owning evaluator. The model runs behind a WebSocket policy server,
which may use a different Conda environment from the simulator.

## Start a policy server

In the policy environment, serve one packaged checkpoint directory:

```bash
CONDA_ENV=insertjoco-act bash policy/ACT/serve_policy.sh \
  --checkpoint /path/to/checkpoint_directory \
  --gpu-id 0
```

The directory must contain `policy_manifest.json` and every artifact declared
by that manifest. The server handshake exposes the same identity and declared
observation requirements.

## Run the shared evaluator

In a second terminal, use the simulator environment:

```bash
CONDA_ENV=insertjoco bash eval_policy.sh \
  regular_insert sb3/default 200000
```

Check server readiness and metadata without running episodes:

```bash
CONDA_ENV=insertjoco bash eval_policy.sh \
  regular_insert sb3/default 200000 \
  --check-server
```

The evaluator rejects mismatched task mode, task or asset identity, backend,
immutable environment fields, action spec, and observation requirements before
rollout. A limited profile shift may change cameras, observation noise, or
randomization; the result records the exact differences.

## Results

The default result path is namespaced by task, backend, profile, task mode,
policy name, and the primary weight hash. It contains resolved configuration,
server metadata, per-step and per-episode JSONL, optional videos, a video
manifest, metric distributions, and `summary.json`. `--resume` continues only
when the existing server and metric identities still match.

The summary reports stable-success count and rate with a Wilson 95% interval,
return statistics, network round-trip time, and profile compatibility.
`grasp_then_insert` also reports grasp and handoff rates.

For the five insertion tasks, canonical metrics include:

- episode maximum processed wrist force and torque;
- simulated execution time, with failed episodes marked right-censored;
- deepest-insertion alignment, remaining depth, progress, and applicable yaw
  error for failed episodes;
- counts of failure labels such as grasp, handoff, alignment, depth, phase,
  task geometry, unstable success, and invalid physics.

The force source is tare-corrected, EMA-filtered `wrist_wrench_processed`,
sampled after the control step. It is a wrist force/torque signal, not a
fingertip tactile measurement.
