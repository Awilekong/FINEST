# Overview

InsertJoco is a MuJoCo benchmark for contact-rich precision insertion and
assembly. It keeps task simulation, reinforcement-learning (RL) experts,
demonstration collection, imitation-learning (IL) policies, and post-training
evaluation behind explicit, versioned boundaries.

## What the repository provides

- Five registered single-arm tasks: `regular_insert`, `connector_insert`,
  `charger_insert`, `gear_insert`, and `gear_assembly`.
- A CPU backend built around Stable-Baselines3 (SB3) and a GPU-parallel backend
  built around MJLab.
- Recoverable expert-data collection into a policy-independent raw episode
  format.
- Five IL baselines: ACT, Diffusion Policy (DP), Reactive Diffusion Policy
  (RDP), ViTacFormer, and π0.5 (`pi05`).
- One post-training evaluator that validates policy, task, asset, observation,
  and action identities before rollout.

The task catalog is the source of truth for task IDs, compatible assets, action
specifications, and backend support. A runnable experiment is selected through
a profile under `config/<task>/<backend>/<profile>/`.

## Design principles

**Reproducible identities.** Assets, resolved environment configuration,
datasets, and checkpoint artifacts carry hashes or versioned identifiers.

**Policy-independent evaluation.** The evaluator sends named observations to a
policy service and receives one canonical action per control step. Model input
construction, normalization, chunking, and temporal execution stay inside the
policy implementation.

**Comparable task semantics.** CPU/SB3 and GPU/MJLab use the same public task
catalog and insertion contracts. Backend-specific implementations are tested
for agreement rather than treated as interchangeable checkpoints.

**Measured contact signals.** The benchmark reports processed wrist-wrench
force and torque metrics. These signals are not fingertip tactile sensing and
should not be described as such.

## Typical workflow

1. Choose a task, backend, and complete profile.
2. Train or select an RL expert.
3. Collect successful raw v3 demonstrations.
4. Convert those episodes in a baseline-owned adapter and train the policy.
5. Package a manifest-bearing checkpoint, start its policy server, and run the
   shared evaluator.

Continue with [Installation](installation.md), then run the
[Quickstart](quickstart.md). See [Tasks](../tasks/index.md),
[Training](../training/index.md), and [Benchmarking](../benchmarking/index.md)
for the corresponding contracts.
