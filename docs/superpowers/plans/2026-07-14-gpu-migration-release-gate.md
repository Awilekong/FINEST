# GPU Migration Release Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the GPU backend contract-complete for the active release and produce reproducible evidence for quality non-inferiority and a 5x four-GPU speed gate.

**Architecture:** A shared task contract removes CPU/GPU semantic drift. A DexJoco RSL-RL runner owns normalization, W&B, atomic checkpoints, and asynchronous CPU evaluation. One resumable release-gate orchestrator performs contract, quick, full, benchmark, and report stages.

**Tech Stack:** MuJoCo 3.6, MJX-Warp, JAX, PyTorch, RSL-RL 3.2, Hydra/OmegaConf, W&B, pytest.

---

### Task 1: Shared active-release contract

- [x] Add failing tests for controller parameters, reset settling, active observation fields/noise, critic order, gripper parameters, reward, and termination parity.
- [x] Extract backend-neutral constants and pure reward/action/observation helpers without changing CPU release output.
- [x] Port the configured operational-space controller and active reset/safety behavior to MJX-Warp.
- [x] Reject GPU visual/dynamics randomization and unsupported active combinations during configuration validation.
- [x] Run contract, CPU regression, and a jitted GPU parity smoke; commit.

### Task 2: RSL-RL semantic parity

- [ ] Add failing tests for LayerNorm, observation clipping, distributed reward normalization, global minibatch metadata, and checkpoint round trips.
- [ ] Add the DexJoco recurrent actor-critic and runner extensions required by the shared policy/normalization YAML.
- [ ] Save and restore runner, optimizer, normalization, iteration, and global-step state while reading legacy checkpoints.
- [ ] Update actor export so deployed CPU verification includes every trained normalization and LayerNorm operation.
- [ ] Run focused tests plus single- and four-GPU tiny resume training; commit.

### Task 3: W&B and asynchronous training video

- [ ] Add failing tests for rank-zero W&B initialization, JSONL metrics, run-ID resume, atomic checkpoints, video scheduling, queue recovery, deduplication, and failure propagation.
- [ ] Replace the hard-coded TensorBoard writer with W&B plus local JSONL telemetry.
- [ ] Generalize the existing CPU video evaluator to accept exported RSL-RL actors with trained/random overlays.
- [ ] Implement the persistent one-worker CPU sidecar and poll/log/drain lifecycle.
- [ ] Run offline W&B and real MP4 integration tests; assert no TensorBoard event files; commit.

### Task 4: Release-gate orchestration and statistics

- [ ] Add typed `gpu_release` and asynchronous video fields to the existing three YAML files, with validation tests.
- [ ] Add failing synthetic tests for paired episode records, hierarchical bootstrap bounds, quick-stop decisions, speed ratios, manifests, and report rendering.
- [ ] Implement one resumable release runner with `contract`, `quick`, `full`, `benchmark`, `report`, and `all` stages.
- [ ] Store resolved commands, hardware, git revision, run directories, W&B IDs, checkpoints, videos, per-episode records, and gate decisions.
- [ ] Run the release runner against synthetic/tiny runs and commit.

### Task 5: Evidence execution

- [ ] Run all focused tests, the existing contract, single-arm regression, Ruff, and `git diff --check`.
- [ ] Run the fixed-reset CPU/GPU contract suite on A100.
- [ ] Run CPU/GPU seeds 0, 1, and 2 to 3M steps and apply the automatic quick gate.
- [ ] If quick passes, resume the same runs to 30M and evaluate 256 paired CPU-release episodes per policy.
- [ ] Benchmark CPU 64-env, one-A100, and four-A100 core training with three repeats.
- [ ] Compute the full-service four-GPU speed ratio from completed 30M runs, including the video queue drain.
- [ ] Generate the final JSON/Markdown report and mark GPU release-ready only if every hard gate passes.

### Task 6: Documentation and branch completion

- [ ] Update README, CHANGELOG, and GPU workflow docs with supported/ rejected YAML behavior, W&B-only logging, sidecar lifecycle, and release commands.
- [ ] Re-run final verification from a clean worktree and commit the evidence-backed result.
- [ ] Keep `main` and `Pengwei` unchanged until the user chooses an integration option.
