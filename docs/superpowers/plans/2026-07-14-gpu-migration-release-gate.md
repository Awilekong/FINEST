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

- [x] Add failing tests for LayerNorm, observation clipping, distributed reward normalization, global minibatch metadata, and checkpoint round trips.
- [x] Add the DexJoco recurrent actor-critic and runner extensions required by the shared policy/normalization YAML.
- [x] Save and restore runner, optimizer, normalization, iteration, and global-step state while reading legacy checkpoints.
- [x] Update actor export so deployed CPU verification includes every trained normalization and LayerNorm operation.
- [x] Run focused tests plus single- and four-GPU tiny resume training; commit.

### Task 3: W&B and asynchronous training video

- [x] Add failing tests for rank-zero W&B initialization, JSONL metrics, run-ID resume, atomic checkpoints, video scheduling, queue recovery, deduplication, and failure propagation.
- [x] Replace the hard-coded TensorBoard writer with W&B plus local JSONL telemetry.
- [x] Generalize the existing CPU video evaluator to accept exported RSL-RL actors with trained/random overlays.
- [x] Implement the persistent one-worker CPU sidecar and poll/log/drain lifecycle.
- [x] Run offline W&B and real MP4 integration tests; assert no TensorBoard event files; commit.

### Task 4: Release-gate orchestration and statistics

- [x] Add typed `gpu_release` and asynchronous video fields to the existing three YAML files, with validation tests.
- [x] Add failing synthetic tests for paired episode records, hierarchical bootstrap bounds, quick-stop decisions, speed ratios, manifests, and report rendering.
- [x] Implement one resumable release runner with `contract`, `quick`, `full`, `benchmark`, `report`, and `all` stages.
- [x] Store resolved commands, hardware, git revision, run directories, W&B IDs, checkpoints, videos, per-episode records, and gate decisions.
- [x] Run the release runner against synthetic/tiny runs and commit.

### Task 5: Evidence execution

- [x] Run all focused tests, the existing contract, single-arm regression, Ruff, and `git diff --check`.
- [x] Run the fixed-reset CPU/GPU contract suite on A100.
- [ ] Run CPU/GPU seeds 0, 1, and 2 to 3M steps and apply the automatic quick gate.
- [ ] If quick passes, resume the same runs to 30M and evaluate 256 paired CPU-release episodes per policy.
- [ ] Benchmark CPU 64-env, one-A100, and four-A100 core training with three repeats.
- [ ] Compute the full-service four-GPU speed ratio from completed 30M runs, including the video queue drain.
- [ ] Generate the final JSON/Markdown report and mark GPU release-ready only if every hard gate passes.

### Task 6: Documentation and branch completion

- [x] Update README, CHANGELOG, and GPU workflow docs with supported/ rejected YAML behavior, W&B-only logging, sidecar lifecycle, and release commands.
- [x] Re-run final verification from a clean worktree and commit the evidence-backed result.
- [x] Keep `main` and `Pengwei` unchanged until the user chooses an integration option.

Verification snapshot on 2026-07-14: 170 single-arm tests passed and one GPU-only
test skipped in the CPU environment. Three pre-existing assertions still expect
the retired `2mm_std_episode_noise` defaults; they are classified as stale per
the repository decision and were not used as release failures. Real A100 checks
passed for jitted reset/step, one- and four-GPU tiny training/resume, checkpoint
state, offline W&B, JSONL, and asynchronous MP4 recovery. The fixed-reset
differential contract passed zero/random/scripted 50-step trajectories with
exact schema/termination parity, actor RMSE below 0.005, reward RMSE below
0.064, and controller-equation max error 3.63e-6. A 3.15M quick campaign was
started and stopped cleanly at
40,960 CPU steps after measuring roughly 670--800 steps/s; the 3-seed quick,
30M full, and 5x benchmark gates remain intentionally incomplete, so the GPU
backend is not release-ready yet.
