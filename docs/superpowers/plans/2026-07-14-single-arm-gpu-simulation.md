# Single-Arm GPU Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a configurable MJX-Warp/RSL-RL GPU training and evaluation path for single-arm peg insertion while preserving the existing MuJoCo/SB3 CPU release path.

**Architecture:** `simulation.backend` is the public switch. `mujoco_cpu` dispatches to the unchanged SB3 workflow; `mjx_warp` builds a pure-JAX MuJoCo Playground environment and wraps it for RSL-RL through DLPack. GPU checkpoints are native RSL-RL `.pt` artifacts and intentionally do not interoperate with SB3 `.zip` checkpoints.

**Tech Stack:** Hydra/OmegaConf, MuJoCo 3.6, MuJoCo Playground 0.2, MJX-Warp, JAX CUDA 12, Warp 1.12.1, PyTorch, RSL-RL 3.2, pytest.

---

### Task 1: Typed backend configuration

**Files:**
- Modify: `configs/single_arm_insert/environment.yaml`
- Modify: `configs/single_arm_insert/train.yaml`
- Modify: `configs/single_arm_insert/eval.yaml`
- Modify: `dexjoco/dexjoco/training/single_arm_insert_config.py`
- Test: `scripts/test_single_arm_insert_gpu_config.py`

- [x] Write failing tests that compose both backends, reject unsupported backends/implementations, validate per-rank environment counts, and preserve exactly three YAML config files.
- [x] Run `pytest -q scripts/test_single_arm_insert_gpu_config.py` and confirm failure on missing `simulation` schema.
- [x] Add `SimulationConfig`, `CpuSimulationConfig`, `GpuSimulationConfig`, GPU evaluation options, and backend-aware validation.
- [x] Add defaults for `mujoco_cpu`; add `mjx_warp` overrides without duplicating task/reward/randomization configuration.
- [x] Re-run the focused tests and commit with `功能(配置): 添加CPU与GPU仿真后端配置`.

### Task 2: Backend resolution and unified launcher

**Files:**
- Create: `dexjoco/dexjoco/training/simulation_backend.py`
- Create: `scripts/train_single_arm_insert.py`
- Modify: `scripts/train_single_arm_insert.sh`
- Test: `scripts/test_single_arm_insert_gpu_backend.py`

- [x] Write failing tests for deterministic command construction for CPU, single-GPU Warp, and four-GPU `torchrun` execution.
- [x] Run the focused test and confirm imports/API are missing.
- [x] Implement a side-effect-free backend resolver and command builder with optional dependency diagnostics.
- [x] Implement the Hydra launcher and make the shell wrapper call it; preserve user Hydra overrides verbatim.
- [x] Re-run the focused tests and commit with `功能(训练): 添加统一仿真后端入口`.

### Task 3: MJX-Warp environment contract

**Files:**
- Create: `dexjoco/dexjoco/sim/mjx/__init__.py`
- Create: `dexjoco/dexjoco/sim/mjx/single_arm_insert.py`
- Test: `scripts/test_single_arm_insert_mjx.py`

- [x] Write CPU-importable tests for constants, model preparation, observation dimensions, reward equations, and optional-dependency errors.
- [x] Run tests and confirm the MJX environment module/API is missing.
- [x] Load the existing XML, apply GPU physics changes in memory (`noslip_iterations=0`, calibrated soft contacts), cache MuJoCo IDs, and construct an `impl="warp"` MJX model.
- [x] Implement JAX reset randomization, action EMA, Cartesian Jacobian-transpose control, gripper control, reward, actor observation, privileged critic state, truncation, metrics, and host rendering.
- [x] Run focused unit tests; when GPU dependencies are installed, run one jitted reset/step smoke test.
- [x] Commit with `功能(仿真): 添加单臂插孔MJX-Warp环境`.

### Task 4: RSL-RL configuration and DLPack wrapper

**Files:**
- Create: `dexjoco/dexjoco/training/rsl_rl.py`
- Create: `scripts/train_single_arm_insert_rsl_rl.py`
- Test: `scripts/test_single_arm_insert_rsl_rl.py`

- [x] Write failing tests for recurrent/asymmetric RSL-RL config mapping, minibatch divisibility, iteration derivation, rank/device resolution, and resume path validation.
- [x] Run the focused tests and confirm the module/API is missing.
- [x] Map shared Hydra policy/PPO settings to RSL-RL 3.2 (`ActorCriticRecurrent`, adaptive KL, policy/critic observation groups).
- [x] Wrap the batched Playground environment with `RSLRLBraxWrapper`, initialize one process per GPU, save resolved config/backend metadata, and support checkpoint resume.
- [x] Run the focused tests and a `--resolve` dry run; commit with `功能(训练): 接入RSL-RL多GPU训练`.

### Task 5: GPU-native evaluation and CPU verification

**Files:**
- Create: `scripts/eval_single_arm_insert_rsl_rl.py`
- Create: `dexjoco/dexjoco/training/policy_export.py`
- Test: `scripts/test_single_arm_insert_gpu_eval.py`

- [x] Write failing tests for deterministic episode seed allocation, aggregate success metrics, checkpoint selection, and exported actor metadata.
- [x] Run focused tests and confirm failure on missing evaluator/exporter.
- [x] Implement batched MJX-Warp evaluation, rank-zero metrics/JSON output, optional host-rendered video, and TorchScript actor export including normalization/recurrent state.
- [x] Implement CPU verification loading the exported actor into the existing Gym environment without claiming checkpoint compatibility.
- [x] Re-run tests and commit with `功能(评估): 添加GPU评估与CPU交叉验证`.

### Task 6: Reproducible GPU dependencies

**Files:**
- Create: `environment-dexjoco-gpu.yaml`
- Modify: `dexjoco/pyproject.toml`
- Test: `scripts/test_single_arm_insert_gpu_dependencies.py`

- [x] Write a failing manifest test asserting exact compatible pins and a CPU-only base install.
- [x] Run it and confirm the GPU manifest/extra is absent.
- [x] Add a GPU conda environment and optional dependency extra pinned to Playground 0.2, MuJoCo/MJX 3.6, Warp 1.12.1, JAX CUDA 12, and RSL-RL 3.2.
- [x] Run manifest tests and `conda env create --dry-run` or the available dependency resolver.
- [x] Commit with `构建(依赖): 添加GPU训练锁定环境`.

### Task 7: Documentation and release contract

**Files:**
- Create: `docs/single_arm_insert_gpu_training.md`
- Modify: `README.md`
- Modify: `CHANGELOG.md`

- [x] Document environment creation, one-line backend switching, single/four-GPU commands, resume/evaluation, checkpoint incompatibility, first-compile cost, Warp-only/no-noslip constraints, and the 5x go/no-go benchmark.
- [x] Add a release checklist describing GPU primary evaluation plus CPU statistical verification (GPU ≥256 episodes, CPU ≥20, success gap ≤10 percentage points).
- [x] Verify every documented command has a corresponding parser/config field and commit with `文档(GPU): 添加仿真训练与评估指南`.

### Task 8: Final verification and benchmark gate

**Files:**
- Modify only files required by failures caused by this feature.

- [x] Run all new focused tests.
- [x] Run `python scripts/train_single_arm_insert.py --cfg job --resolve` for CPU and GPU backends.
- [x] Run the existing contract and single-arm regression suites; classify the three known stale noise-default failures separately.
- [x] Run `ruff check dexjoco/dexjoco scripts` and `git diff --check`.
- [x] If the GPU environment is available, run one jitted reset/step and a tiny RSL-RL iteration; record compile and steady-state throughput.
- [x] Do not claim the 5x performance gate without a measured four-GPU end-to-end training benchmark.

Verification on 2026-07-14: 45 new focused tests passed; the full single-arm
suite had 140 passes and only the three pre-existing assertions for the former
`2mm_std_episode_noise` defaults failed. A four-A100, two-environment-per-rank
smoke run completed JIT, DLPack transfer, NCCL synchronization, PPO update, and
rank-zero checkpointing. On this deliberately tiny workload, iteration 0 took
6.29 s (2 steps/s), while the next two iterations took 0.05 s (291 steps/s) and
0.04 s (420 steps/s). These numbers validate the execution path only and are
not the documented 5x end-to-end benchmark gate.
