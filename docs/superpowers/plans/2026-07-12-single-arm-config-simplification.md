# Single-Arm Configuration Simplification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fragmented single-arm Hydra config groups with exactly three YAML files and remove historical C003 and flat-checkpoint compatibility.

**Architecture:** `environment.yaml` is composed by both `train.yaml` and `eval.yaml`. The training schema remains focused on training, while one unified evaluation schema exposes ordinary evaluation, matrix evaluation, controller sweep, diagnostics, and Phase E sections to every non-training entrypoint.

**Tech Stack:** Python 3.11, Hydra 1.3, OmegaConf 2.3, pytest, Stable-Baselines3, WandB, Ruff

---

### Task 1: Specify the Three-File Contract

**Files:**
- Modify: `scripts/test_single_arm_insert_config.py`
- Modify: `scripts/test_single_arm_insert_matrix_eval.py`
- Modify: `scripts/test_single_arm_insert_controller_sweep.py`
- Modify: `scripts/test_single_arm_insert_diagnostics_runner.py`

- [ ] **Step 1: Write failing layout and composition tests**

Add assertions equivalent to:

```python
yaml_files = sorted(path.relative_to(CONFIG_DIR).as_posix() for path in CONFIG_DIR.rglob("*.yaml"))
assert yaml_files == ["environment.yaml", "eval.yaml", "train.yaml"]

train_cfg = compose_single_arm_config("train")
eval_cfg = compose_single_arm_config("eval")
assert train_cfg.experiment.name == "single_arm_insert_ppo"
assert eval_cfg.environment.task_id == "bimanual_assembly_single"
assert eval_cfg.matrix_eval.rows == 3
assert eval_cfg.sweep.episodes == 1
assert eval_cfg.diagnostics.phases == ["A", "B", "C", "D"]
```

Update matrix, sweep, and diagnostics tests to compose `"eval"` rather than their former config names.

- [ ] **Step 2: Run tests and verify the old layout fails**

Run:

```bash
conda run -n forcejoco pytest -q scripts/test_single_arm_insert_config.py scripts/test_single_arm_insert_matrix_eval.py scripts/test_single_arm_insert_controller_sweep.py scripts/test_single_arm_insert_diagnostics_runner.py
```

Expected: failures naming the nine-file layout, `best_c003`, and missing unified evaluation sections.

- [ ] **Step 3: Commit the red tests**

```bash
git add scripts/test_single_arm_insert_config.py scripts/test_single_arm_insert_matrix_eval.py scripts/test_single_arm_insert_controller_sweep.py scripts/test_single_arm_insert_diagnostics_runner.py
git commit -m "测试(配置): 定义单臂三文件配置契约"
```

### Task 2: Flatten YAML and Structured Schemas

**Files:**
- Create: `configs/single_arm_insert/environment.yaml`
- Modify: `configs/single_arm_insert/train.yaml`
- Modify: `configs/single_arm_insert/eval.yaml`
- Delete: `configs/single_arm_insert/controller_sweep.yaml`
- Delete: `configs/single_arm_insert/diagnostics.yaml`
- Delete: `configs/single_arm_insert/matrix_eval.yaml`
- Delete: `configs/single_arm_insert/environment/best_c003.yaml`
- Delete: `configs/single_arm_insert/eval_video/best_c003.yaml`
- Delete: `configs/single_arm_insert/experiment/best_c003.yaml`
- Delete: `configs/single_arm_insert/wandb/offline.yaml`
- Modify: `dexjoco/dexjoco/training/single_arm_insert_config.py`

- [ ] **Step 1: Create the flat YAML layout**

Use this composition pattern in both root configs:

```yaml
defaults:
  - environment
  - _self_
```

`environment.yaml` must expose a top-level `environment:` mapping. Move `experiment`, `eval_video`, and `wandb` directly into `train.yaml`; move `matrix_eval`, `sweep`, `diagnostics`, and `phase_e_train` directly into `eval.yaml`.

- [ ] **Step 2: Replace five schemas with two**

Define a unified evaluation root:

```python
@dataclass
class EvalRootConfig:
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    eval: EvaluationOptions = field(default_factory=EvaluationOptions)
    matrix_eval: MatrixOptions = field(default_factory=MatrixOptions)
    sweep: SweepOptions = field(default_factory=SweepOptions)
    diagnostics: DiagnosticsOptions = field(default_factory=DiagnosticsOptions)
    phase_e_train: PhaseETrainOptions = field(default_factory=PhaseETrainOptions)

_SCHEMAS = {"train": TrainRootConfig, "eval": EvalRootConfig}
```

Validate environment settings for both schemas and retain train-only PPO/WandB validation.

- [ ] **Step 3: Run configuration tests**

Run:

```bash
conda run -n forcejoco pytest -q scripts/test_single_arm_insert_config.py
```

Expected: all tests pass and exactly three YAML files are discovered.

- [ ] **Step 4: Commit configuration implementation**

```bash
git add configs/single_arm_insert dexjoco/dexjoco/training/single_arm_insert_config.py scripts/test_single_arm_insert_config.py
git commit -m "重构(配置): 合并单臂 Hydra 配置文件"
```

### Task 3: Unify Entrypoints and Drop Legacy Checkpoints

**Files:**
- Modify: `scripts/eval_single_arm_insert_sb3.py`
- Modify: `scripts/eval_single_arm_insert_matrix.py`
- Modify: `scripts/sweep_single_arm_insert_controller.py`
- Modify: `scripts/run_single_arm_insert_diagnostics.py`
- Modify: `scripts/train_single_arm_insert_sb3.py`
- Create: `scripts/train_single_arm_insert.sh`
- Delete: `scripts/train_single_arm_insert_best_c003.sh`
- Modify: `scripts/test_single_arm_insert_sb3.py`
- Modify: `scripts/test_single_arm_insert_wandb.py`

- [ ] **Step 1: Add a failing current-checkpoint test**

Require `_load_params` to reject missing or flat parameters:

```python
with pytest.raises(FileNotFoundError, match="params.yaml"):
    _load_params(tmp_path)

(tmp_path / "params.yaml").write_text("controller_mode: mujoco_opspace\n")
with pytest.raises(ValueError, match="current Hydra format"):
    _load_params(tmp_path)
```

- [ ] **Step 2: Remove fallback parsing and old config names**

Make `_load_params` require an `environment` mapping plus `training` and `algorithm`. Simplify `_controller_kwargs` to read only `params["environment"]`. Change all non-training decorators and `structure_single_arm_config` calls to `config_name="eval"`.

- [ ] **Step 3: Rename the shell entrypoint**

Move the current wrapper to `scripts/train_single_arm_insert.sh`; keep Hydra overrides, `RUN_DIR`, `RESUME_FROM`, `DEVICE`, and `CONDA_ENV`, but remove every C003 name and do not add a compatibility wrapper.

- [ ] **Step 4: Run entrypoint and checkpoint tests**

Run:

```bash
conda run -n forcejoco pytest -q scripts/test_single_arm_insert_sb3.py scripts/test_single_arm_insert_wandb.py scripts/test_single_arm_insert_matrix_eval.py scripts/test_single_arm_insert_controller_sweep.py scripts/test_single_arm_insert_diagnostics_runner.py
bash -n scripts/train_single_arm_insert.sh
```

Expected: all tests and shell syntax pass.

- [ ] **Step 5: Commit entrypoint cleanup**

```bash
git add scripts dexjoco/dexjoco/training/single_arm_insert_config.py
git commit -m "重构(训练): 统一单臂评估入口并移除旧兼容"
```

### Task 4: Update Documentation and Verify

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `CHANGELOG.md`
- Modify: `docs/single_arm_insert_hydra_wandb.md`
- Modify: `docs/single_arm_insert_controller_diagnostics_20260705.md`

- [ ] **Step 1: Update current commands and configuration descriptions**

Document only the three YAML files and `scripts/train_single_arm_insert.sh`. Keep historical checkpoint paths only inside explicitly historical result sections; remove claims that old flat checkpoints are supported.

- [ ] **Step 2: Check active references and Hydra resolution**

Run:

```bash
find configs/single_arm_insert -type f -name '*.yaml' | sort
rg -n "best_c003|train_single_arm_insert_best_c003|config_name=\"(matrix_eval|controller_sweep|diagnostics)\"" configs dexjoco scripts README.md AGENTS.md docs/single_arm_insert_hydra_wandb.md
conda run -n forcejoco python scripts/train_single_arm_insert_sb3.py --cfg job --resolve
conda run -n forcejoco python scripts/eval_single_arm_insert_sb3.py --cfg job --resolve
conda run -n forcejoco python scripts/eval_single_arm_insert_matrix.py --cfg job --resolve
conda run -n forcejoco python scripts/sweep_single_arm_insert_controller.py --cfg job --resolve
conda run -n forcejoco python scripts/run_single_arm_insert_diagnostics.py --cfg job --resolve
```

Expected: three YAML paths, no active old-name matches, and five zero exit codes.

- [ ] **Step 3: Run the full regression and static checks**

Run:

```bash
conda run -n forcejoco pytest -q scripts/test_single_arm_insert_config.py scripts/test_single_arm_insert_wandb.py scripts/test_single_arm_insert_rl.py scripts/test_single_arm_insert_sb3.py scripts/test_single_arm_insert_matrix_eval.py scripts/test_single_arm_insert_controller_sweep.py scripts/test_single_arm_insert_diagnostics_runner.py
conda run -n forcejoco ruff check --select E9,F dexjoco/dexjoco/training scripts/*single_arm_insert*.py
git diff --check
```

Expected: 60 or more tests pass, Ruff reports no errors, and the diff check exits zero.

- [ ] **Step 4: Commit documentation and final cleanup**

```bash
git add README.md AGENTS.md CHANGELOG.md docs
git commit -m "文档(训练): 更新单臂三文件配置说明"
```
