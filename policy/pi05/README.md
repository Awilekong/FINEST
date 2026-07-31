# InsertJoco π0.5

This guide explains how to reproduce the InsertJoco π0.5 pipeline on a new
machine: collect demonstrations with an RL expert, convert them to LeRobot,
prepare the official `pi05_base` model, fine-tune with PyTorch, and evaluate
through the shared InsertJoco client-server protocol.

Run every command from the InsertJoco repository root. The repository does not
require an editable root-package installation.

The integration vendors the required
[Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi)
source under `policy/pi05/third_party/openpi`. A separate OpenPI checkout is not
required. See `policy/pi05/third_party/openpi/VENDORED.md` for the pinned
upstream revision and licenses.

For project-specific experiment history and results, see
[`README_zh.md`](README_zh.md). This README contains only the portable user
workflow.

## 1. Pipeline overview

```text
SB3 expert
    │
    ▼
raw successful episodes ──► LeRobot v2.1 dataset ──► norm stats
                                                        │
official JAX pi05_base ──► converted PyTorch base ──────┤
                                                        ▼
                                              PyTorch fine-tuning
                                                        │
                                                        ▼
policy server (π0.5 venv) ◄──── WebSocket ────► evaluator (Conda + MuJoCo)
```

The two runtime environments have separate responsibilities:

| Environment | Responsibility |
| --- | --- |
| InsertJoco Conda environment | RL expert collection and MuJoCo evaluation |
| π0.5 uv environment | LeRobot conversion, norm stats, base-model conversion, training, and policy serving |

Do not install the π0.5 dependencies into the InsertJoco Conda environment.

## 2. Supported policy contract

The checked-in default profile targets the `regular_insert` circle task. Its
model boundary is:

| Item | Contract |
| --- | --- |
| Model | `Pi0Config(pi05=True)` |
| Cameras | `front`, `wrist`, plus a masked black right-wrist image |
| Private processed state | 14 values: `joint_pos[7] + wrist_wrench_processed[6] + gripper_width[1]` |
| Private training action | 7 values from `demonstration_action` |
| Model state/action width | 32, with zero padding at the model boundary |
| Action horizon | 10 |
| Control rate | 50 Hz |
| Normalization | π0.5 quantile normalization |
| Default chunk execution | `sequential_non_overlapping` |

The model output is denormalized and cropped back to seven action dimensions
before it reaches the evaluator. The evaluator does not add action clipping or
action EMA.

The training YAML controls whether state is tokenized:

```yaml
model:
  discrete_state_input: false
```

- `false`: the model conditions on images and the task prompt.
- `true`: normalized state is discretized and included in the PaliGemma prompt.

This setting is stored in every fine-tuned checkpoint and restored
automatically by the policy server. It does not change model parameter shapes
or the base-model conversion.

Changing to another task, observation contract, camera mapping, or action
space requires adapter and configuration work; it is not only a path change.

## 3. Requirements

Prepare the following before running the pipeline:

- Linux with Bash;
- Git, curl, and Conda;
- an NVIDIA GPU for PyTorch training and policy inference;
- a working EGL-capable MuJoCo setup for headless evaluation;
- enough local storage for the OpenPI environment, the JAX base checkpoint,
  the converted PyTorch model, datasets, and fine-tuned checkpoints;
- an SB3 expert checkpoint compatible with the selected InsertJoco task.

Weights & Biases is optional. Disable it with `--no-wandb` when an account is
not configured.

## 4. Configure paths for your machine

### 4.1 π0.5 runtime paths

`policy/pi05/runtime_env.sh` contains development-machine defaults. Before
running any π0.5 launcher, either edit those defaults for your machine or,
preferably, override them through environment variables:

```bash
export PI05_UV_BIN="<path-to-uv-binary>"
export UV_PYTHON_INSTALL_DIR="<directory-for-uv-managed-python>"
export PI05_UV_CACHE_DIR="<directory-for-uv-cache>"
export OPENPI_DATA_HOME="<directory-for-openpi-cache>"
export PI05_VENV_DIR="$(pwd)/policy/pi05/venv"
```

The launchers preserve explicitly exported values, so environment-variable
overrides keep the repository clean. If you edit `runtime_env.sh` instead,
those edits are local machine configuration and should normally stay out of a
code contribution.

`PI05_UV_BIN` must be executable, and the four configured directories must be
writable. Do not derive them from `HOME` on a machine where the process account
is not the intended owner of project environments.

### 4.2 Paths and parameters in YAML

Review these files before the first run:

| File | Settings to review |
| --- | --- |
| `policy/pi05/configs/collect.yaml` | expert checkpoint, output directory, workers, EGL device IDs |
| `policy/pi05/configs/process_data.yaml` | raw source, LeRobot output, task text, FPS, action horizon |
| `policy/pi05/configs/train_smoke.yaml` | base model, dataset, assets, batch size, checkpoint output |
| `policy/pi05/configs/train_8gpu.yaml` | base model, dataset, GPU-scale batch size, steps, W&B, checkpoint output |
| `policy/pi05/configs/serve.yaml` | fine-tuned checkpoint, raw dataset metadata, device, host, port |
| `policy/pi05/configs/eval.yaml` | server endpoint, raw environment config, episodes, videos, output |

In particular, replace the machine-specific value in every training profile:

```yaml
base_checkpoint:
  directory: <absolute-path-to-converted-pi05-base>
```

The server's `policy.dataset_meta` and evaluator's
`benchmark.environment_config_path` must refer to `dataset_meta.json` and
`source_params.yaml` from the same raw dataset. The evaluator compares their
canonical environment hashes before creating MuJoCo.

### 4.3 Device selection

The launchers use the following variables:

| Variable | Meaning |
| --- | --- |
| `GPU_IDS` | comma-separated GPUs visible to distributed training |
| `NUM_GPUS` | number of local DDP processes |
| `GPU_ID` | GPU used by the policy server or evaluator process |
| `EGL_DEVICE_ID` | EGL device used by MuJoCo rendering |
| `CONDA_ENV` | Conda environment used for collection/evaluation |

`optimization.global_batch_size` must be divisible by `NUM_GPUS`.

## 5. Create the two environments

### 5.1 InsertJoco Conda environment

Create the repository's base environment:

```bash
conda env create --name forcejoco -f envs/environment.yml
export CONDA_ENV=forcejoco
```

The public launchers use `forcejoco` by default. Passing `--name forcejoco`
overrides any site-local name embedded in the environment file and keeps the
documented commands consistent.

Verify the MuJoCo-side imports:

```bash
conda run --no-capture-output -n "${CONDA_ENV}" \
  python -c "import mujoco, stable_baselines3, websockets"
```

### 5.2 Install uv

OpenPI uses [uv](https://docs.astral.sh/uv/) for Python and dependency
management. Install it wherever project tools belong on your machine. For
example:

```bash
curl -LsSf https://astral.sh/uv/install.sh | \
  env UV_INSTALL_DIR="<uv-install-directory>" \
      UV_NO_MODIFY_PATH=1 \
  sh
```

Set `PI05_UV_BIN` to the resulting executable and verify it:

```bash
"${PI05_UV_BIN}" --version
```

### 5.3 Create the π0.5 venv

The vendored `.python-version` selects Python 3.11. Install that interpreter
under the configured managed-Python directory:

```bash
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
"${PI05_UV_BIN}" python install 3.11
```

Create and synchronize the venv from the vendored lock file:

```bash
GIT_LFS_SKIP_SMUDGE=1 \
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
UV_LINK_MODE=copy \
UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
"${PI05_UV_BIN}" sync \
  --project policy/pi05/third_party/openpi \
  --frozen
```

Important details:

- `--frozen` prevents an implicit `uv.lock` update.
- `GIT_LFS_SKIP_SMUDGE=1` avoids unnecessary LFS downloads from the pinned
  LeRobot Git dependency.
- `UV_LINK_MODE=copy` prevents the required Transformers patch from modifying
  a shared uv cache through hardlinks.
- `UV_PROJECT_ENVIRONMENT` places the environment at `PI05_VENV_DIR` instead
  of OpenPI's default `.venv`.

Verify the environment:

```bash
"${PI05_VENV_DIR}/bin/python" --version

"${PI05_VENV_DIR}/bin/python" -c \
  "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

The pinned environment uses Python 3.11, PyTorch 2.7.1, and Transformers
4.53.2. Manual activation is not required; every π0.5 launcher uses
`uv run --frozen`.

## 6. Prepare demonstrations

### 6.1 Provide an RL expert

The repository does not ship trained expert weights. Provide an SB3 checkpoint
for the same task and environment used by
`policy/pi05/configs/collect.yaml`.

The collector also resolves the matching `params.yaml` and VecNormalize state.
For a periodic SB3 checkpoint, the expected structure is:

```text
<expert-run>/
├── params.yaml
└── checkpoints/
    ├── model_<step>_steps.zip
    └── model_vecnormalize_<step>_steps.pkl
```

You may place local experts under `policy/pi05/expert_runs/`, which is ignored
by Git, or keep them elsewhere.

### 6.2 Collect successful raw episodes

Set the checkpoint explicitly instead of relying on the launcher default:

```bash
CONDA_ENV="${CONDA_ENV}" \
CHECKPOINT="<path-to-sb3-checkpoint>" \
bash policy/pi05/collect_data.sh
```

The default profile collects successful episodes with `front` and `wrist`
cameras and writes:

```text
data/pi05/raw/<dataset-name>/
├── dataset_meta.json
├── source_params.yaml
├── manifest.jsonl
└── success/
    └── episode_<index>/
```

Before a long collection, review `target_success_episodes`,
`max_steps_per_attempt`, `stable_success_steps`, `num_workers`, and
`egl_device_ids` in `policy/pi05/configs/collect.yaml`.

Run a one-episode contract check with:

```bash
CONDA_ENV="${CONDA_ENV}" \
CHECKPOINT="<path-to-sb3-checkpoint>" \
bash smoke/pi05_rl_collection_smoke.sh
```

### 6.3 Convert raw episodes to LeRobot

Make sure `policy/pi05/configs/process_data.yaml` points to the collected raw
dataset, then run:

```bash
bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml
```

Use `--overwrite` only when the existing converted dataset may be replaced:

```bash
bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml \
  --overwrite
```

The default output is below `data/pi05/lerobot/`. A focused conversion smoke is
available at:

```bash
bash smoke/pi05_lerobot_conversion_smoke.sh
```

## 7. Download and convert `pi05_base`

The official fine-tuning checkpoint is:

```text
gs://openpi-assets/checkpoints/pi05_base
```

It is a JAX checkpoint. InsertJoco's PyTorch trainer requires a converted
`model.safetensors`. First set `base_checkpoint.directory` in the selected
training YAML to an absolute output directory, then run:

```bash
bash policy/pi05/prepare_base.sh \
  --config policy/pi05/configs/train_8gpu.yaml
```

The launcher:

1. downloads the official JAX checkpoint into
   `${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base`;
2. installs the required Transformers patch into the π0.5 venv;
3. validates the JAX-to-PyTorch parameter mapping;
4. converts into a staging directory and publishes atomically;
5. strict-loads the converted model;
6. records the source revision and validation result.

The configured output directory must contain:

```text
<converted-pi05-base>/
├── model.safetensors
├── config.json
└── insertjoco_conversion_meta.json
```

Re-running without `--overwrite` reuses downloaded and converted content while
re-validating the environment and model. To reconvert from the cached JAX
checkpoint:

```bash
bash policy/pi05/prepare_base.sh \
  --config policy/pi05/configs/train_8gpu.yaml \
  --overwrite
```

The converted base is shared by `discrete_state_input=true` and `false`
experiments.

## 8. Compute normalization statistics

After any dataset change, recompute statistics:

```bash
bash policy/pi05/compute_norm_stats.sh \
  --config policy/pi05/configs/train_8gpu.yaml
```

The result is written below the configured `dataset.assets_base_dir` and
contains mean, standard deviation, q01, and q99 for state and actions. All
action-horizon positions participate in the calculation.

Changing only `discrete_state_input` does not require new norm stats.

## 9. Fine-tune π0.5

### 9.1 Validate before training

```bash
bash policy/pi05/train_8gpu.sh --validate-config
```

Validation checks the dataset, base checkpoint, batch/world-size relationship,
and output configuration without starting training.

### 9.2 Short pipeline run

For a single-GPU functional check:

```bash
GPU_IDS=0 \
NUM_GPUS=1 \
bash policy/pi05/train.sh \
  --config policy/pi05/configs/train_smoke.yaml \
  --global-batch-size 16 \
  --num-train-steps 1 \
  --no-wandb \
  --no-checkpoint
```

This checks loading, batching, forward, backward, and optimizer execution. It
does not validate multi-GPU scaling or training quality.

### 9.3 Distributed training

Review `policy/pi05/configs/train_8gpu.yaml`, especially:

- `experiment.name`;
- `model.discrete_state_input`;
- `optimization.global_batch_size`;
- `training.num_train_steps`;
- checkpoint retention and output directory;
- `training.wandb_enabled`.

Then launch with device settings appropriate for the machine:

```bash
GPU_IDS="<comma-separated-gpu-ids>" \
NUM_GPUS="<number-of-gpus>" \
bash policy/pi05/train_8gpu.sh
```

If W&B is disabled for this run:

```bash
GPU_IDS="<comma-separated-gpu-ids>" \
NUM_GPUS="<number-of-gpus>" \
bash policy/pi05/train_8gpu.sh --no-wandb
```

Resume the latest complete checkpoint:

```bash
GPU_IDS="<comma-separated-gpu-ids>" \
NUM_GPUS="<number-of-gpus>" \
bash policy/pi05/train_8gpu.sh --resume
```

To start or resume the 30,000-step eight-GPU run with one command:

```bash
GPU_IDS=0,1,2,3,4,5,6,7 \
NUM_GPUS=8 \
bash policy/pi05/train_8gpu.sh \
  --experiment-name eight_gpu_full_finetune_no_state_30k \
  --num-train-steps 30000 \
  --resume
```

`--overwrite` replaces the configured experiment directory. Use a new
`experiment.name` when comparing configurations, and never combine
`--overwrite` with a run that must be preserved.

Each complete training checkpoint contains:

```text
<checkpoint-step>/
├── model.safetensors
├── optimizer.pt
├── metadata.pt
└── assets/
```

## 10. Serve and evaluate

Evaluation deliberately uses two processes:

- the policy server runs in the π0.5 uv environment;
- the evaluator runs MuJoCo in the InsertJoco Conda environment.

### 10.1 One-command evaluation

Start the policy server and evaluator together on one GPU:

```bash
bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4500 \
  --output-dir logs/pi05/evaluation_no_state_step4500
```

For the step-4000 checkpoint:

```bash
bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/pi05/pi05_insertjoco_regular_insert_circle_2mm/eight_gpu_full_finetune_no_state_30k/4000 \
  --output-dir logs/pi05/evaluation_no_state_step4000
```

### 10.2 Start the policy server

Choose a fine-tuned checkpoint and the matching raw dataset metadata:

```bash
GPU_ID="<policy-gpu-id>" \
bash policy/pi05/serve_policy.sh \
  --config policy/pi05/configs/serve.yaml \
  --checkpoint "<fine-tuned-checkpoint-directory>" \
  --dataset-meta "<raw-dataset>/dataset_meta.json" \
  --host 127.0.0.1 \
  --port "<server-port>"
```

The server restores the model contract and norm stats from checkpoint metadata,
performs preprocessing and inference, denormalizes actions, and returns one
`[10, 6]` action chunk.

### 10.3 Check the connection

In a second terminal:

```bash
CONDA_ENV="${CONDA_ENV}" \
GPU_ID="<evaluation-gpu-id>" \
EGL_DEVICE_ID="<egl-device-id>" \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --host 127.0.0.1 \
  --port "<server-port>" \
  --environment-config-path "<raw-dataset>/source_params.yaml" \
  --check-server
```

### 10.4 Run evaluation

```bash
CONDA_ENV="${CONDA_ENV}" \
GPU_ID="<evaluation-gpu-id>" \
EGL_DEVICE_ID="<egl-device-id>" \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --host 127.0.0.1 \
  --port "<server-port>" \
  --environment-config-path "<raw-dataset>/source_params.yaml" \
  --output-dir "<evaluation-output-directory>"
```

Use `--episodes`, `--max-steps`, `--video-policy`, or `--no-videos` to override
the checked-in evaluation profile. Use `--resume` only with an output directory
whose resolved configuration is compatible.

### 10.5 Receding-horizon execution

The default evaluator executes all ten actions before querying the policy
again. To replan after the first `N` actions:

```bash
CONDA_ENV="${CONDA_ENV}" \
GPU_ID="<evaluation-gpu-id>" \
EGL_DEVICE_ID="<egl-device-id>" \
bash eval_policy.sh \
  --config policy/pi05/configs/eval.yaml \
  --host 127.0.0.1 \
  --port "<server-port>" \
  --environment-config-path "<raw-dataset>/source_params.yaml" \
  --action-execution receding_horizon \
  --execution-horizon "<N>" \
  --output-dir "<evaluation-output-directory>"
```

For the default π0.5 profile, `N` must satisfy `1 <= N <= 10`.

Each completed evaluation directory contains the resolved configuration,
server metadata, step and episode records, a summary, and optional videos.

## 11. Local artifacts and Git

The following are reproducibility inputs and belong in Git:

- InsertJoco π0.5 source code and launchers;
- YAML profiles;
- vendored OpenPI source;
- `.python-version`, `pyproject.toml`, and `uv.lock`;
- upstream revision and licenses;
- tests and smoke scripts.

The following are local runtime artifacts and must not be pushed:

- `policy/pi05/venv/`;
- `policy/pi05/expert_runs/`;
- `data/pi05/`;
- `checkpoints/pi05/`;
- `logs/pi05/`;
- `smoke/runs/`;
- W&B run directories;
- uv and OpenPI caches;
- JAX and converted PyTorch base models.

The checked-in `.gitignore` files cover the repository-local forms of these
outputs. Keep caches and base models outside the repository when possible.

## 12. Validation

Validate the public configurations:

```bash
bash policy/pi05/train_8gpu.sh --validate-config

bash policy/pi05/serve_policy.sh \
  --config policy/pi05/configs/serve.yaml \
  --validate-config

conda run --no-capture-output -n "${CONDA_ENV}" \
  python -m script.eval_policy \
  --config policy/pi05/configs/eval.yaml \
  --validate-config
```

Run focused π0.5 regressions:

```bash
"${PI05_VENV_DIR}/bin/python" -m pytest -q \
  test/policy/test_pi05_training_config.py \
  test/policy/test_pi05_openpi_adapter.py \
  test/policy/test_pi05_serving.py \
  test/policy/test_pi05_prepare_base.py \
  test/policy/test_pi05_vendored_openpi.py
```

Run repository-side policy and benchmark tests in the Conda environment:

```bash
conda run --no-capture-output -n "${CONDA_ENV}" \
  pytest -q test/benchmark test/policy
```

Before committing:

```bash
ruff check policy/pi05 test/policy
git diff --check
```

## 13. Troubleshooting

### `uv is not executable`

Set `PI05_UV_BIN` to the full path of the installed uv executable, or update
the default in `runtime_env.sh`.

### The venv was created in an unexpected directory

Set `PI05_VENV_DIR` to an absolute path and run commands from the repository
root. The launcher uses `UV_PROJECT_ENVIRONMENT` and does not use an activated
environment.

### Training cannot find `model.safetensors`

Make sure `base_checkpoint.directory` is absolute and contains
`model.safetensors`, `config.json`, and `insertjoco_conversion_meta.json`.

### Training cannot find norm stats

Verify that the LeRobot `repo_id`, `dataset.root`, and `assets_base_dir` match
the configuration used by `compute_norm_stats.sh`, then recompute statistics.

### Evaluation reports an environment identity mismatch

Use `dataset_meta.json` and `source_params.yaml` from the same raw collection.
Do not combine a checkpoint trained on one task/reset distribution with another
evaluation environment.

### CUDA or EGL initialization fails

Verify the installed NVIDIA driver, the CUDA runtime used by the selected
PyTorch wheel, and the mapping between `GPU_ID` and `EGL_DEVICE_ID`. Policy
inference and MuJoCo rendering may use different devices.

### Policy server connection fails

Check that server and evaluator use the same host and port, that the server has
finished loading the checkpoint, and that the port is reachable across the
network when using separate machines.

## 14. Upstream provenance

- OpenPI repository: <https://github.com/Physical-Intelligence/openpi>
- uv documentation: <https://docs.astral.sh/uv/>
- pinned revision and licenses:
  `policy/pi05/third_party/openpi/VENDORED.md`
