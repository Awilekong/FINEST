# InsertJoco π0.5

This directory contains the InsertJoco π0.5 data conversion, normalization,
PyTorch fine-tuning, checkpoint, inference, and policy-server integration. The
pinned OpenPI source and lock file are under `policy/pi05/third_party/openpi`.

Run all commands from the repository root.

## Pipeline

```text
SB3 expert -> raw episodes -> LeRobot v2.1 -> quantile norm stats
                                                        |
official pi05_base -> converted PyTorch base ------------+
                                                        v
                                                fine-tuning
                                                        |
                                                        v
MuJoCo evaluator <--------- WebSocket --------- policy server
```

The default contract uses `front` and `wrist` RGB images, a 13-dimensional raw
state (`joint_pos[7] + wrist_wrench_processed[6]`), six-dimensional applied
actions, and a 10-step action horizon. The model boundary pads state and action
to 32 dimensions. The formal profile tokenizes the seven joint positions.

## Environments

Collection and MuJoCo evaluation use the repository Conda environment:

```bash
conda env create -n dexjoco -f envs/environment.yml
export CONDA_ENV=dexjoco
```

Conversion, normalization, training, and serving use uv with the vendored
OpenPI project. Review the defaults in `policy/pi05/runtime_env.sh`, or export
machine-specific paths:

```bash
export PI05_UV_BIN=<path-to-uv>
export UV_PYTHON_INSTALL_DIR=<uv-python-directory>
export PI05_UV_CACHE_DIR=<uv-cache-directory>
export OPENPI_DATA_HOME=<openpi-cache-directory>
export PI05_VENV_DIR=<pi05-venv-directory>
```

Create the pinned environment once:

```bash
source policy/pi05/runtime_env.sh
GIT_LFS_SKIP_SMUDGE=1 \
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" \
UV_CACHE_DIR="${PI05_UV_CACHE_DIR}" \
UV_LINK_MODE=copy \
UV_PROJECT_ENVIRONMENT="${PI05_VENV_DIR}" \
"${PI05_UV_BIN}" sync \
  --project policy/pi05/third_party/openpi \
  --frozen
```

## 1. Collect raw demonstrations

The repository does not ship expert weights. A periodic SB3 expert requires:

```text
<expert-run>/params.yaml
<expert-run>/checkpoints/model_<step>_steps.zip
<expert-run>/checkpoints/model_vecnormalize_<step>_steps.pkl
```

Review `policy/pi05/configs/collect.yaml`, then collect:

```bash
CONDA_ENV=dexjoco CHECKPOINT=<sb3-checkpoint> \
bash policy/pi05/collect_data.sh
```

The collector requires reset IK convergence and stores only stable-success
episodes. The default output is
`data/pi05/raw/pi05_regular_insert_circle_2mm_socket_reset/` and includes
`dataset_meta.json`, `source_params.yaml`, and the successful episodes.

## 2. Convert to LeRobot

Review `policy/pi05/configs/process_data.yaml`, then run:

```bash
bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml \
  --validate-config

bash policy/pi05/process_data.sh \
  --config policy/pi05/configs/process_data.yaml
```

The default output is
`data/pi05/lerobot/insertjoco/pi05_regular_insert_circle_2mm/`. Use
`--overwrite` only when that dataset may be replaced.

## 3. Prepare the PyTorch base model

Set `base_checkpoint.directory` in the selected training YAML to a writable
path outside generated repository outputs. Download, convert, and strictly
verify the official JAX `pi05_base` checkpoint with:

```bash
bash policy/pi05/prepare_base.sh \
  --config policy/pi05/configs/train_4gpu.yaml
```

The target directory must contain `model.safetensors`, `config.json`, and
`insertjoco_conversion_meta.json`.

## 4. Compute normalization statistics

Use exactly the same training YAML for normalization and fine-tuning:

```bash
bash policy/pi05/compute_norm_stats.sh \
  --config policy/pi05/configs/train_4gpu.yaml
```

Quantile statistics are written to
`<assets_base_dir>/<config_name>/<repo_id>/norm_stats.json`. Recompute them
after changing the dataset or state/action contract.

## 5. Fine-tune π0.5

Validate configuration and prerequisites:

```bash
GPU_IDS=0,1,2,3 NUM_GPUS=4 \
bash policy/pi05/train.sh \
  --config policy/pi05/configs/train_4gpu.yaml \
  --validate-config
```

Run a short functional check:

```bash
GPU_IDS=0 NUM_GPUS=1 \
bash policy/pi05/train.sh \
  --config policy/pi05/configs/train_smoke.yaml \
  --global-batch-size 16 \
  --num-train-steps 1 \
  --no-wandb \
  --no-checkpoint
```

Launch the four-GPU profile:

```bash
GPU_IDS=0,1,2,3 NUM_GPUS=4 \
bash policy/pi05/train.sh \
  --config policy/pi05/configs/train_4gpu.yaml
```

Resume its latest complete checkpoint with the same command plus `--resume`.
Formal checkpoints are written below:

```text
checkpoints/pi05/<config-name>/<experiment-name>/<step>/
```

## 6. Serve and evaluate

The one-GPU launcher starts the π0.5 server, verifies checkpoint provenance,
runs MuJoCo evaluation, and stops the server:

```bash
bash policy/pi05/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/pi05/<config-name>/<experiment-name>/<step> \
  --output-dir logs/pi05/evaluation
```

For standalone inference, start the policy server directly:

```bash
GPU_ID=0 bash policy/pi05/serve_policy.sh \
  --checkpoint checkpoints/pi05/<config-name>/<experiment-name>/<step> \
  --dataset-meta <raw-dataset>/dataset_meta.json \
  --host 127.0.0.1 \
  --port 10093
```

Then run `eval_policy.sh` in the `dexjoco` environment with the matching raw
dataset's `source_params.yaml`. Dataset metadata and environment configuration
must come from the same collection.

## Key files

| File | Purpose |
| --- | --- |
| `configs/collect.yaml` | Expert collection and stable-success target |
| `configs/process_data.yaml` | Raw-to-LeRobot conversion |
| `configs/train_4gpu.yaml` | Formal four-GPU training profile |
| `configs/train_8gpu.yaml` | Formal eight-GPU training profile |
| `configs/train_smoke.yaml` | Short functional training profile |
| `configs/serve.yaml` | Checkpoint and policy server |
| `configs/eval.yaml` | MuJoCo evaluation |
| `runtime_env.sh` | uv, cache, and venv paths |

Datasets, norm stats, converted base models, checkpoints, logs, videos, W&B
runs, environments, and caches are local artifacts and must not be committed.

## Validation

```bash
python -m pytest -q \
  test/policy/test_single_arm_insert_pi05_conversion.py \
  test/policy/test_pi05_training_config.py \
  test/policy/test_pi05_openpi_adapter.py \
  test/policy/test_pi05_serving.py \
  test/policy/test_pi05_prepare_base.py \
  test/policy/test_pi05_provenance.py
```
