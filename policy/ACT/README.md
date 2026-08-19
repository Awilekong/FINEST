# InsertJoco ACT

This directory contains the ACT data adapter, training pipeline, checkpoint
format, policy server, and RoboTwin ACT source used by InsertJoco. Raw rollout
collection and simulation evaluation are shared benchmark functions.

Run all commands from the repository root.

## Pipeline

```text
SB3 expert -> benchmark raw episodes -> ACT HDF5 -> ACT training
                                                       |
                                                       v
MuJoCo evaluator <------ WebSocket ------ ACT policy server
```

The default ACT contract uses `front` and `wrist` RGB images, a 13-dimensional
state (`joint_pos[7] + wrist_wrench_processed[6]`), six-dimensional applied
actions, and an action chunk size of 16.

## Environment

Use one Conda environment that satisfies both the benchmark and ACT dependency
files:

```bash
conda env create -n dexjoco -f envs/environment.yml
conda env update -n dexjoco -f policy/ACT/environment.yml
export CONDA_ENV=dexjoco
```

All ACT launchers accept `CONDA_ENV`; training and serving also accept
`GPU_ID`.

## 1. Collect raw demonstrations

Set the expert checkpoint and output in `task_config/benchmark/collect.yaml`,
then run:

```bash
bash collect_data.sh \
  --config task_config/benchmark/collect.yaml \
  --checkpoint <sb3-checkpoint>
```

A periodic SB3 checkpoint must have matching `params.yaml` and VecNormalize
state. The collector keeps only stable-success episodes and writes the raw
dataset below `data/`.

## 2. Convert to ACT HDF5

Review `policy/ACT/configs/process_data.yaml`, especially the raw source,
processed output, and train split.

```bash
CONDA_ENV=dexjoco bash policy/ACT/process_data.sh --validate-config
CONDA_ENV=dexjoco bash policy/ACT/process_data.sh
```

Use `--overwrite` only when the existing processed dataset may be replaced.
The output contains one HDF5 file per episode, `dataset_meta.json`, and
`split.json`.

## 3. Train ACT

Review `policy/ACT/configs/train.yaml`, then validate and launch:

```bash
CONDA_ENV=dexjoco bash policy/ACT/train.sh --validate-config
CONDA_ENV=dexjoco GPU_ID=0 bash policy/ACT/train.sh
```

Normalization statistics are computed from the ACT training split at startup
and stored in each checkpoint. Resume the latest checkpoint with:

```bash
CONDA_ENV=dexjoco GPU_ID=0 bash policy/ACT/train.sh --resume
```

The default output is
`logs/single_arm_insert_act/single_arm_insert_act_v3/`; checkpoints are under
its `checkpoints/` directory.

The collection, conversion, and training stages can also run in sequence:

```bash
CONDA_ENV=dexjoco GPU_ID=0 bash policy/ACT/run_pipeline.sh
```

The command preserves all existing-artifact safety checks and never overwrites
data implicitly.

## 4. Serve the policy

Set the checkpoint in `policy/ACT/deploy_policy.yml`, or override it directly:

```bash
CONDA_ENV=dexjoco GPU_ID=0 bash policy/ACT/deploy_policy.sh \
  --checkpoint <act-checkpoint> \
  --host 127.0.0.1 \
  --port 10093
```

Validate server configuration without loading a model:

```bash
CONDA_ENV=dexjoco bash policy/ACT/deploy_policy.sh --validate-config
```

## 5. Evaluate

Keep the policy server running. In a second terminal, use the environment
configuration recorded with the raw dataset:

```bash
CONDA_ENV=dexjoco GPU_ID=0 EGL_DEVICE_ID=0 \
bash policy/ACT/eval.sh \
  --config task_config/benchmark/eval.yaml \
  --environment-config-path <raw-dataset>/source_params.yaml \
  --output-dir logs/ACT/evaluation
```

Check the server connection without starting rollouts:

```bash
CONDA_ENV=dexjoco bash policy/ACT/eval.sh --check-server
```

Evaluation success is the configured stable-success condition. Rollout
records, summaries, and optional videos are written under the selected output
directory.

## Key files

| File | Purpose |
| --- | --- |
| `configs/process_data.yaml` | Raw-to-HDF5 conversion profile |
| `configs/train.yaml` | Model, optimizer, data, and checkpoint profile |
| `deploy_policy.yml` | Checkpoint, input mapping, and server endpoint |
| `third_party/robotwin/ACT/` | Vendored RoboTwin ACT implementation |

Datasets, checkpoints, logs, videos, and W&B runs are local artifacts and must
not be committed.

## Validation

```bash
python -m pytest -q \
  test/policy/test_single_arm_insert_act_contract.py \
  test/policy/test_single_arm_insert_act_conversion.py \
  test/policy/test_single_arm_insert_act_data.py \
  test/policy/test_single_arm_insert_act_model.py \
  test/policy/test_single_arm_insert_act_serving.py \
  test/policy/test_single_arm_insert_act_training.py
```
