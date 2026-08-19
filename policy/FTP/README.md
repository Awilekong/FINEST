# InsertJoco FTP-1

This directory contains the InsertJoco FTP-1 data conversion, normalization,
fine-tuning, checkpoint, inference, and policy-server integration. The imported
FTP-1/OpenPI source is under `policy/FTP/src/openpi`; its provenance is recorded
in `UPSTREAM.md`.

Run all commands from the repository root.

## Pipeline

```text
benchmark raw episodes -> FTP-1 Zarr -> FTP-1 norm assets -> fine-tuning
                                                                  |
                                                                  v
MuJoCo evaluator <------------ WebSocket ------------ policy server
```

The circle-2mm profile uses two RGB streams, wrist pose, Panda joint state,
wrist wrench as the tactile stream, a 120-dimensional UAS boundary, and a
32-step action horizon. Active state indices are `[9..15, 44]`; active action
indices are `[0..8]`.

## Requirements

`policy/FTP/runtime_env.sh` selects the Python environment and local caches.
Override its machine-specific default before running FTP-1 commands:

```bash
export FTP1_PYTHON=<path-to-ftp1-python>
source policy/FTP/runtime_env.sh
```

The selected environment supplies third-party dependencies; Python imports the
checked-in `policy/FTP/src/openpi` implementation. Also provide the pretrained
FTP-1 checkpoint referenced by `model.base_checkpoint` in the training YAML.

MuJoCo evaluation uses the repository `dexjoco` Conda environment.

## Profiles

| Dataset | Conversion | Dataset manifest | Training |
| --- | --- | --- | --- |
| 100 episodes | `configs/process_circle_2mm.yaml` | `configs/dataset_circle_2mm.json` | `configs/train_circle_2mm.yaml` |
| 1,000 episodes | `configs/process_circle_2mm_1000ep.yaml` | `configs/dataset_circle_2mm_1000ep.json` | `configs/train_circle_2mm_1000ep.yaml` |

Do not mix conversion, manifest, normalization, or training files across these
profiles.

## 1. Prepare the raw dataset

FTP-1 consumes the policy-independent benchmark dataset. The default 100-
episode profile expects:

```text
data/pi05/raw/pi05_regular_insert_circle_2mm_raw_v2
```

Collect it with the shared collector or update `source.dataset_dir` in the
conversion YAML to an equivalent completed dataset.

## 2. Convert raw episodes to Zarr

```bash
source policy/FTP/runtime_env.sh

"${FTP1_PYTHON}" -m policy.FTP.process_data \
  --config policy/FTP/configs/process_circle_2mm.yaml \
  --validate-config

"${FTP1_PYTHON}" -m policy.FTP.process_data \
  --config policy/FTP/configs/process_circle_2mm.yaml
```

The default output is
`data/FTP/processed/ftp1_regular_insert_circle_2mm_v1/circle_2mm.zarr`.
Use `--overwrite` only when that output may be replaced.

## 3. Compute normalization assets

Normalization must use the same training YAML that will be used for
fine-tuning:

```bash
FTP1_TRAIN_CONFIG=policy/FTP/configs/train_circle_2mm.yaml \
bash policy/FTP/compute_circle_2mm_norm_stats.sh --validate-config

FTP1_TRAIN_CONFIG=policy/FTP/configs/train_circle_2mm.yaml \
bash policy/FTP/compute_circle_2mm_norm_stats.sh
```

Assets are written below
`<assets_base_dir>/ftp1/<dataset.repo_id>/`. The command refuses to overwrite
existing statistics. Recompute them whenever the dataset or representation
contract changes.

Optional full data-contract validation:

```bash
source policy/FTP/runtime_env.sh
"${FTP1_PYTHON}" -m policy.FTP.validate_circle_2mm --full-loader-scan
```

## 4. Train FTP-1

Validate prerequisites, run a one-step smoke, then launch training:

```bash
bash policy/FTP/train_circle_2mm.sh --validate-config
bash policy/FTP/smoke_train_circle_2mm.sh
bash policy/FTP/train_circle_2mm.sh
```

The YAML controls devices, batch size, optimizer, EMA, W&B, checkpoint
retention, and output paths. The default checkpoint layout is:

```text
checkpoints/ftp1/<experiment-name>/<step>/
```

Resume the latest complete checkpoint in an experiment directory:

```bash
bash policy/FTP/train_circle_2mm.sh \
  --resume-from checkpoints/ftp1/<experiment-name>
```

Use the corresponding `*_1000ep` normalization and training launchers for the
1,000-episode profile.

## 5. Serve and evaluate

The one-GPU launcher starts the FTP-1 server, verifies checkpoint provenance,
runs the MuJoCo evaluator, and stops the server:

```bash
bash policy/FTP/eval_single_gpu.sh \
  --gpu-id 0 \
  --checkpoint checkpoints/ftp1/<experiment-name>/<step> \
  --output-dir logs/FTP/evaluation
```

For separate processes, start the server first:

```bash
GPU_ID=0 bash policy/FTP/serve_circle_2mm.sh \
  --checkpoint checkpoints/ftp1/<experiment-name>/<step> \
  --dataset-meta <raw-dataset>/dataset_meta.json
```

Then run the evaluator in another terminal:

```bash
CONDA_ENV=dexjoco GPU_ID=0 EGL_DEVICE_ID=0 \
bash policy/FTP/eval_circle_2mm.sh \
  --environment-config-path <raw-dataset>/source_params.yaml \
  --output-dir logs/FTP/evaluation
```

## Key files

| File | Purpose |
| --- | --- |
| `runtime_env.sh` | FTP-1 Python and cache paths |
| `configs/process_circle_2mm*.yaml` | Raw-to-Zarr conversion |
| `configs/dataset_circle_2mm*.json` | FTP-1 dataset manifests |
| `configs/train_circle_2mm*.yaml` | Representation, normalization, and training |
| `configs/serve_circle_2mm.yaml` | Checkpoint and server endpoint |
| `configs/eval_circle_2mm.yaml` | MuJoCo evaluation profile |

Datasets, normalization assets, base models, checkpoints, logs, and W&B runs
are local artifacts and must not be committed.

## Validation

```bash
python -m pytest -q \
  test/policy/test_ftp1_conversion.py \
  test/policy/test_ftp1_data_protocol.py \
  test/policy/test_ftp1_train_config.py \
  test/policy/test_ftp1_serving.py \
  test/policy/test_ftp1_provenance.py
```
