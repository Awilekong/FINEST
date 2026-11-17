# FINEST π0.5 visual baseline

π0.5 uses front/wrist RGB and a task prompt. The adapter fills the OpenPI state tensor with zeros and requires `discrete_state_input=false`, so neither proprioception nor wrist wrench reaches the model.

The adapter accepts all five task IDs (`regular_insert`, `connector_insert`, `charger_insert`, `gear_insert`, `gear_assembly`) with `sb3/<profile>` or `mjlab/<profile>`. Use `insert_only` for the standard workflow; `grasp_then_insert` is experimental. You will need a dataset and a task-specific checkpoint. Completed runtime checks are listed in [validation](../../docs/validation.md).

## Setup

Run commands from the repository root. Create the policy environment outside the checkout:

```bash
conda env create -f policy/pi05/environment.yml
```

See [installation](../../docs/installation.md#policy-environments) for CUDA requirements and CPU-only options. Configure [data, model, output, and cache paths](../../docs/runtime.md) before starting. The launchers use the existing environment and do not install dependencies.

## Train and evaluate

First [collect demonstrations](../../docs/il_product_workflow.md#1-collect-demonstrations) from a trained RL expert, then convert the data, train, and start the policy service.

Before training, run `bash policy/pi05/prepare_base.sh` to download the upstream base model into the configured model directory. Check available storage and GPU memory first. After conversion, run the normalization command below for your dataset.

```bash
bash policy/pi05/process_data.sh regular_insert sb3/default 300
bash policy/pi05/compute_norm_stats.sh --task regular_insert --profile sb3/default --episodes 300
bash policy/pi05/train.sh regular_insert sb3/default 300 0 0
bash policy/pi05/serve_policy.sh --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

Training arguments are task, backend/profile, episode count, seed, and GPU ID. Set `PI05_CONDA_ENV` to use an environment other than `finest-pi05`.

Pass the packaged checkpoint directory, containing `policy_manifest.json`, to the server. Loading checks the task/profile, input fields, action format, and file hashes. Run the [evaluator](../../docs/evaluation.md) in the environment for the selected simulator backend.

| Output | Location |
| --- | --- |
| Converted data | `<data root>/processed/pi05/<task>/<backend>/<profile>/<episodes>` |
| Training run | `<output root>/policy/pi05/<task>/<backend>/<profile>/<episodes>/<seed>/run` |

## Implementation details

Dataset metadata records the task, backend, profile, and asset. Optional FP32 EMA keeps inference weights separate from the online weights used to resume training. `optimization.ema_decay` defaults to `null` and `ema_rank` to `0`.

`runtime_env.sh` loads OpenPI and its client from the vendored source. `environment.yml` pins LeRobot, and `prepare_base.py` installs the upstream transformer patch into the dedicated environment. Keep this environment separate from other projects.

Full fine-tuning, GPU inference, and distributed EMA resume require external base weights and have not yet been validated. See the [test record](../../docs/validation.md) for the architecture and serving checks that have run.

Third-party licenses and source notices are included in this directory.
