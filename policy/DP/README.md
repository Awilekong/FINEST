# FINEST Diffusion Policy

DP uses front/wrist RGB and a 16-dimensional state: TCP position, rotation6D, wrist wrench, and gripper width. It predicts seven-dimensional actions. Schema V4 stores images in NHWC format; the loader supports partial batches and CPU runs with zero data-loader workers.

The adapter accepts all five task IDs (`regular_insert`, `connector_insert`, `charger_insert`, `gear_insert`, `gear_assembly`) with `sb3/<profile>` or `mjlab/<profile>`. Use `insert_only` for the standard workflow; `grasp_then_insert` is experimental. You will need a dataset and a task-specific checkpoint. Completed runtime checks are listed in [validation](../../docs/validation.md).

## Setup

Run commands from the repository root. Create the policy environment outside the checkout:

```bash
conda env create -f policy/DP/environment.yml
```

See [installation](../../docs/installation.md#policy-environments) for CUDA requirements and CPU-only options. Configure [data, model, output, and cache paths](../../docs/runtime.md) before starting. The launchers use the existing environment and do not install dependencies.

## Train and evaluate

First [collect demonstrations](../../docs/il_product_workflow.md#1-collect-demonstrations) from a trained RL expert, then convert the data, train, and start the policy service.

```bash
bash policy/DP/process_data.sh regular_insert sb3/default 300
bash policy/DP/train.sh regular_insert sb3/default 300 0 0
bash policy/DP/serve_policy.sh --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

Training arguments are task, backend/profile, episode count, seed, and GPU ID. Set `CONDA_ENV` to use an environment other than `finest-dp`.

Pass the packaged checkpoint directory, containing `policy_manifest.json`, to the server. Loading checks the task/profile, input fields, action format, and file hashes. Run the [evaluator](../../docs/evaluation.md) in the environment for the selected simulator backend.

| Output | Location |
| --- | --- |
| Converted data | `<data root>/processed/DP/<task>/<backend>/<profile>/<episodes>` |
| Training run | `<output root>/policy/DP/<task>/<backend>/<profile>/<episodes>/<seed>/run` |

Third-party licenses and source notices are included in this directory.
