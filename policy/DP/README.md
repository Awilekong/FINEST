# FINEST Diffusion Policy

Dual front/wrist RGB and a 16D Cartesian state (TCP position/rotation6D, wrist wrench, gripper). Schema V4 stores images as NHWC and returns 7D actions. Batched loading supports partial batches and zero-worker CPU runs. The earlier single-camera representation is not the release training default.

The public workflow accepts all five task IDs (`regular_insert`, `connector_insert`,
`charger_insert`, `gear_insert`, `gear_assembly`) and `sb3/<profile>` or
`mjlab/<profile>`. `insert_only` is the release workflow; `grasp_then_insert` is
experimental. Interface coverage does not establish training quality or success rates.
No policy weights or demonstration datasets are bundled.

## Environment and storage

Run from the repository root. Create the named environment with an external Conda
manager; configure Conda's environment/package directories outside the checkout:

```bash
conda env create -f policy/DP/environment.yml
```

The environment manifest is a dependency recipe, not a verified CUDA deployment.
Select a PyTorch build compatible with the machine before training if necessary.
Launchers never install dependencies and never create `.venv`.
`FINEST_DATA_ROOT`, `FINEST_MODEL_ROOT`, `FINEST_OUTPUT_ROOT`, `FINEST_CACHE_ROOT`
select external project directories. Otherwise the shared `DATA_ROOT`, `MODEL_ROOT`,
`OUTPUT_ROOT` and XDG/home defaults are used by `finest_runtime.py`.
Config files use explicit `${finest_path:data}`, `${finest_path:models}`,
`${finest_path:outputs}` interpolation. Pretrained weights belong under the model
root; conversions and runs belong under the data/output roots.

## Public workflow

Collect raw demonstrations using the root collection workflow first, then:

```bash
bash policy/DP/process_data.sh regular_insert sb3/default 300
bash policy/DP/train.sh regular_insert sb3/default 300 0 0
bash policy/DP/serve_policy.sh --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

The positional training arguments are task, backend/profile, episode count, seed,
and GPU ID. Set `CONDA_ENV` to override `finest-dp`.
Use the root evaluation client in the environment for the selected simulator backend.
The checkpoint manifest verifies task/profile identity, observation requirements,
public action semantics and hashes of packaged files. A checkpoint is tied to its
training task; support for five tasks does not imply one checkpoint solves all five.

Data: `<data root>/processed/DP/<task>/<backend>/<profile>/<episodes>`.
Runs: `<output root>/policy/DP/<task>/<backend>/<profile>/<episodes>/<seed>/run`.

See the third-party license and provenance notices in this policy directory.
