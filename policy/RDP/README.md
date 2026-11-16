# FINEST Reactive Diffusion Policy

Dual RGB and Cartesian observations drive the slow latent policy; fresh wrist wrench drives the fast decoder at each control step. The public server returns one 7D action at a time, including the fixed profile gripper width for insert_only. Gripper clipping and continuous-insertion transitions are reported as diagnostics. AT and latent diffusion training remain separate stages.

The public workflow accepts all five task IDs (`regular_insert`, `connector_insert`,
`charger_insert`, `gear_insert`, `gear_assembly`) and `sb3/<profile>` or
`mjlab/<profile>`. `insert_only` is the release workflow; `grasp_then_insert` is
experimental. Interface coverage does not establish training quality or success rates.
No policy weights or demonstration datasets are bundled.

## Environment and storage

Run from the repository root. Create the named environment with an external Conda
manager; configure Conda's environment/package directories outside the checkout:

```bash
conda env create -f policy/RDP/environment.yml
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
bash policy/RDP/process_data.sh regular_insert sb3/default 300
bash policy/RDP/train.sh regular_insert sb3/default 300 0 0
bash policy/RDP/serve_policy.sh --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

The positional training arguments are task, backend/profile, episode count, seed,
and GPU ID. Set `CONDA_ENV` to override `finest-rdp`.
Use the root evaluation client in the environment for the selected simulator backend.
The checkpoint manifest verifies task/profile identity, observation requirements,
public action semantics and hashes of packaged files. A checkpoint is tied to its
training task; support for five tasks does not imply one checkpoint solves all five.

Data: `<data root>/processed/RDP/<task>/<backend>/<profile>/<episodes>`.
Runs: `<output root>/policy/RDP/<task>/<backend>/<profile>/<episodes>/<seed>/run`.

The native staged launcher also supports `train_rdp.sh --dataset-dir ... --run-dir ...`
with smoke/full mode and optional periodic evaluation. Packaged serving reads its
hashed `dataset_meta.json`, so the original training dataset need not be mounted.

See the third-party license and provenance notices in this policy directory.
