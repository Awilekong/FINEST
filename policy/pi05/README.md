# FINEST π0.5 visual baseline

Front/wrist RGB and a task prompt are the only conditioning inputs. The OpenPI state tensor is zero-filled and discrete_state_input must be false. Dataset identities bind task, backend, profile and asset; they are not fixed to the historical circle experiment. Optional FP32 EMA keeps inference weights separate from online weights for resume; optimization.ema_decay defaults to null and ema_rank to 0.

The public workflow accepts all five task IDs (`regular_insert`, `connector_insert`,
`charger_insert`, `gear_insert`, `gear_assembly`) and `sb3/<profile>` or
`mjlab/<profile>`. `insert_only` is the release workflow; `grasp_then_insert` is
experimental. Interface coverage does not establish training quality or success rates.
No policy weights or demonstration datasets are bundled.

## Environment and storage

Run from the repository root. Create the named environment with an external Conda
manager; configure Conda's environment/package directories outside the checkout:

```bash
conda env create -f policy/pi05/environment.yml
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
bash policy/pi05/process_data.sh regular_insert sb3/default 300
bash policy/pi05/compute_norm_stats.sh --task regular_insert --profile sb3/default --episodes 300
bash policy/pi05/train.sh regular_insert sb3/default 300 0 0
bash policy/pi05/serve_policy.sh --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

The positional training arguments are task, backend/profile, episode count, seed,
and GPU ID. Set `PI05_CONDA_ENV` to override `finest-pi05`.
Use the root evaluation client in the environment for the selected simulator backend.
The checkpoint manifest verifies task/profile identity, observation requirements,
public action semantics and hashes of packaged files. A checkpoint is tied to its
training task; support for five tasks does not imply one checkpoint solves all five.

Data: `<data root>/processed/pi05/<task>/<backend>/<profile>/<episodes>`.
Runs: `<output root>/policy/pi05/<task>/<backend>/<profile>/<episodes>/<seed>/run`.

Before training, run `bash policy/pi05/prepare_base.sh` to prepare the upstream
base model in the configured model root. This is an explicit large download; check
storage and GPU memory first. Run normalization statistics with
`bash policy/pi05/compute_norm_stats.sh --task regular_insert --profile sb3/default --episodes 300`
for the converted dataset. OpenPI and its client are loaded from the vendored source by
`runtime_env.sh`; LeRobot is pinned in `environment.yml`.

The upstream transformer patch is installed into the dedicated environment by
`prepare_base.py`. Keep this environment separate from other projects. Full π0.5
training, GPU inference and EMA distributed resume require the external model and
have not been validated by the source contract tests.

See the third-party license and provenance notices in this policy directory.
