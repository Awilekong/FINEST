# Installation

InsertJoco is a repository-root platform, not a single installable Python
package. Run commands from the repository root and do not use
`pip install -e .`.

## Base environment

The base Python 3.11 environment contains the CPU MuJoCo runtime, SB3 expert
stack, shared benchmark code, and common development tools.

```bash
conda env create -f envs/environment.yml
conda activate insertjoco
```

For headless rendering, select EGL before launching MuJoCo:

```bash
export MUJOCO_GL=egl
python -m script.smoke.smoke_insertjoco_asset_env
```

## MJLab environment

MJLab has a separate environment because it owns a CUDA-oriented MuJoCo Warp
stack and its pinned dependencies.

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda activate forcejoco-mjlab
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml \
  --resolve
```

`--resolve` composes and validates the profile without starting training.
Working GPU drivers and a CUDA device compatible with the pinned PyTorch stack
are required for an actual MJLab rollout.

## Policy environments

Policy implementations own their model dependencies. ACT provides a dedicated
environment file:

```bash
conda env create -f policy/ACT/environment.yml
```

Consult the README inside the selected baseline directory before training
ACT, DP, RDP, ViTacFormer, or π0.5. Their conversion and serving processes can
run separately from the simulator, connected by the shared WebSocket protocol.

Some repository shell wrappers default to the historical environment name
`forcejoco`. If the base environment was created with its declared name
`insertjoco`, set the wrapper variable explicitly:

```bash
CPU_CONDA_ENV=insertjoco bash collect_data.sh \
  regular_insert sb3/default 0 \
  --checkpoint /path/to/expert.zip

CONDA_ENV=insertjoco bash eval_policy.sh \
  regular_insert sb3/default 200000 \
  --validate-config
```

## Verify the checkout

```bash
MUJOCO_GL=egl pytest -q
ruff check benchmark envs policy script test
git diff --check
```

The full test suite is the most complete check. For a faster first pass, use
the smoke command above and resolve one profile for each backend.
