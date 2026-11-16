# Installation

Use Python 3.11 and run commands from the repository root. Components own their environments; there is no root `pip install -e .`. Keep Conda environments outside the checkout.

## CPU/SB3

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m pip install -r envs/requirements-dev.txt
```

The explicit pip dependency list is `envs/requirements-cpu.txt`; the Conda recipe is the user-facing environment setup. The development list adds test and lint tools. A CPU smoke run does not validate MJLab or optional policy dependencies.

## GPU/MJLab

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda activate finest-mjlab
python -m script.setup.patch_mujoco_warp_epa_horizon
python -m script.setup.patch_mujoco_warp_epa_horizon --check
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml --resolve
```

Use the pinned MuJoCo/MJLab/Warp stack in this recipe and a CUDA-capable NVIDIA environment. The patch sets `MJ_MAX_EPAHORIZON=64` in the pinned `mujoco-warp==3.10.0.2`; the validation commands require it. Keep the CPU and GPU stacks independent. Check project setup instructions before using a different Warp version; a dependency change must rerun geometry and contact smoke tests.

## Imitation-learning policies

ACT, DP, RDP, ViTacFormer, and π0.5 each have a component environment at `policy/<policy>/environment.yml` (π0.5 uses `policy/pi05`). Create the environment for the policy you intend to run, then explicitly select it when using shell wrappers (`CONDA_ENV=<environment>`). The recipes include policy-specific conversion, training, and serving dependencies; ACT, DP, RDP, and ViTacFormer also include the CPU evaluator stack.

The five policy recipes and the MJLab recipe select `torch==2.12.1+cu126` and `torchvision==0.27.1+cu126` from the official CUDA 12.6 wheel index. Keep the `+cu126` suffix and index together: installing the unqualified PyPI build can select CUDA 13, which does not work with the validation server's NVIDIA 535 driver. Other hosts still need a driver compatible with their selected wheel runtime.

For CPU policy checks, generate a temporary recipe before installation so that Conda does not first download the CUDA stack. For example, from the repository root:

```bash
policy_recipe=policy/RDP/environment.yml
cpu_recipe=$(mktemp "${TMPDIR:-/tmp}/finest-policy-cpu.XXXXXX.yml")
sed -e 's@whl/cu126@whl/cpu@g' -e 's/+cu126/+cpu/g' \
  "$policy_recipe" > "$cpu_recipe"
conda env create -f "$cpu_recipe"
conda activate finest-rdp
rm "$cpu_recipe"
```

Choose the matching recipe and environment name for another policy. CPU training and serving also require selecting `device=cpu` in that policy's configuration or command. The recorded policy smoke runs used combined CPU environments with PyTorch 2.12.1, torchvision 0.27.1, and MuJoCo 3.4.0; each complete recipe has not been independently installed and validated from scratch. See [validation evidence](validation.md) for the scope of each run.

π0.5 pins a LeRobot source archive by commit. That revision requires Gymnasium 0.29.1, so keep its policy server in `finest-pi05` and run the CPU evaluator in `finest` (or the GPU evaluator in `finest-mjlab`) over the shared WebSocket protocol. Do not force Gymnasium 1.0 into the π0.5 environment or bypass the resolver with `--no-deps`. π0.5 additionally needs compatible external model weights. Missing weights are not repaired by a package installation or by changing manifest labels. The public release does not bundle those weights.

## Headless rendering and storage

Set `MUJOCO_GL=egl` on a configured EGL host. A machine without working EGL needs an appropriate headless OpenGL backend before rendering tests can pass. Record the renderer and device with smoke results.

Configure [runtime roots](runtime.md) before running collection/training or downloading model assets. On the managed server, use its storage-aware launcher and independent Conda environment; do not create `.venv` or `venv` inside the code repository.

## Documentation only

```bash
conda create -n finest-docs python=3.11 pip
conda activate finest-docs
python -m pip install -r docs/requirements.txt
python -m sphinx -nW --keep-going -b html docs /absolute/output/path/finest-docs
```

The documentation build imports no simulation modules. The repository contains one Sphinx documentation site, with English navigation and a Chinese guide; there is no separately maintained marketing website.
