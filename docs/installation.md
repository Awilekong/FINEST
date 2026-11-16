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
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml --resolve
```

Use the pinned MuJoCo/MJLab/Warp stack in this recipe and a CUDA-capable NVIDIA environment. Keep the CPU and GPU stacks independent. Check project setup instructions before using a different Warp version; a dependency change must rerun geometry and contact smoke tests.

## Imitation-learning policies

ACT has a component environment at `policy/ACT/environment.yml`. Each policy directory documents its own conversion, training, and serving dependencies. Explicitly select the corresponding Conda environment when using shell wrappers (`CONDA_ENV=<environment>`); do not assume that installing the CPU stack installs every policy model.

π0.5 additionally needs compatible external model weights. Missing weights are not repaired by a package installation or by changing manifest labels. The public release does not bundle those weights.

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
