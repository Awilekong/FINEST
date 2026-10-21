<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/insertjoco-logo-dark.svg">
    <img src="docs/_static/brand/insertjoco-logo.svg" width="460" alt="InsertJoco logo">
  </picture>
</p>

<p align="center">
  A reproducible MuJoCo benchmark for contact-rich precision insertion and assembly.
</p>

<p align="center">
  <a href="https://awilekong.github.io/InsertJoco/">Website</a> ·
  <a href="https://awilekong.github.io/InsertJoco/docs/">Documentation</a> ·
  <a href="https://github.com/Awilekong/InsertJoco">GitHub</a> ·
  <a href="README_zh.md">中文</a>
</p>

<p align="center">
  <a href="https://github.com/Awilekong/InsertJoco/actions/workflows/docs.yml"><img src="https://github.com/Awilekong/InsertJoco/actions/workflows/docs.yml/badge.svg" alt="Website and documentation status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2F3A4A.svg" alt="MIT license"></a>
</p>

InsertJoco brings simulation environments, reinforcement-learning experts,
policy-independent data collection, imitation-learning baselines, and unified
evaluation into one repository-root platform. Its public contracts define
reproducible tasks, assets, observations, actions, checkpoints, and benchmark
results for the CPU/SB3 and GPU/MJLab backends.

## What is included

- Five benchmark tasks: `regular_insert`, `connector_insert`, `charger_insert`,
  `gear_insert`, and `gear_assembly`.
- CPU expert training with SB3 and GPU-vectorized expert training with MJLab.
- Profile-driven task modes, including insert-only and supported
  grasp-then-insert workflows.
- Policy-independent collection and evaluation with contact-aware metrics and
  failure attribution.
- Maintained integration boundaries for ACT, DP, RDP, ViTacFormer, and π0.5.

| Task | CPU / SB3 | GPU / MJLab |
| --- | :---: | :---: |
| Regular insertion | ✓ | ✓ |
| Connector insertion (USB-A and Type-C) | ✓ | ✓ |
| Charger insertion | ✓ | ✓ |
| Gear insertion | ✓ | ✓ |
| Gear assembly | ✓ | ✓ |

## Quickstart

Run all commands from the repository root. InsertJoco is not installed as an
editable root package.

```bash
git clone https://github.com/Awilekong/InsertJoco.git
cd InsertJoco
conda env create -f envs/environment.yml
conda activate insertjoco

# Resolve and validate one CPU profile without starting training.
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve

# Smoke-test the MuJoCo environment.
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
```

MJLab and ACT use their own environments:

```bash
conda env create -f envs/rl/mjlab/environment.yml
conda env create -f policy/ACT/environment.yml
```

Train or evaluate any task by selecting its three-file profile:

```bash
# CPU / SB3
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml

# GPU / MJLab
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml
python -m script.rl.eval \
  --config config/regular_insert/mjlab/default/eval.yaml
```

For installation, task and asset selection, expert data collection, policy
integration, and benchmark evaluation, see the
**[InsertJoco documentation](https://awilekong.github.io/InsertJoco/docs/)**.

## Repository layout

```text
assets/       MuJoCo assets and versioned asset metadata
envs/         Environments, task registry, controllers, and RL backends
benchmark/    Policy-independent collection, protocols, and evaluation
policy/       Imitation-learning strategies and private adapters
config/       Task/backend/profile configuration triplets
script/       Training, evaluation, diagnostics, assets, and smoke commands
test/         Focused pytest regression suites
docs/         Public documentation and internal engineering notes
```

Each runnable profile lives at `config/<task>/<backend>/<profile>/` and contains
exactly `environment.yaml`, `train.yaml`, and `eval.yaml`. Generated datasets,
checkpoints, videos, logs, caches, and WandB offline runs must remain outside Git.

## Development

```bash
pytest -q
ruff check benchmark envs policy script test
git diff --check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the collaboration and review
workflow. InsertJoco is released under the [MIT License](LICENSE).
