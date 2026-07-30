# Repository Guidelines

## Development Host & Environment Paths

Agent and IDE processes on the current development host run with `USER=root`
and `HOME=/root`. These values describe only the process account; `/root` must
not be used for project-managed Python environments.

All Conda environments, uv executables, uv-managed Python interpreters, virtual
environments, dependency caches, and other project environment artifacts must
be created under `/home/YongweiZhang` or one of its subdirectories. Never
install a project Python environment under `/root`. Do not use `~` or
`${HOME}` to derive environment paths because they resolve to `/root` in the
current runtime. Use repository-relative paths when appropriate; when an
absolute path is required, root it explicitly under `/home/YongweiZhang`.

## Project Structure & Module Organization

InsertJoco follows a RoboTwin-style repository-root platform layout. MuJoCo assets
live in `assets/`; environments, task registration, controllers, and RL expert
backends live in `envs/`; policy-independent collection and evaluation live in
`benchmark/`; imitation-learning strategies live in `policy/`. Configurations use
`task_config/<task>/<backend>/<profile>/` and each runnable profile contains exactly
`environment.yaml`, `train.yaml`, and `eval.yaml`. Commands live in `script/`, tests
in `test/`, and design notes in `docs/`. Do not reintroduce `src/`, a monolithic
installable package, or compatibility filesystem aliases.

## Build, Test, and Development Commands

Create the base environment with `conda env create -f envs/environment.yml`.
MJLab and ACT own `envs/rl/mjlab/environment.yml` and
`policy/ACT/environment.yml`. Run commands from the repository root; there is no
editable root package installation.

- `pytest -q`: run the repository regression suite (`pytest.ini` limits collection to `test/`).
- `MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env`: run an environment smoke test.
- `python -m script.rl.train --config task_config/regular_insert/sb3/default/train.yaml --resolve`: resolve and validate an SB3 profile.
- `python -m script.rl.train --config task_config/regular_insert/mjlab/default/train.yaml --resolve`: resolve and validate an MJLab profile.
- `bash collect_data.sh --config task_config/benchmark/collect.yaml`: collect benchmark episodes.
- `ruff check benchmark envs policy script test`: run Python static checks.

## Coding Style & Naming Conventions

Use four-space indentation, type annotations for new public functions, and concise
comments only where behavior is non-obvious. Use `snake_case` for modules,
functions, and variables; `PascalCase` for classes; and `UPPER_SNAKE_CASE` for
constants. Keep Hydra keys lowercase `snake_case`, and put experiment values in
YAML. Run Ruff and `git diff --check` before review.

## Testing Guidelines

Tests are pytest modules named `test_*.py` under `test/benchmark`, `test/envs`,
`test/policy`, or `test/script`. Add focused regression coverage for observations,
reset randomization, controllers, rewards, checkpoint resume, configuration
validation, and platform boundaries. Use deterministic seeds and avoid long
training runs.

## Commit & Pull Request Guidelines

Use the Chinese commit format `<类型>(<范围>): <摘要>`, for example
`功能(训练): 添加观测噪声配置`. Keep commits scoped. Pull requests must explain
what changed, why, verification commands, affected simulation/training behavior,
and any `CHANGELOG.md` update. Never commit datasets, checkpoints, videos,
training logs, caches, or WandB offline runs.
