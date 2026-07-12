# Repository Guidelines

## Project Structure & Module Organization

Core Python code lives in `dexjoco/dexjoco/`. MuJoCo environments, controllers, rendering, and XML assets are under `sim/`; task registration and policy-facing adapters are under `tasks/`; reusable training configuration and logging helpers are under `training/`. The single-arm workflow has exactly three configs in `configs/single_arm_insert/`: `environment.yaml`, `train.yaml`, and `eval.yaml`. Executable training, evaluation, diagnostics, conversion, and smoke-test scripts live in `scripts/`. Keep design notes and workflow documentation in `docs/`. The separate `dexjoco-data-converter/` package owns Zarr and LeRobot conversion code.

## Build, Test, and Development Commands

Create the supported environment with `conda env create -f environment-dexjoco.yaml`, then activate it with `conda activate forcejoco`. Install the main package for editable development with `pip install -e ./dexjoco`.

- `python scripts/test_insertjoco_contract.py`: validate registered task action, state, and image contracts.
- `python scripts/test_envs.py`: run a basic environment smoke test.
- `MUJOCO_GL=egl python scripts/test_headless_envs.py`: verify headless rendering.
- `pytest -q scripts/test_single_arm_insert_*.py`: run the single-arm RL regression suite.
- `python scripts/train_single_arm_insert_sb3.py --cfg job --resolve`: inspect the resolved Hydra training configuration without starting training.
- `bash scripts/train_single_arm_insert.sh`: start the configured single-arm PPO training workflow.
- `ruff check dexjoco/dexjoco scripts`: run Python static checks.

## Coding Style & Naming Conventions

Use four-space indentation, type annotations for new public functions, and concise comments only where behavior is non-obvious. Follow existing Python naming: `snake_case` for modules, functions, and variables; `PascalCase` for classes; `UPPER_SNAKE_CASE` for constants. Keep Hydra keys lowercase `snake_case`, and place experiment-specific values in YAML instead of adding shell-script flags. Run `ruff` and `git diff --check` before review.

## Testing Guidelines

Tests are executable pytest modules named `scripts/test_*.py`; test functions use `test_<behavior>`. Add focused regression coverage for changes to observations, reset randomization, controllers, rewards, checkpoint resume, or configuration validation. Use deterministic seeds and avoid requiring long training runs in tests.

## Commit & Pull Request Guidelines

Use the repository's Chinese commit format: `<类型>(<范围>): <摘要>`, for example `功能(训练): 添加观测噪声配置`. Keep commits scoped. Pull requests must explain what changed, why, verification commands, affected simulation/training behavior, and any `CHANGELOG.md` update. Link relevant issues and include external paths for evaluation evidence when useful. Never commit datasets, checkpoints, videos, training logs, caches, or WandB offline run directories.
