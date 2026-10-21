# Contributing

Contributions should preserve the repository-root platform boundaries and make
behavioral changes explicit in configuration, contracts, and tests.

## Development conventions

- Run commands from the repository root; do not add an editable root package,
  `src/` wrapper, or compatibility filesystem alias.
- Use four-space indentation, type annotations for new public functions,
  `snake_case` names, `PascalCase` classes, and `UPPER_SNAKE_CASE` constants.
- Keep Hydra keys lowercase `snake_case` and experiment values in YAML.
- Add focused deterministic pytest coverage under the matching `test/`
  subsystem; avoid long training jobs in regression tests.
- Keep generated arenas, datasets, checkpoints, videos, logs, caches, and
  offline tracking runs out of Git.

## Before review

Run the checks appropriate to the change, then the repository-wide baseline:

```bash
MUJOCO_GL=egl pytest -q
ruff check benchmark envs policy script test
git diff --check
```

Documentation changes should also build with warnings treated as errors:

```bash
python -m sphinx -nW --keep-going -b html docs docs/_build/html
```

Commits use the Chinese format `<类型>(<范围>): <摘要>`, for example
`功能(训练): 添加观测噪声配置`. Pull requests should explain what changed,
why, verification commands, affected simulation or training behavior, and any
changelog entry.

For environment extensions, begin with [Adding Tasks](adding_tasks.md). For a
new model family, use [Custom Policy](../policies/custom_policy.md).
