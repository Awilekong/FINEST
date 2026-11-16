# Contributing to FINEST

`main` is the maintained release branch. Use a short-lived feature branch for changes, open a pull request, and remove that branch after review and integration. The three release-preparation archive branches are read-only historical references, not development targets.

## Development boundaries

Keep environments, RL backends, collection/evaluation, and policy adapters separate. Task IDs and backend capabilities belong in `envs/tasks/catalog.py`. A runnable profile contains `environment.yaml`, `train.yaml`, and `eval.yaml`. Do not recreate a monolithic root package or restore old import-path aliases.

Use component Conda environments. Keep generated datasets, checkpoints, videos, logs, and caches outside Git and outside the checkout. Public documentation is English-first with a Chinese guide. Preserve upstream license files and avoid unrelated changes to vendored code.

## Before review

- Run tests appropriate to the change and record exact commands, environment, passed/failed/skipped counts, and any unavailable hardware.
- For task or asset changes, test construction/reset/step, finite observations and actions, termination, and controller/geometry contracts on the affected backend.
- For policy changes, test conversion, checkpoint identity, serving, and public action contracts. A mock service or tiny training run is not a performance benchmark.
- Build documentation with warnings treated as errors. Check that examples use current paths and schema names.
- Update `CHANGELOG.md` for public behavior changes. Do not silently replace regression baselines to make changed behavior pass.

```bash
python -m pip install -r envs/requirements-dev.txt
python -m pytest -q
ruff check benchmark envs policy script test finest_runtime.py
git diff --check
python -m sphinx -nW --keep-going -b html docs "$FINEST_OUTPUT_ROOT/docs/html"
```

Install `docs/requirements.txt` in a dedicated documentation environment before the last command. Full pytest collection may require multiple component environments; report those runs separately instead of hiding skips.

## Commits and pull requests

Use `<type>(<scope>): <summary>` with the existing Chinese project convention, for example `修复(评测): 校验策略动作维度`. Explain the user-visible problem, resulting behavior, affected contracts, and validation in the PR. One reviewer approval is the normal merge requirement.

Current release scope is [documented here](docs/release_scope.md). New task families or hardware integrations require a deliberate scope change; archived experiments are not automatically supported by the public release.
