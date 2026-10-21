# Adding Tasks

First decide whether the new geometry changes task semantics. If observation,
reward, success, and termination behavior already match a registered task, add
an asset variant. Create a new task ID only when one or more of those behaviors
must materially differ.

## Prefer an asset variant

1. Add the versioned XML, metadata, meshes, and materials under
   `assets/mujoco/insertjoco_assets/<asset_id>/`.
2. Declare the correct family, shape, backend and arm capabilities, runtime
   names, symmetry, and calibration.
3. Validate the asset through the existing task catalog on every declared
   backend.
4. Add construction, fixed-seed reset, fingerprint, and geometry-boundary
   tests.
5. Add a complete three-file profile only when training or evaluation needs
   different experiment configuration.

Do not add `if asset_id == ...` routing to a trainer, evaluator, or generic
environment when catalog compatibility can express the relationship.

## Add a task semantic

For a genuinely new task:

1. Add a frozen task-metrics dataclass that extends the common insertion
   metrics where appropriate.
2. Add an environment class under `envs/tasks/insertion/`, inheriting the
   closest insertion base.
3. Implement only the task-specific hooks for model handles, post-reset state,
   metrics, success, extra observations, diagnostics, reward aliases, and test
   poses.
4. Register exactly one `TaskSpec` in `envs/tasks/catalog.py`, including task
   variant, family, environment class, asset compatibility, action spec, and
   supported backends.
5. Add shared task/reward recipes and complete runnable profiles under
   `config/`.
6. Extend benchmark metric task registration and manifest/contract goldens when
   the new task participates in the common insertion evaluator.

Insertion base classes own reset, step, imitation execution, controller,
observation assembly, reward, info, and safety lifecycles. Do not replace these
methods from a task subclass.

## Backend and test requirements

CPU is the reference environment. MJLab support requires a separate Torch
implementation and cannot be inferred from CPU support. Add parity tests for
geometry metrics, action scaling, observation order, randomization, reward,
success boundaries, and safety behavior.

At minimum, cover legal and illegal task/asset/backend combinations,
deterministic reset, a fixed action sequence, extra observation shape and order,
both sides of every success threshold, profile composition, run manifest, and
the shared `--resolve` entry point. Include a tiny CPU update and, when MJLab is
declared, one short GPU iteration rather than a full training run.

```bash
MUJOCO_GL=egl pytest -q test/envs test/benchmark
ruff check benchmark envs policy script test
git diff --check
```
