# Codebase Overview

InsertJoco uses a repository-root platform layout. There is no `src/` wrapper
and no editable root package installation.

```text
assets/                     tracked MuJoCo assets and calibration inputs
benchmark/                  collection, contracts, protocol, and evaluation
config/                     composable task/backend/profile configuration
envs/                       environments, task catalog, controllers, RL backends
policy/                     policy-specific conversion, training, and serving
script/                     Python command entry points and diagnostics
test/                       pytest regression suite
docs/                       public and development documentation
```

## Runtime ownership

`envs/tasks/catalog.py` is the single registry for the five RL tasks. It maps a
task to its environment class, accepted asset families and shapes, action spec,
and supported backends. Task implementations live under
`envs/tasks/insertion/`.

`envs/rl/common/` owns profile discovery and shared contracts. `envs/rl/sb3/`
and `envs/rl/mjlab/` implement the CPU and GPU expert runtimes respectively.

`benchmark/` is deliberately policy-independent. It records raw episodes,
defines the online observation and action boundary, implements the WebSocket
transport, and owns post-training rollout and metrics.

Each directory under `policy/` owns model-specific conversion, training,
checkpoint packaging, preprocessing, and inference. A policy should not copy
the benchmark evaluator or collection loop.

## Configuration and outputs

A runnable profile has this shape:

```text
config/<task>/<backend>/<profile>/
├── environment.yaml
├── train.yaml
└── eval.yaml
```

Shared recipes live under `config/_shared/`; experiment values belong in YAML,
not hard-coded launch scripts. Generated arenas, datasets, checkpoints, videos,
logs, caches, and offline tracking runs are runtime outputs and must not be
committed.

See [Configuration](../training/configuration.md) for composition rules and
[Contracts](../reference/contracts.md) for the versioned platform boundaries.
