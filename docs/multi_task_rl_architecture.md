# Platform and RL architecture

The repository is a root-level platform. `envs/` owns simulation and expert learning; `benchmark/` owns policy-independent collection and evaluation; `policy/` owns model-specific preprocessing, training, and action execution.

## Task selection

`envs/tasks/catalog.py` maps the five public task IDs to environment classes, accepted asset families, default assets, backend support, and action specifications. A task/backend/profile selects three files:

```text
config/<task>/<backend>/<profile>/environment.yaml
config/<task>/<backend>/<profile>/train.yaml
config/<task>/<backend>/<profile>/eval.yaml
```

Shared recipes live under `config/_shared/`. Resolve the configuration before launching a job. Task mode belongs to the profile, not an ad hoc evaluator override.

## Backends

CPU/SB3 and GPU/MJLab share task identity and public contracts but have separate simulation/training stacks and checkpoints. Collection reads the expert run manifest to choose the correct runtime. A checkpoint from one backend is not adapted silently to the other.

CPU and GPU observations, randomization, reset geometry, reward semantics, and success conditions need explicit parity tests. Identical task names do not establish numerical equivalence or equal performance.

## Assets and artifacts

Maintained profiles use V3 for the seven regular/connector 0.5 mm assets where replacements exist; other clearances retain their existing version. Geometry identities and resolved environment configurations are recorded with artifacts. Specialized charger and gear assets keep their own versions. Regenerating assets or changing control semantics requires revalidation; do not relabel historical weights as compatible.

Generated arenas and experiment artifacts use [runtime roots](runtime.md). Tracked source assets remain in `assets/`. The release uses `main` as the maintained integration line; branch provenance is recorded in the [consolidation ledger](provenance.md).
