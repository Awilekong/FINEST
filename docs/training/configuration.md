# Configuration

Runnable RL configuration follows one strict path convention:

```text
config/<task_id>/<backend>/<profile>/<mode>.yaml
```

`<backend>` is `sb3` or `mjlab`; `<mode>` is `environment`, `train`, or `eval`.
Every runnable profile directory must contain exactly these three files:

```text
environment.yaml
train.yaml
eval.yaml
```

## File ownership

- `environment.yaml` selects task mode, task, asset, cameras, controller,
  randomization, observation noise, wrench processing, safety, and rewards.
- `train.yaml` selects the backend training recipe, run directory, budget,
  checkpointing, and experiment logging.
- `eval.yaml` supplies both RL expert evaluation settings and the shared IL
  policy endpoint/evaluation settings used by its corresponding entry point.

Reusable task, reward, and backend recipes live under `config/_shared/`. A
profile composes them with Hydra defaults and keeps only experiment-specific
differences locally. For example:

```yaml
# @package _global_
defaults:
  - /_shared/environment@_global_
  - /_shared/tasks/regular_insert@_global_
  - /_shared/sb3/environment@_global_
  - _self_
```

## Resolve before running

`--resolve` prints the fully composed, schema-validated configuration and exits:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve

python -m script.rl.eval \
  --config config/regular_insert/mjlab/default/eval.yaml \
  --resolve
```

Resolution also checks that the directory task ID agrees with
`environment.task_id` and that the selected asset supports the task and
backend.

## Reproducibility rules

`task_mode` is part of the profile and must be either `insert_only` or
`grasp_then_insert`. Create another complete profile when the mode or experiment
semantics change; do not rely on an unrecorded command-line override. Keep
training values in YAML and preserve the resolved configuration and run
manifest with every checkpoint.
