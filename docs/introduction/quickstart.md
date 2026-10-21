# Quickstart

This quickstart validates an existing CPU/SB3 profile without starting a long
training job.

## 1. Create the base environment

```bash
conda env create -f envs/environment.yml
conda activate insertjoco
```

## 2. Smoke-test the environment

```bash
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
```

## 3. Resolve an RL profile

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve
```

The command prints the fully composed configuration and the selected profile.
It does not train a policy. The same entry point resolves an MJLab profile:

```bash
conda activate forcejoco-mjlab
python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml \
  --resolve
```

## 4. Explore another task

All five task IDs use the same launcher. Change only the profile path:

```bash
python -m script.rl.train \
  --config config/gear_assembly/sb3/default/train.yaml \
  --resolve
```

Each runnable profile directory contains exactly `environment.yaml`,
`train.yaml`, and `eval.yaml`. Profile composition fails early when the task,
asset, backend, or file layout is inconsistent.

## Next steps

- Review the [task catalog](../tasks/index.md) and
  [task modes](../tasks/task_modes.md).
- Learn how [RL backends](../training/rl_backends.md) and
  [profiles](../training/configuration.md) are organized.
- Collect demonstrations with the
  [data collection workflow](../benchmarking/data_collection.md).
- Train and evaluate one of the [policy baselines](../policies/index.md).
