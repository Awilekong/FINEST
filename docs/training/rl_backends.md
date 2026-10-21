# RL Backends

The task catalog exposes two backend IDs. They share task and asset identity but
use separate runtimes and checkpoint formats.

| Profile directory | Catalog backend | Simulation | Typical checkpoint |
| --- | --- | --- | --- |
| `sb3` | `cpu_sb3` | CPU MuJoCo with SB3 | `.zip`, with params and VecNormalize state |
| `mjlab` | `mjlab` | GPU-parallel MJLab/MuJoCo Warp | `.pt`, with embedded run configuration |

Both backends support all five registered tasks. A CPU/SB3 checkpoint is not
adapted into MJLab, and an MJLab checkpoint is not loaded into SB3. Collection
selects its runtime from the expert checkpoint and verifies that it agrees with
the run manifest.

## CPU/SB3

SB3 uses the base environment and is the reference NumPy environment
implementation. “CPU” describes simulation; the learner device remains a
profile setting.

```bash
conda activate insertjoco
python -m script.rl.train \
  --config config/charger_insert/sb3/default/train.yaml \
  --resolve
```

## GPU/MJLab

MJLab uses its own environment and parallel Torch implementation. Validate the
profile before allocating a long GPU run:

```bash
conda activate forcejoco-mjlab
python -m script.rl.train \
  --config config/gear_insert/mjlab/default/train.yaml \
  --resolve
```

Supporting a task on MJLab requires explicit Torch-side geometry, reward,
success, reset, and observation behavior plus CPU/MJLab parity tests. Catalog
support is not inferred merely because the CPU environment exists.

## Shared guarantees

Backend-neutral insertion contracts define action indices, observation order,
controller values, safety boundaries, and related constants. Profiles are still
backend-specific, and exact numeric trajectories need not be bit-identical.
Compare identities and tested semantics rather than moving checkpoints between
backends.
