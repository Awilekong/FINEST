# Wall pivot profiles

`wall_pivot` is a non-prehensile Panda manipulation task where the gripper uses
MuJoCo contact dynamics and OSC control to pivot a rectangular block against a
wall. Runnable profiles live under `V1/<profile>/` and `V2/<profile>/`, and every profile
contains `environment.yaml`, `train.yaml`, and `eval.yaml`.

The curated SB3 profiles keep only the main successful curriculum checkpoints:

- `e48d`: wall-contact pivoting with box yaw randomization.
- `e51d`: faster x/z action scale with reduced force target.
- `e52a`: wall-gap randomization baseline.
- `e53a`: faster E52A variant used as the current main profile.

The V2/MJLab profile is an experimental GPU-native migration:

- `V2/default`: E53A-style wall-contact pivoting profile for MJLab/RSL-RL.
- `V2/e53a_like`: curriculum profile matching the late SB3 E53A lineage.

```bash
python -m script.rl.train \
  --config config/wall_pivot/V1/e53a/train.yaml \
  --dry-run

python -m script.rl.train \
  --config config/wall_pivot/V1/e53a/train.yaml
```

Policy observations use robot state, end-effector state, wrist wrench, and the
configured object-state inputs. Training rewards may use simulator-only task
signals such as block angle, wall gap, lateral drift, force limit, edge margin,
and success state.

Training outputs, checkpoints, VecNormalize files, videos, and force plots are
written under `logs/` by default and are not committed to git.

MJLab training requires the MJLab runtime environment from
`envs/rl/mjlab/environment.yml`. V2 has not yet produced a validated trained
policy. The MJLab profile is registered with the task catalog and environment
factory on the `wall-pivot-lym` integration branch, so the unified train
entrypoint can resolve it before launching real training.
