# Wall Pivot Integration Notes

This page records how the wall-pivot work from `wall_pivot_xxxclean` is placed
in the current InsertJoco repository. It is documentation only; code, assets,
configs, tests, and scripts live in their normal repository locations.

## Branch

The integration branch is `wall-pivot-lym`.

## V1: SB3 Original Training Line

V1 is the original SB3 wall-pivot training line behind the current trained
policy package.

Repository placement:

- environment and task code: `envs/tasks/wall_pivot.py`
- MuJoCo assets: `assets/mujoco/wall_pivot/`
- runnable V1/SB3 profiles: `config/wall_pivot/V1/`
- SB3 training/evaluation entrypoints:
  - `script/rl/train_wall_pivot_sb3_legacy.py`
  - `script/rl/eval_wall_pivot_sb3_legacy.py`
- diagnostics and visualization:
  - `script/diagnose/check_wall_pivot_pose_action_contract.py`
  - `script/diagnose/check_wall_pivot_table_clearance.py`
  - `script/visualize/plot_wall_pivot_force_curve.py`
  - `script/visualize/record_wall_pivot_reset_randomization_demo.py`
- regression tests: `test/envs/test_wall_pivot_*.py`

Use V1 when reproducing or evaluating the existing SB3 wall-pivot policy.

## V2: MJLab Migration

V2 is the MJLab/MuJoCo-Warp migration of the V1 task. It has task state,
reward, reset randomization, assets, and curriculum profiles, but it has not
yet produced a validated trained policy.

Repository placement:

- MJLab task contract: `envs/rl/mjlab/wall_pivot_config.py`
- MJLab batched state/reward implementation:
  `envs/rl/mjlab/wall_pivot_state.py`
- V2/MJLab profiles: `config/wall_pivot/V2/`
- MJLab curriculum launcher:
  `script/rl/run_wall_pivot_mjlab_e53a_curriculum.sh`
- unified task registration and backend selection:
  - `envs/tasks/catalog.py`
  - `envs/rl/mjlab/config.py`
  - `envs/rl/mjlab/env.py`
  - `envs/rl/mjlab/task.py`
  - `envs/rl/mjlab/eval.py`
  - `script/visualize/render_single_arm_insert_mjlab.py`

Use V2 to continue the MJLab migration. It is wired into the repository layout,
but no validated V2-trained policy is available yet.

## Policy Outputs

The repository's `policy/` directory is for imitation-learning strategy code
and deployable IL checkpoints. It is not the place for SB3/MJLab expert RL
outputs; `policy/README.md` states that RL experts belong under `envs/rl/`.

The V1 policy package at
`E:\research_my_studio\bza_project\wall_pivot_policy_package_20260806` contains
SB3 expert outputs:

- `model.zip`
- `vecnormalize.pkl`

For local evaluation, copy each experiment directory to its matching ignored
run directory under `logs/wall_pivot_curriculum/`, for example:

```text
logs/wall_pivot_curriculum/exp_e53a_gap10_fast_xz080_from_e52a_500k/
|-- model.zip
`-- vecnormalize.pkl
```

For V2/MJLab, future policy outputs should stay under:

```text
logs/rl/mjlab/wall_pivot/<experiment>/<timestamp>/checkpoints/
```

The best MJLab checkpoint, once V2 is trained successfully, will usually be:

```text
logs/rl/mjlab/wall_pivot/<experiment>/<timestamp>/checkpoints/best_model.pt
```

`logs/`, checkpoint files, videos, datasets, WandB offline runs, and caches are
ignored by Git and should not be committed. If trained policy weights need to
be shared, use a release artifact or external storage and keep only the path,
hash, and evaluation notes in the repository.
