# Connector formal RL configurations

This directory contains only USB-A and Type-C training lineages with a
requested/cumulative budget of at least 5M environment steps. Diagnostics,
collision checks, smoke tests, and throughput-only jobs are excluded.

Each experiment is split into `environment.yaml`, `train.yaml`, and
`eval.yaml`. The first comment in each file points to the exact resolved run
configuration from which it was produced.

## CPU MuJoCo + SB3

| Configuration directory | Main difference | Budget |
| --- | --- | ---: |
| `usb_a_reward_v1_yaw_only_step_noise_5m/` | Early V1 + Gaussian yaw-only | 5M |
| `type_c_reward_v1_yaw_only_step_noise_5m/` | Early V1 + Gaussian yaw-only | 5M |
| `usb_a_reward_v1_pregrasp_p0_step_noise_20m/` | Corrected pregrasp, P0 penalties; 5M + active 15M resume | 20M target |
| `usb_a_reward_v1_pregrasp_p1_step_noise_5m/` | Corrected pregrasp, action penalty 0.15 | 5M |
| `usb_a_reward_v1_p1_yaw_only_hidden_orientation_step_noise_5m/` | P1 + Gaussian yaw, actor relative quaternion disabled | 5M |
| `usb_a_tacinsert_t1_step_noise_5m/` | P0 + relative quaternion + squashing yaw + yaw gates | 5M |

These directories use the same Hydra layout as `configs/single_arm_insert` and
can be loaded with `--config-dir <experiment-directory> --config-name train`
or `--config-name eval`.

## Historical MJLab GPU V1

| Configuration directory | Asset | Budget |
| --- | --- | ---: |
| `usb_a_reward_v1_mjlab_gpu_5m/` | USB-A | 5M |
| `type_c_reward_v1_mjlab_gpu_5m/` | Type-C | 5M |

The two MJLab directories are exact snapshots from the 2026-07-18 GPU runs.
Their `train.yaml` composes `environment.yaml` and `eval.yaml` using the MJLab
configuration contract that existed at that time. The latest pulled main has a
new MJLab product schema, so these historical snapshots should not be silently
rewritten or passed to the current launcher without an explicit migration.

Formal connector launchers are under `scripts/connector_insert/`. Training
outputs and periodic front/wrist videos remain in `docs/reports/rlscale1p5/`.
