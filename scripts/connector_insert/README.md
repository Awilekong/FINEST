# Connector formal experiment scripts

This directory contains launchers for USB-A and Type-C training lineages with
budgets of at least 5M steps. Generic train/eval entrypoints remain in the
parent `scripts/` directory.

| Script | Purpose |
| --- | --- |
| `run_single_arm_connector_gpu_v1_5m.sh` | Launch the historical MJLab GPU V1 USB-A and Type-C runs. |
| `run_single_arm_connector_cpu_reward_ablation.sh` | Launch the early CPU yaw-only V1 runs. |
| `run_single_arm_usb_a_pregrasp_action_penalty_cpu_5m.sh` | Launch the corrected-pregrasp P0/P1 comparison. |
| `run_single_arm_usb_a_p1_yaw_only_cpu_5m.sh` | Launch P1 with yaw reward and hidden actor orientation. |
| `run_single_arm_usb_a_tacinsert_t1_cpu_5m.sh` | Launch TacInsert-inspired T1. |
| `resume_single_arm_usb_a_tacinsert_t1_5m_to_20m.sh` | Resume a completed T1 5M run to 20M cumulative steps. |
| `chain_single_arm_usb_a_tacinsert_t1_20m.sh` | Wait for the T1 5M run and trigger its 20M continuation. |
| `make_connector_gpu_v1_report.py` | Rebuild the historical connector GPU V1 report. |

Resolved configurations are indexed under `configs/connector_insert/`.
Training outputs and periodic evaluations remain under
`docs/reports/rlscale1p5/`.
