# Regular-shape formal experiment scripts

This directory contains launch and reporting scripts for the regular-shape
training lineages with budgets of at least 5M steps. Generic SB3 train/eval
entrypoints remain in the parent `scripts/` directory.

| Script | Purpose |
| --- | --- |
| `run_single_arm_main_ppo_round_circle2mm_20m.sh` | Launch upstream round and generated circle 2 mm runs. |
| `resume_single_arm_main_ppo_circle2mm_10m_to_20m.sh` | Resume the generated circle 2 mm run from 10M to 20M. |
| `run_single_arm_main_ppo_regular4_2mm_20m.sh` | Launch square, triangle, pentagon, and octagon 2 mm runs. |
| `resume_single_arm_main_ppo_regular4_2mm_remaining.sh` | Resume incomplete regular 2 mm runs. |
| `run_single_arm_main_ppo_circle_clearance_0p5_0p1_20m.sh` | Launch circle 0.5 and 0.1 mm step-noise runs. |
| `run_single_arm_circle_0p1mm_episode_noise_1_2mm_20m.sh` | Launch circle 0.1 mm episode-noise runs. |
| `eval_single_arm_circle_0p1mm_episode_noise_1_2mm_20m.sh` | Evaluate the two episode-noise runs. |
| `make_circle_clearance_rollout_comparison.py` | Plot the circle 2/0.5/0.1 mm rollout-success comparison. |
| `make_circle_0p1mm_episode_noise_comparison.py` | Compare 1/2 mm episode noise at 0.1 mm clearance. |
| `make_main_ppo_round_circle2mm_20m_report.py` | Rebuild the round/circle 2 mm report. |
| `make_main_ppo_regular4_2mm_20m_report.py` | Rebuild the four-shape 2 mm report. |
| `make_main_ppo_circle_clearance_0p5_0p1_20m_report.py` | Rebuild the circle clearance report. |
| `make_regular5_2mm_rollout_plots.py` | Rebuild per-shape and combined 2 mm rollout plots. |

Resolved configurations are indexed under
`configs/regular_shape_insert/`. Run outputs remain under
`docs/reports/rlscale1p5/`.
