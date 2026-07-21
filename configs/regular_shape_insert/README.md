# Regular-shape formal RL configurations

Only formal training lineages with a cumulative/requested budget of at least
5M environment steps are stored here. Smoke tests, validation runs, throughput
benchmarks, and 100K pilots are intentionally excluded.

Each experiment directory contains:

- `environment.yaml`: asset, controller, grasp, reward, reset randomization,
  observation noise, and wrench settings.
- `train.yaml`: PPO, policy, normalization, checkpoint, periodic evaluation,
  WandB, seed, environment count, and run provenance.
- `eval.yaml`: deterministic post-training evaluation and video settings.

The YAML files were split from the corresponding run's resolved `params.yaml`.
They preserve the settings actually used, including final resume-segment
settings. The source run is recorded in the first comment of every file.

| Configuration directory | Asset/task | Budget |
| --- | --- | ---: |
| `original_round_step_noise_4mm_20m/` | Upstream round baseline | 20M |
| `circle_clearance_2mm_step_noise_4mm_20m/` | Circle, 2 mm | 20M |
| `square_clearance_2mm_step_noise_4mm_20m/` | Square, 2 mm | 20M |
| `triangle_clearance_2mm_step_noise_4mm_20m/` | Upright triangle, 2 mm | 20M |
| `pentagon_clearance_2mm_step_noise_4mm_20m/` | Pentagon, 2 mm | 20M |
| `octagon_clearance_2mm_step_noise_4mm_20m/` | Octagon, 2 mm | 20M |
| `circle_clearance_0p5mm_step_noise_4mm_20m/` | Circle, 0.5 mm | 20M |
| `circle_clearance_0p1mm_step_noise_4mm_20m/` | Circle, 0.1 mm | 20M |
| `circle_clearance_0p1mm_episode_noise_1mm_20m/` | Circle, 0.1 mm; 1 mm episode bias | 20M |
| `circle_clearance_0p1mm_episode_noise_2mm_20m/` | Circle, 0.1 mm; 2 mm episode bias | 20M |

For the SB3 configurations, Hydra can read a directory directly:

```bash
python scripts/train_single_arm_insert_sb3.py \
  --config-dir configs/regular_shape_insert/circle_clearance_0p5mm_step_noise_4mm_20m \
  --config-name train \
  experiment.name=new_name run.dir=/path/to/new/run run.resume=false
```

The original multi-policy and resume launchers are under
`scripts/regular_shape_insert/`. Completed run directories remain under
`docs/reports/rlscale1p5/`; configuration files are provenance records, not a
reason to overwrite those runs.
