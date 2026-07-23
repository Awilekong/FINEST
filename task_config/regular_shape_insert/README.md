# Regular-shape insertion profiles

All regular-shape profiles use the SB3 backend and live under `sb3/<profile>/`.
Each profile owns `environment.yaml`, `train.yaml`, and `eval.yaml`.

```bash
bash envs/rl/sb3/train.sh \
  task_config/regular_shape_insert/sb3/circle_clearance_0p5mm_step_noise_4mm_20m/train.yaml \
  --dry-run
```

The default round task remains independent at
`task_config/single_arm_insert/sb3/default/`.

