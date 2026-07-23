# USB-A insertion profiles

CPU profiles live under `sb3/`; the GPU-native profile lives under `mjlab/`.

```bash
bash envs/rl/sb3/train.sh \
  task_config/usb_a_insert/sb3/usb_a_tacinsert_t1_step_noise_5m/train.yaml \
  --dry-run

bash envs/rl/mjlab/train.sh \
  task_config/usb_a_insert/mjlab/usb_a_mjlab_5m/train.yaml \
  --dry-run
```

