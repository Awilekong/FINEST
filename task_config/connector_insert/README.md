# Connector insertion profiles

USB-A and Type-C share the `connector_insert` task. CPU profiles live under
`sb3/`; GPU-native profiles live under `mjlab/`.

```bash
python -m script.rl.train \
  --config task_config/connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m/train.yaml \
  --dry-run

python -m script.rl.train \
  --config task_config/connector_insert/mjlab/type_c_phase_episode_noise_5deg_5m/train.yaml \
  --dry-run

python -m script.rl.train \
  --config task_config/connector_insert/mjlab/type_c_state_reward_phase_noise_0deg_5m/train.yaml \
  --dry-run
```

`phase_episode_noise_5deg` 用于带相位观测偏置的鲁棒性实验；
`state_reward_phase_noise_0deg` 用于先复现历史状态奖励的可学习性基线。
