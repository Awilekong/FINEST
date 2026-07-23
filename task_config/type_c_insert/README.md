# Type-C insertion profiles

CPU and GPU-native profiles are separated by backend:

```bash
bash envs/rl/sb3/train.sh \
  task_config/type_c_insert/sb3/type_c_reward_v1_yaw_only_step_noise_5m/train.yaml \
  --dry-run

bash envs/rl/mjlab/train.sh \
  task_config/type_c_insert/mjlab/type_c_mjlab_5m/train.yaml \
  --dry-run
```
