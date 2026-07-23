# Connector insertion profiles

USB-A and Type-C share the `connector_insert` task. CPU profiles live under
`sb3/`; GPU-native profiles live under `mjlab/`.

```bash
python -m script.rl.train \
  --config task_config/connector_insert/sb3/usb_a_tacinsert_t1_step_noise_5m/train.yaml \
  --dry-run

python -m script.rl.train \
  --config task_config/connector_insert/mjlab/type_c_mjlab_5m/train.yaml \
  --dry-run
```
