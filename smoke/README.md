# Smoke

Runtime smoke checks for training and data-collection paths. Task-level smoke
pipelines live in `script/smoke/`.

| Script | Purpose |
| --- | --- |
| `pi05_rl_collection_smoke.sh` | collect one successful SB3 expert episode and validate the π0.5 raw-data contract |
| `check_pi05_raw_dataset.py` | validate metadata, state/action alignment, EMA actions, stable success, and video frame counts |
| `pi05_lerobot_conversion_smoke.sh` | convert two raw episodes with the pinned openpi/LeRobot writer and validate the training-data contract |
| `check_pi05_lerobot_dataset.py` | compare every converted state/action with raw data and validate task lookup, images, indices, timestamps, and action horizon |
| `pi05_openpi_training_smoke.sh` | prepare PyTorch π0.5, validate normalized OpenPI batches, and run 10 full-parameter DDP optimizer steps on two GPUs |
| `check_pi05_openpi_training_batch.py` | validate state/action padding, discrete-state tokens, image tensors, and masks at the model boundary |
| `check_pi05_training_checkpoint.py` | validate atomic checkpoint steps, metadata, optimizer state, and bundled norm stats |

```bash
bash smoke/pi05_rl_collection_smoke.sh
bash smoke/pi05_lerobot_conversion_smoke.sh
bash smoke/pi05_openpi_training_smoke.sh
```

Runs land in `smoke/runs/` (ignored by Git).
