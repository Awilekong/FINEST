# ACT policy

This package is the complete ACT policy unit for InsertJoco:

- `conversion.py`: benchmark raw episodes to ACT HDF5 conversion.
- `process_data.py`, `process_data.sh`: ACT-specific conversion command.
- `training.py`, `data.py`, `checkpoint.py`: ACT training pipeline.
- `train.py`, `train.sh`: ACT-specific training command.
- `inference.py`, `deploy_policy.py`, `deploy_policy.sh`: ACT input mapping,
  inference and model server built on the benchmark WebSocket transport.
- `configs/`: ACT processing and training configuration.
- `deploy_policy.yaml`: deployment, input, and action-execution configuration.
- `robotwin_adapter.py`: configuration-only bridge to the upstream model.
- `third_party/robotwin/ACT/`: unmodified RoboTwin ACT source.

Collection and evaluation rollouts intentionally live in `benchmark`.
