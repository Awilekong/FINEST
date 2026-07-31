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

The deployable ACT v5 contract uses a 16D state:
`TCP xyz(3) + rotation6D(6) + processed wrist wrench(6) + gripper width(1)`.
The policy action remains the benchmark 7D
`delta EE pose(6) + absolute gripper width(1)`. Raw episodes keep their named
`eef_pos` and `eef_quat_wxyz` fields; rotation6D is derived inside ACT conversion
and serving so the platform data contract stays policy independent.
