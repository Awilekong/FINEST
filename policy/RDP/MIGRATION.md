# Server migration

Copy the complete `policy/RDP` directory. Do not copy the standalone RDP
repository.

Re-convert source demonstrations after migrating. Current RDP datasets require
the versioned `rdp_contract`, explicit `task_mode`, and `asset_sha256`; older
converted data without these fields is intentionally rejected.

The directory contains six groups:

- `process_data.*`, `conversion.py`, `contract.py`, and `configs/`: conversion;
- `validate_data.*`: converted-data validity audit;
- `train_rdp.sh`, `check_training.py`, and `training_status.py`: compact
  two-stage training launcher and status reporting;
- `reactive_runner.py`, `inference.py`, `deploy_policy.py`, and `serve_rdp.sh`:
  upstream-equivalent reactive decoding behind the InsertJoco policy protocol;
- `eval_rdp.*`, `eval_checkpoints_parallel.*`, and
  `watch_eval_checkpoints.py`: independent single-checkpoint evaluation,
  parallel saved-checkpoint comparison, and optional training-time checkpoint
  evaluation, with explicit opt-in when evaluation shares the training GPU;
- `rdp_training/`: the minimal upstream RDP training source, InsertJoco Hydra
  configs, dependency list, provenance, and license.

Do not copy generated directories such as `__pycache__`, datasets, outputs,
checkpoints, videos, WandB runs, or validation contact sheets as source code.

Evaluation also uses InsertJoco's existing `benchmark/`, `envs/`, `script/`,
and the selected fully resolved environment `params.yaml`; those are not
duplicated inside `policy/RDP`.
