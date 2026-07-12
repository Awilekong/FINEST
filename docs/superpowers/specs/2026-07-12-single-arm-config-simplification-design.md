# Single-Arm Configuration Simplification

## Goal

Reduce `configs/single_arm_insert/` to three clear YAML files and remove compatibility code tied to the historical C003 checkpoint workflow. Future training readability and configuration ownership take priority over evaluating or resuming pre-Hydra checkpoints.

## Configuration Layout

- `environment.yaml` owns task selection, cameras, controller and gripper settings, physics and safety profiles, reset randomization, visual and dynamics randomization, and observation noise.
- `train.yaml` composes `environment.yaml` and owns run naming, PPO training, policy architecture, normalization, checkpoints, evaluation videos, and WandB.
- `eval.yaml` composes `environment.yaml` and owns ordinary evaluation, matrix evaluation, controller sweep, diagnostics, and Phase E training options.

Hydra entrypoints use only `train` or `eval` as config names. Evaluation tools read their dedicated section from the unified evaluation configuration. Structured OmegaConf schemas remain strict so misspelled or obsolete keys fail early.

## Cleanup

Remove the `environment/`, `eval_video/`, `experiment/`, and `wandb/` config groups plus the standalone controller sweep, diagnostics, and matrix YAML files. Replace `best_c003` experiment and tag names with generic single-arm PPO names. Rename `scripts/train_single_arm_insert_best_c003.sh` to `scripts/train_single_arm_insert.sh` without a compatibility wrapper.

Evaluation accepts only the nested `params.yaml` produced by the current Hydra trainer. Remove legacy flat-parameter fallbacks and explicit legacy compatibility branches. Resume continues to require a current-format `params.yaml`, matching VecNormalize state, and WandB run ID.

## Documentation and Tests

Update README, workflow documentation, contributor guidance, changelog, and historical diagnostics notes where they describe current commands. Historical result paths may remain only when clearly identified as archival evidence.

Tests must assert the three-file layout, generic defaults, strict rejection of obsolete keys, unified evaluation composition, and current-format checkpoint loading. Existing environment noise, randomization, training, resume, WandB, evaluation, sweep, and diagnostics regression tests must continue to pass.

## Acceptance Criteria

1. `configs/single_arm_insert/` contains exactly three YAML files.
2. All five Hydra entrypoints resolve successfully using `train.yaml` or `eval.yaml`.
3. Active code and current documentation contain no `best_c003` reference or old training script name.
4. No legacy flat checkpoint parsing remains.
5. The single-arm regression suite, Ruff checks, shell syntax check, and `git diff --check` pass.
