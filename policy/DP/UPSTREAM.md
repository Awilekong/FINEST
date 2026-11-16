# Diffusion Policy source record

The historical import was described as RoboTwin `policy/DP` copied from a user-provided `RoboTwin-main.zip`. Its original ZIP commit was not recorded. A content audit on 2026-11-16 established a reproducible upstream baseline:

- Repository: [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin).
- Pinned commit: `7a98861914e940e6802bbcd16cefdb578c396065`.
- Directory: `policy/DP/diffusion_policy`; Git tree `bac3d5306352ef10b720c0e248cfcbab20246b79`.
- Compared project snapshot: `archive/insertjoco/main`, commit `d9431550a9eb71416cb01de5cd022d578f0d1caf`.
- Result: 59 of the upstream's 60 files have identical Git blob hashes, no upstream file is omitted, and the one changed source file is `model/common/lr_scheduler.py`. That patch imports `Optional`/`Union` from `typing` and `Optimizer` from `torch.optim`; its function body is unchanged.
- Two additional files are local six-dimensional task configurations: `config/robot_dp_6.yaml` and `config/task/default_task_6.yaml`.

The adjacent [upstream_manifest.json](upstream_manifest.json) records every compared blob. This establishes an equivalent fixed baseline; it does not establish which commit produced the original ZIP.

## Release modifications

The outer FINEST wrapper owns conversion, training/deployment entrypoints, and public configuration. The vendored tree also contains explicit local adaptations:

- The scheduler import compatibility patch above.
- The six-dimensional FINEST task configurations.
- `dataset/robot_image_dataset.py`: discover available cameras, map dataset/model camera names, normalize each camera, convert training images to channels-first layout, and accept a final partial batch.
- `workspace/robotworkspace.py`: retain final partial batches and use a worker-compatible collator and loader options.

These adaptations mean the current vendored tree is not an unmodified upstream copy. The manifest records the historical comparison, while Git records subsequent release changes.

## Licenses

[LICENSE](LICENSE) is byte-identical to the [pinned RoboTwin MIT license](https://github.com/RoboTwin-Platform/RoboTwin/blob/7a98861914e940e6802bbcd16cefdb578c396065/LICENSE), copyright 2025 Tianxing Chen. Nested library notices under `diffusion_policy/` remain in place; upstream names and those notices are retained.
