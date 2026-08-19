# FTP-1 upstream provenance

The FTP-1 training implementation in this directory was migrated from:

- Repository: `/home/YongweiZhang/Github_Projects/ftp1-policy`
- Branch: `zyw-ftp1`
- Commit: `7a38e99c18f02c7ce1e129e6667043fa691b93cd`
- Commit date: `2026-08-02T03:13:45+00:00`

Included scope:

- `src/openpi` data, normalization, pose, tactile, model, shared, and training modules
- FTP-1 PyTorch trainer, training helpers, validation helpers, and common runtime
- Apache-2.0 and Gemma license files

Excluded as unrelated to InsertJoco fine-tuning:

- UniVTAC simulator and task code
- generic policy serving and websocket code
- OpenPI client examples, packaging metadata, CI, Docker, tests, caches, and checkpoints

The copied `src/openpi` Python files are kept byte-identical to the upstream
commit. `train_ftp1.py` only changes imports from the upstream `scripts.*`
layout to the integrated `policy.FTP.*` layout.

InsertJoco inference, UAS action conversion, and WebSocket serving are implemented
locally in `policy/FTP/` on top of the shared `benchmark` protocol; they are not
copies of the excluded upstream generic serving code.
