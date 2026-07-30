# Vendored OpenPI

This directory contains the OpenPI code required by InsertJoco's π0.5 data
conversion, checkpoint conversion, normalization, and PyTorch training paths.

- Upstream: <https://github.com/Physical-Intelligence/openpi>
- Revision: `15a9616a00943ada6c20a0f158e3adb39df2ccac`
- License: Apache-2.0; see `LICENSE` and `LICENSE_GEMMA.txt`

Vendored upstream paths:

- `src/openpi/`
- `packages/openpi-client/`
- `scripts/train_pytorch.py`
- `scripts/compute_norm_stats.py`
- `examples/convert_jax_model_to_pytorch.py`
- `pyproject.toml` and `uv.lock`

The large upstream simulation submodules, Git history, datasets, checkpoints,
and virtual environment are intentionally excluded. InsertJoco-specific
adapters and checkpoint behavior remain outside this directory under
`policy/pi05/`.
