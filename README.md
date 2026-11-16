# FINEST

FINEST is a MuJoCo platform for contact-rich precision insertion and assembly. It brings task assets, CPU/SB3 and GPU/MJLab experts, demonstration collection, imitation-learning adapters, and common evaluation into one repository.

[中文](README_zh.md) · [Documentation](docs/index.md) · [Release scope](docs/release_scope.md) · [Validation](docs/validation.md)

## Included in this release

- Five tasks: regular insertion, USB-A/Type-C connector insertion, charger insertion, gear insertion, and gear assembly.
- V3 regular/connector assets where available; CPU/SB3 and GPU/MJLab backends.
- Formal `insert_only` workflows; `grasp_then_insert` remains experimental.
- ACT, DP, RDP, visual-only ViTacFormer, and π0.5 policy adapters.
- Shared collection, policy serving, and evaluation contracts. Evaluation reports success, simulated elapsed time, and full-rollout processed wrist-force/torque peaks.

This is an engineering release. The [support matrix](docs/release_scope.md) describes the intended integration coverage; it is not a claim that every task/policy combination has achieved a measured success rate. Datasets, trained weights, and performance reproduction are not prerequisites for this release. Recorded validation and outstanding checks are listed separately.

## Start from a checkout

Run commands from the repository root. FINEST uses component environments and is not installed as an editable root package.

```bash
conda env create -f envs/environment.yml
conda activate finest
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

Set external locations before collecting data or training:

```bash
export FINEST_DATA_ROOT=/absolute/path/to/finest/data
export FINEST_MODEL_ROOT=/absolute/path/to/finest/models
export FINEST_OUTPUT_ROOT=/absolute/path/to/finest/outputs
export FINEST_CACHE_ROOT=/absolute/path/to/finest/cache
```

See [installation](docs/installation.md), [runtime paths](docs/runtime.md), and the [quickstart](docs/quickstart.md) for GPU environments and smoke checks. Training checkpoints must match the selected task, backend, profile, assets, and current FINEST contracts.

## Layout

| Directory | Responsibility |
| --- | --- |
| `assets/` | Versioned MuJoCo assets and metadata |
| `envs/` | Task catalog, environments, controllers, RL backends |
| `benchmark/` | Common collection, storage, policy protocol, evaluation |
| `policy/` | Model-specific conversion, training, serving adapters |
| `config/` | Task/backend/profile configuration triplets |
| `script/` | Training, evaluation, asset, and smoke entrypoints |
| `test/` | Regression and integration tests |
| `docs/` | English and Chinese Sphinx documentation |

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for code and asset provenance. The project's [MIT license](LICENSE) does not replace the licenses shipped with third-party components.
