# InsertJoco Scripts

The active benchmark uses the RL-scale 1.5 V2 asset specification:

```text
configs/assets/asset_spec_rlscale1p5.yaml
```

The older 4.5-scale display assets are not part of the current RL workflow.
All asset-tool defaults below target the 1.5-scale V2 assets.

## Formal RL experiments

- `regular_shape_insert/`: formal regular-shape launchers and plots.
- `connector_insert/`: formal USB-A and Type-C launchers.
- `train_single_arm_insert_sb3.py`: CPU MuJoCo simulation with an SB3 policy
  update on CPU or CUDA.
- `eval_single_arm_insert_sb3.py`: deterministic checkpoint evaluation and
  front/wrist videos.
- `train_single_arm_insert_mjlab.py`: MJLab GPU simulation training entrypoint.
- `eval_single_arm_insert_mjlab.py`: MJLab checkpoint evaluation.

The corresponding resolved experiment configurations are under
`configs/regular_shape_insert/` and `configs/connector_insert/`.

## Asset generation

`generate_insert_assets.py` is the shared implementation. The recommended
entrypoint is `generate_insert_assets_rectangular_fixture.py`, which fixes the
socket visual strategy to a rectangular fixture and defaults to the V2 suffix.

Generate all 35 regular variants:

```bash
conda run --no-capture-output -n insertjoco-rl-py311-cu121 python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_regular \
  --all-clearances
```

Generate the two fixed-clearance connectors:

```bash
conda run --no-capture-output -n insertjoco-rl-py311-cu121 python \
  scripts/generate_insert_assets_rectangular_fixture.py \
  --shape all_connectors
```

Pass `--spec` or `--asset-id-suffix` explicitly only for a deliberate
ablation. The current default output IDs end in `rect_fixture_rlscale1p5_v2`.

## Asset verification and visualization

- `validate_insert_assets.py`: compile, clearance, side-contact, and bottom
  contact validation.
- `smoke_insertjoco_asset_env.py`: load one asset in the InsertJoco environment.
- `smoke_insertjoco_asset_batch.py`: batch environment load/render checks.
- `render_insert_asset_animation.py`: insertion GIF/MP4/contact-sheet render.
- `make_insert_asset_overview.py`: static preview overview.
- `make_insert_asset_gif_overview.py`: seven-family V2 animation overview.
- `diagnose_connector_geometry.py`: connector geometry and coordinate audit.

## RL diagnostics and tests

- `diagnose_single_arm_insert_grasp.py`: reset/grasp/contact stability.
- `diagnose_connector_dynamic_yaw_sweep.py`: connector yaw/contact sweep.
- `smoke_single_arm_insert_sb3_assets.py`: small end-to-end SB3 smoke run.
- `smoke_single_arm_insert_scripted_assets.py`: scripted insertion check.
- `test_single_arm_insert_*.py`: environment, configuration, SB3, and MJLab
  regression tests.

One-off scripts whose output lives only in `docs/reports/rlscale1p5_old/` are
historical 1.5-scale experiments. They are not 4.5-scale code, but they can be
removed after confirming that the old report archive no longer needs to be
regenerated.
