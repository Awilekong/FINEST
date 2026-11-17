# Quickstart

Start with a single CPU simulation, then choose expert training or imitation learning. Run all commands from the repository root after [installing the CPU environment](installation.md) and [setting your storage paths](runtime.md).

## 1. Check your configuration

```bash
conda activate finest
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

The command prints the resolved settings and ends with `profile=regular_insert/sb3/default`. It checks configuration without starting training.

Each experiment is selected by **task → backend → profile**:

```text
config/regular_insert/sb3/default/
├── environment.yaml   # Task, geometry, observations and task mode
├── train.yaml         # Expert training
└── eval.yaml          # Expert and learned-policy evaluation
```

Use an existing profile for a different task or asset. Connector profiles explicitly select USB-A or Type-C; see the [task and backend guide](multi_task_rl_architecture.md).

## 2. Run and render a small scene

On a machine with working EGL:

```bash
MUJOCO_GL=egl python -m script.smoke.smoke_finest_asset_env \
  --asset-id square_clearance_0p5mm_rect_fixture_rlscale1p5_v3 \
  --steps 5
```

This loads a V3 asset, resets the single-arm scene, advances five steps and saves a front-camera PNG. The command prints the output path under your [output root](runtime.md). It needs no trained checkpoint.

## 3. Train an expert

The full profile is a training experiment with a large step budget. Inspect its resolved configuration before launching it. For the CPU environment, explicitly choose CPU inference:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  training.device=cpu
```

The terminal reports a run directory containing configuration, a run manifest and checkpoints. To evaluate that CPU run, replace the placeholder with its actual directory:

```bash
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml \
  eval.run_dir=/absolute/path/to/training/run
```

For parallel GPU simulation, activate `finest-mjlab` and use an `mjlab` profile after completing the [GPU setup](installation.md). CPU and GPU runs have separate environments and checkpoint formats.

## 4. Collect demonstrations and train a policy

Once you have a usable expert, continue with the [imitation-learning workflow](il_product_workflow.md). It walks through collection, ACT as a first baseline, checkpoint packaging, and a policy server connected to the shared evaluator.

| Your next step | Guide |
| --- | --- |
| Train with another task or backend | [Task profiles and RL architecture](multi_task_rl_architecture.md) |
| Collect demonstrations and train ACT, DP, RDP, ViTacFormer or π0.5 | [Imitation learning](il_product_workflow.md) |
| Compare trained policies | [Evaluation](evaluation.md) |
| Add your own policy | [Custom policy integration](custom_policy_integration.md) |

```{note}
A short scene run checks installation and rendering. A short training run checks execution. Measured policy quality requires evaluation of a suitably trained, matching checkpoint; see the [recorded validation](validation.md).
```
