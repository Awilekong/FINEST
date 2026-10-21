# CLI Reference

Run every command from the repository root. Use `MUJOCO_GL=egl` for headless
MuJoCo rendering.

## Profiles and RL experts

Resolve and validate without training:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve

python -m script.rl.train \
  --config config/regular_insert/mjlab/default/train.yaml \
  --resolve
```

Train or evaluate an RL expert by omitting `--resolve`:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml

python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml
```

Use `--dry-run` to validate and report the launch selection without loading a
training or evaluation runtime.

## Collection

```bash
CPU_CONDA_ENV=insertjoco bash collect_data.sh \
  <task> <backend>/<profile> <gpu_id> \
  --checkpoint /path/to/expert_checkpoint
```

The only optional public collection flag is `--validate-config`. The task mode
and environment settings come from the selected profile; collection volume and
storage settings come from `config/benchmark/collect.yaml`.

## Policy conversion, training, and serving

The five baselines expose the same positional identity at their wrappers. For
ACT:

```bash
bash policy/ACT/process_data.sh \
  <task> <backend>/<profile> <episodes>

bash policy/ACT/train.sh \
  <task> <backend>/<profile> <episodes> <seed> <gpu_id>

bash policy/ACT/serve_policy.sh \
  --checkpoint /path/to/checkpoint_directory \
  --gpu-id <gpu_id>
```

Use the selected baseline's README for additional flags and environment setup.

## Shared policy evaluation

```bash
CONDA_ENV=insertjoco bash eval_policy.sh \
  <task> <backend>/<profile> <seed>
```

Supported flags are `--check-server`, `--validate-config`, and `--resume`.
The selected profile provides the endpoint, camera list, episode count, stable
success window, video policy, and output root.

## Validation

```bash
MUJOCO_GL=egl python -m script.smoke.smoke_insertjoco_asset_env
MUJOCO_GL=egl pytest -q
ruff check benchmark envs policy script test
git diff --check
```

Build the public documentation with:

```bash
python -m sphinx -nW --keep-going -b html docs docs/_build/html
python -m sphinx -b linkcheck docs docs/_build/linkcheck
```
