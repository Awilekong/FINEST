# Quickstart

Activate the appropriate [component environment](installation.md), configure [external roots](runtime.md), and work from the repository root.

## Validate a profile

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml --resolve
```

These commands resolve and validate configuration; they do not train a policy or measure success. Use the matching `mjlab` profile in the GPU environment for GPU validation.

## Train and evaluate an expert

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
```

Training creates an external run directory with a manifest. Select the produced compatible checkpoint in the evaluation profile before running:

```bash
python -m script.rl.eval \
  --config config/regular_insert/sb3/default/eval.yaml
```

Do not assume that a repository checkout includes a trained checkpoint. For a smoke run, set short run limits in a copied external experiment configuration or supported profile overrides, and label the result as a smoke check.

## Collect and use demonstrations

```bash
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /absolute/path/to/compatible/expert.zip
bash policy/ACT/process_data.sh regular_insert sb3/default 300 --validate-config
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0 --validate-config
```

The collection command needs a real trained expert. Configuration validation does not prove that 300 episodes exist or that training succeeds. See the [IL workflow](il_product_workflow.md) before removing `--validate-config`.

## Run focused regression checks

```bash
python -m pytest -q test/script/test_runtime_paths.py \
  test/script/test_package_layout.py test/benchmark/test_collection_success.py
```

For release validation, also run [the backend and policy checks](validation.md). Success rates require actual rollout evidence; neither configuration resolution nor mocked contract tests provide that evidence.
