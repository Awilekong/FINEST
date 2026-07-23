# Regular insertion profiles

The built-in round task and all generated circular or regular-polygon assets
share the `regular_insert` task. Runnable profiles are grouped by backend under
`<backend>/<profile>/`, and every profile contains `environment.yaml`,
`train.yaml`, and `eval.yaml`.

```bash
python -m script.rl.train \
  --config task_config/regular_insert/sb3/default/train.yaml \
  --dry-run
```
