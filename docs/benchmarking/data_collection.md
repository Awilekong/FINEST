# Data Collection

The collector rolls out a trained RL expert and commits successful episodes to
a recoverable, policy-independent dataset. It reads the expert's run manifest,
selects the matching SB3 or MJLab runtime, and refuses cross-backend adaptation.

## Run collection

The public wrapper takes a task, `<backend>/<profile>`, GPU/EGL device ID, and an
explicit expert checkpoint:

```bash
CPU_CONDA_ENV=insertjoco bash collect_data.sh \
  regular_insert sb3/default 0 \
  --checkpoint /path/to/expert.zip
```

For MJLab, pass the corresponding profile and `.pt` checkpoint. The wrapper
uses `GPU_CONDA_ENV` (default `forcejoco-mjlab`) for that runtime.

Validate the configuration and checkpoint identity without collecting:

```bash
CPU_CONDA_ENV=insertjoco bash collect_data.sh \
  regular_insert sb3/default 0 \
  --checkpoint /path/to/expert.zip \
  --validate-config
```

Collection settings such as target successful episodes, seed schedule, camera
keys, worker count, and stable-success window live in
`config/benchmark/collect.yaml`. Task semantics come from the selected profile.

## Output layout

The selected example writes below `data/regular_insert/sb3/default/`:

```text
dataset_meta.json
source_params.yaml
collection_config.yaml
manifest.jsonl
collection_summary.json
success/episode_*/
  meta.json
  replay.zarr/
  step_info.jsonl
  videos/*.mp4
failure/attempt_*/
staging/
```

The append-only manifest records every attempt. Staging directories allow the
coordinator to recover completed work after interruption; resuming rejects a
changed seed schedule or immutable dataset identity.

## Raw episode v3

`insertjoco.raw_episode` v3 aligns pre-action observation at time `t`, action at
`t`, and the transition to `t+1`. Named arrays include joint and end-effector
state, raw and processed wrist wrench, gripper width, object poses, reward and
terminal flags, expert commands, applied actions, and the canonical
`demonstration_action`.

`demonstration_action` is 7D: the six applied delta-pose components followed by
absolute gripper width. RGB camera streams are stored as videos with aligned
frame indices. `grasp_then_insert` episodes additionally include phase and
control-source arrays.

The raw dataset is immutable input to each baseline converter. A converter
publishes a separate processed dataset; it must not rewrite raw episodes.
