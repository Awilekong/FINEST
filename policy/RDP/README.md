# RDP policy data bridge

This directory contains the InsertJoco-to-RDP data boundary, training subset,
and ROS-free benchmark inference adapter. It does not vendor RDP's ROS,
real-camera, or robot-server code.

It also contains a self-contained, training-only RDP subset under
`rdp_training/`. Copying the complete `policy/RDP` directory to the server is
enough for conversion, validation, AT/LDP training, policy serving, and
InsertJoco evaluation; a separate RDP checkout is not required.

RDP supports both InsertJoco demonstration modes. Select `insert_only` or
`grasp_then_insert` during conversion; the selected contract is then carried
through training, checkpoint validation, policy serving, and evaluation.

## Repository changes

Relative to the InsertJoco `main` baseline, this integration modifies three
existing files:

- `benchmark/protocol.py`: serializes policy reset and inference and prevents a
  superseded evaluation session from reusing cleared RDP history;
- `script/eval_policy.py`: accepts `--seed-start` for deterministic,
  non-overlapping checkpoint-evaluation shards;
- `test/policy/test_insertjoco_policy_pipeline.py`: covers the reset/inference
  concurrency boundary.

It adds the complete `policy/RDP/` directory, organized as:

- `process_data.*`, `conversion.py`, `contract.py`, and `configs/`: conversion;
- `validate_data.*`: converted-data validation;
- `train_rdp.sh`, `check_training.py`, and `training_status.py`: AT/LDP
  training;
- `reactive_runner.py`, `inference.py`, `deploy_policy.py`, and
  `serve_rdp.sh`: ROS-free reactive inference;
- `eval_rdp.*`, `eval_checkpoints_parallel.*`, and
  `watch_eval_checkpoints.py`: independent and training-time evaluation;
- `rdp_training/`: the minimal upstream training implementation, configs,
  dependencies, provenance, and license.

It also adds four focused tests:

- `test/policy/test_single_arm_insert_rdp_conversion.py`;
- `test/policy/test_rdp_training_bundle.py`;
- `test/policy/test_rdp_reactive_inference.py`;
- `test/policy/test_rdp_parallel_evaluation.py`.

## Quick start

Run every command from the InsertJoco repository root.

### 1. Convert demonstrations

Convert the accepted raw demonstrations into the RDP replay-buffer contract:

```bash
bash policy/RDP/process_data.sh \
  --source-dir data \
  --output-dir data/rdp_charger_z_v1_320 \
  --task-mode insert_only
```

One command processes the complete collection. Do not launch one conversion
process per episode.

### 2. Validate converted data

Run both the lightweight structural check and the full source-to-output audit:

```bash
bash policy/RDP/process_data.sh \
  --validate-output data/rdp_charger_z_v1_320

bash policy/RDP/validate_data.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --source-dir data
```

The full audit must exit successfully. Also inspect
`data/rdp_charger_z_v1_320/validation/contact_sheet.jpg` before training.

### 3. Install training dependencies

Use a CUDA-compatible PyTorch/torchvision installation, then install the
remaining minimal dependencies:

```bash
python -m pip install -r policy/RDP/rdp_training/requirements-training.txt
```

### 4. Smoke-test AT and LDP

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v2 \
  --mode smoke \
  --gpu-id 0
```

Smoke mode runs two debug epochs. Use a separate run directory from completed
experiments.

### 5. Run full training

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v2 \
  --mode full \
  --gpu-id 0
```

This trains AT first and then LDP. The small set of routinely adjusted LDP
parameters lives in:

```text
policy/RDP/rdp_training/reactive_diffusion_policy/config/train_ldp.yaml
```

The default compact configuration exposes batch size, worker count, learning
rate, weight decay, epoch count, checkpoint interval, and retained top-k
count. Do not edit the full upstream configuration for ordinary experiments.

### 6. Evaluate one checkpoint

Use the same fully resolved environment `params.yaml` recorded by the source
demonstrations:

```bash
bash policy/RDP/eval_rdp.sh \
  --checkpoint outputs/rdp_charger_z_v2/ldp/checkpoints/latest.ckpt \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --environment-config-path checkpoints/charger_z_v1/params.yaml \
  --output-dir outputs/rdp_charger_z_v2/eval/final \
  --gpu-id 0 \
  --episodes 30 \
  --video-policy failures
```

For an MJLab dataset, keep policy inference and the one-environment evaluator
on the selected evaluation GPU:

```text
--benchmark-backend mjlab --benchmark-device cuda:0
```

The default remains `cpu_sb3` with evaluator device `cpu`.

For `grasp_then_insert`, RDP evaluation defaults to continuous insertion entry.
The policy owns the complete trajectory and does not have to stop at the
intermediate handoff pose. Gear assembly switches after a verified lift while
the grasped gear enters the socket region; it does not require the original RL
reset hand pose. Other tasks retain the handoff-pose checks but omit the
motion-stability requirement. The staged environment runtime is restored
without resetting the RDP policy session or observation history. Use these
explicit arguments for a reproducible run:

```text
--insertion-entry-mode continuous
--preinsert-max-steps 1500
```

Use `--insertion-entry-mode strict` only for the legacy stop-at-handoff
comparison. Every completed run writes `rdp_transition_diagnostics.json` and
reports `insertion_entry_count` in `summary.json`.

For the final reported result, increase `--episodes` to 100. Judge checkpoints
by stable success rate, invalid-physics count, and videos rather than training
loss or reward alone.

### 7. Evaluate during training

Add the following arguments to the full-training command:

```text
--eval-environment-config checkpoints/charger_z_v1/params.yaml
--eval-gpu-id 0
--allow-shared-eval-gpu
--eval-backend mjlab
--eval-device cuda:0
--eval-every-epochs 10
--eval-episodes 10
--eval-max-steps 1000
```

When each converted dataset carries a different resolved environment, use its
embedded, identity-checked environment instead of supplying one shared file:

```text
--eval-use-dataset-environment
--eval-gpu-id 0
--eval-backend mjlab
--eval-device cuda:0
```

Omit `--allow-shared-eval-gpu` when evaluation uses a different GPU. The
training watcher archives stable checkpoint copies before evaluating them.
Omit `--eval-backend` and `--eval-device` for the default CPU/SB3 evaluator.

## Output contract

The converter writes:

```text
<output>/
├── replay_buffer.zarr/
│   ├── data/
│   │   ├── external_img
│   │   ├── left_wrist_img
│   │   ├── left_robot_tcp_pose
│   │   ├── left_robot_gripper_width
│   │   ├── left_robot_tcp_wrench
│   │   ├── action
│   │   ├── timestamp
│   │   ├── source_frame_index
│   │   └── target_source_frame_index
│   └── meta/episode_ends
├── dataset_meta.json
├── conversion_manifest.json
└── conversion_config.yaml
```

`action` always stores a 10D RDP-native target:
`position(3) + rotation6d(6) + absolute gripper width(1)`. The gripper channel
is the configured constant for `insert_only` and the recorded demonstration
command for `grasp_then_insert`. RDP must load it with:

```yaml
delta_action: false
relative_action: true
```

RDP then constructs each relative trajectory against the last TCP observation.
Do not pre-convert the Zarr action to relative coordinates.

## Convert data

Run from the InsertJoco repository root:

```bash
bash policy/RDP/process_data.sh \
  --source-dir data \
  --output-dir data/rdp_charger_z_v1_320 \
  --task-mode insert_only
```

For a normal collection root containing 300 accepted demonstrations, the same
single command discovers every `success/episode_*` entry and writes one replay
buffer with 300 cumulative episode boundaries. Do not run one converter process
per episode.

Terminal output is intentionally compact:

```text
[RDP] conversion started episodes=300 image=320x320 stride=1
[RDP] progress 30/300 steps=...
...
[RDP] conversion completed episodes=300 steps=... output=...
```

Pass `--json` only when the complete machine-readable summary is needed.

The source must be a collection root with `dataset_meta.json` and can contain:

- a normal collection root containing `manifest.jsonl` and `success/episode_*`;
- a directory containing flat `episode_*` directories.

The default conversion:

- accepts only stable-success episodes with valid physics;
- keeps observations through `stable_success_step`;
- builds each action from the following raw TCP state;
- preserves 50 Hz timing;
- converts RGB videos to 320x320 without crop or distortion;
- fixes the unused gripper channel at 0.04 m for `insert_only`;
- preserves measured gripper observations and demonstrated gripper commands
  for `grasp_then_insert`;
- refuses to merge different task, variant, asset, camera, or control contracts.

The converter requires and verifies `environment_identity`, `asset_sha256`,
and the fully resolved `environment_config`. These fields bind later
checkpoints and evaluations to the exact collection environment. Converted
outputs without an asset content fingerprint must be regenerated.

Validate an existing output with:

```bash
bash policy/RDP/process_data.sh \
  --validate-output data/rdp_charger_z_v1_320
```

Run the full validity audit against the raw episodes with:

```bash
bash policy/RDP/validate_data.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --source-dir data
```

This checks structure, episode boundaries, timestamps, absolute next-state
actions, processed wrench values, RDP relative-action round trips, and sampled
converted images against the source videos. It writes:

```text
data/rdp_charger_z_v1_320/validation/
├── validation_report.json
└── contact_sheet.jpg
```

The command exits non-zero if a required check fails. Open the contact sheet to
confirm camera identity, RGB color, complete framing, and successful insertion;
those visual semantics cannot be established from array shapes alone.
Use `--json` to print the otherwise file-only detailed report.

## Image size

RDP does not intrinsically require 240x320. Its vision encoder requires the
actual Zarr image shape to match `shape_meta`. For the default conversion use:

```yaml
image_shape: [3, 320, 320]

shape_meta:
  obs:
    external_img:
      shape: ${task.image_shape}
      type: rgb
    left_wrist_img:
      shape: ${task.image_shape}
      type: rgb
    left_robot_tcp_pose:
      shape: [9]
      type: low_dim
    left_robot_gripper_width:
      shape: [1]
      type: low_dim
    left_robot_tcp_wrench:
      shape: [6]
      type: low_dim
  extended_obs:
    left_robot_tcp_wrench:
      shape: [6]
      type: low_dim
  action:
    shape: [10]
```

Also set the RDP observation encoder's `resize_shape` to `[320, 320]`, or remove
its extra resize. This is a task/configuration change, not a change to RDP's
dataset or model source.

The upstream training workspace also enables a 90% random crop. To retain the
whole simulation frame during both training and evaluation, replace that
configuration with one identity transform:

```yaml
policy:
  obs_encoder:
    resize_shape: [320, 320]
    random_transforms:
      - _target_: torch.nn.Identity
```

This satisfies the current encoder's one-transform interface without changing
its Python source.

To retain the encoded 640x640 frames exactly:

```bash
bash policy/RDP/process_data.sh \
  --source-dir data \
  --output-dir data/rdp_original \
  --image-mode original
```

This consumes much more host memory because upstream RDP copies selected Zarr
arrays into RAM when constructing the dataset.

If a 240x320 RDP configuration must be retained, use:

```bash
bash policy/RDP/process_data.sh \
  --image-size 240 320
```

The converter uses letterboxing: it preserves the whole frame and aspect ratio
and adds side padding instead of cropping or stretching.

## Train RDP

The migrated training subset preserves the required upstream AT/LDP model,
dataset, replay-buffer, workspace, and configuration code. It intentionally
excludes ROS, RealRunner, cameras, robot servers, teleoperation, Timm/R3M, and
dual-arm utilities. Upstream provenance and licenses are recorded in:

```text
policy/RDP/rdp_training/SOURCE.md
policy/RDP/rdp_training/LICENSE
```

Install PyTorch and torchvision versions compatible with the server CUDA
driver, then install the remaining training dependencies:

```bash
python -m pip install -r policy/RDP/rdp_training/requirements-training.txt
```

Always run a two-epoch smoke first:

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v1 \
  --mode smoke
```

The command performs preflight checks, trains AT first, and then trains LDP
from the AT checkpoint. Full framework output is redirected to each stage's
`console.log`; the terminal prints only preflight, periodic epoch metrics,
checkpoint paths, and errors.

After the smoke passes, run full training:

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v1 \
  --mode full
```

The full outputs are:

```text
outputs/rdp_charger_z_v1/
├── at/
│   ├── checkpoints/latest.ckpt
│   ├── dataset_meta.json
│   ├── console.log
│   └── logs.json.txt
└── ldp/
    ├── checkpoints/latest.ckpt
    ├── dataset_meta.json
    ├── console.log
    ├── logs.json.txt
    └── normalizer.pkl
```

Useful controls:

```text
--gpu-id 0
--batch-size 4
--num-workers 4
--stage at
--stage ldp
--logging-mode offline
--report-every 10
```

The frequently adjusted LDP values live in
`rdp_training/reactive_diffusion_policy/config/train_ldp.yaml`. It inherits the
complete upstream configuration and only exposes batch size, worker count,
learning rate, weight decay, epoch count, checkpoint interval, and retained
top-k count. `--batch-size` and `--num-workers` remain optional command-line
overrides. Rerunning the same stage and run directory resumes from
`latest.ckpt`.

## Evaluate RDP

The inference adapter preserves the upstream `RealRunner` policy path:

1. collect temporally downsampled RGB, relative TCP, gripper, and wrench
   observations;
2. run `predict_action(..., return_latent_action=True)`;
3. append the latest absolute TCP base and extended-observation step;
4. apply separate TCP/gripper latency and `new` ensemble buffers;
5. at every control step, decode both buffered latent actions with the newest
   wrench history through `predict_from_latent_action`;
6. convert the decoded relative trajectory back to an absolute TCP target and
   select its latest decoded step.

Only the hardware boundary is replaced: the absolute TCP target is converted
to InsertJoco's scaled delta action. The server returns 6D for `insert_only`
and appends the decoded absolute gripper width for the 7D
`grasp_then_insert` contract. During buffer warm-up it holds the observed
gripper width. The benchmark receives one action at a time, so it queries the
server at every 50 Hz control step. It must use
`sequential_non_overlapping`; no evaluator-side action chunk or temporal
ensemble is allowed. The adapter also reconstructs InsertJoco's accumulated
commanded yaw across the episode, so the yaw delta uses the same reference as
`step_imitation_action` even when the physical TCP lags its target. Roll and
pitch remain unused by both task modes.

The upstream 24 Hz timing is converted to the 50 Hz dataset while keeping four
control steps per diffusion inference:

```text
inference_fps=12.5
obs_temporal_downsample_ratio=4
tcp_action_update_interval=32
gripper_action_update_interval=32
latency_step=8
gripper_latency_step=17
num_inference_steps=8
```

Run one independent evaluation:

```bash
bash policy/RDP/eval_rdp.sh \
  --checkpoint outputs/rdp_charger_z_v1/ldp/checkpoints/latest.ckpt \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --environment-config-path checkpoints/charger_z_v1/params.yaml \
  --output-dir outputs/rdp_charger_z_v1/eval/final \
  --gpu-id 1 \
  --episodes 100 \
  --video-policy failures
```

`--environment-config-path` must point to a fully resolved YAML such as the
expert run's `params.yaml`, containing the complete `environment:` mapping.
Do not pass an uncomposed Hydra profile from `config/.../environment.yaml`.
The command refuses task, variant, asset, environment hash, dataset, relative
action, control rate, or action-contract mismatches.

The terminal prints only start, final stable success rate, invalid-physics
count, output path, and short failure tails. Detailed evaluator and policy
logs are stored beside the output under `.rdp_eval_runtime/`.

## Evaluate checkpoints during training

Use a second GPU so policy evaluation cannot contend with the training model:

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v1 \
  --mode full \
  --gpu-id 0 \
  --eval-environment-config checkpoints/charger_z_v1/params.yaml \
  --eval-gpu-id 1 \
  --eval-every-epochs 50 \
  --eval-episodes 10
```

On a single high-memory GPU, concurrent evaluation can be enabled explicitly:

```bash
bash policy/RDP/train_rdp.sh \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --run-dir outputs/rdp_charger_z_v1 \
  --mode full \
  --stage ldp \
  --gpu-id 0 \
  --batch-size 32 \
  --eval-environment-config checkpoint/params.yaml \
  --eval-gpu-id 0 \
  --allow-shared-eval-gpu \
  --eval-every-epochs 50 \
  --eval-episodes 10
```

Shared-GPU evaluation temporarily reduces training throughput and can fail if
the training batch already consumes nearly all GPU memory. It does not change
the policy, checkpoint, or success-rate evaluation logic.

The watcher waits for a checkpoint file to become stable, copies and loads it
before evaluation, and deduplicates by the checkpoint's serialized epoch.
Intermediate evaluation uses fixed seeds beginning at 200000 and disables
videos. Results are written to:

```text
outputs/rdp_charger_z_v1/eval/
├── checkpoints/epoch_0050.ckpt
├── epoch_0050/summary.json
├── epoch_0100/summary.json
└── watcher_status.json
```

Use the 100-episode command above after training for the final reported success
rate and failure videos.

## Evaluate all saved epochs in parallel

For a checkpoint sweep, use one independent policy server and evaluator per
episode shard. The command below discovers every epoch-named `.ckpt` plus the
serialized epoch in `latest.ckpt`, deduplicates them by epoch, evaluates each
epoch with the same seeds, and runs shards in parallel on one GPU:

```bash
bash policy/RDP/eval_checkpoints_parallel.sh \
  --checkpoint-dir outputs/rdp_charger_z_v1/eval/checkpoints \
  --dataset-dir data/rdp_charger_z_v1_320 \
  --environment-config-path checkpoint/params.yaml \
  --eval-root outputs/rdp_charger_z_v1/eval_parallel \
  --gpu-id 0
```

Defaults are 100 episodes per checkpoint, seeds beginning at 200000, 500 steps,
and no videos. The worker count is:

```text
floor((current free GPU memory - 4096 MiB reserve) / 2560 MiB per worker)
```

It is capped at 16 workers and at the episode count. Override the estimate with
`--workers N`, or tune `--memory-per-worker-mib`, `--reserve-memory-mib`, and
`--max-workers`. Each worker receives a distinct seed range, policy server,
free local port, output directory, and RDP observation/action-buffer state.
Workers default to one CPU thread to prevent process-level oversubscription.
Shard-specific seeds and video intervals are written to generated eval YAML
files, so this also works with the earlier `eval_rdp.py` CLI that does not
expose `--seed-start` or `--video-every-n`.

Each epoch writes:

```text
eval_parallel/
├── resource_plan.json
├── checkpoint_summary.csv
├── checkpoint_summary.json
└── epoch_0060/
    ├── aggregate_summary.json
    ├── episodes.jsonl
    ├── shards/shard_000/
    └── worker_logs/shard_000.log
```

The aggregate contains stable success count/rate and Wilson interval, invalid
physics count/rate, failure reasons with percentages among failures and among
all episodes, and mean/median steps to first and stable success. Completed
shards and epochs are validated and skipped on rerun, so an interrupted sweep
can be resumed with the same command.

The training directory normally retains only `latest.ckpt` and configured
top-k checkpoints. To sweep historical epochs, point `--checkpoint-dir` at the
watcher's archived `eval/checkpoints/epoch_*.ckpt`; epochs that were never
archived cannot be reconstructed after their checkpoint was overwritten.
