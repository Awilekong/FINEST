# Contracts

InsertJoco uses explicit identities at every boundary so that a task, dataset,
policy, and evaluator cannot drift independently.

## Task and profile identity

The task catalog records `task_id`, `task_variant`, environment class, accepted
asset families and shapes, action spec, and supported backends. A resolved
profile adds backend and experiment configuration. Assets add `asset_id` and a
SHA-256 over their runtime files.

Dataset and policy manifests also retain a canonical hash of the resolved
environment. Evaluation permits only documented profile-shift fields; it
rejects changes to task, asset, controller, physics, safety, or other immutable
training semantics.

## Raw episode v3

The collection contract is:

```yaml
schema_name: insertjoco.raw_episode
schema_version: 3
capture_phase: pre_action
image_color_order: rgb
transition_alignment: observation_t_action_t_transition_t_to_t_plus_1
```

Episodes store aligned named state, commands, applied actions, rewards, terminal
flags, frame indices, diagnostics, and camera video. The dataset-level metadata
records expert and environment provenance. Baselines may derive model inputs,
but must not treat those private tensors as a new benchmark observation.

## Online observation v3

`benchmark_observation.v3` is a mapping with four top-level fields:

- `task`: task ID, variant, asset ID, and environment step;
- `state`: named raw rollout state;
- `images`: named RGB `uint8` HWC frames;
- `policy_observation`: the backend policy observation when available, retained
  for provenance rather than a required universal model input.

Public state shapes include:

| Field | Shape |
| --- | --- |
| `applied_action`, `previous_applied_action` | `[6]` |
| `joint_pos`, `joint_vel` | `[7]` |
| `eef_pos` | `[3]` |
| `eef_quat_wxyz` | `[4]` |
| `eef_linvel`, `eef_angvel` | `[3]` |
| `wrist_wrench_raw`, `wrist_wrench_processed`, `wrist_wrench_tare` | `[6]` |
| `gripper_width`, `table_delta_height` | `[1]` |
| `held_pose_wxyz`, `fixed_pose_wxyz` | `[7]` |
| `fixed_position_true`, `fixed_position_observed` | `[3]` |

A policy declares only the state and image names it consumes. Validation checks
their shape, numeric finiteness, and image representation.

## Action contracts

RL experts use `single_arm_delta_pose_6d`:

```text
[x, y, z, roll_unused, pitch_unused, yaw]
```

Raw v3 demonstrations and deployed IL policies use
`single_arm_delta_pose_gripper_7d`:

```text
[x, y, z, roll_unused, pitch_unused, yaw, gripper_width_m]
```

The first six components are task-scaled delta pose; the final component is
absolute gripper width in metres. The shared evaluator validates the 7D finite
action and passes its pose portion to imitation execution without evaluator-side
clipping, EMA, or ensembling. In `grasp_then_insert`, it also applies the
predicted gripper width; `insert_only` retains the profile's fixed hold behavior.

## Policy manifest and transport

Every deployable checkpoint contains `policy_manifest.json` with version
`insertjoco.policy_manifest.v2`. It records:

- policy name and source revision;
- task, variant, asset, backend, profile, mode, control period, and units;
- raw dataset v3 hash and episode count;
- observation requirements and 7D action contract;
- primary weights and auxiliary artifacts with SHA-256 hashes;
- prediction horizon, resolved training configuration, and provenance.

The server uses `insertjoco.policy.msgpack.v2` and metadata v4. One active
session is allowed at a time. The policy server owns preprocessing,
denormalization, session state, and action execution, while each response
contains one action for the current control step.

## Evaluation metrics v2

Insertion summaries use `insertjoco.evaluation_metrics.v2` and publish exactly
five canonical metrics: force AA, force MA, torque AA, torque MA, and completion
time. The four load metrics share one mask: the insertion phase must be active
and the peg must be in physical contact with its environment. AA is the
per-episode contact-sample mean; MA is the per-episode mean of the largest 5%
of contact samples. Evaluation summaries then report `count`, `mean`, and
population `std` across episodes. Force and torque are norms derived from the
tare-corrected, EMA-filtered wrist wrench after each control step.
