# Benchmarking

InsertJoco separates policy training from benchmark rollout. The shared
benchmark code owns raw expert collection, transport validation, environment
execution, videos, and aggregate metrics; a policy owns its model inputs and
inference strategy.

## End-to-end flow

```text
RL expert checkpoint
        |
        v
raw episode v3 collection
        |
        v
baseline-specific conversion and training
        |
        v
manifest-bearing policy checkpoint and server
        |
        v
shared post-training evaluation
```

Collection and evaluation resolve the selected task profile rather than
accepting an ad hoc task-mode override. Dataset and policy manifests carry the
identities needed to reject task, asset, backend, or contract drift.

## Public boundaries

- Raw data: `insertjoco.raw_episode`, schema version 3.
- Online observation: `benchmark_observation.v3` with named state and image
  fields.
- IL action: `single_arm_delta_pose_gripper_7d`.
- Policy checkpoint: `insertjoco.policy_manifest.v2`.
- Transport: `insertjoco.policy.msgpack.v2`.
- Insertion metrics: `insertjoco.evaluation_metrics.v2`.

These contracts make formats explicit; they do not claim that every policy or
task reaches a particular performance level.

Continue with [Data Collection](data_collection.md),
[Evaluation](evaluation.md), and [Contracts](../reference/contracts.md).
