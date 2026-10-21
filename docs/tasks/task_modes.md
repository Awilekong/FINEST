# Task Modes

Every runnable profile declares one of two task modes. The mode belongs to the
profile and cannot be changed by a temporary collection or evaluation override.

## `insert_only`

`insert_only` starts from the insertion-stage setup with the object already
held. The RL expert produces a 6D delta-pose action. Raw demonstrations still
store the canonical 7D action: six pose components plus the configured absolute
gripper width.

During shared IL evaluation, the profile's fixed gripper hold behavior is used;
the seventh policy output is validated but does not replace that hold value.

## `grasp_then_insert`

`grasp_then_insert` includes grasp preparation and handoff before insertion.
Expert collection records planning and insertion transitions in one raw episode
and adds `phase_id` and `control_source` arrays so converters can distinguish
the stages.

During IL evaluation, the policy's seventh action component controls absolute
gripper width. The benchmark activates insertion accounting only after the
grasp/handoff conditions are met and reports grasp and handoff outcomes
separately from insertion success.

## Select the mode with a profile

The default regular-insert profiles use `insert_only`; dedicated complete
profiles provide `grasp_then_insert`:

```text
config/regular_insert/sb3/default/
config/regular_insert/sb3/default_grasp_then_insert/
config/regular_insert/mjlab/default/
config/regular_insert/mjlab/default_grasp_then_insert/
```

For example, validate the latter mode without running evaluation:

```bash
CONDA_ENV=insertjoco bash eval_policy.sh \
  regular_insert sb3/default_grasp_then_insert 200000 \
  --validate-config
```

Datasets and checkpoints record the mode. A policy packaged for one mode is
rejected when evaluated against the other.
