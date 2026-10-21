# Tasks

InsertJoco currently registers five single-arm RL tasks. Every listed task is
available through both the CPU/SB3 and GPU/MJLab backends, subject to the
selected asset's declared capabilities.

| Task ID | Task geometry | Default asset behavior |
| --- | --- | --- |
| `regular_insert` | Circular and regular-polygon peg insertion | The profile selects a compatible regular asset or the environment default. |
| `connector_insert` | USB-A or Type-C connector insertion | Requires a connector asset; USB-A is the catalog default. |
| `charger_insert` | Two-prong charger insertion | Uses `charger_z_v1` by default. |
| `gear_insert` | Involute gear insertion into a matching recess | Uses `native_z_involute_gear_recess_v1` by default. |
| `gear_assembly` | Place a gear on the center shaft between live neighboring gears | Uses `factory_gear_assembly_v1` by default. |

The tasks share the single-arm action-processing, controller, safety, and
benchmark interfaces, but they retain task-specific geometry, success checks,
diagnostics, and reward configuration. `connector_insert` distinguishes USB-A
and Type-C through assets rather than separate task IDs.

## Task details

(regular-insert)=
### Regular insert

The regular family covers circular and regular-polygon profiles with explicit
clearance variants. It is the smallest starting point for validating a new
backend, controller, or policy integration.

(connector-insert)=
### Connector insert

USB-A and Type-C assets share one task while retaining connector-specific
profile geometry and rotational symmetry. Strict success combines insertion
depth, lateral alignment, orientation, and contact validity.

(charger-insert)=
### Charger insert

The charger task tracks both prongs, their correspondence, relative depth, and
tilt. This prevents one-sided or swapped contact from being counted as a valid
insertion.

(gear-insert)=
### Gear insert

Gear insertion adds periodic phase alignment for an involute gear and matching
recess. Its diagnostics distinguish axial progress from tooth-phase error.

(gear-assembly)=
### Gear assembly

Gear assembly places a center gear on its shaft between two freely rotating
neighbors. Success retains center-axis and height requirements while task
metrics expose the contact-rich meshing behavior.

## Task identity

Task identity is more than a display name. A resolved rollout records the
`task_id`, versioned `task_variant`, optional `asset_id`, asset hash, and
resolved environment hash. Collection and evaluation reject incompatible
identities rather than silently substituting geometry.

The catalog action for RL experts is the 6D
`single_arm_delta_pose_6d` contract. The policy-independent dataset and IL
service boundary add absolute gripper width as a seventh element; see
[Contracts](../reference/contracts.md).

## Choosing a task

Select an existing profile whenever possible:

```bash
python -m script.rl.train \
  --config config/connector_insert/sb3/usb_a_phase_episode_noise_5deg_5m/train.yaml \
  --resolve
```

If a new object preserves an existing task's observation, reward, success, and
termination semantics, add an [asset](assets.md), not a new task ID. Add a new
task only when those semantics materially differ; follow
[Adding Tasks](../contributing/adding_tasks.md).
