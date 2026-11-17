# Release scope and support matrix

The first FINEST release consolidates the maintained insertion platform. A supported integration means the task/profile and adapter boundaries are part of the engineering target. It does not imply that trained checkpoints or measured success rates exist for every combination. Consult [validation](validation.md) for actual evidence.

## Tasks and backends

The paper groups **ten concrete tasks into four suites**: five Peg-in-Hole shapes, two connectors, one charger, and two gear tasks. The implementation organizes these instances under the **five task IDs** below. See [research design](research_design.md#four-suites-and-ten-tasks) for the mapping and the controlled-clearance, demonstration, and force-feedback studies.

| Task ID | Contents | CPU/SB3 target | GPU/MJLab target |
| --- | --- | --- | --- |
| `regular_insert` | Circle and regular polygon insertion | Included | Included |
| `connector_insert` | USB-A and Type-C insertion | Included | Included |
| `charger_insert` | Charger/socket insertion | Included | Included |
| `gear_insert` | Gear insertion | Included | Included |
| `gear_assembly` | Medium gear placement and meshing | Included | Included |

The seven 0.5 mm regular/connector assets (circle, square, triangle, pentagon, octagon, USB-A, Type-C) use V3 in maintained profiles. Here, 0.5 mm is the **total size difference**, equivalent to a 0.25 mm per-side gap; see [clearance conventions](research_design.md#paper-and-code-units). Other clearances without a V3 replacement retain their existing version. V3 asset versions do not rename specialized charger/gear assets to an artificial V3. Task IDs and supported backends are owned by `envs/tasks/catalog.py`.

The tabletop randomization pool contains 13 materials with verified upstream texture sources. Seven historical textures with unresolved origins remain only in archive tags; the visual sampling distribution therefore differs from the former 20-material pool. Source hashes and notices are recorded in `assets/mujoco/table_arena/`.

`insert_only` is the formal release mode. `grasp_then_insert` is experimental and requires an explicit task profile; its startup, grasp, and handoff behavior is not evidence of trained-policy performance.

The experimental grasp planner uses privileged simulator poses and geometry to stage demonstrations and plan handoff. This is not an end-to-end learned grasping result. CPU placement waits for the object and open gripper to remain stable, with a bounded settling budget; exhausted budgets reject the episode rather than relaxing velocity tolerances.

## Robot selection

Panda is the default. `environment.robot_id: flexiv_rizon4s_grav` selects Rizon 4S with the Grav parallel gripper for all five task IDs on CPU/SB3 and GPU/MJLab. Dedicated profiles cover both connector variants. The scope is `insert_only` RL training, checkpoint resume and RL evaluation. Flexiv collection, IL evaluation, bimanual operation and `grasp_then_insert` are rejected explicitly. Real-robot deployment and a new Isaac Lab/DisplayPort task are outside this integration.

The arm, six coupled gripper hinges, torque limits, TCP, sensors and model identity are robot-specific; the six-dimensional Cartesian action and existing task observations/rewards retain their contracts. Flexiv uses 0.5 ms physics steps with the existing 20 ms control interval. CPU Flexiv recomputes constants after mass/gravcomp updates and uses multi-contact collision detection without the noslip post-solver. Panda keeps its existing physics settings.

The Grav collision pad approximates the distal manufacturer mesh with a flat box, retaining the manufacturer visual mesh and linkage. This is a simulation model, not calibrated hardware identification. Its angular actuator uses stiffness 200 Nm/rad, damping 4 Nm·s/rad and effort limit 2 Nm; Panda slide-joint gain values cannot be reused with these hinges. Robot metadata and asset hashes prevent loading Panda checkpoints on Flexiv or silently resuming after a model change.

## Policy coverage

| Adapter | Engineering target | Important boundary |
| --- | --- | --- |
| ACT | All five task IDs | Task-matched observation/action and checkpoint contracts |
| DP | All five task IDs | Model-specific conversion and diffusion execution |
| RDP | All five task IDs | Reactive execution remains owned by the policy service |
| ViTacFormer | All five task IDs | Dual RGB, Cartesian proprioception, and wrist force/torque proxy; no tactile-image sensor claim |
| π0.5 | All five task IDs | Visual-only dual RGB and task prompt; no state/wrench input; external base weights for fine-tuning |

The five policy families share collection and evaluation. They are not one merged Python dependency environment. Learned-policy quality and availability of compatible checkpoints are separate from adapter coverage.

## Explicit exclusions

Wall pivoting, snap-fit, surface processing, virtual guidance, universal control, interpretability experiments, xArm/Flexiv deployment, and hardware/teleoperation designs remain in historical archives. FTP is not a release baseline. Fine-grained failure attribution and contact-mask AA/MA metrics are not part of the released evaluation contract.

This release does not require publication of datasets, trained weights, paper figures, or performance tables. It does require coherent source interfaces, clean-install instructions, validation evidence, and traceable third-party assets. Old development configurations and artifacts are not accepted through compatibility aliases.
