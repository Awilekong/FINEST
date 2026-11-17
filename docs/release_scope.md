# Supported features

This page lists the tasks, robots, backends, and policy adapters available in FINEST. Trained checkpoints are not bundled. See [test results](validation.md) for the combinations that have been run and the limits of those checks.

## Tasks and backends

The ten tasks use five task IDs: one for the five regular peg shapes, one for the two connectors, one for the charger, and two for gears. The [research design](research_design.md#four-suites-and-ten-tasks) maps these to the paper's four task suites.

| Task ID | Contents | CPU/SB3 | GPU/MJLab |
| --- | --- | --- | --- |
| `regular_insert` | Circle and regular polygon insertion | Included | Included |
| `connector_insert` | USB-A and Type-C insertion | Included | Included |
| `charger_insert` | Charger/socket insertion | Included | Included |
| `gear_insert` | Gear insertion | Included | Included |
| `gear_assembly` | Medium gear placement and meshing | Included | Included |

The seven 0.5 mm regular/connector assets (circle, square, triangle, pentagon, octagon, USB-A, Type-C) use V3 in maintained profiles. Here, 0.5 mm is the **total size difference**, equivalent to a 0.25 mm per-side gap; see [clearance conventions](research_design.md#paper-and-code-units). Other clearances without a V3 replacement retain their existing version. Charger and gear assets retain their own versions. Task IDs and supported backends are defined in `envs/tasks/catalog.py`.

The tabletop randomization pool contains 13 materials with verified upstream texture sources. Seven historical textures with unresolved origins remain only in archive tags; the visual sampling distribution therefore differs from the former 20-material pool. Source hashes and notices are recorded in `assets/mujoco/table_arena/`.

`insert_only` is the standard mode and starts with the part already grasped. `grasp_then_insert` is experimental and requires a profile configured for that mode.

The experimental grasp planner uses simulator poses and geometry to plan grasping and handoff. Grasping is therefore scripted rather than learned end to end. On CPU, placement waits for the object and open gripper to settle. If they do not stabilize within the allowed time, the episode is rejected.

## Robot selection

Panda is the default. `environment.robot_id: flexiv_rizon4s_grav` selects Rizon 4S with the Grav parallel gripper for all five task IDs on CPU/SB3 and GPU/MJLab. Profiles include both USB-A and Type-C. Flexiv supports `insert_only` RL training, checkpoint resume, and RL evaluation. Collection, IL evaluation, bimanual operation, and `grasp_then_insert` are unsupported and return an error. This integration does not include hardware deployment or Isaac Lab/DisplayPort tasks.

Each robot has its own arm model, gripper joints, torque limits, TCP, and sensors. Flexiv's Grav gripper has six coupled hinges. Both robots use the existing six-dimensional Cartesian actions, task observations, and rewards. Flexiv uses 0.5 ms physics steps with the existing 20 ms control interval. CPU Flexiv recomputes constants after mass/gravcomp updates and uses multi-contact collision detection without the noslip post-solver. Panda keeps its existing physics settings.

The Grav fingertip collision model uses a flat box sized from the manufacturer mesh, with the original visual mesh and linkage. It has not been calibrated against hardware. Its angular actuator uses stiffness 200 Nm/rad, damping 4 Nm·s/rad and effort limit 2 Nm; Panda slide-joint gain values cannot be reused with these hinges. Checkpoint loading checks the robot metadata and asset hashes. It rejects Panda checkpoints on Flexiv and resume attempts after a model change.

## Policy coverage

| Adapter | Tasks | Inputs and behavior |
| --- | --- | --- |
| ACT | All five task IDs | Task-specific observations, actions, and checkpoints |
| DP | All five task IDs | Model-specific conversion and diffusion execution |
| RDP | All five task IDs | Reactive decoding runs in the policy service |
| ViTacFormer | All five task IDs | Dual RGB, Cartesian proprioception, and wrist F/T as a tactile proxy |
| π0.5 | All five task IDs | Visual-only dual RGB and task prompt; no state/wrench input; external base weights for fine-tuning |

The adapters share collection and evaluation tools. Install each adapter in its own environment, and train a checkpoint for the selected task.

## Not included

Wall pivoting, snap-fit, surface processing, virtual guidance, universal control, interpretability experiments, xArm/Flexiv deployment, and hardware/teleoperation designs remain in historical archives. FTP is not a release baseline. Fine-grained failure attribution and contact-mask AA/MA metrics are not part of the released evaluation contract.

Datasets, trained weights, and paper results must be obtained or reproduced separately. Old development configurations and checkpoint formats are unsupported.
