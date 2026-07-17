# Gear Assembly Asset Expansion Design

## Goal

Add Isaac-derived Factory GearMesh assembly assets to the existing InsertJoco workspace while keeping the current Franka Panda arm, Panda gripper, controller stack, camera setup, and single-arm task interface.

## Scope

The first deliverable is a loadable single-arm gear assembly environment named `gear_assembly_single`. It replaces the table objects with the gear base, seated side gears, and free medium gear from `../xuan/transfer`, but it does not rewrite the environment into a gear-specific RL task yet.

## Asset Source

Use `../xuan/transfer/gear_mesh_hole_rplus_2mm.xml` as the source MJCF because its README identifies the 2 mm radial-clearance proxy as a practical default. Copy the local visual OBJ files from `../xuan/transfer/assets/visual/`.

## Architecture

Create a project-local gear asset directory under `dexjoco/dexjoco/sim/envs/xmls/gear_assembly/`. Generate a MuJoCo include file `gear_assembly_objects.xml` containing only gear assets and gear world bodies, excluding the standalone Panda arm from the transfer scene.

Create a new single-arm arena `arena_insertjoco_single_gear.xml` by reusing the current single-arm arena layout and replacing the original peg/socket includes with `gear_assembly_objects.xml`.

Keep compatibility with the existing Python environment code by renaming or aliasing the free medium gear as `industreal_round_peg_8mm` and the fixed gear base as `industreal_tray_insert_round_peg_8mm`. This lets `PandaSingleAssemblyRLEnv` find the existing body and joint names without introducing a separate environment class.

## Compatibility Requirements

- The Franka Panda arm remains `insertjoco_panda_hand.xml`.
- The new task uses the existing single-arm control path.
- The environment must expose the existing `assembly_peg_pos`, `assembly_peg_quat`, `assembly_socket_pos`, and `assembly_socket_quat` sensors.
- The first validation target is MuJoCo load/reset/step, not physically exact gear transmission.
- Gear transmission by contact is explicitly out of scope for this first pass because the transfer README notes that convex proxy contacts may not produce stable gear ratios.

## Validation

Run a focused MuJoCo XML load check for `arena_insertjoco_single_gear.xml`, then instantiate `CONFIG_MAPPING["gear_assembly_single"]().get_environment(...)` and run reset plus one zero-action step.
