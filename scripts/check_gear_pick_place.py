import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Scripted pick-and-place check for gear_assembly_single.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--human", action="store_true", help="Render with the MuJoCo viewer.")
    parser.add_argument("--settle-steps", type=int, default=80)
    parser.add_argument("--move-steps", type=int, default=300)
    parser.add_argument(
        "--max-cartesian-step",
        type=float,
        default=0.01,
        help="Maximum meters moved per smooth Cartesian step.",
    )
    parser.add_argument("--place-x", type=float, default=-0.02)
    parser.add_argument("--place-y", type=float, default=-0.18)
    parser.add_argument("--lift-height", type=float, default=0.10)
    parser.add_argument("--lift-threshold", type=float, default=0.03)
    parser.add_argument("--pregrasp-z-offset", type=float, default=0.10)
    parser.add_argument("--grasp-z-offset", type=float, default=0.0)
    parser.add_argument("--close-width", type=float, default=0.0)
    parser.add_argument("--gripper-force-limit", type=float, default=40.0)
    parser.add_argument("--gripper-stiffness", type=float, default=7500.0)
    parser.add_argument("--gripper-damping", type=float, default=173.0)
    parser.add_argument("--debug-contacts", action="store_true")
    parser.add_argument("--video", type=Path, default=None, help="Write an offscreen MP4 video.")
    parser.add_argument("--fps", type=int, default=60, help="FPS for MP4 video output.")
    parser.add_argument(
        "--teleport-ik",
        action="store_true",
        help="Use the old IK teleport behavior before each motion segment.",
    )
    parser.add_argument(
        "--disable-gear-collision-during-approach",
        action="store_true",
        help="Temporarily disable medium gear collision while moving to the grasp pose.",
    )
    parser.add_argument("--sleep", type=float, default=0.01)
    return parser.parse_args(argv)


def configure_rendering(human: bool, video: Path | None = None) -> str | None:
    if video is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        return "rgb_array"
    if human:
        os.environ.pop("MUJOCO_GL", None)
        return "human"
    os.environ.setdefault("MUJOCO_GL", "egl")
    return None


def render_if_needed(env, human: bool, sleep_s: float, video_writer=None) -> None:
    if not human and video_writer is None:
        return
    frames = env.render()
    if video_writer is not None:
        video_writer.append_data(frames[0])
    time.sleep(sleep_s)


def settle(env, steps: int, human: bool, sleep_s: float, video_writer=None) -> None:
    base = env.unwrapped
    for _ in range(steps):
        tau = base._compute_arm_torque(reset_controller=True)
        base._last_arm_tau = tau.copy()
        base._data.ctrl[base._panda_ctrl_ids["single"]] = tau
        base._apply_peg_gravity_compensation()
        import mujoco

        mujoco.mj_step(base._model, base._data)
        render_if_needed(env, human, sleep_s, video_writer)


def set_gripper(env, width: float, steps: int, human: bool, sleep_s: float, video_writer=None) -> None:
    base = env.unwrapped
    for _ in range(steps):
        tau = base._compute_arm_torque(reset_controller=True)
        base._last_arm_tau = tau.copy()
        base._data.ctrl[base._panda_ctrl_ids["single"]] = tau
        base._set_gripper_width("single", width)
        base._apply_peg_gravity_compensation()
        import mujoco

        mujoco.mj_step(base._model, base._data)
        render_if_needed(env, human, sleep_s, video_writer)


def _normalized_lerp_quat(start: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    start = np.asarray(start, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if float(np.dot(start, target)) < 0.0:
        target = -target
    quat = (1.0 - alpha) * start + alpha * target
    return quat / np.linalg.norm(quat)


def move_pinch_to(
    env,
    pos: np.ndarray,
    yaw: float,
    steps: int,
    human: bool,
    sleep_s: float,
    video_writer=None,
    teleport_ik: bool = False,
    max_cartesian_step: float | None = None,
) -> None:
    base = env.unwrapped
    quat = base._down_quat(yaw)
    mocap_id = base._mocap_ids["single"]
    if teleport_ik:
        base._solve_ik_to_site_pose(pos, quat)
        base._data.mocap_pos[mocap_id] = pos
        base._data.mocap_quat[mocap_id] = quat
        settle(env, steps, human, sleep_s, video_writer)
        return

    start_pos = base._data.mocap_pos[mocap_id].copy()
    start_quat = base._data.mocap_quat[mocap_id].copy()
    target_pos = np.asarray(pos, dtype=np.float64)
    target_quat = np.asarray(quat, dtype=np.float64)
    target_quat = target_quat / np.linalg.norm(target_quat)
    if max_cartesian_step is not None and max_cartesian_step > 0.0:
        distance = float(np.linalg.norm(target_pos - start_pos))
        steps = max(steps, int(np.ceil(distance / max_cartesian_step)))
    for step in range(steps):
        alpha = float(step + 1) / float(steps)
        base._data.mocap_pos[mocap_id] = (1.0 - alpha) * start_pos + alpha * target_pos
        base._data.mocap_quat[mocap_id] = _normalized_lerp_quat(start_quat, target_quat, alpha)
        settle(env, 1, human, sleep_s, video_writer)


def print_relevant_contacts(env, label: str) -> None:
    base = env.unwrapped
    gear_body_id = base._peg_body_id
    finger_body_ids = {
        base._model.body("left_finger").id,
        base._model.body("right_finger").id,
    }
    contacts = []
    for index in range(base._data.ncon):
        contact = base._data.contact[index]
        body1 = int(base._model.geom_bodyid[contact.geom1])
        body2 = int(base._model.geom_bodyid[contact.geom2])
        if gear_body_id in (body1, body2) or body1 in finger_body_ids or body2 in finger_body_ids:
            contacts.append(
                (
                    base._model.body(body1).name,
                    base._model.body(body2).name,
                    float(contact.dist),
                )
            )
    print(f"{label}: ncon={base._data.ncon} relevant_contacts={len(contacts)}")
    for item in contacts[:20]:
        print("  contact", item)


def set_gear_collision_enabled(env, enabled: bool) -> None:
    import mujoco

    base = env.unwrapped
    value = 1 if enabled else 0
    for geom_id in range(base._model.ngeom):
        if int(base._model.geom_bodyid[geom_id]) != base._peg_body_id:
            continue
        # Toggle the per-tooth/hub collision meshes but never the visual mesh -- a
        # visual mesh collider is convexified into a solid disc with no teeth.
        mesh_id = int(base._model.geom_dataid[geom_id])
        if mesh_id < 0:
            continue
        mesh_name = mujoco.mj_id2name(base._model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
        if mesh_name.endswith("_visual"):
            continue
        base._model.geom_contype[geom_id] = value
        base._model.geom_conaffinity[geom_id] = value


def set_gear_pose(env, pos: np.ndarray, yaw: float = 0.0) -> None:
    base = env.unwrapped
    quat = np.asarray([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)
    base._set_free_joint_pose(base._peg_qpos_adr, base._peg_qvel_adr, pos, quat)
    import mujoco

    mujoco.mj_forward(base._model, base._data)


def main(argv=None):
    args = parse_args(argv)
    render_mode = configure_rendering(args.human, args.video)

    from dexjoco.tasks.mappings import CONFIG_MAPPING

    env = CONFIG_MAPPING["gear_assembly_single"]().get_environment(
        policy_mode=True,
        render_mode=render_mode,
        camera_keys=("front",),
        seed=args.seed,
        gripper_force_limit=args.gripper_force_limit,
        gripper_stiffness=args.gripper_stiffness,
        gripper_damping=args.gripper_damping,
    )
    base = env.unwrapped
    video_writer = None

    try:
        env.reset(seed=args.seed)
        gear_body_id = base._peg_body_id
        initial_pos = base._data.xpos[gear_body_id].copy()
        yaw = 0.0
        pregrasp_pos = initial_pos + np.array([0.0, 0.0, args.pregrasp_z_offset])
        print(f"initial_gear_pos={initial_pos}")

        if args.video is not None:
            import imageio.v2 as imageio

            args.video.parent.mkdir(parents=True, exist_ok=True)
            video_writer = imageio.get_writer(args.video, fps=args.fps)

        render_if_needed(env, args.human, args.sleep, video_writer)

        if args.disable_gear_collision_during_approach:
            set_gear_collision_enabled(env, False)
        set_gripper(env, 0.04, args.settle_steps, args.human, args.sleep, video_writer)
        move_pinch_to(
            env,
            pregrasp_pos,
            yaw,
            args.move_steps,
            args.human,
            args.sleep,
            video_writer,
            args.teleport_ik,
            args.max_cartesian_step,
        )
        move_pinch_to(
            env,
            initial_pos + np.array([0.0, 0.0, args.grasp_z_offset]),
            yaw,
            args.move_steps,
            args.human,
            args.sleep,
            video_writer,
            args.teleport_ik,
            args.max_cartesian_step,
        )
        set_gear_pose(env, initial_pos, yaw)
        if args.disable_gear_collision_during_approach:
            set_gear_collision_enabled(env, True)
        if args.debug_contacts:
            print(f"pinch_after_approach={base._data.site_xpos[base.pinch_site_id]}")
            print(f"gear_after_approach={base._data.xpos[gear_body_id]}")
            print(
                "pinch_to_gear_after_approach="
                f"{np.linalg.norm(base._data.site_xpos[base.pinch_site_id] - base._data.xpos[gear_body_id]):.6f}"
            )
        set_gripper(env, args.close_width, args.settle_steps, args.human, args.sleep, video_writer)
        if args.debug_contacts:
            print_relevant_contacts(env, "after_close")

        lift_target = initial_pos + np.array([0.0, 0.0, args.lift_height])
        move_pinch_to(
            env,
            lift_target,
            yaw,
            args.move_steps,
            args.human,
            args.sleep,
            video_writer,
            args.teleport_ik,
            args.max_cartesian_step,
        )
        lifted_pos = base._data.xpos[gear_body_id].copy()
        if args.debug_contacts:
            print_relevant_contacts(env, "after_lift")
        lifted_delta = float(lifted_pos[2] - initial_pos[2])

        place_pos = np.array([args.place_x, args.place_y, lifted_pos[2]], dtype=np.float64)
        move_pinch_to(
            env,
            place_pos,
            yaw,
            args.move_steps,
            args.human,
            args.sleep,
            video_writer,
            args.teleport_ik,
            args.max_cartesian_step,
        )
        set_gripper(env, 0.04, args.settle_steps, args.human, args.sleep, video_writer)
        settle(env, args.settle_steps, args.human, args.sleep, video_writer)
        final_pos = base._data.xpos[gear_body_id].copy()

        print(f"lifted_gear_pos={lifted_pos}")
        print(f"final_gear_pos={final_pos}")
        print(f"lifted_delta_z={lifted_delta:.6f}")
        print(f"final_xy_error_to_place={np.linalg.norm(final_pos[:2] - place_pos[:2]):.6f}")
        print(f"pick_success={lifted_delta >= args.lift_threshold}")
        if args.video is not None:
            print(f"video_path={args.video}")
    finally:
        if video_writer is not None:
            video_writer.close()
        env.close()


if __name__ == "__main__":
    main()
