import importlib.util
from pathlib import Path


def _load_script_module():
    script_path = Path(__file__).with_name("check_gear_pick_place.py")
    spec = importlib.util.spec_from_file_location("check_gear_pick_place", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_video_argument_enables_offscreen_rendering(tmp_path):
    module = _load_script_module()
    video_path = tmp_path / "gear_pick_place.mp4"

    args = module.parse_args(["--video", str(video_path)])

    assert args.video == video_path
    assert args.fps == 60
    assert args.teleport_ik is False
    assert args.move_steps == 300
    assert args.max_cartesian_step == 0.01
    assert module.configure_rendering(args.human, args.video) == "rgb_array"


def test_video_fps_and_teleport_ik_arguments_are_explicit():
    module = _load_script_module()

    args = module.parse_args(["--fps", "30", "--teleport-ik"])

    assert args.fps == 30
    assert args.teleport_ik is True


def test_defaults_use_stable_gripper_parameters():
    module = _load_script_module()

    args = module.parse_args([])

    assert args.gripper_force_limit == 40.0
    assert args.gripper_stiffness == 7500.0
    assert args.gripper_damping == 173.0


def test_gear_collision_stays_enabled_during_approach_by_default():
    module = _load_script_module()

    args = module.parse_args([])

    assert args.disable_gear_collision_during_approach is False


def test_gear_collision_can_be_disabled_during_approach_explicitly():
    module = _load_script_module()

    args = module.parse_args(["--disable-gear-collision-during-approach"])

    assert args.disable_gear_collision_during_approach is True


def test_set_gear_collision_enabled_toggles_medium_gear_collision_meshes_only():
    import mujoco
    from pathlib import Path

    module = _load_script_module()

    arena = (Path(__file__).resolve().parents[1]
             / "dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single_gear.xml")
    model = mujoco.MjModel.from_xml_path(str(arena))
    peg_body = model.body("industreal_round_peg_8mm").id

    class FakeBase:
        _model = model
        _peg_body_id = peg_body

    class FakeEnv:
        unwrapped = FakeBase()

    def kinds(geom_id):
        mid = int(model.geom_dataid[geom_id])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) if mid >= 0 else ""
        return name or ""

    peg_geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == peg_body]
    collision = [g for g in peg_geoms if not kinds(g).endswith("_visual")]
    visual = [g for g in peg_geoms if kinds(g).endswith("_visual")]
    assert collision and visual, "expected both collision meshes and a visual mesh on the peg"

    module.set_gear_collision_enabled(FakeEnv(), False)
    assert all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in collision)
    # the visual mesh must stay non-colliding either way
    assert all(model.geom_contype[g] == 0 for g in visual)

    module.set_gear_collision_enabled(FakeEnv(), True)
    assert all(model.geom_contype[g] == 1 and model.geom_conaffinity[g] == 1 for g in collision)
    assert all(model.geom_contype[g] == 0 for g in visual)


def test_move_pinch_to_default_mode_uses_continuous_physical_mocap_steps():
    import numpy as np

    module = _load_script_module()
    settle_calls = []

    def fake_settle(env, steps, human, sleep_s, video_writer=None):
        settle_calls.append(
            (
                steps,
                env.unwrapped._data.mocap_pos[0].copy(),
                env.unwrapped._data.mocap_quat[0].copy(),
            )
        )

    module.settle = fake_settle

    class FakeData:
        mocap_pos = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
        mocap_quat = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    class FakeBase:
        _data = FakeData()
        _mocap_ids = {"single": 0}

        def _down_quat(self, yaw):
            return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _solve_ik_to_site_pose(self, pos, quat):
            raise AssertionError("default mode must not use IK teleport")

    class FakeEnv:
        unwrapped = FakeBase()

    module.move_pinch_to(
        FakeEnv(),
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
        yaw=0.0,
        steps=4,
        human=False,
        sleep_s=0.0,
        max_cartesian_step=None,
    )

    positions = [call[1] for call in settle_calls]
    assert [call[0] for call in settle_calls] == [1, 1, 1, 1]
    assert np.allclose(positions[0], [0.25, 0.0, 0.0])
    assert np.allclose(positions[-1], [1.0, 0.0, 0.0])


def test_move_pinch_to_teleport_mode_uses_existing_ik_behavior():
    import numpy as np

    module = _load_script_module()
    solve_calls = []
    settle_calls = []

    def fake_settle(env, steps, human, sleep_s, video_writer=None):
        settle_calls.append(steps)

    module.settle = fake_settle

    class FakeData:
        mocap_pos = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
        mocap_quat = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    class FakeBase:
        _data = FakeData()
        _mocap_ids = {"single": 0}

        def _down_quat(self, yaw):
            return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _solve_ik_to_site_pose(self, pos, quat):
            solve_calls.append((pos.copy(), quat.copy()))
            return True

    class FakeEnv:
        unwrapped = FakeBase()

    module.move_pinch_to(
        FakeEnv(),
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
        yaw=0.0,
        steps=4,
        human=False,
        sleep_s=0.0,
        teleport_ik=True,
    )

    assert len(solve_calls) == 1
    assert settle_calls == [4]


if __name__ == "__main__":
    test_video_argument_enables_offscreen_rendering(Path("/tmp"))
    test_video_fps_and_teleport_ik_arguments_are_explicit()
    test_defaults_use_stable_gripper_parameters()
    test_gear_collision_stays_enabled_during_approach_by_default()
    test_gear_collision_can_be_disabled_during_approach_explicitly()
    test_set_gear_collision_enabled_toggles_medium_gear_collision_meshes_only()
    test_move_pinch_to_default_mode_uses_continuous_physical_mocap_steps()
    test_move_pinch_to_teleport_mode_uses_existing_ik_behavior()
