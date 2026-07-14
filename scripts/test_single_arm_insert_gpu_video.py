from __future__ import annotations

import csv
import os
import sys
import inspect
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.gpu_video import (  # noqa: E402
    CapturedEpisode,
    GPU_ACTOR_FORMAT,
    GPU_VIDEO_TASK_VERSION,
    PolicyRollout,
    ReplayState,
    _render_policy_camera,
    _torch_device,
    _validate_observation_device,
    _restore_replay_frame,
    atomic_video_writer,
    episode_reset_keys,
    freeze_active_worlds,
    initial_recurrent_state,
    render_gpu_video_artifacts,
    rollout_policy_on_gpu,
    select_render_trajectories,
    validate_gpu_video_task,
    video_artifact_paths,
)
from dexjoco.sim.mjx.single_arm_insert import (  # noqa: E402
    GPU_XML_PATH,
    SOCKET_TOP_LOCAL_Z,
    SingleArmInsertMjxEnv,
    default_config,
    keypoint_distance,
    world_contact_diagnostics,
)
from dexjoco.sim.single_arm_insert_contract import ACTOR_FIELD_DIMS  # noqa: E402
from dexjoco.training.policy_export import export_recurrent_actor  # noqa: E402
from dexjoco.training.single_arm_insert_config import (  # noqa: E402
    compose_single_arm_config,
    resolved_config,
)
from dexjoco.training.single_arm_insert_visualization import (  # noqa: E402
    EVAL_METRIC_FIELDS,
    OBSERVED_SOCKET_COLOR,
    TRUE_SOCKET_COLOR,
    add_socket_markers_to_scene,
    metric_row,
)


def _task(**overrides):
    task = {
        "backend": "mjx_warp",
        "task_version": 2,
        "actor_format": "dexjoco_rsl_rl_recurrent_actor_v3",
    }
    task.update(overrides)
    return task


@pytest.fixture(autouse=True)
def isolate_imageio_ffmpeg_sigint_environment():
    name = "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"
    missing = object()
    previous = os.environ.get(name, missing)
    try:
        yield
    finally:
        if previous is missing:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def test_gpu_video_task_constants_and_valid_contract():
    assert GPU_VIDEO_TASK_VERSION == 2
    assert GPU_ACTOR_FORMAT == "dexjoco_rsl_rl_recurrent_actor_v3"
    assert validate_gpu_video_task(_task()) == _task()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"backend": "mujoco"}, "backend.*mjx_warp"),
        ({"task_version": 1}, "task_version.*2"),
        ({"actor_format": "legacy"}, "actor_format.*v3"),
    ],
)
def test_gpu_video_task_rejects_incompatible_contract(override, message):
    with pytest.raises(ValueError, match=message):
        validate_gpu_video_task(_task(**override))


def test_initial_recurrent_state_is_zero_and_episode_major():
    hidden, cell = initial_recurrent_state(
        layers=2,
        episodes=3,
        hidden_size=5,
        device=torch.device("cpu"),
    )

    assert hidden.shape == (2, 3, 5)
    assert cell.shape == (2, 3, 5)
    assert torch.count_nonzero(hidden) == 0
    assert torch.count_nonzero(cell) == 0


def test_select_render_trajectories_keeps_only_prefix():
    values = ["episode-0", "episode-1", "episode-2"]

    assert select_render_trajectories(values, 2) == values[:2]


@pytest.mark.parametrize("render_episodes", [0, -1, 4])
def test_select_render_trajectories_rejects_invalid_count(render_episodes):
    with pytest.raises(ValueError, match="0 < render_episodes <= episodes"):
        select_render_trajectories([1, 2, 3], render_episodes)


def test_episode_reset_keys_use_explicit_seed_plus_lane_index():
    import jax
    import jax.numpy as jp

    expected = jp.stack([jax.random.PRNGKey(70), jax.random.PRNGKey(71)])

    np.testing.assert_array_equal(episode_reset_keys(70, 2), expected)


def test_keypoint_distance_is_zero_for_matching_local_z_axes():
    rotation = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    distance = keypoint_distance(
        peg_position=np.asarray([0.1, -0.2, 0.3]),
        peg_rotation=rotation,
        socket_position=np.asarray([0.1, -0.2, 0.3]),
        socket_rotation=rotation,
    )

    assert distance == pytest.approx(0.0, abs=1.0e-12)


def test_mjv_scene_marker_adapter_adds_true_and_observed_spheres():
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    scene = mujoco.MjvScene(model, maxgeom=2)

    add_socket_markers_to_scene(
        scene,
        true_position=np.asarray([0.1, 0.2, 0.3]),
        observed_position=np.asarray([0.4, 0.5, 0.6]),
    )

    assert scene.ngeom == 2
    assert scene.geoms[0].type == mujoco.mjtGeom.mjGEOM_SPHERE
    assert scene.geoms[1].type == mujoco.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_allclose(scene.geoms[0].pos, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(scene.geoms[1].pos, [0.4, 0.5, 0.6])


def test_gpu_artifact_names_match_cpu_and_never_combine_policies(tmp_path):
    paths = video_artifact_paths(
        tmp_path,
        policy_names=("trained", "random"),
        cameras=("front", "wrist"),
    )

    assert {path.name for path in paths.values()} == {
        "trained_front.mp4",
        "trained_wrist.mp4",
        "random_front.mp4",
        "random_wrist.mp4",
    }
    assert all("combined" not in path.name for path in paths.values())
    assert all("trained_vs_random" not in path.name for path in paths.values())


class _RecordingVideoWriter:
    def __init__(self, path, *, fail_append=False, fail_close=False):
        self.path = Path(path)
        self.fail_append = fail_append
        self.fail_close = fail_close
        self.frames = []

    def append_data(self, frame):
        if self.fail_append:
            self.path.write_bytes(b"partial")
            raise RuntimeError("encode append failed")
        self.frames.append(np.asarray(frame))

    def close(self):
        self.path.write_bytes(b"encoded")
        if self.fail_close:
            raise RuntimeError("encode close failed")


def test_atomic_video_writer_replaces_only_after_successful_close(
    monkeypatch, tmp_path
):
    import imageio.v2 as imageio

    opened = []

    def open_writer(path, *, fps):
        opened.append((Path(path), fps))
        return _RecordingVideoWriter(path)

    monkeypatch.setattr(imageio, "get_writer", open_writer)
    final_path = tmp_path / "trained_front.mp4"

    with atomic_video_writer(final_path, fps=50) as writer:
        assert opened == [(tmp_path / "trained_front.tmp.mp4", 50)]
        assert not final_path.exists()
        writer.append_data(np.zeros((2, 2, 3), dtype=np.uint8))

    assert final_path.read_bytes() == b"encoded"
    assert not (tmp_path / "trained_front.tmp.mp4").exists()


def test_atomic_video_writer_forces_imageio_ffmpeg_sigint_inheritance(
    monkeypatch, tmp_path
):
    import imageio.v2 as imageio
    from imageio_ffmpeg._utils import _popen_kwargs

    observed = []

    def open_writer(path, *, fps):
        observed.append(
            (
                os.environ["IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"],
                _popen_kwargs(prevent_sigint=True)["preexec_fn"],
            )
        )
        return _RecordingVideoWriter(path)

    monkeypatch.setenv("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "0")
    monkeypatch.setattr(imageio, "get_writer", open_writer)

    with atomic_video_writer(tmp_path / "trained_front.mp4", fps=50):
        pass

    assert observed == [("1", None)]


def test_atomic_video_writer_leaves_no_artifact_when_close_fails(
    monkeypatch, tmp_path
):
    import imageio.v2 as imageio

    monkeypatch.setattr(
        imageio,
        "get_writer",
        lambda path, *, fps: _RecordingVideoWriter(path, fail_close=True),
    )
    final_path = tmp_path / "trained_front.mp4"

    with pytest.raises(RuntimeError, match="encode close failed"):
        with atomic_video_writer(final_path, fps=50):
            pass

    assert not final_path.exists()
    assert not (tmp_path / "trained_front.tmp.mp4").exists()


def test_atomic_video_writer_cleans_temporary_file_when_open_fails(
    monkeypatch, tmp_path
):
    import imageio.v2 as imageio

    def fail_open(path, *, fps):
        Path(path).write_bytes(b"partial")
        raise RuntimeError("encode open failed")

    monkeypatch.setattr(imageio, "get_writer", fail_open)
    final_path = tmp_path / "trained_front.mp4"

    with pytest.raises(RuntimeError, match="encode open failed"):
        with atomic_video_writer(final_path, fps=50):
            pass

    assert not final_path.exists()
    assert not (tmp_path / "trained_front.tmp.mp4").exists()


@pytest.mark.parametrize("failure", ["open", "append", "close"])
def test_atomic_video_writer_preserves_existing_artifact_on_failure(
    monkeypatch, tmp_path, failure
):
    import imageio.v2 as imageio

    final_path = tmp_path / "trained_front.mp4"
    final_path.write_bytes(b"previous-complete-video")

    def open_writer(path, *, fps):
        if failure == "open":
            Path(path).write_bytes(b"partial")
            raise RuntimeError("encode open failed")
        return _RecordingVideoWriter(
            path,
            fail_append=failure == "append",
            fail_close=failure == "close",
        )

    monkeypatch.setattr(imageio, "get_writer", open_writer)
    with pytest.raises(RuntimeError, match=f"encode {failure} failed"):
        with atomic_video_writer(final_path, fps=50) as writer:
            writer.append_data(np.zeros((2, 2, 3), dtype=np.uint8))

    assert final_path.read_bytes() == b"previous-complete-video"
    assert not (tmp_path / "trained_front.tmp.mp4").exists()


def _fake_policy_rollout(model):
    data = mujoco.MjData(model)
    states = ReplayState(
        qpos=data.qpos[None].copy(),
        qvel=data.qvel[None].copy(),
        mocap_pos=data.mocap_pos[None].copy(),
        mocap_quat=data.mocap_quat[None].copy(),
        xfrc_applied=data.xfrc_applied[None].copy(),
    )
    episode = CapturedEpisode(
        states=states,
        normalized_wrenches=np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
        true_socket_positions=np.asarray([[0.1, 0.2, 0.3]]),
        observed_socket_positions=np.asarray([[0.4, 0.5, 0.6]]),
    )
    return PolicyRollout(
        rows=[metric_row("trained", 0, 0, 1.0, {})],
        episodes=[episode],
        aggregate={"episodes": 1},
        timings={
            "gpu_rollout_seconds": 1.0,
            "device_transfer_seconds": 0.5,
        },
    )


def test_render_policy_camera_injects_both_socket_markers_into_scene(
    monkeypatch, tmp_path
):
    from contextlib import contextmanager

    import dexjoco.training.gpu_video as gpu_video

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    observed_geoms = []

    class SceneRecordingRenderer:
        def __init__(self, call_model, *, height, width):
            self.scene = mujoco.MjvScene(call_model, maxgeom=4)
            self.height = height
            self.width = width

        def update_scene(self, data, *, camera):
            self.scene.ngeom = 0

        def render(self):
            observed_geoms.extend(
                (
                    geom.type,
                    geom.pos.copy(),
                    geom.rgba.copy(),
                )
                for geom in self.scene.geoms[: self.scene.ngeom]
            )
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        def close(self):
            pass

    class FrameWriter:
        def append_data(self, frame):
            pass

    @contextmanager
    def fake_atomic_writer(path, *, fps, encode_timing):
        yield FrameWriter()

    monkeypatch.setattr(mujoco, "Renderer", SceneRecordingRenderer)
    monkeypatch.setattr(gpu_video, "atomic_video_writer", fake_atomic_writer)

    _render_policy_camera(
        model=model,
        rollout=_fake_policy_rollout(model),
        output_path=tmp_path / "trained_front.mp4",
        camera="front",
        overlay_enabled=True,
        clip_obs=5.0,
        fps=50,
    )

    assert len(observed_geoms) == 2
    assert all(
        geom_type == mujoco.mjtGeom.mjGEOM_SPHERE
        for geom_type, _, _ in observed_geoms
    )
    np.testing.assert_allclose(observed_geoms[0][1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(observed_geoms[1][1], [0.4, 0.5, 0.6])
    np.testing.assert_allclose(
        observed_geoms[0][2], np.asarray(TRUE_SOCKET_COLOR) / 255.0
    )
    np.testing.assert_allclose(
        observed_geoms[1][2], np.asarray(OBSERVED_SOCKET_COLOR) / 255.0
    )


def test_render_policy_camera_closes_renderer_when_overlay_creation_fails(
    monkeypatch, tmp_path
):
    import dexjoco.training.gpu_video as gpu_video

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    renderers = []

    class CloseRecordingRenderer:
        def __init__(self, call_model, *, height, width):
            self.closed = False
            renderers.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(mujoco, "Renderer", CloseRecordingRenderer)
    monkeypatch.setattr(
        gpu_video,
        "PolicyVideoOverlay",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("overlay failed")),
    )

    with pytest.raises(RuntimeError, match="overlay failed"):
        _render_policy_camera(
            model=model,
            rollout=_fake_policy_rollout(model),
            output_path=tmp_path / "trained_front.mp4",
            camera="front",
            overlay_enabled=True,
            clip_obs=5.0,
            fps=50,
        )

    assert len(renderers) == 1
    assert renderers[0].closed is True


def test_render_and_encode_timings_only_measure_owned_operations(
    monkeypatch, tmp_path
):
    import imageio.v2 as imageio
    import dexjoco.training.gpu_video as gpu_video

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    clock = [0.0]

    def advance(seconds):
        clock[0] += seconds

    class TimingRenderer:
        def __init__(self, call_model, *, height, width):
            self.height = height
            self.width = width

        def update_scene(self, data, *, camera):
            advance(7.0)

        def render(self):
            advance(11.0)
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        def close(self):
            advance(13.0)

    class TimingWriter:
        def __init__(self, path):
            self.path = Path(path)

        def append_data(self, frame):
            advance(3.0)

        def close(self):
            advance(5.0)
            self.path.write_bytes(b"encoded")

    def open_writer(path, *, fps):
        advance(2.0)
        return TimingWriter(path)

    monkeypatch.setattr(gpu_video.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(mujoco, "Renderer", TimingRenderer)
    monkeypatch.setattr(imageio, "get_writer", open_writer)

    render_seconds, encode_seconds = _render_policy_camera(
        model=model,
        rollout=_fake_policy_rollout(model),
        output_path=tmp_path / "trained_front.mp4",
        camera="front",
        overlay_enabled=False,
        clip_obs=5.0,
        fps=50,
    )

    assert render_seconds == pytest.approx(18.0)
    assert encode_seconds == pytest.approx(10.0)
    assert clock[0] == pytest.approx(41.0)


def test_artifact_orchestrator_keeps_metrics_and_completed_video_on_failure(
    monkeypatch, tmp_path
):
    import dexjoco.training.gpu_video as gpu_video

    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    rollout = _fake_policy_rollout(model)
    completed_path = tmp_path / "trained_front.mp4"

    def fail_second_camera(*, output_path, **kwargs):
        if Path(output_path).name == "trained_wrist.mp4":
            raise RuntimeError("ffmpeg failed")
        Path(output_path).write_bytes(b"completed-front")
        return 0.1, 0.2

    monkeypatch.setattr(
        gpu_video, "_render_policy_camera", fail_second_camera
    )

    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        render_gpu_video_artifacts(
            {"trained": rollout},
            model,
            tmp_path,
            cameras=("front", "wrist"),
        )

    assert completed_path.read_bytes() == b"completed-front"
    assert (tmp_path / "eval_metrics.csv").is_file()
    assert (tmp_path / "reward_curve.png").is_file()


def test_replay_frame_restores_gpu_state_and_only_forwards_cpu_physics(
    monkeypatch,
):
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body mocap="true"/>
            <body><freejoint/><geom type="sphere" size="0.01"/></body>
          </worldbody>
        </mujoco>
        """
    )
    source = mujoco.MjData(model)
    source.qpos[:] = [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
    source.qvel[:] = np.arange(model.nv)
    source.mocap_pos[:] = [[0.4, 0.5, 0.6]]
    source.mocap_quat[:] = [[1.0, 0.0, 0.0, 0.0]]
    source.xfrc_applied[:] = np.arange(model.nbody * 6).reshape(model.nbody, 6)
    states = ReplayState(
        qpos=source.qpos[None].copy(),
        qvel=source.qvel[None].copy(),
        mocap_pos=source.mocap_pos[None].copy(),
        mocap_quat=source.mocap_quat[None].copy(),
        xfrc_applied=source.xfrc_applied[None].copy(),
    )
    target = mujoco.MjData(model)
    original_forward = mujoco.mj_forward
    forward_calls = []

    def recording_forward(call_model, call_data):
        forward_calls.append((call_model, call_data))
        original_forward(call_model, call_data)

    monkeypatch.setattr(mujoco, "mj_forward", recording_forward)
    monkeypatch.setattr(
        mujoco,
        "mj_step",
        lambda *_args, **_kwargs: pytest.fail("CPU replay must not step"),
    )

    _restore_replay_frame(model, target, states, 0)

    assert forward_calls == [(model, target)]
    for name in ReplayState.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(target, name), getattr(source, name))


def test_shared_contact_pool_is_filtered_by_world_before_body_pairs():
    diagnostics0 = world_contact_diagnostics(
        contact_dist=np.asarray([-0.1, -0.2, -0.3, -0.9]),
        contact_geom=np.asarray([[0, 1], [2, 3], [1, 3], [0, 1]]),
        contact_worldid=np.asarray([0, 1, 1, 0]),
        ncontact=3,
        world_id=0,
        geom_body_ids=np.asarray([10, 20, 30, 40]),
        finger_body_ids=np.asarray([10]),
        hand_body_ids=np.asarray([10, 30]),
        peg_body_id=20,
        socket_body_id=40,
    )
    diagnostics1 = world_contact_diagnostics(
        contact_dist=np.asarray([-0.1, -0.2, -0.3, -0.9]),
        contact_geom=np.asarray([[0, 1], [2, 3], [1, 3], [0, 1]]),
        contact_worldid=np.asarray([0, 1, 1, 0]),
        ncontact=3,
        world_id=1,
        geom_body_ids=np.asarray([10, 20, 30, 40]),
        finger_body_ids=np.asarray([10]),
        hand_body_ids=np.asarray([10, 30]),
        peg_body_id=20,
        socket_body_id=40,
    )

    assert diagnostics0 == {
        "contact_count": 1,
        "finger_peg_max_penetration": pytest.approx(0.1),
        "hand_socket_max_penetration": pytest.approx(0.0),
        "peg_socket_max_penetration": pytest.approx(0.0),
    }
    assert diagnostics1 == {
        "contact_count": 2,
        "finger_peg_max_penetration": pytest.approx(0.0),
        "hand_socket_max_penetration": pytest.approx(0.2),
        "peg_socket_max_penetration": pytest.approx(0.3),
    }


def test_freeze_active_worlds_only_adopts_shared_warp_leaves_whole():
    previous = {
        "data": {
            "qpos": np.asarray([[1.0], [2.0], [3.0]]),
            "_impl": {
                "nacon": np.asarray([1]),
                "contact__dist": np.asarray([-0.1, 1.0, 1.0, 1.0]),
                "qM": np.asarray([[10.0], [20.0], [30.0]]),
                "cacc": np.asarray([[[11.0]], [[21.0]], [[31.0]]]),
            },
        },
        "reward": np.asarray([4.0, 5.0, 6.0]),
    }
    candidate = {
        "data": {
            "qpos": np.asarray([[101.0], [102.0], [103.0]]),
            "_impl": {
                "nacon": np.asarray([3]),
                "contact__dist": np.asarray([-1.1, -1.2, -1.3, 1.0]),
                "qM": np.asarray([[110.0], [120.0], [130.0]]),
                "cacc": np.asarray([[[111.0]], [[121.0]], [[131.0]]]),
            },
        },
        "reward": np.asarray([104.0, 105.0, 106.0]),
    }

    frozen = freeze_active_worlds(
        previous=previous,
        candidate=candidate,
        active=np.asarray([True, False, True]),
    )

    np.testing.assert_array_equal(
        frozen["data"]["qpos"], [[101.0], [2.0], [103.0]]
    )
    np.testing.assert_array_equal(frozen["reward"], [104.0, 5.0, 106.0])
    np.testing.assert_array_equal(frozen["data"]["_impl"]["nacon"], [3])
    np.testing.assert_array_equal(
        frozen["data"]["_impl"]["contact__dist"],
        [-1.1, -1.2, -1.3, 1.0],
    )
    np.testing.assert_array_equal(
        frozen["data"]["_impl"]["qM"], [[110.0], [20.0], [130.0]]
    )
    np.testing.assert_array_equal(
        frozen["data"]["_impl"]["cacc"],
        [[[111.0]], [[21.0]], [[131.0]]],
    )


class _DeviceOnlyActor:
    def __init__(self, parameter_devices, buffer_devices):
        self._parameters = [
            SimpleNamespace(device=device) for device in parameter_devices
        ]
        self._buffers = [
            SimpleNamespace(device=device) for device in buffer_devices
        ]

    def parameters(self):
        return iter(self._parameters)

    def buffers(self):
        return iter(self._buffers)


def test_actor_rejects_mixed_cuda_device_ordinals():
    actor = _DeviceOnlyActor(
        [torch.device("cuda:0")],
        [torch.device("cuda:1")],
    )

    with pytest.raises(ValueError, match="one CUDA device"):
        _torch_device(actor)


def test_observation_rejects_actor_cuda_ordinal_mismatch():
    with pytest.raises(ValueError, match="same CUDA device ordinal"):
        _validate_observation_device(
            torch.device("cuda:0"), torch.device("cuda:1")
        )


class _NonUnitNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.linspace(-0.4, 0.4, 25))
        self.register_buffer("variance", torch.linspace(0.5, 2.0, 25))

    def forward(self, observation):
        return (observation - self.mean) / torch.sqrt(self.variance)


class _GpuVideoPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_obs_normalizer = _NonUnitNormalizer()
        self.memory_a = nn.Module()
        self.memory_a.rnn = nn.LSTM(25, 8, 1)
        self.actor_layer_norm = nn.Identity()
        self.actor = nn.Linear(8, 6)
        self.actor_obs_normalization = True


class _RecordingScriptActor:
    def __init__(self, module):
        self.module = module
        self.normalizer = module.normalizer
        self.observations = []

    def parameters(self):
        return self.module.parameters()

    def buffers(self):
        return self.module.buffers()

    def forward_with_normalized(self, observation, hidden, cell):
        self.observations.append(observation.detach().clone())
        return self.module.forward_with_normalized(observation, hidden, cell)


@pytest.fixture(scope="module")
def gpu_rollout_inputs(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real MJX-Warp rollout test")
    cfg = compose_single_arm_config(
        "train",
        overrides=[
            "simulation.backend=mjx_warp",
            "simulation.gpu.num_envs_per_device=2",
        ],
    )
    data = resolved_config(cfg)
    nominal_model = mujoco.MjModel.from_xml_path(str(GPU_XML_PATH))
    peg_body = nominal_model.body("industreal_round_peg_8mm").id
    data["environment"]["held_peg_mass"] = float(
        nominal_model.body_mass[peg_body] * 60.0
    )
    config = default_config(data["environment"], data["simulation"])
    config.episode_length = 2
    env = SingleArmInsertMjxEnv(
        policy_config=data["policy"],
        config=config,
    )

    torch.manual_seed(7)
    policy = _GpuVideoPolicy()
    with torch.no_grad():
        policy.actor.weight[:2].zero_()
        policy.actor.bias.copy_(
            torch.tensor([2.5, -2.5, 0.2, 0.2, 0.2, 0.2])
        )
    actor_path = tmp_path_factory.mktemp("gpu-video") / "actor.ts"
    export_recurrent_actor(
        policy,
        actor_path,
        checkpoint_path=actor_path.parent / "model_1.pt",
    )
    actor = _RecordingScriptActor(
        torch.jit.load(str(actor_path), map_location="cuda:0").eval()
    )
    metadata = {
        "backend": "mjx_warp",
        "task_version": GPU_VIDEO_TASK_VERSION,
        "actor_format": GPU_ACTOR_FORMAT,
        "observation_size": 25,
        "action_size": 6,
        "recurrent_hidden_size": 8,
        "recurrent_num_layers": 1,
    }
    return env, actor, metadata, actor.observations


def _rollout(inputs, policy_name):
    env, actor, metadata, _ = inputs
    return rollout_policy_on_gpu(
        raw_env=env,
        actor=actor,
        metadata=metadata,
        episodes=2,
        render_episodes=1,
        max_steps=4,
        seed=1234,
        policy_name=policy_name,
    )


@pytest.fixture(scope="module")
def gpu_policy_rollouts(gpu_rollout_inputs):
    return {
        "trained": _rollout(gpu_rollout_inputs, "trained"),
        "random": _rollout(gpu_rollout_inputs, "random"),
    }


def _numeric_rows(rows):
    return np.asarray(
        [
            [row["reward"], row["action_norm"], row["action_delta_norm"]]
            for row in rows
        ]
    )


def _assert_warp_repeat_is_stable(first, second, *, bitwise_seeded_action):
    first_values = _numeric_rows(first.rows)
    second_values = _numeric_rows(second.rows)
    first_steps = [
        index for index, row in enumerate(first.rows) if row["step"] == 0
    ]
    # Warp contact atomics are not bitwise deterministic.  Seeded action
    # generation is exact at the common initial state; subsequent trained
    # actions and rewards are bounded after small solver-ordering drift.
    if bitwise_seeded_action:
        np.testing.assert_array_equal(
            first_values[first_steps, 1:], second_values[first_steps, 1:]
        )
    else:
        np.testing.assert_allclose(
            first_values[first_steps, 1:],
            second_values[first_steps, 1:],
            rtol=0.0,
            atol=1.0e-6,
        )
    np.testing.assert_allclose(
        first_values[:, 0],
        second_values[:, 0],
        rtol=0.03,
        atol=0.02,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        first_values[:, 1:],
        second_values[:, 1:],
        rtol=0.01,
        atol=0.001,
        equal_nan=True,
    )


def _actor_field_slice(actor_fields, field):
    offset = 0
    for name in actor_fields:
        width = ACTOR_FIELD_DIMS[name]
        if name == field:
            return slice(offset, offset + width)
        offset += width
    raise AssertionError(f"missing actor field: {field}")


def test_real_gpu_rollout_is_batched_deterministic_and_host_captured(
    gpu_rollout_inputs, gpu_policy_rollouts
):
    trained = gpu_policy_rollouts["trained"]
    trained_repeat = _rollout(gpu_rollout_inputs, "trained")
    random = gpu_policy_rollouts["random"]
    random_repeat = _rollout(gpu_rollout_inputs, "random")

    assert set(trained.timings) == {
        "gpu_rollout_seconds",
        "device_transfer_seconds",
    }
    assert trained.timings["gpu_rollout_seconds"] >= 0.0
    assert trained.timings["device_transfer_seconds"] >= 0.0
    assert trained.aggregate["episodes"] == 2
    assert trained.aggregate["mean_episode_length"] == 2.0
    assert len(trained.rows) == 4
    assert all(
        [row["step"] for row in trained.rows if row["episode"] == episode]
        == [0, 1]
        for episode in range(2)
    )
    assert len(trained.episodes) == 1
    assert all(tuple(row) == EVAL_METRIC_FIELDS for row in trained.rows)
    _assert_warp_repeat_is_stable(
        trained, trained_repeat, bitwise_seeded_action=False
    )
    _assert_warp_repeat_is_stable(
        random, random_repeat, bitwise_seeded_action=True
    )
    assert not np.allclose(
        _numeric_rows(trained.rows)[:, 1],
        _numeric_rows(random.rows)[:, 1],
    )

    captured = trained.episodes[0]
    assert isinstance(captured.states, ReplayState)
    assert set(ReplayState.__dataclass_fields__) == {
        "qpos",
        "qvel",
        "mocap_pos",
        "mocap_quat",
        "xfrc_applied",
    }
    assert captured.states.qpos.shape[0] == len(captured.normalized_wrenches)
    assert not hasattr(captured.states, "data")
    assert len(captured.true_socket_positions) == len(
        captured.normalized_wrenches
    )
    assert len(captured.observed_socket_positions) == len(
        captured.normalized_wrenches
    )
    assert isinstance(captured.states.qpos, np.ndarray)
    assert isinstance(captured.normalized_wrenches, np.ndarray)
    assert captured.normalized_wrenches.shape[1] == 6
    assert captured.true_socket_positions.shape[1] == 3
    assert captured.observed_socket_positions.shape[1] == 3
    assert not np.array_equal(
        captured.true_socket_positions,
        captured.observed_socket_positions,
    )

    env, actor, _, recorded_observations = gpu_rollout_inputs
    np.testing.assert_allclose(
        [row["held_peg_mass_scale"] for row in trained.rows],
        60.0,
        rtol=1.0e-6,
    )
    np.testing.assert_allclose(
        [row["held_peg_mass"] for row in trained.rows],
        env._env_config["held_peg_mass"],
        rtol=1.0e-6,
    )

    actor_observations = torch.stack(
        [observation[0] for observation in recorded_observations[:2]]
    ).cpu().numpy()
    with torch.inference_mode():
        expected_normalized = actor.normalizer(
            torch.as_tensor(actor_observations, device="cuda:0")
        ).cpu().numpy()
    wrench_slice = _actor_field_slice(
        env._task_contract.actor_fields, "wrist_wrench"
    )
    np.testing.assert_allclose(
        captured.normalized_wrenches,
        expected_normalized[:, wrench_slice],
        rtol=0.0,
        atol=0.0,
    )
    replay_data = mujoco.MjData(env.mj_model)
    expected_true = []
    expected_observed = []
    fingertip_slice = _actor_field_slice(
        env._task_contract.actor_fields, "fingertip_position"
    )
    for step in range(len(actor_observations)):
        replay_data.qpos[:] = captured.states.qpos[step]
        replay_data.qvel[:] = captured.states.qvel[step]
        replay_data.mocap_pos[:] = captured.states.mocap_pos[step]
        replay_data.mocap_quat[:] = captured.states.mocap_quat[step]
        replay_data.xfrc_applied[:] = captured.states.xfrc_applied[step]
        mujoco.mj_forward(env.mj_model, replay_data)
        socket_offset = np.empty(3)
        mujoco.mju_rotVecQuat(
            socket_offset,
            np.asarray([0.0, 0.0, SOCKET_TOP_LOCAL_Z]),
            replay_data.mocap_quat[env._socket_mocap],
        )
        true_position = (
            replay_data.mocap_pos[env._socket_mocap] + socket_offset
        )
        fingertip_position = replay_data.site_xpos[env._pinch_site].copy()
        expected_true.append(true_position)
        expected_observed.append(
            fingertip_position - actor_observations[step, fingertip_slice]
        )
    np.testing.assert_allclose(
        captured.true_socket_positions, expected_true, rtol=0.0, atol=2.0e-6
    )
    np.testing.assert_allclose(
        captured.observed_socket_positions,
        expected_observed,
        rtol=0.0,
        atol=3.0e-5,
    )

    hidden, cell = initial_recurrent_state(1, 1, 8, "cuda:0")
    previous_filtered = torch.zeros(6, device="cuda:0")
    episode_rows = [row for row in trained.rows if row["episode"] == 0]
    with torch.inference_mode():
        first_observation = torch.as_tensor(
            actor_observations[:1], device="cuda:0"
        )
        first_raw, first_hidden, first_cell, _ = actor.forward_with_normalized(
            first_observation, hidden, cell
        )
        memory_raw, _, _, _ = actor.forward_with_normalized(
            first_observation, first_hidden, first_cell
        )
        assert not torch.equal(first_raw[:, 2:], memory_raw[:, 2:])

        for step, observation in enumerate(actor_observations):
            raw_action, hidden, cell, _ = actor.forward_with_normalized(
                torch.as_tensor(observation[None], device="cuda:0"),
                hidden,
                cell,
            )
            assert torch.max(torch.abs(raw_action)) > 1.0
            clipped = torch.clip(raw_action[0], -1.0, 1.0)
            filtered = 0.07 * clipped + 0.93 * previous_filtered
            assert episode_rows[step]["action_norm"] == pytest.approx(
                torch.linalg.norm(filtered).item(), abs=1.0e-6
            )
            assert episode_rows[step]["action_delta_norm"] == pytest.approx(
                torch.linalg.norm(filtered - previous_filtered).item(),
                abs=1.0e-6,
            )
            previous_filtered = filtered

    import dexjoco.training.gpu_video as gpu_video

    source = inspect.getsource(gpu_video)
    assert "scripts.train_single_arm_insert_sb3" not in source
    assert "_make_single_env" not in source
    assert source.count("jax.device_get(") == 1


def test_real_gpu_artifacts_decode_with_overlay_and_cpu_compatible_outputs(
    gpu_rollout_inputs, gpu_policy_rollouts, tmp_path
):
    import imageio.v2 as imageio

    env, _, _, _ = gpu_rollout_inputs
    model = env.mj_model
    original_size = (
        int(model.vis.global_.offwidth),
        int(model.vis.global_.offheight),
    )
    model.vis.global_.offwidth = 320
    model.vis.global_.offheight = 240
    try:
        result = render_gpu_video_artifacts(
            gpu_policy_rollouts,
            model,
            tmp_path,
            cameras=("front", "wrist"),
            overlay_enabled=True,
            clip_obs=5.0,
            fps=50,
        )
    finally:
        model.vis.global_.offwidth, model.vis.global_.offheight = original_size

    expected_names = {
        "trained_front.mp4",
        "trained_wrist.mp4",
        "random_front.mp4",
        "random_wrist.mp4",
    }
    assert {Path(path).name for path in result["videos"]} == expected_names
    assert not list(tmp_path.glob("*.tmp.mp4"))
    assert not list(tmp_path.glob("*combined*.mp4"))
    assert not list(tmp_path.glob("trained_vs_random_*.mp4"))
    for name in expected_names:
        reader = imageio.get_reader(tmp_path / name)
        try:
            frame = reader.get_data(0)
        finally:
            reader.close()
        assert frame.shape == (240, 320, 3)
        panel = frame[12:218, 82:308]
        assert float(panel.mean()) < float(frame.mean())
        assert panel.std() > 10.0

    with (tmp_path / "eval_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(len(rollout.rows) for rollout in gpu_policy_rollouts.values())
    assert {row["policy"] for row in rows} == {"trained", "random"}
    assert (tmp_path / "reward_curve.png").is_file()
    assert set(result["timings"]) == {
        "gpu_rollout_seconds",
        "device_transfer_seconds",
        "render_seconds",
        "encode_seconds",
    }
    assert all(value >= 0.0 for value in result["timings"].values())
    assert "mj_step(" not in inspect.getsource(render_gpu_video_artifacts)
