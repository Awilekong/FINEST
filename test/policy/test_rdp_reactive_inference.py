from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.common import canonical_hash
from policy.RDP.contract import (
    RDP_CONTRACT_INSERT_ONLY_7D,
    RDP_CONTRACT_V1,
    RDP_CONTRACT_V2,
    ImageTransform,
)
from policy.RDP.inference import (
    ReactiveRDPInferenceEngine,
    action_thresholds,
    load_dataset_contract,
    validate_checkpoint_dataset,
)

from policy.RDP.reactive_runner import (
    EnsembleBuffer,
    ObservationHistory,
    ReactiveRunnerConfig,
    absolute_target_to_finest_delta,
    benchmark_observation_to_rdp,
    latent_action_with_runner_fields,
    split_latent_buffer_action,
)


def test_packaged_checkpoint_binds_local_metadata_without_training_dataset(tmp_path):
    checkpoint = tmp_path / "package" / "model.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"test weight placeholder")
    metadata = {"task_mode": "insert_only", "environment_identity": {"task_id": "regular_insert"}}
    sidecar = checkpoint.parent / "dataset_meta.json"
    sidecar.write_text(json.dumps(metadata))
    config = types.SimpleNamespace(task=types.SimpleNamespace(dataset_path="/missing/original/training/data"))
    validate_checkpoint_dataset(checkpoint, config, metadata)
    with pytest.raises(ValueError, match="differs"):
        validate_checkpoint_dataset(checkpoint, config, {**metadata, "task_mode": "grasp_then_insert"})


def _pose9(yaw: float, position: tuple[float, float, float]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    matrix = Rotation.from_euler("z", yaw).as_matrix()
    rotation6d = matrix[:, :2].T.reshape(6)
    return np.asarray((*position, *rotation6d), dtype=np.float32)


def test_observation_history_matches_upstream_newest_first_downsampling() -> None:
    history = ObservationHistory()
    for value in range(5):
        history.append(
            {"x": np.asarray([value], dtype=np.float32)}
        )
    selected = history.get_obs(2, 2)
    np.testing.assert_array_equal(selected["x"].reshape(-1), [2, 4])

    history.clear()
    history.append({"x": np.asarray([7], dtype=np.float32)})
    padded = history.get_obs(3, 4)
    np.testing.assert_array_equal(padded["x"].reshape(-1), [7, 7, 7])


def test_rdp_action_thresholds_use_current_insertion_contract() -> None:
    position, yaw = action_thresholds({"safety_profile": "tail_safe"})
    np.testing.assert_allclose(position, [0.010, 0.010, 0.007])
    assert yaw == pytest.approx(0.035)

    position, yaw = action_thresholds({"safety_profile": "current"})
    np.testing.assert_allclose(position, [0.02, 0.02, 0.02])
    assert yaw == pytest.approx(0.097)


def test_upstream_new_ensemble_and_latent_packing() -> None:
    buffer = EnsembleBuffer(ensemble_mode="new")
    buffer.add_action(np.asarray([[10.0], [11.0], [12.0]]), 0)
    np.testing.assert_array_equal(buffer.get_action(), [10.0])
    buffer.add_action(np.asarray([[20.0], [21.0]]), 1)
    np.testing.assert_array_equal(buffer.get_action(), [20.0])

    latent = np.arange(12, dtype=np.float32).reshape(3, 4)
    base = _pose9(0.2, (0.1, 0.2, 0.3))
    packed = latent_action_with_runner_fields(
        latent,
        base_absolute_action=base,
        n_obs_steps=2,
        dataset_obs_temporal_downsample_ratio=4,
    )
    unpacked_latent, unpacked_base, extended_step = (
        split_latent_buffer_action(packed[1])
    )
    np.testing.assert_array_equal(unpacked_latent, latent[1])
    np.testing.assert_array_equal(unpacked_base, base)
    assert extended_step == 9


def test_absolute_tcp_target_is_only_adapted_at_hardware_boundary() -> None:
    current = _pose9(0.2, (0.1, -0.2, 0.3))
    target = np.concatenate(
        (
            _pose9(0.25, (0.11, -0.204, 0.302)),
            np.asarray([0.04], dtype=np.float32),
        )
    )
    action = absolute_target_to_finest_delta(
        target,
        current,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
    )
    np.testing.assert_allclose(
        action[[0, 1, 2]],
        [1.0, -0.4, 2.0 / 7.0],
        atol=5.0e-6,
    )
    np.testing.assert_allclose(action[3:5], 0.0)
    np.testing.assert_allclose(action[5], 0.05 / 0.035, atol=2.0e-6)

    lag_aware = absolute_target_to_finest_delta(
        target,
        current,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        current_commanded_yaw=0.1,
    )
    np.testing.assert_allclose(lag_aware[5], 0.15 / 0.035, atol=2.0e-6)

    high_current = _pose9(0.0, (0.0, 0.0, 1.02))
    high_target = np.concatenate(
        (
            _pose9(0.0, (0.0, 0.0, 1.08)),
            np.asarray([0.04], dtype=np.float32),
        )
    )
    no_real_robot_clip = absolute_target_to_finest_delta(
        high_target,
        high_current,
        position_threshold=np.asarray([0.01, 0.01, 0.01]),
        yaw_threshold=0.035,
        tcp_position_clip=None,
    )
    np.testing.assert_allclose(no_real_robot_clip[2], 6.0, atol=1.0e-5)


class _FakeReactivePolicy:
    device = torch.device("cpu")

    def __init__(self, gripper_width: float = 0.04) -> None:
        self.latent_calls = 0
        self.decoder_steps: list[int] = []
        self.gripper_width = gripper_width

    def reset(self) -> None:
        self.latent_calls = 0
        self.decoder_steps.clear()

    def predict_action(self, *_args, **_kwargs):
        self.latent_calls += 1
        return {"action": torch.zeros((1, 57, 4), dtype=torch.float32)}

    def predict_from_latent_action(
        self,
        _latent,
        _extended,
        extended_obs_last_step,
        _dataset_ratio,
    ):
        self.decoder_steps.append(int(extended_obs_last_step))
        action = torch.zeros((1, 1, 10), dtype=torch.float32)
        action[0, 0, 0] = 0.001
        action[0, 0, 3] = 1.0
        action[0, 0, 7] = 1.0
        action[0, 0, 9] = self.gripper_width
        return {"action": action}


def _benchmark_observation() -> dict:
    return {
        "task": {"task_id": "charger_insert"},
        "state": {
            "eef_pos": np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
            "eef_quat_wxyz": np.asarray(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float32
            ),
            "wrist_wrench_processed": np.arange(6, dtype=np.float32),
            "gripper_width": np.asarray([0.055], dtype=np.float32),
        },
        "images": {
            "front": np.zeros((16, 16, 3), dtype=np.uint8),
            "wrist": np.zeros((16, 16, 3), dtype=np.uint8),
        },
    }


@pytest.mark.parametrize(
    ("raw_width", "expected_width"),
    [(-5.0e-5, 0.0), (0.08005, 0.08)],
)
def test_grasp_observation_clips_only_mechanical_boundary_error(
    raw_width: float,
    expected_width: float,
) -> None:
    observation = _benchmark_observation()
    observation["state"]["gripper_width"] = np.asarray(
        [raw_width], dtype=np.float32
    )
    diagnostics = {}

    converted = benchmark_observation_to_rdp(
        observation,
        image_transform=ImageTransform(
            mode="letterbox", height=16, width=16
        ),
        nominal_gripper_width=0.04,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
        contract=RDP_CONTRACT_V2,
        diagnostics=diagnostics,
    )

    assert converted["left_robot_gripper_width"][0] == pytest.approx(
        expected_width
    )
    assert diagnostics["observed_gripper_width_raw"] == pytest.approx(
        raw_width
    )
    assert diagnostics["observed_gripper_width"] == pytest.approx(
        expected_width
    )
    assert diagnostics["observed_gripper_width_clipped"] is True


@pytest.mark.parametrize("raw_width", [-1.0e-3, 0.081, np.nan, np.inf])
def test_grasp_observation_rejects_invalid_physical_width(
    raw_width: float,
) -> None:
    observation = _benchmark_observation()
    observation["state"]["gripper_width"] = np.asarray(
        [raw_width], dtype=np.float32
    )

    with pytest.raises(ValueError, match="RDP gripper observation"):
        benchmark_observation_to_rdp(
            observation,
            image_transform=ImageTransform(
                mode="letterbox", height=16, width=16
            ),
            nominal_gripper_width=0.04,
            image_mapping={
                "external_img": "front",
                "left_wrist_img": "wrist",
            },
            contract=RDP_CONTRACT_V2,
        )


def test_grasp_observation_boundary_diagnostics_reach_step_log() -> None:
    policy = _FakeReactivePolicy()
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=ReactiveRunnerConfig(),
        image_transform=ImageTransform(
            mode="letterbox", height=16, width=16
        ),
        nominal_gripper_width=0.04,
        contract=RDP_CONTRACT_V2,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
    )
    observation = _benchmark_observation()
    observation["state"]["gripper_width"] = np.asarray(
        [-5.0e-5], dtype=np.float32
    )

    _, diagnostics = engine.predict_step(observation)

    assert diagnostics["observed_gripper_width_raw"] == pytest.approx(
        -5.0e-5
    )
    assert diagnostics["observed_gripper_width"] == pytest.approx(0.0)
    assert diagnostics["observed_gripper_width_clipped"] is True


def test_reactive_engine_decodes_fresh_wrench_each_control_step() -> None:
    policy = _FakeReactivePolicy()
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=ReactiveRunnerConfig(),
        image_transform=ImageTransform(
            mode="letterbox", height=16, width=16
        ),
        nominal_gripper_width=0.04,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
    )
    engine.reset()
    first, first_diagnostics = engine.predict_step(_benchmark_observation())
    second, second_diagnostics = engine.predict_step(_benchmark_observation())

    assert policy.latent_calls == 1
    assert policy.decoder_steps == [16, 25, 17, 26]
    assert first_diagnostics["latent_inference"] is True
    assert second_diagnostics["latent_inference"] is False
    np.testing.assert_allclose(first[0], 0.1, atol=1.0e-6)
    np.testing.assert_allclose(second[0], 0.1, atol=1.0e-6)


def test_dataset_environment_can_be_recovered_for_old_conversion(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "converted"
    source = tmp_path / "source"
    dataset.mkdir()
    source.mkdir()
    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
        "safety_profile": "tail_safe",
    }
    identity = {
        "task_id": "charger_insert",
        "task_variant": "charger_insert_v1",
        "asset_id": "charger_z_v1",
        "asset_sha256": None,
        "environment_sha256": canonical_hash(environment),
    }
    source_meta = {
        "environment_identity": identity,
        "environment_config": environment,
    }
    source_meta_path = source / "dataset_meta.json"
    source_meta_path.write_text(json.dumps(source_meta), encoding="utf-8")
    converted_meta = {
        "task_mode": "insert_only",
        "rdp_contract": RDP_CONTRACT_V1.to_metadata(),
        "expected_rdp_relative_action": True,
        "converted_control_dt": 0.02,
        "source_dataset": str(source),
        "source_dataset_meta_sha256": canonical_hash(source_meta),
        "identity": {
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "asset_sha256": None,
        },
    }
    (dataset / "dataset_meta.json").write_text(
        json.dumps(converted_meta), encoding="utf-8"
    )
    environment_path = tmp_path / "environment.yaml"
    environment_path.write_text(
        yaml.safe_dump({"environment": environment}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="contract mismatch"):
        load_dataset_contract(
            dataset,
            environment_config_path=environment_path,
        )


class _FakeEngine:
    runner = ReactiveRunnerConfig()
    contract = RDP_CONTRACT_INSERT_ONLY_7D

    def reset(self) -> None:
        return None

    def predict_step(self, _observation):
        return np.zeros(7, dtype=np.float32), {"control_step": 0}


class _FakeGraspEngine(_FakeEngine):
    contract = RDP_CONTRACT_V2

    def predict_step(self, _observation):
        return np.asarray([0.0] * 6 + [0.04], dtype=np.float32), {
            "control_step": 0
        }


def test_rdp_protocol_forces_one_fresh_observation_per_action(
    tmp_path: Path,
    monkeypatch,
) -> None:
    try:
        import loguru  # noqa: F401
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "loguru",
            types.SimpleNamespace(logger=object()),
        )
    from benchmark.protocol import validate_policy_metadata
    from policy.RDP.deploy_policy import RDPPolicyAdapter

    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
    }
    adapter = RDPPolicyAdapter(
        _FakeEngine(),
        checkpoint=tmp_path / "latest.ckpt",
        checkpoint_epoch=50,
        dataset_metadata={"dataset": "test"},
        environment_identity={
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "environment_sha256": canonical_hash(environment),
        },
        environment_config=environment,
    )
    validate_policy_metadata(adapter.metadata)
    assert adapter.metadata["execution"]["response_horizon"] == 1
    assert adapter.metadata["capabilities"]["action_execution_owner"] == (
        "policy_server"
    )
    assert adapter.metadata["observation_requirements"] == {
        "state_fields": [
            "eef_pos",
            "eef_quat_wxyz",
            "wrist_wrench_processed",
        ],
        "image_fields": ["front", "wrist"],
    }
    adapter.reset({"task_id": "charger_insert"})
    prediction = adapter.predict(
        {"task": {"task_id": "charger_insert"}}
    )
    assert prediction.action.shape == (7,)


def test_rdp_grasp_protocol_declares_and_returns_7d_actions(
    tmp_path: Path,
) -> None:
    from policy.RDP.deploy_policy import RDPPolicyAdapter

    environment = {
        "task_id": "charger_insert",
        "asset_id": "charger_z_v1",
    }
    adapter = RDPPolicyAdapter(
        _FakeGraspEngine(),
        checkpoint=tmp_path / "latest.ckpt",
        checkpoint_epoch=50,
        dataset_metadata={"dataset": "test"},
        environment_identity={
            "task_id": "charger_insert",
            "task_variant": "charger_insert_v1",
            "asset_id": "charger_z_v1",
            "asset_sha256": "asset-sha256",
            "environment_sha256": canonical_hash(environment),
        },
        environment_config=environment,
        backend="mjlab",
    )

    assert adapter.metadata["backend"] == "mjlab"
    assert adapter.metadata["task_mode"] == "grasp_then_insert"
    assert adapter.metadata["action_spec"]["spec_id"] == (
        "single_arm_delta_pose_gripper_7d"
    )
    assert adapter.metadata["observation_requirements"]["state_fields"][-1] == (
        "gripper_width"
    )
    adapter.reset({"task_id": "charger_insert"})
    prediction = adapter.predict(
        {"task": {"task_id": "charger_insert"}}
    )
    assert prediction.action.shape == (7,)
    assert prediction.action[6] == pytest.approx(0.04)


def test_grasp_mode_keeps_width_while_reactive_buffer_warms_up() -> None:
    policy = _FakeReactivePolicy()
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=ReactiveRunnerConfig(),
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        nominal_gripper_width=0.04,
        contract=RDP_CONTRACT_V2,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
    )
    engine.reset()
    engine.control_step = 1

    action, diagnostics = engine.predict_step(_benchmark_observation())

    assert diagnostics["buffer_empty"] is True
    assert action.shape == (7,)
    np.testing.assert_allclose(action[:6], 0.0)
    np.testing.assert_allclose(action[6], 0.055)


def test_grasp_mode_clips_finite_predicted_gripper_width() -> None:
    policy = _FakeReactivePolicy(gripper_width=0.081)
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=ReactiveRunnerConfig(),
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        nominal_gripper_width=0.04,
        contract=RDP_CONTRACT_V2,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
    )

    action, diagnostics = engine.predict_step(_benchmark_observation())

    assert action[6] == pytest.approx(0.08)
    assert diagnostics["predicted_gripper_width"] == pytest.approx(0.081)
    assert diagnostics["commanded_gripper_width"] == pytest.approx(0.08)
    assert diagnostics["gripper_width_clipped"] is True


def test_grasp_mode_rejects_nonfinite_predicted_gripper_width() -> None:
    policy = _FakeReactivePolicy(gripper_width=float("nan"))
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=ReactiveRunnerConfig(),
        image_transform=ImageTransform(
            mode="letterbox",
            height=16,
            width=16,
        ),
        nominal_gripper_width=0.04,
        contract=RDP_CONTRACT_V2,
        position_threshold=np.asarray([0.01, 0.01, 0.007]),
        yaw_threshold=0.035,
        image_mapping={
            "external_img": "front",
            "left_wrist_img": "wrist",
        },
    )

    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.predict_step(_benchmark_observation())
