"""FTP-1 policy server for the shared InsertJoco evaluation protocol."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmark.common import atomic_write_json
from benchmark.common import canonical_hash
from benchmark.common import file_sha256
from benchmark.common import repo_path
from benchmark.console import console
from benchmark.contract import BENCHMARK_OBSERVATION_CONTRACT_ID
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.protocol import POLICY_METADATA_VERSION
from benchmark.protocol import PROTOCOL_VERSION
from benchmark.protocol import PolicyPrediction
from benchmark.protocol import WebSocketPolicyServer

from .action_adapter import ftp1_uas_to_insertjoco_actions
from .config import Ftp1ServeConfig
from .config import load_serve_config
from .contract import FTP1_ZARR_CONTRACT_V2
from .observation_adapter import Ftp1ModelInputs
from .observation_adapter import build_ftp1_model_inputs


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/serve_circle_2mm.yaml"


class Ftp1InferenceEngineProtocol(Protocol):
    checkpoint_path: Path
    checkpoint_step: int
    chunk_size: int
    model_action_dim: int
    model_config: dict[str, Any]
    train_config: dict[str, Any]

    def predict(
        self,
        inputs: Ftp1ModelInputs,
        noise: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]: ...


def _load_dataset_metadata(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Dataset metadata must be a JSON mapping: {path}")
    environment = value.get("environment_config")
    identity = value.get("environment_identity")
    if not isinstance(environment, dict) or not isinstance(identity, dict):
        raise ValueError("Dataset metadata must contain environment config and identity")
    contract = FTP1_ZARR_CONTRACT_V2
    expected_identity = {
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": contract.asset_id,
    }
    mismatches = {
        key: (identity.get(key), expected)
        for key, expected in expected_identity.items()
        if identity.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Dataset environment identity mismatch: {mismatches}")
    if value.get("action_spec") != SINGLE_ARM_DELTA_POSE_6D.to_metadata():
        raise ValueError("Dataset action spec does not match FTP-1 deployment")
    if canonical_hash(environment) != identity.get("environment_sha256"):
        raise ValueError("Dataset environment config hash does not match its identity")
    return value


class Ftp1PolicyAdapter:
    """Build FTP-1 inputs and return executable InsertJoco action chunks."""

    def __init__(
        self,
        engine: Ftp1InferenceEngineProtocol,
        dataset_metadata: dict[str, Any],
        *,
        dataset_metadata_sha256: str,
    ) -> None:
        contract = FTP1_ZARR_CONTRACT_V2
        if engine.chunk_size != 32 or engine.model_action_dim != 120:
            raise ValueError("FTP-1 engine dimensions differ from the frozen contract")
        self.engine = engine
        self._rng: np.random.Generator | None = None
        self._query_index = 0
        self._metadata = {
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "ftp1",
            "supported_task_ids": [contract.task_id],
            "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
            "action_chunk_size": 31,
            "chunk_execution": "sequential_non_overlapping",
            "temporal_aggregation": False,
            "capabilities": {
                "observation_contract": BENCHMARK_OBSERVATION_CONTRACT_ID,
                "preprocessing_owner": "policy_server",
                "action_normalization": "server_denormalized",
                "session_reset": "required",
                "action_execution_owner": "evaluation",
                "supported_action_execution": [
                    "sequential_non_overlapping",
                    "receding_horizon",
                ],
            },
            "control_hz": contract.fps,
            "checkpoint_path": str(engine.checkpoint_path),
            "checkpoint_step": int(engine.checkpoint_step),
            "inference_model_config": dict(engine.model_config),
            "inference_representation_config": {
                key: engine.train_config[key]
                for key in (
                    "proprioception_pose_rep",
                    "action_pose_rep",
                    "proprioception_joint_rep",
                    "action_joint_rep",
                )
            },
            "environment_config": dataset_metadata["environment_config"],
            "environment_identity": dataset_metadata["environment_identity"],
            "source_dataset": dataset_metadata.get("dataset_name"),
            "source_dataset_meta_sha256": dataset_metadata_sha256,
            "model_input_contract": contract.to_metadata(),
            "model_input_mapping": {
                "images": {
                    "front": "camera_ego_rgb_0",
                    "wrist": "right_wrist_camera_rgb_0",
                },
                "state": {
                    "joint_pos": "UAS[9:16]",
                    "gripper_width": "UAS[44]",
                },
                "tactile": "right_tactile_grippertorque",
                "prompt": f"{contract.task_instruction}.",
            },
            "action_conversion": {
                "model_output": "FTP-1 UAS relative pose9d",
                "drop_time_index": 0,
                "translation": contract.evaluation_translation_conversion,
                "environment_action": SINGLE_ARM_DELTA_POSE_6D.spec_id,
            },
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id", ""))
        if task_id != FTP1_ZARR_CONTRACT_V2.task_id:
            raise ValueError(f"FTP-1 does not support task_id={task_id!r}")
        seed = episode_context.get("seed")
        if not isinstance(seed, int):
            raise ValueError("FTP-1 reset requires an integer evaluation seed")
        self._rng = np.random.default_rng(seed)
        self._query_index = 0
        return {
            "buffer_owner": "benchmark_client",
            "buffered_actions": 0,
            "inference_seed": seed,
        }

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        if self._rng is None:
            raise RuntimeError("FTP-1 reset is required before inference")
        state = observation.get("state")
        if not isinstance(state, dict):
            raise ValueError("FTP-1 requires a benchmark state mapping")
        try:
            current_position = np.asarray(state["eef_pos"], dtype=np.float64)
            current_quat = np.asarray(state["eef_quat_wxyz"], dtype=np.float64)
            commanded_yaw = float(state["commanded_yaw"])
            control_dt = float(state["control_dt"])
            position_threshold = np.asarray(
                state["position_action_threshold"], dtype=np.float64
            )
            rotation_threshold = np.asarray(
                state["rotation_action_threshold"], dtype=np.float64
            )
        except KeyError as error:
            raise ValueError(
                f"FTP-1 benchmark state is missing {error.args[0]!r}"
            ) from error
        if not np.isclose(control_dt, FTP1_ZARR_CONTRACT_V2.control_dt, atol=1.0e-12):
            raise ValueError(
                f"FTP-1 requires control_dt={FTP1_ZARR_CONTRACT_V2.control_dt}, got {control_dt}"
            )

        inputs = build_ftp1_model_inputs(observation)
        noise = self._rng.standard_normal(
            (self.engine.chunk_size, self.engine.model_action_dim),
            dtype=np.float32,
        )
        uas_actions, engine_diagnostics = self.engine.predict(inputs, noise)
        actions, conversion_diagnostics = ftp1_uas_to_insertjoco_actions(
            uas_actions,
            current_position=current_position,
            current_quat_wxyz=current_quat,
            commanded_yaw=commanded_yaw,
            position_threshold=position_threshold,
            rotation_threshold=rotation_threshold,
        )
        diagnostics = {
            **dict(engine_diagnostics),
            **conversion_diagnostics,
            "query_index": self._query_index,
            "current_eef_position": current_position.astype(np.float32),
            "current_eef_quat_wxyz": current_quat.astype(np.float32),
            "model_uas_shape": list(np.asarray(uas_actions).shape),
            "action_chunk_shape": list(actions.shape),
        }
        self._query_index += 1
        return PolicyPrediction(
            actions=actions,
            action_spec_id=SINGLE_ARM_DELTA_POSE_6D.spec_id,
            diagnostics=diagnostics,
        )


class Ftp1PolicyServer(WebSocketPolicyServer):
    def __init__(
        self,
        engine: Ftp1InferenceEngineProtocol,
        dataset_metadata: dict[str, Any],
        *,
        dataset_metadata_sha256: str,
        host: str,
        port: int,
    ) -> None:
        self.policy_adapter = Ftp1PolicyAdapter(
            engine,
            dataset_metadata,
            dataset_metadata_sha256=dataset_metadata_sha256,
        )
        super().__init__(self.policy_adapter, host=host, port=port)


def build_policy_server(config: Ftp1ServeConfig) -> Ftp1PolicyServer:
    checkpoint = repo_path(config.policy.checkpoint)
    dataset_meta_path = repo_path(config.policy.dataset_meta)
    dataset_metadata = _load_dataset_metadata(dataset_meta_path)

    from .inference import load_inference_engine

    engine = load_inference_engine(
        checkpoint,
        domain_name=config.policy.domain_name,
        device=config.policy.device,
        num_inference_steps=config.policy.num_inference_steps,
    )
    return Ftp1PolicyServer(
        engine,
        dataset_metadata,
        dataset_metadata_sha256=file_sha256(dataset_meta_path),
        host=config.server.host,
        port=config.server.port,
    )


def _apply_overrides(config: Ftp1ServeConfig, args: argparse.Namespace) -> Ftp1ServeConfig:
    payload = config.model_dump()
    for argument, key in (
        ("checkpoint", "checkpoint"),
        ("dataset_meta", "dataset_meta"),
        ("device", "device"),
    ):
        value = getattr(args, argument)
        if value is not None:
            payload["policy"][key] = str(value)
    if args.host is not None:
        payload["server"]["host"] = args.host
    if args.port is not None:
        payload["server"]["port"] = args.port
    return Ftp1ServeConfig.model_validate(payload)


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-meta", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = _apply_overrides(load_serve_config(args.config), args)
    if args.validate_config:
        console.print("InsertJoco FTP-1 server configuration is valid", style="success")
        return

    server = build_policy_server(config)
    if config.server.metadata_output:
        atomic_write_json(repo_path(config.server.metadata_output), server.metadata)
    console.print(
        f"🚀 InsertJoco FTP-1 Policy Server Started  ws://{server.host}:{server.port}",
        style="heading",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("⭐ InsertJoco FTP-1 Policy Server Stopped", style="success")


__all__ = [
    "Ftp1PolicyAdapter",
    "Ftp1PolicyServer",
    "build_policy_server",
]


if __name__ == "__main__":
    main()
