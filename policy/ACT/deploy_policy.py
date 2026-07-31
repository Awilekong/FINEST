"""ACT-specific model server built on the shared benchmark transport."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.console import console
from benchmark.logging import configure_logging
from benchmark.common import atomic_write_json
from benchmark.contract import BENCHMARK_OBSERVATION_CONTRACT_ID
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from benchmark.contract import verified_observation_requirements
from benchmark.protocol import POLICY_METADATA_VERSION
from benchmark.protocol import PROTOCOL_VERSION
from benchmark.protocol import PolicyPrediction
from benchmark.protocol import WebSocketPolicyServer
from benchmark.policy_manifest import deployment_metadata
from benchmark.policy_manifest import load_policy_manifest
from benchmark.policy_manifest import primary_weight_path

from benchmark.common import repo_path
from policy.action_execution import SequentialChunkExecutor
from policy.action_execution import TemporalEnsembleExecutor
from .config import load_config
from .config import validate_serve
from .contract import ACT_CONTRACT_V3
from policy.proprioception import tcp_pose_9d
from .inference import ActInferenceEngine
from .inference import load_inference_engine
from .terminal import print_server_started


DEFAULT_CONFIG = Path(__file__).resolve().parent / "deploy_policy.yaml"


class ActPolicyAdapter:
    """Select ACT inputs from raw benchmark observations and return raw chunks."""

    def __init__(
        self,
        engine: ActInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
        execution_config: dict[str, Any] | None = None,
    ) -> None:
        self.engine = engine
        self.input_config = {
            "state": dict(input_config["state"]),
            "images": dict(input_config["images"]),
        }
        self.contract = getattr(engine, "contract", ACT_CONTRACT_V3)
        if self.contract.policy_action_dim != 7 or self.contract.state_dim != 16:
            raise ValueError("ACT checkpoint does not use its deployable 16D/7D contract")
        self.action_spec = SINGLE_ARM_DELTA_POSE_GRIPPER_7D
        self.task_mode = str(checkpoint_metadata.get("task_mode") or "")
        if self.task_mode not in {"insert_only", "grasp_then_insert"}:
            raise ValueError("ACT checkpoint metadata must declare task_mode")
        execution = dict(execution_config or {})
        strategy = str(execution.get("strategy", "sequential_non_overlapping"))
        if strategy == "temporal_ensemble":
            self._executor = TemporalEnsembleExecutor(
                engine.chunk_size,
                decay=float(execution.get("temporal_ensemble_decay", 0.25)),
                query_interval=int(execution.get("query_interval", 1)),
            )
        elif strategy == "sequential_non_overlapping":
            self._executor = SequentialChunkExecutor(engine.chunk_size)
        else:
            raise ValueError(f"Unsupported ACT execution strategy={strategy!r}")
        self.execution_strategy = strategy
        identity = checkpoint_metadata.get("environment_identity")
        task_id = identity.get("task_id") if isinstance(identity, dict) else None
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ACT checkpoint metadata must declare its environment task")
        self.supported_task_ids = [task_id]
        observation_requirements = verified_observation_requirements(
            checkpoint_metadata.get("observation_requirements"),
            {
                "state_fields": [
                    self.input_config["state"]["eef_pos"],
                    self.input_config["state"]["eef_quat_wxyz"],
                    self.input_config["state"]["wrist_wrench"],
                    self.input_config["state"]["gripper_width"],
                ],
                "image_fields": [
                    self.input_config["images"]["front"],
                    self.input_config["images"]["wrist"],
                ],
            },
        )
        self._metadata = {
            **checkpoint_metadata,
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "act",
            "policy_revision": str(
                checkpoint_metadata.get("policy_revision")
                or checkpoint_metadata.get("git_revision")
                or "unknown"
            ),
            "task_mode": self.task_mode,
            "supported_task_ids": self.supported_task_ids,
            "action_spec": self.action_spec.to_metadata(),
            "execution": {
                "strategy": strategy,
                "prediction_horizon": engine.chunk_size,
                "response_horizon": 1,
            },
            "capabilities": {
                "observation_contract": BENCHMARK_OBSERVATION_CONTRACT_ID,
                "preprocessing_owner": "policy_server",
                "action_normalization": "server_denormalized",
                "session_reset": "required",
                "action_execution_owner": "policy_server",
                "requires_observation_every_step": True,
            },
            "observation_requirements": observation_requirements,
            "model_input_contract": self.contract.to_metadata(),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id", ""))
        if task_id and task_id not in self.supported_task_ids:
            raise ValueError(f"ACT does not support task_id={task_id!r}")
        self._executor.reset()
        return {"action_execution_owner": "policy_server", "buffered_actions": 0}

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        task = observation.get("task")
        state = observation.get("state")
        images = observation.get("images")
        if (
            not isinstance(task, dict)
            or not isinstance(state, dict)
            or not isinstance(images, dict)
        ):
            raise ValueError("ACT requires benchmark task, state, and images mappings")
        task_id = str(task.get("task_id", ""))
        if task_id not in self.supported_task_ids:
            raise ValueError(f"ACT does not support task_id={task_id!r}")
        try:
            state_mapping = self.input_config["state"]
            image_mapping = self.input_config["images"]
            act_state = np.concatenate(
                (
                    tcp_pose_9d(
                        state[state_mapping["eef_pos"]],
                        state[state_mapping["eef_quat_wxyz"]],
                    ),
                    np.asarray(state[state_mapping["wrist_wrench"]], dtype=np.float32),
                    np.asarray(
                        state[state_mapping["gripper_width"]], dtype=np.float32
                    ),
                )
            )
            front = np.asarray(images[image_mapping["front"]])
            wrist = np.asarray(images[image_mapping["wrist"]])
        except KeyError as error:
            raise ValueError(
                f"ACT benchmark observation is missing {error.args[0]!r}"
            ) from error
        normalized_shape: list[int] = []

        def predict_chunk() -> np.ndarray:
            normalized_chunk = self.engine.predict_chunk(act_state, front, wrist)
            normalized_shape[:] = normalized_chunk.shape
            return self.engine.denormalize(normalized_chunk)

        executed = self._executor.step(predict_chunk)
        return PolicyPrediction(
            action=executed.action,
            action_spec_id=self.action_spec.spec_id,
            diagnostics={
                **executed.diagnostics,
                "normalized_chunk_shape": normalized_shape or None,
            },
        )


class ActPolicyServer(WebSocketPolicyServer):
    """ACT input/model layer wrapped around the shared WebSocket server."""

    def __init__(
        self,
        engine: ActInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
        execution_config: dict[str, Any] | None = None,
        *,
        host: str,
        port: int,
    ) -> None:
        self.policy_adapter = ActPolicyAdapter(
            engine,
            checkpoint_metadata,
            input_config,
            execution_config,
        )
        super().__init__(self.policy_adapter, host=host, port=port)


def build_policy_server(config: dict[str, Any]) -> ActPolicyServer:
    validate_serve(config)
    checkpoint_dir = repo_path(config["policy"]["checkpoint"])
    manifest = load_policy_manifest(checkpoint_dir)
    if manifest.policy.name != "act":
        raise ValueError("Checkpoint manifest policy is not ACT")
    engine, native_metadata = load_inference_engine(
        primary_weight_path(checkpoint_dir, manifest),
        device=config["policy"]["device"],
        precision=config["policy"]["precision"],
    )
    metadata = {**native_metadata, **deployment_metadata(manifest)}
    return ActPolicyServer(
        engine,
        metadata,
        config["input"],
        config["execution"],
        host=config["server"]["host"],
        port=int(config["server"]["port"]),
    )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint is not None:
        config["policy"]["checkpoint"] = str(args.checkpoint)
    if args.host is not None:
        config["server"]["host"] = args.host
    if args.port is not None:
        config["server"]["port"] = args.port
    validate_serve(config)
    if args.validate_config:
        console.print("ACT server configuration is valid", style="success")
        return

    server = build_policy_server(config)
    metadata_output = config["server"].get("metadata_output")
    if metadata_output:
        atomic_write_json(repo_path(metadata_output), server.metadata)
    print_server_started(server.metadata, server.host, server.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("⭐ ACT Policy Server Stopped", style="success")


__all__ = [
    "ActPolicyAdapter",
    "ActPolicyServer",
    "build_policy_server",
]


if __name__ == "__main__":
    main()
