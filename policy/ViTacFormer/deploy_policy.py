"""ViTacFormer WebSocket policy service for InsertJoco evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import atomic_write_json, repo_path
from benchmark.console import console
from benchmark.contract import (
    BENCHMARK_OBSERVATION_CONTRACT_ID,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    verified_observation_requirements,
)
from benchmark.logging import configure_logging
from benchmark.protocol import (
    POLICY_METADATA_VERSION,
    PROTOCOL_VERSION,
    PolicyPrediction,
    WebSocketPolicyServer,
)
from benchmark.policy_manifest import deployment_metadata
from benchmark.policy_manifest import load_policy_manifest
from benchmark.policy_manifest import primary_weight_path
from policy.action_execution import RecedingHorizonExecutor, TemporalEnsembleExecutor

from .config import load_config, validate_serve
from .contract import vitacformer_contract_for_task_mode
from .inference import ViTacFormerInferenceEngine, load_inference_engine
from policy.proprioception import tcp_pose_9d


DEFAULT_CONFIG = Path(__file__).resolve().parent / "deploy_policy.yaml"


def _history_indices(length: int, count: int, stride: int) -> np.ndarray:
    offsets = np.arange(count - 1, -1, -1, dtype=np.int64) * stride
    return np.maximum(length - 1 - offsets, 0)


class ViTacFormerPolicyAdapter:
    def __init__(
        self,
        engine: ViTacFormerInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
        execution_config: dict[str, Any] | None = None,
    ) -> None:
        self.engine = engine
        self.contract = engine.contract
        if self.contract.proprio_dim != 10 or self.contract.action_dim != 7:
            raise ValueError(
                "ViTacFormer checkpoint does not use its deployable 10D/7D contract"
            )
        self.input_config = {
            "state": dict(input_config["state"]),
            "images": dict(input_config["images"]),
        }
        source_tasks = {
            str(source["environment_identity"]["task_id"])
            for source in checkpoint_metadata["dataset_metadata"]["sources"]
        }
        self._supported_task_ids = sorted(source_tasks)
        self.task_mode = str(checkpoint_metadata.get("task_mode") or "")
        if self.task_mode not in {"insert_only", "grasp_then_insert"}:
            raise ValueError("ViTacFormer checkpoint metadata must declare task_mode")
        execution = dict(execution_config or {})
        strategy = str(execution.get("strategy", "temporal_ensemble"))
        if strategy == "receding_horizon":
            self._executor = RecedingHorizonExecutor(
                engine.chunk_size, int(execution.get("query_interval", 1))
            )
        elif strategy == "temporal_ensemble":
            self._executor = TemporalEnsembleExecutor(
                engine.chunk_size,
                decay=float(execution.get("temporal_ensemble_decay", 0.25)),
                query_interval=int(execution.get("query_interval", 1)),
            )
        else:
            raise ValueError(f"Unknown ViTacFormer execution strategy: {strategy}")
        self._proprio_history: list[np.ndarray] = []
        self._tactile_history: list[np.ndarray] = []
        state_fields = [
            self.input_config["state"]["eef_pos"],
            self.input_config["state"]["eef_quat_wxyz"],
            self.input_config["state"]["gripper_width"],
        ]
        if engine.use_force:
            state_fields.append(self.input_config["state"]["wrist_wrench"])
        observation_requirements = verified_observation_requirements(
            checkpoint_metadata.get("observation_requirements"),
            {
                "state_fields": state_fields,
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
            "policy_name": "vitacformer",
            "policy_revision": str(
                checkpoint_metadata.get("policy_revision")
                or checkpoint_metadata.get("git_revision")
                or "unknown"
            ),
            "supported_task_ids": self._supported_task_ids,
            "task_mode": self.task_mode,
            "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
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
            "use_force": engine.use_force,
            "online_history": {
                "warmup": "repeat_first_observation",
                "requires_query_every_control_step": True,
            },
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id", ""))
        if task_id and task_id not in self._supported_task_ids:
            raise ValueError(f"ViTacFormer does not support task_id={task_id!r}")
        self._proprio_history.clear()
        self._tactile_history.clear()
        self._executor.reset()
        return {"history_owner": "policy_server", "history_length": 0}

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        task = observation.get("task")
        state = observation.get("state")
        images = observation.get("images")
        if (
            not isinstance(task, dict)
            or not isinstance(state, dict)
            or not isinstance(images, dict)
        ):
            raise ValueError(
                "ViTacFormer requires benchmark task, state, and images mappings"
            )
        task_id = str(task.get("task_id", ""))
        if task_id not in self._supported_task_ids:
            raise ValueError(f"ViTacFormer does not support task_id={task_id!r}")
        state_mapping = self.input_config["state"]
        image_mapping = self.input_config["images"]
        try:
            proprio = tcp_pose_9d(
                state[state_mapping["eef_pos"]],
                state[state_mapping["eef_quat_wxyz"]],
            )
            proprio = np.concatenate(
                (
                    proprio,
                    np.atleast_1d(
                        np.asarray(
                            state[state_mapping["gripper_width"]], dtype=np.float32
                        )
                    ),
                )
            )
            front = np.asarray(images[image_mapping["front"]])
            wrist = np.asarray(images[image_mapping["wrist"]])
        except KeyError as error:
            raise ValueError(
                f"ViTacFormer benchmark observation is missing {error.args[0]!r}"
            ) from error
        contract = self.contract
        if proprio.shape != (contract.proprio_dim,):
            raise ValueError(f"TCP proprioception has invalid shape {proprio.shape}")
        tactile = None
        if self.engine.use_force:
            wrench_key = state_mapping.get("wrist_wrench")
            if not wrench_key:
                raise ValueError(
                    "Force checkpoint requires input.state.wrist_wrench"
                )
            try:
                tactile = np.asarray(state[wrench_key], dtype=np.float32)
            except KeyError as error:
                raise ValueError(
                    f"ViTacFormer benchmark observation is missing {error.args[0]!r}"
                ) from error
            if tactile.shape != (contract.tactile_raw_dim,):
                raise ValueError(f"wrist_wrench has invalid shape {tactile.shape}")
        if not np.isfinite(proprio).all() or (
            tactile is not None and not np.isfinite(tactile).all()
        ):
            raise ValueError("ViTacFormer state contains NaN or Inf")
        self._proprio_history.append(proprio.copy())
        if tactile is not None:
            self._tactile_history.append(tactile.copy())
        proprio_indices = _history_indices(
            len(self._proprio_history),
            contract.proprio_history,
            contract.proprio_stride,
        )
        tactile_indices = (
            _history_indices(
                len(self._tactile_history),
                contract.tactile_history,
                contract.tactile_stride,
            )
            if self.engine.use_force
            else None
        )
        def predict_chunk() -> np.ndarray:
            return self.engine.predict_chunk(
                np.stack(
                    [self._proprio_history[index] for index in proprio_indices]
                ),
                (
                    np.stack(
                        [
                            self._tactile_history[index]
                            for index in tactile_indices
                        ]
                    )
                    if tactile_indices is not None
                    else None
                ),
                front,
                wrist,
            )

        executed = self._executor.step(predict_chunk)
        return PolicyPrediction(
            action=executed.action,
            action_spec_id=SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id,
            diagnostics={
                **executed.diagnostics,
                "online_step": len(self._proprio_history) - 1,
                "proprio_history_indices": proprio_indices.tolist(),
                "tactile_history_indices": (
                    tactile_indices.tolist() if tactile_indices is not None else None
                ),
            },
        )


class ViTacFormerPolicyServer(WebSocketPolicyServer):
    def __init__(
        self,
        engine: ViTacFormerInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
        execution_config: dict[str, Any] | None = None,
        *,
        host: str,
        port: int,
    ) -> None:
        self.policy_adapter = ViTacFormerPolicyAdapter(
            engine, checkpoint_metadata, input_config, execution_config
        )
        super().__init__(self.policy_adapter, host=host, port=port)


def build_policy_server(config: dict[str, Any]) -> ViTacFormerPolicyServer:
    validate_serve(config)
    policy = config["policy"]
    checkpoint_dir = repo_path(policy["checkpoint"])
    manifest = load_policy_manifest(checkpoint_dir)
    if manifest.policy.name != "vitacformer":
        raise ValueError("Checkpoint manifest policy is not ViTacFormer")
    engine, native_metadata = load_inference_engine(
        primary_weight_path(checkpoint_dir, manifest),
        device=policy["device"],
        precision=policy["precision"],
        environment_source_index=int(policy["environment_source_index"]),
    )
    metadata = {**native_metadata, **deployment_metadata(manifest)}
    selected_contract = vitacformer_contract_for_task_mode(manifest.task.task_mode)
    if engine.contract != selected_contract:
        raise ValueError("ViTacFormer checkpoint contract does not match its manifest")
    return ViTacFormerPolicyServer(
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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--validate-config", action="store_true")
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
        console.print("ViTacFormer server configuration is valid", style="success")
        return
    server = build_policy_server(config)
    metadata_output = config["server"].get("metadata_output")
    if metadata_output:
        atomic_write_json(repo_path(metadata_output), server.metadata)
    console.print(
        f"ViTacFormer policy server listening at ws://{server.host}:{server.port}",
        style="success",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("ViTacFormer policy server stopped", style="success")


__all__ = [
    "ViTacFormerPolicyAdapter",
    "ViTacFormerPolicyServer",
    "build_policy_server",
]


if __name__ == "__main__":
    main()
