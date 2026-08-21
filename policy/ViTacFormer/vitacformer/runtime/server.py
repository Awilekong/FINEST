"""ViTacFormer WebSocket policy service for InsertJoco evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from benchmark.common import repo_path
from benchmark.contract import (
    BENCHMARK_OBSERVATION_CONTRACT_ID,
    SINGLE_ARM_DELTA_POSE_6D,
    verified_observation_requirements,
)
from benchmark.policy_manifest import (
    deployment_metadata,
    load_policy_manifest,
    primary_weight_path,
)
from benchmark.protocol import (
    POLICY_METADATA_VERSION,
    PROTOCOL_VERSION,
    PolicyPrediction,
    WebSocketPolicyServer,
)
from policy.action_execution import ExecutedAction

from ...config import validate_serve
from ...contract import VITACFORMER_CONTRACT_V4
from ..inference import ViTacFormerInferenceEngine, load_inference_engine


def _history_indices(length: int, count: int, stride: int) -> np.ndarray:
    offsets = np.arange(count - 1, -1, -1, dtype=np.int64) * stride
    return np.maximum(length - 1 - offsets, 0)


class _SourceTemporalEnsembleExecutor:
    """Source ViTacFormer aggregation adapted to a one-action simulator API."""

    def __init__(
        self,
        prediction_horizon: int,
        *,
        decay: float = 0.01,
        query_interval: int = 5,
    ) -> None:
        if prediction_horizon <= 0 or query_interval <= 0:
            raise ValueError("horizon and query_interval must be positive")
        if decay < 0.0:
            raise ValueError("decay must be non-negative")
        self.prediction_horizon = int(prediction_horizon)
        self.decay = float(decay)
        self.query_interval = int(query_interval)
        self._step = 0
        self._chunks: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._step = 0
        self._chunks.clear()

    def step(self, predict_chunk: Callable[[], np.ndarray]) -> ExecutedAction:
        queried = self._step % self.query_interval == 0
        if queried:
            chunk = np.asarray(predict_chunk(), dtype=np.float32)
            expected = (self.prediction_horizon, 6)
            if chunk.shape != expected or not np.isfinite(chunk).all():
                raise ValueError(
                    f"ViTacFormer returned temporal chunk {chunk.shape}, "
                    f"expected {expected}"
                )
            self._chunks.append((self._step, chunk.copy()))
        candidates: list[np.ndarray] = []
        retained: list[tuple[int, np.ndarray]] = []
        for start, chunk in self._chunks:
            offset = self._step - start
            if 0 <= offset < len(chunk):
                retained.append((start, chunk))
                candidates.append(chunk[offset])
        self._chunks = retained
        if not candidates:
            raise RuntimeError("Temporal ensemble has no action for the current step")
        # The release uses prediction order, not elapsed control steps, as age.
        prediction_age = np.arange(len(candidates) - 1, -1, -1, dtype=np.float64)
        weights = np.exp(-self.decay * prediction_age)
        weights /= weights.sum()
        action = np.sum(
            np.stack(candidates, axis=0) * weights[:, None],
            axis=0,
            dtype=np.float64,
        ).astype(np.float32)
        diagnostics = {
            "queried_model": queried,
            "ensemble_candidates": len(candidates),
            "query_interval": self.query_interval,
            "decay": self.decay,
            "decay_unit": "prediction_rank",
        }
        self._step += 1
        return ExecutedAction(action=action, diagnostics=diagnostics)


class _RecedingHorizonExecutor:
    """Query every control step and execute only the newest chunk's first action."""

    def __init__(self, prediction_horizon: int) -> None:
        if prediction_horizon <= 0:
            raise ValueError("prediction_horizon must be positive")
        self.prediction_horizon = int(prediction_horizon)

    def reset(self) -> None:
        return None

    def step(self, predict_chunk: Callable[[], np.ndarray]) -> ExecutedAction:
        chunk = np.asarray(predict_chunk(), dtype=np.float32)
        expected = (self.prediction_horizon, 6)
        if chunk.shape != expected or not np.isfinite(chunk).all():
            raise ValueError(
                f"ViTacFormer returned receding-horizon chunk {chunk.shape}, "
                f"expected {expected}"
            )
        return ExecutedAction(
            action=chunk[0].copy(),
            diagnostics={
                "queried_model": True,
                "ensemble_candidates": 1,
                "query_interval": 1,
                "decay": None,
                "decay_unit": None,
            },
        )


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
        if self.contract != VITACFORMER_CONTRACT_V4:
            raise ValueError(
                "ViTacFormer checkpoint does not use its insert-only 7D/6D contract"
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
        if self.task_mode != "insert_only":
            raise ValueError("ViTacFormer only serves insert_only checkpoints")
        execution = dict(execution_config or {})
        self._execution_strategy = str(
            execution.get("strategy", "receding_horizon")
        )
        if self._execution_strategy == "temporal_ensemble":
            self._executor = _SourceTemporalEnsembleExecutor(
                engine.chunk_size,
                decay=float(execution.get("temporal_ensemble_decay", 0.01)),
                query_interval=int(execution.get("query_interval", 5)),
            )
            execution_metadata = {
                "strategy": self._execution_strategy,
                "prediction_horizon": engine.chunk_size,
                "response_horizon": 1,
                "temporal_ensemble_decay": self._executor.decay,
                "query_interval": self._executor.query_interval,
                "decay_unit": "prediction_rank",
            }
        elif self._execution_strategy == "receding_horizon":
            self._executor = _RecedingHorizonExecutor(engine.chunk_size)
            execution_metadata = {
                "strategy": self._execution_strategy,
                "prediction_horizon": engine.chunk_size,
                "response_horizon": 1,
                "query_interval": 1,
            }
        else:
            raise ValueError(
                "Unsupported ViTacFormer execution strategy "
                f"{self._execution_strategy!r}"
            )
        self._proprio_history: list[np.ndarray] = []
        self._tactile_history: list[np.ndarray] = []
        state_fields = [self.input_config["state"]["joint_pos"]]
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
            "action_spec": SINGLE_ARM_DELTA_POSE_6D.to_metadata(),
            "execution": execution_metadata,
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
            raise TypeError(
                "ViTacFormer requires benchmark task, state, and images mappings"
            )
        task_id = str(task.get("task_id", ""))
        if task_id not in self._supported_task_ids:
            raise ValueError(f"ViTacFormer does not support task_id={task_id!r}")
        state_mapping = self.input_config["state"]
        image_mapping = self.input_config["images"]
        try:
            proprio = np.asarray(
                state[state_mapping["joint_pos"]], dtype=np.float32
            )
            front = np.asarray(images[image_mapping["front"]])
            wrist = np.asarray(images[image_mapping["wrist"]])
        except KeyError as error:
            raise ValueError(
                f"ViTacFormer benchmark observation is missing {error.args[0]!r}"
            ) from error
        contract = self.contract
        if proprio.shape != (contract.proprio_dim,):
            raise ValueError(f"joint_pos has invalid shape {proprio.shape}")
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
            action_spec_id=SINGLE_ARM_DELTA_POSE_6D.spec_id,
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
    if manifest.task.task_mode != "insert_only":
        raise ValueError("ViTacFormer manifest must declare task_mode=insert_only")
    if manifest.contracts.action.spec_id != SINGLE_ARM_DELTA_POSE_6D.spec_id:
        raise ValueError("ViTacFormer manifest must declare the 6D insertion action")
    if engine.contract != VITACFORMER_CONTRACT_V4:
        raise ValueError("ViTacFormer checkpoint contract does not match its manifest")
    return ViTacFormerPolicyServer(
        engine,
        metadata,
        config["input"],
        config["execution"],
        host=config["server"]["host"],
        port=int(config["server"]["port"]),
    )


__all__ = [
    "ViTacFormerPolicyAdapter",
    "ViTacFormerPolicyServer",
    "build_policy_server",
]
