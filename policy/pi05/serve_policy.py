"""π0.5 policy server for the shared InsertJoco evaluation protocol."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmark.common import atomic_write_json
from benchmark.common import canonical_hash
from benchmark.common import repo_path
from benchmark.console import console
from benchmark.contract import BENCHMARK_OBSERVATION_CONTRACT_ID
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from benchmark.contract import verified_observation_requirements
from benchmark.protocol import POLICY_METADATA_VERSION
from benchmark.protocol import PROTOCOL_VERSION
from benchmark.protocol import PolicyPrediction
from benchmark.protocol import WebSocketPolicyServer
from benchmark.policy_manifest import deployment_metadata
from benchmark.policy_manifest import load_policy_manifest
from policy.action_execution import RecedingHorizonExecutor
from policy.action_execution import SequentialChunkExecutor

from .config import Pi05ServeConfig
from .config import load_serve_config
from .contract import PI05_LEROBOT_CONTRACT_V1
from .contract import Pi05LeRobotContract
from .contract import Pi05TaskSpec
from .contract import pi05_contract_for_task_mode
from .contract import pi05_task_specs_from_dataset_contract
from .contract import validate_image


DEFAULT_CONFIG = Path(__file__).resolve().parent / "deploy_policy.yaml"


class Pi05InferenceEngine(Protocol):
    checkpoint_path: Path
    checkpoint_step: int
    chunk_size: int
    model_action_dim: int
    model_config: dict[str, Any]
    contract: Pi05LeRobotContract
    dataset_contract: dict[str, Any]

    def predict(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        prompt: str,
        noise: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]: ...


def _action_spec(contract: Pi05LeRobotContract):
    if contract.action_dim != 7:
        raise ValueError("π0.5 checkpoint does not use the canonical 7D contract")
    return SINGLE_ARM_DELTA_POSE_GRIPPER_7D


def _load_dataset_metadata(
    path: Path,
    contract: Pi05LeRobotContract = PI05_LEROBOT_CONTRACT_V1,
    dataset_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Dataset metadata must be a JSON mapping: {path}")
    _select_task_spec(
        value,
        contract,
        contract.to_metadata() if dataset_contract is None else dataset_contract,
    )
    return value


def _select_task_spec(
    dataset_metadata: dict[str, Any],
    contract: Pi05LeRobotContract,
    dataset_contract: dict[str, Any],
) -> Pi05TaskSpec:
    if dataset_contract.get("schema_name") != contract.schema_name or (
        dataset_contract.get("schema_version") != contract.schema_version
    ):
        raise ValueError("π0.5 dataset contract schema does not match the model")
    environment = dataset_metadata.get("environment_config")
    identity = dataset_metadata.get("environment_identity")
    if not isinstance(environment, dict) or not isinstance(identity, dict):
        raise ValueError("Dataset metadata must contain environment config and identity")
    if dataset_metadata.get("action_spec") != _action_spec(contract).to_metadata():
        raise ValueError("Dataset action spec does not match π0.5 deployment")
    task_specs = pi05_task_specs_from_dataset_contract(dataset_contract)
    task_by_asset = {task.asset_id: task for task in task_specs}
    selected_task = task_by_asset.get(str(identity.get("asset_id", "")))
    if selected_task is None:
        raise ValueError(
            f"Dataset asset {identity.get('asset_id')!r} is not supported by "
            "the π0.5 checkpoint"
        )
    expected_identity = {
        "task_id": dataset_contract.get("task_id"),
        "task_variant": dataset_contract.get("task_variant"),
        "asset_id": selected_task.asset_id,
    }
    mismatches = {
        key: (identity.get(key), expected)
        for key, expected in expected_identity.items()
        if identity.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Dataset environment identity mismatch: {mismatches}")
    if canonical_hash(environment) != identity.get("environment_sha256"):
        raise ValueError("Dataset environment config hash does not match its identity")
    return selected_task


class Pi05PolicyAdapter:
    """Map benchmark observations to OpenPI inputs and return raw action chunks."""

    def __init__(
        self,
        engine: Pi05InferenceEngine,
        dataset_metadata: dict[str, Any],
        *,
        dataset_metadata_sha256: str,
        execution_strategy: str = "sequential_non_overlapping",
        execution_horizon: int = 1,
    ) -> None:
        contract = getattr(engine, "contract", PI05_LEROBOT_CONTRACT_V1)
        dataset_contract = getattr(
            engine,
            "dataset_contract",
            contract.to_metadata(),
        )
        selected_task = _select_task_spec(
            dataset_metadata,
            contract,
            dataset_contract,
        )
        if engine.chunk_size != contract.action_horizon:
            raise ValueError("π0.5 engine action horizon does not match the contract")
        if engine.model_action_dim != 32:
            raise ValueError("π0.5 engine action dimension must be 32")
        if contract.state_dim != 14 or contract.action_dim != 7:
            raise ValueError("π0.5 checkpoint does not use its deployable 14D/7D contract")
        self.engine = engine
        task_mode = str(dataset_metadata.get("demonstration_mode") or "")
        if task_mode not in {"insert_only", "grasp_then_insert"}:
            raise ValueError("π0.5 dataset metadata must declare demonstration_mode")
        if execution_strategy == "sequential_non_overlapping":
            self._executor = SequentialChunkExecutor(contract.action_horizon)
        elif execution_strategy == "receding_horizon":
            self._executor = RecedingHorizonExecutor(
                contract.action_horizon,
                execution_horizon,
            )
        else:
            raise ValueError(
                f"Unsupported π0.5 execution strategy={execution_strategy!r}"
            )
        self._rng: np.random.Generator | None = None
        self._query_index = 0
        observation_requirements = verified_observation_requirements(
            dataset_metadata.get("observation_requirements"),
            {
                "state_fields": [
                    "joint_pos",
                    "wrist_wrench_processed",
                    "gripper_width",
                ],
                "image_fields": ["front", "wrist"],
            },
        )
        self._metadata = {
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "pi05",
            "policy_revision": str(dataset_metadata["policy_revision"]),
            "backend": str(dataset_metadata["backend"]),
            "training_profile": str(dataset_metadata["training_profile"]),
            "supported_task_ids": [contract.task_id],
            "task_mode": task_mode,
            "action_spec": _action_spec(contract).to_metadata(),
            "execution": {
                "strategy": execution_strategy,
                "prediction_horizon": contract.action_horizon,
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
            "checkpoint_path": str(engine.checkpoint_path),
            "checkpoint_step": engine.checkpoint_step,
            "inference_model_config": engine.model_config,
            "environment_config": dataset_metadata["environment_config"],
            "environment_identity": dataset_metadata["environment_identity"],
            "source_dataset": dataset_metadata.get("dataset_name"),
            "source_dataset_meta_sha256": dataset_metadata_sha256,
            "model_input_contract": contract.to_metadata(),
            "dataset_contract": dataset_contract,
        }
        self.contract = contract
        self.dataset_contract = dataset_contract
        self.task_spec = selected_task
        self.environment_identity = dict(dataset_metadata["environment_identity"])

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id", ""))
        if task_id != self.contract.task_id:
            raise ValueError(f"π0.5 does not support task_id={task_id!r}")
        seed = episode_context.get("seed")
        if not isinstance(seed, int):
            raise ValueError("π0.5 reset requires an integer evaluation seed")
        self._rng = np.random.default_rng(seed)
        self._query_index = 0
        self._executor.reset()
        return {
            "buffer_owner": "pi05_policy_server",
            "buffered_actions": 0,
            "inference_seed": seed,
        }

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        if self._rng is None:
            raise RuntimeError("π0.5 reset is required before inference")
        task = observation.get("task")
        state = observation.get("state")
        images = observation.get("images")
        if (
            not isinstance(task, dict)
            or not isinstance(state, dict)
            or not isinstance(images, dict)
        ):
            raise ValueError("π0.5 requires benchmark task, state, and images mappings")
        contract = self.contract
        if task.get("task_id") != self.environment_identity["task_id"]:
            raise ValueError(f"π0.5 received unsupported task {task.get('task_id')!r}")
        if task.get("task_variant") != self.environment_identity["task_variant"]:
            raise ValueError("π0.5 task variant differs from the training dataset")
        if task.get("asset_id") != self.environment_identity["asset_id"]:
            raise ValueError("π0.5 asset differs from the training dataset")
        try:
            model_state = np.concatenate(
                (
                    np.asarray(state["joint_pos"], dtype=np.float32),
                    np.asarray(state["wrist_wrench_processed"], dtype=np.float32),
                    *(
                        (np.atleast_1d(
                            np.asarray(state["gripper_width"], dtype=np.float32)
                        ),)
                        if contract.state_dim == 14
                        else ()
                    ),
                )
            )
            front = validate_image(
                "front", np.asarray(images["front"]), contract=contract
            )
            wrist = validate_image(
                "wrist", np.asarray(images["wrist"]), contract=contract
            )
        except KeyError as error:
            raise ValueError(
                f"π0.5 benchmark observation is missing {error.args[0]!r}"
            ) from error
        if model_state.shape != (contract.state_dim,):
            raise ValueError(
                f"π0.5 state must have shape ({contract.state_dim},), "
                f"got {model_state.shape}"
            )
        if not np.isfinite(model_state).all():
            raise ValueError("π0.5 state contains NaN or Inf")

        model_diagnostics: dict[str, Any] = {}

        def predict_chunk() -> np.ndarray:
            noise = self._rng.standard_normal(
                (contract.action_horizon, self.engine.model_action_dim),
                dtype=np.float32,
            )
            actions, diagnostics = self.engine.predict(
                model_state,
                front,
                wrist,
                self.task_spec.task,
                noise,
            )
            model_diagnostics.update(dict(diagnostics))
            return np.asarray(actions, dtype=np.float32)

        executed = self._executor.step(predict_chunk)
        diagnostics = {
            **model_diagnostics,
            **executed.diagnostics,
            "query_index": self._query_index,
            "state_shape": list(model_state.shape),
        }
        self._query_index += 1
        return PolicyPrediction(
            action=executed.action,
            action_spec_id=_action_spec(contract).spec_id,
            diagnostics=diagnostics,
        )


class Pi05PolicyServer(WebSocketPolicyServer):
    def __init__(
        self,
        engine: Pi05InferenceEngine,
        dataset_metadata: dict[str, Any],
        *,
        dataset_metadata_sha256: str,
        execution_strategy: str,
        execution_horizon: int,
        host: str,
        port: int,
    ) -> None:
        self.policy_adapter = Pi05PolicyAdapter(
            engine,
            dataset_metadata,
            dataset_metadata_sha256=dataset_metadata_sha256,
            execution_strategy=execution_strategy,
            execution_horizon=execution_horizon,
        )
        super().__init__(self.policy_adapter, host=host, port=port)


def build_policy_server(config: Pi05ServeConfig) -> Pi05PolicyServer:
    checkpoint = repo_path(config.policy.checkpoint)
    manifest = load_policy_manifest(checkpoint)
    if manifest.policy.name != "pi05":
        raise ValueError("Checkpoint manifest policy is not π0.5")
    selected_contract = pi05_contract_for_task_mode(manifest.task.task_mode)

    from .inference import load_inference_engine

    engine = load_inference_engine(
        checkpoint,
        device=config.policy.device,
        flow_denoising_steps=config.policy.flow_denoising_steps,
        pytorch_compile_mode=config.policy.pytorch_compile_mode,
    )
    if engine.contract != selected_contract:
        raise ValueError("π0.5 checkpoint contract does not match its manifest")
    manifest_metadata = deployment_metadata(manifest)
    dataset_metadata = {
        "environment_config": manifest_metadata["environment_config"],
        "environment_identity": manifest_metadata["environment_identity"],
        "demonstration_mode": manifest.task.task_mode,
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
        "dataset_name": manifest.dataset.sha256,
        "policy_revision": manifest.policy.revision,
        "backend": manifest.task.backend,
        "training_profile": manifest.task.training_profile,
        "observation_requirements": manifest_metadata[
            "observation_requirements"
        ],
    }
    return Pi05PolicyServer(
        engine,
        dataset_metadata,
        dataset_metadata_sha256=manifest.dataset.sha256,
        execution_strategy=config.execution.strategy,
        execution_horizon=config.execution.execution_horizon,
        host=config.server.host,
        port=config.server.port,
    )


def _apply_overrides(config: Pi05ServeConfig, args: argparse.Namespace) -> Pi05ServeConfig:
    payload = config.model_dump()
    for argument, key in (
        ("checkpoint", "checkpoint"),
        ("device", "device"),
    ):
        value = getattr(args, argument)
        if value is not None:
            payload["policy"][key] = str(value)
    if args.host is not None:
        payload["server"]["host"] = args.host
    if args.port is not None:
        payload["server"]["port"] = args.port
    return Pi05ServeConfig.model_validate(payload)


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = _apply_overrides(load_serve_config(args.config), args)
    if args.validate_config:
        console.print("InsertJoco π0.5 server configuration is valid", style="success")
        return

    server = build_policy_server(config)
    if config.server.metadata_output:
        atomic_write_json(repo_path(config.server.metadata_output), server.metadata)
    console.print(
        f"🚀 InsertJoco π0.5 Policy Server Started  "
        f"ws://{server.host}:{server.port}",
        style="heading",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("⭐ InsertJoco π0.5 Policy Server Stopped", style="success")


__all__ = [
    "Pi05PolicyAdapter",
    "Pi05PolicyServer",
    "build_policy_server",
]


if __name__ == "__main__":
    main()
