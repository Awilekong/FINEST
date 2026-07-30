"""Diffusion Policy model server built on the shared InsertJoco transport."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import atomic_write_json
from benchmark.common import repo_path
from benchmark.console import console
from benchmark.contract import BENCHMARK_OBSERVATION_CONTRACT_ID
from benchmark.contract import SINGLE_ARM_DELTA_POSE_6D
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from benchmark.logging import configure_logging
from benchmark.protocol import POLICY_METADATA_VERSION
from benchmark.protocol import PROTOCOL_VERSION
from benchmark.protocol import PolicyPrediction
from benchmark.protocol import WebSocketPolicyServer

from .config import load_config
from .config import validate_serve
from .contract import dp_contract_for_task_mode
from .contract import dp_state
from .robotwin_adapter import DpInferenceEngine
from .robotwin_adapter import load_inference_engine


DEFAULT_CONFIG = Path(__file__).resolve().parent / "deploy_policy.yml"


class DpPolicyAdapter:
    """Map benchmark observations to DP and expose one environment action per call.

    RoboTwin DP predicts a six-step open-loop chunk. The shared evaluator normally
    would not send the intermediate observations while executing that chunk. This
    adapter therefore buffers the model chunk server-side and advertises a one-step
    transport chunk: every environment step reaches the server, observation history
    stays current, and a new diffusion sample is drawn only after the previous six
    actions have been consumed.
    """

    def __init__(
        self,
        engine: DpInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
    ) -> None:
        self.engine = engine
        self.contract = engine.contract
        self.input_config = {
            "state": dict(input_config["state"]),
            "images": dict(input_config["images"]),
        }
        identity = checkpoint_metadata.get("environment_identity")
        if not isinstance(identity, dict) or not identity.get("task_id"):
            raise ValueError("DP checkpoint metadata must declare environment_identity")
        self.supported_task_ids = [str(identity["task_id"])]
        self._pending_actions: deque[np.ndarray] = deque()
        self._metadata = {
            **checkpoint_metadata,
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "dp",
            "supported_task_ids": self.supported_task_ids,
            "task_mode": (
                "insert_only"
                if self.contract.schema_version == 1
                else "grasp_then_insert"
            ),
            "action_spec": (
                SINGLE_ARM_DELTA_POSE_6D
                if self.contract.action_dim == 6
                else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
            ).to_metadata(),
            "action_chunk_size": 1,
            "model_action_chunk_size": int(engine.n_action_steps),
            "chunk_execution": "sequential_non_overlapping",
            "temporal_aggregation": False,
            "capabilities": {
                "observation_contract": BENCHMARK_OBSERVATION_CONTRACT_ID,
                "preprocessing_owner": "policy_server",
                "action_normalization": "server_denormalized",
                "session_reset": "required",
                "action_execution_owner": "evaluation",
                "supported_action_execution": ["sequential_non_overlapping"],
            },
            "model_input_contract": self.contract.to_metadata(),
            "model_input_mapping": self.input_config,
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id", ""))
        if task_id and task_id not in self.supported_task_ids:
            raise ValueError(f"DP does not support task_id={task_id!r}")
        self.engine.reset()
        self._pending_actions.clear()
        return {
            "observation_history": 0,
            "buffered_model_actions": 0,
        }

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        task = observation.get("task")
        state = observation.get("state")
        images = observation.get("images")
        if not isinstance(task, dict) or not isinstance(state, dict) or not isinstance(images, dict):
            raise ValueError("DP requires benchmark task, state, and images mappings")
        task_id = str(task.get("task_id", ""))
        if task_id not in self.supported_task_ids:
            raise ValueError(f"DP does not support task_id={task_id!r}")
        try:
            state_mapping = self.input_config["state"]
            image_mapping = self.input_config["images"]
            model_state = dp_state(
                state[state_mapping["joint_pos"]],
                state[state_mapping["wrist_wrench"]],
                (
                    state[state_mapping["gripper_width"]]
                    if self.contract.state_dim == 14
                    and state_mapping.get("gripper_width")
                    else None
                ),
                contract=self.contract,
            )
            front = np.asarray(images[image_mapping["front"]])
        except KeyError as error:
            raise ValueError(f"DP benchmark observation is missing {error.args[0]!r}") from error

        self.engine.observe(model_state, front)
        queried_model = False
        if not self._pending_actions:
            chunk = self.engine.predict_chunk()
            self._pending_actions.extend(action.copy() for action in chunk)
            queried_model = True
        action = self._pending_actions.popleft()
        return PolicyPrediction(
            actions=action[None, :],
            action_spec_id=(
                SINGLE_ARM_DELTA_POSE_6D
                if self.contract.action_dim == 6
                else SINGLE_ARM_DELTA_POSE_GRIPPER_7D
            ).spec_id,
            diagnostics={
                "queried_diffusion_model": queried_model,
                "model_chunk_size": int(self.engine.n_action_steps),
                "buffered_model_actions_remaining": len(self._pending_actions),
            },
        )


class DpPolicyServer(WebSocketPolicyServer):
    def __init__(
        self,
        engine: DpInferenceEngine,
        checkpoint_metadata: dict[str, Any],
        input_config: dict[str, Any],
        *,
        host: str,
        port: int,
    ) -> None:
        self.policy_adapter = DpPolicyAdapter(engine, checkpoint_metadata, input_config)
        super().__init__(self.policy_adapter, host=host, port=port)


def build_policy_server(config: dict[str, Any]) -> DpPolicyServer:
    validate_serve(config)
    checkpoint = repo_path(config["policy"]["checkpoint"])
    metadata_value = config["policy"].get("metadata")
    metadata_path = repo_path(metadata_value) if metadata_value else None
    engine, metadata = load_inference_engine(
        checkpoint,
        metadata_path=metadata_path,
        device=str(config["policy"]["device"]),
        num_inference_steps=config["policy"].get("num_inference_steps"),
    )
    selected_contract = dp_contract_for_task_mode(str(config["task_mode"]))
    if engine.contract != selected_contract:
        raise ValueError("DP checkpoint task_mode does not match serve config")
    return DpPolicyServer(
        engine,
        metadata,
        config["input"],
        host=str(config["server"]["host"]),
        port=int(config["server"]["port"]),
    )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint is not None:
        config["policy"]["checkpoint"] = str(args.checkpoint)
    if args.metadata is not None:
        config["policy"]["metadata"] = str(args.metadata)
    if args.host is not None:
        config["server"]["host"] = args.host
    if args.port is not None:
        config["server"]["port"] = args.port
    validate_serve(config)
    if args.validate_config:
        console.print("DP server configuration is valid", style="success")
        return

    server = build_policy_server(config)
    metadata_output = config["server"].get("metadata_output")
    if metadata_output:
        atomic_write_json(repo_path(metadata_output), server.metadata)
    console.print(
        f"🚀 DP Policy Server Started · checkpoint={server.metadata['checkpoint_path']} "
        f"· endpoint=ws://{server.host}:{server.port}",
        style="success",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("⭐ DP Policy Server Stopped", style="success")


__all__ = ["DpPolicyAdapter", "DpPolicyServer", "build_policy_server"]


if __name__ == "__main__":
    main()
