"""Stateful ACT adapter exposed by the websocket server."""

from __future__ import annotations

import time

import numpy as np


ACT_STATE_ORDER = [
    "measured_joint_pos[0:7]",
    "wrist_wrench_processed[7:13]",
]
ACT_ACTION_ORDER = ["x", "y", "z", "roll_unused", "pitch_unused", "yaw"]
def build_server_metadata(
    artifact,
    config: dict,
    inference_contract: dict | None = None,
) -> dict:
    dataset = config["dataset"]
    temporal = config["temporal"]
    inference_contract = inference_contract or {
        "temporal_aggregation": True,
        "execute_steps": 1,
        "max_history_chunks": int(temporal["chunk_size"]),
        "aggregation_decay": 0.01,
    }
    contract_metadata = {
        "state_dim": int(dataset["state_dim"]),
        "state_key": "act_proprio_state_13d",
        "state_order": ACT_STATE_ORDER,
        "action_dim": int(dataset["action_dim"]),
        "action_order": ACT_ACTION_ORDER,
        "environment_action_order": ACT_ACTION_ORDER,
        "image_shape_hwc": [
            int(dataset["image_shape"][1]),
            int(dataset["image_shape"][2]),
            int(dataset["image_shape"][0]),
        ],
        "image_resize": False,
        "image_dtype": "uint8",
        "image_color_order": "rgb",
        "training_action_target": "action_applied_ema_6d",
        "environment_applies_action_ema": True,
    }
    return {
        "protocol": "insertjoco.starvla.msgpack.v1",
        "policy_type": "act",
        "checkpoint_path": artifact.checkpoint_path,
        "checkpoint_sha256": artifact.checkpoint_sha256,
        "checkpoint_step": artifact.global_step,
        "checkpoint_state_key": artifact.model_state_key,
        "config_sha256": artifact.config_sha256,
        "split_hash": artifact.split_hash,
        "strict_load": artifact.strict_load,
        **contract_metadata,
        "camera_names": dataset["camera_names"],
        "control_hz": 50,
        "capture_phase": "pre_action",
        "model_action_horizon": int(temporal["chunk_size"]),
        **inference_contract,
        "n_obs_steps": 1,
        "normalization": "checkpoint_train_split_only",
        "normalization_id": artifact.checkpoint_sha256,
        "action_clip": [-1.0, 1.0],
        "server_applies_environment_action_ema": False,
        "reset_required": True,
    }


def validate_server_metadata(
    metadata: dict,
    expected_contract: dict | None = None,
) -> None:
    expected = {
        "protocol": "insertjoco.starvla.msgpack.v1",
        "camera_names": ["front", "wrist"],
        "control_hz": 50,
        "capture_phase": "pre_action",
        "action_clip": [-1.0, 1.0],
        "server_applies_environment_action_ema": False,
        "environment_applies_action_ema": True,
        "reset_required": True,
        "strict_load": True,
        "policy_type": "act",
        "state_dim": 13,
        "state_key": "act_proprio_state_13d",
        "state_order": ACT_STATE_ORDER,
        "action_dim": 6,
        "action_order": ACT_ACTION_ORDER,
        "environment_action_order": ACT_ACTION_ORDER,
        "image_shape_hwc": [640, 640, 3],
        "image_resize": False,
        "image_dtype": "uint8",
        "image_color_order": "rgb",
        "training_action_target": "action_applied_ema_6d",
        "temporal_aggregation": True,
        "execute_steps": 1,
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if expected_contract is not None:
        contract_expected = {
            "state_key": expected_contract["state"]["key"],
            "state_dim": expected_contract["state"]["dim"],
            "state_order": expected_contract["state"]["order"],
            "camera_names": expected_contract["images"]["camera_names"],
            "image_shape_hwc": expected_contract["images"]["shape_hwc"],
            "image_dtype": expected_contract["images"]["dtype"],
            "image_color_order": expected_contract["images"]["color_order"],
            "image_resize": expected_contract["images"]["resize"],
            "capture_phase": expected_contract["images"]["capture_phase"],
            "action_dim": expected_contract["action"]["dim"],
            "action_order": expected_contract["action"]["order"],
            "training_action_target": expected_contract["action"]["training_target"],
            "action_clip": expected_contract["action"]["clip"],
            "server_applies_environment_action_ema": expected_contract["action"][
                "server_applies_environment_action_ema"
            ],
            "environment_applies_action_ema": expected_contract["action"][
                "environment_applies_action_ema"
            ],
        }
        mismatches.extend(
            key for key, value in contract_expected.items() if metadata.get(key) != value
        )
    if mismatches:
        raise ValueError(f"Policy server metadata mismatch: {sorted(set(mismatches))}")


class SingleArmInsertServerPolicy:
    def __init__(self, policy) -> None:
        self._policy = policy
        self._session_id: str | None = None

    def _state(self) -> dict:
        return {
            "temporal_state_size": int(getattr(self._policy, "temporal_state_size", 0)),
            "history_size": int(getattr(self._policy, "history_size", 0)),
            "action_cache_size": int(getattr(self._policy, "action_cache_size", 0)),
        }

    def reset(self, *, session_id: str | None, seed: int | None) -> dict:
        if not session_id:
            raise ValueError("reset requires a non-empty session_id")
        self._policy.reset(seed)
        self._session_id = session_id
        return {"session_id": session_id, "seed": seed, **self._state()}

    def infer(self, *, session_id: str | None, payload: dict | None) -> dict:
        if session_id != self._session_id:
            raise ValueError("infer session_id does not match the most recent reset")
        if not isinstance(payload, dict):
            raise ValueError("infer payload must be a dictionary")
        expected = {"state", "front_rgb", "wrist_rgb"}
        if set(payload) != expected:
            raise ValueError(f"infer payload keys must be {sorted(expected)}")
        started = time.perf_counter()
        output = self._policy.step(
            np.asarray(payload["state"]),
            np.asarray(payload["front_rgb"]),
            np.asarray(payload["wrist_rgb"]),
        )
        inference_ms = (time.perf_counter() - started) * 1000.0
        return {**output, **self._state(), "server_inference_ms": inference_ms}
