"""Validation helpers for single-arm-insert serving and evaluation YAML files."""

from __future__ import annotations

from pathlib import Path

import yaml


MANUAL_CHECKPOINT_IDENTITY_KEYS = {"checkpoint_step", "checkpoint_sha256"}
ACT_DATA_CONTRACT = {
    "state": {
        "key": "act_proprio_state_13d",
        "dim": 13,
        "order": [
            "measured_joint_pos[0:7]",
            "wrist_wrench_processed[7:13]",
        ],
    },
    "images": {
        "camera_names": ["front", "wrist"],
        "shape_hwc": [640, 640, 3],
        "dtype": "uint8",
        "color_order": "rgb",
        "resize": False,
        "capture_phase": "pre_action",
    },
    "action": {
        "dim": 6,
        "order": ["x", "y", "z", "roll_unused", "pitch_unused", "yaw"],
        "training_target": "action_applied_ema_6d",
        "clip": [-1.0, 1.0],
        "server_applies_environment_action_ema": False,
        "environment_applies_action_ema": True,
    },
}
ACT_SERVER_CONFIG_PATH = "act/configs/serve_single_arm_insert_act.yaml"
ACT_ENVIRONMENT_PARAMS_PATH = "act/rl_expert_ckp/params.yaml"


def load_yaml_mapping(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
    return config


def _mapping(config: dict, key: str) -> dict:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _reject_manual_checkpoint_identity(config: dict) -> None:
    found: set[str] = set()

    def visit(value) -> None:
        if isinstance(value, dict):
            found.update(MANUAL_CHECKPOINT_IDENTITY_KEYS.intersection(value))
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(config)
    if found:
        raise ValueError(
            "Checkpoint step and SHA-256 are derived automatically; remove config keys: "
            f"{sorted(found)}"
        )


def _validate_act_inference_contract(contract: object) -> None:
    if not isinstance(contract, dict) or set(contract) != {
        "temporal_aggregation",
        "execute_steps",
        "max_history_chunks",
        "aggregation_decay",
    }:
        raise ValueError("ACT inference_contract has invalid fields")
    if contract["temporal_aggregation"] is not True or contract["execute_steps"] != 1:
        raise ValueError("ACT requires temporal_aggregation=true and execute_steps=1")
    max_history_chunks = contract["max_history_chunks"]
    if (
        not isinstance(max_history_chunks, int)
        or isinstance(max_history_chunks, bool)
        or max_history_chunks <= 0
    ):
        raise ValueError("ACT max_history_chunks must be a positive integer")
    aggregation_decay = contract["aggregation_decay"]
    if (
        not isinstance(aggregation_decay, (int, float))
        or isinstance(aggregation_decay, bool)
        or aggregation_decay < 0
    ):
        raise ValueError("ACT aggregation_decay must be non-negative")


def resolve_act_server_config(config: dict) -> dict:
    """Expand the five user-facing ACT server fields into the runtime contract."""
    if set(config) != {"policy", "server"}:
        raise ValueError("ACT server config must contain only policy and server")
    policy = _mapping(config, "policy")
    server = _mapping(config, "server")
    if set(policy) != {"checkpoint", "inference_contract"}:
        raise ValueError(
            "ACT server policy must contain checkpoint and inference_contract"
        )
    inference_contract = _mapping(policy, "inference_contract")
    if set(inference_contract) != {"max_history_chunks", "aggregation_decay"}:
        raise ValueError(
            "ACT server inference_contract must contain max_history_chunks and "
            "aggregation_decay"
        )
    if set(server) != {"host", "port"}:
        raise ValueError("ACT server section must contain host and port")
    return {
        "schema_version": 1,
        "policy": {
            "type": "act",
            "checkpoint": policy["checkpoint"],
            "device": "cuda:0",
            "inference_contract": {
                "temporal_aggregation": True,
                "execute_steps": 1,
                "max_history_chunks": inference_contract["max_history_chunks"],
                "aggregation_decay": inference_contract["aggregation_decay"],
            },
        },
        "server": {
            "host": server["host"],
            "port": server["port"],
            "metadata_output": None,
        },
    }


def resolve_act_evaluation_config(config: dict) -> dict:
    """Expand the five user-facing ACT evaluation fields into the runtime contract."""
    if set(config) != {"evaluation"}:
        raise ValueError("ACT evaluation config must contain only evaluation")
    evaluation = _mapping(config, "evaluation")
    expected = {"seed_start", "episodes", "max_steps", "save_videos", "output_dir"}
    if set(evaluation) != expected:
        raise ValueError(f"ACT evaluation section must contain exactly {sorted(expected)}")
    return {
        "schema_version": 1,
        "policy": {
            "type": "act",
            "server_config": ACT_SERVER_CONFIG_PATH,
            "contract": ACT_DATA_CONTRACT,
        },
        "environment": {
            "params": ACT_ENVIRONMENT_PARAMS_PATH,
            "cameras": ["front", "wrist"],
            "image_height": 640,
            "image_width": 640,
            "image_resize": False,
            "capture_phase": "pre_action",
            "control_hz": 50,
            "max_steps": evaluation["max_steps"],
        },
        "evaluation": {
            "seed_start": evaluation["seed_start"],
            "episodes": evaluation["episodes"],
            "stable_success_steps": 30,
            "stop_on_stable_success": True,
            "save_videos": evaluation["save_videos"],
            "video_crf": 23,
            "output_dir": evaluation["output_dir"],
        },
    }


def validate_server_config(config: dict) -> None:
    if config.get("schema_version") != 1:
        raise ValueError("Server config schema_version must be 1")
    _reject_manual_checkpoint_identity(config)
    policy = _mapping(config, "policy")
    if policy.get("type") != "act":
        raise ValueError("Server policy.type must be act")
    if not isinstance(policy.get("checkpoint"), str) or not policy["checkpoint"]:
        raise ValueError("Server policy.checkpoint must be a non-empty path")
    if not isinstance(policy.get("device"), str) or not policy["device"]:
        raise ValueError("Server policy.device must be a non-empty string")
    _validate_act_inference_contract(policy.get("inference_contract"))
    server = _mapping(config, "server")
    if not isinstance(server.get("host"), str) or not server["host"]:
        raise ValueError("Server server.host must be a non-empty string")
    port = server.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("Server server.port must be an integer in [1, 65535]")
    metadata_output = server.get("metadata_output")
    if metadata_output is not None and (
        not isinstance(metadata_output, str) or not metadata_output
    ):
        raise ValueError("Server server.metadata_output must be null or a non-empty path")


def validate_evaluation_config(config: dict) -> None:
    if config.get("schema_version") != 1:
        raise ValueError("Evaluation config schema_version must be 1")
    _reject_manual_checkpoint_identity(config)
    policy = _mapping(config, "policy")
    if policy.get("type") != "act":
        raise ValueError("Evaluation policy.type must be act")
    if not isinstance(policy.get("server_config"), str) or not policy["server_config"]:
        raise ValueError("ACT evaluation policy.server_config must be a non-empty path")
    if policy.get("contract") != ACT_DATA_CONTRACT:
        raise ValueError("ACT evaluation contract does not match the training data contract")

    environment = _mapping(config, "environment")
    required_environment_keys = {
        "params",
        "cameras",
        "image_height",
        "image_width",
        "capture_phase",
        "control_hz",
        "max_steps",
    }
    required_environment_keys.add("image_resize")
    for key in required_environment_keys:
        if key not in environment:
            raise ValueError(f"Evaluation environment.{key} is required")
    images = ACT_DATA_CONTRACT["images"]
    if (
        environment["cameras"] != images["camera_names"]
        or [environment["image_height"], environment["image_width"], 3]
        != images["shape_hwc"]
        or environment["image_resize"] is not False
        or environment["capture_phase"] != images["capture_phase"]
    ):
        raise ValueError("ACT environment image capture does not match policy.contract")
    evaluation = _mapping(config, "evaluation")
    for key in (
        "seed_start",
        "episodes",
        "stable_success_steps",
        "stop_on_stable_success",
        "save_videos",
        "video_crf",
        "output_dir",
    ):
        if key not in evaluation:
            raise ValueError(f"Evaluation evaluation.{key} is required")
    if not isinstance(evaluation["output_dir"], str) or not evaluation["output_dir"]:
        raise ValueError("Evaluation evaluation.output_dir must be a non-empty path")
    for key in ("episodes", "stable_success_steps"):
        value = evaluation[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Evaluation evaluation.{key} must be a positive integer")


def load_server_config(path: Path) -> dict:
    config = resolve_act_server_config(load_yaml_mapping(path))
    validate_server_config(config)
    return config


def load_evaluation_config(path: Path) -> dict:
    config = resolve_act_evaluation_config(load_yaml_mapping(path))
    validate_evaluation_config(config)
    return config
