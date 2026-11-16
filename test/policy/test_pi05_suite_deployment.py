from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common import canonical_hash
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from policy.pi05.config import SuiteConvertConfig
from policy.pi05.config import load_suite_convert_config
from policy.pi05.config import load_train_config
from policy.pi05.contract import PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
from policy.pi05.contract import PI05_REGULAR_INSERT_2MM_REPO_ID
from policy.pi05.contract import pi05_contract_for_task_mode
from policy.pi05.contract import pi05_dataset_contract_for_repo
from policy.pi05.contract import pi05_regular_insert_2mm_tasks
from policy.pi05.contract import pi05_task_specs_from_dataset_contract
from policy.pi05.inference import _validate_checkpoint_contract
from policy.pi05.openpi_config import _load_training_dataset_contract
from policy.pi05.serve_policy import Pi05PolicyAdapter

ROOT = Path(__file__).resolve().parents[2]


class _FakeEngine:
    checkpoint_path = Path("/tmp/pi05-checkpoint")
    checkpoint_step = 20
    chunk_size = 10
    model_action_dim = 32
    model_config = {"action_horizon": 10, "action_dim": 32}

    def __init__(self, task_mode: str) -> None:
        self.contract = pi05_contract_for_task_mode(task_mode)
        repo_id = (
            PI05_REGULAR_INSERT_2MM_REPO_ID
            if task_mode == "insert_only"
            else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
        )
        self.dataset_contract = pi05_dataset_contract_for_repo(repo_id, task_mode)
        self.prompt: str | None = None

    def predict(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        prompt: str,
        noise: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del state, front_rgb, wrist_rgb, noise
        self.prompt = prompt
        return np.zeros(
            (self.contract.action_horizon, self.contract.action_dim),
            dtype=np.float32,
        ), {}


def _dataset_metadata(task_mode: str, asset_id: str) -> dict[str, Any]:
    contract = pi05_contract_for_task_mode(task_mode)
    environment = {
        "task_id": contract.task_id,
        "task_variant": contract.task_variant,
        "asset_id": asset_id,
    }
    return {
        "dataset_name": f"pi05-{asset_id}",
        "demonstration_mode": task_mode,
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
        "environment_config": environment,
        "environment_identity": {
            **environment,
            "environment_sha256": canonical_hash(environment),
        },
        "policy_revision": "test",
        "backend": "cpu_sb3",
        "training_profile": "test",
    }


def _observation(task_mode: str, asset_id: str) -> dict[str, Any]:
    contract = pi05_contract_for_task_mode(task_mode)
    return {
        "task": {
            "task_id": contract.task_id,
            "task_variant": contract.task_variant,
            "asset_id": asset_id,
        },
        "state": {
            "joint_pos": np.zeros(7, dtype=np.float32),
            "wrist_wrench_processed": np.zeros(6, dtype=np.float32),
            "gripper_width": np.float32(0.04),
        },
        "images": {
            "front": np.zeros(contract.image_shape_hwc, dtype=np.uint8),
            "wrist": np.zeros(contract.image_shape_hwc, dtype=np.uint8),
        },
    }


@pytest.mark.parametrize("task_mode", ["insert_only", "grasp_then_insert"])
def test_suite_adapter_selects_each_asset_prompt(task_mode: str) -> None:
    tasks = pi05_regular_insert_2mm_tasks(task_mode)
    for task in tasks:
        engine = _FakeEngine(task_mode)
        adapter = Pi05PolicyAdapter(
            engine,
            _dataset_metadata(task_mode, task.asset_id),
            dataset_metadata_sha256="0" * 64,
        )
        adapter.reset({"task_id": "regular_insert", "seed": 7})
        prediction = adapter.predict(_observation(task_mode, task.asset_id))
        assert prediction.action.shape == (7,)
        assert engine.prompt == task.task


def test_grasp_suite_prompts_describe_grasping() -> None:
    tasks = pi05_regular_insert_2mm_tasks("grasp_then_insert")
    assert all(task.task.startswith("grasp the ") for task in tasks)
    assert all(" and insert it " in task.task for task in tasks)


def test_suite_adapter_rejects_an_unknown_asset() -> None:
    engine = _FakeEngine("insert_only")
    with pytest.raises(ValueError, match="not supported"):
        Pi05PolicyAdapter(
            engine,
            _dataset_metadata("insert_only", "unknown"),
            dataset_metadata_sha256="0" * 64,
        )


def test_dataset_contract_rejects_missing_task_fields() -> None:
    contract = _FakeEngine("insert_only").dataset_contract
    broken = {**contract, "tasks": [{"name": "circle"}]}
    with pytest.raises((TypeError, ValueError)):
        pi05_task_specs_from_dataset_contract(broken)


def _checkpoint_metadata(
    task_mode: str,
    repo_id: str,
    dataset_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    contract = pi05_contract_for_task_mode(task_mode)
    policy = {
        "policy_name": "pi05",
        "task_mode": task_mode,
        "state_dim": contract.state_dim,
        "action_dim": contract.action_dim,
        "action_horizon": contract.action_horizon,
        "action_execution": contract.action_execution,
        "flow_denoising_steps": 10,
        "model_input_contract": contract.to_metadata(),
    }
    if dataset_contract is not None:
        policy["dataset_contract"] = dataset_contract
        policy["dataset_contract_sha256"] = canonical_hash(dataset_contract)
    return {
        "config": {
            "model": {
                "pi05": True,
                "action_dim": 32,
                "action_horizon": 10,
                "max_token_len": 200,
                "discrete_state_input": False,
            },
            "data": {"repo_id": repo_id},
            "policy_metadata": policy,
        }
    }


@pytest.mark.parametrize("task_mode", ["insert_only", "grasp_then_insert"])
def test_suite_checkpoint_uses_the_exact_dataset_contract(task_mode: str) -> None:
    repo_id = (
        PI05_REGULAR_INSERT_2MM_REPO_ID
        if task_mode == "insert_only"
        else PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
    )
    expected = pi05_dataset_contract_for_repo(repo_id, task_mode)
    _, restored_contract, restored_dataset_contract = _validate_checkpoint_contract(
        _checkpoint_metadata(task_mode, repo_id, expected)
    )
    assert restored_contract == pi05_contract_for_task_mode(task_mode)
    assert restored_dataset_contract == expected


def test_suite_checkpoint_without_dataset_contract_is_rejected() -> None:
    with pytest.raises(ValueError, match="dataset contract"):
        _validate_checkpoint_contract(
            _checkpoint_metadata(
                "insert_only",
                PI05_REGULAR_INSERT_2MM_REPO_ID,
                None,
            )
        )


def test_grasp_suite_conversion_config_requires_grasp_prompts() -> None:
    insert_config = load_suite_convert_config(
        ROOT / "policy/pi05/configs/process_regular_insert_2mm.yaml"
    )
    payload = insert_config.model_dump()
    payload["task_mode"] = "grasp_then_insert"
    payload["dataset"]["repo_id"] = PI05_REGULAR_INSERT_2MM_GRASP_REPO_ID
    for source, task in zip(
        payload["sources"],
        pi05_regular_insert_2mm_tasks("grasp_then_insert"),
        strict=True,
    ):
        source["task"] = task.task
    config = SuiteConvertConfig.model_validate(payload)
    assert all(source.task.startswith("grasp the ") for source in config.sources)


def test_training_uses_the_exact_conversion_contract(tmp_path: Path) -> None:
    config = load_train_config(
        ROOT / "policy/pi05/configs/train_regular_insert_2mm_8gpu.yaml"
    )
    config = config.model_copy(
        update={
            "dataset": config.dataset.model_copy(
                update={"root": str(tmp_path)}
            )
        }
    )
    dataset_dir = tmp_path / config.dataset.repo_id
    dataset_dir.mkdir(parents=True)
    expected = pi05_dataset_contract_for_repo(
        config.dataset.repo_id,
        config.task_mode,
    )
    (dataset_dir / "insertjoco_conversion_meta.json").write_text(
        json.dumps({"repo_id": config.dataset.repo_id, "contract": expected}),
        encoding="utf-8",
    )
    assert _load_training_dataset_contract(config) == expected
