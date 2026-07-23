# ruff: noqa: E402

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile
from envs.rl.sb3.config import resolved_config, structure_single_arm_config
from envs.rl.sb3.environment import make_single_arm_environment


GOLDEN_PATH = ROOT / "test" / "fixtures" / "rl_trajectory_golden_v1.json"
PROFILE_PATHS = {
    "regular_insert": "regular_insert/sb3/default/train.yaml",
    "connector_insert": (
        "connector_insert/sb3/usb_a_tacinsert_t1_step_noise_5m/train.yaml"
    ),
    "charger_insert": "charger_insert/sb3/default/train.yaml",
    "gear_insert": "gear_insert/sb3/default/train.yaml",
}
OMITTED_INFO_KEYS = {
    "asset_id",
    "step_wall_time",
    "task_id",
    "task_variant",
}


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            str(key): _plain(item)
            for key, item in value.items()
            if key not in OMITTED_INFO_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _assert_nested_equal(actual: Any, expected: Any, *, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), path
        for key in expected:
            _assert_nested_equal(
                actual[key],
                expected[key],
                path=f"{path}.{key}",
            )
        return
    if isinstance(expected, list):
        np.testing.assert_allclose(
            np.asarray(actual),
            np.asarray(expected),
            rtol=1.0e-6 if "observation" in path else 1.0e-9,
            atol=1.0e-6 if "observation" in path else 1.0e-10,
            err_msg=path,
        )
        return
    if isinstance(expected, float):
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1.0e-6 if "observation" in path else 1.0e-9,
            atol=1.0e-6 if "observation" in path else 1.0e-10,
            err_msg=path,
        )
        return
    assert actual == expected, path


def test_current_tasks_match_pre_refactor_fixed_trajectories() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["schema"] == "insertjoco.rl_trajectory_golden.v1"
    assert golden["source_version"] == "98d0f29ee1684a577491e37665d1edb8101aceb5"
    assert set(golden["tasks"]) == set(PROFILE_PATHS)

    actions = np.asarray(golden["actions"], dtype=np.float32)
    seed = int(golden["seed"])
    for task_id, relative_path in PROFILE_PATHS.items():
        _, source = compose_profile(ROOT / "task_config" / relative_path)
        config = resolved_config(structure_single_arm_config("train", source))
        expected = golden["tasks"][task_id]
        assert config["environment"].get("asset_id") == expected["asset_id"]

        environment = make_single_arm_environment(
            seed=seed,
            camera_keys=("front",),
            render_mode=None,
            environment_config=config["environment"],
            policy_config=config["policy"],
        )
        try:
            observation, reset_info = environment.reset(seed=seed)
            _assert_nested_equal(
                _plain(observation),
                expected["reset_observation"],
                path=f"{task_id}.reset_observation",
            )
            _assert_nested_equal(
                _plain(reset_info),
                expected["reset_info"],
                path=f"{task_id}.reset_info",
            )

            for index, (action, expected_step) in enumerate(
                zip(actions, expected["steps"], strict=True)
            ):
                observation, reward, terminated, truncated, info = environment.step(
                    action
                )
                actual_step = {
                    "observation": _plain(observation),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "info": _plain(info),
                }
                _assert_nested_equal(
                    actual_step,
                    expected_step,
                    path=f"{task_id}.steps[{index}]",
                )
        finally:
            environment.close()
