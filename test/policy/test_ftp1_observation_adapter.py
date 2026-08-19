from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.FTP.observation_adapter import build_ftp1_model_inputs  # noqa: E402


def test_benchmark_observation_maps_to_frozen_ftp1_inputs() -> None:
    front = np.zeros((640, 640, 3), dtype=np.uint8)
    front[..., 0] = 17
    wrist = np.zeros((640, 640, 3), dtype=np.uint8)
    wrist[..., 1] = 29
    wrench = np.asarray([1.0, -2.0, 3.0, -0.4, 0.5, -0.6], dtype=np.float32)
    joint_pos = np.linspace(-0.3, 0.3, 7, dtype=np.float32)
    inputs = build_ftp1_model_inputs(
        {
            "task": {
                "task_id": "regular_insert",
                "task_variant": "regular_insert_v1",
                "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            },
            "state": {
                "joint_pos": joint_pos,
                "gripper_width": np.asarray([0.012], dtype=np.float32),
                "wrist_wrench_processed": wrench,
            },
            "images": {"front": front, "wrist": wrist},
        }
    )

    assert set(inputs.images) == {
        "camera_ego_rgb_0",
        "right_wrist_camera_rgb_0",
    }
    assert all(image.shape == (224, 224, 3) for image in inputs.images.values())
    assert all(image.dtype == np.uint8 for image in inputs.images.values())
    assert np.all(inputs.images["camera_ego_rgb_0"][..., 0] == 17)
    assert np.all(inputs.images["right_wrist_camera_rgb_0"][..., 1] == 29)
    assert inputs.state.shape == (1, 120)
    np.testing.assert_array_equal(inputs.state[0, :9], 0.0)
    np.testing.assert_array_equal(inputs.state[0, 9:16], joint_pos)
    assert inputs.state[0, 44] == np.float32(0.012)
    expected_state_dim_mask = np.zeros((1, 120), dtype=np.bool_)
    expected_state_dim_mask[0, 9:16] = True
    expected_state_dim_mask[0, 44] = True
    np.testing.assert_array_equal(inputs.state_dim_mask, expected_state_dim_mask)
    np.testing.assert_array_equal(
        inputs.tactiles["right_tactile_grippertorque"],
        wrench[None, None, :],
    )
    assert inputs.tactile_function_areas == {
        "right_tactile_grippertorque": [15]
    }
    assert inputs.tactile_sensors == {
        "right_tactile_grippertorque": "FrankaTorque"
    }
    assert inputs.prompt == "insert the circular peg into the circular socket."
