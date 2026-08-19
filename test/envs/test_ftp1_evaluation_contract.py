from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np


os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.tasks import BackendId  # noqa: E402
from envs.tasks import create_cpu_environment  # noqa: E402
from envs.tasks import resolve_task  # noqa: E402


def test_ftp1_evaluation_snapshot_exposes_control_state_at_50hz() -> None:
    environment = create_cpu_environment(
        resolve_task(
            "regular_insert",
            "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            BackendId.CPU_SB3,
        ),
        render_mode=None,
        randomize=False,
        seed=17,
        hz=50,
        safety_profile="tail_safe",
    )
    try:
        environment.reset(seed=17)
        before = environment.rollout_snapshot()
        assert before.control_dt == 0.02
        assert before.render_fps == 50
        np.testing.assert_allclose(
            before.position_action_threshold,
            [0.010, 0.010, 0.007],
        )
        np.testing.assert_allclose(
            before.rotation_action_threshold,
            [0.097, 0.097, 0.035],
        )

        action = np.zeros(6, dtype=np.float32)
        action[5] = 0.5
        environment.step_imitation_action(action)
        after = environment.rollout_snapshot()
        np.testing.assert_allclose(
            after.commanded_yaw - before.commanded_yaw,
            0.5 * 0.035,
            atol=1.0e-9,
        )
    finally:
        environment.close()
