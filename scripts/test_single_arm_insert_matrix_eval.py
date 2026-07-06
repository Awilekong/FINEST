import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import numpy as np

from eval_single_arm_insert_matrix import (
    _add_wrist_wrench_to_row,
    _format_frame_with_wrist_plot,
    _wrist_plot_limits,
)


def test_add_wrist_wrench_to_row_writes_raw_force_and_torque_components():
    row = {"reward": 1.0}
    wrench = np.asarray([1.0, -2.0, 3.5, 0.1, -0.2, 0.3], dtype=np.float64)

    updated = _add_wrist_wrench_to_row(row, wrench)

    assert updated is row
    assert updated["wrist_fx"] == 1.0
    assert updated["wrist_fy"] == -2.0
    assert updated["wrist_fz"] == 3.5
    assert updated["wrist_mx"] == 0.1
    assert updated["wrist_my"] == -0.2
    assert updated["wrist_mz"] == 0.3


def test_wrist_plot_limits_are_symmetric_and_include_force_and_torque_history():
    histories = [
        np.asarray([[0.0, -2.0, 4.0, 0.1, -0.3, 0.2]], dtype=np.float64),
        np.asarray([[1.0, 3.0, -5.0, -0.4, 0.2, 0.1]], dtype=np.float64),
    ]

    limits = _wrist_plot_limits(histories)

    assert limits["force"] == (-5.0, 5.0)
    assert limits["torque"] == (-0.4, 0.4)


def test_format_frame_with_wrist_plot_adds_nonblank_plot_area_below_camera_frame():
    frame = np.full((80, 120, 3), 128, dtype=np.uint8)
    history = np.asarray(
        [
            [0.0, 0.0, -8.0, 0.0, -0.07, 0.0],
            [0.5, -0.2, -7.5, 0.02, -0.05, 0.01],
            [1.0, -0.4, -6.0, 0.04, -0.02, 0.02],
        ],
        dtype=np.float64,
    )

    formatted = _format_frame_with_wrist_plot(
        frame=frame,
        label="ep 0 seed 1 step 2",
        cell_size=160,
        success=True,
        invalid=False,
        wrist_history=history,
        force_limits={"force": (-10.0, 10.0), "torque": (-0.1, 0.1)},
        force_plot_height=120,
    )

    assert formatted.shape == (280, 160, 3)
    plot_area = formatted[160:, :, :]
    assert np.unique(plot_area.reshape(-1, 3), axis=0).shape[0] > 4


def main():
    test_add_wrist_wrench_to_row_writes_raw_force_and_torque_components()
    test_wrist_plot_limits_are_symmetric_and_include_force_and_torque_history()
    test_format_frame_with_wrist_plot_adds_nonblank_plot_area_below_camera_frame()


if __name__ == "__main__":
    main()
