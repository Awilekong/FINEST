from __future__ import annotations

# ruff: noqa: E402

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab.task_geometry import ChargerTaskGeometry, GearTaskGeometry
from envs.rl.mjlab.task_geometry import gear_assembly_success


def test_gear_gpu_geometry_uses_front_and_recess_bottom_sites() -> None:
    site_xpos = torch.zeros(2, 3, 3)
    site_xpos[:, 1, 2] = 0.0105
    site_xpos[0, 0, 2] = 0.001
    site_xpos[1, 0, 0] = 0.003
    data = SimpleNamespace(
        site_xpos=site_xpos,
        xmat=torch.eye(3).repeat(2, 2, 1, 1),
    )
    geometry = GearTaskGeometry(
        data=data,
        peg_body_id=0,
        socket_body_id=1,
        front_site_id=0,
        entry_site_id=1,
        bottom_site_id=2,
        parameters={
            "success_bottom_error_m": 0.0015,
            "bottom_overtravel_m": 0.0003,
            "keypoint_scale_m": 0.053,
        },
        insertion_depth_m=0.0105,
    )

    root_xy, root_z = geometry.root_to_socket_metrics()
    assert torch.allclose(root_xy, torch.tensor([0.0, 0.003]))
    assert torch.allclose(root_z, torch.tensor([0.001, 0.0]))
    assert geometry.success(
        fraction=0.04,
        xy_threshold=0.0025,
        success_fraction=0.04,
        peg_tilt_deg=torch.zeros(2),
    ).tolist() == [True, False]
    assert torch.isclose(
        geometry.keypoint_distance()[0], torch.tensor(0.001)
    )


def test_gear_assembly_gpu_success_rejects_overtravel_and_tilt() -> None:
    success = gear_assembly_success(
        xy_dist=torch.tensor([0.0007, 0.0007, 0.0007, 0.0008]),
        axial_error=torch.tensor([0.0014, -0.0017, 0.0, 0.0]),
        peg_tilt_deg=torch.tensor([1.9, 0.0, 2.1, 0.0]),
        parameters={
            "success_bottom_error_m": 0.0015,
            "bottom_overtravel_m": 0.0016,
            "success_tilt_deg": 2.0,
        },
        insertion_depth_m=0.0375,
        fraction=0.04,
        xy_threshold=0.00075,
        success_fraction=0.04,
    )
    assert success.tolist() == [True, False, False, False]


def test_charger_gpu_geometry_supports_normal_and_swapped_blade_matching() -> None:
    site_xpos = torch.zeros(2, 9, 3)
    left_target = torch.tensor([-0.005, 0.0, -0.014])
    right_target = torch.tensor([0.005, 0.0, -0.014])
    site_xpos[:, 3] = torch.tensor([-0.005, 0.0, 0.0])
    site_xpos[:, 4] = torch.tensor([0.005, 0.0, 0.0])
    site_xpos[:, 5] = left_target
    site_xpos[:, 6] = right_target
    site_xpos[0, 0] = left_target
    site_xpos[0, 1] = right_target
    site_xpos[1, 0] = right_target
    site_xpos[1, 1] = left_target
    site_xpos[:, 2] = site_xpos[:, 7]
    data = SimpleNamespace(site_xpos=site_xpos)
    geometry = ChargerTaskGeometry(
        data=data,
        left_tip_site_id=0,
        right_tip_site_id=1,
        face_site_id=2,
        left_entry_site_id=3,
        right_entry_site_id=4,
        left_target_site_id=5,
        right_target_site_id=6,
        face_target_site_id=7,
        socket_entry_site_id=8,
        parameters={
            "success_depth_m": 0.014,
            "success_depth_difference_m": 0.00075,
            "success_xy_m": 0.001,
            "success_tilt_deg": 5.0,
        },
    )

    matching = geometry.matching()
    assert matching["swapped"].tolist() == [False, True]
    root_xy, root_z = geometry.root_to_socket_metrics()
    assert torch.allclose(root_xy, torch.zeros(2))
    assert torch.allclose(root_z, torch.zeros(2))
    assert geometry.success(
        fraction=0.04,
        xy_threshold=0.0025,
        success_fraction=0.04,
        peg_tilt_deg=torch.zeros(2),
    ).tolist() == [True, True]
    assert torch.allclose(geometry.keypoint_distance(), torch.zeros(2))


def test_charger_gpu_geometry_rejects_uneven_depth_and_tilt() -> None:
    site_xpos = torch.zeros(2, 9, 3)
    site_xpos[:, 3] = torch.tensor([-0.005, 0.0, 0.0])
    site_xpos[:, 4] = torch.tensor([0.005, 0.0, 0.0])
    site_xpos[:, 5] = torch.tensor([-0.005, 0.0, -0.014])
    site_xpos[:, 6] = torch.tensor([0.005, 0.0, -0.014])
    site_xpos[:, 0] = site_xpos[:, 5]
    site_xpos[:, 1] = site_xpos[:, 6]
    site_xpos[0, 1, 2] = -0.012
    data = SimpleNamespace(site_xpos=site_xpos)
    geometry = ChargerTaskGeometry(
        data=data,
        left_tip_site_id=0,
        right_tip_site_id=1,
        face_site_id=2,
        left_entry_site_id=3,
        right_entry_site_id=4,
        left_target_site_id=5,
        right_target_site_id=6,
        face_target_site_id=7,
        socket_entry_site_id=8,
        parameters={
            "success_depth_m": 0.014,
            "success_depth_difference_m": 0.00075,
            "success_xy_m": 0.001,
            "success_tilt_deg": 5.0,
        },
    )

    success = geometry.success(
        fraction=0.04,
        xy_threshold=0.0025,
        success_fraction=0.04,
        peg_tilt_deg=torch.tensor([0.0, 6.0]),
    )
    assert success.tolist() == [False, False]
