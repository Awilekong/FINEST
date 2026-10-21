from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.mjlab_runtime import MjlabBenchmarkEnvironment  # noqa: E402


class _FakeMjlabState:
    def __init__(self, task_id: str, torch) -> None:
        self._torch = torch
        self.cfg = {
            "task_id": task_id,
            "reward": {
                "tacinsert": {
                    "enabled": True,
                    "milestone_xy_threshold_m": 0.0025,
                    "success_fraction": 0.1,
                }
            },
        }
        self.insertion_depth_m = 0.03
        self.processed_wrist_wrench = torch.zeros((1, 6))
        self.asset = None
        self.task_parameters = {
            "success_depth_m": 0.01,
            "success_xy_m": 0.002,
            "success_tilt_deg": 2.0,
            "success_depth_difference_m": 0.001,
            "bottom_overtravel_m": 0.0015,
            "success_bottom_error_m": 0.0015,
        }

    def root_to_socket_metrics(self):
        return self._torch.tensor([0.001]), self._torch.tensor([0.001])

    def task_diagnostics(self):
        return {
            "left_depth_m": self._torch.tensor([0.011]),
            "right_depth_m": self._torch.tensor([0.0105]),
            "max_tip_xy_error_m": self._torch.tensor([0.001]),
            "gear_shaft_zone_neighbor_contact_fraction": self._torch.tensor(
                [0.0]
            ),
        }

    def peg_tilt_deg(self):
        return self._torch.tensor([1.0])

    def symmetry_yaw_error_rad(self):
        return self._torch.tensor([0.0])

    def peg_socket_contact(self):
        return self._torch.tensor([True])

    def peg_socket_penetration_m(self):
        return self._torch.tensor([0.0005])


@pytest.mark.parametrize(
    ("task_id", "expected_extra_conditions"),
    [
        ("regular_insert", set()),
        ("connector_insert", {"penetration_valid"}),
        ("charger_insert", {"tilt_aligned", "depth_balanced"}),
        ("gear_insert", {"not_overtravelled"}),
        ("gear_assembly", {"tilt_aligned", "not_overtravelled"}),
    ],
)
def test_mjlab_diagnostic_condition_schema_matches_cpu_contract(
    task_id: str,
    expected_extra_conditions: set[str],
) -> None:
    torch = pytest.importorskip("torch")
    environment = MjlabBenchmarkEnvironment.__new__(MjlabBenchmarkEnvironment)
    environment.state = _FakeMjlabState(task_id, torch)

    metrics = environment._benchmark_metrics(
        task_geometry_success=True,
        phase_success=True,
    )

    assert set(metrics["conditions"]) == {
        "xy_aligned",
        "depth_reached",
        "phase_aligned",
        "task_geometry_valid",
        *expected_extra_conditions,
    }
