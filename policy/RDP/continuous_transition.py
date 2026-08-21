"""RDP-only continuous transition into insertion evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np


def gear_assembly_entry_thresholds(config: dict[str, Any]) -> dict[str, float]:
    maximum_remaining_depth = float(config["minimum_lift_m"]) + float(
        config["position_tolerance_m"]
    )
    return {
        "xy_tolerance_m": float(config["handoff_position_tolerance_m"]),
        "maximum_remaining_depth_m": maximum_remaining_depth,
        "arming_height_m": max(
            0.5 * float(config["lift_clearance_m"]),
            maximum_remaining_depth + 0.01,
        ),
    }


def _gear_assembly_entry_ready(adapter: Any) -> bool | None:
    snapshot = adapter.env.rollout_snapshot()
    if str(snapshot.task_id) != "gear_assembly":
        return None
    thresholds = gear_assembly_entry_thresholds(adapter.config)
    root_xy_tensor, remaining_depth_tensor = (
        adapter.state.root_to_socket_metrics()
    )
    root_xy = float(root_xy_tensor[0].item())
    remaining_depth = float(remaining_depth_tensor[0].item())
    if not np.isfinite([root_xy, remaining_depth]).all():
        return False
    armed = bool(getattr(adapter, "_rdp_insertion_entry_armed", False))
    if remaining_depth >= thresholds["arming_height_m"]:
        armed = True
        adapter._rdp_insertion_entry_armed = True
    return bool(
        armed
        and adapter.grasp_established()
        and root_xy <= thresholds["xy_tolerance_m"]
        and remaining_depth <= thresholds["maximum_remaining_depth_m"]
    )


def _without_motion_stability(
    config: dict[str, Any],
    readiness: Callable[[], bool],
) -> bool:
    keys = (
        "linear_velocity_tolerance_m_s",
        "angular_velocity_tolerance_rad_s",
    )
    saved = {key: config[key] for key in keys}
    try:
        for key in keys:
            config[key] = float("inf")
        return bool(readiness())
    finally:
        config.update(saved)


def _continuous_cpu_adapter(base: type[Any]) -> type[Any]:
    class RDPContinuousCPUAdapter(base):
        def _handoff_is_ready(self) -> bool:
            return _without_motion_stability(
                self.config,
                super()._handoff_is_ready,
            )

    RDPContinuousCPUAdapter.__name__ = "RDPContinuousCPUAdapter"
    return RDPContinuousCPUAdapter


def _continuous_mjlab_adapter(base: type[Any]) -> type[Any]:
    class RDPContinuousMjlabAdapter(base):
        def _handoff_ready(self) -> bool:
            gear_ready = _gear_assembly_entry_ready(self)
            if gear_ready is not None:
                return gear_ready
            return _without_motion_stability(
                self.config,
                super()._handoff_ready,
            )

    RDPContinuousMjlabAdapter.__name__ = "RDPContinuousMjlabAdapter"
    return RDPContinuousMjlabAdapter


@contextmanager
def continuous_insertion_entry(backend: str, *, enabled: bool) -> Iterator[None]:
    """Use pose-and-grasp entry without requiring an intermediate stop.

    The shared benchmark remains untouched. The selected adapter class is
    replaced only inside this RDP evaluator process and restored immediately
    after evaluation.
    """
    if not enabled:
        yield
        return
    if backend == "mjlab":
        from benchmark import mjlab_runtime as adapter_module

        attribute = "MjlabGraspThenInsertAdapter"
        wrapper = _continuous_mjlab_adapter
    elif backend == "cpu_sb3":
        from benchmark import evaluation as adapter_module

        attribute = "GraspThenInsertAdapter"
        wrapper = _continuous_cpu_adapter
    else:
        raise ValueError(f"Unsupported RDP evaluation backend: {backend}")

    original = getattr(adapter_module, attribute)
    setattr(adapter_module, attribute, wrapper(original))
    try:
        yield
    finally:
        setattr(adapter_module, attribute, original)


__all__ = ["continuous_insertion_entry", "gear_assembly_entry_thresholds"]
