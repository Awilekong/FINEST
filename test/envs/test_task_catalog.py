# ruff: noqa: E402

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from benchmark.contract import action_spec_for_task
from envs.assets import load_insert_asset
from envs.tasks import (
    BackendId,
    TaskFamily,
    get_task_spec,
    list_rl_tasks,
    resolve_task,
    resolve_task_for_asset,
)
from envs.tasks.insertion import RegularInsertionEnv


ASSET_ROOT = ROOT / "assets" / "mujoco" / "insertjoco_assets"


def test_catalog_has_six_tasks_across_all_rl_task_families() -> None:
    specs = list_rl_tasks()
    assert tuple(spec.task_id for spec in specs) == (
        "regular_insert",
        "connector_insert",
        "charger_insert",
        "gear_insert",
        "gear_assembly",
        "surface_finishing",
    )
    assert tuple(dict.fromkeys(spec.family for spec in specs)) == tuple(TaskFamily)
    assert len({spec.task_variant for spec in specs}) == len(specs)


def test_task_specs_and_resolved_tasks_are_immutable() -> None:
    spec = get_task_spec("regular_insert")
    resolved = resolve_task("regular_insert", None, BackendId.CPU_SB3)
    with pytest.raises(FrozenInstanceError):
        spec.task_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        resolved.backend = BackendId.MJLAB  # type: ignore[misc]


@pytest.mark.parametrize(
    "asset_id",
    (
        "usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
        "type_c_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
    ),
)
def test_connector_catalog_supports_usb_a_and_type_c_on_both_backends(
    asset_id: str,
) -> None:
    for backend in BackendId:
        resolved = resolve_task("connector_insert", asset_id, backend)
        assert resolved.spec.family is TaskFamily.CONNECTOR
        assert resolved.asset_id == asset_id


@pytest.mark.parametrize(
    "task_id",
    ("charger_insert", "gear_insert", "gear_assembly"),
)
def test_specialized_tasks_resolve_on_both_backends(task_id: str) -> None:
    for backend in BackendId:
        resolved = resolve_task(task_id, None, backend)
        assert resolved.spec.family in {TaskFamily.CHARGER, TaskFamily.GEAR}


def test_surface_finishing_resolves_only_on_mjlab() -> None:
    resolved = resolve_task("surface_finishing", None, BackendId.MJLAB)
    assert resolved.spec.family is TaskFamily.FORCE_SURFACE
    with pytest.raises(ValueError, match="does not support backend"):
        resolve_task("surface_finishing", None, BackendId.CPU_SB3)


def test_every_asset_resolves_through_the_single_catalog() -> None:
    asset_ids = sorted(path.parent.name for path in ASSET_ROOT.glob("*/metadata.yaml"))
    assert len(asset_ids) == 41
    resolved = [
        resolve_task_for_asset(
            asset_id,
            BackendId.CPU_SB3
            if load_insert_asset(asset_id).supports_backend("cpu_sb3")
            else BackendId.MJLAB,
        )
        for asset_id in asset_ids
    ]
    assert {item.spec.family for item in resolved} == set(TaskFamily)


def test_benchmark_action_contract_is_the_canonical_il_boundary() -> None:
    for spec in list_rl_tasks():
        assert action_spec_for_task(spec.task_id) is SINGLE_ARM_DELTA_POSE_GRIPPER_7D
        assert spec.action_spec.shape == (6,)


def test_task_subclasses_cannot_override_final_lifecycle_methods() -> None:
    with pytest.raises(TypeError, match="final insertion lifecycle methods"):

        class InvalidLifecycleTask(RegularInsertionEnv):
            def step(self, action):  # type: ignore[no-untyped-def]
                return super().step(action)
