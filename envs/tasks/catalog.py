"""Canonical task catalog shared by environments, RL backends, and benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping

from envs.assets import InsertAsset, load_insert_asset

from .insertion import (
    ChargerInsertionEnv,
    ConnectorInsertionEnv,
    GearAssemblyEnv,
    GearInsertionEnv,
    RegularInsertionEnv,
    SingleArmInsertionEnv,
)


class BackendId(StrEnum):
    CPU_SB3 = "cpu_sb3"
    MJLAB = "mjlab"


class TaskFamily(StrEnum):
    REGULAR = "regular"
    CONNECTOR = "connector"
    CHARGER = "charger"
    GEAR = "gear"


@dataclass(frozen=True)
class ActionSpec:
    spec_id: str
    shape: tuple[int, ...]
    order: tuple[str, ...]
    semantics: str

    def to_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        return {
            key: list(item) if isinstance(item, tuple) else item
            for key, item in value.items()
        }


SINGLE_ARM_DELTA_POSE_6D = ActionSpec(
    spec_id="single_arm_delta_pose_6d",
    shape=(6,),
    order=("x", "y", "z", "roll_unused", "pitch_unused", "yaw"),
    semantics="task_scaled_delta_pose_without_eval_clipping_or_ema",
)
SIM2REAL_CARTESIAN_DELTA_POSE_6D = ActionSpec(
    spec_id="sim2real_cartesian_delta_pose_6d",
    shape=(6,),
    order=("x", "y", "z", "roll", "pitch", "yaw"),
    semantics="base_frame_filtered_cartesian_delta_pose",
)
SINGLE_ARM_DELTA_POSE_GRIPPER_7D = ActionSpec(
    spec_id="single_arm_delta_pose_gripper_7d",
    shape=(7,),
    order=(
        "x",
        "y",
        "z",
        "roll_unused",
        "pitch_unused",
        "yaw",
        "gripper_width_m",
    ),
    semantics="task_scaled_delta_pose_and_absolute_gripper_width_m",
)
DUAL_ARM_ABSOLUTE_POSE_16D = ActionSpec(
    spec_id="dual_arm_absolute_pose_16d",
    shape=(16,),
    order=(
        "right_position[0:3]",
        "right_quaternion_wxyz[3:7]",
        "left_position[7:10]",
        "left_quaternion_wxyz[10:14]",
        "right_gripper_width[14]",
        "left_gripper_width[15]",
    ),
    semantics="absolute_end_effector_pose_and_gripper_width",
)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_variant: str
    family: TaskFamily
    environment_class: type[SingleArmInsertionEnv]
    action_spec: ActionSpec
    supported_backends: frozenset[BackendId]
    accepted_asset_families: frozenset[str]
    accepted_asset_shapes: frozenset[str] = frozenset()
    default_asset_id: str | None = None
    asset_required: bool = False
    auto_resolve_from_asset: bool = True
    benchmark_enabled: bool = True


@dataclass(frozen=True)
class ResolvedTask:
    spec: TaskSpec
    backend: BackendId
    asset: InsertAsset | None

    @property
    def task_id(self) -> str:
        return self.spec.task_id

    @property
    def asset_id(self) -> str | None:
        return None if self.asset is None else self.asset.asset_id


_TASKS: Mapping[str, TaskSpec] = MappingProxyType(
    {
        "regular_insert": TaskSpec(
            task_id="regular_insert",
            task_variant="regular_insert_v1",
            family=TaskFamily.REGULAR,
            environment_class=RegularInsertionEnv,
            action_spec=SINGLE_ARM_DELTA_POSE_6D,
            supported_backends=frozenset(
                {BackendId.CPU_SB3, BackendId.MJLAB}
            ),
            accepted_asset_families=frozenset({"circular", "regular_polygon"}),
        ),
        "sim2real_insert": TaskSpec(
            task_id="sim2real_insert",
            task_variant="sim2real_insert_v1",
            family=TaskFamily.REGULAR,
            environment_class=RegularInsertionEnv,
            action_spec=SIM2REAL_CARTESIAN_DELTA_POSE_6D,
            supported_backends=frozenset({BackendId.MJLAB}),
            accepted_asset_families=frozenset({"circular", "regular_polygon"}),
            accepted_asset_shapes=frozenset({"circle", "square"}),
            asset_required=True,
            auto_resolve_from_asset=False,
            benchmark_enabled=False,
        ),
        "connector_insert": TaskSpec(
            task_id="connector_insert",
            task_variant="connector_insert_v1",
            family=TaskFamily.CONNECTOR,
            environment_class=ConnectorInsertionEnv,
            action_spec=SINGLE_ARM_DELTA_POSE_6D,
            supported_backends=frozenset(
                {BackendId.CPU_SB3, BackendId.MJLAB}
            ),
            accepted_asset_families=frozenset({"connector_profile"}),
            accepted_asset_shapes=frozenset({"usb_a", "type_c"}),
            default_asset_id="usb_a_clearance_0p5mm_rect_fixture_rlscale1p5_v2",
            asset_required=True,
        ),
        "charger_insert": TaskSpec(
            task_id="charger_insert",
            task_variant="charger_insert_v1",
            family=TaskFamily.CHARGER,
            environment_class=ChargerInsertionEnv,
            action_spec=SINGLE_ARM_DELTA_POSE_6D,
            supported_backends=frozenset(
                {BackendId.CPU_SB3, BackendId.MJLAB}
            ),
            accepted_asset_families=frozenset({"specialized_insertion"}),
            accepted_asset_shapes=frozenset({"charger"}),
            default_asset_id="charger_z_v1",
            asset_required=True,
        ),
        "gear_insert": TaskSpec(
            task_id="gear_insert",
            task_variant="gear_insert_source_aligned_v1",
            family=TaskFamily.GEAR,
            environment_class=GearInsertionEnv,
            action_spec=SINGLE_ARM_DELTA_POSE_6D,
            supported_backends=frozenset(
                {BackendId.CPU_SB3, BackendId.MJLAB}
            ),
            accepted_asset_families=frozenset({"specialized_insertion"}),
            accepted_asset_shapes=frozenset({"gear"}),
            default_asset_id="native_z_involute_gear_recess_v1",
            asset_required=True,
        ),
        "gear_assembly": TaskSpec(
            task_id="gear_assembly",
            task_variant="gear_assembly_v1",
            family=TaskFamily.GEAR,
            environment_class=GearAssemblyEnv,
            action_spec=SINGLE_ARM_DELTA_POSE_6D,
            supported_backends=frozenset(
                {BackendId.CPU_SB3, BackendId.MJLAB}
            ),
            accepted_asset_families=frozenset({"specialized_insertion"}),
            accepted_asset_shapes=frozenset({"gear_assembly"}),
            default_asset_id="factory_gear_assembly_v1",
            asset_required=True,
        ),
    }
)


def list_rl_tasks() -> tuple[TaskSpec, ...]:
    return tuple(_TASKS.values())


def list_benchmark_tasks() -> tuple[TaskSpec, ...]:
    """Return only tasks supported by the public 7D benchmark/IL boundary."""
    return tuple(spec for spec in _TASKS.values() if spec.benchmark_enabled)


def get_task_spec(task_id: str) -> TaskSpec:
    try:
        return _TASKS[str(task_id)]
    except KeyError as error:
        valid = ", ".join(_TASKS)
        raise ValueError(
            f"Unknown InsertJoco RL task_id={task_id!r}; expected one of: {valid}"
        ) from error


def _backend_id(backend: BackendId | str) -> BackendId:
    try:
        return BackendId(backend)
    except ValueError as error:
        valid = ", ".join(item.value for item in BackendId)
        raise ValueError(
            f"Unknown InsertJoco backend={backend!r}; expected one of: {valid}"
        ) from error


def resolve_task(
    task_id: str,
    asset_id: str | None,
    backend: BackendId | str,
) -> ResolvedTask:
    spec = get_task_spec(task_id)
    selected_backend = _backend_id(backend)
    if selected_backend not in spec.supported_backends:
        valid = ", ".join(sorted(item.value for item in spec.supported_backends))
        raise ValueError(
            f"task_id={spec.task_id!r} does not support backend="
            f"{selected_backend.value!r}; expected one of: {valid}"
        )

    selected_asset_id = asset_id or spec.default_asset_id
    if spec.asset_required and selected_asset_id is None:
        raise ValueError(f"task_id={spec.task_id!r} requires an asset_id")
    asset = (
        None
        if selected_asset_id is None
        else load_insert_asset(str(selected_asset_id))
    )
    if asset is not None:
        if asset.family not in spec.accepted_asset_families:
            expected = ", ".join(sorted(spec.accepted_asset_families))
            raise ValueError(
                f"asset_id={asset.asset_id!r} has family={asset.family!r}, but "
                f"task_id={spec.task_id!r} requires one of: {expected}"
            )
        if spec.accepted_asset_shapes and asset.shape not in spec.accepted_asset_shapes:
            expected = ", ".join(sorted(spec.accepted_asset_shapes))
            raise ValueError(
                f"asset_id={asset.asset_id!r} has shape={asset.shape!r}, but "
                f"task_id={spec.task_id!r} requires one of: {expected}"
            )
        if not asset.supports_backend(selected_backend.value):
            raise ValueError(
                f"asset_id={asset.asset_id!r} does not support backend="
                f"{selected_backend.value!r}"
            )
        if not asset.supports_arm_mode("single"):
            raise ValueError(
                f"asset_id={asset.asset_id!r} does not support single-arm tasks"
            )
    return ResolvedTask(spec=spec, backend=selected_backend, asset=asset)


def resolve_task_for_asset(
    asset_id: str | None,
    backend: BackendId | str,
) -> ResolvedTask:
    """Resolve the unique RL task compatible with an asset."""

    selected_backend = _backend_id(backend)
    if asset_id is None:
        return resolve_task("regular_insert", None, selected_backend)
    asset = load_insert_asset(str(asset_id))
    matches = tuple(
        spec
        for spec in _TASKS.values()
        if spec.auto_resolve_from_asset
        and selected_backend in spec.supported_backends
        and asset.family in spec.accepted_asset_families
        and (
            not spec.accepted_asset_shapes
            or asset.shape in spec.accepted_asset_shapes
        )
    )
    if len(matches) != 1:
        task_ids = ", ".join(spec.task_id for spec in matches) or "none"
        raise ValueError(
            f"asset_id={asset.asset_id!r} must resolve to exactly one RL task "
            f"for backend={selected_backend.value!r}; matched: {task_ids}"
        )
    return resolve_task(matches[0].task_id, asset.asset_id, selected_backend)


def create_cpu_environment(
    resolved_task: ResolvedTask,
    *,
    policy_mode: bool = True,
    render_mode: str | None = "human",
    randomize: bool = False,
    camera_keys: tuple[str, ...] | None = None,
    **options: Any,
) -> SingleArmInsertionEnv:
    del policy_mode
    if resolved_task.backend is not BackendId.CPU_SB3:
        raise ValueError(
            "create_cpu_environment requires a task resolved for backend='cpu_sb3'"
        )
    if camera_keys is None:
        camera_keys = ("front",)
    if resolved_task.asset_id is not None:
        options["asset_id"] = resolved_task.asset_id
    return resolved_task.spec.environment_class(
        render_mode=render_mode,
        randomize=randomize,
        hz=30,
        camera_keys=camera_keys,
        **options,
    )


def create_bimanual_environment(
    *,
    render_mode: str | None = "human",
    randomize: bool = False,
    camera_keys: tuple[str, ...] | None = None,
    **options: Any,
) -> Any:
    """Construct the non-RL bimanual benchmark task."""
    from envs.bimanual_assembly import PandaBimanualAssemblyGymEnv
    from envs.utils.observations import InsertJocoObsAdapter
    from envs.utils.policy_wrappers import DualArmPolicyWrapper

    if camera_keys is None:
        camera_keys = ("ego", "wrist_left", "wrist_right")
    environment = PandaBimanualAssemblyGymEnv(
        render_mode=render_mode,
        randomize=randomize,
        hz=30,
        camera_keys=camera_keys,
        **options,
    )
    environment = DualArmPolicyWrapper(environment)
    return InsertJocoObsAdapter(
        environment,
        proprio_keys=(
            "tcp_pose",
            "gripper_pose",
            "wrist_force",
            "socket_ori_pose",
            "peg_ori_pose",
            "table_delta_height",
        ),
    )


__all__ = [
    "ActionSpec",
    "BackendId",
    "DUAL_ARM_ABSOLUTE_POSE_16D",
    "ResolvedTask",
    "SIM2REAL_CARTESIAN_DELTA_POSE_6D",
    "SINGLE_ARM_DELTA_POSE_6D",
    "SINGLE_ARM_DELTA_POSE_GRIPPER_7D",
    "TaskFamily",
    "TaskSpec",
    "create_bimanual_environment",
    "create_cpu_environment",
    "get_task_spec",
    "list_benchmark_tasks",
    "list_rl_tasks",
    "resolve_task",
    "resolve_task_for_asset",
]
