"""Theory-driven Virtual Guidance Wrench proof-of-concept utilities."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import zarr
from scipy.spatial.transform import Rotation

from benchmark.video_writer import Mp4VideoWriter
from envs.controllers import (
    FirstOrderLowPass,
    VirtualAdmittanceConfig,
    VirtualAdmittanceController,
    inverse_guidance_wrench,
    transform_wrench_to_tcp_world,
)
from envs.tasks import BackendId, create_cpu_environment, resolve_task


SCHEMA_NAME = "insertjoco.virtual_guidance_poc"
SCHEMA_VERSION = 1
PROTOCOL_REVISION = 6
SEED = 20260812
PHYSICS_DT_S = 0.002
CONTROL_DT_S = 0.02
POLICY_SUBSTEPS = int(round(CONTROL_DT_S / PHYSICS_DT_S))
WRENCH_CUTOFF_HZ = 20.0
WRENCH_SENSOR_TO_ENVIRONMENT_SIGN = -1.0
WRIST_ZEROING_DURATION_S = 0.6
WRIST_ZEROING_AVERAGING_S = 0.2
TARGET_CONTACT_FORCE_N = 5.0
MASS = np.asarray([5.0, 5.0, 5.0, 0.05, 0.05, 0.05], dtype=np.float64)
DAMPING = np.asarray([100.0, 100.0, 100.0, 1.0, 1.0, 1.0], dtype=np.float64)
MAX_ABS_TWIST = np.asarray([0.2, 0.2, 0.2, 1.0, 1.0, 1.0], dtype=np.float64)
FREE_NONINFERIOR_RMSE_MARGIN_M = 0.00025
FREE_NONINFERIOR_P95_MARGIN_M = 0.00050
FREE_NONINFERIOR_MAX_MARGIN_M = 0.00050
FREE_NONINFERIOR_FINAL_MARGIN_M = 0.00025
FREE_NONINFERIOR_ORIENTATION_MARGIN_DEG = 0.10
HYBRID_CONTACT_TRIGGER_N = 0.25
HYBRID_PRE_SWITCH_MAX_DIFFERENCE_M = 1.0e-6
HYBRID_ACTIVATION_REFERENCE_JUMP_M = 5.0e-4

PHASE_SETTLE = 0
PHASE_FREE = 1
PHASE_FREE_SETTLE = 2
PHASE_APPROACH = 3
PHASE_HOLD = 4
PHASE_RELEASE = 5
PHASE_NAMES = {
    PHASE_SETTLE: "settle",
    PHASE_FREE: "free",
    PHASE_FREE_SETTLE: "free_settle",
    PHASE_APPROACH: "approach",
    PHASE_HOLD: "hold",
    PHASE_RELEASE: "release",
}


def _disabled_randomization() -> dict[str, Any]:
    reset = {
        name: {"enabled": False}
        for name in (
            "table_height",
            "socket_position",
            "socket_yaw",
            "hand_position",
            "hand_yaw",
            "held_peg_position",
        )
    }
    return {
        "reset": reset,
        "visual": {"enabled": False},
        "dynamics": {"enabled": False},
    }


def create_poc_environment(*, render: bool) -> Any:
    """Create the frozen deterministic CPU MuJoCo environment."""

    return create_cpu_environment(
        resolve_task("regular_insert", None, BackendId.CPU_SB3),
        render_mode="rgb_array" if render else None,
        camera_keys=("front",),
        seed=SEED,
        control_dt=CONTROL_DT_S,
        physics_dt=PHYSICS_DT_S,
        time_limit=20.0,
        action_ema_enabled=False,
        randomization_config=_disabled_randomization(),
        observation_noise_config={"enabled": False},
        wrist_wrench_config={
            "actor_observation_enabled": False,
            "critic_state_enabled": False,
            "tare_enabled": True,
            "ema_alpha": 0.25,
        },
        physics_profile="soft_contact",
        safety_profile="current",
    )


def _git_revision(root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
    ).strip()


def _quaternion_delta_world(
    previous_wxyz: np.ndarray,
    current_wxyz: np.ndarray,
) -> np.ndarray:
    previous = Rotation.from_quat(previous_wxyz, scalar_first=True)
    current = Rotation.from_quat(current_wxyz, scalar_first=True)
    return (current * previous.inv()).as_rotvec()


def pose_finite_difference_twist(
    position: np.ndarray,
    quaternion_wxyz: np.ndarray,
    *,
    dt: float,
) -> np.ndarray:
    """Build endpoint twists exactly aligned with semi-implicit pose integration."""

    positions = np.asarray(position, dtype=np.float64)
    quaternions = np.asarray(quaternion_wxyz, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("position must have shape (T, 3)")
    if quaternions.shape != (positions.shape[0], 4):
        raise ValueError("quaternion_wxyz must have shape (T, 4)")
    if positions.shape[0] < 2:
        raise ValueError("at least two poses are required")
    twist = np.zeros((positions.shape[0], 6), dtype=np.float64)
    twist[1:, :3] = np.diff(positions, axis=0) / float(dt)
    for index in range(1, positions.shape[0]):
        twist[index, 3:] = _quaternion_delta_world(
            quaternions[index - 1],
            quaternions[index],
        ) / float(dt)
    return twist


@dataclass
class HighRateTrace:
    """Aligned pre-action wrench and post-action robot state."""

    initial_position: np.ndarray
    initial_quaternion_wxyz: np.ndarray
    initial_measured_twist: np.ndarray
    target_position: list[np.ndarray]
    target_quaternion_wxyz: list[np.ndarray]
    actual_position: list[np.ndarray]
    actual_quaternion_wxyz: list[np.ndarray]
    measured_twist: list[np.ndarray]
    sensor_wrench_raw: list[np.ndarray]
    sensor_wrench_corrected: list[np.ndarray]
    sensor_wrench_world_tcp_raw: list[np.ndarray]
    sensor_wrench_world_tcp_filtered: list[np.ndarray]
    external_wrench_raw: list[np.ndarray]
    external_wrench: list[np.ndarray]
    contact_truth_wrench_raw: list[np.ndarray]
    contact_truth_wrench: list[np.ndarray]
    contact_pre: list[bool]
    contact_post: list[bool]
    phase: list[int]
    invalid_physics: bool = False
    invalid_reason: str = ""

    def arrays(self) -> dict[str, np.ndarray]:
        position = np.concatenate(
            (
                self.initial_position[None, :],
                np.asarray(self.actual_position, dtype=np.float64),
            ),
            axis=0,
        )
        quaternion = np.concatenate(
            (
                self.initial_quaternion_wxyz[None, :],
                np.asarray(self.actual_quaternion_wxyz, dtype=np.float64),
            ),
            axis=0,
        )
        measured_twist = np.concatenate(
            (
                self.initial_measured_twist[None, :],
                np.asarray(self.measured_twist, dtype=np.float64),
            ),
            axis=0,
        )
        return {
            "target_position": np.asarray(self.target_position, dtype=np.float64),
            "target_quaternion_wxyz": np.asarray(
                self.target_quaternion_wxyz,
                dtype=np.float64,
            ),
            "actual_position": position,
            "actual_quaternion_wxyz": quaternion,
            "actual_twist_fd": pose_finite_difference_twist(
                position,
                quaternion,
                dt=PHYSICS_DT_S,
            ),
            "actual_twist_measured": measured_twist,
            "sensor_wrench_raw": np.asarray(self.sensor_wrench_raw, dtype=np.float64),
            "sensor_wrench_corrected": np.asarray(
                self.sensor_wrench_corrected,
                dtype=np.float64,
            ),
            "sensor_wrench_world_tcp_raw": np.asarray(
                self.sensor_wrench_world_tcp_raw,
                dtype=np.float64,
            ),
            "sensor_wrench_world_tcp_filtered": np.asarray(
                self.sensor_wrench_world_tcp_filtered,
                dtype=np.float64,
            ),
            "external_wrench_raw": np.asarray(
                self.external_wrench_raw,
                dtype=np.float64,
            ),
            "external_wrench": np.asarray(self.external_wrench, dtype=np.float64),
            "contact_truth_wrench_raw": np.asarray(
                self.contact_truth_wrench_raw,
                dtype=np.float64,
            ),
            "contact_truth_wrench": np.asarray(
                self.contact_truth_wrench,
                dtype=np.float64,
            ),
            "contact_pre": np.asarray(self.contact_pre, dtype=np.bool_),
            "contact_post": np.asarray(self.contact_post, dtype=np.bool_),
            "phase": np.asarray(self.phase, dtype=np.int8),
            "timestamp": np.arange(len(self.phase), dtype=np.float64) * PHYSICS_DT_S,
        }


def contact_wrench_to_tcp_world(
    *,
    contact_wrench: np.ndarray,
    contact_frame_world: np.ndarray,
    contact_position_world: np.ndarray,
    tcp_position_world: np.ndarray,
    tool_is_geom1: bool,
) -> np.ndarray:
    """Express MuJoCo's contact wrench as environment-on-tool at the TCP."""

    wrench = np.asarray(contact_wrench, dtype=np.float64)
    frame = np.asarray(contact_frame_world, dtype=np.float64)
    contact_position = np.asarray(contact_position_world, dtype=np.float64)
    tcp_position = np.asarray(tcp_position_world, dtype=np.float64)
    if wrench.shape != (6,) or not np.isfinite(wrench).all():
        raise ValueError("contact_wrench must be a finite array with shape (6,)")
    if frame.shape != (3, 3) or not np.isfinite(frame).all():
        raise ValueError("contact_frame_world must be a finite (3, 3) array")
    if contact_position.shape != (3,) or not np.isfinite(contact_position).all():
        raise ValueError(
            "contact_position_world must be a finite array with shape (3,)"
        )
    if tcp_position.shape != (3,) or not np.isfinite(tcp_position).all():
        raise ValueError("tcp_position_world must be a finite array with shape (3,)")

    # MuJoCo stores the contact-frame axes as rows and reports the wrench on
    # geom2. Flip it when the held tool is geom1 to obtain environment-on-tool.
    sign = -1.0 if tool_is_geom1 else 1.0
    force_world = sign * (frame.T @ wrench[:3])
    torque_contact_world = sign * (frame.T @ wrench[3:])
    contact_from_tcp = contact_position - tcp_position
    torque_tcp_world = torque_contact_world + np.cross(
        contact_from_tcp,
        force_world,
    )
    return np.concatenate((force_world, torque_tcp_world))


@dataclass(frozen=True)
class WristZeroingResult:
    """Run-specific no-contact force/torque zeroing result."""

    tare_local: np.ndarray
    raw_samples_local: np.ndarray
    initial_position: np.ndarray
    terminal_position: np.ndarray

    def metadata(self) -> dict[str, Any]:
        averaging_steps = int(round(WRIST_ZEROING_AVERAGING_S / PHYSICS_DT_S))
        tail = self.raw_samples_local[-averaging_steps:]
        return {
            "duration_s": WRIST_ZEROING_DURATION_S,
            "averaging_s": WRIST_ZEROING_AVERAGING_S,
            "sample_count": int(self.raw_samples_local.shape[0]),
            "tare_local": self.tare_local.tolist(),
            "tail_std_local": np.std(tail, axis=0).tolist(),
            "position_shift_m": float(
                np.linalg.norm(self.terminal_position - self.initial_position)
            ),
        }


def zero_wrist_sensor(environment: Any) -> WristZeroingResult:
    """Hold in free space and estimate a local-frame six-axis tare."""

    base = environment.unwrapped
    initial = base.rollout_snapshot()
    target_position = initial.eef_pos.astype(np.float64)
    target_quaternion = initial.eef_quat_wxyz.astype(np.float64)
    total_steps = int(round(WRIST_ZEROING_DURATION_S / PHYSICS_DT_S))
    averaging_steps = int(round(WRIST_ZEROING_AVERAGING_S / PHYSICS_DT_S))
    if total_steps % POLICY_SUBSTEPS or averaging_steps > total_steps:
        raise RuntimeError("wrist-zeroing timing is not controller aligned")
    samples: list[np.ndarray] = []
    for _block_start in range(0, total_steps, POLICY_SUBSTEPS):
        def reference(_substep_index: int) -> tuple[np.ndarray, np.ndarray]:
            samples.append(base._raw_wrist_wrench())
            return target_position, target_quaternion

        _, _, _, truncated, info = base._advance_single_arm_target(
            target_position,
            target_quaternion,
            step_start=time.time(),
            high_rate_reference=reference,
        )
        if truncated:
            reason = str(
                info.get("invalid_physics_reason") or "environment_truncated"
            )
            raise RuntimeError(f"wrist zeroing was truncated: {reason}")

    raw_samples = np.asarray(samples, dtype=np.float64)
    if raw_samples.shape != (total_steps, 6):
        raise RuntimeError("wrist zeroing did not collect the expected samples")
    tare = np.mean(raw_samples[-averaging_steps:], axis=0)
    terminal = base.rollout_snapshot()
    return WristZeroingResult(
        tare_local=tare,
        raw_samples_local=raw_samples,
        initial_position=target_position,
        terminal_position=terminal.eef_pos.astype(np.float64),
    )


class HighRateRecorder:
    """Measure a causal wrist estimate and contact truth at 500 Hz."""

    def __init__(self, environment: Any, *, wrist_tare: np.ndarray) -> None:
        self.environment = environment
        self.base = environment.unwrapped
        self.sensor_site_id = int(self.base._model.site("attachment_site").id)
        self.sensor_filter = FirstOrderLowPass(cutoff_hz=WRENCH_CUTOFF_HZ)
        self.sensor_filter.reset()
        self.external_filter = FirstOrderLowPass(cutoff_hz=WRENCH_CUTOFF_HZ)
        self.external_filter.reset()
        self.tare = np.asarray(wrist_tare, dtype=np.float64).copy()
        if self.tare.shape != (6,) or not np.isfinite(self.tare).all():
            raise ValueError("wrist_tare must be a finite array with shape (6,)")
        snapshot = self.base.rollout_snapshot()
        self.trace = HighRateTrace(
            initial_position=snapshot.eef_pos.astype(np.float64),
            initial_quaternion_wxyz=snapshot.eef_quat_wxyz.astype(np.float64),
            initial_measured_twist=self._measured_twist(),
            target_position=[],
            target_quaternion_wxyz=[],
            actual_position=[],
            actual_quaternion_wxyz=[],
            measured_twist=[],
            sensor_wrench_raw=[],
            sensor_wrench_corrected=[],
            sensor_wrench_world_tcp_raw=[],
            sensor_wrench_world_tcp_filtered=[],
            external_wrench_raw=[],
            external_wrench=[],
            contact_truth_wrench_raw=[],
            contact_truth_wrench=[],
            contact_pre=[],
            contact_post=[],
            phase=[],
        )

    def _measured_twist(self) -> np.ndarray:
        dof_ids = self.base._panda_dof_ids["single"]
        jacobian = self.base._site_jacobian(self.base.pinch_site_id, dof_ids)
        return jacobian @ self.base._data.qvel[dof_ids]

    def _contact(self) -> bool:
        peg_body_id = int(self.base._peg_body_id)
        socket_body_id = int(self.base._socket_body_id)
        for index in range(int(self.base._data.ncon)):
            contact = self.base._data.contact[index]
            body1 = int(self.base._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.base._model.geom_bodyid[int(contact.geom2)])
            if {body1, body2} == {peg_body_id, socket_body_id}:
                return True
        return False

    def _environment_contact_wrench_world_tcp(self) -> np.ndarray:
        """Sum peg--socket constraint wrenches without contact-mode gating."""

        peg_body_id = int(self.base._peg_body_id)
        socket_body_id = int(self.base._socket_body_id)
        tcp_position = self.base._data.site_xpos[self.base.pinch_site_id]
        result = np.zeros((6,), dtype=np.float64)
        contact_wrench = np.zeros((6,), dtype=np.float64)
        for index in range(int(self.base._data.ncon)):
            contact = self.base._data.contact[index]
            body1 = int(self.base._model.geom_bodyid[int(contact.geom1)])
            body2 = int(self.base._model.geom_bodyid[int(contact.geom2)])
            if {body1, body2} != {peg_body_id, socket_body_id}:
                continue
            mujoco.mj_contactForce(
                self.base._model,
                self.base._data,
                index,
                contact_wrench,
            )
            result += contact_wrench_to_tcp_world(
                contact_wrench=contact_wrench,
                contact_frame_world=np.asarray(contact.frame).reshape(3, 3),
                contact_position_world=np.asarray(contact.pos),
                tcp_position_world=tcp_position,
                tool_is_geom1=body1 == peg_body_id,
            )
        return result

    def sample_external_wrench(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        raw = self.base._raw_wrist_wrench()
        corrected = raw - self.tare
        wrist_world_tcp_raw = transform_wrench_to_tcp_world(
            sensor_wrench=corrected,
            sensor_rotation_world=self.base._data.site_xmat[
                self.sensor_site_id
            ].reshape(3, 3),
            sensor_position_world=self.base._data.site_xpos[self.sensor_site_id],
            tcp_position_world=self.base._data.site_xpos[self.base.pinch_site_id],
            sign=WRENCH_SENSOR_TO_ENVIRONMENT_SIGN,
        )
        wrist_external = self.sensor_filter.step(
            wrist_world_tcp_raw,
            dt=PHYSICS_DT_S,
        )
        contact_truth_raw = self._environment_contact_wrench_world_tcp()
        contact_truth = self.external_filter.step(
            contact_truth_raw,
            dt=PHYSICS_DT_S,
        )
        return (
            raw,
            corrected,
            wrist_world_tcp_raw,
            wrist_external,
            contact_truth_raw,
            contact_truth,
        )

    def before_step(
        self,
        *,
        target_position: np.ndarray,
        target_quaternion_wxyz: np.ndarray,
        phase: int,
    ) -> np.ndarray:
        (
            raw,
            corrected,
            wrist_world_tcp_raw,
            external,
            contact_truth_raw,
            contact_truth,
        ) = (
            self.sample_external_wrench()
        )
        self.record_before_step(
            raw=raw,
            corrected=corrected,
            wrist_world_tcp_raw=wrist_world_tcp_raw,
            external=external,
            contact_truth_raw=contact_truth_raw,
            contact_truth=contact_truth,
            target_position=target_position,
            target_quaternion_wxyz=target_quaternion_wxyz,
            phase=phase,
        )
        return external

    def record_before_step(
        self,
        *,
        raw: np.ndarray,
        corrected: np.ndarray,
        wrist_world_tcp_raw: np.ndarray,
        external: np.ndarray,
        contact_truth_raw: np.ndarray,
        contact_truth: np.ndarray,
        target_position: np.ndarray,
        target_quaternion_wxyz: np.ndarray,
        phase: int,
    ) -> None:
        self.trace.target_position.append(np.asarray(target_position).copy())
        self.trace.target_quaternion_wxyz.append(
            np.asarray(target_quaternion_wxyz).copy()
        )
        self.trace.sensor_wrench_raw.append(raw)
        self.trace.sensor_wrench_corrected.append(corrected)
        self.trace.sensor_wrench_world_tcp_raw.append(wrist_world_tcp_raw)
        self.trace.sensor_wrench_world_tcp_filtered.append(external)
        self.trace.external_wrench_raw.append(wrist_world_tcp_raw)
        self.trace.external_wrench.append(external)
        self.trace.contact_truth_wrench_raw.append(contact_truth_raw)
        self.trace.contact_truth_wrench.append(contact_truth)
        self.trace.contact_pre.append(self._contact())
        self.trace.phase.append(int(phase))

    def after_step(self) -> None:
        snapshot = self.base.rollout_snapshot()
        self.trace.actual_position.append(snapshot.eef_pos.astype(np.float64))
        self.trace.actual_quaternion_wxyz.append(
            snapshot.eef_quat_wxyz.astype(np.float64)
        )
        self.trace.measured_twist.append(self._measured_twist())
        self.trace.contact_post.append(self._contact())


def run_cartesian_trajectory(
    environment: Any,
    *,
    wrist_tare: np.ndarray,
    target_position: np.ndarray,
    target_quaternion_wxyz: np.ndarray,
    phase: np.ndarray,
    video_path: Path | None = None,
) -> HighRateTrace:
    """Run a frozen 500 Hz Cartesian reference through the existing servo."""

    positions = np.asarray(target_position, dtype=np.float64)
    quaternions = np.asarray(target_quaternion_wxyz, dtype=np.float64)
    phases = np.asarray(phase, dtype=np.int8)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("target_position must have shape (T, 3)")
    if quaternions.shape != (positions.shape[0], 4):
        raise ValueError("target_quaternion_wxyz must have shape (T, 4)")
    if phases.shape != (positions.shape[0],):
        raise ValueError("phase must have shape (T,)")
    if positions.shape[0] % POLICY_SUBSTEPS:
        raise ValueError("trajectory length must be divisible by policy substeps")

    recorder = HighRateRecorder(environment, wrist_tare=wrist_tare)
    base = environment.unwrapped
    video = None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video = Mp4VideoWriter.create_h264(fps=int(round(1.0 / CONTROL_DT_S)))
        video.start(video_path)
        video.write_frame(np.asarray(environment.render()[0]))

    try:
        for block_start in range(0, positions.shape[0], POLICY_SUBSTEPS):
            def reference(substep_index: int) -> tuple[np.ndarray, np.ndarray]:
                index = block_start + substep_index
                recorder.before_step(
                    target_position=positions[index],
                    target_quaternion_wxyz=quaternions[index],
                    phase=int(phases[index]),
                )
                return positions[index], quaternions[index]

            def observer(_substep_index: int) -> None:
                recorder.after_step()

            _, _, _, truncated, info = base._advance_single_arm_target(
                positions[block_start],
                quaternions[block_start],
                step_start=time.time(),
                high_rate_reference=reference,
                high_rate_observer=observer,
            )
            if video is not None:
                video.write_frame(np.asarray(environment.render()[0]))
            if truncated:
                recorder.trace.invalid_physics = bool(info.get("invalid_physics", False))
                recorder.trace.invalid_reason = str(
                    info.get("invalid_physics_reason") or "environment_truncated"
                )
                break
    finally:
        if video is not None:
            video.stop()
    return recorder.trace


def run_contact_calibration(*, output_root: Path, render: bool = True) -> dict[str, Any]:
    """Estimate contact stiffness/authority before freezing the demonstration."""

    environment = create_poc_environment(render=render)
    try:
        environment.reset(seed=SEED)
        wrist_zeroing = zero_wrist_sensor(environment)
        base = environment.unwrapped
        snapshot = base.rollout_snapshot()
        start_position = snapshot.eef_pos.astype(np.float64)
        start_quaternion = snapshot.eef_quat_wxyz.astype(np.float64)

        settle_steps = int(round(0.4 / PHYSICS_DT_S))
        ramp_steps = int(round(7.0 / PHYSICS_DT_S))
        hold_steps = int(round(1.0 / PHYSICS_DT_S))
        maximum_steps = settle_steps + ramp_steps + hold_steps
        descent_speed_m_s = 0.01
        maximum_descent_m = 0.065
        recorder = HighRateRecorder(
            environment,
            wrist_tare=wrist_zeroing.tare_local,
        )
        state: dict[str, Any] = {
            "frozen_position": None,
            "threshold_index": None,
            "hold_count": 0,
        }
        video = None
        if render:
            output_root.mkdir(parents=True, exist_ok=True)
            video = Mp4VideoWriter.create_h264(
                fps=int(round(1.0 / CONTROL_DT_S))
            )
            video.start(output_root / "calibration.mp4")
            video.write_frame(np.asarray(environment.render()[0]))

        try:
            for block_start in range(0, maximum_steps, POLICY_SUBSTEPS):
                def reference(substep_index: int) -> tuple[np.ndarray, np.ndarray]:
                    index = block_start + substep_index
                    frozen = state["frozen_position"]
                    if index < settle_steps:
                        target = start_position.copy()
                        phase = PHASE_SETTLE
                    elif frozen is None:
                        elapsed = (index - settle_steps + 1) * PHYSICS_DT_S
                        target = start_position.copy()
                        target[2] -= min(
                            descent_speed_m_s * elapsed,
                            maximum_descent_m,
                        )
                        phase = PHASE_APPROACH
                    else:
                        target = np.asarray(frozen).copy()
                        phase = PHASE_HOLD

                    external = recorder.before_step(
                        target_position=target,
                        target_quaternion_wxyz=start_quaternion,
                        phase=phase,
                    )
                    if (
                        phase == PHASE_APPROACH
                        and float(external[2]) >= TARGET_CONTACT_FORCE_N
                    ):
                        state["frozen_position"] = target.copy()
                        state["threshold_index"] = len(recorder.trace.phase) - 1
                        state["hold_count"] = 0
                    elif state["frozen_position"] is not None:
                        state["hold_count"] = int(state["hold_count"]) + 1
                    return target, start_quaternion

                def observer(_substep_index: int) -> None:
                    recorder.after_step()

                _, _, _, truncated, info = base._advance_single_arm_target(
                    start_position,
                    start_quaternion,
                    step_start=time.time(),
                    high_rate_reference=reference,
                    high_rate_observer=observer,
                )
                if video is not None:
                    video.write_frame(np.asarray(environment.render()[0]))
                if truncated:
                    recorder.trace.invalid_physics = bool(
                        info.get("invalid_physics", False)
                    )
                    recorder.trace.invalid_reason = str(
                        info.get("invalid_physics_reason")
                        or "environment_truncated"
                    )
                    break
                if int(state["hold_count"]) >= hold_steps:
                    break
        finally:
            if video is not None:
                video.stop()

        trace = recorder.trace
        arrays = trace.arrays()
        force_z = arrays["external_wrench"][:, 2]
        truth_force_z = arrays["contact_truth_wrench"][:, 2]
        if state["threshold_index"] is None or state["frozen_position"] is None:
            raise RuntimeError(
                "Calibration never reached the preregistered 5 N normal force"
            )
        threshold_index = int(state["threshold_index"])
        safe_end = force_z.shape[0]
        frozen_position = np.asarray(state["frozen_position"]).copy()

        contact_indices = np.flatnonzero(arrays["contact_pre"])
        if contact_indices.size == 0:
            raise RuntimeError("Calibration force rose without peg--socket contact")
        onset = int(contact_indices[0])
        fit_slice = slice(onset, threshold_index + 1)
        target_penetration = np.maximum(
            arrays["target_position"][onset, 2]
            - arrays["target_position"][fit_slice, 2],
            0.0,
        )
        actual_penetration = np.maximum(
            arrays["actual_position"][onset, 2]
            - arrays["actual_position"][1:][fit_slice, 2],
            0.0,
        )
        downward_velocity = -arrays["actual_twist_measured"][1:][fit_slice, 2]
        fitted_force = arrays["external_wrench"][fit_slice, 2]

        target_design = np.column_stack((target_penetration, np.ones_like(target_penetration)))
        target_slope, target_intercept = np.linalg.lstsq(
            target_design,
            fitted_force,
            rcond=None,
        )[0]
        contact_design = np.column_stack(
            (actual_penetration, downward_velocity, np.ones_like(actual_penetration))
        )
        stiffness, contact_damping, contact_intercept = np.linalg.lstsq(
            contact_design,
            fitted_force,
            rcond=None,
        )[0]
        if float(target_slope) <= 0.0:
            raise RuntimeError("Calibration estimated non-positive force authority")

        tail_count = min(int(round(0.3 / PHYSICS_DT_S)), safe_end - threshold_index)
        tail = force_z[max(threshold_index, safe_end - tail_count):safe_end]
        steady_force = float(np.mean(tail)) if tail.size else float(force_z[threshold_index])
        correction = np.clip(
            (TARGET_CONTACT_FORCE_N - steady_force) / float(target_slope),
            -0.003,
            0.003,
        )
        calibrated_delta_z = float(
            frozen_position[2] - start_position[2] - correction
        )

        result = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "stage": "calibration",
            "seed": SEED,
            "physics_dt_s": PHYSICS_DT_S,
            "control_dt_s": CONTROL_DT_S,
            "target_contact_force_n": TARGET_CONTACT_FORCE_N,
            "wrench_cutoff_hz": WRENCH_CUTOFF_HZ,
            "wrench_sign": WRENCH_SENSOR_TO_ENVIRONMENT_SIGN,
            "wrist_zeroing": wrist_zeroing.metadata(),
            "contact_onset_step": onset,
            "threshold_step": threshold_index,
            "target_force_authority_n_per_m": float(target_slope),
            "target_force_intercept_n": float(target_intercept),
            "contact_stiffness_n_per_m": float(stiffness),
            "contact_damping_n_s_per_m": float(contact_damping),
            "contact_force_intercept_n": float(contact_intercept),
            "observed_steady_force_n": steady_force,
            "observed_truth_steady_force_n": float(np.mean(
                truth_force_z[max(threshold_index, safe_end - tail_count):safe_end]
            )),
            "calibrated_contact_delta_z_m": calibrated_delta_z,
            "maximum_force_n": float(np.max(force_z[:safe_end])),
            "maximum_truth_force_n": float(np.max(truth_force_z[:safe_end])),
            "wrist_truth_normal_force_rmse_n": float(
                np.sqrt(np.mean((force_z - truth_force_z) ** 2))
            ),
            "sign_check_pass": bool(np.mean(fitted_force[-min(50, fitted_force.size):]) > 0.0),
            "invalid_physics": trace.invalid_physics,
            "invalid_reason": trace.invalid_reason,
        }
        output_root.mkdir(parents=True, exist_ok=True)
        write_zarr(
            output_root / "calibration.zarr",
            {
                **arrays,
                "zeroing_sensor_wrench_raw": wrist_zeroing.raw_samples_local,
            },
            metadata=result,
        )
        write_json(output_root / "calibration.json", result)
        return result
    finally:
        environment.close()


def _raised_cosine(start: float, end: float, steps: int) -> np.ndarray:
    if steps <= 0:
        raise ValueError("steps must be positive")
    phase = np.arange(1, steps + 1, dtype=np.float64) / float(steps)
    blend = 0.5 * (1.0 - np.cos(np.pi * phase))
    return start + (end - start) * blend


def build_demonstration_trajectory(
    *,
    start_position: np.ndarray,
    start_quaternion_wxyz: np.ndarray,
    contact_delta_z_m: float,
) -> dict[str, np.ndarray | dict[str, int]]:
    """Build the single frozen free-motion/contact demonstration."""

    start = np.asarray(start_position, dtype=np.float64)
    quaternion = np.asarray(start_quaternion_wxyz, dtype=np.float64)
    if start.shape != (3,) or quaternion.shape != (4,):
        raise ValueError("start pose has invalid shape")
    if not np.isfinite(contact_delta_z_m) or float(contact_delta_z_m) >= 0.0:
        raise ValueError("contact_delta_z_m must be finite and negative")

    settle_steps = int(round(0.4 / PHYSICS_DT_S))
    free_leg_steps = int(round(1.5 / PHYSICS_DT_S))
    free_settle_steps = int(round(0.2 / PHYSICS_DT_S))
    approach_steps = int(
        np.ceil(abs(float(contact_delta_z_m)) / 0.01 / CONTROL_DT_S)
        * POLICY_SUBSTEPS
    )
    hold_steps = int(round(1.0 / PHYSICS_DT_S))
    release_steps = int(
        np.ceil(abs(float(contact_delta_z_m)) / 0.02 / CONTROL_DT_S)
        * POLICY_SUBSTEPS
    )

    positions: list[np.ndarray] = []
    phases: list[int] = []

    def append(position: np.ndarray, phase: int) -> None:
        positions.append(np.asarray(position, dtype=np.float64).copy())
        phases.append(int(phase))

    for _ in range(settle_steps):
        append(start, PHASE_SETTLE)

    x_out = _raised_cosine(start[0], start[0] + 0.015, free_leg_steps)
    for value in x_out:
        target = start.copy()
        target[0] = value
        append(target, PHASE_FREE)
    x_back = _raised_cosine(start[0] + 0.015, start[0], free_leg_steps)
    for value in x_back:
        target = start.copy()
        target[0] = value
        append(target, PHASE_FREE)

    for _ in range(free_settle_steps):
        append(start, PHASE_FREE_SETTLE)

    approach_z = np.linspace(
        start[2],
        start[2] + float(contact_delta_z_m),
        approach_steps + 1,
    )[1:]
    for value in approach_z:
        target = start.copy()
        target[2] = value
        append(target, PHASE_APPROACH)

    contact_target = start.copy()
    contact_target[2] += float(contact_delta_z_m)
    for _ in range(hold_steps):
        append(contact_target, PHASE_HOLD)

    release_z = _raised_cosine(contact_target[2], start[2], release_steps)
    for value in release_z:
        target = start.copy()
        target[2] = value
        append(target, PHASE_RELEASE)

    position_array = np.asarray(positions, dtype=np.float64)
    phase_array = np.asarray(phases, dtype=np.int8)
    quaternion_array = np.repeat(
        quaternion[None, :],
        position_array.shape[0],
        axis=0,
    )
    if position_array.shape[0] % POLICY_SUBSTEPS:
        raise RuntimeError("demonstration trajectory is not 50 Hz aligned")
    boundaries = {
        "settle_end": settle_steps,
        "free_end": settle_steps + 2 * free_leg_steps + free_settle_steps,
        "approach_end": (
            settle_steps + 2 * free_leg_steps + free_settle_steps + approach_steps
        ),
        "hold_end": (
            settle_steps
            + 2 * free_leg_steps
            + free_settle_steps
            + approach_steps
            + hold_steps
        ),
        "trajectory_end": position_array.shape[0],
    }
    return {
        "target_position": position_array,
        "target_quaternion_wxyz": quaternion_array,
        "phase": phase_array,
        "boundaries": boundaries,
    }


def _orientation_error_degrees(
    reference_wxyz: np.ndarray,
    actual_wxyz: np.ndarray,
) -> np.ndarray:
    reference = np.asarray(reference_wxyz, dtype=np.float64)
    actual = np.asarray(actual_wxyz, dtype=np.float64)
    if reference.shape != actual.shape or reference.shape[-1] != 4:
        raise ValueError("quaternion arrays must have matching (..., 4) shape")
    errors = np.empty((reference.shape[0],), dtype=np.float64)
    for index in range(reference.shape[0]):
        ref = Rotation.from_quat(reference[index], scalar_first=True)
        act = Rotation.from_quat(actual[index], scalar_first=True)
        errors[index] = np.rad2deg(np.linalg.norm((act * ref.inv()).as_rotvec()))
    return errors


def construct_guidance_labels(
    demonstration: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Construct 500 Hz oracle and 50 Hz policy labels, then verify identity."""

    position = demonstration["actual_position"]
    quaternion = demonstration["actual_quaternion_wxyz"]
    twist = demonstration["actual_twist_fd"]
    external = demonstration["external_wrench"]
    steps = external.shape[0]
    if position.shape[0] != steps + 1 or twist.shape[0] != steps + 1:
        raise ValueError("demonstration transition alignment is invalid")

    guidance_500 = np.stack(
        [
            inverse_guidance_wrench(
                current_twist=twist[index],
                next_twist=twist[index + 1],
                external_wrench=external[index],
                mass=MASS,
                damping=DAMPING,
                dt=PHYSICS_DT_S,
            )
            for index in range(steps)
        ],
        axis=0,
    )

    controller = VirtualAdmittanceController(
        VirtualAdmittanceConfig(
            mass=MASS,
            damping=DAMPING,
            max_abs_twist=np.full((6,), 1.0e6),
        )
    )
    controller.reset(
        position=position[0],
        quaternion_wxyz=quaternion[0],
        twist=twist[0],
    )
    reconstructed_position = [position[0].copy()]
    reconstructed_quaternion = [quaternion[0].copy()]
    reconstructed_twist = [twist[0].copy()]
    for index in range(steps):
        result = controller.step(
            guidance_wrench=guidance_500[index],
            external_wrench=external[index],
            dt=PHYSICS_DT_S,
        )
        reconstructed_position.append(result.state.position)
        reconstructed_quaternion.append(result.state.quaternion_wxyz)
        reconstructed_twist.append(result.state.twist)

    reconstructed_position_array = np.asarray(reconstructed_position)
    reconstructed_quaternion_array = np.asarray(reconstructed_quaternion)
    reconstructed_twist_array = np.asarray(reconstructed_twist)

    position_error = np.linalg.norm(
        reconstructed_position_array - position,
        axis=1,
    )
    orientation_error = _orientation_error_degrees(
        quaternion,
        reconstructed_quaternion_array,
    )
    twist_error = np.max(np.abs(reconstructed_twist_array - twist), axis=1)

    policy_position = position[::POLICY_SUBSTEPS]
    policy_quaternion = quaternion[::POLICY_SUBSTEPS]
    if policy_position.shape[0] != steps // POLICY_SUBSTEPS + 1:
        raise RuntimeError("policy pose downsampling lost the terminal pose")
    policy_twist = pose_finite_difference_twist(
        policy_position,
        policy_quaternion,
        dt=CONTROL_DT_S,
    )
    policy_external = external.reshape(-1, POLICY_SUBSTEPS, 6).mean(axis=1)
    coarse_inverse_guidance_50 = np.stack(
        [
            inverse_guidance_wrench(
                current_twist=policy_twist[index],
                next_twist=policy_twist[index + 1],
                external_wrench=policy_external[index],
                mass=MASS,
                damping=DAMPING,
                dt=CONTROL_DT_S,
            )
            for index in range(policy_external.shape[0])
        ],
        axis=0,
    )
    # The online executor holds each policy action over ten 2 ms virtual-dynamics
    # updates. Average the aligned high-rate inverse labels over that same interval
    # instead of inverting one mismatched 20 ms Euler step.
    guidance_50 = guidance_500.reshape(-1, POLICY_SUBSTEPS, 6).mean(axis=1)

    metrics = {
        "forward_twist_max_abs_error": float(np.max(twist_error)),
        "forward_position_rmse_m": float(np.sqrt(np.mean(position_error**2))),
        "forward_position_max_error_m": float(np.max(position_error)),
        "forward_orientation_rmse_deg": float(
            np.sqrt(np.mean(orientation_error**2))
        ),
    }
    labels = {
        "guidance_wrench_500hz": guidance_500,
        "guidance_wrench_50hz": guidance_50,
        "guidance_wrench_50hz_coarse_inverse_diagnostic": (
            coarse_inverse_guidance_50
        ),
        "motion_pose_500hz": np.concatenate(
            (position[1:], quaternion[1:]),
            axis=1,
        ),
        "motion_pose_50hz": np.concatenate(
            (
                position[POLICY_SUBSTEPS::POLICY_SUBSTEPS],
                quaternion[POLICY_SUBSTEPS::POLICY_SUBSTEPS],
            ),
            axis=1,
        ),
        "policy_twist": policy_twist,
        "policy_external_wrench": policy_external,
        "policy_timestamp": (
            np.arange(guidance_50.shape[0], dtype=np.float64) * CONTROL_DT_S
        ),
        "forward_position": reconstructed_position_array,
        "forward_quaternion_wxyz": reconstructed_quaternion_array,
        "forward_twist": reconstructed_twist_array,
        "forward_position_error_m": position_error,
        "forward_orientation_error_deg": orientation_error,
        "forward_twist_max_abs_error": twist_error,
    }
    return labels, metrics


def run_demonstration(
    *,
    repository_root: Path,
    output_root: Path,
    calibration_path: Path,
    render: bool = True,
) -> dict[str, Any]:
    """Capture one frozen demonstration and construct guidance labels."""

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    contact_delta = float(calibration["calibrated_contact_delta_z_m"])
    first = create_poc_environment(render=render)
    second = create_poc_environment(render=False)
    try:
        first.reset(seed=SEED)
        second.reset(seed=SEED)
        first_zeroing = zero_wrist_sensor(first)
        second_zeroing = zero_wrist_sensor(second)
        initial = first.unwrapped.rollout_snapshot()
        trajectory = build_demonstration_trajectory(
            start_position=initial.eef_pos.astype(np.float64),
            start_quaternion_wxyz=initial.eef_quat_wxyz.astype(np.float64),
            contact_delta_z_m=contact_delta,
        )
        target_position = np.asarray(trajectory["target_position"])
        target_quaternion = np.asarray(trajectory["target_quaternion_wxyz"])
        phase = np.asarray(trajectory["phase"])
        demonstration_trace = run_cartesian_trajectory(
            first,
            wrist_tare=first_zeroing.tare_local,
            target_position=target_position,
            target_quaternion_wxyz=target_quaternion,
            phase=phase,
            video_path=(output_root / "demonstration.mp4") if render else None,
        )
        deterministic_trace = run_cartesian_trajectory(
            second,
            wrist_tare=second_zeroing.tare_local,
            target_position=target_position,
            target_quaternion_wxyz=target_quaternion,
            phase=phase,
        )
        demonstration = demonstration_trace.arrays()
        deterministic = deterministic_trace.arrays()
        if demonstration["actual_position"].shape != deterministic["actual_position"].shape:
            raise RuntimeError("deterministic runs produced different trajectory lengths")

        deterministic_position_error = np.linalg.norm(
            demonstration["actual_position"] - deterministic["actual_position"],
            axis=1,
        )
        deterministic_force_error = (
            demonstration["external_wrench"][:, 2]
            - deterministic["external_wrench"][:, 2]
        )
        deterministic_truth_force_error = (
            demonstration["contact_truth_wrench"][:, 2]
            - deterministic["contact_truth_wrench"][:, 2]
        )
        deterministic_position_rmse = float(
            np.sqrt(np.mean(deterministic_position_error**2))
        )
        deterministic_force_rmse = float(
            np.sqrt(np.mean(deterministic_force_error**2))
        )
        deterministic_truth_force_rmse = float(
            np.sqrt(np.mean(deterministic_truth_force_error**2))
        )
        deterministic_pass = bool(
            deterministic_position_rmse <= 1.0e-4
            and deterministic_force_rmse <= 0.1
        )

        labels, identity = construct_guidance_labels(demonstration)
        identity_pass = bool(
            identity["forward_twist_max_abs_error"] <= 1.0e-7
            and identity["forward_position_rmse_m"] <= 1.0e-4
        )
        hold_mask = demonstration["phase"] == PHASE_HOLD
        contact_mask = demonstration["contact_pre"]
        normal_force = demonstration["contact_truth_wrench"][:, 2]
        measured_normal_force = demonstration["external_wrench"][:, 2]
        free_mask = demonstration["phase"] <= PHASE_FREE_SETTLE
        wrist_truth_error = (
            demonstration["external_wrench"]
            - demonstration["contact_truth_wrench"]
        )
        metadata = default_metadata(repository_root)
        metadata.update(
            {
                "stage": "demonstration",
                "calibration": calibration,
                "trajectory_boundaries": trajectory["boundaries"],
                "trajectory_steps_500hz": int(normal_force.shape[0]),
                "trajectory_steps_50hz": int(labels["guidance_wrench_50hz"].shape[0]),
                "policy_chunk_horizon": 25,
                "policy_execute_horizon": 5,
                "wrist_zeroing": first_zeroing.metadata(),
                "deterministic_repeat_wrist_zeroing": second_zeroing.metadata(),
                "deterministic_position_rmse_m": deterministic_position_rmse,
                "deterministic_normal_force_rmse_n": deterministic_force_rmse,
                "deterministic_truth_normal_force_rmse_n": (
                    deterministic_truth_force_rmse
                ),
                "deterministic_pass": deterministic_pass,
                "identity": identity,
                "identity_pass": identity_pass,
                "demonstration_peak_normal_force_n": float(np.max(normal_force)),
                "demonstration_measured_peak_normal_force_n": float(
                    np.max(measured_normal_force)
                ),
                "demonstration_hold_mean_normal_force_n": float(
                    np.mean(normal_force[hold_mask])
                ),
                "demonstration_measured_hold_mean_normal_force_n": float(
                    np.mean(measured_normal_force[hold_mask])
                ),
                "free_wrist_wrench_rms": np.sqrt(
                    np.mean(demonstration["external_wrench"][free_mask] ** 2, axis=0)
                ).tolist(),
                "free_wrist_wrench_mean": np.mean(
                    demonstration["external_wrench"][free_mask], axis=0
                ).tolist(),
                "wrist_truth_normal_force_rmse_n": float(
                    np.sqrt(np.mean(wrist_truth_error[:, 2] ** 2))
                ),
                "demonstration_contact_fraction": float(np.mean(contact_mask)),
                "invalid_physics": demonstration_trace.invalid_physics,
                "invalid_reason": demonstration_trace.invalid_reason,
            }
        )
        if not deterministic_pass:
            metadata["verdict"] = "INCONCLUSIVE"
        elif not identity_pass:
            metadata["verdict"] = "FAIL_EXECUTION"
        else:
            metadata["verdict"] = "READY_FOR_REPLAY"

        output_root.mkdir(parents=True, exist_ok=True)
        write_zarr(
            output_root / "demonstration.zarr",
            {**demonstration, **labels},
            metadata=metadata,
        )
        write_zarr(
            output_root / "deterministic_repeat.zarr",
            deterministic,
            metadata={
                **default_metadata(repository_root),
                "stage": "deterministic_repeat",
            },
        )
        write_json(output_root / "demonstration.json", metadata)
        return metadata
    finally:
        first.close()
        second.close()


class RecordedChunkPolicy:
    """Perfect sequential action-chunk policy with receding-horizon execution."""

    def __init__(
        self,
        actions: np.ndarray,
        *,
        prediction_horizon: int = 25,
        execute_horizon: int = 5,
    ) -> None:
        value = np.asarray(actions, dtype=np.float64)
        if value.ndim != 2 or value.shape[1] <= 0 or not np.isfinite(value).all():
            raise ValueError("actions must be a finite non-empty (T, D) array")
        if prediction_horizon <= 0 or execute_horizon <= 0:
            raise ValueError("policy horizons must be positive")
        if execute_horizon > prediction_horizon:
            raise ValueError("execute_horizon cannot exceed prediction_horizon")
        self.actions = value.copy()
        self.prediction_horizon = int(prediction_horizon)
        self.execute_horizon = int(execute_horizon)
        self.query_indices: list[int] = []
        self._active_chunk: np.ndarray | None = None
        self._active_start = -1
        self._next_index = 0

    def action(self, index: int) -> np.ndarray:
        if index != self._next_index:
            raise ValueError(
                f"recorded policy requires sequential index {self._next_index}, got {index}"
            )
        if index >= self.actions.shape[0]:
            raise IndexError("recorded policy action index is out of range")
        if self._active_chunk is None or index - self._active_start >= self.execute_horizon:
            self._active_start = index
            self.query_indices.append(index)
            stop = min(index + self.prediction_horizon, self.actions.shape[0])
            chunk = self.actions[index:stop]
            if chunk.shape[0] < self.prediction_horizon:
                padding = np.repeat(
                    chunk[-1][None, :],
                    self.prediction_horizon - chunk.shape[0],
                    axis=0,
                )
                chunk = np.concatenate((chunk, padding), axis=0)
            self._active_chunk = chunk
        result = self._active_chunk[index - self._active_start].copy()
        self._next_index += 1
        return result


RecordedGuidancePolicy = RecordedChunkPolicy


def run_motion_replay(
    *,
    demonstration: dict[str, np.ndarray],
    metadata: dict[str, Any],
    mode: str,
    max_steps: int,
    video_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Replay future executed TCP poses through the same pose-only servo."""

    if mode not in {"motion_oracle_500hz", "motion_policy_50hz"}:
        raise ValueError(
            "mode must be 'motion_oracle_500hz' or 'motion_policy_50hz'"
        )
    total_steps = demonstration["external_wrench"].shape[0]
    if max_steps <= 0 or max_steps > total_steps or max_steps % POLICY_SUBSTEPS:
        raise ValueError("max_steps must be positive, bounded, and 50 Hz aligned")

    environment = create_poc_environment(render=video_path is not None)
    policy = (
        RecordedChunkPolicy(
            demonstration["motion_pose_50hz"],
            prediction_horizon=int(metadata["policy_chunk_horizon"]),
            execute_horizon=int(metadata["policy_execute_horizon"]),
        )
        if mode == "motion_policy_50hz"
        else None
    )
    try:
        environment.reset(seed=SEED)
        wrist_zeroing = zero_wrist_sensor(environment)
        base = environment.unwrapped
        recorder = HighRateRecorder(
            environment,
            wrist_tare=wrist_zeroing.tare_local,
        )
        tracking_error: list[float] = []
        safety_stop = False
        safety_reason = ""
        video = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video = Mp4VideoWriter.create_h264(
                fps=int(round(1.0 / CONTROL_DT_S))
            )
            video.start(video_path)
            video.write_frame(np.asarray(environment.render()[0]))

        try:
            for block_start in range(0, max_steps, POLICY_SUBSTEPS):
                policy_action = (
                    policy.action(block_start // POLICY_SUBSTEPS)
                    if policy is not None
                    else None
                )

                def reference(substep_index: int) -> tuple[np.ndarray, np.ndarray]:
                    nonlocal safety_stop, safety_reason
                    index = block_start + substep_index
                    target = (
                        demonstration["motion_pose_500hz"][index]
                        if policy_action is None
                        else policy_action
                    )
                    target_position = target[:3]
                    target_quaternion = target[3:] / np.linalg.norm(target[3:])
                    external = recorder.before_step(
                        target_position=target_position,
                        target_quaternion_wxyz=target_quaternion,
                        phase=int(demonstration["phase"][index]),
                    )
                    current_position = base._data.site_xpos[base.pinch_site_id]
                    error = float(np.linalg.norm(target_position - current_position))
                    tracking_error.append(error)
                    if float(external[2]) > 15.0:
                        safety_stop = True
                        safety_reason = "normal_force_limit"
                    elif error > 0.02:
                        safety_stop = True
                        safety_reason = "reference_tracking_error_limit"
                    if safety_stop:
                        snapshot = base.rollout_snapshot()
                        return (
                            snapshot.eef_pos.astype(np.float64),
                            snapshot.eef_quat_wxyz.astype(np.float64),
                        )
                    return target_position, target_quaternion

                def observer(_substep_index: int) -> None:
                    recorder.after_step()

                _, _, _, truncated, info = base._advance_single_arm_target(
                    recorder.trace.actual_position[-1]
                    if recorder.trace.actual_position
                    else recorder.trace.initial_position,
                    recorder.trace.actual_quaternion_wxyz[-1]
                    if recorder.trace.actual_quaternion_wxyz
                    else recorder.trace.initial_quaternion_wxyz,
                    step_start=time.time(),
                    high_rate_reference=reference,
                    high_rate_observer=observer,
                )
                if video is not None:
                    video.write_frame(np.asarray(environment.render()[0]))
                if truncated:
                    recorder.trace.invalid_physics = bool(
                        info.get("invalid_physics", False)
                    )
                    recorder.trace.invalid_reason = str(
                        info.get("invalid_physics_reason")
                        or "environment_truncated"
                    )
                    break
                if safety_stop:
                    break
        finally:
            if video is not None:
                video.stop()

        arrays = recorder.trace.arrays()
        arrays["reference_tracking_error_m"] = np.asarray(tracking_error)
        replay_metadata = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "stage": "motion_replay",
            "mode": mode,
            "command_semantics": "future_executed_tcp_pose",
            "pose_only_inner_servo": True,
            "requested_steps": max_steps,
            "completed_steps": int(arrays["phase"].shape[0]),
            "safety_stop": safety_stop,
            "safety_reason": safety_reason,
            "invalid_physics": recorder.trace.invalid_physics,
            "invalid_reason": recorder.trace.invalid_reason,
            "wrist_zeroing": wrist_zeroing.metadata(),
            "policy_query_indices": [] if policy is None else policy.query_indices,
        }
        return arrays, replay_metadata
    finally:
        environment.close()


def run_guidance_replay(
    *,
    demonstration: dict[str, np.ndarray],
    metadata: dict[str, Any],
    mode: str,
    max_steps: int,
    external_feedback_mode: str = "current",
    video_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Replay recorded guidance through continuous 500 Hz virtual dynamics."""

    if mode not in {"oracle_500hz", "policy_50hz"}:
        raise ValueError("mode must be 'oracle_500hz' or 'policy_50hz'")
    if external_feedback_mode not in {"current", "recorded", "zero"}:
        raise ValueError(
            "external_feedback_mode must be 'current', 'recorded', or 'zero'"
        )
    total_steps = demonstration["external_wrench"].shape[0]
    if max_steps <= 0 or max_steps > total_steps or max_steps % POLICY_SUBSTEPS:
        raise ValueError("max_steps must be positive, bounded, and 50 Hz aligned")

    environment = create_poc_environment(render=video_path is not None)
    policy = (
        RecordedGuidancePolicy(
            demonstration["guidance_wrench_50hz"],
            prediction_horizon=int(metadata["policy_chunk_horizon"]),
            execute_horizon=int(metadata["policy_execute_horizon"]),
        )
        if mode == "policy_50hz"
        else None
    )
    try:
        environment.reset(seed=SEED)
        wrist_zeroing = zero_wrist_sensor(environment)
        base = environment.unwrapped
        recorder = HighRateRecorder(
            environment,
            wrist_tare=wrist_zeroing.tare_local,
        )
        controller = VirtualAdmittanceController(
            VirtualAdmittanceConfig(
                mass=MASS,
                damping=DAMPING,
                max_abs_twist=MAX_ABS_TWIST,
            )
        )
        controller.reset(
            position=demonstration["actual_position"][0],
            quaternion_wxyz=demonstration["actual_quaternion_wxyz"][0],
            twist=demonstration["actual_twist_fd"][0],
        )
        diagnostics: dict[str, list[np.ndarray | float | bool]] = {
            "guidance_wrench": [],
            "external_feedback_used": [],
            "virtual_position": [],
            "virtual_quaternion_wxyz": [],
            "virtual_twist": [],
            "virtual_acceleration": [],
            "twist_saturated": [],
            "reference_tracking_error_m": [],
        }
        safety_stop = False
        safety_reason = ""
        video = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video = Mp4VideoWriter.create_h264(
                fps=int(round(1.0 / CONTROL_DT_S))
            )
            video.start(video_path)
            video.write_frame(np.asarray(environment.render()[0]))

        try:
            for block_start in range(0, max_steps, POLICY_SUBSTEPS):
                policy_action = (
                    policy.action(block_start // POLICY_SUBSTEPS)
                    if policy is not None
                    else None
                )

                def reference(substep_index: int) -> tuple[np.ndarray, np.ndarray]:
                    nonlocal safety_stop, safety_reason
                    index = block_start + substep_index
                    (
                        raw,
                        corrected,
                        wrist_world_tcp_raw,
                        external,
                        contact_truth_raw,
                        contact_truth,
                    ) = recorder.sample_external_wrench()
                    if external_feedback_mode == "zero":
                        feedback = np.zeros((6,), dtype=np.float64)
                    elif external_feedback_mode == "recorded":
                        feedback = demonstration["external_wrench"][index]
                    else:
                        feedback = external
                    guidance = (
                        demonstration["guidance_wrench_500hz"][index]
                        if policy_action is None
                        else policy_action
                    )
                    update = controller.step(
                        guidance_wrench=guidance,
                        external_wrench=feedback,
                        dt=PHYSICS_DT_S,
                    )
                    current_position = base._data.site_xpos[base.pinch_site_id]
                    tracking_error = float(
                        np.linalg.norm(update.state.position - current_position)
                    )
                    normal_force = float(external[2])
                    if normal_force > 15.0:
                        safety_stop = True
                        safety_reason = "normal_force_limit"
                    elif tracking_error > 0.02:
                        safety_stop = True
                        safety_reason = "reference_tracking_error_limit"

                    recorder.record_before_step(
                        raw=raw,
                        corrected=corrected,
                        wrist_world_tcp_raw=wrist_world_tcp_raw,
                        external=external,
                        contact_truth_raw=contact_truth_raw,
                        contact_truth=contact_truth,
                        target_position=update.state.position,
                        target_quaternion_wxyz=update.state.quaternion_wxyz,
                        phase=int(demonstration["phase"][index]),
                    )
                    diagnostics["guidance_wrench"].append(guidance.copy())
                    diagnostics["external_feedback_used"].append(feedback.copy())
                    diagnostics["virtual_position"].append(update.state.position)
                    diagnostics["virtual_quaternion_wxyz"].append(
                        update.state.quaternion_wxyz
                    )
                    diagnostics["virtual_twist"].append(update.state.twist)
                    diagnostics["virtual_acceleration"].append(update.acceleration)
                    diagnostics["twist_saturated"].append(update.twist_saturated)
                    diagnostics["reference_tracking_error_m"].append(tracking_error)
                    if safety_stop:
                        snapshot = base.rollout_snapshot()
                        return (
                            snapshot.eef_pos.astype(np.float64),
                            snapshot.eef_quat_wxyz.astype(np.float64),
                        )
                    return update.state.position, update.state.quaternion_wxyz

                def observer(_substep_index: int) -> None:
                    recorder.after_step()

                _, _, _, truncated, info = base._advance_single_arm_target(
                    controller.state.position,
                    controller.state.quaternion_wxyz,
                    step_start=time.time(),
                    high_rate_reference=reference,
                    high_rate_observer=observer,
                )
                if video is not None:
                    video.write_frame(np.asarray(environment.render()[0]))
                if truncated:
                    recorder.trace.invalid_physics = bool(
                        info.get("invalid_physics", False)
                    )
                    recorder.trace.invalid_reason = str(
                        info.get("invalid_physics_reason")
                        or "environment_truncated"
                    )
                    break
                if safety_stop:
                    break
        finally:
            if video is not None:
                video.stop()

        arrays = recorder.trace.arrays()
        arrays.update(
            {
                name: np.asarray(values)
                for name, values in diagnostics.items()
            }
        )
        replay_metadata = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "stage": "guidance_replay",
            "mode": mode,
            "external_feedback_mode": external_feedback_mode,
            "pose_only_inner_servo": True,
            "requested_steps": max_steps,
            "completed_steps": int(arrays["phase"].shape[0]),
            "safety_stop": safety_stop,
            "safety_reason": safety_reason,
            "invalid_physics": recorder.trace.invalid_physics,
            "invalid_reason": recorder.trace.invalid_reason,
            "wrist_zeroing": wrist_zeroing.metadata(),
            "virtual_state_reset_count": 0,
            "policy_query_indices": [] if policy is None else policy.query_indices,
        }
        return arrays, replay_metadata
    finally:
        environment.close()


def hybrid_demonstration_trigger_step(
    demonstration: dict[str, np.ndarray],
) -> int:
    """Return the first high-rate wrist-force contact sample."""

    measured_normal_force = np.asarray(
        demonstration["external_wrench"],
        dtype=np.float64,
    )[:, 2]
    candidates = np.flatnonzero(measured_normal_force >= HYBRID_CONTACT_TRIGGER_N)
    if candidates.size == 0:
        raise ValueError("demonstration never reaches the hybrid contact trigger")
    return int(candidates[0])


def run_hybrid_replay(
    *,
    demonstration: dict[str, np.ndarray],
    metadata: dict[str, Any],
    mode: str,
    external_feedback_mode: str = "current",
    video_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Use pose actions until wrist contact, then replay local guidance actions."""

    if mode not in {"hybrid_oracle_500hz", "hybrid_policy_50hz"}:
        raise ValueError(
            "mode must be 'hybrid_oracle_500hz' or 'hybrid_policy_50hz'"
        )
    if external_feedback_mode not in {"current", "zero"}:
        raise ValueError("external_feedback_mode must be 'current' or 'zero'")

    demonstration_steps = int(demonstration["external_wrench"].shape[0])
    demonstration_trigger = hybrid_demonstration_trigger_step(demonstration)
    local_steps = demonstration_steps - demonstration_trigger
    if local_steps <= 0:
        raise RuntimeError("hybrid local sequence must be non-empty")

    use_policy_rate = mode == "hybrid_policy_50hz"
    motion_policy = (
        RecordedChunkPolicy(
            demonstration["motion_pose_50hz"],
            prediction_horizon=int(metadata["policy_chunk_horizon"]),
            execute_horizon=int(metadata["policy_execute_horizon"]),
        )
        if use_policy_rate
        else None
    )
    local_guidance_500hz = demonstration["guidance_wrench_500hz"][
        demonstration_trigger:
    ]
    padded_local_steps = int(
        np.ceil(local_steps / POLICY_SUBSTEPS) * POLICY_SUBSTEPS
    )
    padded_local_guidance = np.concatenate(
        (
            local_guidance_500hz,
            np.repeat(
                local_guidance_500hz[-1][None, :],
                padded_local_steps - local_steps,
                axis=0,
            ),
        ),
        axis=0,
    )
    local_guidance_50hz = padded_local_guidance.reshape(
        -1,
        POLICY_SUBSTEPS,
        6,
    ).mean(axis=1)
    guidance_policy = (
        RecordedGuidancePolicy(
            local_guidance_50hz,
            prediction_horizon=int(metadata["policy_chunk_horizon"]),
            execute_horizon=int(metadata["policy_execute_horizon"]),
        )
        if use_policy_rate
        else None
    )

    environment = create_poc_environment(render=video_path is not None)
    try:
        environment.reset(seed=SEED)
        wrist_zeroing = zero_wrist_sensor(environment)
        base = environment.unwrapped
        recorder = HighRateRecorder(
            environment,
            wrist_tare=wrist_zeroing.tare_local,
        )
        controller = VirtualAdmittanceController(
            VirtualAdmittanceConfig(
                mass=MASS,
                damping=DAMPING,
                max_abs_twist=MAX_ABS_TWIST,
            )
        )
        diagnostics: dict[str, list[np.ndarray | float | bool | int]] = {
            "executor_mode": [],
            "guidance_wrench": [],
            "external_feedback_used": [],
            "virtual_position": [],
            "virtual_quaternion_wxyz": [],
            "virtual_twist": [],
            "virtual_acceleration": [],
            "twist_saturated": [],
            "reference_tracking_error_m": [],
            "contact_local_step": [],
        }
        replay_trigger: int | None = None
        activation_reference_jump_m = float("nan")
        local_step = 0
        active_guidance_action: np.ndarray | None = None
        safety_stop = False
        safety_reason = ""
        local_sequence_complete = False
        video = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video = Mp4VideoWriter.create_h264(
                fps=int(round(1.0 / CONTROL_DT_S))
            )
            video.start(video_path)
            video.write_frame(np.asarray(environment.render()[0]))

        # Allow one second for the motion baseline's contact-time shift. The
        # run terminates as soon as the complete local guidance sequence ends.
        maximum_steps = demonstration_steps + int(round(1.0 / PHYSICS_DT_S))
        try:
            for block_start in range(0, maximum_steps, POLICY_SUBSTEPS):
                if block_start >= demonstration_steps and replay_trigger is None:
                    safety_stop = True
                    safety_reason = "contact_trigger_not_reached"
                    break
                motion_action = (
                    motion_policy.action(block_start // POLICY_SUBSTEPS)
                    if motion_policy is not None and replay_trigger is None
                    else None
                )

                def reference(substep_index: int) -> tuple[np.ndarray, np.ndarray]:
                    nonlocal active_guidance_action
                    nonlocal activation_reference_jump_m
                    nonlocal local_sequence_complete
                    nonlocal local_step
                    nonlocal replay_trigger
                    nonlocal safety_reason
                    nonlocal safety_stop

                    global_step = block_start + substep_index
                    (
                        raw,
                        corrected,
                        wrist_world_tcp_raw,
                        external,
                        contact_truth_raw,
                        contact_truth,
                    ) = recorder.sample_external_wrench()

                    if replay_trigger is None and float(external[2]) >= (
                        HYBRID_CONTACT_TRIGGER_N
                    ):
                        replay_trigger = global_step
                        snapshot = base.rollout_snapshot()
                        controller.reset(
                            position=snapshot.eef_pos.astype(np.float64),
                            quaternion_wxyz=snapshot.eef_quat_wxyz.astype(np.float64),
                            twist=recorder._measured_twist(),
                        )

                    if replay_trigger is None:
                        motion_index = min(global_step, demonstration_steps - 1)
                        target = (
                            demonstration["motion_pose_500hz"][motion_index]
                            if motion_action is None
                            else motion_action
                        )
                        target_position = target[:3]
                        target_quaternion = target[3:] / np.linalg.norm(target[3:])
                        current_position = base._data.site_xpos[base.pinch_site_id]
                        tracking_error = float(
                            np.linalg.norm(target_position - current_position)
                        )
                        phase = int(demonstration["phase"][motion_index])
                        guidance = np.zeros((6,), dtype=np.float64)
                        feedback = np.zeros((6,), dtype=np.float64)
                        virtual_twist = recorder._measured_twist()
                        virtual_acceleration = np.zeros((6,), dtype=np.float64)
                        saturated = np.zeros((6,), dtype=np.bool_)
                        mode_value = 0
                        local_value = -1
                    else:
                        if local_step >= local_steps:
                            local_sequence_complete = True
                            snapshot = base.rollout_snapshot()
                            target_position = snapshot.eef_pos.astype(np.float64)
                            target_quaternion = (
                                snapshot.eef_quat_wxyz.astype(np.float64)
                            )
                            tracking_error = 0.0
                            phase = int(demonstration["phase"][-1])
                            guidance = np.zeros((6,), dtype=np.float64)
                            feedback = np.zeros((6,), dtype=np.float64)
                            virtual_twist = controller.state.twist
                            virtual_acceleration = np.zeros((6,), dtype=np.float64)
                            saturated = np.zeros((6,), dtype=np.bool_)
                            mode_value = 2
                            local_value = local_steps
                        else:
                            if use_policy_rate:
                                if local_step % POLICY_SUBSTEPS == 0:
                                    if guidance_policy is None:
                                        raise RuntimeError("guidance policy is unavailable")
                                    active_guidance_action = guidance_policy.action(
                                        local_step // POLICY_SUBSTEPS
                                    )
                                if active_guidance_action is None:
                                    raise RuntimeError("guidance action was not initialized")
                                guidance = active_guidance_action
                            else:
                                guidance = demonstration["guidance_wrench_500hz"][
                                    demonstration_trigger + local_step
                                ]
                            feedback = (
                                np.zeros((6,), dtype=np.float64)
                                if external_feedback_mode == "zero"
                                else external
                            )
                            update = controller.step(
                                guidance_wrench=guidance,
                                external_wrench=feedback,
                                dt=PHYSICS_DT_S,
                            )
                            target_position = update.state.position
                            target_quaternion = update.state.quaternion_wxyz
                            current_position = base._data.site_xpos[
                                base.pinch_site_id
                            ]
                            tracking_error = float(
                                np.linalg.norm(target_position - current_position)
                            )
                            phase = int(
                                demonstration["phase"][
                                    demonstration_trigger + local_step
                                ]
                            )
                            virtual_twist = update.state.twist
                            virtual_acceleration = update.acceleration
                            saturated = update.twist_saturated
                            mode_value = 1
                            local_value = local_step
                            if local_step == 0:
                                previous_position = (
                                    recorder.trace.actual_position[-1]
                                    if recorder.trace.actual_position
                                    else recorder.trace.initial_position
                                )
                                activation_reference_jump_m = float(
                                    np.linalg.norm(
                                        target_position - previous_position
                                    )
                                )
                            local_step += 1

                    normal_force = float(external[2])
                    if normal_force > 15.0:
                        safety_stop = True
                        safety_reason = "normal_force_limit"
                    elif tracking_error > 0.02:
                        safety_stop = True
                        safety_reason = "reference_tracking_error_limit"

                    recorder.record_before_step(
                        raw=raw,
                        corrected=corrected,
                        wrist_world_tcp_raw=wrist_world_tcp_raw,
                        external=external,
                        contact_truth_raw=contact_truth_raw,
                        contact_truth=contact_truth,
                        target_position=target_position,
                        target_quaternion_wxyz=target_quaternion,
                        phase=phase,
                    )
                    diagnostics["executor_mode"].append(mode_value)
                    diagnostics["guidance_wrench"].append(guidance.copy())
                    diagnostics["external_feedback_used"].append(feedback.copy())
                    diagnostics["virtual_position"].append(target_position.copy())
                    diagnostics["virtual_quaternion_wxyz"].append(
                        target_quaternion.copy()
                    )
                    diagnostics["virtual_twist"].append(virtual_twist.copy())
                    diagnostics["virtual_acceleration"].append(
                        virtual_acceleration.copy()
                    )
                    diagnostics["twist_saturated"].append(saturated)
                    diagnostics["reference_tracking_error_m"].append(
                        tracking_error
                    )
                    diagnostics["contact_local_step"].append(local_value)
                    if safety_stop:
                        snapshot = base.rollout_snapshot()
                        return (
                            snapshot.eef_pos.astype(np.float64),
                            snapshot.eef_quat_wxyz.astype(np.float64),
                        )
                    return target_position, target_quaternion

                def observer(_substep_index: int) -> None:
                    recorder.after_step()

                fallback = base.rollout_snapshot()
                _, _, _, truncated, info = base._advance_single_arm_target(
                    fallback.eef_pos.astype(np.float64),
                    fallback.eef_quat_wxyz.astype(np.float64),
                    step_start=time.time(),
                    high_rate_reference=reference,
                    high_rate_observer=observer,
                )
                if video is not None:
                    video.write_frame(np.asarray(environment.render()[0]))
                if truncated:
                    recorder.trace.invalid_physics = bool(
                        info.get("invalid_physics", False)
                    )
                    recorder.trace.invalid_reason = str(
                        info.get("invalid_physics_reason")
                        or "environment_truncated"
                    )
                    break
                if safety_stop or local_sequence_complete:
                    break
        finally:
            if video is not None:
                video.stop()

        arrays = recorder.trace.arrays()
        arrays.update(
            {name: np.asarray(values) for name, values in diagnostics.items()}
        )
        replay_metadata = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "stage": "hybrid_replay",
            "mode": mode,
            "external_feedback_mode": external_feedback_mode,
            "motion_action_semantics": "future_executed_tcp_pose",
            "guidance_action_semantics": "local_inverse_virtual_dynamics",
            "contact_trigger_source": "filtered_wrist_normal_force",
            "contact_trigger_threshold_n": HYBRID_CONTACT_TRIGGER_N,
            "demonstration_trigger_step": demonstration_trigger,
            "replay_trigger_step": replay_trigger,
            "local_sequence_steps": local_steps,
            "completed_local_steps": min(local_step, local_steps),
            "completed_steps": int(arrays["phase"].shape[0]),
            "safety_stop": safety_stop,
            "safety_reason": safety_reason,
            "invalid_physics": recorder.trace.invalid_physics,
            "invalid_reason": recorder.trace.invalid_reason,
            "wrist_zeroing": wrist_zeroing.metadata(),
            "executor_transition_initialization_count": int(
                replay_trigger is not None
            ),
            "virtual_state_reset_count": 0,
            "activation_reference_jump_m": activation_reference_jump_m,
            "motion_policy_query_indices": (
                [] if motion_policy is None else motion_policy.query_indices
            ),
            "guidance_policy_query_indices": (
                [] if guidance_policy is None else guidance_policy.query_indices
            ),
        }
        return arrays, replay_metadata
    finally:
        environment.close()


def free_space_metrics(
    demonstration: dict[str, np.ndarray],
    replay: dict[str, np.ndarray],
    replay_metadata: dict[str, Any],
    *,
    free_end: int,
) -> dict[str, Any]:
    completed = replay["phase"].shape[0]
    if completed < free_end:
        return {
            "complete": False,
            "pass": False,
            "completed_steps": int(completed),
            "required_steps": int(free_end),
        }
    reference_position = demonstration["actual_position"][1 : free_end + 1]
    actual_position = replay["actual_position"][1 : free_end + 1]
    error = np.linalg.norm(actual_position - reference_position, axis=1)
    orientation_error = _orientation_error_degrees(
        demonstration["actual_quaternion_wxyz"][1 : free_end + 1],
        replay["actual_quaternion_wxyz"][1 : free_end + 1],
    )
    result = {
        "complete": True,
        "position_rmse_m": float(np.sqrt(np.mean(error**2))),
        "position_p95_m": float(np.percentile(error, 95.0)),
        "position_max_m": float(np.max(error)),
        "position_final_m": float(error[-1]),
        "orientation_rmse_deg": float(
            np.sqrt(np.mean(orientation_error**2))
        ),
        "contact_any": bool(np.any(replay["contact_pre"][:free_end])),
        "safety_stop": bool(replay_metadata["safety_stop"]),
        "invalid_physics": bool(replay_metadata["invalid_physics"]),
    }
    result["strict_absolute_pass"] = bool(
        result["position_rmse_m"] <= 0.001
        and result["position_p95_m"] <= 0.002
        and result["position_max_m"] <= 0.003
        and result["position_final_m"] <= 0.001
        and result["orientation_rmse_deg"] <= 0.5
        and not result["contact_any"]
        and not result["safety_stop"]
        and not result["invalid_physics"]
    )
    result["safe_render_pass"] = bool(
        result["position_max_m"] <= 0.003
        and result["position_final_m"] <= 0.001
        and result["orientation_rmse_deg"] <= 0.5
        and not result["contact_any"]
        and not result["safety_stop"]
        and not result["invalid_physics"]
    )
    result["pass"] = result["strict_absolute_pass"]
    return result


def free_space_noninferiority(
    *,
    motion: dict[str, Any],
    guidance: dict[str, Any],
) -> dict[str, Any]:
    """Compare guidance against the actual-motion rendering floor."""

    margins = {
        "position_rmse_m": FREE_NONINFERIOR_RMSE_MARGIN_M,
        "position_p95_m": FREE_NONINFERIOR_P95_MARGIN_M,
        "position_max_m": FREE_NONINFERIOR_MAX_MARGIN_M,
        "position_final_m": FREE_NONINFERIOR_FINAL_MARGIN_M,
        "orientation_rmse_deg": FREE_NONINFERIOR_ORIENTATION_MARGIN_DEG,
    }
    if not motion.get("complete", False) or not guidance.get("complete", False):
        return {"pass": False, "complete": False, "margins": margins}
    deltas = {
        key: float(guidance[key] - motion[key])
        for key in margins
    }
    checks = {
        key: bool(deltas[key] <= margin)
        for key, margin in margins.items()
    }
    result = {
        "complete": True,
        "margins": margins,
        "guidance_minus_motion": deltas,
        "checks": checks,
        "motion_safe_render_pass": bool(motion["safe_render_pass"]),
        "guidance_safe_render_pass": bool(guidance["safe_render_pass"]),
    }
    result["pass"] = bool(
        result["motion_safe_render_pass"]
        and result["guidance_safe_render_pass"]
        and all(checks.values())
    )
    return result


def contact_metrics(
    demonstration: dict[str, np.ndarray],
    replay: dict[str, np.ndarray],
    replay_metadata: dict[str, Any],
) -> dict[str, Any]:
    required = demonstration["phase"].shape[0]
    completed = replay["phase"].shape[0]
    if completed < required:
        return {
            "complete": False,
            "pass": False,
            "completed_steps": int(completed),
            "required_steps": int(required),
            "safety_stop": bool(replay_metadata["safety_stop"]),
            "safety_reason": str(replay_metadata["safety_reason"]),
        }

    demo_contact = demonstration["contact_pre"]
    replay_contact = replay["contact_pre"]
    phase = demonstration["phase"]
    demo_force = demonstration["contact_truth_wrench"][:, 2]
    replay_force = replay["contact_truth_wrench"][:, 2]
    demo_measured_force = demonstration["external_wrench"][:, 2]
    replay_measured_force = replay["external_wrench"][:, 2]
    demo_onsets = np.flatnonzero(demo_contact)
    replay_onsets = np.flatnonzero(replay_contact)
    demo_releases = np.flatnonzero(demo_contact)
    replay_releases = np.flatnonzero(replay_contact)
    if (
        demo_onsets.size == 0
        or replay_onsets.size == 0
        or demo_releases.size == 0
        or replay_releases.size == 0
    ):
        return {
            "complete": True,
            "pass": False,
            "contact_observed": False,
            "safety_stop": bool(replay_metadata["safety_stop"]),
        }
    demo_onset = int(demo_onsets[0])
    replay_onset = int(replay_onsets[0])
    demo_release = int(demo_releases[-1])
    replay_release = int(replay_releases[-1])
    contact_window = (demo_contact | replay_contact) & (phase >= PHASE_APPROACH)
    hold_mask = phase == PHASE_HOLD
    impact_start = min(demo_onset, replay_onset)
    impact_end = min(impact_start + int(round(0.2 / PHYSICS_DT_S)), required)
    demo_impact_peak = float(np.max(demo_force[impact_start:impact_end]))
    replay_impact_peak = float(np.max(replay_force[impact_start:impact_end]))
    demo_peak = float(np.max(demo_force[contact_window]))
    force_rmse_threshold = max(0.5, 0.15 * demo_peak)
    demo_hold_mean = float(np.mean(demo_force[hold_mask]))
    replay_hold_mean = float(np.mean(replay_force[hold_mask]))
    steady_threshold = max(0.5, 0.10 * abs(demo_hold_mean))
    force_rmse = float(
        np.sqrt(np.mean((replay_force[contact_window] - demo_force[contact_window]) ** 2))
    )
    z_error = (
        replay["actual_position"][1:, 2]
        - demonstration["actual_position"][1:, 2]
    )
    z_rmse = float(np.sqrt(np.mean(z_error[contact_window] ** 2)))
    impact_relative_error = float(
        abs(replay_impact_peak - demo_impact_peak)
        / max(abs(demo_impact_peak), 1.0e-6)
    )
    result = {
        "complete": True,
        "contact_observed": True,
        "contact_onset_error_s": abs(replay_onset - demo_onset) * PHYSICS_DT_S,
        "normal_force_rmse_n": force_rmse,
        "normal_force_rmse_threshold_n": force_rmse_threshold,
        "demonstration_hold_mean_n": demo_hold_mean,
        "replay_hold_mean_n": replay_hold_mean,
        "steady_force_mean_error_n": abs(replay_hold_mean - demo_hold_mean),
        "steady_force_threshold_n": steady_threshold,
        "demonstration_impact_peak_n": demo_impact_peak,
        "replay_impact_peak_n": replay_impact_peak,
        "impact_peak_relative_error": impact_relative_error,
        "contact_z_rmse_m": z_rmse,
        "release_time_error_s": abs(replay_release - demo_release) * PHYSICS_DT_S,
        "peak_normal_force_n": float(np.max(replay_force)),
        "demonstration_measured_hold_mean_n": float(
            np.mean(demo_measured_force[hold_mask])
        ),
        "replay_measured_hold_mean_n": float(
            np.mean(replay_measured_force[hold_mask])
        ),
        "replay_wrist_truth_normal_force_rmse_n": float(
            np.sqrt(np.mean((replay_measured_force - replay_force) ** 2))
        ),
        "max_reference_tracking_error_m": float(
            np.max(replay["reference_tracking_error_m"])
        ),
        "twist_saturated_any": bool(
            np.any(replay.get("twist_saturated", np.asarray([False])))
        ),
        "safety_stop": bool(replay_metadata["safety_stop"]),
        "invalid_physics": bool(replay_metadata["invalid_physics"]),
        "virtual_state_reset_count": int(
            replay_metadata.get("virtual_state_reset_count", 0)
        ),
    }
    result["force_reproduction_pass"] = bool(
        result["normal_force_rmse_n"] <= force_rmse_threshold
        and result["steady_force_mean_error_n"] <= steady_threshold
        and result["impact_peak_relative_error"] <= 0.20
        and result["peak_normal_force_n"] < 15.0
        and not result["safety_stop"]
        and not result["invalid_physics"]
    )
    result["pose_timing_pass"] = bool(
        result["contact_onset_error_s"] <= 0.02
        and result["contact_z_rmse_m"] <= 0.002
        and result["release_time_error_s"] <= 0.04
    )
    result["pass"] = bool(
        result["force_reproduction_pass"]
        and result["pose_timing_pass"]
        and result["max_reference_tracking_error_m"] < 0.02
        and result["virtual_state_reset_count"] == 0
    )
    return result


def hybrid_contact_metrics(
    demonstration: dict[str, np.ndarray],
    motion_baseline: dict[str, np.ndarray],
    replay: dict[str, np.ndarray],
    replay_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Score contact locally from the wrist-triggered executor transition."""

    demonstration_trigger = int(replay_metadata["demonstration_trigger_step"])
    replay_trigger_value = replay_metadata.get("replay_trigger_step")
    local_steps = int(replay_metadata["local_sequence_steps"])
    if replay_trigger_value is None:
        return {
            "complete": False,
            "pass": False,
            "contact_trigger_observed": False,
            "safety_stop": bool(replay_metadata["safety_stop"]),
            "safety_reason": str(replay_metadata["safety_reason"]),
        }
    replay_trigger = int(replay_trigger_value)
    completed_local_steps = min(
        int(replay_metadata["completed_local_steps"]),
        replay["external_wrench"].shape[0] - replay_trigger,
    )
    available = min(local_steps, completed_local_steps)
    if available <= 0:
        return {
            "complete": False,
            "pass": False,
            "contact_trigger_observed": True,
            "completed_local_steps": 0,
            "required_local_steps": local_steps,
        }

    demo_slice = slice(demonstration_trigger, demonstration_trigger + available)
    replay_slice = slice(replay_trigger, replay_trigger + available)
    phase = demonstration["phase"][demo_slice]
    demo_force = demonstration["contact_truth_wrench"][demo_slice, 2]
    replay_force = replay["contact_truth_wrench"][replay_slice, 2]
    demo_measured_force = demonstration["external_wrench"][demo_slice, 2]
    replay_measured_force = replay["external_wrench"][replay_slice, 2]
    demo_geometric_contact = demonstration["contact_pre"][demo_slice]
    replay_geometric_contact = replay["contact_pre"][replay_slice]
    demo_contact = demo_force >= HYBRID_CONTACT_TRIGGER_N
    replay_contact = replay_force >= HYBRID_CONTACT_TRIGGER_N
    contact_window = demo_geometric_contact | replay_geometric_contact
    if not np.any(contact_window):
        contact_window = np.ones((available,), dtype=np.bool_)
    hold_mask = phase == PHASE_HOLD
    if not np.any(hold_mask):
        hold_mask = contact_window

    def first_true(value: np.ndarray) -> int | None:
        indices = np.flatnonzero(value)
        return None if indices.size == 0 else int(indices[0])

    def last_true(value: np.ndarray) -> int | None:
        indices = np.flatnonzero(value)
        return None if indices.size == 0 else int(indices[-1])

    demo_onset = first_true(demo_contact)
    replay_onset = first_true(replay_contact)
    demo_release = last_true(demo_contact)
    replay_release = last_true(replay_contact)
    onset_error = (
        float("inf")
        if demo_onset is None or replay_onset is None
        else abs(replay_onset - demo_onset) * PHYSICS_DT_S
    )
    release_error = (
        float("inf")
        if demo_release is None or replay_release is None
        else abs(replay_release - demo_release) * PHYSICS_DT_S
    )
    impact_steps = min(int(round(0.2 / PHYSICS_DT_S)), available)
    demo_impact_peak = float(np.max(demo_force[:impact_steps]))
    replay_impact_peak = float(np.max(replay_force[:impact_steps]))
    impact_relative_error = float(
        abs(replay_impact_peak - demo_impact_peak)
        / max(abs(demo_impact_peak), 1.0e-6)
    )
    demo_peak = float(np.max(demo_force[contact_window]))
    force_rmse_threshold = max(0.5, 0.15 * demo_peak)
    force_rmse = float(
        np.sqrt(
            np.mean(
                (replay_force[contact_window] - demo_force[contact_window]) ** 2
            )
        )
    )
    demo_hold_mean = float(np.mean(demo_force[hold_mask]))
    replay_hold_mean = float(np.mean(replay_force[hold_mask]))
    steady_threshold = max(0.5, 0.10 * abs(demo_hold_mean))
    z_error = (
        replay["actual_position"][replay_trigger + 1 : replay_trigger + available + 1, 2]
        - demonstration["actual_position"][
            demonstration_trigger + 1 : demonstration_trigger + available + 1,
            2,
        ]
    )
    z_rmse = float(np.sqrt(np.mean(z_error[contact_window] ** 2)))

    prefix_steps = min(
        replay_trigger,
        motion_baseline["actual_position"].shape[0] - 1,
        replay["actual_position"].shape[0] - 1,
    )
    prefix_difference = np.linalg.norm(
        replay["actual_position"][1 : prefix_steps + 1]
        - motion_baseline["actual_position"][1 : prefix_steps + 1],
        axis=1,
    )
    pre_switch_max_difference = (
        float(np.max(prefix_difference)) if prefix_difference.size else 0.0
    )
    activation_jump = float(replay_metadata["activation_reference_jump_m"])
    complete = bool(
        available == local_steps
        and not replay_metadata["safety_stop"]
        and not replay_metadata["invalid_physics"]
    )
    result = {
        "complete": complete,
        "contact_trigger_observed": True,
        "demonstration_trigger_step": demonstration_trigger,
        "replay_trigger_step": replay_trigger,
        "absolute_trigger_delay_s": (
            replay_trigger - demonstration_trigger
        ) * PHYSICS_DT_S,
        "completed_local_steps": available,
        "required_local_steps": local_steps,
        "local_contact_onset_error_s": onset_error,
        "normal_force_rmse_n": force_rmse,
        "normal_force_rmse_threshold_n": force_rmse_threshold,
        "demonstration_hold_mean_n": demo_hold_mean,
        "replay_hold_mean_n": replay_hold_mean,
        "steady_force_mean_error_n": abs(replay_hold_mean - demo_hold_mean),
        "steady_force_threshold_n": steady_threshold,
        "demonstration_impact_peak_n": demo_impact_peak,
        "replay_impact_peak_n": replay_impact_peak,
        "impact_peak_relative_error": impact_relative_error,
        "contact_z_rmse_m": z_rmse,
        "local_release_time_error_s": release_error,
        "geometric_contact_last_step_demonstration": last_true(
            demo_geometric_contact
        ),
        "geometric_contact_last_step_replay": last_true(
            replay_geometric_contact
        ),
        "peak_normal_force_n": float(np.max(replay_force)),
        "demonstration_measured_hold_mean_n": float(
            np.mean(demo_measured_force[hold_mask])
        ),
        "replay_measured_hold_mean_n": float(
            np.mean(replay_measured_force[hold_mask])
        ),
        "replay_wrist_truth_normal_force_rmse_n": float(
            np.sqrt(np.mean((replay_measured_force - replay_force) ** 2))
        ),
        "pre_switch_position_max_difference_m": pre_switch_max_difference,
        "activation_reference_jump_m": activation_jump,
        "max_reference_tracking_error_m": float(
            np.max(replay["reference_tracking_error_m"])
        ),
        "twist_saturated_any": bool(np.any(replay["twist_saturated"])),
        "safety_stop": bool(replay_metadata["safety_stop"]),
        "safety_reason": str(replay_metadata["safety_reason"]),
        "invalid_physics": bool(replay_metadata["invalid_physics"]),
        "executor_transition_initialization_count": int(
            replay_metadata["executor_transition_initialization_count"]
        ),
        "virtual_state_reset_count": int(
            replay_metadata["virtual_state_reset_count"]
        ),
    }
    result["force_reproduction_pass"] = bool(
        force_rmse <= force_rmse_threshold
        and result["steady_force_mean_error_n"] <= steady_threshold
        and impact_relative_error <= 0.20
        and result["peak_normal_force_n"] < 15.0
        and complete
    )
    result["pose_timing_pass"] = bool(
        onset_error <= 0.02
        and z_rmse <= 0.002
        and release_error <= 0.04
    )
    result["transition_pass"] = bool(
        pre_switch_max_difference <= HYBRID_PRE_SWITCH_MAX_DIFFERENCE_M
        and activation_jump <= HYBRID_ACTIVATION_REFERENCE_JUMP_M
        and result["executor_transition_initialization_count"] == 1
        and result["virtual_state_reset_count"] == 0
    )
    result["pass"] = bool(
        result["force_reproduction_pass"]
        and result["pose_timing_pass"]
        and result["transition_pass"]
        and result["max_reference_tracking_error_m"] < 0.02
    )
    return result


def _write_replay(
    path: Path,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    *,
    repository_root: Path,
) -> None:
    write_zarr(
        path,
        arrays,
        metadata={**default_metadata(repository_root), **metadata},
    )


def run_free_space_replays(
    *,
    repository_root: Path,
    output_root: Path,
    demonstration_path: Path,
) -> dict[str, Any]:
    demonstration, metadata = load_zarr(demonstration_path)
    free_end = int(metadata["trajectory_boundaries"]["free_end"])
    results: dict[str, Any] = {}
    for mode in ("motion_oracle_500hz", "motion_policy_50hz"):
        arrays, replay_metadata = run_motion_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            max_steps=free_end,
        )
        metrics = free_space_metrics(
            demonstration,
            arrays,
            replay_metadata,
            free_end=free_end,
        )
        replay_metadata["free_space_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        results[mode] = metrics
    for mode in ("oracle_500hz", "policy_50hz"):
        arrays, replay_metadata = run_guidance_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            max_steps=free_end,
            external_feedback_mode="current",
        )
        metrics = free_space_metrics(
            demonstration,
            arrays,
            replay_metadata,
            free_end=free_end,
        )
        replay_metadata["free_space_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        results[mode] = metrics
    recorded_arrays, recorded_metadata = run_guidance_replay(
        demonstration=demonstration,
        metadata=metadata,
        mode="oracle_500hz",
        max_steps=free_end,
        external_feedback_mode="recorded",
    )
    recorded_metrics = free_space_metrics(
        demonstration,
        recorded_arrays,
        recorded_metadata,
        free_end=free_end,
    )
    recorded_metadata["free_space_metrics"] = recorded_metrics
    _write_replay(
        output_root / "oracle_500hz_recorded_wrench.zarr",
        recorded_arrays,
        recorded_metadata,
        repository_root=repository_root,
    )
    results["oracle_500hz_recorded_wrench"] = recorded_metrics
    results["oracle_noninferiority"] = free_space_noninferiority(
        motion=results["motion_oracle_500hz"],
        guidance=results["oracle_500hz"],
    )
    results["recorded_wrench_noninferiority"] = free_space_noninferiority(
        motion=results["motion_oracle_500hz"],
        guidance=results["oracle_500hz_recorded_wrench"],
    )
    results["policy_noninferiority"] = free_space_noninferiority(
        motion=results["motion_policy_50hz"],
        guidance=results["policy_50hz"],
    )
    results["cartesian_deterministic_pass"] = bool(metadata["deterministic_pass"])
    results["continue_to_contact"] = bool(
        metadata["deterministic_pass"]
        and results["oracle_noninferiority"]["pass"]
        and results["policy_noninferiority"]["pass"]
    )
    results["diagnostic_contact_permitted"] = bool(
        metadata["deterministic_pass"]
        and results["oracle_500hz"]["safe_render_pass"]
        and results["policy_50hz"]["safe_render_pass"]
    )
    if not metadata["deterministic_pass"]:
        results["verdict"] = "INCONCLUSIVE"
    elif not (
        results["motion_oracle_500hz"]["safe_render_pass"]
        and results["motion_policy_50hz"]["safe_render_pass"]
    ):
        results["verdict"] = "INCONCLUSIVE_MOTION_RENDERING"
    elif (
        not results["oracle_noninferiority"]["pass"]
        and results["recorded_wrench_noninferiority"]["pass"]
    ):
        results["verdict"] = "INCONCLUSIVE_WRIST_ESTIMATION"
    elif not results["oracle_noninferiority"]["pass"]:
        results["verdict"] = "FAIL_GUIDANCE_RENDERING"
    elif not results["policy_noninferiority"]["pass"]:
        results["verdict"] = "FAIL_POLICY_RATE"
    else:
        results["verdict"] = "FREE_SPACE_PASS"
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "summary.json", results)
    return results


def run_contact_replays(
    *,
    repository_root: Path,
    output_root: Path,
    demonstration_path: Path,
    free_summary_path: Path,
    render: bool = True,
) -> dict[str, Any]:
    free_summary = json.loads(free_summary_path.read_text(encoding="utf-8"))
    diagnostic_continuation = bool(
        free_summary.get("verdict") == "INCONCLUSIVE_WRIST_ESTIMATION"
        and free_summary.get("diagnostic_contact_permitted", False)
    )
    if not bool(free_summary["continue_to_contact"]) and not diagnostic_continuation:
        raise RuntimeError("Free-space hard gate did not permit contact replay")
    demonstration, metadata = load_zarr(demonstration_path)
    total_steps = demonstration["phase"].shape[0]
    results: dict[str, Any] = {}
    results["diagnostic_continuation_after_wrist_estimation_miss"] = (
        diagnostic_continuation
    )
    for mode in ("motion_oracle_500hz", "motion_policy_50hz"):
        arrays, replay_metadata = run_motion_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            max_steps=total_steps,
            video_path=(output_root / f"{mode}.mp4") if render else None,
        )
        metrics = contact_metrics(demonstration, arrays, replay_metadata)
        replay_metadata["contact_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        results[mode] = metrics
    for mode in ("oracle_500hz", "policy_50hz"):
        arrays, replay_metadata = run_guidance_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            max_steps=total_steps,
            external_feedback_mode="current",
            video_path=(output_root / f"{mode}.mp4") if render else None,
        )
        metrics = contact_metrics(demonstration, arrays, replay_metadata)
        replay_metadata["contact_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        results[mode] = metrics
    if not results["oracle_500hz"].get("force_reproduction_pass", False):
        results["verdict"] = "FAIL_CONTACT_RENDERING"
    elif not results["policy_50hz"].get("force_reproduction_pass", False):
        results["verdict"] = "FAIL_POLICY_RATE"
    elif not (
        results["oracle_500hz"].get("pose_timing_pass", False)
        and results["policy_50hz"].get("pose_timing_pass", False)
    ):
        results["verdict"] = "FAIL_CONTACT_TIMING"
    else:
        results["verdict"] = "CONTACT_PASS"
    results["main_pass"] = bool(
        results["oracle_500hz"]["pass"] and results["policy_50hz"]["pass"]
    )
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "summary.json", results)
    return results


def run_zero_feedback_ablation(
    *,
    repository_root: Path,
    output_root: Path,
    demonstration_path: Path,
    policy_replay_path: Path,
    render: bool = True,
) -> dict[str, Any]:
    demonstration, metadata = load_zarr(demonstration_path)
    policy_replay, _ = load_zarr(policy_replay_path)
    total_steps = demonstration["phase"].shape[0]
    arrays, replay_metadata = run_guidance_replay(
        demonstration=demonstration,
        metadata=metadata,
        mode="policy_50hz",
        max_steps=total_steps,
        external_feedback_mode="zero",
        video_path=(output_root / "zero_external_feedback.mp4") if render else None,
    )
    completed = min(arrays["phase"].shape[0], policy_replay["phase"].shape[0])
    free_end = min(int(metadata["trajectory_boundaries"]["free_end"]), completed)
    free_difference = np.linalg.norm(
        arrays["actual_position"][1 : free_end + 1]
        - policy_replay["actual_position"][1 : free_end + 1],
        axis=1,
    )
    phase = demonstration["phase"][:completed]
    hold_mask = phase == PHASE_HOLD
    zero_force = arrays["contact_truth_wrench"][:completed, 2]
    policy_force = policy_replay["contact_truth_wrench"][:completed, 2]
    zero_hold = float(np.mean(zero_force[hold_mask])) if np.any(hold_mask) else 0.0
    policy_hold = float(np.mean(policy_force[hold_mask])) if np.any(hold_mask) else 0.0
    result = {
        "completed_steps": int(arrays["phase"].shape[0]),
        "free_position_difference_rmse_m": float(
            np.sqrt(np.mean(free_difference**2))
        ),
        "policy_hold_mean_normal_force_n": policy_hold,
        "zero_feedback_hold_mean_normal_force_n": zero_hold,
        "hold_mean_force_difference_n": abs(zero_hold - policy_hold),
        "policy_peak_normal_force_n": float(np.max(policy_force)),
        "zero_feedback_peak_normal_force_n": float(np.max(zero_force)),
        "safety_stop": bool(replay_metadata["safety_stop"]),
        "safety_reason": str(replay_metadata["safety_reason"]),
    }
    result["causal_effect_observed"] = bool(
        result["hold_mean_force_difference_n"] > 0.5
        or abs(
            result["zero_feedback_peak_normal_force_n"]
            - result["policy_peak_normal_force_n"]
        )
        > 0.5
        or result["safety_stop"]
    )
    replay_metadata["ablation_metrics"] = result
    _write_replay(
        output_root / "zero_external_feedback.zarr",
        arrays,
        replay_metadata,
        repository_root=repository_root,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "summary.json", result)
    return result


def run_hybrid_contact_experiment(
    *,
    repository_root: Path,
    output_root: Path,
    demonstration_path: Path,
    render: bool = True,
) -> dict[str, Any]:
    """Run the preregistered motion-to-local-guidance comparison."""

    demonstration, metadata = load_zarr(demonstration_path)
    total_steps = int(demonstration["phase"].shape[0])
    motion_runs: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    results: dict[str, Any] = {
        "protocol_revision": PROTOCOL_REVISION,
        "demonstration_path": str(demonstration_path),
        "contact_trigger_threshold_n": HYBRID_CONTACT_TRIGGER_N,
        "demonstration_trigger_step": hybrid_demonstration_trigger_step(
            demonstration
        ),
    }

    for mode in ("motion_oracle_500hz", "motion_policy_50hz"):
        arrays, replay_metadata = run_motion_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            max_steps=total_steps,
        )
        metrics = contact_metrics(demonstration, arrays, replay_metadata)
        replay_metadata["contact_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        motion_runs[mode] = (arrays, replay_metadata)
        results[mode] = metrics

    hybrid_runs: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    for mode, baseline_mode in (
        ("hybrid_oracle_500hz", "motion_oracle_500hz"),
        ("hybrid_policy_50hz", "motion_policy_50hz"),
    ):
        arrays, replay_metadata = run_hybrid_replay(
            demonstration=demonstration,
            metadata=metadata,
            mode=mode,
            external_feedback_mode="current",
            video_path=(output_root / f"{mode}.mp4") if render else None,
        )
        metrics = hybrid_contact_metrics(
            demonstration,
            motion_runs[baseline_mode][0],
            arrays,
            replay_metadata,
        )
        replay_metadata["hybrid_contact_metrics"] = metrics
        _write_replay(
            output_root / f"{mode}.zarr",
            arrays,
            replay_metadata,
            repository_root=repository_root,
        )
        hybrid_runs[mode] = (arrays, replay_metadata)
        results[mode] = metrics

    zero_arrays, zero_metadata = run_hybrid_replay(
        demonstration=demonstration,
        metadata=metadata,
        mode="hybrid_policy_50hz",
        external_feedback_mode="zero",
        video_path=(output_root / "hybrid_policy_50hz_zero_feedback.mp4")
        if render
        else None,
    )
    zero_metrics = hybrid_contact_metrics(
        demonstration,
        motion_runs["motion_policy_50hz"][0],
        zero_arrays,
        zero_metadata,
    )
    zero_metadata["hybrid_contact_metrics"] = zero_metrics
    _write_replay(
        output_root / "hybrid_policy_50hz_zero_feedback.zarr",
        zero_arrays,
        zero_metadata,
        repository_root=repository_root,
    )
    results["hybrid_policy_50hz_zero_feedback"] = zero_metrics

    current_metrics = results["hybrid_policy_50hz"]
    shared_local_steps = min(
        int(current_metrics.get("completed_local_steps", 0)),
        int(zero_metrics.get("completed_local_steps", 0)),
    )
    if shared_local_steps > 0:
        current_trigger = int(current_metrics["replay_trigger_step"])
        zero_trigger = int(zero_metrics["replay_trigger_step"])
        current_force = hybrid_runs["hybrid_policy_50hz"][0][
            "contact_truth_wrench"
        ][current_trigger : current_trigger + shared_local_steps, 2]
        zero_force = zero_arrays["contact_truth_wrench"][
            zero_trigger : zero_trigger + shared_local_steps, 2
        ]
        local_phase = demonstration["phase"][
            results["demonstration_trigger_step"] : (
                results["demonstration_trigger_step"] + shared_local_steps
            )
        ]
        hold_mask = local_phase == PHASE_HOLD
        current_hold = (
            float(np.mean(current_force[hold_mask]))
            if np.any(hold_mask)
            else float(np.mean(current_force))
        )
        zero_hold = (
            float(np.mean(zero_force[hold_mask]))
            if np.any(hold_mask)
            else float(np.mean(zero_force))
        )
        ablation = {
            "shared_local_steps": shared_local_steps,
            "current_feedback_hold_mean_n": current_hold,
            "zero_feedback_hold_mean_n": zero_hold,
            "hold_mean_force_difference_n": abs(current_hold - zero_hold),
            "current_feedback_peak_n": float(np.max(current_force)),
            "zero_feedback_peak_n": float(np.max(zero_force)),
            "zero_feedback_safety_stop": bool(zero_metadata["safety_stop"]),
        }
        ablation["causal_effect_observed"] = bool(
            ablation["hold_mean_force_difference_n"] > 0.5
            or abs(
                ablation["current_feedback_peak_n"]
                - ablation["zero_feedback_peak_n"]
            )
            > 0.5
            or ablation["zero_feedback_safety_stop"]
        )
    else:
        ablation = {
            "shared_local_steps": 0,
            "causal_effect_observed": False,
        }
    results["feedback_ablation"] = ablation

    oracle = results["hybrid_oracle_500hz"]
    policy = results["hybrid_policy_50hz"]
    if any(
        results[mode].get("safety_stop", False)
        or results[mode].get("invalid_physics", False)
        for mode in ("motion_oracle_500hz", "motion_policy_50hz")
    ):
        verdict = "INCONCLUSIVE_MOTION_RENDERING"
    elif not oracle.get("transition_pass", False) or not policy.get(
        "transition_pass", False
    ):
        verdict = "FAIL_TRANSITION"
    elif not oracle.get("pass", False):
        verdict = "FAIL_CONTACT_RENDERING"
    elif not policy.get("pass", False):
        verdict = "FAIL_POLICY_RATE"
    else:
        verdict = "PASS"
    results["verdict"] = verdict
    results["main_pass"] = verdict == "PASS"
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "summary.json", results)
    return results


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_zarr(
    path: Path,
    arrays: dict[str, np.ndarray],
    *,
    metadata: dict[str, Any],
) -> None:
    root = zarr.open_group(str(path), mode="w")
    root.attrs.update(metadata)
    data = root.require_group("data")
    for name, value in arrays.items():
        array = np.asarray(value)
        chunks = (min(max(array.shape[0], 1), 1_000), *array.shape[1:])
        data.create_dataset(
            name,
            data=array,
            shape=array.shape,
            chunks=chunks,
            overwrite=True,
        )


def load_zarr(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    root = zarr.open_group(str(path), mode="r")
    arrays = {name: np.asarray(root["data"][name]) for name in root["data"]}
    return arrays, dict(root.attrs)


def default_metadata(repository_root: Path) -> dict[str, Any]:
    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "protocol_revision": PROTOCOL_REVISION,
        "git_revision": _git_revision(repository_root),
        "seed": SEED,
        "physics_dt_s": PHYSICS_DT_S,
        "control_dt_s": CONTROL_DT_S,
        "policy_hz": 1.0 / CONTROL_DT_S,
        "virtual_dynamics_hz": 1.0 / PHYSICS_DT_S,
        "mass": MASS.tolist(),
        "damping": DAMPING.tolist(),
        "wrench_cutoff_hz": WRENCH_CUTOFF_HZ,
        "wrench_frame": "world_at_tcp",
        "wrench_semantics": "environment_on_tool",
        "external_wrench_source": "tared_filtered_mujoco_wrist_ft_sensor",
        "wrist_wrench_role": "offline_labels_and_online_virtual_dynamics_feedback",
        "contact_truth_role": "evaluation_only_never_labels_or_control",
        "wrist_zeroing_duration_s": WRIST_ZEROING_DURATION_S,
        "wrist_zeroing_averaging_s": WRIST_ZEROING_AVERAGING_S,
        "guidance_50hz_construction": "boxcar_mean_of_500hz_inverse_labels",
        "wrench_sensor_to_environment_sign": WRENCH_SENSOR_TO_ENVIRONMENT_SIGN,
        "phase_names": {str(key): value for key, value in PHASE_NAMES.items()},
    }


__all__ = [
    "CONTROL_DT_S",
    "DAMPING",
    "MASS",
    "PHASE_APPROACH",
    "PHASE_FREE",
    "PHASE_FREE_SETTLE",
    "PHASE_HOLD",
    "PHASE_NAMES",
    "PHASE_RELEASE",
    "PHASE_SETTLE",
    "PHYSICS_DT_S",
    "POLICY_SUBSTEPS",
    "PROTOCOL_REVISION",
    "RecordedChunkPolicy",
    "RecordedGuidancePolicy",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "SEED",
    "TARGET_CONTACT_FORCE_N",
    "contact_wrench_to_tcp_world",
    "create_poc_environment",
    "build_demonstration_trajectory",
    "construct_guidance_labels",
    "default_metadata",
    "inverse_guidance_wrench",
    "load_zarr",
    "pose_finite_difference_twist",
    "run_cartesian_trajectory",
    "run_contact_calibration",
    "run_contact_replays",
    "run_demonstration",
    "run_free_space_replays",
    "run_guidance_replay",
    "run_hybrid_contact_experiment",
    "run_hybrid_replay",
    "run_motion_replay",
    "run_zero_feedback_ablation",
    "write_json",
    "write_zarr",
]
