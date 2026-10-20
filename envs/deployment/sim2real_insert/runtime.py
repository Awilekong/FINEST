"""50 Hz deployment loop with policy-independent safety enforcement."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch

from envs.tasks.sim2real_insert.contract import (
    SIM2REAL_INSERT_CONTRACT_V1 as CONTRACT,
    actor_observation,
    mask_action,
    nearest_symmetric_relative_quaternion,
    quaternion_inverse,
    quaternion_multiply,
)
from envs.tasks.sim2real_insert.wrench import quaternion_from_rotvec, rotate_vector


@dataclass(frozen=True)
class RobotState:
    tcp_pose: np.ndarray
    tcp_velocity: np.ndarray
    tcp_local_wrench: np.ndarray
    received_monotonic_s: float


class RobotInterface(Protocol):
    version: str

    def get_state(self) -> RobotState: ...

    def send_target_pose(self, pose_wxyz: np.ndarray) -> None: ...

    def hold_current_pose(self) -> None: ...

    def stop(self) -> None: ...


@dataclass(frozen=True)
class SafetyDecision:
    stop: bool
    reasons: tuple[str, ...]
    target_position: np.ndarray


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_deployment_actor(
    actor_path: Path,
    manifest_path: Path,
    *,
    task: str,
) -> tuple[torch.jit.ScriptModule, dict[str, object]]:
    """Load one immutable actor bundle and fail closed on contract drift."""
    actor_path = actor_path.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    if not actor_path.is_file():
        raise FileNotFoundError(actor_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_id") != CONTRACT.contract_id:
        raise ValueError("TorchScript manifest is not sim2real_insert.v1")
    if manifest.get("actor_observation_dim") != CONTRACT.actor_observation_dim:
        raise ValueError("Actor manifest does not declare the required 25D input")
    if manifest.get("field_order") != list(CONTRACT.policy_observation_order):
        raise ValueError("Actor manifest observation field order is incompatible")
    if task not in {"circle", "square"} or manifest.get("task") != task:
        raise ValueError("CLI task must match the exported actor manifest")
    action = manifest.get("action")
    if not isinstance(action, dict):
        raise ValueError("Actor manifest is missing its action contract")
    if action.get("reference") != CONTRACT.action_reference:
        raise ValueError("Actor manifest must reference increments to the measured TCP pose")
    if action.get("order") != ["x", "y", "z", "roll", "pitch", "yaw"]:
        raise ValueError("Actor manifest action order is incompatible")
    if not np.allclose(
        np.asarray(action.get("position_scale_m"), dtype=np.float64),
        np.asarray(CONTRACT.position_action_scale_m),
        atol=0.0,
        rtol=0.0,
    ) or not np.allclose(
        np.asarray(action.get("rotation_scale_rad"), dtype=np.float64),
        np.asarray(CONTRACT.rotation_action_scale_rad),
        atol=0.0,
        rtol=0.0,
    ):
        raise ValueError("Actor manifest action scales are incompatible")
    if not np.isclose(float(action.get("ema_alpha", -1.0)), CONTRACT.action_ema_alpha):
        raise ValueError("Actor manifest action EMA is incompatible")
    if bool(action.get("yaw_masked")) != (task == "circle"):
        raise ValueError("Actor manifest yaw mask is incompatible with the task")
    artifact = manifest.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("Actor manifest is missing artifact integrity metadata")
    if artifact.get("actor_filename") != actor_path.name:
        raise ValueError("Actor filename differs from its immutable manifest")
    expected_digest = str(artifact.get("actor_sha256", ""))
    if len(expected_digest) != 64 or _file_sha256(actor_path) != expected_digest:
        raise ValueError("Actor SHA-256 differs from its immutable manifest")
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    actor.reset()
    with torch.inference_mode():
        probe = actor(torch.zeros(1, CONTRACT.actor_observation_dim))[0]
    actor.reset()
    if probe.shape != (CONTRACT.action_dim,) or not bool(torch.isfinite(probe).all()):
        raise ValueError("Deployment actor failed its finite 25D-to-6D probe")
    return actor, manifest


def configure_deployment_cpu(num_threads: int = 4) -> None:
    """Bound PyTorch CPU workers for predictable single-sample LSTM latency."""
    if num_threads < 1 or num_threads > 16:
        raise ValueError("Deployment PyTorch threads must be between 1 and 16")
    torch.set_num_threads(int(num_threads))


class Sim2RealSafety:
    def __init__(
        self,
        hole_position_m: np.ndarray,
        *,
        workspace_low_m: tuple[float, float, float] = (-0.06, -0.06, -0.02),
        workspace_high_m: tuple[float, float, float] = (0.06, 0.06, 0.10),
        hard_force_n: float = 60.0,
        hard_torque_nm: float = 2.5,
        stale_after_s: float = 0.04,
    ) -> None:
        self.hole_position = np.asarray(hole_position_m, dtype=np.float64)
        self.workspace_low = np.asarray(workspace_low_m, dtype=np.float64)
        self.workspace_high = np.asarray(workspace_high_m, dtype=np.float64)
        self.hard_force_n = float(hard_force_n)
        self.hard_torque_nm = float(hard_torque_nm)
        if (
            not np.isfinite(self.hard_force_n)
            or not np.isfinite(self.hard_torque_nm)
            or self.hard_force_n <= 0.0
            or self.hard_torque_nm <= 0.0
        ):
            raise ValueError("Hard wrench thresholds must be finite and positive")
        self.stale_after_s = float(stale_after_s)

    def evaluate(
        self,
        *,
        state: RobotState,
        target_position: np.ndarray,
        tared_wrench: np.ndarray,
        now_s: float,
    ) -> SafetyDecision:
        reasons: list[str] = []
        if now_s - state.received_monotonic_s > self.stale_after_s:
            reasons.append("stale_state")
        if not (
            np.isfinite(state.tcp_pose).all()
            and np.isfinite(state.tcp_velocity).all()
            and np.isfinite(tared_wrench).all()
        ):
            reasons.append("non_finite_state")
        if np.linalg.norm(tared_wrench[:3]) >= self.hard_force_n:
            reasons.append("hard_force_limit")
        if np.linalg.norm(tared_wrench[3:]) >= self.hard_torque_nm:
            reasons.append("hard_torque_limit")
        current_relative = np.asarray(state.tcp_pose[:3]) - self.hole_position
        if np.any(
            (current_relative < self.workspace_low)
            | (current_relative > self.workspace_high)
        ):
            reasons.append("current_workspace_violation")
        target_position = np.asarray(target_position, dtype=np.float64)
        if target_position.shape != (3,) or not np.isfinite(target_position).all():
            reasons.append("non_finite_target")
            clamped_target = np.asarray(state.tcp_pose[:3], dtype=np.float64).copy()
        else:
            relative = target_position - self.hole_position
            clamped_relative = np.clip(relative, self.workspace_low, self.workspace_high)
            clamped_target = self.hole_position + clamped_relative
            if not np.allclose(clamped_target, target_position, atol=0.0, rtol=0.0):
                reasons.append("workspace_clamp")
        stop_reasons = {
            "stale_state",
            "non_finite_state",
            "non_finite_target",
            "hard_force_limit",
            "hard_torque_limit",
            "current_workspace_violation",
        }
        return SafetyDecision(
            stop=bool(stop_reasons.intersection(reasons)),
            reasons=tuple(reasons),
            target_position=clamped_target,
        )


def build_deployment_observation(
    *,
    state: RobotState,
    hole_position_m: np.ndarray,
    hole_quaternion_wxyz: np.ndarray,
    processed_wrench: np.ndarray,
    previous_filtered_action: np.ndarray,
    task: str,
) -> torch.Tensor:
    pose = torch.as_tensor(state.tcp_pose, dtype=torch.float32).reshape(1, 7)
    velocity = torch.as_tensor(state.tcp_velocity, dtype=torch.float32).reshape(1, 6)
    return actor_observation(
        tcp_position_base=pose[:, :3],
        observed_hole_position_base=torch.as_tensor(
            hole_position_m, dtype=torch.float32
        ).reshape(1, 3),
        tcp_quaternion_wxyz=pose[:, 3:],
        observed_hole_quaternion_wxyz=torch.as_tensor(
            hole_quaternion_wxyz, dtype=torch.float32
        ).reshape(1, 4),
        tcp_linear_velocity_base=velocity[:, :3],
        tcp_angular_velocity_base=velocity[:, 3:],
        tcp_local_wrench=torch.as_tensor(
            processed_wrench, dtype=torch.float32
        ).reshape(1, 6),
        previous_filtered_action=torch.as_tensor(
            previous_filtered_action, dtype=torch.float32
        ).reshape(1, 6),
        shape=task,
    )


class Sim2RealController:
    def __init__(
        self,
        *,
        robot: RobotInterface,
        actor_path: Path,
        manifest_path: Path,
        hole_position_m: np.ndarray,
        hole_quaternion_wxyz: np.ndarray,
        task: str,
        log_path: Path,
        hard_force_n: float | None = None,
        hard_torque_nm: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.robot = robot
        self.actor, self.manifest = load_deployment_actor(
            actor_path,
            manifest_path,
            task=task,
        )
        self.task = task
        self.hole_position = np.asarray(hole_position_m, dtype=np.float64)
        self.hole_quaternion = np.asarray(hole_quaternion_wxyz, dtype=np.float64)
        if self.hole_position.shape != (3,) or not np.isfinite(self.hole_position).all():
            raise ValueError("Hole position must contain three finite base-frame values")
        quaternion_norm = np.linalg.norm(self.hole_quaternion)
        if (
            self.hole_quaternion.shape != (4,)
            or not np.isfinite(quaternion_norm)
            or quaternion_norm < 1.0e-9
        ):
            raise ValueError("Hole quaternion must be finite and non-zero")
        self.hole_quaternion /= quaternion_norm
        self.log_path = log_path.expanduser().resolve()
        self.clock = clock
        self.sleeper = sleeper
        deployment = self.manifest["deployment"]
        self.period_s = 1.0 / float(deployment["control_frequency_hz"])
        if not np.isclose(self.period_s, 0.02):
            raise ValueError("Sim2Real actor manifest must use a 50 Hz control loop")
        self.timeout_s = float(deployment["timeout_s"])
        self.max_linear_velocity_m_s = float(
            deployment["max_linear_velocity_m_s"]
        )
        self.max_angular_velocity_rad_s = float(
            deployment["max_angular_velocity_rad_s"]
        )
        if (
            not np.isfinite(self.max_linear_velocity_m_s)
            or not np.isfinite(self.max_angular_velocity_rad_s)
            or self.max_linear_velocity_m_s <= 0.0
            or self.max_angular_velocity_rad_s <= 0.0
        ):
            raise ValueError("Deployment velocity limits must be finite and positive")
        self.wrench_alpha = float(deployment["wrench_ema_alpha"])
        self.wrench_deadzone = np.asarray(
            deployment["wrench_deadzone"], dtype=np.float64
        )
        self.tcp_to_tip_m = float(deployment["tcp_to_peg_tip_m"])
        self.tcp_to_peg_quaternion = np.asarray(
            deployment["tcp_to_peg_quaternion_wxyz"], dtype=np.float64
        )
        success = self.manifest["success"]
        self.success_depth_m = float(success["insertion_depth_m"])
        self.success_center_m = float(success["center_error_m"])
        self.success_roll_pitch_rad = float(success["roll_pitch_error_rad"])
        self.success_square_yaw_rad = success["square_yaw_tolerance_rad"]
        if self.task == "square" and self.success_square_yaw_rad is None:
            raise ValueError("Square actor manifest is missing its yaw tolerance")
        self.safety = Sim2RealSafety(
            self.hole_position,
            hard_force_n=(
                float(deployment["hard_force_n"])
                if hard_force_n is None
                else float(hard_force_n)
            ),
            hard_torque_nm=(
                float(deployment["hard_torque_nm"])
                if hard_torque_nm is None
                else float(hard_torque_nm)
            ),
        )
        self.previous_action = np.zeros(6, dtype=np.float64)
        self.processed_wrench = np.zeros(6, dtype=np.float64)
        self.tare = np.zeros(6, dtype=np.float64)
        self.success_streak = 0
        self.last_summary: dict[str, object] | None = None

    def collect_tare(self, duration_s: float = 0.5) -> np.ndarray:
        samples: list[np.ndarray] = []
        deadline = self.clock() + float(duration_s)
        while self.clock() < deadline:
            state = self.robot.get_state()
            if self.clock() - state.received_monotonic_s > self.safety.stale_after_s:
                raise RuntimeError("Robot state became stale during wrench tare")
            if not np.isfinite(state.tcp_local_wrench).all():
                raise RuntimeError("Robot wrench became non-finite during tare")
            samples.append(state.tcp_local_wrench.copy())
            self.sleeper(self.period_s)
        if not samples:
            raise RuntimeError("No wrench samples were collected for tare")
        self.tare = np.mean(np.stack(samples), axis=0)
        return self.tare.copy()

    def _process_wrench(self, raw_wrench: np.ndarray) -> np.ndarray:
        corrected = np.asarray(raw_wrench, dtype=np.float64) - self.tare
        self.processed_wrench = (
            self.wrench_alpha * corrected
            + (1.0 - self.wrench_alpha) * self.processed_wrench
        )
        magnitude = np.maximum(np.abs(self.processed_wrench) - self.wrench_deadzone, 0.0)
        return np.sign(self.processed_wrench) * magnitude

    def _target_pose(self, state: RobotState, action: np.ndarray) -> np.ndarray:
        # Use the measured pose every cycle so blocked contact motion cannot
        # accumulate as an unreachable command target (controller windup).
        target = state.tcp_pose.copy()
        target[:3] += action[:3] * np.asarray(CONTRACT.position_action_scale_m)
        delta = quaternion_from_rotvec(
            torch.as_tensor(
                action[3:] * np.asarray(CONTRACT.rotation_action_scale_rad),
                dtype=torch.float32,
            ).reshape(1, 3)
        )
        current = torch.as_tensor(target[3:], dtype=torch.float32).reshape(1, 4)
        target[3:] = quaternion_multiply(delta, current)[0].numpy()
        target[3:] /= np.linalg.norm(target[3:])
        return target

    def _estimated_success(self, state: RobotState) -> bool:
        tcp_quaternion = torch.as_tensor(
            state.tcp_pose[3:], dtype=torch.float32
        ).reshape(1, 4)
        local_tip = torch.tensor([[0.0, 0.0, self.tcp_to_tip_m]])
        tip = state.tcp_pose[:3] + rotate_vector(
            tcp_quaternion, local_tip
        )[0].numpy()
        hole_quaternion = torch.as_tensor(
            self.hole_quaternion, dtype=torch.float32
        ).reshape(1, 4)
        relative_base = torch.as_tensor(
            tip - self.hole_position, dtype=torch.float32
        ).reshape(1, 3)
        relative_hole = rotate_vector(
            quaternion_inverse(hole_quaternion), relative_base
        )[0]
        peg_quaternion = quaternion_multiply(
            tcp_quaternion,
            torch.as_tensor(
                self.tcp_to_peg_quaternion, dtype=torch.float32
            ).reshape(1, 4),
        )
        orientation = nearest_symmetric_relative_quaternion(
            peg_quaternion,
            hole_quaternion,
            shape=self.task,
        )
        half_angle = torch.acos(orientation[:, :1].clamp(-1.0, 1.0))
        sin_half = torch.sin(half_angle)
        rotvec = orientation[:, 1:] * torch.where(
            sin_half.abs() > 1.0e-7,
            2.0 * half_angle / sin_half,
            torch.full_like(sin_half, 2.0),
        )
        roll_pitch_error = torch.linalg.vector_norm(rotvec[:, :2], dim=-1)
        yaw_error = rotvec[:, 2].abs()
        result = bool(
            -relative_hole[2] >= self.success_depth_m
            and torch.linalg.vector_norm(relative_hole[:2]) <= self.success_center_m
            and roll_pitch_error[0] <= self.success_roll_pitch_rad
        )
        if self.task == "square":
            result &= bool(yaw_error[0] <= float(self.success_square_yaw_rad))
        return result

    def preflight(self) -> dict[str, object]:
        """Validate the live state and one policy step without sending a command."""
        state = self.robot.get_state()
        self.actor.reset()
        observation = build_deployment_observation(
            state=state,
            hole_position_m=self.hole_position,
            hole_quaternion_wxyz=self.hole_quaternion,
            processed_wrench=np.zeros(6, dtype=np.float64),
            previous_filtered_action=np.zeros(6, dtype=np.float64),
            task=self.task,
        )
        inference_started = self.clock()
        with torch.inference_mode():
            raw_action = self.actor(observation)[0]
        inference_s = self.clock() - inference_started
        self.actor.reset()
        action_valid = raw_action.shape == (CONTRACT.action_dim,) and bool(
            torch.isfinite(raw_action).all()
        )
        if action_valid:
            action = mask_action(raw_action.clamp(-1.0, 1.0), shape=self.task).numpy()
            target = self._target_pose(state, action)
        else:
            target = state.tcp_pose.copy()
        decision = self.safety.evaluate(
            state=state,
            target_position=target[:3],
            tared_wrench=state.tcp_local_wrench,
            now_s=self.clock(),
        )
        reasons = list(decision.reasons)
        if not action_valid:
            reasons.append("invalid_actor_output")
        if not np.isfinite(target).all() and "non_finite_target" not in reasons:
            reasons.append("non_finite_target")
        return {
            "ready_for_motion": not reasons,
            "task": self.task,
            "robot_rdk_version": self.robot.version,
            "robot_model": getattr(self.robot, "robot_model", None),
            "robot_software_version": getattr(
                self.robot, "robot_software_version", None
            ),
            "tcp_pose": state.tcp_pose.tolist(),
            "tcp_velocity": state.tcp_velocity.tolist(),
            "tcp_local_wrench": state.tcp_local_wrench.tolist(),
            "raw_action": raw_action.tolist(),
            "candidate_target_pose": target.tolist(),
            "inference_s": inference_s,
            "reasons": reasons,
        }

    def run(self, *, max_cycles: int | None = None) -> str:
        self.actor.reset()
        self.previous_action.fill(0.0)
        self.processed_wrench.fill(0.0)
        self.success_streak = 0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        started = self.clock()
        cycle = 0
        result = "timeout"
        peak_force_n = 0.0
        peak_torque_nm = 0.0
        held_after_stop = False
        runtime_error: BaseException | None = None
        hold_error: str | None = None
        try:
            self.collect_tare()
            started = self.clock()
            deadline = started
            with self.log_path.open("a", encoding="utf-8") as stream:
                while self.clock() - started < self.timeout_s:
                    if max_cycles is not None and cycle >= max_cycles:
                        result = "max_cycles"
                        break
                    state = self.robot.get_state()
                    now = self.clock()
                    schedule_lag_s = max(0.0, now - deadline)
                    dropped_frames = int(schedule_lag_s // self.period_s)
                    if dropped_frames:
                        deadline = now
                    raw_tared = state.tcp_local_wrench - self.tare
                    peak_force_n = max(
                        peak_force_n, float(np.linalg.norm(raw_tared[:3]))
                    )
                    peak_torque_nm = max(
                        peak_torque_nm, float(np.linalg.norm(raw_tared[3:]))
                    )
                    processed = self._process_wrench(state.tcp_local_wrench)
                    observation = build_deployment_observation(
                        state=state,
                        hole_position_m=self.hole_position,
                        hole_quaternion_wxyz=self.hole_quaternion,
                        processed_wrench=processed,
                        previous_filtered_action=self.previous_action,
                        task=self.task,
                    )
                    inference_started = self.clock()
                    with torch.inference_mode():
                        raw_action = self.actor(observation)[0]
                    inference_s = self.clock() - inference_started
                    action_limit_reasons: list[str] = []
                    action_valid = raw_action.shape == (CONTRACT.action_dim,) and bool(
                        torch.isfinite(raw_action).all()
                    )
                    if not action_valid:
                        action_limit_reasons.append("invalid_actor_output")
                        masked_action = np.zeros(CONTRACT.action_dim, dtype=np.float64)
                        action = self.previous_action.copy()
                        target = state.tcp_pose.copy()
                        decision = SafetyDecision(
                            stop=True,
                            reasons=("invalid_actor_output",),
                            target_position=np.asarray(state.tcp_pose[:3]).copy(),
                        )
                    else:
                        if bool(torch.any(raw_action.abs() > 1.0)):
                            action_limit_reasons.append("normalized_action_clip")
                        if self.task == "circle" and abs(float(raw_action[5])) > 0.0:
                            action_limit_reasons.append("circle_yaw_mask")
                        masked_action = mask_action(
                            raw_action.clamp(-1.0, 1.0), shape=self.task
                        ).numpy()
                        action = (
                            CONTRACT.action_ema_alpha * masked_action
                            + (1.0 - CONTRACT.action_ema_alpha)
                            * self.previous_action
                        )
                        self.previous_action = action
                        target = self._target_pose(state, action)
                        decision = self.safety.evaluate(
                            state=state,
                            target_position=(
                                target[:3]
                                if np.isfinite(target).all()
                                else np.full(3, np.nan)
                            ),
                            tared_wrench=raw_tared,
                            now_s=self.clock(),
                        )
                        target[:3] = decision.target_position
                    if decision.stop:
                        self.robot.hold_current_pose()
                        held_after_stop = True
                        result = decision.reasons[0]
                    else:
                        self.robot.send_target_pose(target)
                    success_now = not decision.stop and self._estimated_success(state)
                    self.success_streak = self.success_streak + 1 if success_now else 0
                    row = {
                        "time_s": now - started,
                        "tcp_pose": state.tcp_pose.tolist(),
                        "tcp_velocity": state.tcp_velocity.tolist(),
                        "raw_wrench": state.tcp_local_wrench.tolist(),
                        "processed_wrench": processed.tolist(),
                        "actor_wrench_tcp_local": observation[0, 13:19].tolist(),
                        "raw_action": raw_action.tolist(),
                        "masked_action": masked_action.tolist(),
                        "action": action.tolist(),
                        "target_pose": target.tolist(),
                        "limit_reasons": action_limit_reasons
                        + list(decision.reasons),
                        "inference_s": inference_s,
                        "schedule_lag_s": schedule_lag_s,
                        "dropped_frames": dropped_frames,
                        "success": self.success_streak >= CONTRACT.success_hold_steps,
                        "safety_stop": decision.stop,
                    }
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    stream.flush()
                    if decision.stop:
                        break
                    if self.success_streak >= CONTRACT.success_hold_steps:
                        result = "success"
                        break
                    cycle += 1
                    deadline += self.period_s
                    remaining = deadline - self.clock()
                    if remaining > 0.0:
                        self.sleeper(remaining)
        except BaseException as error:
            runtime_error = error
            result = "interrupted" if isinstance(error, KeyboardInterrupt) else "runtime_error"
            raise
        finally:
            if not held_after_stop:
                try:
                    self.robot.hold_current_pose()
                except Exception as error:  # pragma: no cover - hardware recovery path
                    hold_error = f"{type(error).__name__}: {error}"
            elapsed_s = self.clock() - started
            self.last_summary = {
                "result": result,
                "success": result == "success",
                "failure_reason": None if result == "success" else result,
                "runtime_error": (
                    None
                    if runtime_error is None
                    else f"{type(runtime_error).__name__}: {runtime_error}"
                ),
                "hold_error": hold_error,
                "elapsed_s": elapsed_s,
                "cycles": cycle,
                "peak_force_n": peak_force_n,
                "peak_torque_nm": peak_torque_nm,
                "log_path": str(self.log_path),
            }
            self.log_path.with_suffix(".summary.json").write_text(
                json.dumps(self.last_summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return result


__all__ = [
    "RobotInterface",
    "RobotState",
    "SafetyDecision",
    "Sim2RealController",
    "Sim2RealSafety",
    "build_deployment_observation",
    "configure_deployment_cpu",
    "load_deployment_actor",
]
