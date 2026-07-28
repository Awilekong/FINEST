import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import hydra
from omegaconf import DictConfig, OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from benchmark.console import console
from envs.tasks.insertion import cpu_contract as assembly_env
from envs.rl.sb3.config import structure_single_arm_config
from envs.tasks import BackendId, create_cpu_environment, resolve_task


METRIC_KEYS = (
    "succeed",
    "is_success",
    "reward",
    "keypoint_dist",
    "tip_to_socket_xy",
    "tip_to_socket_z",
    "root_to_socket_xy",
    "root_to_socket_z",
    "peg_tilt_deg",
    "peg_angvel_norm",
    "peg_qacc_max",
    "pinch_to_grasp_dist",
    "finger_peg_max_penetration",
    "hand_socket_max_penetration",
    "peg_socket_max_penetration",
    "peg_table_max_penetration",
    "contact_count",
    "arm_tau_norm",
    "arm_tau_max_abs",
    "arm_tau_saturation_frac",
    "action_norm",
    "action_delta_norm",
    "step_wall_time",
    "mujoco_warning",
)

RAW_FIELDNAMES = (
    "phase",
    "config_id",
    "controller_mode",
    "controller_preset",
    "gripper_hold_width",
    "gripper_stiffness",
    "gripper_damping",
    "gripper_force_limit",
    "physics_profile",
    "seed",
    "episode",
    "policy",
    "step",
    "terminated",
    "truncated",
    "step_reward",
    *METRIC_KEYS,
)

SUMMARY_FIELDNAMES = (
    "phase",
    "config_id",
    "controller_mode",
    "controller_preset",
    "gripper_hold_width",
    "gripper_stiffness",
    "gripper_damping",
    "gripper_force_limit",
    "physics_profile",
    "rows",
    "reward_sum",
    "success_step_count",
    "keypoint_dist_min",
    "root_to_socket_xy_min",
    "root_to_socket_z_abs_min",
    "pinch_to_grasp_dist_p95",
    "finger_peg_max_penetration_p95",
    "hand_socket_max_penetration_p95",
    "peg_socket_max_penetration_p95",
    "peg_table_max_penetration_p95",
    "peg_tilt_deg_p95",
    "peg_qacc_max_p95",
    "arm_tau_saturation_frac_mean",
    "step_wall_time_p95",
    "mujoco_warning_any",
    "reject_reason",
    "score",
)

GRIPPER_DRIVE_CANDIDATES = (
    (7500.0, 173.0, 40.0),
    (7500.0, 173.0, 30.0),
    (5000.0, 140.0, 30.0),
    (7500.0, 250.0, 40.0),
)
GRIPPER_HOLD_WIDTHS = (0.0, 0.006, 0.009, 0.0105, 0.0115, 0.0125)
PHYSICS_PROFILES = ("current", "noslip10", "soft_contact")


def _parse_csv(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return tuple(value)


def _parse_int_csv(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _make_env(config: dict[str, Any], seed: int):
    return create_cpu_environment(
        resolve_task("regular_insert", None, BackendId.CPU_SB3),
        policy_mode=True,
        render_mode="rgb_array",
        seed=seed,
        camera_keys=("front",),
        controller_mode=config["controller_mode"],
        controller_preset=config["controller_preset"],
        gripper_hold_width=config["gripper_hold_width"],
        gripper_stiffness=config["gripper_stiffness"],
        gripper_damping=config["gripper_damping"],
        gripper_force_limit=config["gripper_force_limit"],
        physics_profile=config["physics_profile"],
        safety_profile=config.get("safety_profile", "current"),
        held_peg_mass=config.get("held_peg_mass"),
        randomization_config=config.get("randomization_config"),
        observation_noise_config=config.get("observation_noise_config"),
        tacinsert_observation_config=config.get("tacinsert_observation_config"),
        wrist_wrench_config=config.get("wrist_wrench_config"),
        reward_config=config.get("reward_config"),
    )


def _base(env):
    return getattr(env, "unwrapped", env)


def _scripted_insert_action(env, step: int, steps: int) -> np.ndarray:
    base = _base(env)
    target_rel_z = float(assembly_env._RL_PEG_GRASP_LOCAL[2] - base._socket_top_local_z)
    approach_rel_z = max(0.060, target_rel_z + assembly_env._RL_SOCKET_HEIGHT)
    descend_start = max(1, int(0.25 * steps))
    descend_end = max(descend_start + 1, int(0.80 * steps))
    if step < descend_start:
        rel_z = approach_rel_z
    elif step < descend_end:
        alpha = (step - descend_start) / float(descend_end - descend_start)
        rel_z = approach_rel_z * (1.0 - alpha) + target_rel_z * alpha
    else:
        rel_z = target_rel_z
    fingertip_pos = base.data.site_xpos[base.pinch_site_id].copy()
    target_pos = base._fixed_pos_obs_frame.copy()
    target_pos[2] += rel_z
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[:3] = np.clip(
        (target_pos - fingertip_pos) / assembly_env._RL_POS_ACTION_THRESHOLD,
        -1.0,
        1.0,
    )
    return action


def _action_for_policy(
    env, policy: str, step: int, steps: int, rng: np.random.RandomState
) -> np.ndarray:
    if policy == "zero":
        return np.zeros(env.action_space.shape, dtype=np.float32)
    if policy == "random":
        return rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
    if policy == "scripted":
        return _scripted_insert_action(env, step, steps)
    raise ValueError(
        f"Unsupported policy={policy!r}; expected zero, random, or scripted."
    )


def _config_id(phase: str, index: int, config: dict[str, Any]) -> str:
    mode = config["controller_mode"].replace("_", "")
    preset = config["controller_preset"].replace("_", "")
    profile = config["physics_profile"].replace("_", "")
    width_mm = int(round(1000.0 * float(config["gripper_hold_width"])))
    return f"{phase}_{index:03d}_{mode}_{preset}_w{width_mm}_{profile}"


def _base_config(
    phase: str,
    index: int,
    *,
    controller_mode: str,
    controller_preset: str,
    gripper_hold_width: float = 0.0,
    gripper_stiffness: float = assembly_env._RL_GRIPPER_STIFFNESS,
    gripper_damping: float = assembly_env._RL_GRIPPER_DAMPING,
    gripper_force_limit: float = assembly_env._RL_GRIPPER_FORCE_LIMIT,
    physics_profile: str = "current",
) -> dict[str, Any]:
    config = {
        "phase": phase,
        "controller_mode": controller_mode,
        "controller_preset": controller_preset,
        "gripper_hold_width": float(gripper_hold_width),
        "gripper_stiffness": float(gripper_stiffness),
        "gripper_damping": float(gripper_damping),
        "gripper_force_limit": float(gripper_force_limit),
        "physics_profile": physics_profile,
    }
    config["config_id"] = _config_id(phase, index, config)
    return config


def _phase_a_configs() -> list[dict[str, Any]]:
    pairs = (
        ("mujoco_opspace", "current"),
        ("mujoco_opspace", "isaaclab_default"),
        ("isaaclab_jt", "current"),
        ("isaaclab_jt", "isaaclab_default"),
    )
    return [
        _base_config("A", idx, controller_mode=mode, controller_preset=preset)
        for idx, (mode, preset) in enumerate(pairs)
    ]


def _select_top_configs(
    summary_rows: list[dict[str, Any]], count: int = 2
) -> list[dict[str, Any]]:
    accepted = [row for row in summary_rows if not row.get("reject_reason")]
    candidates = accepted or summary_rows
    ordered = sorted(
        candidates, key=lambda row: float(row.get("score", "-inf")), reverse=True
    )
    configs = []
    seen = set()
    for row in ordered:
        key = (
            row["controller_mode"],
            row["controller_preset"],
            float(row["gripper_hold_width"]),
            float(row["gripper_stiffness"]),
            float(row["gripper_damping"]),
            float(row["gripper_force_limit"]),
            row["physics_profile"],
        )
        if key in seen:
            continue
        seen.add(key)
        configs.append(
            {
                "controller_mode": row["controller_mode"],
                "controller_preset": row["controller_preset"],
                "gripper_hold_width": float(row["gripper_hold_width"]),
                "gripper_stiffness": float(row["gripper_stiffness"]),
                "gripper_damping": float(row["gripper_damping"]),
                "gripper_force_limit": float(row["gripper_force_limit"]),
                "physics_profile": row["physics_profile"],
            }
        )
        if len(configs) >= count:
            break
    if not configs:
        configs.append(
            {
                "controller_mode": "mujoco_opspace",
                "controller_preset": "current",
                "gripper_hold_width": 0.0,
                "gripper_stiffness": assembly_env._RL_GRIPPER_STIFFNESS,
                "gripper_damping": assembly_env._RL_GRIPPER_DAMPING,
                "gripper_force_limit": assembly_env._RL_GRIPPER_FORCE_LIMIT,
                "physics_profile": "current",
            }
        )
    return configs


def _phase_b_configs(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    roots = _select_top_configs(summary_rows, count=2)
    roots.append(
        {
            "controller_mode": "mujoco_opspace",
            "controller_preset": "current",
            "gripper_hold_width": 0.0,
            "gripper_stiffness": assembly_env._RL_GRIPPER_STIFFNESS,
            "gripper_damping": assembly_env._RL_GRIPPER_DAMPING,
            "gripper_force_limit": assembly_env._RL_GRIPPER_FORCE_LIMIT,
            "physics_profile": "current",
        }
    )
    configs = []
    seen = set()
    for root in roots:
        for width in GRIPPER_HOLD_WIDTHS:
            key = (root["controller_mode"], root["controller_preset"], width)
            if key in seen:
                continue
            seen.add(key)
            cfg = dict(root)
            cfg["gripper_hold_width"] = width
            configs.append(_base_config("B", len(configs), **cfg))
    return configs


def _phase_c_configs(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    roots = _select_top_configs(summary_rows, count=2)
    configs = []
    for root in roots:
        for stiffness, damping, force_limit in GRIPPER_DRIVE_CANDIDATES:
            cfg = dict(root)
            cfg.update(
                {
                    "gripper_stiffness": stiffness,
                    "gripper_damping": damping,
                    "gripper_force_limit": force_limit,
                }
            )
            configs.append(_base_config("C", len(configs), **cfg))
    return configs


def _phase_d_configs(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    roots = _select_top_configs(summary_rows, count=2)
    configs = []
    for root in roots:
        for profile in PHYSICS_PROFILES:
            cfg = dict(root)
            cfg["physics_profile"] = profile
            configs.append(_base_config("D", len(configs), **cfg))
    return configs


def _row_from_info(
    config: dict[str, Any],
    seed: int,
    episode: int,
    policy: str,
    step: int,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "phase": config["phase"],
        "config_id": config["config_id"],
        "controller_mode": config["controller_mode"],
        "controller_preset": config["controller_preset"],
        "gripper_hold_width": config["gripper_hold_width"],
        "gripper_stiffness": config["gripper_stiffness"],
        "gripper_damping": config["gripper_damping"],
        "gripper_force_limit": config["gripper_force_limit"],
        "physics_profile": config["physics_profile"],
        "seed": seed,
        "episode": episode,
        "policy": policy,
        "step": step,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "step_reward": float(reward),
    }
    for key in METRIC_KEYS:
        value = info.get(key, np.nan)
        if isinstance(value, (bool, np.bool_)):
            row[key] = bool(value)
        elif isinstance(value, str):
            row[key] = value
        else:
            row[key] = float(value)
    return row


def _run_rollouts_for_config(
    config: dict[str, Any],
    *,
    seeds: Sequence[int],
    episodes: int,
    steps: int,
    policies: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        env = _make_env(config, seed)
        try:
            for episode in range(episodes):
                for policy_index, policy in enumerate(policies):
                    env.reset(seed=seed + episode)
                    if policy_index > 0:
                        rng = np.random.RandomState(
                            seed + 1000 * policy_index + episode
                        )
                    for step in range(steps):
                        action = _action_for_policy(env, policy, step, steps, rng)
                        _, reward, terminated, truncated, info = env.step(action)
                        rows.append(
                            _row_from_info(
                                config,
                                seed,
                                episode,
                                policy,
                                step,
                                reward,
                                terminated,
                                truncated,
                                info,
                            )
                        )
                        if terminated or truncated:
                            break
        finally:
            env.close()
    return rows


def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float_array(rows: Sequence[dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        try:
            raw_value = row[key]
            if isinstance(raw_value, str):
                normalized = raw_value.strip().lower()
                if normalized == "true":
                    values.append(1.0)
                    continue
                if normalized == "false":
                    values.append(0.0)
                    continue
            values.append(float(raw_value))
        except Exception:
            pass
    return np.asarray(values, dtype=np.float64)


def _percentile(rows: Sequence[dict[str, Any]], key: str, percentile: float) -> float:
    values = _float_array(rows, key)
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, percentile))


def _minimum(rows: Sequence[dict[str, Any]], key: str, absolute: bool = False) -> float:
    values = _float_array(rows, key)
    if values.size == 0:
        return float("nan")
    if absolute:
        values = np.abs(values)
    return float(np.min(values))


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float:
    values = _float_array(rows, key)
    if values.size == 0:
        return float("nan")
    return float(np.mean(values))


def _reject_reason(summary: dict[str, Any], baseline_wall_time: float) -> str:
    if bool(summary["mujoco_warning_any"]):
        return "mujoco_warning"
    if float(summary["pinch_to_grasp_dist_p95"]) > 0.02:
        return "grasp_slip"
    if float(summary["hand_socket_max_penetration_p95"]) > 0.002:
        return "hand_socket_penetration"
    wall_limit = (
        baseline_wall_time * 3.0
        if np.isfinite(baseline_wall_time) and baseline_wall_time > 0
        else 0.2
    )
    if float(summary["step_wall_time_p95"]) > max(0.2, wall_limit):
        return "slow_contact"
    return ""


def _score_summary(summary: dict[str, Any]) -> float:
    reward = float(summary["reward_sum"])
    success_bonus = 100.0 * float(summary["success_step_count"])
    penalties = (
        500.0 * float(summary["pinch_to_grasp_dist_p95"])
        + 20000.0 * float(summary["hand_socket_max_penetration_p95"])
        + 10000.0 * float(summary["peg_socket_max_penetration_p95"])
        + 0.02 * float(summary["peg_qacc_max_p95"])
        + 2.0 * float(summary["peg_tilt_deg_p95"])
        + 100.0 * float(summary["arm_tau_saturation_frac_mean"])
        + 20.0 * float(summary["step_wall_time_p95"])
    )
    return float(reward + success_bonus - penalties)


def summarize_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_config: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(row["config_id"], []).append(row)

    summaries: list[dict[str, Any]] = []
    for config_id, config_rows in by_config.items():
        first = config_rows[0]
        summary = {
            "phase": first["phase"],
            "config_id": config_id,
            "controller_mode": first["controller_mode"],
            "controller_preset": first["controller_preset"],
            "gripper_hold_width": float(first["gripper_hold_width"]),
            "gripper_stiffness": float(first["gripper_stiffness"]),
            "gripper_damping": float(first["gripper_damping"]),
            "gripper_force_limit": float(first["gripper_force_limit"]),
            "physics_profile": first["physics_profile"],
            "rows": len(config_rows),
            "reward_sum": float(np.sum(_float_array(config_rows, "step_reward"))),
            "success_step_count": int(np.sum(_float_array(config_rows, "succeed"))),
            "keypoint_dist_min": _minimum(config_rows, "keypoint_dist"),
            "root_to_socket_xy_min": _minimum(config_rows, "root_to_socket_xy"),
            "root_to_socket_z_abs_min": _minimum(
                config_rows, "root_to_socket_z", absolute=True
            ),
            "pinch_to_grasp_dist_p95": _percentile(
                config_rows, "pinch_to_grasp_dist", 95.0
            ),
            "finger_peg_max_penetration_p95": _percentile(
                config_rows, "finger_peg_max_penetration", 95.0
            ),
            "hand_socket_max_penetration_p95": _percentile(
                config_rows, "hand_socket_max_penetration", 95.0
            ),
            "peg_socket_max_penetration_p95": _percentile(
                config_rows, "peg_socket_max_penetration", 95.0
            ),
            "peg_table_max_penetration_p95": _percentile(
                config_rows, "peg_table_max_penetration", 95.0
            ),
            "peg_tilt_deg_p95": _percentile(config_rows, "peg_tilt_deg", 95.0),
            "peg_qacc_max_p95": _percentile(config_rows, "peg_qacc_max", 95.0),
            "arm_tau_saturation_frac_mean": _mean(
                config_rows, "arm_tau_saturation_frac"
            ),
            "step_wall_time_p95": _percentile(config_rows, "step_wall_time", 95.0),
            "mujoco_warning_any": any(
                str(row.get("mujoco_warning", "False")) == "True" for row in config_rows
            ),
            "reject_reason": "",
            "score": 0.0,
        }
        summary["score"] = _score_summary(summary)
        summaries.append(summary)

    baseline_wall = float("nan")
    for summary in summaries:
        if (
            summary["controller_mode"] == "mujoco_opspace"
            and summary["controller_preset"] == "current"
            and float(summary["gripper_hold_width"]) == 0.0
            and summary["physics_profile"] == "current"
        ):
            baseline_wall = float(summary["step_wall_time_p95"])
            break
    for summary in summaries:
        summary["reject_reason"] = _reject_reason(summary, baseline_wall)
    return sorted(summaries, key=lambda row: float(row["score"]), reverse=True)


def _load_all_raw_rows(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_dir = output_dir / "raw"
    if not raw_dir.is_dir():
        return rows
    for path in sorted(raw_dir.glob("phase_*.csv")):
        rows.extend(_read_csv(path))
    return rows


def _write_manifest(
    output_dir: Path, args: SimpleNamespace, phases: Sequence[str], started_at: str
) -> dict[str, Any]:
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    manifest = {
        "started_at": started_at,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "phases": list(phases),
        "args": serializable_args,
    }
    path = output_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def _format_float(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except Exception:
        return str(value)


def _write_process_doc(
    doc_path: Path, manifest: dict[str, Any], summaries: Sequence[dict[str, Any]]
) -> None:
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    by_phase: dict[str, list[dict[str, Any]]] = {}
    for row in summaries:
        by_phase.setdefault(row["phase"], []).append(row)

    lines = [
        "# 单臂插孔 Controller/参数诊断过程文档",
        "",
        f"- 更新时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- Git commit：`{manifest.get('git_commit', 'unknown')}`",
        f"- 输出目录：`{manifest['args'].get('output_dir')}`",
        f"- 计划阶段：{', '.join(manifest.get('phases', []))}",
        "- 执行方式：默认串行运行，减少 MuJoCo/EGL 接触诊断中的额外不确定性。",
        "",
        "## 总体结论草稿",
        "",
    ]
    accepted = [row for row in summaries if not row.get("reject_reason")]
    if summaries:
        best = accepted[0] if accepted else summaries[0]
        lines.extend(
            [
                f"- 当前最高分配置：`{best['config_id']}`，score={_format_float(best['score'])}。",
                f"- controller：`{best['controller_mode']}`，preset：`{best['controller_preset']}`，physics：`{best['physics_profile']}`。",
                f"- gripper hold width：{_format_float(best['gripper_hold_width'])} m，drive=({_format_float(best['gripper_stiffness'])}, {_format_float(best['gripper_damping'])}, {_format_float(best['gripper_force_limit'])})。",
            ]
        )
    else:
        lines.append("- 还没有完成任何配置。")

    for phase in sorted(by_phase):
        rows = sorted(
            by_phase[phase], key=lambda row: float(row["score"]), reverse=True
        )
        lines.extend(
            [
                "",
                f"## 阶段 {phase}",
                "",
                "| rank | config | reject | score | reward | success_steps | pinch_p95 | hand_socket_pen_p95 | peg_qacc_p95 | wall_p95 |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rank, row in enumerate(rows[:12], start=1):
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(rank),
                        f"`{row['config_id']}`",
                        str(row.get("reject_reason", "")),
                        _format_float(row["score"]),
                        _format_float(row["reward_sum"]),
                        str(row["success_step_count"]),
                        _format_float(row["pinch_to_grasp_dist_p95"]),
                        _format_float(row["hand_socket_max_penetration_p95"]),
                        _format_float(row["peg_qacc_max_p95"]),
                        _format_float(row["step_wall_time_p95"]),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## 判读规则",
            "",
            "- 如果同一参数下切换 controller 带来主要改善，则优先判为 controller 控制律问题。",
            "- 如果同一 controller 下 gripper/gain 改动带来主要改善，则优先判为参数问题。",
            "- 如果 physics profile 显著降低 qacc、穿透或 step wall-time，则优先判为接触/solver 问题。",
            "- reject reason 为空的配置才进入最终候选。",
            "",
        ]
    )
    doc_path.write_text("\n".join(lines), encoding="utf-8")


def _write_phase_outputs(
    output_dir: Path, phase: str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    raw_path = output_dir / "raw" / f"phase_{phase}.csv"
    _write_csv(raw_path, RAW_FIELDNAMES, rows)
    all_rows = _load_all_raw_rows(output_dir)
    summaries = summarize_rows(all_rows)
    _write_csv(output_dir / "summary.csv", SUMMARY_FIELDNAMES, summaries)
    return summaries


def _phase_configs(phase: str, summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if phase == "A":
        return _phase_a_configs()
    if phase == "B":
        return _phase_b_configs(summaries)
    if phase == "C":
        return _phase_c_configs(summaries)
    if phase == "D":
        return _phase_d_configs(summaries)
    return []


def _run_phase(
    output_dir: Path,
    phase: str,
    configs: Sequence[dict[str, Any]],
    *,
    seeds: Sequence[int],
    episodes: int,
    steps: int,
    policies: Sequence[str],
    deadline: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config in configs:
        if time.time() >= deadline:
            break
        try:
            rows.extend(
                _run_rollouts_for_config(
                    config,
                    seeds=seeds,
                    episodes=episodes,
                    steps=steps,
                    policies=policies,
                )
            )
        except Exception as exc:
            rows.append(
                {
                    "phase": phase,
                    "config_id": config["config_id"],
                    "controller_mode": config["controller_mode"],
                    "controller_preset": config["controller_preset"],
                    "gripper_hold_width": config["gripper_hold_width"],
                    "gripper_stiffness": config["gripper_stiffness"],
                    "gripper_damping": config["gripper_damping"],
                    "gripper_force_limit": config["gripper_force_limit"],
                    "physics_profile": config["physics_profile"],
                    "seed": -1,
                    "episode": -1,
                    "policy": "exception",
                    "step": -1,
                    "terminated": True,
                    "truncated": False,
                    "step_reward": 0.0,
                    **{key: np.nan for key in METRIC_KEYS},
                    "mujoco_warning": True,
                }
            )
            console.print(
                f"[diagnostics] {config['config_id']} failed: {exc}", style="error"
            )
    return rows


def _run_phase_e(
    output_dir: Path,
    summaries: list[dict[str, Any]],
    args: SimpleNamespace,
    deadline: float,
) -> None:
    if time.time() >= deadline:
        return
    from envs.rl.sb3.eval import evaluate_checkpoint
    from envs.rl.sb3.train import train
    from envs.rl.sb3.config import compose_single_arm_config

    candidates = _select_top_configs(summaries, count=args.phase_e_candidates)
    train_root = output_dir / "phase_E_training"
    train_root.mkdir(parents=True, exist_ok=True)
    for index, config in enumerate(candidates):
        if time.time() >= deadline:
            break
        run_dir = train_root / f"candidate_{index:02d}"
        train_cfg = compose_single_arm_config("train")
        train_cfg.run.dir = str(run_dir)
        train_cfg.training.total_timesteps = args.phase_e_timesteps
        train_cfg.training.max_total_timesteps = args.phase_e_timesteps
        train_cfg.training.num_envs = args.phase_e_num_envs
        train_cfg.training.device = args.phase_e_device
        train_cfg.training.vec_env = args.phase_e_vec_env
        train_cfg.algorithm.n_steps = args.phase_e_n_steps
        train_cfg.algorithm.batch_size = args.phase_e_batch_size
        for key, value in args.environment_config.items():
            OmegaConf.update(train_cfg.environment, key, value, merge=True)
        train_cfg.environment.controller_mode = config["controller_mode"]
        train_cfg.environment.controller_preset = config["controller_preset"]
        train_cfg.environment.gripper_hold_width = config["gripper_hold_width"]
        train_cfg.environment.gripper_stiffness = config["gripper_stiffness"]
        train_cfg.environment.gripper_damping = config["gripper_damping"]
        train_cfg.environment.gripper_force_limit = config["gripper_force_limit"]
        train_cfg.environment.physics_profile = config["physics_profile"]
        train_cfg.eval_video.enabled = False
        train_cfg.wandb.mode = "disabled"
        train(train_cfg)
        evaluate_checkpoint(
            run_dir=run_dir,
            output_dir=run_dir / "eval",
            episodes=args.phase_e_eval_episodes,
            max_steps=args.phase_e_eval_steps,
            compare_random=True,
            cameras=("front", "wrist"),
            seed=args.phase_e_eval_seed + index,
            device=args.phase_e_device,
        )


def _run_diagnostics(args: SimpleNamespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc_path = args.doc_path or args.output_dir / "process.md"
    phases = tuple(phase.upper() for phase in _parse_csv(args.phases))
    seeds = _parse_int_csv(args.seeds)
    policies = _parse_csv(args.policies)
    started_at = datetime.now().isoformat(timespec="seconds")
    deadline = time.time() + max(0.001, args.max_hours) * 3600.0
    manifest = _write_manifest(args.output_dir, args, phases, started_at)

    summaries = (
        summarize_rows(_load_all_raw_rows(args.output_dir)) if args.resume else []
    )
    _write_process_doc(doc_path, manifest, summaries)
    for phase in phases:
        if phase == "E":
            _run_phase_e(args.output_dir, summaries, args, deadline)
            manifest = _write_manifest(args.output_dir, args, phases, started_at)
            _write_process_doc(doc_path, manifest, summaries)
            continue
        if phase not in {"A", "B", "C", "D"}:
            raise ValueError(f"Unsupported phase={phase!r}; expected A, B, C, D, or E.")
        raw_path = args.output_dir / "raw" / f"phase_{phase}.csv"
        if args.resume and raw_path.is_file():
            summaries = summarize_rows(_load_all_raw_rows(args.output_dir))
            _write_csv(args.output_dir / "summary.csv", SUMMARY_FIELDNAMES, summaries)
            _write_process_doc(doc_path, manifest, summaries)
            continue
        configs = _phase_configs(phase, summaries)
        for config in configs:
            config.update(
                safety_profile=args.environment_config["safety_profile"],
                held_peg_mass=args.environment_config["held_peg_mass"],
                randomization_config=args.environment_config["randomization"],
                observation_noise_config=args.environment_config["observation_noise"],
                tacinsert_observation_config=args.environment_config[
                    "tacinsert_observation"
                ],
                wrist_wrench_config=args.environment_config["wrist_wrench"],
                reward_config=args.environment_config["reward"],
            )
        rows = _run_phase(
            args.output_dir,
            phase,
            configs,
            seeds=seeds,
            episodes=args.episodes,
            steps=args.steps,
            policies=policies,
            deadline=deadline,
        )
        summaries = _write_phase_outputs(args.output_dir, phase, rows)
        manifest = _write_manifest(args.output_dir, args, phases, started_at)
        _write_process_doc(doc_path, manifest, summaries)
        if time.time() >= deadline:
            break
    return args.output_dir


def run_diagnostics(cfg: DictConfig) -> Path:
    options = cfg.diagnostics
    phase_e = cfg.phase_e_train
    args = SimpleNamespace(
        output_dir=Path(options.output_dir),
        doc_path=Path(options.doc_path) if options.doc_path else None,
        phases=tuple(options.phases),
        episodes=int(options.episodes),
        steps=int(options.steps),
        seeds=",".join(str(value) for value in options.seeds),
        policies=tuple(options.policies),
        parallel_workers=int(options.parallel_workers),
        max_hours=float(options.max_hours),
        resume=bool(options.resume),
        phase_e_candidates=int(options.phase_e_candidates),
        phase_e_timesteps=int(phase_e.total_timesteps),
        phase_e_num_envs=int(phase_e.num_envs),
        phase_e_n_steps=int(phase_e.n_steps),
        phase_e_batch_size=int(phase_e.batch_size),
        phase_e_vec_env=str(phase_e.vec_env),
        phase_e_device=str(phase_e.device),
        phase_e_eval_episodes=int(options.phase_e_eval_episodes),
        phase_e_eval_steps=int(options.phase_e_eval_steps),
        phase_e_eval_seed=int(options.phase_e_eval_seed),
        environment_config=OmegaConf.to_container(cfg.environment, resolve=True),
    )
    return _run_diagnostics(args)


@hydra.main(
    version_base="1.3",
    config_path="../../task_config/regular_insert/sb3/default",
    config_name="eval",
)
def main(cfg: DictConfig) -> None:
    run_diagnostics(structure_single_arm_config("eval", cfg))


if __name__ == "__main__":
    main()
