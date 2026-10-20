from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mediapy
import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from PIL import Image, ImageDraw, ImageFont
from envs.rl.mjlab.config import (
    TASK_EPISODE_STEPS,
    VIDEO_DEVICE,
    VIDEO_EPISODES,
    VIDEO_SEED,
    task_config,
)
from envs.rl.mjlab.env import (
    ForceBenchManagerBasedRlEnv,
    make_single_arm_insert_env_cfg,
)
from envs.rl.mjlab.inference import MjlabInferencePolicy
from envs.rl.mjlab.eval import (
    _checkpoint_step,
    _load_training_params,
    _resolve_checkpoint,
)


_CAMERA_ALIASES = {
    "front": "front",
    "wrist": "handcam_rgb",
}

_SNAP_FIT_TASK_ID = "snap_fit_insert"
_SNAP_FIT_EPISODE_FLAG_KEYS = (
    "seat_reached",
    "left_latched",
    "right_latched",
    "both_latched",
    "analytical_drop_detected",
    "measured_drop_detected",
    "retention_complete",
    "damaged",
    "released",
)
_TERMINAL_FRAME_STORE_KEYS = (
    "terminal_camera_frames",
    "terminal_frames",
    "terminal_rgb",
)


def _diagnostic_scalar(
    diagnostics: Mapping[str, Any],
    key: str,
    index: int,
) -> float:
    value = diagnostics[key]
    if isinstance(value, torch.Tensor):
        return float(value[index].item())
    return float(value[index])


def _snap_fit_phase(diagnostics: Mapping[str, Any]) -> str:
    if bool(diagnostics["damaged"]):
        return "DAMAGED"
    if bool(diagnostics["released"]):
        return "RELEASED"
    if bool(diagnostics["strict_success"]):
        return "QUALIFIED"
    if (
        float(diagnostics["retention_dwell_fraction"]) > 0.0
        or float(diagnostics["modeled_retention_force_n"]) > 1.0e-6
        or (
            bool(diagnostics["seat_reached"])
            and bool(diagnostics["left_latched"])
            and bool(diagnostics["right_latched"])
            and float(diagnostics["measured_tensile_force_n"]) > 1.0e-6
        )
    ):
        return "RETENTION"
    if bool(diagnostics["seat_reached"]):
        return "SEATED"
    if bool(diagnostics["left_latched"]) and bool(diagnostics["right_latched"]):
        return "BOTH LATCHED"
    if bool(diagnostics["left_latched"]) or bool(diagnostics["right_latched"]):
        return "LATCHING"
    if float(diagnostics["depth_mm"]) >= 0.0:
        return "INSERTION"
    return "APPROACH"


def _snap_fit_frame_diagnostics(
    diagnostics: Mapping[str, Any],
    *,
    index: int,
    strict_success: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "depth_mm": 1_000.0
        * _diagnostic_scalar(diagnostics, "snap_fit_depth_m", index),
        "measured_axial_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_measured_force_n",
            index,
        ),
        "signed_measured_axial_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_signed_measured_axial_force_n",
            index,
        ),
        "measured_compressive_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_compressive_measured_force_n",
            index,
        ),
        "left_latched": (
            _diagnostic_scalar(diagnostics, "snap_fit_left_latched", index) > 0.5
        ),
        "right_latched": (
            _diagnostic_scalar(diagnostics, "snap_fit_right_latched", index) > 0.5
        ),
        "analytical_drop_detected": (
            _diagnostic_scalar(
                diagnostics,
                "snap_fit_force_drop_detected",
                index,
            )
            > 0.5
        ),
        "measured_drop_detected": (
            _diagnostic_scalar(
                diagnostics,
                "snap_fit_measured_force_drop_detected",
                index,
            )
            > 0.5
        ),
        "retention_dwell_fraction": float(
            np.clip(
                _diagnostic_scalar(
                    diagnostics,
                    "snap_fit_retention_dwell_fraction",
                    index,
                ),
                0.0,
                1.0,
            )
        ),
        "modeled_retention_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_retention_force_n",
            index,
        ),
        "damaged": (_diagnostic_scalar(diagnostics, "snap_fit_damaged", index) > 0.5),
        "released": (_diagnostic_scalar(diagnostics, "snap_fit_released", index) > 0.5),
        "seat_reached": (
            _diagnostic_scalar(diagnostics, "snap_fit_seat_reached", index) > 0.5
        ),
        "snap_loading_peak_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_snap_loading_peak_force_n",
            index,
        ),
        "global_measured_peak_force_n": _diagnostic_scalar(
            diagnostics,
            "snap_fit_measured_peak_force_n",
            index,
        ),
        "strict_success": bool(strict_success),
    }
    result["measured_tensile_force_n"] = max(
        float(result["signed_measured_axial_force_n"]),
        0.0,
    )
    result["phase"] = _snap_fit_phase(result)
    return result


def _snap_fit_overlay_lines(diagnostics: Mapping[str, Any]) -> tuple[str, ...]:
    def flag(value: Any) -> str:
        return "1" if bool(value) else "0"

    return (
        f"PHASE {diagnostics['phase']} | DEPTH {diagnostics['depth_mm']:.1f} mm",
        "MEAS COMP "
        f"{diagnostics['measured_compressive_force_n']:.2f} N | "
        f"TENS {diagnostics['measured_tensile_force_n']:.2f} N",
        "LATCH "
        f"L{flag(diagnostics['left_latched'])} "
        f"R{flag(diagnostics['right_latched'])} | "
        f"SNAP PEAK {diagnostics['snap_loading_peak_force_n']:.2f} N",
        "DROP ANALYTIC "
        f"{flag(diagnostics['analytical_drop_detected'])} | "
        f"MEASURED {flag(diagnostics['measured_drop_detected'])}",
        f"RETENTION {100.0 * diagnostics['retention_dwell_fraction']:.0f}% | "
        f"MODEL {diagnostics['modeled_retention_force_n']:.2f} N",
        "SAFETY "
        f"DAMAGE {flag(diagnostics['damaged'])} | "
        f"RELEASE {flag(diagnostics['released'])}",
        f"STRICT SUCCESS {'YES' if diagnostics['strict_success'] else 'NO'}",
    )


def _annotate_snap_fit_frame(
    frame: Any,
    diagnostics: Mapping[str, Any],
) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            "snap-fit video annotation requires an HxWx3 RGB frame, got "
            f"shape={array.shape}"
        )
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    image = Image.fromarray(array, mode="RGB").convert("RGBA")
    font_size = max(12, min(20, round(image.width / 27)))
    font = ImageFont.load_default(size=font_size)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    lines = _snap_fit_overlay_lines(diagnostics)
    line_box = draw.textbbox((0, 0), "Ag", font=font)
    line_height = line_box[3] - line_box[1] + 3
    panel_height = 8 + line_height * len(lines)
    draw.rectangle((0, 0, image.width, panel_height), fill=(0, 0, 0, 190))
    for index, line in enumerate(lines):
        color = (230, 245, 255, 255)
        if index == len(lines) - 1:
            color = (
                (80, 255, 130, 255)
                if diagnostics["strict_success"]
                else (255, 210, 80, 255)
            )
        draw.text((6, 4 + index * line_height), line, font=font, fill=color)
    return np.asarray(Image.alpha_composite(image, overlay).convert("RGB")).copy()


def _new_snap_fit_episode_evidence() -> dict[str, Any]:
    return {
        **{key: False for key in _SNAP_FIT_EPISODE_FLAG_KEYS},
        **{f"ever_{key}": False for key in _SNAP_FIT_EPISODE_FLAG_KEYS},
        "max_retention_dwell_fraction": 0.0,
        "max_snap_loading_peak_force_n": 0.0,
        "max_global_measured_peak_force_n": 0.0,
    }


def _update_snap_fit_episode_evidence(
    evidence: dict[str, Any],
    diagnostics: Mapping[str, Any],
) -> None:
    flags = {
        "seat_reached": diagnostics["seat_reached"],
        "left_latched": diagnostics["left_latched"],
        "right_latched": diagnostics["right_latched"],
        "both_latched": (diagnostics["left_latched"] and diagnostics["right_latched"]),
        "analytical_drop_detected": diagnostics["analytical_drop_detected"],
        "measured_drop_detected": diagnostics["measured_drop_detected"],
        "retention_complete": diagnostics["retention_dwell_fraction"] >= 1.0,
        "damaged": diagnostics["damaged"],
        "released": diagnostics["released"],
    }
    for key, value in flags.items():
        evidence[key] = bool(value)
        evidence[f"ever_{key}"] = bool(evidence[f"ever_{key}"] or value)
    evidence["max_retention_dwell_fraction"] = max(
        float(evidence["max_retention_dwell_fraction"]),
        float(diagnostics["retention_dwell_fraction"]),
    )
    evidence["max_snap_loading_peak_force_n"] = max(
        float(evidence["max_snap_loading_peak_force_n"]),
        float(diagnostics["snap_loading_peak_force_n"]),
    )
    evidence["max_global_measured_peak_force_n"] = max(
        float(evidence["max_global_measured_peak_force_n"]),
        float(diagnostics["global_measured_peak_force_n"]),
    )


def _snap_fit_episode_row(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **{
            f"snap_fit_{key}": bool(evidence[key])
            for key in _SNAP_FIT_EPISODE_FLAG_KEYS
        },
        **{
            f"snap_fit_ever_{key}": bool(evidence[f"ever_{key}"])
            for key in _SNAP_FIT_EPISODE_FLAG_KEYS
        },
        "snap_fit_max_retention_dwell_fraction": float(
            evidence["max_retention_dwell_fraction"]
        ),
        "snap_fit_max_snap_loading_peak_force_n": float(
            evidence["max_snap_loading_peak_force_n"]
        ),
        "snap_fit_max_global_measured_peak_force_n": float(
            evidence["max_global_measured_peak_force_n"]
        ),
    }


def _snap_fit_summary_fields(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in _SNAP_FIT_EPISODE_FLAG_KEYS:
        count = sum(bool(row[f"snap_fit_{key}"]) for row in rows)
        summary[f"snap_fit_{key}_episodes"] = count
        summary[f"snap_fit_{key}_rate"] = count / len(rows)
        ever_count = sum(bool(row[f"snap_fit_ever_{key}"]) for row in rows)
        summary[f"snap_fit_ever_{key}_episodes"] = ever_count
        summary[f"snap_fit_ever_{key}_rate"] = ever_count / len(rows)
    for name in ("snap_loading", "global_measured"):
        values = [float(row[f"snap_fit_max_{name}_peak_force_n"]) for row in rows]
        summary[f"snap_fit_max_{name}_peak_force_n"] = max(values)
        summary[f"snap_fit_mean_{name}_peak_force_n"] = sum(values) / len(values)
    retention = [float(row["snap_fit_max_retention_dwell_fraction"]) for row in rows]
    summary["snap_fit_max_retention_dwell_fraction"] = max(retention)
    summary["snap_fit_mean_retention_dwell_fraction"] = sum(retention) / len(retention)
    return summary


def _video_audit_summary_fields(
    rows: list[dict[str, Any]],
    *,
    is_snap_fit: bool,
) -> dict[str, Any]:
    strict_successes = sum(bool(row["strict_success"]) for row in rows)
    summary: dict[str, Any] = {
        "strict_successes": strict_successes,
        "strict_success_rate": strict_successes / len(rows),
        "episode_rows": rows,
    }
    if is_snap_fit:
        summary.update(_snap_fit_summary_fields(rows))
    if any("terminal_frame_source" in row for row in rows):
        frame_sources: dict[str, int] = {}
        for row in rows:
            source = str(row.get("terminal_frame_source", "not_recorded"))
            frame_sources[source] = frame_sources.get(source, 0) + 1
        omitted = sum(
            bool(row.get("terminal_frame_omitted", False)) for row in rows
        )
        qualified_episodes = [
            int(row["episode"])
            for row in rows
            if bool(row.get("strict_success", False))
            and not bool(row.get("invalid_physics", False))
            and row.get("terminal_frame_source") == "captured_terminal_pixels"
            and not bool(row.get("terminal_frame_omitted", False))
        ]
        summary.update(
            {
                "terminal_frame_policy": (
                    "captured_terminal_pixels_or_omit_auto_reset_pose"
                ),
                "terminal_frame_source_counts": frame_sources,
                "terminal_frames_omitted": omitted,
                "qualified_successful_episode_indices": qualified_episodes,
                "video_qualification_passed": bool(qualified_episodes)
                and omitted == 0,
            }
        )
    return summary


def _update_video_success(
    success: bool,
    strict_success: bool,
    *,
    step_success: bool,
    step_strict_success: bool,
    is_snap_fit: bool,
) -> tuple[bool, bool]:
    """Keep snap-fit qualification current; retain historical OR elsewhere."""

    if is_snap_fit:
        return bool(step_success), bool(step_strict_success)
    return (
        bool(success or step_success),
        bool(strict_success or step_strict_success),
    )


def _rgb_frame(value: Any, *, terminal_index: int) -> np.ndarray | None:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim == 4:
        if terminal_index >= len(array):
            return None
        array = array[terminal_index]
    if array.ndim != 3 or array.shape[-1] != 3:
        return None
    return np.asarray(array).copy()


def _camera_value(
    store: Any,
    *,
    camera_key: str,
    camera_name: str,
    terminal_index: int,
) -> Any | None:
    if isinstance(store, Mapping):
        for name in (camera_key, camera_name):
            if name in store:
                return store[name]
        return None
    if isinstance(store, Sequence) and not isinstance(
        store,
        (str, bytes, np.ndarray),
    ):
        if terminal_index >= len(store):
            return None
        entry = store[terminal_index]
        if isinstance(entry, Mapping):
            for name in (camera_key, camera_name):
                if name in entry:
                    return entry[name]
    return None


def _captured_terminal_frames(
    extras: Mapping[str, Any],
    camera_names: Mapping[str, str],
    *,
    terminal_index: int,
    environment_store: Any | None = None,
) -> dict[str, np.ndarray] | None:
    """Return a complete synchronized set of captured pre-reset RGB frames."""

    stores = [extras[key] for key in _TERMINAL_FRAME_STORE_KEYS if key in extras]
    if environment_store is not None:
        stores.append(environment_store)
    for store in stores:
        frames: dict[str, np.ndarray] = {}
        for camera_key, camera_name in camera_names.items():
            value = _camera_value(
                store,
                camera_key=camera_key,
                camera_name=camera_name,
                terminal_index=terminal_index,
            )
            if value is None:
                break
            frame = _rgb_frame(value, terminal_index=terminal_index)
            if frame is None:
                break
            frames[camera_key] = frame
        if len(frames) == len(camera_names):
            return frames
    return None


def _resolve_camera_name(environment: ForceBenchManagerBasedRlEnv, key: str) -> str:
    requested = _CAMERA_ALIASES.get(key, key)
    model = environment.sim.mj_model
    available = [model.camera(index).name for index in range(model.ncam)]
    if requested in available:
        return requested
    suffix_matches = [
        name
        for name in available
        if name is not None and name.rsplit("/", 1)[-1] == requested
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    raise KeyError(
        f"MJLab model has no camera for {key!r} ({requested!r}); available={available}"
    )


def render_checkpoint(
    *,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    episodes: int,
    max_steps: int,
    cameras: list[str],
    seed: int,
    device: str,
    width: int,
    height: int,
    require_qualified_video: bool = False,
) -> dict[str, Any]:
    """Render deterministic MJLab policy episodes using GPU simulation."""
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("MJLab video rendering requires an available CUDA device")
    torch.cuda.set_device(torch_device)
    if torch_device.index is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(torch_device.index)
    configure_torch_backends()

    env_cfg = make_single_arm_insert_env_cfg(
        task_config(params), num_envs=1, seed=int(seed)
    )
    env_cfg.viewer.width = int(width)
    env_cfg.viewer.height = int(height)
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = ForceBenchManagerBasedRlEnv(
        cfg=env_cfg,
        device=str(torch_device),
        render_mode="rgb_array",
    )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=params,
        device=str(torch_device),
        checkpoint_path=checkpoint,
    )
    camera_names = {key: _resolve_camera_name(environment, key) for key in cameras}
    environment.configure_terminal_frame_capture(camera_names)
    is_snap_fit = str(params["environment"]["task_id"]) == _SNAP_FIT_TASK_ID
    fps = max(1, round(1.0 / float(environment.step_dt)))
    rows: list[dict[str, Any]] = []
    try:
        for episode in range(int(episodes)):
            observations, _ = env.reset()
            episode_start = torch.ones(1, device=torch_device, dtype=torch.bool)
            episode_return = 0.0
            success = False
            strict_success = False
            invalid = False
            snap_fit_evidence = (
                _new_snap_fit_episode_evidence() if is_snap_fit else None
            )
            frames: dict[str, list[Any]] = {key: [] for key in cameras}
            terminal_frame_source = "not_reached"
            terminal_frame_omitted = False
            length = 0
            for _ in range(int(max_steps)):
                actions = policy.predict_tensor(
                    observations,
                    episode_start=episode_start,
                )
                observations, rewards, dones, extras = env.step(actions)
                length += 1
                episode_return += float(rewards[0].item())
                done_now = bool(dones[0].item())

                step_success = bool(environment.forcebench_state.success()[0].item())
                step_strict_success = bool(
                    environment.forcebench_state.strict_success()[0].item()
                )
                step_invalid = bool(
                    environment.forcebench_state.invalid_physics()[0].item()
                )
                terminal_ids = extras.get("terminal_env_ids")
                terminal_index: int | None = None
                if terminal_ids is not None and bool((terminal_ids == 0).any()):
                    terminal_index = int(
                        torch.nonzero(terminal_ids == 0, as_tuple=False)[0].item()
                    )
                    step_success = bool(
                        extras["terminal_success"][terminal_index].item()
                    )
                    step_strict_success = bool(
                        extras["terminal_strict_success"][terminal_index].item()
                    )
                    step_invalid = bool(
                        extras["terminal_invalid_physics"][terminal_index].item()
                    )
                if is_snap_fit and done_now and terminal_index is None:
                    raise RuntimeError(
                        "snap-fit video terminal metrics are missing before auto-reset"
                    )
                success, strict_success = _update_video_success(
                    success,
                    strict_success,
                    step_success=step_success,
                    step_strict_success=step_strict_success,
                    is_snap_fit=is_snap_fit,
                )
                invalid = invalid or step_invalid

                frame_diagnostics: dict[str, Any] | None = None
                if is_snap_fit:
                    diagnostics = environment.forcebench_state.task_diagnostics()
                    diagnostic_index = 0
                    if terminal_index is not None:
                        terminal_diagnostics = extras.get("terminal_task_diagnostics")
                        if not isinstance(terminal_diagnostics, Mapping):
                            raise RuntimeError(
                                "snap-fit video terminal diagnostics are missing"
                            )
                        diagnostics = terminal_diagnostics
                        diagnostic_index = terminal_index
                    frame_diagnostics = _snap_fit_frame_diagnostics(
                        diagnostics,
                        index=diagnostic_index,
                        strict_success=step_strict_success,
                    )
                    if snap_fit_evidence is None:
                        raise RuntimeError("snap-fit episode evidence is unavailable")
                    _update_snap_fit_episode_evidence(
                        snap_fit_evidence,
                        frame_diagnostics,
                    )
                step_frames: Mapping[str, Any] | None = None
                terminal_render_step = done_now or terminal_index is not None
                if not terminal_render_step:
                    step_frames = {
                        key: environment.render_camera(camera_name)
                        for key, camera_name in camera_names.items()
                    }
                else:
                    step_frames = _captured_terminal_frames(
                        extras,
                        camera_names,
                        terminal_index=(
                            0 if terminal_index is None else terminal_index
                        ),
                        environment_store=getattr(
                            environment,
                            "terminal_camera_frames",
                            None,
                        ),
                    )
                    if step_frames is None:
                        terminal_frame_source = "omitted_auto_reset_pose"
                        terminal_frame_omitted = True
                    else:
                        terminal_frame_source = "captured_terminal_pixels"
                if step_frames is not None:
                    for key, frame in step_frames.items():
                        if frame_diagnostics is not None:
                            frame = _annotate_snap_fit_frame(
                                frame,
                                frame_diagnostics,
                            )
                        frames[key].append(frame)

                episode_start = dones.to(torch.bool)
                if done_now:
                    break

            for key, video_frames in frames.items():
                filename = (
                    f"trained_{key}.mp4"
                    if episodes == 1
                    else f"trained_episode_{episode:03d}_{key}.mp4"
                )
                mediapy.write_video(
                    str(output_dir / filename),
                    video_frames,
                    fps=fps,
                )
            row = {
                "episode": episode,
                "return": episode_return,
                "length": length,
                "success": success,
                "strict_success": strict_success,
                "invalid_physics": invalid,
                "terminal_frame_source": terminal_frame_source,
                "terminal_frame_omitted": terminal_frame_omitted,
            }
            if snap_fit_evidence is not None:
                row.update(_snap_fit_episode_row(snap_fit_evidence))
            rows.append(row)
    finally:
        env.close()

    summary: dict[str, Any] = {
        "backend": "mjlab_gpu",
        "checkpoint": str(checkpoint),
        "checkpoint_timesteps": checkpoint_step,
        "action_source": "checkpoint_policy",
        "device": str(torch_device),
        "seed": int(seed),
        "max_steps": int(max_steps),
        "episodes": len(rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "invalid_physics_rate": sum(row["invalid_physics"] for row in rows) / len(rows),
        "mean_episode_return": sum(row["return"] for row in rows) / len(rows),
        "cameras": camera_names,
        "fps": fps,
        "width": int(width),
        "height": int(height),
        **_video_audit_summary_fields(rows, is_snap_fit=is_snap_fit),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if require_qualified_video and not bool(summary["video_qualification_passed"]):
        raise RuntimeError(
            "No accepted strict-success video was recorded with complete terminal "
            f"frames; inspect {output_dir / 'summary.json'}"
        )
    return summary


def render_from_config(config: dict[str, Any]) -> dict[str, Any]:
    run = config["run"]
    options = config["video"]
    if not run["dir"]:
        raise ValueError("run.dir must point to an MJLab training run")
    run_dir = Path(str(run["dir"])).expanduser().resolve()
    checkpoint = _resolve_checkpoint(
        run_dir,
        None if run["checkpoint"] is None else str(run["checkpoint"]),
    )
    params = _load_training_params(run_dir)
    checkpoint_step = _checkpoint_step(checkpoint, params)
    output_dir = (
        Path(str(run["output_dir"])).expanduser().resolve()
        if run["output_dir"]
        else run_dir / "gpu_videos" / f"step_{checkpoint_step:09d}"
    )
    return render_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=output_dir,
        episodes=VIDEO_EPISODES,
        max_steps=TASK_EPISODE_STEPS,
        cameras=[str(value) for value in options["cameras"]],
        seed=VIDEO_SEED,
        device=VIDEO_DEVICE,
        width=int(options["width"]),
        height=int(options["height"]),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render deterministic MJLab checkpoint videos."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=VIDEO_EPISODES)
    parser.add_argument("--max-steps", type=int, default=TASK_EPISODE_STEPS)
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=["front", "wrist"],
    )
    parser.add_argument("--seed", type=int, default=VIDEO_SEED)
    parser.add_argument("--device", default=VIDEO_DEVICE)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument(
        "--require-qualified-video",
        action="store_true",
        help=(
            "Fail unless at least one strict-success rollout has synchronized "
            "terminal pixels and no episode omits its terminal frame."
        ),
    )
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = _resolve_checkpoint(run_dir, str(args.checkpoint))
    render_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output_dir=args.output_dir.expanduser().resolve(),
        episodes=int(args.episodes),
        max_steps=int(args.max_steps),
        cameras=[str(value) for value in args.cameras],
        seed=int(args.seed),
        device=str(args.device),
        width=int(args.width),
        height=int(args.height),
        require_qualified_video=bool(args.require_qualified_video),
    )


if __name__ == "__main__":
    main()
