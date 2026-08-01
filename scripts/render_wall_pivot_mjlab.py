"""Render one wall-pivot MJLab checkpoint as a deterministic policy video."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import mediapy
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from dexjoco.training.mjlab.inference import MjlabInferencePolicy
from dexjoco.training.mjlab.wall_pivot_env import (
    WallPivotManagerBasedRlEnv,
    make_wall_pivot_env_cfg,
)


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = list((run_dir / "checkpoints").glob("model_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No wall-pivot checkpoint under {run_dir / 'checkpoints'}")

    def checkpoint_key(path: Path) -> tuple[int, int]:
        match = re.search(r"model_(\d+)\.pt$", path.name)
        return (int(match.group(1)) if match else -1, path.stat().st_mtime_ns)

    return max(checkpoints, key=checkpoint_key)


def _checkpoint_iteration(checkpoint: Path) -> int:
    match = re.search(r"model_(\d+)\.pt$", checkpoint.name)
    return int(match.group(1)) if match else -1


def _load_config(run_dir: Path) -> dict[str, Any]:
    candidates = [
        run_dir / "params" / "forcebench.yaml",
        run_dir / ".hydra" / "config.yaml",
    ]
    for path in candidates:
        if path.is_file():
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
    raise FileNotFoundError(f"No resolved training config found under {run_dir}")


_AXIS_COLORS = ((239, 83, 80), (102, 187, 106), (66, 165, 245))  # x=red, y=green, z=blue


def _load_font(size: int):
    """DejaVuSans ships with matplotlib; fall back to PIL's bitmap font."""
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    except Exception:
        pass
    return ImageFont.load_default()


class WrenchOverlay:
    """Top-right rolling scope of the 6-axis wrist wrench, drawn onto frames.

    Two stacked traces (force N / torque Nm), each with the three axes, plus the
    live numeric values. Y ranges are fixed so contact events are comparable
    across videos; values beyond the range are clipped in the trace but still
    printed exactly. The wrench shown is the tared + EMA-filtered signal the
    policy actually observes, not the raw sensor.
    """

    # Layout constants (px).
    TITLE_H = 18
    LABEL_H = 13
    VALUE_H = 15
    GAP = 8

    def __init__(self, width: int, height: int, history: int = 150):
        self.history = history
        self.samples: deque[np.ndarray] = deque(maxlen=history)
        self.panel_w = max(260, min(380, width // 3))
        self.plot_h = 58
        self.pad = 8
        block_h = self.LABEL_H + self.plot_h + self.VALUE_H + self.GAP
        self.panel_h = self.TITLE_H + 2 * block_h + self.pad
        self.margin = 12
        self.font = _load_font(11)
        self.font_small = _load_font(10)
        # Auto-scaled ranges (never smaller than these), so sub-Newton contact
        # detail stays visible while hard presses are not clipped. The active
        # range is printed on each plot so the trace is never misleading.
        self.min_force_range = 2.0
        self.min_torque_range = 0.2

    def push(self, wrench: np.ndarray) -> None:
        self.samples.append(np.asarray(wrench, dtype=np.float32).copy())

    def _range_for(self, channels, floor: float) -> float:
        if not self.samples:
            return floor
        data = np.stack(self.samples, axis=0)[:, list(channels)]
        return max(floor, float(np.abs(data).max()) * 1.15)

    def _draw_plot(self, draw, x0, y0, w, channels, title, unit, floor):
        h = self.plot_h
        vrange = self._range_for(channels, floor)
        draw.text((x0 + 2, y0), title, font=self.font_small, fill=(215, 215, 220))
        draw.text(
            (x0 + w - 74, y0),
            f"+/-{vrange:.2f} {unit}",
            font=self.font_small,
            fill=(150, 150, 158),
        )
        top = y0 + self.LABEL_H
        draw.rectangle([x0, top, x0 + w, top + h], fill=(18, 18, 22), outline=(90, 90, 100))
        mid = top + h / 2
        draw.line([x0, mid, x0 + w, mid], fill=(70, 70, 80))
        if len(self.samples) >= 2:
            data = np.stack(self.samples, axis=0)
            xs = x0 + np.linspace(0, w, data.shape[0])
            for k, ch in enumerate(channels):
                vals = np.clip(data[:, ch], -vrange, vrange)
                ys = mid - (vals / vrange) * (h / 2 - 2)
                draw.line(
                    [(float(a), float(b)) for a, b in zip(xs, ys)],
                    fill=_AXIS_COLORS[k],
                    width=2,
                )
        if self.samples:
            cur = self.samples[-1]
            ty = top + h + 2
            for k, ch in enumerate(channels):
                draw.text(
                    (x0 + 2 + k * (w // 3), ty),
                    f"{'xyz'[k]} {cur[ch]:+6.2f}",
                    font=self.font_small,
                    fill=_AXIS_COLORS[k],
                )
        return self.LABEL_H + h + self.VALUE_H + self.GAP

    def apply(self, frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame).convert("RGB")
        panel = Image.new("RGBA", (self.panel_w, self.panel_h), (0, 0, 0, 150))
        draw = ImageDraw.Draw(panel)
        draw.text((6, 3), "wrist wrench (tared, EMA)", font=self.font, fill=(235, 235, 240))
        w = self.panel_w - 2 * self.pad
        y = self.TITLE_H
        y += self._draw_plot(draw, self.pad, y, w, (0, 1, 2), "force", "N", self.min_force_range)
        self._draw_plot(draw, self.pad, y, w, (3, 4, 5), "torque", "Nm", self.min_torque_range)
        image.paste(panel, (image.width - self.panel_w - self.margin, self.margin), panel)
        return np.asarray(image)


def render_checkpoint(
    *,
    run_dir: Path,
    checkpoint: Path,
    output: Path,
    camera: str,
    width: int,
    height: int,
    fps: int,
    seed: int,
) -> dict[str, Any]:
    config = _load_config(run_dir)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Wall-pivot video rendering requires an available CUDA device")
    torch.cuda.set_device(device)
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    configure_torch_backends()

    env_cfg = make_wall_pivot_env_cfg(
        config["environment"],
        num_envs=1,
        seed=int(seed),
    )
    env_cfg.viewer.width = int(width)
    env_cfg.viewer.height = int(height)
    env_cfg.viewer.env_idx = 0
    env_cfg.viewer.max_extra_envs = 0
    environment = WallPivotManagerBasedRlEnv(
        cfg=env_cfg,
        device=str(device),
        render_mode="rgb_array",
    )
    env = RslRlVecEnvWrapper(environment, clip_actions=1.0)
    policy = MjlabInferencePolicy(
        env=env,
        config=config,
        device=str(device),
        checkpoint_path=checkpoint,
    )

    step_hz = max(1, round(1.0 / float(environment.step_dt)))
    max_steps = max(1, round(float(environment.max_episode_length)))
    frames: list[Any] = []
    episode_return = 0.0
    success = False
    invalid_physics = False
    frame_accumulator = 0
    steps = 0
    overlay = WrenchOverlay(int(width), int(height))

    def wrench_now() -> np.ndarray:
        return (
            environment.wall_pivot_state.processed_wrist_wrench[0]
            .detach()
            .cpu()
            .numpy()
        )

    try:
        observations, _ = env.reset()
        episode_start = torch.ones(1, device=device, dtype=torch.bool)
        overlay.push(wrench_now())
        frames.append(overlay.apply(environment.render_camera(camera)))
        for _ in range(max_steps):
            actions = policy.predict_tensor(
                observations,
                episode_start=episode_start,
            )
            observations, rewards, dones, _ = env.step(actions)
            steps += 1
            episode_return += float(rewards[0].item())
            success = success or bool(environment.wall_pivot_state.success()[0].item())
            invalid_physics = invalid_physics or bool(
                environment.wall_pivot_state.invalid_physics()[0].item()
            )
            overlay.push(wrench_now())
            frame_accumulator += int(fps)
            if frame_accumulator >= step_hz:
                frames.append(overlay.apply(environment.render_camera(camera)))
                frame_accumulator -= step_hz
            episode_start = dones.to(torch.bool)
            if bool(dones[0].item()):
                break
    finally:
        env.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(output), frames, fps=int(fps))
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_iteration": _checkpoint_iteration(checkpoint),
        "output": str(output),
        "camera": camera,
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "frames": len(frames),
        "steps": steps,
        "episode_return": episode_return,
        "success": success,
        "invalid_physics": invalid_physics,
    }
    summary_path = output.with_suffix(".json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", default="pivot_front")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else _latest_checkpoint(run_dir)
    )
    render_checkpoint(
        run_dir=run_dir,
        checkpoint=checkpoint,
        output=args.output.expanduser().resolve(),
        camera=str(args.camera),
        width=int(args.width),
        height=int(args.height),
        fps=int(args.fps),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    main()
