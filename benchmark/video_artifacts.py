"""Crash-safe video artifacts and manifests for policy evaluation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .common import atomic_write_json
from .common import file_sha256


VIDEO_MANIFEST_SCHEMA = "insertjoco.evaluation_videos.v1"


def _slug(value: Any, *, fallback: str = "unknown") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._")
    return cleaned or fallback


def _capture_enabled(evaluation: dict[str, Any], episode_index: int) -> bool:
    if not bool(evaluation.get("save_videos", False)):
        return False
    policy = str(evaluation.get("video_policy", "all"))
    if policy == "none":
        return False
    if policy == "every_n":
        return episode_index % int(evaluation.get("video_every_n", 1)) == 0
    return policy in {"all", "successes", "failures"}


def _keep_capture(evaluation: dict[str, Any], *, stable_success: bool) -> bool:
    policy = str(evaluation.get("video_policy", "all"))
    if policy == "successes":
        return stable_success
    if policy == "failures":
        return not stable_success
    return policy in {"all", "every_n"}


class EpisodeVideoRecorder:
    """Write episode cameras to hidden staging files, then publish atomically."""

    def __init__(
        self,
        eval_env: Any,
        output: Path,
        evaluation: dict[str, Any],
        metadata: dict[str, Any],
        *,
        task_id: str,
        episode_index: int,
        seed: int,
    ) -> None:
        self.output = output
        self.evaluation = evaluation
        self.metadata = metadata
        self.task_id = task_id
        self.episode_index = int(episode_index)
        self.seed = int(seed)
        self.video_dir = output / "videos"
        self.writers: dict[str, Any] = {}
        self.staging_paths: dict[str, Path] = {}
        self.capture_enabled = _capture_enabled(evaluation, self.episode_index)
        self._closed = False
        if not self.capture_enabled:
            return

        from benchmark.video_writer import Mp4VideoWriter

        self.video_dir.mkdir(parents=True, exist_ok=True)
        fps = int(eval_env.metadata["render_fps"])
        try:
            for camera_value in eval_env.camera_keys:
                camera = str(camera_value)
                staging = self.video_dir / (
                    f".episode_{self.episode_index:06d}_seed_{self.seed}_"
                    f"{_slug(camera)}.partial.mp4"
                )
                staging.unlink(missing_ok=True)
                writer = Mp4VideoWriter.create_h264(
                    fps=fps,
                    crf=int(evaluation["video_crf"]),
                    profile="high",
                )
                writer.start(staging)
                self.writers[camera] = writer
                self.staging_paths[camera] = staging
        except Exception:
            self.abort()
            raise

    def write(self, images: dict[str, Any]) -> None:
        for camera, writer in self.writers.items():
            writer.write_frame(images[camera])

    def finish(
        self,
        *,
        stable_success: bool,
        invalid_physics: bool,
    ) -> dict[str, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("EpisodeVideoRecorder is already closed")
        self._closed = True
        try:
            for writer in self.writers.values():
                writer.stop()
        except Exception:
            self._remove_staging()
            raise

        if not _keep_capture(self.evaluation, stable_success=stable_success):
            self._remove_staging()
            return {}

        checkpoint_path = Path(str(self.metadata.get("checkpoint_path", "checkpoint")))
        checkpoint = _slug(checkpoint_path.stem, fallback="checkpoint")
        checkpoint_hash = _slug(
            str(self.metadata.get("checkpoint_sha256", ""))[:8],
            fallback="nohash",
        )
        result = (
            "invalid"
            if invalid_physics
            else ("success" if stable_success else "failure")
        )
        prefix = (
            f"{_slug(self.metadata['policy_name'])}_{checkpoint}_{checkpoint_hash}_"
            f"{_slug(self.task_id)}_episode_{self.episode_index:06d}_"
            f"seed_{self.seed}_{result}"
        )
        artifacts: dict[str, dict[str, Any]] = {}
        for camera, writer in self.writers.items():
            staging = self.staging_paths[camera]
            final_path = self.video_dir / f"{prefix}_{_slug(camera)}.mp4"
            os.replace(staging, final_path)
            shape = writer.frame_shape
            if shape is None:
                raise RuntimeError(f"Video {camera!r} contains no frames")
            height, width, _ = shape
            artifacts[camera] = {
                "path": final_path.relative_to(self.output).as_posix(),
                "sha256": file_sha256(final_path),
                "bytes": final_path.stat().st_size,
                "frames": int(writer.frame_count),
                "fps": int(writer.fps),
                "width": int(width),
                "height": int(height),
                "codec": str(writer.codec),
                "pixel_format": str(writer.output_pix_fmt),
                "capture_phase": "pre_action_plus_terminal",
            }
        return artifacts

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        for writer in self.writers.values():
            try:
                writer.stop()
            except Exception:
                pass
        self._remove_staging()

    def _remove_staging(self) -> None:
        for staging in self.staging_paths.values():
            staging.unlink(missing_ok=True)


def remove_uncommitted_episode_videos(output: Path, episode_index: int) -> None:
    """Remove artifacts for an episode that has no committed JSONL result."""
    video_dir = output / "videos"
    if not video_dir.is_dir():
        return
    marker = f"episode_{int(episode_index):06d}_"
    for path in video_dir.iterdir():
        if path.is_file() and marker in path.name:
            path.unlink()


def validate_completed_videos(
    output: Path,
    completed: list[dict[str, Any]],
) -> None:
    output = output.resolve()
    for episode in completed:
        videos = episode.get("videos") or {}
        if not isinstance(videos, dict):
            raise ValueError("Evaluation episode videos must be a mapping")
        capture = episode.get("video_capture")
        if isinstance(capture, dict):
            kept = bool(capture.get("kept", False))
            if kept != bool(videos):
                raise ValueError(
                    "Evaluation video_capture.kept disagrees with video artifacts"
                )
        for camera, artifact in videos.items():
            if not isinstance(artifact, dict):
                raise ValueError(f"Video metadata for {camera!r} must be a mapping")
            path = (output / str(artifact["path"])).resolve()
            if not path.is_relative_to(output):
                raise ValueError("Evaluation video path escapes the output directory")
            if not path.is_file():
                raise FileNotFoundError(f"Evaluation video is missing: {path}")
            if path.stat().st_size != int(artifact["bytes"]):
                raise ValueError(f"Evaluation video size changed: {path}")
            if file_sha256(path) != str(artifact["sha256"]):
                raise ValueError(f"Evaluation video checksum changed: {path}")


def write_video_manifest(
    output: Path,
    completed: list[dict[str, Any]],
) -> None:
    episodes = [
        {
            "episode_index": int(episode["episode_index"]),
            "seed": int(episode["seed"]),
            "stable_success": bool(episode["stable_success"]),
            "video_capture": episode.get("video_capture") or {},
            "videos": episode.get("videos") or {},
        }
        for episode in completed
    ]
    atomic_write_json(
        output / "video_manifest.json",
        {
            "schema": VIDEO_MANIFEST_SCHEMA,
            "episodes": episodes,
        },
    )


__all__ = [
    "EpisodeVideoRecorder",
    "VIDEO_MANIFEST_SCHEMA",
    "remove_uncommitted_episode_videos",
    "validate_completed_videos",
    "write_video_manifest",
]
