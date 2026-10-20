from __future__ import annotations

from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch


pytest.importorskip("mjlab")
pytest.importorskip("PIL")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.visualize import render_single_arm_insert_mjlab as mjlab_renderer  # noqa: E402
from script.visualize.render_single_arm_insert_mjlab import (  # noqa: E402
    _annotate_snap_fit_frame,
    _captured_terminal_frames,
    _new_snap_fit_episode_evidence,
    _snap_fit_episode_row,
    _snap_fit_frame_diagnostics,
    _snap_fit_overlay_lines,
    _update_snap_fit_episode_evidence,
    _update_video_success,
    _video_audit_summary_fields,
)
from envs.rl.mjlab.env import ForceBenchManagerBasedRlEnv  # noqa: E402


def _diagnostics(**overrides: float) -> dict[str, torch.Tensor]:
    values = {
        "snap_fit_depth_m": 0.0175,
        "snap_fit_measured_force_n": 3.25,
        "snap_fit_signed_measured_axial_force_n": 3.25,
        "snap_fit_compressive_measured_force_n": 0.0,
        "snap_fit_left_latched": 1.0,
        "snap_fit_right_latched": 1.0,
        "snap_fit_force_drop_detected": 1.0,
        "snap_fit_measured_force_drop_detected": 0.0,
        "snap_fit_retention_dwell_fraction": 0.5,
        "snap_fit_retention_force_n": 3.0,
        "snap_fit_damaged": 0.0,
        "snap_fit_released": 0.0,
        "snap_fit_seat_reached": 1.0,
        "snap_fit_snap_loading_peak_force_n": 4.0,
        "snap_fit_measured_peak_force_n": 4.0,
    }
    values.update(overrides)
    return {
        key: torch.tensor([value], dtype=torch.float32) for key, value in values.items()
    }


def test_snap_fit_frame_overlay_reports_actual_force_and_qualification() -> None:
    diagnostics = _snap_fit_frame_diagnostics(
        _diagnostics(),
        index=0,
        strict_success=False,
    )

    assert diagnostics["phase"] == "RETENTION"
    assert diagnostics["depth_mm"] == pytest.approx(17.5)
    assert diagnostics["measured_axial_force_n"] == pytest.approx(3.25)
    assert diagnostics["measured_compressive_force_n"] == pytest.approx(0.0)
    assert diagnostics["measured_tensile_force_n"] == pytest.approx(3.25)
    assert diagnostics["left_latched"] is True
    assert diagnostics["right_latched"] is True
    assert diagnostics["analytical_drop_detected"] is True
    assert diagnostics["measured_drop_detected"] is False
    assert diagnostics["retention_dwell_fraction"] == pytest.approx(0.5)
    assert _snap_fit_overlay_lines(diagnostics) == (
        "PHASE RETENTION | DEPTH 17.5 mm",
        "MEAS COMP 0.00 N | TENS 3.25 N",
        "LATCH L1 R1 | SNAP PEAK 4.00 N",
        "DROP ANALYTIC 1 | MEASURED 0",
        "RETENTION 50% | MODEL 3.00 N",
        "SAFETY DAMAGE 0 | RELEASE 0",
        "STRICT SUCCESS NO",
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    annotated = _annotate_snap_fit_frame(frame, diagnostics)

    assert annotated.shape == frame.shape
    assert annotated.dtype == np.uint8
    assert np.any(annotated[:100] != frame[:100])
    assert np.array_equal(annotated[-20:], frame[-20:])
    assert not np.any(frame)


def test_snap_fit_phase_does_not_call_unlatched_tension_retention() -> None:
    diagnostics = _snap_fit_frame_diagnostics(
        _diagnostics(
            snap_fit_left_latched=0.0,
            snap_fit_right_latched=0.0,
            snap_fit_seat_reached=0.0,
            snap_fit_retention_dwell_fraction=0.0,
            snap_fit_retention_force_n=0.0,
        ),
        index=0,
        strict_success=False,
    )

    assert diagnostics["measured_tensile_force_n"] == pytest.approx(3.25)
    assert diagnostics["phase"] == "INSERTION"


def test_snap_fit_video_rows_accumulate_terminal_evidence_and_peaks() -> None:
    evidence = _new_snap_fit_episode_evidence()
    first = _snap_fit_frame_diagnostics(
        _diagnostics(),
        index=0,
        strict_success=False,
    )
    final = _snap_fit_frame_diagnostics(
        _diagnostics(
            snap_fit_snap_loading_peak_force_n=6.0,
            snap_fit_measured_peak_force_n=6.0,
            snap_fit_measured_force_drop_detected=1.0,
            snap_fit_retention_dwell_fraction=1.0,
            snap_fit_damaged=1.0,
            snap_fit_released=1.0,
        ),
        index=0,
        strict_success=True,
    )
    _update_snap_fit_episode_evidence(evidence, first)
    _update_snap_fit_episode_evidence(evidence, final)

    successful_row = {
        "strict_success": True,
        **_snap_fit_episode_row(evidence),
    }
    empty_row = {
        "strict_success": False,
        **_snap_fit_episode_row(_new_snap_fit_episode_evidence()),
    }
    summary = _video_audit_summary_fields(
        [successful_row, empty_row],
        is_snap_fit=True,
    )

    assert successful_row["snap_fit_seat_reached"] is True
    assert successful_row["snap_fit_left_latched"] is True
    assert successful_row["snap_fit_right_latched"] is True
    assert successful_row["snap_fit_both_latched"] is True
    assert successful_row["snap_fit_analytical_drop_detected"] is True
    assert successful_row["snap_fit_measured_drop_detected"] is True
    assert successful_row["snap_fit_retention_complete"] is True
    assert successful_row["snap_fit_damaged"] is True
    assert successful_row["snap_fit_released"] is True
    assert successful_row["snap_fit_ever_retention_complete"] is True
    assert successful_row["snap_fit_ever_damaged"] is True
    assert successful_row["snap_fit_ever_released"] is True
    assert successful_row["snap_fit_max_retention_dwell_fraction"] == 1.0
    assert successful_row["snap_fit_max_snap_loading_peak_force_n"] == 6.0
    assert successful_row["snap_fit_max_global_measured_peak_force_n"] == 6.0
    assert summary["strict_successes"] == 1
    assert summary["strict_success_rate"] == pytest.approx(0.5)
    assert summary["snap_fit_retention_complete_rate"] == pytest.approx(0.5)
    assert summary["snap_fit_ever_retention_complete_rate"] == pytest.approx(0.5)
    assert summary["snap_fit_max_global_measured_peak_force_n"] == pytest.approx(6.0)
    assert summary["snap_fit_mean_global_measured_peak_force_n"] == pytest.approx(3.0)
    assert summary["snap_fit_max_snap_loading_peak_force_n"] == pytest.approx(6.0)
    assert summary["snap_fit_mean_snap_loading_peak_force_n"] == pytest.approx(3.0)
    assert summary["episode_rows"] == [successful_row, empty_row]


def test_generic_video_audit_summary_has_no_snap_fit_fields() -> None:
    row = {"strict_success": False}

    summary = _video_audit_summary_fields([row], is_snap_fit=False)

    assert summary == {
        "strict_successes": 0,
        "strict_success_rate": 0.0,
        "episode_rows": [row],
    }


def test_snap_fit_transient_success_then_final_failure_is_not_success() -> None:
    evidence = _new_snap_fit_episode_evidence()
    _update_snap_fit_episode_evidence(
        evidence,
        _snap_fit_frame_diagnostics(
            _diagnostics(
                snap_fit_retention_dwell_fraction=1.0,
                snap_fit_measured_force_drop_detected=1.0,
            ),
            index=0,
            strict_success=True,
        ),
    )
    _update_snap_fit_episode_evidence(
        evidence,
        _snap_fit_frame_diagnostics(
            _diagnostics(
                snap_fit_retention_dwell_fraction=0.0,
                snap_fit_damaged=1.0,
                snap_fit_released=1.0,
            ),
            index=0,
            strict_success=False,
        ),
    )
    snap_success, snap_strict = _update_video_success(
        False,
        False,
        step_success=True,
        step_strict_success=True,
        is_snap_fit=True,
    )
    snap_success, snap_strict = _update_video_success(
        snap_success,
        snap_strict,
        step_success=False,
        step_strict_success=False,
        is_snap_fit=True,
    )
    generic_success, generic_strict = _update_video_success(
        True,
        True,
        step_success=False,
        step_strict_success=False,
        is_snap_fit=False,
    )

    assert snap_success is False
    assert snap_strict is False
    assert generic_success is True
    assert generic_strict is True
    summary = _video_audit_summary_fields(
        [
            {
                "strict_success": snap_strict,
                **_snap_fit_episode_row(evidence),
            }
        ],
        is_snap_fit=True,
    )
    assert summary["strict_successes"] == 0
    assert summary["snap_fit_retention_complete_episodes"] == 0
    assert summary["snap_fit_ever_retention_complete_episodes"] == 1
    assert summary["snap_fit_damaged_episodes"] == 1
    assert summary["snap_fit_ever_damaged_episodes"] == 1
    assert summary["snap_fit_released_episodes"] == 1
    assert summary["snap_fit_ever_released_episodes"] == 1


def test_terminal_pixels_are_atomic_across_cameras_and_batch_selected() -> None:
    front = np.stack(
        (
            np.full((4, 5, 3), 11, dtype=np.uint8),
            np.full((4, 5, 3), 22, dtype=np.uint8),
        )
    )
    wrist = torch.from_numpy(
        np.stack(
            (
                np.full((4, 5, 3), 33, dtype=np.uint8),
                np.full((4, 5, 3), 44, dtype=np.uint8),
            )
        )
    )
    camera_names = {
        "front": "task/front",
        "wrist": "task/handcam_rgb",
    }

    captured = _captured_terminal_frames(
        {
            "terminal_camera_frames": {
                "front": front,
                "task/handcam_rgb": wrist,
            }
        },
        camera_names,
        terminal_index=1,
    )
    incomplete = _captured_terminal_frames(
        {"terminal_camera_frames": {"front": front}},
        camera_names,
        terminal_index=1,
    )

    assert captured is not None
    assert np.all(captured["front"] == 22)
    assert np.all(captured["wrist"] == 44)
    assert incomplete is None


def test_render_environment_captures_configured_pixels_before_reset() -> None:
    environment = object.__new__(ForceBenchManagerBasedRlEnv)
    environment.render_mode = "rgb_array"
    environment._offline_renderer = object()
    environment.scene = SimpleNamespace(num_envs=1)
    environment.extras = {}
    source = {
        "task/front": np.full((4, 5, 3), 11, dtype=np.uint8),
        "task/handcam_rgb": np.full((4, 5, 3), 22, dtype=np.uint8),
    }

    def render_camera(_self: object, camera: str) -> np.ndarray:
        return source[camera]

    environment.render_camera = MethodType(render_camera, environment)
    environment.configure_terminal_frame_capture(
        {"front": "task/front", "wrist": "task/handcam_rgb"}
    )
    environment._capture_terminal_camera_frames()

    captured = environment.extras["terminal_camera_frames"]
    assert np.array_equal(captured["front"], source["task/front"])
    assert np.array_equal(captured["wrist"], source["task/handcam_rgb"])
    source["task/front"][:] = 99
    assert np.all(captured["front"] == 11)


def test_video_qualification_requires_success_and_complete_terminal_pixels() -> None:
    rows = [
        {
            "episode": 0,
            "strict_success": True,
            "invalid_physics": False,
            "terminal_frame_source": "captured_terminal_pixels",
            "terminal_frame_omitted": False,
        },
        {
            "episode": 1,
            "strict_success": False,
            "invalid_physics": False,
            "terminal_frame_source": "captured_terminal_pixels",
            "terminal_frame_omitted": False,
        },
    ]

    accepted = _video_audit_summary_fields(rows, is_snap_fit=False)
    omitted = _video_audit_summary_fields(
        [
            *rows,
            {
                "episode": 2,
                "strict_success": False,
                "invalid_physics": False,
                "terminal_frame_source": "omitted_auto_reset_pose",
                "terminal_frame_omitted": True,
            },
        ],
        is_snap_fit=False,
    )

    assert accepted["qualified_successful_episode_indices"] == [0]
    assert accepted["video_qualification_passed"] is True
    assert omitted["qualified_successful_episode_indices"] == [0]
    assert omitted["video_qualification_passed"] is False


def test_video_summary_reports_omitted_auto_reset_terminal_frame() -> None:
    row = {
        "strict_success": False,
        "terminal_frame_source": "omitted_auto_reset_pose",
        "terminal_frame_omitted": True,
    }

    summary = _video_audit_summary_fields([row], is_snap_fit=False)

    assert summary["terminal_frame_policy"] == (
        "captured_terminal_pixels_or_omit_auto_reset_pose"
    )
    assert summary["terminal_frame_source_counts"] == {"omitted_auto_reset_pose": 1}
    assert summary["terminal_frames_omitted"] == 1
    assert summary["qualified_successful_episode_indices"] == []
    assert summary["video_qualification_passed"] is False


def test_cli_forwards_reproducibility_and_video_qualification_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoints" / "model_91.pt"
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        mjlab_renderer,
        "_resolve_checkpoint",
        lambda _run_dir, _checkpoint: checkpoint,
    )
    monkeypatch.setattr(
        mjlab_renderer,
        "render_checkpoint",
        lambda **kwargs: captured.update(kwargs) or {},
    )

    mjlab_renderer.main(
        [
            "--run-dir",
            str(tmp_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(tmp_path / "video"),
            "--episodes",
            "8",
            "--max-steps",
            "500",
            "--seed",
            "43",
            "--cameras",
            "front",
            "wrist",
            "--require-qualified-video",
        ]
    )

    assert captured["checkpoint"] == checkpoint
    assert captured["episodes"] == 8
    assert captured["max_steps"] == 500
    assert captured["seed"] == 43
    assert captured["cameras"] == ["front", "wrist"]
    assert captured["require_qualified_video"] is True
