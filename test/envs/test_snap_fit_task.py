from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs import SnapFitInsertionEnv, assets as insert_assets  # noqa: E402


ASSET_ID = "dual_latch_snap_fit_v1"


@pytest.fixture
def environment() -> SnapFitInsertionEnv:
    result = SnapFitInsertionEnv(
        render_mode=None,
        camera_keys=("front",),
    )
    try:
        yield result
    finally:
        result.close()


def test_snap_fit_asset_loads_and_compiles_in_the_single_arm_arena() -> None:
    asset = insert_assets.load_insert_asset(ASSET_ID)
    assert asset.shape == "dual_latch_snap_fit"
    assert asset.names["peg_body"] == "snap_fit_terminal"
    assert asset.names["socket_body"] == "snap_fit_fixture"
    assert asset.names["left_latch_site"] == "snap_fit_terminal_latch_left_site"
    assert asset.names["right_latch_site"] == "snap_fit_terminal_latch_right_site"
    assert np.asarray(
        asset.task_parameters["latch_break_depth_ranges_m"]
    ).shape == (2, 2)
    assert np.asarray(asset.task_parameters["latch_peak_force_ranges_n"]).shape == (
        2,
        2,
    )

    arena = insert_assets.build_insert_arena_xml(asset, bimanual=False)
    model = mujoco.MjModel.from_xml_path(str(arena))
    assert model.body(asset.names["peg_body"]).id > 0
    assert model.body(asset.names["socket_body"]).id > 0
    for name_key in (
        "grasp_site",
        "tip_site",
        "socket_entry_site",
        "socket_bottom_site",
        "left_latch_site",
        "right_latch_site",
    ):
        assert model.site(asset.names[name_key]).id >= 0


def test_snap_fit_episode_force_parameters_are_seed_deterministic(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=23)
    first = np.concatenate(
        [
            environment._latch_break_depths_m.copy(),
            environment._latch_peak_forces_n.copy(),
            np.asarray([environment._retention_stiffness_n_per_m]),
        ]
    )
    environment.reset(seed=23)
    repeated = np.concatenate(
        [
            environment._latch_break_depths_m.copy(),
            environment._latch_peak_forces_n.copy(),
            np.asarray([environment._retention_stiffness_n_per_m]),
        ]
    )
    environment.reset(seed=29)
    changed = np.concatenate(
        [
            environment._latch_break_depths_m.copy(),
            environment._latch_peak_forces_n.copy(),
            np.asarray([environment._retention_stiffness_n_per_m]),
        ]
    )

    np.testing.assert_allclose(first, repeated, rtol=0.0, atol=0.0)
    assert not np.allclose(first, changed)


@pytest.mark.parametrize("invalid_radius", [0.0, -0.001, np.inf, np.nan])
def test_snap_fit_rejects_invalid_guide_capture_radius(
    environment: SnapFitInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
    invalid_radius: float,
) -> None:
    parameters = environment._asset.metadata["task_parameters"]
    monkeypatch.setitem(parameters, "guide_capture_radius_m", invalid_radius)

    with pytest.raises(
        ValueError,
        match="guide_capture_radius_m must be finite and positive",
    ):
        environment._validate_snap_parameters()


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [
        ("measured_force_drop_min_n", 0.0),
        ("retention_overforce_dwell_s", np.nan),
        ("retention_overforce_threshold_n", -1.0),
    ],
)
def test_snap_fit_rejects_invalid_measured_force_evidence_parameters(
    environment: SnapFitInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
    parameter: str,
    invalid_value: float,
) -> None:
    parameters = environment._asset.metadata["task_parameters"]
    monkeypatch.setitem(parameters, parameter, invalid_value)

    with pytest.raises(
        ValueError,
        match=rf"{parameter} must be finite and positive",
    ):
        environment._validate_snap_parameters()


def test_snap_fit_retention_overforce_must_exceed_retention_band(
    environment: SnapFitInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = environment._asset.metadata["task_parameters"]
    retention_high = float(parameters["retention_force_band_n"][1])
    monkeypatch.setitem(
        parameters,
        "retention_overforce_threshold_n",
        retention_high,
    )

    with pytest.raises(
        ValueError,
        match="retention_overforce_threshold_n must exceed",
    ):
        environment._validate_snap_parameters()


def test_snap_fit_requires_retention_overforce_metadata(
    environment: SnapFitInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = environment._asset.metadata["task_parameters"]
    monkeypatch.delitem(parameters, "retention_overforce_threshold_n")

    with pytest.raises(ValueError, match="retention_overforce_threshold_n"):
        environment._validate_snap_parameters()


def test_snap_fit_latch_curve_rises_to_a_peak_then_drops() -> None:
    contact_depth = 0.004
    break_depth = 0.008
    drop_width = 0.002
    peak_force = 7.0
    drag_force = 0.75
    force = lambda depth: SnapFitInsertionEnv._latch_resistance_n(  # noqa: E731
        depth,
        guide_contact_depth_m=contact_depth,
        break_depth_m=break_depth,
        peak_force_n=peak_force,
        drop_width_m=drop_width,
        post_break_drag_n=drag_force,
    )

    assert force(contact_depth) == 0.0
    assert 0.0 < force(0.006) < force(break_depth)
    assert force(break_depth) == pytest.approx(peak_force)
    assert drag_force < force(break_depth + 0.5 * drop_width) < peak_force
    assert force(break_depth + drop_width) == pytest.approx(drag_force)
    assert force(break_depth + 3.0 * drop_width) == pytest.approx(drag_force)


def test_snap_fit_latches_require_below_to_above_break_crossing(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=45)
    environment._latch_break_depths_m = np.asarray([0.010, 0.012])
    environment._previous_latch_depth_m = 0.009

    environment._update_latch_state(
        depth_m=0.013,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=0.01,
    )

    assert environment._left_latched is True
    assert environment._right_latched is True
    assert environment._snap_crossing_pending is True


@pytest.mark.parametrize(
    ("lateral_error_m", "yaw_error_rad", "insertion_velocity_m_s"),
    [
        (0.009, 0.0, 0.01),
        (0.0, np.deg2rad(5.0), 0.01),
        (0.0, 0.0, 0.0),
    ],
)
def test_snap_fit_missed_break_crossing_cannot_late_materialize_latches(
    environment: SnapFitInsertionEnv,
    lateral_error_m: float,
    yaw_error_rad: float,
    insertion_velocity_m_s: float,
) -> None:
    environment.reset(seed=46)
    environment._latch_break_depths_m = np.asarray([0.010, 0.012])
    environment._previous_latch_depth_m = 0.009

    environment._update_latch_state(
        depth_m=0.013,
        lateral_error_m=lateral_error_m,
        yaw_error_rad=yaw_error_rad,
        insertion_velocity_m_s=insertion_velocity_m_s,
    )
    environment._update_latch_state(
        depth_m=0.013,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=0.01,
    )
    environment._update_latch_state(
        depth_m=0.014,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=0.01,
    )

    assert environment._left_latched is False
    assert environment._right_latched is False
    assert environment._snap_crossing_pending is False

    environment._update_latch_state(
        depth_m=0.009,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=-0.01,
    )
    environment._update_latch_state(
        depth_m=0.013,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=0.01,
    )
    assert environment._left_latched is True
    assert environment._right_latched is True


def test_snap_fit_measured_axial_force_uses_actor_wrench_in_fixture_frame(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=47)
    depth = float(environment._snap_parameters["guide_contact_depth_m"]) + 0.001
    measured_force = 6.25
    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=depth,
        yaw_offset_rad=np.deg2rad(2.0),
        measured_axial_force_n=measured_force,
    )
    environment._apply_task_external_forces()

    assert environment._measured_axial_wrist_force_n() == pytest.approx(
        measured_force
    )
    assert environment._measured_axial_wrist_force_signed_n() == pytest.approx(
        measured_force
    )
    info = environment._task_info_fields()
    assert info["axial_force_n"] == pytest.approx(measured_force)
    assert info["measured_axial_force_n"] == pytest.approx(measured_force)
    assert info["modeled_axial_force_n"] == pytest.approx(
        environment._last_force_components["axial_force_n"]
    )


def test_snap_fit_measured_peak_and_drop_are_sticky(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=53)
    maximum_break = float(np.max(environment._latch_break_depths_m))
    drop_width = float(
        environment._snap_parameters["latch_force_drop_width_m"]
    )
    loading_depth = maximum_break - 1.0e-5
    crossing_depth = maximum_break + 1.0e-6
    drop_depth = maximum_break + 0.5 * drop_width + 1.0e-6
    peak_force = (
        float(environment._snap_parameters["force_target_band_n"][0]) + 0.1
    )
    drop_min = float(environment._snap_parameters["measured_force_drop_min_n"])

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=loading_depth,
        latch_state=(True, False),
        measured_axial_force_signed_n=-peak_force,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._snap_loading_peak_force_n == pytest.approx(peak_force)
    assert environment._left_latched is True
    assert environment._right_latched is False

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=crossing_depth,
        measured_axial_force_signed_n=-peak_force,
    )
    environment._previous_latch_depth_m = loading_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._left_latched is True
    assert environment._right_latched is True
    assert environment._snap_peak_force_n == pytest.approx(peak_force)
    assert environment._snap_drop_window_steps_remaining > 0
    assert environment._measured_peak_force_n == pytest.approx(peak_force)
    assert environment._measured_force_drop_detected is False

    environment.env_step = 3
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=drop_depth,
        measured_axial_force_signed_n=-(peak_force - drop_min - 0.1),
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._force_drop_detected is True
    assert environment._measured_force_drop_detected is True

    environment.env_step = 4
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=drop_depth,
        measured_axial_force_signed_n=peak_force + 1.0,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._measured_force_drop_detected is True
    assert environment._snap_peak_force_n == pytest.approx(peak_force)
    assert environment._measured_peak_force_n == pytest.approx(peak_force + 1.0)


def test_snap_fit_drop_window_rejects_global_and_late_force_peaks(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=57)
    maximum_break = float(np.max(environment._latch_break_depths_m))
    drop_width = float(
        environment._snap_parameters["latch_force_drop_width_m"]
    )
    loading_depth = maximum_break - 1.0e-5
    crossing_depth = maximum_break + 1.0e-6
    post_crossing_depth = maximum_break + 0.5 * drop_width + 1.0e-6
    snap_peak = float(environment._snap_parameters["force_target_band_n"][0])
    global_peak = snap_peak + 5.0

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=0.0,
        measured_axial_force_signed_n=-global_peak,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._measured_peak_force_n == pytest.approx(global_peak)
    assert environment._snap_loading_peak_force_n == pytest.approx(0.0)

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=loading_depth,
        latch_state=(True, False),
        measured_axial_force_signed_n=-snap_peak,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    environment.env_step = 3
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=crossing_depth,
        measured_axial_force_signed_n=-snap_peak,
    )
    environment._previous_latch_depth_m = loading_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._snap_peak_force_n == pytest.approx(snap_peak)

    for offset in range(environment._SNAP_DROP_WINDOW_STEPS):
        environment.env_step = 4 + offset
        environment._set_snap_fit_to_test_pose(
            insertion_depth_m=post_crossing_depth,
            measured_axial_force_signed_n=-snap_peak,
        )
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()
    assert environment._snap_drop_window_steps_remaining == 0

    environment.env_step += 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=post_crossing_depth,
        measured_axial_force_signed_n=3.0,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    environment.env_step += 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=post_crossing_depth,
        measured_axial_force_signed_n=-2.0,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert environment._measured_peak_force_n == pytest.approx(global_peak)
    assert environment._snap_peak_force_n == pytest.approx(snap_peak)
    assert environment._measured_force_drop_detected is False


def test_snap_fit_early_guide_peak_cannot_certify_low_force_crossing(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=57)
    guide_depth = float(environment._snap_parameters["guide_contact_depth_m"])
    maximum_break = float(np.max(environment._latch_break_depths_m))
    drop_width = float(
        environment._snap_parameters["latch_force_drop_width_m"]
    )
    early_depth = guide_depth + 1.0e-4
    crossing_depth = maximum_break + 0.5 * drop_width + 1.0e-6
    early_peak = 4.5
    crossing_force = 2.5

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=early_depth,
        measured_axial_force_signed_n=-early_peak,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert environment._measured_peak_force_n == pytest.approx(early_peak)
    assert environment._snap_loading_peak_force_n == pytest.approx(0.0)

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=crossing_depth,
        measured_axial_force_signed_n=-crossing_force,
    )
    environment._previous_latch_depth_m = early_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert environment._left_latched is True
    assert environment._right_latched is True
    assert environment._force_drop_detected is True
    assert environment._snap_peak_force_n == pytest.approx(crossing_force)
    assert environment._snap_drop_window_steps_remaining == 4
    assert environment._measured_force_drop_detected is False

    for offset in range(environment._SNAP_DROP_WINDOW_STEPS):
        environment.env_step = 3 + offset
        environment._set_snap_fit_to_test_pose(
            insertion_depth_m=crossing_depth,
            measured_axial_force_signed_n=-1.0,
        )
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()

    assert environment._snap_drop_window_steps_remaining == 0
    assert environment._measured_force_drop_detected is False
    assert environment._task_info_fields()["force_peak_reached"] is False


def test_snap_fit_local_peak_allows_four_sample_ema_drop(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=58)
    maximum_break = float(np.max(environment._latch_break_depths_m))
    drop_width = float(
        environment._snap_parameters["latch_force_drop_width_m"]
    )
    loading_depth = maximum_break - 1.0e-5
    crossing_depth = maximum_break + 1.0e-6
    drop_depth = maximum_break + 0.5 * drop_width + 1.0e-6
    peak_force = 4.5

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=loading_depth,
        latch_state=(True, False),
        measured_axial_force_signed_n=-peak_force,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=crossing_depth,
        measured_axial_force_signed_n=-peak_force,
    )
    environment._previous_latch_depth_m = loading_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert environment._snap_peak_force_n == pytest.approx(peak_force)
    assert environment._snap_drop_window_steps_remaining == 4

    filtered_post_crossing_force = (4.2, 4.0, 3.8, 3.7)
    for offset, measured_force in enumerate(filtered_post_crossing_force):
        environment.env_step = 3 + offset
        environment._set_snap_fit_to_test_pose(
            insertion_depth_m=drop_depth,
            measured_axial_force_signed_n=-measured_force,
        )
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()
        if offset < 3:
            assert environment._measured_force_drop_detected is False

    assert environment._force_drop_detected is True
    assert environment._measured_force_drop_detected is True
    assert environment._snap_drop_window_steps_remaining == 0


def test_snap_fit_partial_latch_retry_cannot_reuse_stale_peak(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=59)
    environment._latch_break_depths_m = np.asarray([0.007, 0.012])
    early_depth = 0.0069
    first_crossing_depth = 0.008
    missed_final_crossing_depth = 0.013001
    retry_depth = 0.011
    early_peak = 4.5
    crossing_force = 2.5

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=early_depth,
        measured_axial_force_signed_n=-early_peak,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=first_crossing_depth,
        measured_axial_force_signed_n=-crossing_force,
    )
    environment._previous_latch_depth_m = early_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert (environment._left_latched, environment._right_latched) == (
        True,
        False,
    )

    environment.env_step = 3
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=missed_final_crossing_depth,
        xy_offset=(0.002, 0.0),
        measured_axial_force_signed_n=-crossing_force,
    )
    environment._previous_latch_depth_m = first_crossing_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert (environment._left_latched, environment._right_latched) == (
        True,
        False,
    )
    np.testing.assert_allclose(
        environment._snap_loading_force_history_n,
        0.0,
    )

    environment.env_step = 4
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=retry_depth,
        measured_axial_force_signed_n=-crossing_force,
    )
    environment._previous_latch_depth_m = missed_final_crossing_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = -insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert (environment._left_latched, environment._right_latched) == (
        True,
        False,
    )
    assert environment._snap_loading_peak_force_n == pytest.approx(0.0)

    environment.env_step = 5
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=missed_final_crossing_depth,
        measured_axial_force_signed_n=-crossing_force,
    )
    environment._previous_latch_depth_m = retry_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert (environment._left_latched, environment._right_latched) == (
        True,
        True,
    )
    assert environment._snap_peak_force_n == pytest.approx(crossing_force)
    assert environment._measured_force_drop_detected is False


def test_snap_fit_drop_window_invalidates_on_tensile_branch(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=60)
    maximum_break = float(np.max(environment._latch_break_depths_m))
    drop_width = float(
        environment._snap_parameters["latch_force_drop_width_m"]
    )
    loading_depth = maximum_break - 1.0e-5
    crossing_depth = maximum_break + 1.0e-6
    drop_depth = maximum_break + 0.5 * drop_width + 1.0e-6
    peak_force = 4.5

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=loading_depth,
        latch_state=(True, False),
        measured_axial_force_signed_n=-peak_force,
    )
    insertion_axis = environment._snap_geometry()[3]
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=crossing_depth,
        measured_axial_force_signed_n=-peak_force,
    )
    environment._previous_latch_depth_m = loading_depth
    environment._data.qvel[
        environment._peg_qvel_adr : environment._peg_qvel_adr + 3
    ] = insertion_axis * 0.01
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._snap_drop_window_steps_remaining == 4

    environment.env_step = 3
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=drop_depth,
        measured_axial_force_signed_n=2.5,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()

    assert environment._force_drop_detected is True
    assert environment._snap_drop_window_steps_remaining == 0
    assert environment._measured_force_drop_detected is False


def test_snap_fit_analytical_forces_vanish_outside_capture_radius(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=31)
    capture_radius = float(
        environment._snap_parameters["guide_capture_radius_m"]
    )
    deep_depth = float(environment._rl_socket_height) + 0.002
    inside = environment._analytical_force_components(
        depth_m=deep_depth,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=0.0,
    )
    assert inside["guide_force_n"] > 0.0
    assert inside["latch_force_n"] > 0.0
    assert inside["bottom_force_n"] > 0.0

    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=deep_depth,
        xy_offset=(capture_radius + 0.001, 0.0),
    )
    environment.env_step = 0
    environment._apply_task_external_forces()

    outside = environment._last_force_components
    for key in (
        "axial_force_n",
        "axial_force_signed_n",
        "bottom_force_n",
        "guide_force_n",
        "jam_force_n",
        "latch_force_n",
        "lateral_force_n",
        "yaw_torque_nm",
    ):
        assert outside[key] == pytest.approx(0.0)
    assert outside["retention_active"] is False
    assert outside["retention_force_n"] == pytest.approx(0.0)
    assert environment._left_latched is False
    assert environment._right_latched is False
    np.testing.assert_allclose(
        environment._data.xfrc_applied[environment._peg_body_id],
        np.zeros(6),
        rtol=0.0,
        atol=0.0,
    )


def test_snap_fit_full_release_distance_clears_both_seated_latches(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=37)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
    )
    assert environment._seat_reached is True

    release_distance = float(
        environment._snap_parameters["retention_release_distance_m"]
    )
    environment._update_latch_state(
        depth_m=seated_depth - release_distance,
        lateral_error_m=0.0,
        yaw_error_rad=0.0,
        insertion_velocity_m_s=-0.01,
    )

    assert release_distance == pytest.approx(0.0045)
    assert environment._left_latched is False
    assert environment._right_latched is False
    assert environment._released is True


@pytest.mark.parametrize("latch_state", [(True, False), (False, True)])
def test_snap_fit_one_latch_never_produces_retention_force(
    environment: SnapFitInsertionEnv,
    latch_state: tuple[bool, bool],
) -> None:
    environment.reset(seed=41)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=latch_state,
    )
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth - 0.002,
        upward_velocity_m_s=0.01,
    )

    force = environment._current_force_components()
    assert force["retention_active"] is False
    assert force["retention_force_n"] == pytest.approx(0.0)


def test_snap_fit_retention_dwell_requires_sticky_seat_reached(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=43)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
        seat_reached=False,
    )
    retention_low, retention_high = (
        float(value)
        for value in environment._snap_parameters["retention_force_band_n"]
    )
    environment._retention_stiffness_n_per_m = 2000.0
    target_force = retention_low + 0.1 * (retention_high - retention_low)
    retreat = target_force / environment._retention_stiffness_n_per_m
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth - retreat,
        upward_velocity_m_s=0.01,
        measured_axial_force_n=target_force,
    )

    for step in range(environment._retention_dwell_required_steps):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()
    assert environment._seat_reached is False
    assert environment._retention_dwell_steps == 0
    assert environment._retention_validated is False

    environment._seat_reached = True
    for step in range(
        environment._retention_dwell_required_steps,
        2 * environment._retention_dwell_required_steps,
    ):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()
    assert environment._seat_reached is True
    assert environment._retention_dwell_steps == (
        environment._retention_dwell_required_steps
    )
    assert environment._retention_validated is True


def test_snap_fit_success_rejects_geometry_only_and_damage(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=5)
    seated_depth = environment._rl_socket_height - 0.5 * float(
        environment._snap_parameters["seat_margin_m"]
    )
    environment._set_snap_fit_to_test_pose(insertion_depth_m=seated_depth)
    assert environment._task_info_fields()["geometry_success"] is True
    assert environment._compute_success_metrics() is False

    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
        retention_dwell_steps=environment._retention_dwell_required_steps,
        damaged=False,
        released=False,
        measured_axial_force_n=float(
            np.mean(environment._snap_parameters["retention_force_band_n"])
        ),
        force_drop_detected=True,
        measured_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        snap_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        measured_force_drop_detected=True,
    )
    assert environment._compute_success_metrics() is True

    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        damaged=True,
    )
    assert environment._compute_success_metrics() is False


@pytest.mark.parametrize(
    ("missing_evidence", "override"),
    [
        ("analytical drop", {"force_drop_detected": False}),
        (
            "snap peak",
            {"snap_peak_force_n": 0.0},
        ),
        (
            "measured drop",
            {"measured_force_drop_detected": False},
        ),
    ],
)
def test_snap_fit_final_success_requires_each_measured_evidence_gate(
    environment: SnapFitInsertionEnv,
    missing_evidence: str,
    override: dict[str, float | bool],
) -> None:
    environment.reset(seed=59)
    parameters = environment._snap_parameters
    kwargs: dict[str, float | bool] = {
        "measured_axial_force_n": float(
            np.mean(parameters["retention_force_band_n"])
        ),
        "force_drop_detected": True,
        "measured_peak_force_n": float(parameters["force_target_band_n"][0]),
        "snap_peak_force_n": float(parameters["force_target_band_n"][0]),
        "measured_force_drop_detected": True,
    }
    kwargs.update(override)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=float(environment._rl_socket_height),
        latch_state=(True, True),
        retention_dwell_steps=environment._retention_dwell_required_steps,
        retention_overforce_dwell_steps=0,
        damaged=False,
        released=False,
        **kwargs,
    )

    assert environment._compute_success_metrics() is False, missing_evidence


def test_snap_fit_final_success_requires_seat_relative_retained_depth(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=60)
    parameters = environment._snap_parameters
    retained_depth = float(environment._rl_socket_height) - float(
        parameters["retention_release_distance_m"]
    )
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=retained_depth - 0.0001,
        latch_state=(True, True),
        retention_dwell_steps=environment._retention_dwell_required_steps,
        damaged=False,
        seat_reached=True,
        released=False,
        measured_axial_force_n=float(
            np.mean(parameters["retention_force_band_n"])
        ),
        force_drop_detected=True,
        measured_peak_force_n=float(parameters["force_target_band_n"][0]),
        snap_peak_force_n=float(parameters["force_target_band_n"][0]),
        measured_force_drop_detected=True,
    )

    assert environment._compute_success_metrics() is False


def test_snap_fit_reset_clears_all_measured_force_evidence(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=61)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=float(environment._rl_socket_height),
        latch_state=(True, True),
        retention_dwell_steps=environment._retention_dwell_required_steps,
        retention_overforce_dwell_steps=(
            environment._retention_overforce_dwell_required_steps - 1
        ),
        measured_axial_force_n=6.0,
        force_drop_detected=True,
        measured_peak_force_n=8.0,
        snap_peak_force_n=7.0,
        measured_force_drop_detected=True,
    )
    environment._last_retention_overforce_condition = True
    environment._snap_loading_peak_force_n = 6.0
    environment._snap_loading_force_history_n[:] = (4.0, 5.0, 6.0)
    environment._snap_drop_reference_peak_force_n = 7.0
    environment._snap_drop_window_steps_remaining = 2
    environment._snap_crossing_pending = True

    environment.reset(seed=61)

    assert environment._force_drop_detected is False
    assert environment._measured_force_drop_detected is False
    assert environment._measured_peak_force_n == pytest.approx(0.0)
    assert environment._snap_peak_force_n == pytest.approx(0.0)
    assert environment._snap_loading_peak_force_n == pytest.approx(0.0)
    np.testing.assert_allclose(
        environment._snap_loading_force_history_n,
        0.0,
    )
    assert environment._snap_drop_reference_peak_force_n == pytest.approx(0.0)
    assert environment._snap_drop_window_steps_remaining == 0
    assert environment._snap_crossing_pending is False
    assert environment._last_measured_axial_force_n == pytest.approx(0.0)
    assert environment._last_measured_axial_force_signed_n == pytest.approx(0.0)
    assert environment._retention_dwell_steps == 0
    assert environment._retention_validated is False
    assert environment._retention_overforce_dwell_steps == 0
    assert environment._retention_overforce_failed is False
    assert environment._last_retention_overforce_condition is False


def test_snap_fit_retention_dwell_accepts_an_in_band_static_hold(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=11)
    seated_depth = environment._rl_socket_height - 0.25 * float(
        environment._snap_parameters["seat_margin_m"]
    )
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
        force_drop_detected=True,
        measured_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        snap_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        measured_force_drop_detected=True,
    )
    retention_low, retention_high = (
        float(value)
        for value in environment._snap_parameters["retention_force_band_n"]
    )
    target_force = retention_low + 0.1 * (retention_high - retention_low)
    retreat = target_force / environment._retention_stiffness_n_per_m
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth - retreat,
        upward_velocity_m_s=0.01,
        measured_axial_force_n=target_force,
    )

    for step in range(environment._retention_dwell_required_steps):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()
        environment._data.qvel[
            environment._peg_qvel_adr : environment._peg_qvel_adr + 3
        ] = 0.0

    force = environment._current_force_components()
    assert force["retention_active"] is True
    assert force["retention_force_n"] == pytest.approx(target_force)
    assert environment._last_measured_axial_force_n == pytest.approx(
        target_force
    )
    assert environment._retention_validated is True
    assert environment._retention_dwell_steps == (
        environment._retention_dwell_required_steps
    )
    insertion_axis = environment._snap_geometry()[3]
    applied_force = environment._data.xfrc_applied[environment._peg_body_id, :3]
    assert np.dot(applied_force, insertion_axis) > 0.0


def test_snap_fit_modeled_retention_force_cannot_qualify_without_measurement(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=67)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
        force_drop_detected=True,
        measured_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        snap_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        measured_force_drop_detected=True,
    )
    retention_low, retention_high = (
        float(value)
        for value in environment._snap_parameters["retention_force_band_n"]
    )
    target_force = retention_low + 0.1 * (retention_high - retention_low)
    retreat = target_force / environment._retention_stiffness_n_per_m
    withdrawn_depth = seated_depth - retreat
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=withdrawn_depth,
        upward_velocity_m_s=0.01,
        measured_axial_force_n=0.0,
    )

    for step in range(environment._retention_dwell_required_steps):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()

    assert environment._last_force_components["retention_force_n"] == (
        pytest.approx(target_force)
    )
    assert environment._retention_dwell_steps == 0
    assert environment._retention_validated is False

    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=withdrawn_depth,
        measured_axial_force_n=target_force,
    )
    for step in range(
        environment._retention_dwell_required_steps,
        2 * environment._retention_dwell_required_steps,
    ):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()

    assert environment._retention_dwell_steps == (
        environment._retention_dwell_required_steps
    )
    assert environment._retention_validated is True
    assert environment._compute_success_metrics() is True

    environment.env_step = 2 * environment._retention_dwell_required_steps
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=withdrawn_depth,
        measured_axial_force_n=0.0,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._retention_dwell_steps == 0
    assert environment._retention_validated is False
    assert environment._compute_success_metrics() is False


@pytest.mark.parametrize("exploit", ["compression", "tiny_withdrawal"])
def test_snap_fit_retention_rejects_signed_and_displacement_exploits(
    environment: SnapFitInsertionEnv,
    exploit: str,
) -> None:
    environment.reset(seed=69)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
    )
    target_force = float(
        np.mean(environment._snap_parameters["retention_force_band_n"])
    )
    if exploit == "compression":
        withdrawal = target_force / environment._retention_stiffness_n_per_m
        measured_force_signed = -target_force
    else:
        withdrawal = 0.5e-6
        measured_force_signed = target_force
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth - withdrawal,
        upward_velocity_m_s=0.01,
        measured_axial_force_signed_n=measured_force_signed,
    )

    for step in range(environment._retention_dwell_required_steps):
        environment.env_step = step
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()

    info = environment._task_info_fields()
    assert info["measured_axial_force_n"] == pytest.approx(target_force)
    assert info["measured_axial_force_signed_n"] == pytest.approx(
        measured_force_signed
    )
    assert info["retention_force_in_band"] is False
    assert environment._retention_dwell_steps == 0
    assert environment._retention_validated is False
    if exploit == "compression":
        assert info["measured_retention_force_in_band"] is False
        assert info["modeled_retention_force_in_band"] is True
    else:
        assert info["measured_retention_force_in_band"] is True
        assert info["modeled_retention_force_in_band"] is False


def test_snap_fit_retention_overforce_requires_consecutive_measured_dwell(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=71)
    seated_depth = float(environment._rl_socket_height)
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
    )
    retention_force = float(
        np.mean(environment._snap_parameters["retention_force_band_n"])
    )
    withdrawn_depth = (
        seated_depth
        - retention_force / environment._retention_stiffness_n_per_m
    )
    overforce = float(
        environment._snap_parameters["retention_overforce_threshold_n"]
    ) + 0.5

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=withdrawn_depth,
        upward_velocity_m_s=0.01,
        measured_axial_force_n=overforce,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._retention_overforce_dwell_steps == 1

    environment.env_step = 2
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=withdrawn_depth,
        measured_axial_force_n=retention_force,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._retention_overforce_dwell_steps == 0

    for offset in range(environment._retention_overforce_dwell_required_steps):
        environment.env_step = 3 + offset
        environment._set_snap_fit_to_test_pose(
            insertion_depth_m=withdrawn_depth,
            measured_axial_force_n=overforce,
        )
        environment._apply_task_external_forces()
        environment._update_measured_force_evidence()

    assert environment._damaged is True
    assert environment._released is True
    assert environment._left_latched is False
    assert environment._right_latched is False
    assert environment._retention_dwell_steps == 0
    assert environment._retention_overforce_dwell_steps == (
        environment._retention_overforce_dwell_required_steps
    )
    assert environment._retention_overforce_failed is True
    assert environment._compute_success_metrics() is False
    assert environment._task_info_fields()[
        "retention_overforce_dwell_fraction"
    ] == pytest.approx(1.0)

    environment.env_step += 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        measured_axial_force_n=0.0,
    )
    environment._apply_task_external_forces()
    environment._update_measured_force_evidence()
    assert environment._damaged is True
    assert environment._released is True
    assert environment._left_latched is False
    assert environment._right_latched is False


def test_snap_fit_force_target_reward_uses_measured_not_modeled_force(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=73)
    depth = float(environment._snap_parameters["guide_contact_depth_m"]) + 0.001

    environment.env_step = 1
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=depth,
        measured_axial_force_n=0.0,
    )
    environment._apply_task_external_forces()
    modeled_force = float(environment._last_force_components["axial_force_n"])
    zero_metrics = environment.compute_task_metrics()
    zero_reward = environment._adjust_task_reward_components(zero_metrics, {})

    environment.env_step = 2
    measured_target = float(
        np.mean(environment._snap_parameters["force_target_band_n"])
    )
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=depth,
        measured_axial_force_signed_n=measured_target,
    )
    environment._apply_task_external_forces()
    tensile_metrics = environment.compute_task_metrics()
    tensile_reward = environment._adjust_task_reward_components(
        tensile_metrics,
        {},
    )

    environment.env_step = 3
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=depth,
        measured_axial_force_signed_n=-measured_target,
    )
    environment._apply_task_external_forces()
    measured_metrics = environment.compute_task_metrics()
    measured_reward = environment._adjust_task_reward_components(
        measured_metrics,
        {},
    )

    assert modeled_force > 0.0
    assert environment._last_force_components["axial_force_n"] == pytest.approx(
        modeled_force
    )
    assert zero_reward["reward_force_target"] == pytest.approx(0.0)
    assert tensile_reward["reward_force_target"] == pytest.approx(0.0)
    assert measured_reward["reward_force_target"] > 0.0


def test_snap_fit_benchmark_reports_force_latch_and_safety_conditions(
    environment: SnapFitInsertionEnv,
) -> None:
    environment.reset(seed=3)
    seat_depth = float(environment._rl_socket_height)
    retention_force = float(
        np.mean(environment._snap_parameters["retention_force_band_n"])
    )
    seated_depth = (
        seat_depth
        - retention_force / environment._retention_stiffness_n_per_m
    )
    environment._set_snap_fit_to_test_pose(
        insertion_depth_m=seated_depth,
        latch_state=(True, True),
        maximum_latched_depth_m=seat_depth,
        retention_dwell_steps=environment._retention_dwell_required_steps,
        damaged=False,
        seat_reached=True,
        released=False,
        measured_axial_force_signed_n=retention_force,
        force_drop_detected=True,
        measured_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        snap_peak_force_n=float(
            environment._snap_parameters["force_target_band_n"][0]
        ),
        measured_force_drop_detected=True,
    )

    metrics = environment.benchmark_metrics()
    assert metrics["insertion_depth_m"] == pytest.approx(seated_depth)
    assert metrics["left_latched"] is True
    assert metrics["right_latched"] is True
    assert metrics["damaged"] is False
    assert metrics["retention_dwell_steps"] == (
        environment._retention_dwell_required_steps
    )
    assert metrics["retention_dwell_fraction"] == pytest.approx(1.0)
    assert metrics["conditions"]["both_latched"] is True
    assert metrics["conditions"]["force_peak_reached"] is True
    assert metrics["conditions"]["force_drop_detected"] is True
    assert metrics["conditions"]["retention_force_in_band"] is True
    assert metrics["conditions"]["retention_test_complete"] is True
    assert metrics["conditions"]["undamaged"] is True
    assert metrics["conditions"]["snap_fit_complete"] is True
    assert metrics["conditions"]["task_geometry_valid"] is True
