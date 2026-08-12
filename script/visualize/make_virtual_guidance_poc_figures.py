"""Render staged figures for the Virtual Guidance Wrench proof of concept."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from benchmark.virtual_guidance_poc import (
    PHASE_NAMES,
    PHYSICS_DT_S,
    load_zarr,
)


PALETTE = {
    "target": "#7884B4",
    "actual": "#0F4D92",
    "force": "#9A4D8E",
    "contact": "#E4CCD8",
    "accent": "#B64342",
    "teal": "#42949E",
    "neutral": "#767676",
}


def _style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["legend.frameon"] = False


def _panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.14,
        1.06,
        label,
        transform=axis.transAxes,
        fontweight="bold",
        fontsize=8,
        va="top",
    )


def _save(fig: plt.Figure, stem: Path, *, final: bool = False) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    formats = (("svg", 300), ("png", 300))
    if final:
        formats += (("pdf", 300), ("tiff", 600))
    outputs = []
    for suffix, dpi in formats:
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)
    return outputs


def make_calibration_figure(input_path: Path, output_stem: Path) -> list[Path]:
    """Show wrist zeroing, sign correctness, and force authority."""

    arrays, metadata = load_zarr(input_path)
    time_s = arrays["timestamp"]
    target_z_mm = (
        arrays["target_position"][:, 2] - arrays["actual_position"][0, 2]
    ) * 1_000.0
    actual_z_mm = (
        arrays["actual_position"][1:, 2] - arrays["actual_position"][0, 2]
    ) * 1_000.0
    force_z = arrays["external_wrench"][:, 2]
    truth_force_z = arrays["contact_truth_wrench"][:, 2]
    contact = arrays["contact_pre"]
    onset = int(metadata["contact_onset_step"])
    threshold = int(metadata["threshold_step"])

    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.3))
    zeroing = arrays["zeroing_sensor_wrench_raw"]
    zeroing_time = np.arange(zeroing.shape[0]) * PHYSICS_DT_S
    for index, (name, color) in enumerate(
        zip(("Fx", "Fy", "Fz"), (PALETTE["teal"], PALETTE["target"], PALETTE["force"]))
    ):
        axes[0, 0].plot(
            zeroing_time,
            zeroing[:, index],
            color=color,
            lw=0.9,
            label=name,
        )
    axes[0, 0].axvspan(
        zeroing_time[-1] - float(metadata["wrist_zeroing"]["averaging_s"]),
        zeroing_time[-1],
        color=PALETTE["contact"],
        alpha=0.55,
        label="Tare window",
    )
    axes[0, 0].set(xlabel="Time (s)", ylabel="Local wrist force (N)")
    axes[0, 0].set_title("No-contact run-specific zeroing")
    axes[0, 0].legend(loc="best", ncol=2)

    axes[0, 1].plot(time_s, target_z_mm, color=PALETTE["target"], lw=1.3, label="Target")
    axes[0, 1].plot(time_s, actual_z_mm, color=PALETTE["actual"], lw=1.3, label="Actual")
    axes[0, 1].axvline(time_s[onset], color=PALETTE["accent"], ls="--", lw=0.9)
    axes[0, 1].set(xlabel="Time (s)", ylabel="TCP z displacement (mm)")
    axes[0, 1].set_title("Safe Cartesian probe")
    axes[0, 1].legend(loc="lower left")

    axes[1, 0].fill_between(
        time_s,
        0.0,
        1.0,
        where=contact,
        transform=axes[1, 0].get_xaxis_transform(),
        color=PALETTE["contact"],
        alpha=0.7,
        label="Peg--socket contact",
    )
    axes[1, 0].plot(
        time_s,
        truth_force_z,
        color=PALETTE["neutral"],
        lw=1.0,
        label="Contact truth (evaluation)",
    )
    axes[1, 0].plot(
        time_s,
        force_z,
        color=PALETTE["force"],
        lw=1.3,
        ls="--",
        label="Wrist estimate (used)",
    )
    axes[1, 0].axhline(5.0, color=PALETTE["accent"], ls="--", lw=0.9)
    axes[1, 0].axvline(time_s[threshold], color=PALETTE["neutral"], ls=":", lw=0.9)
    axes[1, 0].set(xlabel="Time (s)", ylabel="World normal force (N)")
    axes[1, 0].set_title("Wrist sign/frame validation")
    axes[1, 0].legend(loc="upper left", fontsize=6)

    target_penetration_mm = np.maximum(
        arrays["target_position"][onset, 2]
        - arrays["target_position"][onset : threshold + 1, 2],
        0.0,
    ) * 1_000.0
    force_fit = force_z[onset : threshold + 1]
    slope = float(metadata["target_force_authority_n_per_m"]) / 1_000.0
    intercept = float(metadata["target_force_intercept_n"])
    x_line = np.linspace(0.0, max(float(target_penetration_mm.max()), 0.1), 100)
    axes[1, 1].scatter(
        target_penetration_mm,
        force_fit,
        s=5,
        alpha=0.45,
        color=PALETTE["teal"],
        edgecolors="none",
    )
    axes[1, 1].plot(
        x_line,
        slope * x_line + intercept,
        color=PALETTE["actual"],
        lw=1.4,
        label=fr"{float(metadata['target_force_authority_n_per_m']) / 1_000.0:.2f} N mm$^{{-1}}$",
    )
    axes[1, 1].set(xlabel="Target penetration after onset (mm)", ylabel="Normal force (N)")
    axes[1, 1].set_title("Measured force authority")
    axes[1, 1].legend(loc="upper left")

    for label, axis in zip(("a", "b", "c", "d"), axes.flat):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Wrist-only calibration precedes the frozen 5 N contact trajectory",
        y=1.01,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def _phase_spans(axis: plt.Axes, time_s: np.ndarray, phase: np.ndarray) -> None:
    colors = {
        0: "#F2F2F2",
        1: "#E0F0F0",
        2: "#F2F2F2",
        3: "#F0E0D0",
        4: "#E4CCD8",
        5: "#E0E0F0",
    }
    starts = np.r_[0, np.flatnonzero(np.diff(phase) != 0) + 1]
    ends = np.r_[starts[1:], phase.shape[0]]
    for start, end in zip(starts, ends):
        axis.axvspan(
            time_s[start],
            time_s[min(end - 1, time_s.shape[0] - 1)],
            color=colors[int(phase[start])],
            alpha=0.45,
            lw=0.0,
        )


def make_demonstration_figure(input_path: Path, output_stem: Path) -> list[Path]:
    """Show the one frozen trajectory and its contact evidence."""

    arrays, metadata = load_zarr(input_path)
    time_s = arrays["timestamp"]
    phase = arrays["phase"]
    actual = arrays["actual_position"][1:]
    target = arrays["target_position"]
    origin = arrays["actual_position"][0]
    force_z = arrays["contact_truth_wrench"][:, 2]
    measured_force_z = arrays["external_wrench"][:, 2]
    contact = arrays["contact_pre"]

    _style()
    fig = plt.figure(figsize=(7.2, 4.25))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.1, 1.0, 1.0))
    path_axis = fig.add_subplot(grid[:, 0])
    position_axis = fig.add_subplot(grid[0, 1:])
    force_axis = fig.add_subplot(grid[1, 1:])

    phase_colors = {
        0: "#A8A8A8",
        1: "#42949E",
        2: "#A8A8A8",
        3: "#E28E2C",
        4: "#9A4D8E",
        5: "#7884B4",
    }
    for phase_id in np.unique(phase):
        mask = phase == phase_id
        path_axis.scatter(
            (actual[mask, 0] - origin[0]) * 1_000.0,
            (actual[mask, 2] - origin[2]) * 1_000.0,
            s=3,
            color=phase_colors[int(phase_id)],
            label=PHASE_NAMES[int(phase_id)],
            rasterized=True,
        )
    path_axis.set(
        xlabel="TCP x displacement (mm)",
        ylabel="TCP z displacement (mm)",
        title="One frozen demonstration",
    )
    path_axis.invert_yaxis()
    path_axis.legend(loc="lower left", ncol=2, fontsize=6)

    _phase_spans(position_axis, time_s, phase)
    position_axis.plot(
        time_s,
        (target[:, 0] - origin[0]) * 1_000.0,
        color=PALETTE["target"],
        lw=1.0,
        ls="--",
        label="Target x",
    )
    position_axis.plot(
        time_s,
        (actual[:, 0] - origin[0]) * 1_000.0,
        color=PALETTE["teal"],
        lw=1.2,
        label="Actual x",
    )
    position_axis.plot(
        time_s,
        (target[:, 2] - origin[2]) * 1_000.0,
        color=PALETTE["neutral"],
        lw=1.0,
        ls="--",
        label="Target z",
    )
    position_axis.plot(
        time_s,
        (actual[:, 2] - origin[2]) * 1_000.0,
        color=PALETTE["actual"],
        lw=1.2,
        label="Actual z",
    )
    position_axis.set(xlabel="Time (s)", ylabel="Displacement (mm)")
    position_axis.set_title("Executed motion, not command, defines the label")
    position_axis.legend(loc="lower left", ncol=2)

    _phase_spans(force_axis, time_s, phase)
    force_axis.fill_between(
        time_s,
        0.0,
        1.0,
        where=contact,
        transform=force_axis.get_xaxis_transform(),
        color=PALETTE["contact"],
        alpha=0.7,
    )
    force_axis.plot(
        time_s,
        force_z,
        color=PALETTE["neutral"],
        lw=1.0,
        label="Contact truth (evaluation)",
    )
    force_axis.plot(
        time_s,
        measured_force_z,
        color=PALETTE["force"],
        lw=1.2,
        ls="--",
        label="Wrist estimate (labels)",
    )
    force_axis.axhline(5.0, color=PALETTE["accent"], ls="--", lw=0.9)
    force_axis.text(
        time_s[-1] * 0.73,
        5.15,
        f"hold mean {float(metadata['demonstration_hold_mean_normal_force_n']):.2f} N",
        color=PALETTE["accent"],
    )
    force_axis.set(xlabel="Time (s)", ylabel="World normal force (N)")
    force_axis.set_title("Contact establishment, hold and release")
    force_axis.legend(loc="upper left")

    for label, axis in zip(("a", "b", "c"), (path_axis, position_axis, force_axis)):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "The single demonstration separates free motion from sustained contact",
        y=1.0,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def make_label_figure(input_path: Path, output_stem: Path) -> list[Path]:
    """Show guidance labels at both rates and exact offline reconstruction."""

    arrays, metadata = load_zarr(input_path)
    time_500 = arrays["timestamp"]
    time_50 = arrays["policy_timestamp"]
    phase = arrays["phase"]
    guidance_500 = arrays["guidance_wrench_500hz"]
    guidance_50 = arrays["guidance_wrench_50hz"]

    _style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    _phase_spans(axes[0], time_500, phase)
    for index, (label, color) in enumerate(
        zip(("x", "y", "z"), (PALETTE["teal"], PALETTE["target"], PALETTE["force"]))
    ):
        axes[0].plot(
            time_500,
            guidance_500[:, index],
            color=color,
            lw=0.9,
            label=label,
        )
    axes[0].set(xlabel="Time (s)", ylabel="Guidance force (N)")
    axes[0].set_title("500 Hz inverse labels")
    axes[0].legend(loc="lower left", ncol=3, title="World axis")

    axes[1].plot(
        time_500,
        guidance_500[:, 2],
        color=PALETTE["neutral"],
        lw=0.8,
        alpha=0.7,
        label="500 Hz oracle",
    )
    axes[1].step(
        time_50,
        guidance_50[:, 2],
        where="post",
        color=PALETTE["force"],
        lw=1.2,
        label="50 Hz policy",
    )
    axes[1].set(xlabel="Time (s)", ylabel="$w_{g,z}$ (N)")
    axes[1].set_title("Policy-rate bandwidth")
    axes[1].legend(loc="lower left")

    position_error_um = arrays["forward_position_error_m"] * 1.0e6
    twist_error = arrays["forward_twist_max_abs_error"]
    axes[2].semilogy(
        np.arange(position_error_um.size) * PHYSICS_DT_S,
        np.maximum(position_error_um, 1.0e-12),
        color=PALETTE["actual"],
        lw=1.1,
        label="Pose error (µm)",
    )
    twin = axes[2].twinx()
    twin.semilogy(
        np.arange(twist_error.size) * PHYSICS_DT_S,
        np.maximum(twist_error, 1.0e-20),
        color=PALETTE["accent"],
        lw=1.0,
        label="Twist max error",
    )
    axes[2].set(xlabel="Time (s)", ylabel="Pose reconstruction error (µm)")
    twin.set_ylabel("Twist max error")
    axes[2].set_title("Discrete inverse/forward identity")
    axes[2].text(
        0.05,
        0.12,
        f"RMSE {float(metadata['identity']['forward_position_rmse_m']) * 1e6:.1e} µm",
        transform=axes[2].transAxes,
        color=PALETTE["actual"],
    )

    for label, axis in zip(("a", "b", "c"), axes):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Inverse virtual dynamics yields rate-specific guidance actions",
        y=1.02,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def make_free_replay_figure(
    demonstration_path: Path,
    replay_root: Path,
    output_stem: Path,
) -> list[Path]:
    """Compare rate-matched motion and guidance replay in free space."""

    demonstration, metadata = load_zarr(demonstration_path)
    motion_500, _ = load_zarr(replay_root / "motion_oracle_500hz.zarr")
    motion_50, _ = load_zarr(replay_root / "motion_policy_50hz.zarr")
    guidance_500, _ = load_zarr(replay_root / "oracle_500hz.zarr")
    guidance_50, _ = load_zarr(replay_root / "policy_50hz.zarr")
    summary = json.loads((replay_root / "summary.json").read_text(encoding="utf-8"))
    free_end = int(metadata["trajectory_boundaries"]["free_end"])
    time_s = demonstration["timestamp"][:free_end]
    origin_x = demonstration["actual_position"][0, 0]
    demo_x = (demonstration["actual_position"][1 : free_end + 1, 0] - origin_x) * 1_000.0
    demo_position = demonstration["actual_position"][1 : free_end + 1]

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.8))
    for axis, motion, guidance, title in zip(
        axes[0, :2],
        (motion_500, motion_50),
        (guidance_500, guidance_50),
        ("500 Hz oracle", "50 Hz chunked policy"),
    ):
        motion_x = (
            motion["actual_position"][1 : free_end + 1, 0] - origin_x
        ) * 1_000.0
        guidance_x = (
            guidance["actual_position"][1 : free_end + 1, 0] - origin_x
        ) * 1_000.0
        axis.plot(time_s, demo_x, color=PALETTE["neutral"], lw=1.0, label="Demo")
        axis.plot(
            time_s,
            motion_x,
            color=PALETTE["teal"],
            lw=1.2,
            label="Motion replay",
        )
        axis.plot(
            time_s,
            guidance_x,
            color=PALETTE["force"],
            lw=1.2,
            ls="--",
            label="Guidance replay",
        )
        axis.set(xlabel="Time (s)", ylabel="TCP x displacement (mm)")
        axis.set_title(title)
        axis.legend(loc="upper right")

    for name, replay, color, style in (
        ("Motion 500", motion_500, PALETTE["actual"], "-"),
        ("Guidance 500", guidance_500, PALETTE["force"], "--"),
        ("Motion 50", motion_50, PALETTE["teal"], "-"),
        ("Guidance 50", guidance_50, PALETTE["accent"], "--"),
    ):
        error = 1.0e3 * np.linalg.norm(
            replay["actual_position"][1 : free_end + 1] - demo_position,
            axis=1,
        )
        axes[0, 2].plot(time_s, error, color=color, ls=style, lw=1.0, label=name)
    axes[0, 2].set(xlabel="Time (s)", ylabel="Position error (mm)")
    axes[0, 2].set_title("Same inner-servo error floor")
    axes[0, 2].legend(loc="upper right", fontsize=5.8, ncol=2)

    metric_names = ("RMSE", "P95", "Max", "Final", "Orient.")
    keys = (
        "position_rmse_m",
        "position_p95_m",
        "position_max_m",
        "position_final_m",
        "orientation_rmse_deg",
    )
    margins = np.asarray([0.00025, 0.0005, 0.0005, 0.00025, 0.1])
    oracle_ratios = np.asarray(
        [summary["oracle_noninferiority"]["guidance_minus_motion"][key] for key in keys]
    ) / margins
    policy_ratios = np.asarray(
        [summary["policy_noninferiority"]["guidance_minus_motion"][key] for key in keys]
    ) / margins
    x = np.arange(len(metric_names))
    width = 0.36
    axes[1, 0].bar(
        x - width / 2,
        oracle_ratios,
        width,
        color="#B4C0E4",
        edgecolor=PALETTE["target"],
        lw=0.7,
        label="500 Hz",
    )
    axes[1, 0].bar(
        x + width / 2,
        policy_ratios,
        width,
        color="#E4CCD8",
        edgecolor=PALETTE["force"],
        lw=0.7,
        label="50 Hz",
    )
    axes[1, 0].axhline(1.0, color=PALETTE["accent"], ls="--", lw=1.0)
    axes[1, 0].set_xticks(x, metric_names, rotation=18, ha="right")
    axes[1, 0].set(xlabel="Rate-matched metric", ylabel="Extra error / margin")
    noninferiority_pass = bool(
        summary["oracle_noninferiority"]["pass"]
        and summary["policy_noninferiority"]["pass"]
    )
    axes[1, 0].set_title(
        f"Noninferiority gate: {'PASS' if noninferiority_pass else 'MISS'}"
    )
    axes[1, 0].legend(loc="upper right")

    decomposition = []
    for guidance in (guidance_500, guidance_50):
        virtual = guidance["virtual_position"][:free_end]
        actual = guidance["actual_position"][1 : free_end + 1]
        decomposition.append(
            (
                1.0e3 * np.sqrt(np.mean(np.linalg.norm(virtual - demo_position, axis=1) ** 2)),
                1.0e3 * np.sqrt(np.mean(np.linalg.norm(actual - virtual, axis=1) ** 2)),
                1.0e3 * np.sqrt(np.mean(np.linalg.norm(actual - demo_position, axis=1) ** 2)),
            )
        )
    categories = ("Virtual–demo", "Actual–virtual", "Actual–demo")
    category_x = np.arange(3)
    axes[1, 1].bar(
        category_x - width / 2,
        decomposition[0],
        width,
        color="#B4C0E4",
        label="500 Hz",
    )
    axes[1, 1].bar(
        category_x + width / 2,
        decomposition[1],
        width,
        color="#E4CCD8",
        label="50 Hz",
    )
    axes[1, 1].set_xticks(category_x, categories, rotation=18, ha="right")
    axes[1, 1].set(ylabel="Position RMSE (mm)")
    axes[1, 1].set_title("Where the remaining error comes from")
    axes[1, 1].legend(loc="upper left")

    wrist_force = np.linalg.norm(
        demonstration["external_wrench"][:free_end, :3],
        axis=1,
    )
    environment_force = np.linalg.norm(
        demonstration["contact_truth_wrench"][:free_end, :3],
        axis=1,
    )
    axes[1, 2].plot(
        time_s,
        wrist_force,
        color=PALETTE["neutral"],
        lw=1.0,
        label="Wrist estimate (used)",
    )
    axes[1, 2].plot(
        time_s,
        environment_force,
        color=PALETTE["force"],
        lw=1.2,
        label="Contact truth (evaluation)",
    )
    axes[1, 2].set(xlabel="Time (s)", ylabel="Force norm (N)")
    axes[1, 2].set_title("Residual sensing error in free space")
    axes[1, 2].legend(loc="upper right")

    for label, axis in zip(("a", "b", "c", "d", "e", "f"), axes.flat):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Wrist-only free replay isolates a small sensor-coupled endpoint drift",
        y=1.01,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def make_contact_replay_figure(
    demonstration_path: Path,
    replay_root: Path,
    output_stem: Path,
) -> list[Path]:
    """Show wrist-only contact replay, including partial safety-stopped runs."""

    demonstration, _ = load_zarr(demonstration_path)
    motion_50, _ = load_zarr(replay_root / "motion_policy_50hz.zarr")
    guidance_500, _ = load_zarr(replay_root / "oracle_500hz.zarr")
    guidance_50, _ = load_zarr(replay_root / "policy_50hz.zarr")
    summary = json.loads((replay_root / "summary.json").read_text(encoding="utf-8"))
    time_s = demonstration["timestamp"]
    origin_z = demonstration["actual_position"][0, 2]

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.8))
    _phase_spans(axes[0, 0], time_s, demonstration["phase"])
    _phase_spans(axes[0, 1], time_s, demonstration["phase"])

    traces = (
        ("Demo", demonstration, PALETTE["neutral"], "-"),
        ("Motion 50", motion_50, PALETTE["teal"], "-"),
        ("Guidance 500", guidance_500, PALETTE["target"], "--"),
        ("Guidance 50", guidance_50, PALETTE["force"], "--"),
    )
    for name, arrays, color, style in traces:
        completed = arrays["phase"].shape[0]
        trace_time = time_s[:completed]
        z_mm = (
            arrays["actual_position"][1 : completed + 1, 2] - origin_z
        ) * 1_000.0
        axes[0, 0].plot(
            trace_time,
            z_mm,
            color=color,
            ls=style,
            lw=1.0,
            label=name,
        )
        axes[0, 1].plot(
            trace_time,
            arrays["contact_truth_wrench"][:completed, 2],
            color=color,
            ls=style,
            lw=1.0,
            label=name,
        )
    axes[0, 0].set(xlabel="Time (s)", ylabel="TCP z displacement (mm)")
    axes[0, 0].set_title("Early side contact changes the path")
    axes[0, 0].legend(loc="lower left", fontsize=5.8, ncol=2)
    axes[0, 1].set(xlabel="Time (s)", ylabel="Normal force (N)")
    axes[0, 1].set_title("Desired 4 N hold is not recovered")
    axes[0, 1].legend(loc="upper left", fontsize=5.8, ncol=2)

    for name, arrays, color in (
        ("500 truth", guidance_500, PALETTE["target"]),
        ("500 wrist", guidance_500, PALETTE["teal"]),
        ("50 truth", guidance_50, PALETTE["force"]),
        ("50 wrist", guidance_50, PALETTE["accent"]),
    ):
        completed = arrays["phase"].shape[0]
        source = (
            arrays["external_wrench"]
            if "wrist" in name
            else arrays["contact_truth_wrench"]
        )
        axes[0, 2].plot(
            time_s[:completed],
            source[:completed, 2],
            color=color,
            lw=0.9,
            ls="--" if "wrist" in name else "-",
            label=name,
        )
    axes[0, 2].axhline(15.0, color=PALETTE["accent"], ls=":", lw=0.9)
    axes[0, 2].set(xlabel="Time (s)", ylabel="Normal force (N)")
    axes[0, 2].set_title("Wrist feedback and physical truth")
    axes[0, 2].legend(loc="upper left", fontsize=5.8, ncol=2)

    hold_values = []
    hold_labels = []
    hold_colors = []
    for name, arrays, color, _style_name in traces:
        phase = arrays["phase"]
        hold = phase == 4
        if np.any(hold):
            hold_values.append(float(np.mean(arrays["contact_truth_wrench"][hold, 2])))
            hold_labels.append(name)
            hold_colors.append(color)
    axes[1, 0].bar(np.arange(len(hold_values)), hold_values, color=hold_colors)
    axes[1, 0].axhline(
        float(np.mean(demonstration["contact_truth_wrench"][demonstration["phase"] == 4, 2])),
        color=PALETTE["accent"],
        ls="--",
        lw=0.9,
    )
    axes[1, 0].set_xticks(
        np.arange(len(hold_values)),
        hold_labels,
        rotation=18,
        ha="right",
    )
    axes[1, 0].set(ylabel="Physical hold force (N)")
    axes[1, 0].set_title("Hold-force score")

    phase_500 = guidance_500["phase"]
    regions = (
        ("Free", phase_500 <= 2),
        ("Approach", phase_500 == 3),
        ("Hold", phase_500 == 4),
    )
    residual_rms = [
        float(
            np.sqrt(
                np.mean(
                    np.linalg.norm(
                        guidance_500["external_wrench"][mask, :3]
                        - guidance_500["contact_truth_wrench"][mask, :3],
                        axis=1,
                    )
                    ** 2
                )
            )
        )
        for _name, mask in regions
    ]
    axes[1, 1].bar(
        np.arange(3),
        residual_rms,
        color=(PALETTE["teal"], "#E5B46A", PALETTE["force"]),
    )
    axes[1, 1].set_xticks(np.arange(3), [name for name, _mask in regions])
    axes[1, 1].set(ylabel="Wrist–contact truth RMS (N)")
    axes[1, 1].set_title("Nuisance grows after contact changes")

    axes[1, 2].axis("off")
    oracle = summary["oracle_500hz"]
    policy = summary["policy_50hz"]
    lines = (
        f"Verdict: {summary['verdict']}",
        f"500 Hz onset error: {oracle['contact_onset_error_s']:.3f} s",
        f"500 Hz hold: {oracle['replay_hold_mean_n']:.2f} N / "
        f"{oracle['demonstration_hold_mean_n']:.2f} N",
        f"500 Hz physical peak: {oracle['peak_normal_force_n']:.2f} N",
        f"50 Hz completed: {policy['completed_steps']} / {policy['required_steps']}",
        f"50 Hz stop: {policy['safety_reason']}",
        "Contact run is diagnostic after the free-space sensing miss.",
    )
    axes[1, 2].text(
        0.02,
        0.95,
        "\n".join(lines),
        transform=axes[1, 2].transAxes,
        va="top",
        linespacing=1.5,
        fontsize=7,
    )
    axes[1, 2].set_title("Failure attribution")

    for label, axis in zip(("a", "b", "c", "d", "e", "f"), axes.flat):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Wrist-only replay fails after small free drift changes contact geometry",
        y=1.01,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def make_ablation_figure(
    demonstration_path: Path,
    contact_root: Path,
    ablation_root: Path,
    output_stem: Path,
) -> list[Path]:
    """Show the causal effect of current external-wrench feedback."""

    demonstration, metadata = load_zarr(demonstration_path)
    current, _ = load_zarr(contact_root / "policy_50hz.zarr")
    zero, _ = load_zarr(ablation_root / "zero_external_feedback.zarr")
    summary = json.loads((ablation_root / "summary.json").read_text(encoding="utf-8"))
    completed = int(summary["completed_steps"])
    time_s = demonstration["timestamp"][:completed]
    free_end = min(int(metadata["trajectory_boundaries"]["free_end"]), completed)

    _style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    free_difference = 1.0e3 * np.linalg.norm(
        zero["actual_position"][1 : free_end + 1]
        - current["actual_position"][1 : free_end + 1],
        axis=1,
    )
    axes[0].plot(
        demonstration["timestamp"][:free_end],
        free_difference,
        color=PALETTE["teal"],
        lw=1.2,
    )
    axes[0].set(xlabel="Time (s)", ylabel="Current vs zero difference (mm)")
    axes[0].set_title("Wrist residual also acts in free space")

    axes[1].plot(
        time_s,
        current["contact_truth_wrench"][:completed, 2],
        color=PALETTE["force"],
        lw=1.1,
        label="Current feedback",
    )
    axes[1].plot(
        time_s,
        zero["contact_truth_wrench"][:completed, 2],
        color=PALETTE["accent"],
        lw=1.1,
        label="Feedback forced to zero",
    )
    axes[1].axhline(15.0, color=PALETTE["accent"], ls="--", lw=0.9)
    axes[1].set(xlabel="Time (s)", ylabel="Normal force (N)")
    axes[1].set_title("Without feedback, force runs away")
    axes[1].legend(loc="upper left")

    values = (
        summary["policy_hold_mean_normal_force_n"],
        summary["zero_feedback_hold_mean_normal_force_n"],
        summary["policy_peak_normal_force_n"],
        summary["zero_feedback_peak_normal_force_n"],
    )
    axes[2].bar(
        np.arange(4),
        values,
        color=(PALETTE["force"], PALETTE["accent"], PALETTE["force"], PALETTE["accent"]),
    )
    axes[2].axhline(15.0, color=PALETTE["accent"], ls="--", lw=0.9)
    axes[2].set_xticks(
        np.arange(4),
        ("Hold\ncurrent", "Hold\nzero", "Peak\ncurrent", "Peak\nzero"),
    )
    axes[2].set(ylabel="Normal force (N)")
    axes[2].set_title("Zero feedback causes force runaway")

    for label, axis in zip(("a", "b", "c"), axes):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Current wrist feedback limits force, but its nuisance also changes motion",
        y=1.02,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem)


def make_final_scorecard(
    demonstration_path: Path,
    experiment_root: Path,
    output_stem: Path,
) -> list[Path]:
    """Summarize the wrist-only decision and failure attribution."""

    demonstration, demonstration_metadata = load_zarr(demonstration_path)
    free_summary = json.loads(
        (experiment_root / "free_replay" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    ablation_summary = json.loads(
        (experiment_root / "ablation" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    guidance_500, _ = load_zarr(
        experiment_root / "contact_replay" / "oracle_500hz.zarr"
    )
    guidance_50, _ = load_zarr(
        experiment_root / "contact_replay" / "policy_50hz.zarr"
    )

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.8))

    stages = (
        "Wrench calibration",
        "Cartesian determinism",
        "Inverse/forward identity",
        "500 Hz free replay",
        "50 Hz free replay",
        "500 Hz contact force",
        "50 Hz complete replay",
        "Feedback ablation",
    )
    states = (1, 1, 1, 0, 0, -1, -1, 1)
    state_colors = {1: "#AADCA9", 0: "#E5B46A", -1: "#E9A6A1"}
    state_labels = {1: "PASS", 0: "MISS", -1: "FAIL"}
    y = np.arange(len(stages))[::-1]
    for yi, state in zip(y, states):
        axes[0, 0].barh(yi, 1.0, color=state_colors[state], edgecolor="white")
        axes[0, 0].text(
            0.5,
            yi,
            state_labels[state],
            ha="center",
            va="center",
            fontweight="bold",
            color="#4D4D4D",
            fontsize=6,
        )
    axes[0, 0].set_yticks(y, stages)
    axes[0, 0].set_xlim(0.0, 1.0)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_title("Strict preregistered scorecard")
    for spine in axes[0, 0].spines.values():
        spine.set_visible(False)

    metric_names = ("RMSE", "P95", "Max", "Final", "Orient.")
    keys = (
        "position_rmse_m",
        "position_p95_m",
        "position_max_m",
        "position_final_m",
        "orientation_rmse_deg",
    )
    margins = np.asarray([0.00025, 0.0005, 0.0005, 0.00025, 0.1])
    x = np.arange(len(metric_names))
    free_ratio = np.asarray(
        [
            free_summary["policy_noninferiority"]["guidance_minus_motion"][key]
            for key in keys
        ]
    ) / margins
    axes[0, 1].bar(x, free_ratio, color="#E5B46A")
    axes[0, 1].axhline(1.0, color=PALETTE["accent"], ls="--", lw=1.0)
    axes[0, 1].set_xticks(x, metric_names, rotation=18, ha="right")
    axes[0, 1].set(ylabel="Extra error / margin")
    axes[0, 1].set_title("50 Hz free noninferiority: MISS")

    free_rms = np.asarray(demonstration_metadata["free_wrist_wrench_rms"])[:3]
    axes[0, 2].bar(
        np.arange(3),
        free_rms,
        color=(PALETTE["teal"], PALETTE["target"], PALETTE["force"]),
    )
    axes[0, 2].set_xticks(np.arange(3), ("Fx", "Fy", "Fz"))
    axes[0, 2].set(ylabel="Free-space wrist RMS (N)")
    axes[0, 2].set_title("Small residual is continuously integrated")

    hold_values = []
    hold_labels = []
    for label, arrays in (
        ("Demo", demonstration),
        ("Motion 50", load_zarr(
            experiment_root / "contact_replay" / "motion_policy_50hz.zarr"
        )[0]),
        ("Guidance 500", guidance_500),
        ("Guidance 50", guidance_50),
    ):
        hold = arrays["phase"] == 4
        hold_values.append(
            float(np.mean(arrays["contact_truth_wrench"][hold, 2]))
        )
        hold_labels.append(label)
    axes[1, 1].bar(
        np.arange(4),
        hold_values,
        color=(
            PALETTE["neutral"],
            PALETTE["teal"],
            PALETTE["target"],
            PALETTE["force"],
        ),
    )
    axes[1, 1].set_xticks(
        np.arange(4),
        hold_labels,
        rotation=15,
        ha="right",
    )
    axes[1, 1].set(ylabel="Hold normal force (N)")
    axes[1, 1].set_title("Contact force reproduction: FAIL")

    phase = guidance_500["phase"]
    regions = (
        ("Free", phase <= 2),
        ("Approach", phase == 3),
        ("Hold", phase == 4),
    )
    wrist_truth_rms = [
        float(
            np.sqrt(
                np.mean(
                    np.linalg.norm(
                        guidance_500["external_wrench"][mask, :3]
                        - guidance_500["contact_truth_wrench"][mask, :3],
                        axis=1,
                    )
                    ** 2
                )
            )
        )
        for _name, mask in regions
    ]
    axes[1, 0].bar(
        np.arange(3),
        wrist_truth_rms,
        color=(PALETTE["teal"], "#E5B46A", PALETTE["force"]),
    )
    axes[1, 0].set_xticks(np.arange(3), [name for name, _mask in regions])
    axes[1, 0].set(ylabel="Wrist–truth force RMS (N)")
    axes[1, 0].set_title("Changed contact breaks nuisance cancellation")

    causal_values = (
        ablation_summary["policy_hold_mean_normal_force_n"],
        ablation_summary["zero_feedback_hold_mean_normal_force_n"],
        ablation_summary["policy_peak_normal_force_n"],
        ablation_summary["zero_feedback_peak_normal_force_n"],
    )
    axes[1, 2].bar(
        np.arange(4),
        causal_values,
        color=(PALETTE["force"], PALETTE["accent"], PALETTE["force"], PALETTE["accent"]),
    )
    axes[1, 2].axhline(15.0, color=PALETTE["accent"], ls="--", lw=0.9)
    axes[1, 2].set_xticks(
        np.arange(4),
        ("Hold\ncurrent", "Hold\nzero", "Peak\ncurrent", "Peak\nzero"),
    )
    axes[1, 2].set(ylabel="Normal force (N)")
    axes[1, 2].set_title("Feedback causality")

    for label, axis in zip(("a", "b", "c", "d", "e", "f"), axes.flat):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Wrist-only Virtual Guidance Wrench POC: sensing-coupled contact failure",
        y=1.01,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem, final=True)


def make_hybrid_contact_figure(
    demonstration_path: Path,
    replay_root: Path,
    output_stem: Path,
) -> list[Path]:
    """Show the preregistered motion-to-local-guidance experiment."""

    demonstration, _ = load_zarr(demonstration_path)
    motion, _ = load_zarr(replay_root / "motion_policy_50hz.zarr")
    hybrid, hybrid_metadata = load_zarr(
        replay_root / "hybrid_policy_50hz.zarr"
    )
    zero, zero_metadata = load_zarr(
        replay_root / "hybrid_policy_50hz_zero_feedback.zarr"
    )
    summary = json.loads((replay_root / "summary.json").read_text())
    metrics = summary["hybrid_policy_50hz"]
    demo_trigger = int(metrics["demonstration_trigger_step"])
    replay_trigger = int(metrics["replay_trigger_step"])
    local_steps = int(metrics["completed_local_steps"])
    local_time = np.arange(local_steps) * PHYSICS_DT_S
    demo_phase = demonstration["phase"][
        demo_trigger : demo_trigger + local_steps
    ]

    motion_trigger_candidates = np.flatnonzero(
        motion["external_wrench"][:, 2] >= 0.25
    )
    motion_trigger = int(motion_trigger_candidates[0])
    motion_available = min(
        local_steps,
        motion["external_wrench"].shape[0] - motion_trigger,
    )

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.45))

    local_duration = local_time[-1]
    axes[0, 0].barh(
        0,
        1.0,
        left=-1.0,
        color=PALETTE["teal"],
        height=0.42,
        label="Motion pose chunks",
    )
    axes[0, 0].barh(
        0,
        local_duration,
        left=0.0,
        color=PALETTE["force"],
        height=0.42,
        label="Guidance-wrench chunks",
    )
    axes[0, 0].axvline(0.0, color=PALETTE["accent"], ls="--", lw=1.0)
    axes[0, 0].text(
        0.04,
        0.16,
        "wrist $F_z$ = 0.25 N",
        color=PALETTE["accent"],
        fontsize=6,
    )
    axes[0, 0].set(
        xlim=(-1.0, local_duration),
        ylim=(-0.45, 0.45),
        xlabel="Time from local trigger (s)",
        title="One coarse switch; no axis mask",
    )
    axes[0, 0].set_yticks([0], ["50 Hz policy"])
    axes[0, 0].legend(loc="lower right", fontsize=6)

    prefix = replay_trigger
    prefix_time = (np.arange(prefix) - prefix) * PHYSICS_DT_S
    prefix_error_um = np.linalg.norm(
        hybrid["actual_position"][1 : prefix + 1]
        - motion["actual_position"][1 : prefix + 1],
        axis=1,
    ) * 1.0e6
    show_prefix = prefix_time >= -1.0
    axes[0, 1].plot(
        prefix_time[show_prefix],
        prefix_error_um[show_prefix],
        color=PALETTE["teal"],
        lw=1.2,
    )
    axes[0, 1].scatter(
        [0.0],
        [float(metrics["activation_reference_jump_m"]) * 1.0e6],
        color=PALETTE["accent"],
        s=18,
        zorder=3,
        label="Activation reference step",
    )
    axes[0, 1].set(
        xlabel="Time from local trigger (s)",
        ylabel="Difference / step (µm)",
        title="Motion prefix is unchanged",
    )
    axes[0, 1].legend(loc="upper left", fontsize=6)
    axes[0, 1].text(
        0.04,
        0.16,
        f"max prefix {float(metrics['pre_switch_position_max_difference_m']) * 1e6:.1f} µm",
        transform=axes[0, 1].transAxes,
        color=PALETTE["teal"],
    )

    demo_force = demonstration["contact_truth_wrench"][
        demo_trigger : demo_trigger + local_steps,
        2,
    ]
    hybrid_force = hybrid["contact_truth_wrench"][
        replay_trigger : replay_trigger + local_steps,
        2,
    ]
    axes[0, 2].plot(
        local_time,
        demo_force,
        color=PALETTE["neutral"],
        lw=1.2,
        label="Demonstration",
    )
    axes[0, 2].plot(
        local_time[:motion_available],
        motion["contact_truth_wrench"][
            motion_trigger : motion_trigger + motion_available,
            2,
        ],
        color=PALETTE["teal"],
        lw=1.0,
        label="Motion only",
    )
    axes[0, 2].plot(
        local_time,
        hybrid_force,
        color=PALETTE["force"],
        lw=1.2,
        label="Hybrid 50 Hz",
    )
    axes[0, 2].set(
        xlabel="Local contact time (s)",
        ylabel="Physical normal force (N)",
        title="Hybrid recovers the 4 N hold",
    )
    axes[0, 2].legend(loc="upper right", fontsize=6)

    z_error_mm = (
        hybrid["actual_position"][
            replay_trigger + 1 : replay_trigger + local_steps + 1,
            2,
        ]
        - demonstration["actual_position"][
            demo_trigger + 1 : demo_trigger + local_steps + 1,
            2,
        ]
    ) * 1_000.0
    axes[1, 0].plot(
        local_time,
        z_error_mm,
        color=PALETTE["actual"],
        lw=1.1,
        label="z error",
    )
    axes[1, 0].axhline(2.0, color=PALETTE["accent"], ls="--", lw=0.8)
    axes[1, 0].axhline(-2.0, color=PALETTE["accent"], ls="--", lw=0.8)
    hold_indices = np.flatnonzero(demo_phase == 4)
    release_indices = np.flatnonzero(demo_phase == 5)
    if hold_indices.size:
        axes[1, 0].axvspan(
            local_time[hold_indices[0]],
            local_time[hold_indices[-1]],
            color=PALETTE["contact"],
            alpha=0.45,
            label="Hold",
        )
    if release_indices.size:
        axes[1, 0].axvline(
            local_time[release_indices[0]],
            color=PALETTE["neutral"],
            ls=":",
            lw=0.9,
            label="Release intent",
        )
    axes[1, 0].set(
        xlabel="Local contact time (s)",
        ylabel="TCP z error (mm)",
        title="Residual is concentrated in release",
    )
    axes[1, 0].legend(loc="lower left", fontsize=6)

    zero_trigger = int(zero_metadata["replay_trigger_step"])
    zero_steps = int(zero_metadata["completed_local_steps"])
    causal_steps = min(zero_steps, local_steps)
    causal_time = np.arange(causal_steps) * PHYSICS_DT_S
    axes[1, 1].plot(
        causal_time,
        hybrid_force[:causal_steps],
        color=PALETTE["force"],
        lw=1.2,
        label="Current wrist feedback",
    )
    axes[1, 1].plot(
        causal_time,
        zero["contact_truth_wrench"][
            zero_trigger : zero_trigger + causal_steps,
            2,
        ],
        color=PALETTE["accent"],
        lw=1.2,
        label="Feedback forced to zero",
    )
    axes[1, 1].axhline(15.0, color=PALETTE["accent"], ls="--", lw=0.8)
    axes[1, 1].set(
        xlabel="Local contact time (s)",
        ylabel="Physical normal force (N)",
        title="Live wrench closes the contact loop",
    )
    axes[1, 1].legend(loc="upper left", fontsize=6)

    score_labels = ("Force\nRMSE", "Hold\nmean", "Impact\npeak", "Contact\nz", "Release", "Switch\nstep")
    score_values = np.asarray(
        [
            float(metrics["normal_force_rmse_n"])
            / float(metrics["normal_force_rmse_threshold_n"]),
            float(metrics["steady_force_mean_error_n"])
            / float(metrics["steady_force_threshold_n"]),
            float(metrics["impact_peak_relative_error"]) / 0.20,
            float(metrics["contact_z_rmse_m"]) / 0.002,
            float(metrics["local_release_time_error_s"]) / 0.04,
            float(metrics["activation_reference_jump_m"]) / 0.0005,
        ]
    )
    score_colors = [
        "#AADCA9" if value <= 1.0 else "#E9A6A1" for value in score_values
    ]
    axes[1, 2].bar(np.arange(score_values.size), score_values, color=score_colors)
    axes[1, 2].axhline(1.0, color=PALETTE["accent"], ls="--", lw=0.9)
    axes[1, 2].set_xticks(
        np.arange(score_values.size),
        score_labels,
        rotation=18,
        ha="right",
    )
    axes[1, 2].set(
        ylabel="Error / frozen limit",
        title="Steady contact passes; transients fail",
    )

    for label, axis in zip(("a", "b", "c", "d", "e", "f"), axes.flat):
        _panel_label(axis, label)
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)
    fig.suptitle(
        "Hybrid motion--guidance replay isolates a viable steady-contact controller",
        y=1.01,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    return _save(fig, output_stem, final=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=(
            "calibration",
            "demonstration",
            "labels",
            "free_replay",
            "contact_replay",
            "ablation",
            "final",
            "hybrid_contact",
        ),
        required=True,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()

    if args.stage == "calibration":
        outputs = make_calibration_figure(args.input, args.output_stem)
    elif args.stage == "demonstration":
        outputs = make_demonstration_figure(args.input, args.output_stem)
    elif args.stage == "labels":
        outputs = make_label_figure(args.input, args.output_stem)
    elif args.stage == "free_replay":
        if args.replay_root is None:
            parser.error("--replay-root is required for free_replay")
        outputs = make_free_replay_figure(
            args.input,
            args.replay_root,
            args.output_stem,
        )
    elif args.stage == "contact_replay":
        if args.replay_root is None:
            parser.error("--replay-root is required for contact_replay")
        outputs = make_contact_replay_figure(
            args.input,
            args.replay_root,
            args.output_stem,
        )
    elif args.stage == "ablation":
        if args.replay_root is None:
            parser.error("--replay-root must be the experiment root for ablation")
        outputs = make_ablation_figure(
            args.input,
            args.replay_root / "contact_replay",
            args.replay_root / "ablation",
            args.output_stem,
        )
    elif args.stage == "final":
        if args.replay_root is None:
            parser.error("--replay-root must be the experiment root for final")
        outputs = make_final_scorecard(
            args.input,
            args.replay_root,
            args.output_stem,
        )
    else:
        if args.replay_root is None:
            parser.error("--replay-root is required for hybrid_contact")
        outputs = make_hybrid_contact_figure(
            args.input,
            args.replay_root,
            args.output_stem,
        )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
