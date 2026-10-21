"""Publication-ready figures for the IL diagnostic evaluation protocol."""

from __future__ import annotations

import os
from pathlib import Path
import textwrap
from typing import Any, Mapping, Sequence

import numpy as np


_INDIGO = "#484878"
_BLUE = "#7884B4"
_BLUE_SOFT = "#B4C0E4"
_ROSE = "#C76D83"
_TEAL = "#42949E"
_INK = "#2D3142"
_MUTED = "#667085"
_FAILURE_LABELS = {
    "invalid_physics": "Invalid physics",
    "grasp_failed": "Grasp failed",
    "handoff_failed": "Handoff failed",
    "unstable_success": "Unstable success",
    "no_insertion_contact": "No insertion contact",
    "xy_not_aligned": "XY misalignment",
    "phase_not_aligned": "Phase misalignment",
    "charger_tilt_misaligned": "Charger tilt misalignment",
    "gear_assembly_tilt_misaligned": "Gear-assembly tilt misalignment",
    "charger_depth_imbalanced": "Charger depth imbalance",
    "gear_overtravel": "Gear overtravel",
    "depth_not_reached": "Depth not reached",
    "connector_excessive_penetration": "Excessive connector penetration",
    "task_geometry_failed": "Task geometry failure",
    "other_failure": "Other failure",
}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "Liberation Sans",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    return plt


def _save_figure(fig: Any, png_path: Path) -> Path:
    """Atomically publish an editable SVG and a 300-dpi PNG preview."""

    png_path = Path(png_path)
    if png_path.suffix.lower() != ".png":
        raise ValueError("Evaluation figure preview path must end in .png")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    targets = (png_path.with_suffix(".svg"), png_path)
    try:
        for target in targets:
            temporary = target.with_name(
                f".{target.stem}-{os.getpid()}{target.suffix}"
            )
            fig.savefig(
                temporary,
                dpi=300 if target.suffix == ".png" else None,
                bbox_inches="tight",
                facecolor="white",
            )
            os.replace(temporary, target)
            target.chmod(0o644)
    finally:
        for target in targets:
            target.with_name(
                f".{target.stem}-{os.getpid()}{target.suffix}"
            ).unlink(missing_ok=True)
        _pyplot().close(fig)
    return png_path


def _finite_values(
    episodes: Sequence[Mapping[str, Any]],
    field: str,
) -> np.ndarray:
    values = [
        float(episode[field])
        for episode in episodes
        if episode.get(field) is not None
        and np.isfinite(float(episode[field]))
    ]
    return np.asarray(values, dtype=np.float64)


def _style_metric_axis(ax: Any, *, ylabel: str, panel: str) -> None:
    ax.set_ylabel(ylabel, color=_INK)
    ax.tick_params(axis="both", colors=_MUTED, length=3, width=0.7)
    ax.spines["left"].set_color("#A8ADBD")
    ax.spines["bottom"].set_color("#A8ADBD")
    ax.text(
        -0.17,
        1.08,
        panel,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=_INK,
    )


def _draw_episode_distribution(
    ax: Any,
    values_by_group: Sequence[np.ndarray],
    *,
    labels: Sequence[str],
    colors: Sequence[str],
) -> None:
    from matplotlib.patches import Rectangle

    all_values = np.concatenate(
        [values for values in values_by_group if values.size]
    ) if any(values.size for values in values_by_group) else np.asarray([])
    if all_values.size:
        data_min = float(np.min(all_values))
        data_max = float(np.max(all_values))
        span = max(data_max - data_min, abs(data_max) * 0.08, 1.0e-6)
        ax.set_ylim(max(0.0, data_min - 0.12 * span), data_max + 0.18 * span)

    tick_labels: list[str] = []
    for position, (values, label, color) in enumerate(
        zip(values_by_group, labels, colors, strict=True),
        start=1,
    ):
        tick_labels.append(f"{label}\n$n$={values.size}")
        if not values.size:
            ax.text(
                position,
                0.5,
                "No contact\nsamples",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=7,
                color=_MUTED,
            )
            continue
        if values.size >= 2 and float(np.ptp(values)) > 1.0e-12:
            violin = ax.violinplot(
                values,
                positions=[position],
                widths=0.72,
                showmeans=False,
                showmedians=False,
                showextrema=False,
                points=min(100, max(40, values.size)),
            )
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.34)
                body.set_linewidth(0.8)

        rng = np.random.default_rng(20_260_804 + position)
        jitter = np.clip(rng.normal(0.0, 0.055, values.size), -0.14, 0.14)
        ax.scatter(
            position + jitter,
            values,
            s=10,
            color=color,
            alpha=0.36,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
        )
        q05, q25, median, q75, q95 = np.percentile(
            values,
            [5, 25, 50, 75, 95],
        )
        ax.plot(
            [position, position],
            [q05, q95],
            color=_INK,
            linewidth=1.0,
            zorder=4,
        )
        box_height = max(float(q75 - q25), 1.0e-10)
        ax.add_patch(
            Rectangle(
                (position - 0.105, q25),
                0.21,
                box_height,
                facecolor="white",
                edgecolor=_INK,
                linewidth=0.85,
                zorder=5,
            )
        )
        ax.plot(
            [position - 0.105, position + 0.105],
            [median, median],
            color=color,
            linewidth=1.8,
            zorder=6,
        )

    ax.set_xlim(0.42, len(values_by_group) + 0.58)
    ax.set_xticks(range(1, len(values_by_group) + 1))
    ax.set_xticklabels(tick_labels, color=_INK)
    ax.tick_params(axis="x", length=0, pad=6)


def write_metric_distributions(
    path: Path,
    episodes: Sequence[Mapping[str, Any]],
    *,
    policy_name: str,
    task_id: str,
) -> Path:
    """Plot all five episode-level metrics without mixing their units."""

    plt = _pyplot()
    figure = plt.figure(figsize=(7.2, 3.35), facecolor="white")
    grid = figure.add_gridspec(
        1,
        3,
        left=0.075,
        right=0.985,
        bottom=0.21,
        top=0.76,
        wspace=0.45,
        width_ratios=(1.0, 1.0, 0.72),
    )
    axes = [figure.add_subplot(grid[0, index]) for index in range(3)]
    groups = (
        (
            _finite_values(episodes, "force_aa_n"),
            _finite_values(episodes, "force_ma_n"),
        ),
        (
            _finite_values(episodes, "torque_aa_nm"),
            _finite_values(episodes, "torque_ma_nm"),
        ),
        (_finite_values(episodes, "completion_time_s"),),
    )
    panel_specs = (
        ("Force", "Force (N)", ("AA", "MA"), (_BLUE, _INDIGO)),
        ("Torque", "Torque (N·m)", ("AA", "MA"), (_TEAL, _INDIGO)),
        ("Completion time", "Time (s)", ("Time",), (_ROSE,)),
    )
    for panel, (ax, values, spec) in enumerate(
        zip(axes, groups, panel_specs, strict=True)
    ):
        title, ylabel, labels, colors = spec
        _draw_episode_distribution(
            ax,
            values,
            labels=labels,
            colors=colors,
        )
        _style_metric_axis(ax, ylabel=ylabel, panel=chr(ord("a") + panel))
        ax.set_title(title, fontsize=9, fontweight="bold", color=_INK, pad=8)

    figure.suptitle(
        "Episode-level evaluation metric distributions",
        x=0.075,
        y=0.955,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=_INK,
    )
    figure.text(
        0.075,
        0.855,
        (
            f"{len(episodes)} evaluation episodes · points: episodes · "
            "box: IQR · whiskers: 5th–95th percentile"
        ),
        ha="left",
        va="center",
        fontsize=7.5,
        color=_MUTED,
    )
    figure.text(
        0.985,
        0.055,
        f"{policy_name}  ·  {task_id}",
        ha="right",
        va="center",
        fontsize=7,
        color=_MUTED,
    )
    return _save_figure(figure, path)


def write_semantic_failure_categories(
    path: Path,
    diagnostic_summary: Mapping[str, Any],
    *,
    policy_name: str,
    task_id: str,
) -> Path:
    """Plot failure-reason composition with failed episodes as the denominator."""

    attribution = diagnostic_summary.get("failure_attribution")
    if not isinstance(attribution, Mapping):
        raise TypeError("diagnostic_summary.failure_attribution must be a mapping")
    failure_count = int(diagnostic_summary["failure_episodes"])
    if failure_count < 0:
        raise ValueError("failure_episodes must be non-negative")
    fractions = {
        str(reason): float(stats["fraction_of_failures"])
        for reason, stats in attribution.items()
    }
    counts = {
        str(reason): int(stats["count"])
        for reason, stats in attribution.items()
    }
    if any(count < 0 for count in counts.values()):
        raise ValueError("Semantic failure counts must be non-negative")
    if any(
        not np.isfinite(fraction) or fraction < 0.0
        for fraction in fractions.values()
    ):
        raise ValueError("Semantic failure fractions must be finite and non-negative")
    if failure_count:
        if not np.isclose(sum(fractions.values()), 1.0):
            raise ValueError("Semantic failure fractions must sum to one")
        if sum(counts.values()) != failure_count:
            raise ValueError("Semantic failure counts must sum to failure_episodes")
    elif any(counts.values()) or any(fractions.values()):
        raise ValueError("A zero-failure summary cannot contain attributed failures")

    reasons = [
        reason
        for reason in _FAILURE_LABELS
        if counts.get(reason, 0) > 0
    ]
    unknown_reasons = sorted(
        reason
        for reason, count in counts.items()
        if count > 0 and reason not in _FAILURE_LABELS
    )
    reasons.extend(unknown_reasons)
    for fallback in (
        "invalid_physics",
        "xy_not_aligned",
        "depth_not_reached",
        "other_failure",
    ):
        if len(reasons) >= 3:
            break
        if fallback not in reasons:
            reasons.append(fallback)

    plt = _pyplot()
    figure = plt.figure(figsize=(7.2, 5.2), facecolor="white")
    ax = figure.add_axes([0.15, 0.10, 0.70, 0.67], projection="polar")
    if failure_count == 0:
        ax.set_axis_off()
        ax.text(
            0.5,
            0.55,
            "No failed episodes",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=_INDIGO,
        )
        ax.text(
            0.5,
            0.42,
            "Failure composition is undefined because no attribution was needed.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color=_MUTED,
        )
    else:
        values = np.asarray(
            [fractions.get(reason, 0.0) for reason in reasons],
            dtype=np.float64,
        )
        maximum = float(np.max(values))
        radial_max = min(
            1.0,
            max(0.20, np.ceil(maximum * 1.18 * 20.0) / 20.0),
        )
        angles = np.linspace(0.0, 2.0 * np.pi, len(reasons), endpoint=False)
        closed_angles = np.append(angles, angles[0])
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_ylim(0.0, radial_max)
        sector_width = 2.0 * np.pi / len(reasons)
        for index, angle in enumerate(angles):
            ax.bar(
                angle,
                radial_max,
                width=sector_width * 0.985,
                bottom=0.0,
                color="#F6F7FB" if index % 2 == 0 else "#FCFCFE",
                edgecolor="none",
                align="center",
                zorder=0,
            )
        radial_ticks = np.linspace(radial_max / 4.0, radial_max, 4)
        ax.set_yticks(radial_ticks)
        ax.set_yticklabels(
            [f"{tick:.0%}" for tick in radial_ticks],
            fontsize=7,
            color=_MUTED,
        )
        ax.set_rlabel_position(12)
        ax.set_xticks(angles)
        ax.set_xticklabels(
            [
                textwrap.fill(
                    _FAILURE_LABELS.get(reason, reason.replace("_", " ")),
                    width=17,
                )
                + f"\n{fractions.get(reason, 0.0):.1%} · n={counts.get(reason, 0)}"
                for reason in reasons
            ],
            fontsize=7.1,
            color=_INK,
        )
        ax.tick_params(axis="x", pad=13)
        ax.yaxis.grid(color="#D4D8E4", linewidth=0.7, alpha=0.95)
        ax.xaxis.grid(color="#D9DDE8", linewidth=0.65, alpha=0.9)
        ax.spines["polar"].set_color("#AEB4C5")
        ax.spines["polar"].set_linewidth(0.9)
        closed_values = np.append(values, values[0])
        ax.fill(
            closed_angles,
            closed_values,
            color=_BLUE_SOFT,
            alpha=0.34,
            zorder=2,
        )
        ax.plot(
            closed_angles,
            closed_values,
            color=_INDIGO,
            linewidth=2.3,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4,
        )
        ax.scatter(
            angles,
            values,
            s=28,
            color=_INDIGO,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )

    figure.suptitle(
        "Semantic failure categories",
        x=0.055,
        y=0.955,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=_INK,
    )
    figure.text(
        0.055,
        0.875,
        "Each spoke: fraction of failed episodes · displayed categories sum to 100%",
        ha="left",
        va="center",
        fontsize=7.5,
        color=_MUTED,
    )
    figure.text(
        0.945,
        0.942,
        f"FAILED EPISODES  n={failure_count}",
        ha="right",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=_INDIGO,
        bbox={
            "boxstyle": "round,pad=0.36,rounding_size=0.12",
            "facecolor": "#EEF0F8",
            "edgecolor": "none",
        },
    )
    figure.text(
        0.055,
        0.045,
        f"{policy_name}  ·  {task_id}",
        ha="left",
        va="center",
        fontsize=7,
        color=_MUTED,
    )
    return _save_figure(figure, path)


__all__ = [
    "write_metric_distributions",
    "write_semantic_failure_categories",
]
