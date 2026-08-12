"""Render preregistered analytic expectations for virtual guidance wrench."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


MASS_KG = 5.0
DAMPING_N_S_M = 100.0
GUIDANCE_FORCE_N = 5.0
CONTACT_DAMPING_N_S_M = 20.0
CONTACT_STIFFNESSES_N_M = (500.0, 1_000.0, 5_000.0)

PALETTE = {
    "free": "#7884B4",
    "contact": "#0F4D92",
    "soft": "#B4C0E4",
    "medium": "#42949E",
    "stiff": "#9A4D8E",
    "accent": "#B64342",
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


def _contact_error(time_s: np.ndarray, stiffness_n_m: float) -> np.ndarray:
    def dynamics(_time: float, state: np.ndarray) -> np.ndarray:
        position, velocity = state
        acceleration = -(
            (DAMPING_N_S_M + CONTACT_DAMPING_N_S_M) * velocity
            + stiffness_n_m * position
        ) / MASS_KG
        return np.asarray([velocity, acceleration])

    solution = solve_ivp(
        dynamics,
        (float(time_s[0]), float(time_s[-1])),
        np.asarray([0.001, 0.0]),
        t_eval=time_s,
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    return solution.y[0]


def make_figure(output_stem: Path) -> list[Path]:
    _style()
    time_s = np.linspace(0.0, 0.5, 1_001)
    time_constant_s = MASS_KG / DAMPING_N_S_M
    terminal_velocity = GUIDANCE_FORCE_N / DAMPING_N_S_M
    velocity = terminal_velocity * (1.0 - np.exp(-time_s / time_constant_s))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25))

    axes[0].plot(time_s * 1_000.0, velocity * 1_000.0, color=PALETTE["contact"], lw=1.8)
    axes[0].axhline(
        terminal_velocity * 1_000.0,
        color=PALETTE["neutral"],
        ls="--",
        lw=0.9,
    )
    axes[0].axvline(time_constant_s * 1_000.0, color=PALETTE["accent"], lw=0.9)
    axes[0].text(
        time_constant_s * 1_000.0 + 4.0,
        terminal_velocity * 1_000.0 * 0.52,
        r"$\tau=M_v/D_v=50$ ms",
        color=PALETTE["accent"],
    )
    axes[0].set(xlabel="Time (ms)", ylabel="Free-space velocity (mm s$^{-1}$)")
    axes[0].set_title("Constant guidance input")

    free_error = np.full_like(time_s, 1.0)
    contact_error = _contact_error(time_s, 1_000.0) * 1_000.0
    axes[1].plot(
        time_s * 1_000.0,
        free_error,
        color=PALETTE["free"],
        lw=1.8,
        label="Free space",
    )
    axes[1].plot(
        time_s * 1_000.0,
        contact_error,
        color=PALETTE["contact"],
        lw=1.8,
        label="Passive contact",
    )
    axes[1].axhline(0.0, color="#D8D8D8", lw=0.8)
    axes[1].set(xlabel="Time (ms)", ylabel="Position error (mm)")
    axes[1].set_title("Initial-position error")
    axes[1].legend(loc="upper right")

    colors = (PALETTE["soft"], PALETTE["medium"], PALETTE["stiff"])
    for stiffness, color in zip(CONTACT_STIFFNESSES_N_M, colors):
        error_mm = _contact_error(time_s, stiffness) * 1_000.0
        axes[2].plot(
            time_s * 1_000.0,
            error_mm,
            color=color,
            lw=1.6,
            label=fr"$K_e={stiffness / 1_000.0:g}$ kN m$^{{-1}}$",
        )
    axes[2].axhline(0.0, color="#D8D8D8", lw=0.8)
    axes[2].set(xlabel="Time (ms)", ylabel="Contact error (mm)")
    axes[2].set_title("Environment stiffness")
    axes[2].legend(loc="upper right")

    for label, axis in zip(("a", "b", "c"), axes):
        axis.text(
            -0.16,
            1.08,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            fontsize=8,
            va="top",
        )
        axis.grid(axis="y", color="#E6E6E6", lw=0.6)

    fig.suptitle(
        "Virtual guidance dynamics: damping regulates motion; contact restores position",
        x=0.5,
        y=1.02,
        fontsize=8,
    )
    fig.tight_layout(pad=1.2)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix, dpi in (("svg", 300), ("pdf", 300), ("png", 300), ("tiff", 600)):
        path = output_stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path("outputs/virtual_guidance_wrench/theory/00_theory_prediction"),
    )
    args = parser.parse_args()
    for path in make_figure(args.output_stem):
        print(path)


if __name__ == "__main__":
    main()
