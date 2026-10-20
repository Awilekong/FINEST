from __future__ import annotations

# ruff: noqa: E402 -- repository-root imports follow the explicit sys.path setup.

import copy
import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

pytest.importorskip("mjlab")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.common.profile import compose_profile
from envs.rl.mjlab.config import (
    canonical_environment,
    config_fingerprint,
    derive_training_plan,
    environment_with_fixed_peg_random_socket_reset,
    load_run_config,
    resolved_config,
    resume_compatibility_fingerprint,
    wandb_product_config,
)
from envs.rl.mjlab.console import (
    format_evaluation_summary,
    format_training_summary,
)
from envs.rl.mjlab.env import (
    DIAGNOSTIC_METRIC_KEYS,
    FORCEBENCH_DIAGNOSTIC_METRICS_KEY,
    FORCEBENCH_STEP_METRICS_KEY,
    REWARD_COMPONENT_KEYS,
)
from envs.rl.mjlab.eval import (
    _accumulate_reward_components,
    _checkpoint_step,
    _episode_summary,
    _failure_reason,
    _hole_observation_error_summary,
    _recordable_dones,
    _resolve_checkpoint,
    _reward_component_summary,
)
from envs.rl.mjlab.layout import (
    checkpoints_dir,
    latest_checkpoint,
    run_dir_from_checkpoint,
)
from envs.rl.mjlab.normalization import Sb3VecNormalizeWrapper
from envs.rl.mjlab.runner import ForceBenchOnPolicyRunner
from envs.rl.mjlab.state import SingleArmInsertState
from envs.rl.mjlab.task import make_runner_cfg
from envs.rl.mjlab.train import (
    _configure_logging,
    _configure_run_logging,
    _training_log_dir,
)
from envs.rl.mjlab.wandb_logging import (
    ForceBenchWandbLogWriter,
    compatible_resume_run_id,
    cpu_metric_name,
)
from script.visualize.render_single_arm_insert_mjlab import _resolve_camera_name


def _config() -> dict:
    _, source = compose_profile(
        ROOT / "config/regular_insert/mjlab/default/train.yaml"
    )
    return resolved_config(source, mode="train")


def test_position_action_threshold_can_be_overridden_per_profile() -> None:
    _, source = compose_profile(
        ROOT / "config/regular_insert/mjlab/default/train.yaml"
    )
    OmegaConf.update(
        source,
        "environment.action.position_threshold_m",
        [0.01, 0.01, 0.0035],
        force_add=True,
    )

    config = resolved_config(source, mode="train")

    assert config["environment"]["position_action_threshold_m"] == [
        0.01,
        0.01,
        0.0035,
    ]


def test_default_profile_keeps_historical_position_action_contract() -> None:
    assert "position_action_threshold_m" not in _config()["environment"]


def test_fixed_peg_random_socket_reset_is_opt_in_and_round_trips() -> None:
    environment = _config()["environment"]
    assert "mode" not in environment["randomization"]["reset"]

    fixed = environment_with_fixed_peg_random_socket_reset(
        environment,
        {
            "table_height_delta_m": 0.025,
            "canonical_peg_tip_xy_m": [-0.10, 0.16],
            "canonical_peg_yaw_rad": 0.0,
            "relative_xy_m": {
                "low": [-0.020, -0.020],
                "high": [0.020, 0.020],
            },
            "tip_to_entry_height_m": 0.028,
            "relative_yaw_rad": [-0.5235987755982988, 0.5235987755982988],
        },
    )

    reset = fixed["randomization"]["reset"]
    assert reset["mode"] == "fixed_peg_random_socket_v1"
    assert reset["fixed_peg_random_socket"]["relative_yaw_rad"] == pytest.approx(
        [-0.5235987755982988, 0.5235987755982988]
    )
    assert canonical_environment(fixed) == fixed


def test_orientation_entry_gate_is_zero_then_smoothly_reaches_one() -> None:
    insertion_depth = 0.0375
    distance_above_entry = torch.tensor([0.009, 0.008, 0.005, 0.002, 0.0])
    gate = SingleArmInsertState._orientation_entry_gate(
        insertion_depth + distance_above_entry,
        entry_remaining_z_m=insertion_depth,
        start_height_m=0.008,
        full_height_m=0.002,
    )

    torch.testing.assert_close(
        gate,
        torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]),
    )


def test_orientation_reward_error_normalizes_by_asset_tolerance() -> None:
    phase_error = torch.deg2rad(torch.tensor([0.0, 1.25, 2.5]))

    normalized = SingleArmInsertState._orientation_reward_error(
        phase_error,
        normalize_by_asset_tolerance=True,
        phase_tolerance_deg=1.25,
    )

    torch.testing.assert_close(normalized, torch.tensor([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="positive phase_tolerance_deg"):
        SingleArmInsertState._orientation_reward_error(
            phase_error,
            normalize_by_asset_tolerance=True,
            phase_tolerance_deg=None,
        )


def test_square_v3_precision_orientation_profile_preserves_xy_reward_peak() -> None:
    _, source = compose_profile(
        ROOT
        / "config/regular_insert/mjlab/"
        "square_v3_clearance_0p5mm_episode_noise_1mm_yaw1deg_"
        "fine_xy_tol_orientation_30m/train.yaml"
    )

    config = resolved_config(source, mode="train")
    reward = config["environment"]["reward"]["tacinsert"]

    assert reward["xy_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_fine_dist_coef"] == pytest.approx([2_000.0, 2.0])
    assert reward["xy_fine_dist_scale"] == pytest.approx(1.0)
    assert reward["xy_fine_activation_depths"] == pytest.approx(1.15)
    assert reward["xy_fine_activation_width_depths"] == pytest.approx(0.05)
    assert reward["xy_dist_scale"] + reward["xy_fine_dist_scale"] == pytest.approx(
        2.0
    )
    orientation = reward["orientation"]
    assert orientation["enabled"] is True
    assert orientation["mode"] == "squashed_phase_error"
    assert orientation["dist_coef"] == pytest.approx([1.0, 2.0])
    assert orientation["normalize_by_asset_tolerance"] is True
    assert orientation["entry_gate_enabled"] is True
    assert orientation["entry_gate_start_height_m"] == pytest.approx(0.005)
    assert orientation["entry_gate_full_height_m"] == pytest.approx(0.001)


def test_z_distance_maps_asset_depth_to_regular_reference_depth() -> None:
    mapped = SingleArmInsertState._map_z_distance_by_insertion_depth(
        torch.tensor([0.01395, 0.0093, 0.00465, 0.0, -0.00093]),
        insertion_depth_m=0.0093,
        reference_depth_m=0.0375,
    )

    torch.testing.assert_close(
        mapped,
        torch.tensor([0.05625, 0.0375, 0.01875, 0.0, 0.00375]),
    )


def test_state_contact_queries_ignore_inactive_capacity_slots() -> None:
    state = object.__new__(SingleArmInsertState)
    state.device = torch.device("cpu")
    state.num_envs = 1
    state.model = SimpleNamespace(ngeom=3)
    state.data = SimpleNamespace(
        nacon=torch.tensor([1]),
        contact=SimpleNamespace(
            type=torch.tensor([1, 1]),
            worldid=torch.tensor([0, 0]),
            geom=torch.tensor([[0, 1], [0, 2]]),
            dist=torch.tensor([-0.001, -0.02]),
        ),
    )
    first = torch.tensor([True, False, False])
    second = torch.tensor([False, True, True])

    torch.testing.assert_close(
        state.max_penetration(first, second),
        torch.tensor([0.001]),
    )


def test_terminal_training_summary_is_compact_and_task_oriented() -> None:
    text = format_training_summary(
        iteration=54,
        total_iterations=611,
        total_steps=1_769_472,
        target_steps=20_000_000,
        session_elapsed_seconds=808.0,
        eta_seconds=8_000.0,
        fps=2_377,
        collection_seconds=5.2,
        learning_seconds=8.8,
        success_rate=0.99,
        episode_return=1_306.8,
        episode_length=500.0,
        episode_window=100,
        losses={
            "approx_kl": 0.00873,
            "clip_fraction": 0.1179,
            "explained_variance": 0.9798,
            "contact_teacher": 0.01234,
            "contact_teacher_fraction": 0.0876,
            "value": 0.00255,
            "surrogate": -0.0104,
            "gradient_norm": 25.7,
        },
        learning_rate=1.975e-5,
        action_std=0.953,
        desired_kl=0.008,
        diagnostics={},
        color=False,
    )

    assert "[TASK]    SUCCESS 99.0% | raw return 1306.80" in text
    assert "[OPT]     KL 0.00873/0.00800" in text
    assert "[VALUE]   explained 98.0%" in text
    assert "[AUX]     contact teacher 0.01234 | active samples 8.8%" in text
    assert "[PERF]    2,377 steps/s" in text
    assert "[PHYSICS] OK | invalid 0 | emergency 0 | peer truncations 0" in text
    assert "Mean reward" not in text
    assert "reward_xy" not in text
    assert "Mean loss loss" not in text


def test_terminal_training_summary_surfaces_physics_reason() -> None:
    text = format_training_summary(
        iteration=1,
        total_iterations=1,
        total_steps=32_768,
        target_steps=32_768,
        session_elapsed_seconds=10.0,
        eta_seconds=0.0,
        fps=3_000,
        collection_seconds=4.0,
        learning_seconds=6.0,
        success_rate=None,
        episode_return=None,
        episode_length=None,
        episode_window=0,
        losses={},
        learning_rate=1.0e-4,
        action_std=1.0,
        desired_kl=0.008,
        diagnostics={
            "actual_invalid_envs": 1.0,
            "batch_emergency_resets": 1.0,
            "peer_truncations": 255.0,
            "invalid_qacc_limit": 1.0,
        },
        color=False,
    )

    assert "waiting for the first completed episode" in text
    assert "[PHYSICS] WARNING | invalid 1 | emergency 1 | peer truncations 255" in text
    assert "reason qacc_limit=1" in text


def test_terminal_evaluation_summary_highlights_fixed_gpu_result() -> None:
    text = format_evaluation_summary(
        {
            "success_rate": 0.97265625,
            "successes": 249,
            "episodes": 256,
            "invalid_physics_episodes": 0,
            "mean_episode_return": 1_280.5,
            "mean_episode_length": 500.0,
            "elapsed_seconds": 31.2,
        },
        promoted=True,
        color=False,
    )

    assert text == (
        "[EVAL]    SUCCESS 97.27% (249/256) | invalid 0/256 | "
        "return 1280.50 | length 500.0 | 31.2s | BEST UPDATED"
    )


def test_gpu_episode_summary_reports_exact_counts() -> None:
    summary = _episode_summary(
        [
            {
                "return": 1.0,
                "length": 10,
                "success": True,
                "strict_success": True,
                "invalid_physics": False,
                "completed": True,
                "final_root_xy_m": 0.0,
                "final_root_z_m": 0.0,
                "final_tip_xy_m": 0.0,
                "final_tip_z_m": 0.0,
                "final_yaw_error_rad": 0.0,
                "final_center_error_m": 0.00002,
                "final_roll_pitch_error_rad": 0.0,
                "max_peg_socket_penetration_m": 0.0005,
                "max_wrist_force_n": 2.0,
            },
            {
                "return": 3.0,
                "length": 20,
                "success": False,
                "strict_success": False,
                "invalid_physics": True,
                "completed": True,
                "final_root_xy_m": 0.01,
                "final_root_z_m": 0.02,
                "final_tip_xy_m": 0.01,
                "final_tip_z_m": 0.02,
                "final_yaw_error_rad": 0.5,
                "final_center_error_m": 0.00008,
                "final_roll_pitch_error_rad": math.radians(1.0),
                "max_peg_socket_penetration_m": 0.002,
                "max_wrist_force_n": 40.0,
            },
        ]
    )

    assert summary["successes"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["strict_success_rate"] == 0.5
    assert summary["invalid_physics_rate"] == 0.5
    assert summary["mean_episode_return"] == 2.0
    assert summary["mean_final_center_error_m"] == pytest.approx(0.00005)
    assert summary["mean_final_roll_pitch_error_deg"] == pytest.approx(0.5)


def test_hole_observation_error_summary_reports_recovery_radius() -> None:
    rows = [
        {
            "initial_hole_observation_error_xy_m": error_m,
            "strict_success": success,
        }
        for error_m, success in (
            (0.0005, True),
            (0.0015, True),
            (0.0018, False),
            (0.0030, False),
            (0.0050, True),
            (0.0070, False),
        )
    ]
    summary = _hole_observation_error_summary(rows)
    bins = summary["hole_observation_error_recovery_bins"]
    assert bins["0_to_1_mm"] == {
        "episodes": 1,
        "strict_successes": 1,
        "strict_success_rate": 1.0,
    }
    assert bins["1_to_2_mm"] == {
        "episodes": 2,
        "strict_successes": 1,
        "strict_success_rate": 0.5,
    }
    assert bins["2_to_4_mm"]["strict_success_rate"] == 0.0
    assert bins["4_to_6_mm"]["strict_success_rate"] == 1.0
    assert bins["6_mm_and_above"]["strict_success_rate"] == 0.0


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"final_center_error_m": 0.000059}, "xy_not_aligned"),
        ({"final_roll_pitch_error_rad": 0.01}, "roll_pitch_not_aligned"),
        ({"final_yaw_error_rad": 0.01, "yaw_threshold_rad": 0.0075}, "yaw_not_aligned"),
        ({"final_insertion_depth_m": 0.019}, "not_fully_inserted"),
        ({}, "success_hold_not_completed"),
    ],
)
def test_sim2real_failure_reason_uses_strict_insertion_metrics(
    overrides: dict[str, float], expected: str
) -> None:
    values = {
        "legacy_success": False,
        "strict_success": False,
        "final_root_xy_m": 0.0,
        "final_root_z_m": 0.01,
        "final_yaw_error_rad": 0.0,
        "phase_tolerance_rad": math.inf,
        "max_penetration_m": 0.0,
        "invalid_physics": False,
        "final_insertion_depth_m": 0.021,
        "final_center_error_m": 0.000049,
        "final_roll_pitch_error_rad": 0.008,
        "insertion_depth_threshold_m": 0.020,
        "center_error_threshold_m": 0.00005,
        "roll_pitch_threshold_rad": math.radians(0.5),
        "yaw_threshold_rad": None,
    }
    values.update(overrides)

    assert _failure_reason(**values) == expected


def test_gpu_eval_records_invalid_world_but_retries_emergency_reset_peers() -> None:
    active = torch.tensor([True, True, True, False])
    dones = torch.tensor([True, True, True, True])

    assert _recordable_dones(
        active,
        dones,
        torch.tensor([False, True, False, False]),
    ).tolist() == [False, True, False, False]
    assert _recordable_dones(
        active,
        dones,
        torch.zeros(4, dtype=torch.bool),
    ).tolist() == [True, True, True, False]
    assert _recordable_dones(
        active,
        dones,
        torch.tensor([False, True, False, False]),
        synchronized_resets=False,
    ).tolist() == [True, True, True, False]


def test_gpu_eval_reward_components_match_cpu_step_weighting() -> None:
    rows = [
        {
            "length": 1,
            **{key: 1.0 for key in REWARD_COMPONENT_KEYS},
        },
        {
            "length": 3,
            **{key: 3.0 for key in REWARD_COMPONENT_KEYS},
        },
    ]
    summary = _reward_component_summary(rows)
    assert summary == {f"{key}_mean": 2.5 for key in REWARD_COMPONENT_KEYS}


def test_gpu_eval_treats_disabled_reward_components_as_zero() -> None:
    totals = {
        "enabled": torch.zeros(2, dtype=torch.float64),
        "disabled": torch.zeros(2, dtype=torch.float64),
    }
    _accumulate_reward_components(
        totals,
        {"enabled": torch.tensor([1.0, 2.0])},
        torch.tensor([True, False]),
    )

    torch.testing.assert_close(
        totals["enabled"], torch.tensor([1.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        totals["disabled"], torch.zeros(2, dtype=torch.float64)
    )


def test_five_fractional_evaluations_align_with_runner_checkpoint_indices() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {"evaluation": _config()["evaluation"]}
    runner.env = type("Env", (), {"num_envs": 256})()
    runner.cfg = {"num_steps_per_env": 128, "save_interval": 4}
    runner.gpu_world_size = 1
    runner._target_iterations = 611
    runner.training_plan = {"target_timesteps": 20_000_000}
    assert not runner._should_evaluate(0)
    assert runner._should_evaluate(120)
    assert runner._should_evaluate(244)
    assert runner._should_evaluate(364)
    assert runner._should_evaluate(488)
    assert not runner._should_evaluate(610)


def test_explicit_gpu_evaluation_milestones_align_with_checkpoints() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {
        "evaluation": {
            "enabled": True,
            "evaluations_per_training": 10,
            "milestone_timesteps": [
                5_000_000,
                10_000_000,
                15_000_000,
                20_000_000,
                25_000_000,
                26_000_000,
                27_000_000,
                28_000_000,
                29_000_000,
                30_000_000,
            ],
        },
        "training": {"total_timesteps": 30_000_000},
    }
    runner.env = type("Env", (), {"num_envs": 256})()
    runner.cfg = {"num_steps_per_env": 128, "save_interval": 31}
    runner.gpu_world_size = 1
    runner._target_iterations = 916
    runner.training_plan = {"target_timesteps": 30_000_000}
    expected = {155, 310, 465, 620, 775, 806, 837, 868, 899}
    assert all(runner._should_evaluate(index) for index in expected)
    assert not runner._should_evaluate(915)


def test_training_video_is_deferred_for_multi_gpu_runs() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.forcebench_config = {"video": {"enabled": True}}
    runner.gpu_world_size = 1
    assert runner._should_run_training_video()

    runner.gpu_world_size = 2
    assert not runner._should_run_training_video()

    runner.forcebench_config["video"]["enabled"] = False
    runner.gpu_world_size = 1
    assert not runner._should_run_training_video()


def test_gpu_checkpoint_interval_can_be_requested_in_timesteps() -> None:
    config = _config()
    config["training"]["checkpoint_every_timesteps"] = 1_000_000

    runner = make_runner_cfg(config)
    product = wandb_product_config(config, derive_training_plan(config, world_size=1))

    assert runner.save_interval == 31
    assert product["checkpoint"] == {
        "every_iterations": 31,
        "every_timesteps": 1_015_808,
    }


def test_gpu_eval_promotes_only_the_strongest_checkpoint(tmp_path: Path) -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner._run_dir = tmp_path
    checkpoint_dir = checkpoints_dir(tmp_path)
    checkpoint_dir.mkdir()
    first = checkpoint_dir / "model_1.pt"
    second = checkpoint_dir / "model_2.pt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    summary_path = tmp_path / "summary.json"

    first_summary = {"success_rate": 0.8, "mean_episode_return": 10.0}
    assert runner._promote_best(first, summary_path, first_summary)
    best = checkpoint_dir / "best_model.pt"
    assert best.read_bytes() == b"first"
    assert not best.is_symlink()

    second_summary = {"success_rate": 0.7, "mean_episode_return": 20.0}
    assert not runner._promote_best(second, summary_path, second_summary)
    assert best.read_bytes() == b"first"


def test_gpu_run_layout_uses_hydra_run_and_resolves_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_root = tmp_path / "single_arm_insert_mjlab"
    run_dir = log_root / "test-run"
    hydra_dir = run_dir / ".hydra"
    hydra_dir.mkdir(parents=True)
    for name in ("config.yaml", "hydra.yaml", "overrides.yaml"):
        (hydra_dir / name).write_text(f"name: {name}\n", encoding="utf-8")

    hydra_config = SimpleNamespace(runtime=SimpleNamespace(output_dir=str(run_dir)))
    monkeypatch.setattr(HydraConfig, "get", staticmethod(lambda: hydra_config))
    assert _training_log_dir(log_root) == run_dir.resolve()
    assert sorted(path.name for path in (run_dir / ".hydra").iterdir()) == [
        "config.yaml",
        "hydra.yaml",
        "overrides.yaml",
    ]

    checkpoint_dir = checkpoints_dir(run_dir)
    checkpoint_dir.mkdir()
    first = checkpoint_dir / "model_4.pt"
    latest = checkpoint_dir / "model_12.pt"
    first.touch()
    latest.touch()
    assert latest_checkpoint(run_dir) == latest
    assert _resolve_checkpoint(run_dir, "model_4.pt") == first
    assert run_dir_from_checkpoint(first) == run_dir.resolve()

    best = checkpoint_dir / "best_model.pt"
    best.write_bytes(b"best")
    (run_dir / "best_gpu_eval.json").write_text(
        json.dumps({"global_step": 1_572_864}), encoding="utf-8"
    )
    assert latest_checkpoint(run_dir) == best
    assert _checkpoint_step(best, {}) == 1_572_864


def test_checkpoint_step_prefers_total_environment_metadata(tmp_path: Path) -> None:
    checkpoint = checkpoints_dir(tmp_path) / "model_4.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"num_envs": 256, "num_steps_per_env": 128}),
        encoding="utf-8",
    )

    assert _checkpoint_step(checkpoint, {}) == 5 * 256 * 128


def test_runner_redirects_stock_rsl_checkpoint_to_product_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mjlab.rl import MjlabOnPolicyRunner

    saved: dict[str, object] = {}

    def fake_save(self, path, infos):
        saved["path"] = Path(path)
        saved["infos"] = infos

    monkeypatch.setattr(MjlabOnPolicyRunner, "save", fake_save)
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner._run_dir = tmp_path.resolve()
    runner.gpu_global_rank = 1
    runner.env = type(
        "Env",
        (),
        {"normalization_state_dict": lambda self: {"count": 1}},
    )()
    runner.save(str(tmp_path / "model_8.pt"))

    assert saved["path"] == checkpoints_dir(tmp_path) / "model_8.pt"
    assert saved["infos"] == {"vecnormalize": {"count": 1}}
    assert checkpoints_dir(tmp_path).is_dir()


def test_nested_checkpoint_resume_uses_run_root_and_custom_loader(
    tmp_path: Path,
) -> None:
    config = _config()
    run_dir = tmp_path / "source-run"
    checkpoint = checkpoints_dir(run_dir) / "model_8.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    config["run"]["resume_checkpoint"] = str(checkpoint)

    runner_cfg = make_runner_cfg(config, world_size=4, max_iterations=10)
    assert runner_cfg.resume is False
    assert runner_cfg.logger["resume_from"] == str(run_dir.resolve())


def test_resume_fingerprint_covers_world_size_and_task_contract() -> None:
    config = _config()
    baseline = config_fingerprint(config, world_size=4)
    assert baseline != config_fingerprint(config, world_size=2)
    phase_gating = config["environment"]["reward"]["tacinsert"]["phase_gating"]
    phase_gating["z_gate_enabled"] = not phase_gating["z_gate_enabled"]
    assert baseline != config_fingerprint(config, world_size=4)


def test_resume_fingerprint_allows_only_a_larger_target_budget() -> None:
    source = _config()
    source_total = source["training"]["total_timesteps"]
    baseline = config_fingerprint(source, world_size=1)

    extended = copy.deepcopy(source)
    extended["training"]["total_timesteps"] = source_total * 3
    assert (
        resume_compatibility_fingerprint(
            extended,
            world_size=1,
            source_total_timesteps=source_total,
        )
        == baseline
    )

    extended["environment"]["reward"]["tacinsert"]["action_penalty_scale"] += 0.1
    assert (
        resume_compatibility_fingerprint(
            extended,
            world_size=1,
            source_total_timesteps=source_total,
        )
        != baseline
    )


def test_checkpoint_fingerprint_accepts_only_the_current_contract() -> None:
    config = _config()
    current = config_fingerprint(config, world_size=1)
    historical = {
        "768219565aa01a55376b3e85f9949c3f152b3ee68a7f94d0268699b544154d00",
        "d23c287fcfdd1574dd12c5457d6d5f54fd1109df65344a025ed8a48e7c6f5b92",
        "8c74a08b6c13250ab14f1a0072fc2babc51e3376b1cccf2a3aab02ff1fe37b0d",
        "66b317feaea814e7ff5e0bb5d2f8c2da25c8305320cc8a90ca0371dac2824634",
    }
    assert current not in historical


def test_gpu_video_resolves_entity_prefixed_camera_aliases() -> None:
    class Camera:
        def __init__(self, name):
            self.name = name

    class Model:
        names = ("task/front", "task/handcam_rgb")
        ncam = len(names)

        def camera(self, index):
            return Camera(self.names[index])

    class Simulation:
        mj_model = Model()

    class Environment:
        sim = Simulation()

    environment = Environment()
    assert _resolve_camera_name(environment, "front") == "task/front"
    assert _resolve_camera_name(environment, "wrist") == "task/handcam_rgb"


def test_atomic_json_never_leaves_a_partial_target(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    ForceBenchOnPolicyRunner._atomic_json(path, {"success_rate": 0.9})
    assert json.loads(path.read_text(encoding="utf-8")) == {"success_rate": 0.9}
    assert not list(tmp_path.glob(".*.tmp"))


def test_product_yaml_contains_only_public_runtime_decisions() -> None:
    root = ROOT / "config/regular_insert/mjlab/default"
    _, environment_source = compose_profile(root / "environment.yaml")
    _, train_source = compose_profile(root / "train.yaml")
    _, evaluation_source = compose_profile(root / "eval.yaml")
    train_unresolved = OmegaConf.to_container(train_source, resolve=False)
    environment = OmegaConf.to_container(environment_source, resolve=True)[
        "environment"
    ]
    train = OmegaConf.to_container(train_source, resolve=True)
    evaluation = OmegaConf.to_container(evaluation_source, resolve=True)

    assert set(environment) == {
        "task_id",
        "asset_id",
        "phase_observation",
        "reward",
        "reset_randomization",
        "observation_noise",
    }
    assert environment["task_id"] == "regular_insert"
    assert environment["asset_id"] is None
    assert set(train["evaluation"]) == {
        "enabled",
        "evaluations_per_training",
    }
    assert train["evaluation"]["evaluations_per_training"] == 5
    assert set(train["video"]) == {"enabled"}
    assert train["runtime"] == {
        "seed": 0,
        "gpu_ids": [0],
        "num_envs": 256,
    }
    assert train["training"] == {
        "total_timesteps": 20_000_000,
        "recipe": "factory_v1",
    }
    assert train["reward_recipe"] == "factory_v1"
    assert train_unresolved["run"]["log_root"] == (
        "logs/rl/mjlab/${environment.task_id}"
    )
    assert "environment" not in evaluation
    assert set(evaluation["run"]) == {"dir", "checkpoint", "output_dir"}
    assert set(evaluation["evaluation"]) == {"episodes"}
    forbidden = {
        "physics_profile",
        "screening_episodes",
        "acceptance_episodes",
        "acceptance_trigger",
        "acceptance_success_rate",
        "require_zero_invalid",
    }
    serialized = json.dumps({"environment": environment, "train": train})
    assert all(key not in serialized for key in forbidden)


def test_training_outputs_are_rooted_in_the_current_project_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("WANDB_DIR", "/tmp/previous-wandb-dir")

    _configure_logging(config)
    run_dir = ROOT / "logs" / "rl" / "mjlab" / "regular_insert" / "test-run"
    _configure_run_logging(run_dir)

    assert config["run"]["log_root"] == "logs/rl/mjlab/regular_insert"
    assert Path(os.environ["WANDB_DIR"]) == run_dir


def test_unified_cli_allocates_a_timestamped_mjlab_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_hydra_config():
        raise ValueError("HydraConfig was not set")

    monkeypatch.setattr(HydraConfig, "get", staticmethod(missing_hydra_config))
    log_root = tmp_path / "logs" / "rl" / "mjlab" / "regular_insert" / "smoke"

    run_dir = _training_log_dir(log_root)

    assert run_dir.parent == log_root
    assert run_dir.is_dir()
    assert len(run_dir.name) == len("20260723_123456")


def test_gpu_wandb_uses_cpu_metric_names_and_true_environment_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cpu_metric_name("ForceBench_Rollout/ep_rew_mean") == "rollout/ep_rew_mean"
    assert cpu_metric_name("ForceBench_Rollout/success") == "rollout/success_rate"
    assert cpu_metric_name("ForceBench_Rollout/reward_xy") == "rollout/reward_xy_mean"
    assert (
        cpu_metric_name("ForceBench_Rollout/actual_invalid_envs")
        == "rollout/actual_invalid_envs"
    )
    assert (
        cpu_metric_name("ForceBench_Rollout/invalid_qacc_limit")
        == "rollout/invalid_qacc_limit"
    )
    assert cpu_metric_name("Loss/approx_kl") == "train/approx_kl"
    assert (
        cpu_metric_name("Loss/contact_teacher")
        == "train/contact_teacher_loss"
    )
    assert (
        cpu_metric_name("Loss/contact_teacher_fraction")
        == "train/contact_teacher_active_fraction"
    )
    assert cpu_metric_name("EvalGPU/success_rate") == "eval/success_rate"
    assert cpu_metric_name("Train/mean_reward/time") is None
    assert cpu_metric_name("Perf/collection_time") is None
    assert cpu_metric_name("Loss/gradient_norm") is None

    class Run:
        def __init__(self) -> None:
            self.rows = []

        def log(self, metrics, step) -> None:
            self.rows.append((metrics, step))

    writer = object.__new__(ForceBenchWandbLogWriter)
    writer.global_steps_per_iteration = 131_072
    writer.num_learning_epochs = 5
    writer._started_at = 100.0
    writer._run = Run()
    writer._pending_step = None
    writer._pending_metrics = {}
    monkeypatch.setattr(
        "envs.rl.mjlab.wandb_logging.time.monotonic",
        lambda: 105.0,
    )
    writer.add_scalar("ForceBench_Rollout/ep_rew_mean", 12.5, 0)
    writer.add_scalar("Loss/entropy", 3.0, 0)
    writer.add_scalar("Loss/approx_kl", 0.008, 1)

    assert writer._run.rows == [
        (
            {
                "rollout/ep_rew_mean": 12.5,
                "train/entropy_loss": -3.0,
                "time/total_timesteps": 131_072,
                "time/iterations": 1,
                "time/time_elapsed": 5,
                "train/n_updates": 5,
            },
            131_072,
        )
    ]
    writer._flush()
    assert writer._run.rows[-1] == (
        {
            "train/approx_kl": 0.008,
            "time/total_timesteps": 262_144,
            "time/iterations": 2,
            "time/time_elapsed": 5,
            "train/n_updates": 10,
        },
        262_144,
    )


def test_gpu_wandb_config_uses_cpu_product_sections() -> None:
    config = _config()
    config["runtime"]["gpu_ids"] = [0, 1, 2, 3]
    plan = derive_training_plan(config, world_size=4)
    product = wandb_product_config(config, plan)

    assert set(product) == {
        "backend",
        "logging_contract_version",
        "experiment",
        "run",
        "training",
        "algorithm",
        "policy",
        "normalization",
        "checkpoint",
        "environment",
        "eval_video",
        "wandb",
    }
    assert product["backend"] == "mjlab_gpu"
    assert product["logging_contract_version"] == "synchronized_episode_v2"
    assert product["training"]["recipe_version"] == "factory_v1"
    assert product["training"]["reward_recipe_version"] == "factory_v1"
    assert product["training"]["num_envs"] == 256
    assert product["training"]["num_envs_per_gpu"] == 64
    assert product["training"]["gpu_ids"] == [0, 1, 2, 3]
    assert product["algorithm"]["n_steps"] == 128
    assert product["algorithm"]["batch_size"] == 512
    assert product["algorithm"]["num_mini_batches"] == 64
    assert product["algorithm"]["n_epochs"] == 4
    assert product["algorithm"]["optimizer_steps_per_iteration"] == 256
    assert product["algorithm"]["learning_rate"] == pytest.approx(1.0e-4)
    assert product["algorithm"]["target_kl"] is None
    assert product["algorithm"]["vf_coef"] == pytest.approx(2.0)
    assert product["algorithm"]["lr_schedule"]["max_learning_rate"] == pytest.approx(
        3.0e-4
    )
    assert product["algorithm"]["lr_schedule"]["update_interval"] == "epoch"
    assert product["policy"]["recurrent"]["hidden_size"] == 1024
    assert "env_cfg" not in product
    assert "train_cfg" not in product


def test_gpu_wandb_resume_separates_legacy_metric_contract(tmp_path: Path) -> None:
    (tmp_path / "wandb_run_id.txt").write_text("legacy-id\n", encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"config_fingerprint": "unchanged"}),
        encoding="utf-8",
    )
    assert (
        compatible_resume_run_id(
            tmp_path,
            logging_contract_version="cpu_aligned_v1",
        )
        is None
    )

    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"wandb_logging_contract_version": "cpu_aligned_v1"}),
        encoding="utf-8",
    )
    assert (
        compatible_resume_run_id(
            tmp_path,
            logging_contract_version="cpu_aligned_v1",
        )
        == "legacy-id"
    )


def test_gpu_rollout_logger_matches_cpu_step_and_terminal_aggregation() -> None:
    captured: dict[str, object] = {}

    def process_env_step(rewards, dones, extras, intrinsic_rewards=None):
        captured["rewards"] = rewards
        captured["extras"] = extras

    logger = SimpleNamespace(
        writer=object(),
        ep_extras=[],
        process_env_step=process_env_step,
        log=lambda *args, **kwargs: captured.update(logged=list(logger.ep_extras)),
    )
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.logger = logger
    runner.device = "cpu"
    runner.gpu_global_rank = 0
    runner.cfg = {"num_steps_per_env": 1}
    runner._rollout_metric_sums = torch.zeros(
        len(REWARD_COMPONENT_KEYS), dtype=torch.float64
    )
    runner._rollout_metric_count = 0
    runner._diagnostic_metric_sums = torch.zeros(
        len(DIAGNOSTIC_METRIC_KEYS), dtype=torch.float64
    )
    runner._episode_returns = torch.zeros(2, dtype=torch.float64)
    runner._episode_lengths = torch.zeros(2, dtype=torch.int64)
    runner._rollout_step_index = 0
    runner._iteration_episode_records = []
    runner._recent_episode_returns = deque(maxlen=100)
    runner._recent_episode_lengths = deque(maxlen=100)
    runner._terminal_successes = deque(maxlen=100)
    runner._log_raw_environment_rewards()

    step_metrics = {
        key: torch.tensor([float(index), float(index + 2)])
        for index, key in enumerate(REWARD_COMPONENT_KEYS)
    }
    logger.process_env_step(
        torch.tensor([9.0, 9.0]),
        torch.tensor([True, True]),
        {
            FORCEBENCH_STEP_METRICS_KEY: step_metrics,
            FORCEBENCH_DIAGNOSTIC_METRICS_KEY: {
                key: torch.tensor(0.0) for key in DIAGNOSTIC_METRIC_KEYS
            },
            "terminal_env_ids": torch.tensor([0, 1]),
            "terminal_success": torch.tensor([True, False]),
            "terminal_invalid_physics": torch.tensor([False, False]),
            Sb3VecNormalizeWrapper.RAW_REWARDS_KEY: torch.tensor([1.0, 2.0]),
            "log": {
                "Episode_Metrics/success": torch.tensor(0.25),
                "unrelated": torch.tensor(3.0),
            },
        },
    )
    logger.log()

    assert torch.equal(captured["rewards"], torch.tensor([1.0, 2.0]))
    assert set(captured["extras"]["log"]) == {"unrelated"}
    rollout = captured["logged"][-1]
    assert float(rollout["ForceBench_Rollout/success"]) == 0.5
    assert float(rollout["ForceBench_Rollout/ep_rew_mean"]) == 1.5
    assert float(rollout["ForceBench_Rollout/ep_len_mean"]) == 1.0
    assert float(rollout["ForceBench_Rollout/reward_xy"]) == 1.0
    assert float(rollout["ForceBench_Rollout/actual_invalid_envs"]) == 0.0
    assert runner._rollout_metric_count == 0

    emergency_metrics = {key: torch.tensor(0.0) for key in DIAGNOSTIC_METRIC_KEYS}
    emergency_metrics.update(
        {
            "actual_invalid_envs": torch.tensor(1.0),
            "batch_emergency_resets": torch.tensor(1.0),
            "peer_truncations": torch.tensor(1.0),
            "invalid_qacc_limit": torch.tensor(1.0),
        }
    )
    logger.process_env_step(
        torch.tensor([9.0, 9.0]),
        torch.tensor([True, True]),
        {
            FORCEBENCH_STEP_METRICS_KEY: step_metrics,
            FORCEBENCH_DIAGNOSTIC_METRICS_KEY: emergency_metrics,
            "terminal_env_ids": torch.tensor([0, 1]),
            "terminal_success": torch.tensor([True, False]),
            "terminal_invalid_physics": torch.tensor([True, False]),
            Sb3VecNormalizeWrapper.RAW_REWARDS_KEY: torch.tensor([3.0, 4.0]),
        },
    )
    logger.log()

    # The truly invalid world is retained as a failure. Its healthy timeout
    # peer is censored, so it cannot replace the rolling window with a fake 0%.
    rollout = captured["logged"][-1]
    assert float(rollout["ForceBench_Rollout/success"]) == pytest.approx(1 / 3)
    assert float(rollout["ForceBench_Rollout/ep_rew_mean"]) == 2.0
    assert float(rollout["ForceBench_Rollout/ep_len_mean"]) == 1.0
    assert float(rollout["ForceBench_Rollout/actual_invalid_envs"]) == 1.0
    assert float(rollout["ForceBench_Rollout/batch_emergency_resets"]) == 1.0
    assert float(rollout["ForceBench_Rollout/peer_truncations"]) == 1.0
    assert float(rollout["ForceBench_Rollout/invalid_qacc_limit"]) == 1.0
    assert runner._episode_returns.tolist() == [0.0, 0.0]


def test_mjlab_launcher_prioritizes_the_current_project_source() -> None:
    expected = str(ROOT)
    assert os.environ["PYTHONPATH"].split(os.pathsep)[0] == expected


def test_mjlab_launcher_does_not_print_misleading_outer_environment() -> None:
    launcher = (ROOT / "envs/rl/mjlab/train.sh").read_text(encoding="utf-8")
    assert 'echo "CUDA_VISIBLE_DEVICES=' not in launcher
    assert 'echo "CONDA_ENV=' not in launcher


def test_mjlab_git_snapshot_only_scans_the_product_repository() -> None:
    runner = object.__new__(ForceBenchOnPolicyRunner)
    runner.logger = SimpleNamespace(
        git_status_repos=["/installed/rsl_rl/__init__.py", "/installed/mjlab/train.py"]
    )
    runner._configure_git_snapshot_sources()

    assert runner.logger.git_status_repos == [
        str((ROOT / "envs/rl/mjlab/runner.py").resolve())
    ]


def test_legacy_run_config_is_rejected() -> None:
    current = _config()
    legacy = json.loads(json.dumps(current))
    legacy["environment"].update(
        {
            "task_id": "regular_insert",
            "physics_profile": "soft_contact",
            "cameras": ["front"],
            "mjlab": {
                "compatibility_profile": "soft_contact_mjlab_v1",
                "unsupported_feature_policy": "calibrated",
            },
        }
    )
    legacy["evaluation"].update(
        {
            "screening_episodes": 256,
            "acceptance_episodes": 1024,
            "acceptance_trigger": 0.80,
            "acceptance_success_rate": 0.835,
            "require_zero_invalid": True,
        }
    )
    with pytest.raises(ValueError):
        resolved_config(legacy, mode="train")


def test_run_without_current_manifest_is_rejected(
    tmp_path: Path,
) -> None:
    legacy = _config()
    legacy["runtime"] = {
        "seed": 2,
        "gpu_ids": "all",
        "num_envs_per_gpu": 64,
    }
    params = tmp_path / "params"
    params.mkdir()
    (params / "forcebench.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(legacy)),
        encoding="utf-8",
    )
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"world_size": 4}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="run_manifest.json"):
        load_run_config(tmp_path)


def test_layer_norm_recurrent_model_preserves_batch_shape() -> None:
    from envs.rl.mjlab.model import LayerNormRNNModel

    assert issubclass(LayerNormRNNModel, torch.nn.Module)


def test_recurrent_model_uses_sb3_orthogonal_mlp_gains() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import LayerNormRNNModel

    observations = TensorDict({"actor": torch.zeros(4, 3)}, batch_size=[4])
    model = LayerNormRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        2,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        output_init_gain=0.01,
    )
    linear_layers = [
        module for module in model.mlp if isinstance(module, torch.nn.Linear)
    ]
    assert linear_layers[0].weight.norm().item() == pytest.approx(12**0.5)
    assert linear_layers[1].weight.norm().item() == pytest.approx(8**0.5)
    assert linear_layers[-1].weight.norm().item() == pytest.approx(2**0.5 * 0.01)
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in linear_layers)


def test_recurrent_model_can_initialize_a_task_local_output_bias() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import LayerNormRNNModel

    observations = TensorDict({"actor": torch.zeros(4, 3)}, batch_size=[4])
    model = LayerNormRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        2,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        output_init_bias=(0.0, -0.25),
    )
    output_layer = [
        module for module in model.mlp if isinstance(module, torch.nn.Linear)
    ][-1]
    torch.testing.assert_close(output_layer.bias, torch.tensor([0.0, -0.25]))


def test_contact_residual_is_exactly_zero_without_lateral_contact() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import (
        ContactGatedResidualRNNModel,
        LayerNormRNNModel,
    )

    observations = TensorDict({"actor": torch.zeros(4, 25)}, batch_size=[4])
    model_args = (
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
    )
    torch.manual_seed(37)
    nominal = LayerNormRNNModel(
        *model_args,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    torch.manual_seed(37)
    residual = ContactGatedResidualRNNModel(
        *model_args,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    residual.contact_residual[-1].bias.data.fill_(0.5)

    torch.testing.assert_close(nominal(observations), residual(observations))


def test_contact_teacher_direction_is_unscaled_and_ungated() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(2, 25)
    observations = TensorDict({"actor": values}, batch_size=[2])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_residual_action_scale=(0.05, 0.05, 0.0, 0.0, 0.0, 0.0),
    )
    model.contact_residual[-1].weight.data.zero_()
    model.contact_residual[-1].bias.data.fill_(math.atanh(0.5))
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )

    model.reset()
    combined = model(observations)
    teacher_direction = model.last_contact_teacher_output()
    model.reset()
    nominal = model.mlp(model.get_latent(observations))

    # No contact means the physical actor remains the exact nominal policy,
    # while the teacher still sees the full unit-scale direction prediction.
    torch.testing.assert_close(combined, nominal)
    torch.testing.assert_close(
        teacher_direction, torch.full_like(teacher_direction, 0.5)
    )


def test_contact_residual_uses_observable_lateral_wrench_and_exports() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(1, 25)
    values[:, 13] = 3.0
    observations = TensorDict({"actor": values}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    model.contact_residual[-1].bias.data.fill_(0.5)
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )
    model.reset()
    expected = model(observations)
    model.reset()
    scripted = torch.jit.script(model.as_jit())
    actual = scripted(values)

    assert torch.count_nonzero(expected) > 0
    torch.testing.assert_close(actual, expected)
    scripted.reset()


def test_contact_residual_can_shift_wrench_moment_to_peg_tip() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(1, 25)
    values[:, 13:19] = torch.tensor([[3.0, 2.0, 0.0, 0.1, 0.2, 0.0]])
    observations = TensorDict({"actor": values}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_residual_wrench_tip_offset_m=0.06,
    )
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )

    shifted = model._contact_residual_observation(values)

    torch.testing.assert_close(shifted[..., :16], values[..., :16])
    assert shifted[0, 16].item() == pytest.approx(-0.02)
    assert shifted[0, 17].item() == pytest.approx(0.38)
    torch.testing.assert_close(shifted[..., 18:], values[..., 18:])

    model.reset()
    expected = model(observations)
    model.reset()
    scripted = torch.jit.script(model.as_jit())
    torch.testing.assert_close(scripted(values), expected)


def test_contact_residual_output_reset_makes_warm_start_an_exact_noop() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(2, 25)
    values[:, 13] = 4.0
    observations = TensorDict({"actor": values}, batch_size=[2])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_axial_branch_enabled=True,
    )
    model.contact_residual[-1].weight.data.fill_(0.2)
    model.contact_residual[-1].bias.data.fill_(0.3)
    model.contact_axial_branch[-1].weight.data.fill_(0.4)
    model.contact_axial_branch[-1].bias.data.fill_(0.5)
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )

    model.reset_contact_residual_output()
    model.reset()
    output = model(observations)
    model.reset()
    nominal = model.mlp(model.get_latent(observations))

    torch.testing.assert_close(output, nominal)
    assert torch.count_nonzero(model.contact_residual[-1].weight) == 0
    assert torch.count_nonzero(model.contact_axial_branch[-1].weight) == 0


def test_contact_residual_tilt_reset_preserves_planar_projection() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    observations = TensorDict({"actor": torch.zeros(2, 25)}, batch_size=[2])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    output = model.contact_residual[-1]
    output.weight.data.copy_(
        torch.arange(output.weight.numel()).reshape_as(output.weight)
    )
    output.bias.data.copy_(torch.arange(6))
    weight_before = output.weight.detach().clone()
    bias_before = output.bias.detach().clone()

    parameters = model.reset_contact_residual_tilt_output()

    assert parameters == (output.weight, output.bias)
    torch.testing.assert_close(output.weight[:3], weight_before[:3])
    torch.testing.assert_close(output.weight[5:], weight_before[5:])
    torch.testing.assert_close(output.bias[:3], bias_before[:3])
    torch.testing.assert_close(output.bias[5:], bias_before[5:])
    assert torch.count_nonzero(output.weight[3:5]) == 0
    assert torch.count_nonzero(output.bias[3:5]) == 0


def test_contact_residual_can_gate_from_observable_axial_force() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(1, 25)
    # Axial force is allowed to open the gate only during an observable planar
    # search command and outside the near-contact hold region.  This avoids
    # perturbing an otherwise aligned nominal descent.
    values[:, 2] = 0.10
    values[:, 15] = 3.0
    values[:, 19] = 0.20
    observations = TensorDict({"actor": values}, batch_size=[1])
    common = dict(
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    default_model = ContactGatedResidualRNNModel(
        observations, {"actor": ("actor",)}, "actor", 6, **common
    )
    axial_model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        contact_residual_include_axial_force_in_gate=True,
        **common,
    )
    axial_model.load_state_dict(default_model.state_dict())
    default_model.contact_residual[-1].bias.data.fill_(0.5)
    axial_model.contact_residual[-1].bias.data.fill_(0.5)
    for model in (default_model, axial_model):
        model.configure_contact_gate_normalization(
            torch.zeros(25), torch.ones(25), epsilon=1.0e-8
        )
        model.reset()

    default_output = default_model(observations)
    axial_output = axial_model(observations)
    default_model.reset()
    nominal = default_model.mlp(default_model.get_latent(observations))

    torch.testing.assert_close(default_output, nominal)
    assert torch.count_nonzero(axial_output - nominal) > 0
    axial_model.reset()
    scripted = torch.jit.script(axial_model.as_jit())
    torch.testing.assert_close(scripted(values), axial_output)


def test_axial_contact_residual_can_cancel_descent_and_request_lift() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(1, 25)
    values[:, 13] = 3.0
    observations = TensorDict({"actor": values}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_residual_action_scale=(1.0, 1.0, 2.0, 1.0, 1.0, 0.0),
    )
    output_layer = [
        layer for layer in model.mlp if isinstance(layer, torch.nn.Linear)
    ][-1]
    output_layer.weight.data.zero_()
    output_layer.bias.data.zero_()
    output_layer.bias.data[2] = -1.0
    model.contact_residual[-1].weight.data.zero_()
    model.contact_residual[-1].bias.data.zero_()
    model.contact_residual[-1].bias.data[2] = math.atanh(0.75)
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )

    model.reset()
    output = model(observations)
    assert output[0, 2].item() == pytest.approx(0.5)
    model.reset()
    scripted = torch.jit.script(model.as_jit())
    torch.testing.assert_close(scripted(values), output)


def test_dedicated_axial_branch_changes_only_z_and_exports() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(1, 25)
    values[:, 13] = 3.0
    observations = TensorDict({"actor": values}, batch_size=[1])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_axial_branch_enabled=True,
        contact_axial_branch_hidden_dim=8,
        contact_axial_branch_action_scale=2.0,
    )
    model.contact_axial_branch[-1].weight.data.zero_()
    model.contact_axial_branch[-1].bias.data.fill_(math.atanh(0.75))
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )

    model.reset()
    output = model(observations)
    model.reset()
    nominal = model.mlp(model.get_latent(observations))
    delta = output - nominal

    assert delta[0, 2].item() == pytest.approx(1.5)
    torch.testing.assert_close(delta[0, [0, 1, 3, 4, 5]], torch.zeros(5))
    assert model.contact_axial_branch_parameters()
    model.reset()
    scripted = torch.jit.script(model.as_jit())
    torch.testing.assert_close(scripted(values), output)


def test_contact_residual_holds_during_near_contact_planar_motion() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    values = torch.zeros(2, 25)
    values[:, 2] = torch.tensor([0.060, 0.070])
    values[:, 19] = 0.20
    observations = TensorDict({"actor": values}, batch_size=[2])
    model = ContactGatedResidualRNNModel(
        observations,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
    )
    model.contact_residual[-1].bias.data.fill_(0.5)
    model.configure_contact_gate_normalization(
        torch.zeros(25), torch.ones(25), epsilon=1.0e-8
    )
    model.reset()
    output = model(observations)
    model.reset()
    nominal = model.mlp(model.get_latent(observations))

    assert torch.count_nonzero(output[0] - nominal[0]) > 0
    torch.testing.assert_close(output[1], nominal[1])


def test_contact_residual_tracks_independent_recurrent_state() -> None:
    from tensordict import TensorDict

    from envs.rl.mjlab.model import ContactGatedResidualRNNModel

    initial = TensorDict({"actor": torch.zeros(4, 25)}, batch_size=[4])
    model = ContactGatedResidualRNNModel(
        initial,
        {"actor": ("actor",)},
        "actor",
        6,
        hidden_dims=(8, 4),
        rnn_hidden_dim=6,
        rnn_num_layers=1,
        contact_residual_hidden_dim=8,
    )
    assert model(initial).shape == (4, 6)
    hidden = model.get_hidden_state()
    assert isinstance(hidden, tuple)
    assert [value.shape for value in hidden] == [(1, 4, 14), (1, 4, 14)]

    trajectories = TensorDict(
        {"actor": torch.zeros(2, 4, 25)}, batch_size=[2, 4]
    )
    zeros = tuple(torch.zeros_like(value) for value in hidden)
    noncontiguous = tuple(
        torch.cat((value, value), dim=-1)[..., ::2] for value in zeros
    )
    assert not noncontiguous[0].is_contiguous()
    output = model(
        trajectories,
        masks=torch.ones(2, 4, dtype=torch.bool),
        hidden_state=noncontiguous,
    )
    assert output.shape == (2, 4, 6)
