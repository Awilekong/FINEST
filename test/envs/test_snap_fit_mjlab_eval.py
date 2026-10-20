from __future__ import annotations

# ruff: noqa: E402

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("mjlab")

from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from envs.rl.mjlab import eval as mjlab_eval
from envs.rl.mjlab.eval import (
    SNAP_FIT_EPISODE_FLAG_KEYS,
    _checkpoint_provenance,
    _episode_summary,
    _failure_reason,
    _predict_policy_actions,
    _snap_fit_step_diagnostics,
    _update_snap_fit_episode_flags,
    _update_episode_success,
)


def _episode_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "return": 1.0,
        "length": 10,
        "success": False,
        "strict_success": False,
        "invalid_physics": False,
        "completed": True,
        "final_root_xy_m": 0.0,
        "final_root_z_m": 0.0,
        "final_tip_xy_m": 0.0,
        "final_tip_z_m": 0.0,
        "final_yaw_error_rad": 0.0,
        "max_peg_socket_penetration_m": 0.0,
        "max_wrist_force_n": 4.0,
        "snap_fit_seat_reached": True,
        "snap_fit_both_latched": True,
        "snap_fit_analytical_drop_detected": True,
        "snap_fit_measured_peak_reached": True,
        "snap_fit_measured_drop_detected": True,
        "snap_fit_retention_complete": True,
        "snap_fit_damaged": False,
        "snap_fit_released": False,
        "snap_fit_max_global_measured_peak_force_n": 5.0,
        "snap_fit_max_snap_loading_peak_force_n": 4.0,
    }
    row.update(overrides)
    return row


def test_checkpoint_provenance_uses_the_explicit_file_digest(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model_91.pt"
    payload = b"qualified snap-fit checkpoint"
    checkpoint.write_bytes(payload)

    assert _checkpoint_provenance(checkpoint) == {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_wrist_ablation_happens_after_normalization_without_mutating_critic() -> None:
    observations = TensorDict(
        {
            "actor": torch.arange(54, dtype=torch.float32).reshape(2, 27),
            "critic": torch.arange(166, dtype=torch.float32).reshape(2, 83),
        },
        batch_size=[2],
    )
    original = observations.clone()

    class Model:
        def __init__(self) -> None:
            self.reset_value: torch.Tensor | None = None
            self.observations: TensorDict | None = None

        def reset(self, value: torch.Tensor) -> None:
            self.reset_value = value.clone()

        def __call__(self, value: TensorDict) -> torch.Tensor:
            self.observations = value.clone()
            return torch.zeros(2, 6)

    class Normalizer:
        @staticmethod
        def normalize_observations(value: TensorDict) -> TensorDict:
            normalized = value.clone()
            normalized["actor"] += 10.0
            normalized["critic"] += 20.0
            return normalized

    model = Model()
    policy = SimpleNamespace(
        model=model,
        runner=SimpleNamespace(env=Normalizer()),
    )
    _predict_policy_actions(
        policy,
        observations,
        episode_start=torch.tensor([True, False]),
        zero_wrist_wrench=True,
    )

    assert model.observations is not None
    torch.testing.assert_close(
        model.observations["actor"][:, :15], original["actor"][:, :15] + 10.0
    )
    torch.testing.assert_close(
        model.observations["actor"][:, 15:21],
        torch.zeros(2, 6),
    )
    torch.testing.assert_close(
        model.observations["actor"][:, 21:], original["actor"][:, 21:] + 10.0
    )
    torch.testing.assert_close(model.observations["critic"], original["critic"] + 20.0)
    torch.testing.assert_close(observations["actor"], original["actor"])
    torch.testing.assert_close(observations["critic"], original["critic"])
    torch.testing.assert_close(model.reset_value, torch.tensor([True, False]))


def test_wrist_ablation_rejects_non_contract_actor_shape() -> None:
    observations = TensorDict(
        {
            "actor": torch.zeros(2, 26),
            "critic": torch.zeros(2, 83),
        },
        batch_size=[2],
    )
    model = SimpleNamespace(reset=lambda _: None)
    policy = SimpleNamespace(
        model=model,
        runner=SimpleNamespace(
            env=SimpleNamespace(normalize_observations=lambda value: value)
        ),
    )

    with pytest.raises(ValueError, match="batched 27D actor"):
        _predict_policy_actions(
            policy,
            observations,
            episode_start=torch.zeros(2, dtype=torch.bool),
            zero_wrist_wrench=True,
        )


def test_default_policy_path_remains_the_inference_adapter() -> None:
    expected = torch.ones(2, 6)
    calls: list[tuple[object, torch.Tensor]] = []

    class Policy:
        @staticmethod
        def predict_tensor(
            observations: object,
            *,
            episode_start: torch.Tensor,
        ) -> torch.Tensor:
            calls.append((observations, episode_start))
            return expected

    observations = object()
    starts = torch.tensor([False, True])
    actual = _predict_policy_actions(
        Policy(),
        observations,
        episode_start=starts,
        zero_wrist_wrench=False,
    )

    assert actual is expected
    assert calls == [(observations, starts)]


def test_snap_fit_success_must_remain_true_at_the_final_state() -> None:
    active = torch.tensor([True, True])
    for is_snap_fit, expected in (
        (False, torch.tensor([True, True])),
        (True, torch.tensor([False, True])),
    ):
        episode_success = torch.zeros(2, dtype=torch.bool)
        episode_strict_success = torch.zeros(2, dtype=torch.bool)
        _update_episode_success(
            episode_success,
            episode_strict_success,
            active=active,
            step_success=torch.ones(2, dtype=torch.bool),
            step_strict_success=torch.ones(2, dtype=torch.bool),
            is_snap_fit=is_snap_fit,
        )
        _update_episode_success(
            episode_success,
            episode_strict_success,
            active=active,
            step_success=torch.tensor([False, True]),
            step_strict_success=torch.tensor([False, True]),
            is_snap_fit=is_snap_fit,
        )

        torch.testing.assert_close(episode_success, expected)
        torch.testing.assert_close(episode_strict_success, expected)


def test_snap_fit_terminal_diagnostics_override_auto_reset_state() -> None:
    diagnostic_keys = {
        "snap_fit_left_latched",
        "snap_fit_right_latched",
        "snap_fit_seat_reached",
        "snap_fit_force_drop_detected",
        "snap_fit_measured_force_drop_detected",
        "snap_fit_retention_dwell_fraction",
        "snap_fit_damaged",
        "snap_fit_released",
        "snap_fit_snap_loading_peak_force_n",
        "snap_fit_measured_peak_force_n",
    }
    current = {key: torch.zeros(3) for key in diagnostic_keys}
    terminal = {key: torch.ones(1) for key in diagnostic_keys}
    terminal["snap_fit_damaged"] = torch.zeros(1)
    terminal["snap_fit_released"] = torch.zeros(1)
    terminal["snap_fit_snap_loading_peak_force_n"] = torch.tensor([6.25])
    terminal["snap_fit_measured_peak_force_n"] = torch.tensor([20.0])

    result = _snap_fit_step_diagnostics(
        current,
        force_peak_threshold_n=3.5,
        terminal_diagnostics=terminal,
        terminal_ids=torch.tensor([1]),
    )

    for key in SNAP_FIT_EPISODE_FLAG_KEYS:
        expected = torch.tensor([False, True, False])
        if key in {"damaged", "released"}:
            expected[:] = False
        torch.testing.assert_close(result[key], expected)
    torch.testing.assert_close(
        result["snap_loading_peak_force_n"],
        torch.tensor([0.0, 6.25, 0.0]),
    )
    torch.testing.assert_close(
        result["global_measured_peak_force_n"],
        torch.tensor([0.0, 20.0, 0.0]),
    )


def test_snap_fit_global_peak_cannot_set_measured_peak_flag() -> None:
    diagnostics = {
        key: torch.zeros(1)
        for key in (
            "snap_fit_left_latched",
            "snap_fit_right_latched",
            "snap_fit_seat_reached",
            "snap_fit_force_drop_detected",
            "snap_fit_measured_force_drop_detected",
            "snap_fit_retention_dwell_fraction",
            "snap_fit_damaged",
            "snap_fit_released",
            "snap_fit_snap_loading_peak_force_n",
            "snap_fit_measured_peak_force_n",
        )
    }
    diagnostics["snap_fit_snap_loading_peak_force_n"][:] = 2.0
    diagnostics["snap_fit_measured_peak_force_n"][:] = 100.0

    result = _snap_fit_step_diagnostics(
        diagnostics,
        force_peak_threshold_n=3.5,
        terminal_diagnostics=None,
        terminal_ids=None,
    )

    assert not bool(result["measured_peak_reached"].item())
    assert result["snap_loading_peak_force_n"].item() == pytest.approx(2.0)
    assert result["global_measured_peak_force_n"].item() == pytest.approx(100.0)


def test_snap_fit_episode_flags_keep_attempt_scoped_and_terminal_gates_current() -> (
    None
):
    episode = {
        key: torch.zeros(2, dtype=torch.bool) for key in SNAP_FIT_EPISODE_FLAG_KEYS
    }
    first = {key: torch.ones(2, dtype=torch.bool) for key in episode}
    _update_snap_fit_episode_flags(
        episode,
        first,
        active=torch.tensor([True, True]),
    )

    second = {key: torch.zeros(2, dtype=torch.bool) for key in episode}
    _update_snap_fit_episode_flags(
        episode,
        second,
        active=torch.tensor([True, False]),
    )

    assert episode["both_latched"].tolist() == [False, True]
    assert episode["analytical_drop_detected"].tolist() == [False, True]
    assert episode["measured_peak_reached"].tolist() == [False, True]
    assert episode["measured_drop_detected"].tolist() == [False, True]
    assert episode["retention_complete"].tolist() == [False, True]
    assert episode["seat_reached"].tolist() == [True, True]


def test_snap_fit_episode_summary_reports_force_qualification_counts() -> None:
    summary = _episode_summary(
        [
            _episode_row(
                strict_success=True,
                success=True,
                snap_fit_max_global_measured_peak_force_n=6.0,
                snap_fit_max_snap_loading_peak_force_n=5.0,
            ),
            _episode_row(
                snap_fit_seat_reached=False,
                snap_fit_both_latched=False,
                snap_fit_analytical_drop_detected=False,
                snap_fit_measured_peak_reached=False,
                snap_fit_measured_drop_detected=False,
                snap_fit_retention_complete=False,
                snap_fit_damaged=True,
                snap_fit_released=True,
                snap_fit_max_global_measured_peak_force_n=9.0,
                snap_fit_max_snap_loading_peak_force_n=2.0,
            ),
        ]
    )

    assert summary["snap_fit_seat_reached_episodes"] == 1
    assert summary["snap_fit_both_latched_rate"] == 0.5
    assert summary["snap_fit_analytical_drop_detected_rate"] == 0.5
    assert summary["snap_fit_measured_peak_reached_rate"] == 0.5
    assert summary["snap_fit_measured_drop_detected_rate"] == 0.5
    assert summary["snap_fit_retention_complete_rate"] == 0.5
    assert summary["snap_fit_damaged_episodes"] == 1
    assert summary["snap_fit_released_episodes"] == 1
    assert summary["snap_fit_max_global_measured_peak_force_n"] == 9.0
    assert summary["snap_fit_mean_global_measured_peak_force_n"] == 7.5
    assert summary["snap_fit_max_snap_loading_peak_force_n"] == 5.0
    assert summary["snap_fit_mean_snap_loading_peak_force_n"] == 3.5


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"snap_fit_damaged": True}, "snap_fit_damaged"),
        ({"snap_fit_released": True}, "snap_fit_released"),
        (
            {"snap_fit_both_latched": False},
            "snap_fit_not_both_latched_at_terminal",
        ),
        ({"snap_fit_seat_reached": False}, "snap_fit_seat_not_reached"),
        (
            {"snap_fit_analytical_drop_detected": False},
            "snap_fit_analytical_drop_missing",
        ),
        (
            {"snap_fit_measured_peak_reached": False},
            "snap_fit_measured_peak_missing",
        ),
        (
            {"snap_fit_measured_drop_detected": False},
            "snap_fit_measured_drop_missing",
        ),
        (
            {"snap_fit_retention_complete": False},
            "snap_fit_retention_incomplete",
        ),
        ({}, "snap_fit_other_failure"),
    ],
)
def test_snap_fit_failure_reasons_have_deterministic_precedence(
    overrides: dict[str, object],
    expected: str,
) -> None:
    diagnostics = _episode_row(**overrides)
    assert (
        _failure_reason(
            legacy_success=False,
            strict_success=False,
            final_root_xy_m=0.0,
            final_root_z_m=0.0,
            final_yaw_error_rad=0.0,
            phase_tolerance_rad=0.1,
            max_penetration_m=0.0,
            invalid_physics=False,
            snap_fit_diagnostics=diagnostics,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("enabled", "seed", "expected_seed"),
    [
        (False, None, mjlab_eval.EVAL_SEED),
        (True, 43, 43),
    ],
)
def test_cli_forwards_evaluation_options(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    seed: int | None,
    expected_seed: int,
) -> None:
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        mjlab_eval,
        "evaluate_from_config",
        lambda config: captured.append(config) or {},
    )
    argv = [
        "--run-dir",
        str(Path("run")),
        "--checkpoint",
        str(Path("model.pt")),
        "--output-dir",
        str(Path("eval")),
    ]
    if seed is not None:
        argv.extend(("--seed", str(seed)))
    if enabled:
        argv.append("--zero-wrist-wrench")

    mjlab_eval.main(argv)

    assert captured[0]["evaluation"]["zero_wrist_wrench"] is enabled
    assert captured[0]["evaluation"]["seed"] == expected_seed


@pytest.mark.parametrize(
    ("configured_seed", "expected_seed"),
    [(None, mjlab_eval.EVAL_SEED), (59, 59)],
)
def test_evaluate_from_config_forwards_runtime_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_seed: int | None,
    expected_seed: int,
) -> None:
    checkpoint = tmp_path / "model.pt"
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        mjlab_eval,
        "_resolve_checkpoint",
        lambda _run_dir, _value: checkpoint,
    )
    monkeypatch.setattr(mjlab_eval, "_load_training_params", lambda _run_dir: {})
    monkeypatch.setattr(mjlab_eval, "_checkpoint_step", lambda _path, _params: 1)
    monkeypatch.setattr(
        mjlab_eval,
        "evaluate_checkpoint",
        lambda **kwargs: captured.update(kwargs) or {"seed": kwargs["seed"]},
    )
    evaluation: dict[str, object] = {"episodes": 2}
    if configured_seed is not None:
        evaluation["seed"] = configured_seed

    summary = mjlab_eval.evaluate_from_config(
        {
            "run": {
                "dir": str(tmp_path),
                "checkpoint": str(checkpoint),
                "output_dir": str(tmp_path / "eval"),
            },
            "evaluation": evaluation,
        }
    )

    assert captured["seed"] == expected_seed
    assert summary["seed"] == expected_seed
