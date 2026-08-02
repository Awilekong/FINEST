from __future__ import annotations

from envs.rl.analysis.intervention_validation import (
    validate_feature_smoke,
    validate_memory_smoke,
)


def test_memory_smoke_gate_requires_deterministic_negative_control() -> None:
    summary = {
        "diagnostics": [
            {"condition": "baseline"},
            {
                "condition": "reset:first_contact",
                "pretrigger_max_abs_action_delta": 0.0,
                "triggered_episodes": 4,
                "mean_trigger_action_l2_delta": 0.5,
            },
            {
                "condition": "selfswap:first_contact",
                "pretrigger_max_abs_action_delta": 0.0,
                "mean_trigger_action_l2_delta": 0.0,
            },
        ]
    }
    assert validate_memory_smoke(summary) == []
    summary["diagnostics"][2]["mean_trigger_action_l2_delta"] = 0.2
    assert "self-swap" in validate_memory_smoke(summary)[0]


def test_feature_smoke_gate_requires_inert_identity() -> None:
    summary = {
        "diagnostics": [
            {"condition": "baseline"},
            {
                "condition": "identity:first_contact",
                "pretrigger_max_abs_action_delta": 0.0,
                "mean_active_action_l2_delta": 0.0,
            },
            {
                "condition": "wrench_zero:first_contact",
                "pretrigger_max_abs_action_delta": 0.0,
                "mean_active_action_l2_delta": 0.5,
            },
        ]
    }
    assert validate_feature_smoke(summary) == []
    summary["diagnostics"][1]["mean_active_action_l2_delta"] = 0.1
    assert "identity active" in validate_feature_smoke(summary)[0]
