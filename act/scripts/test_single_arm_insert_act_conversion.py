from __future__ import annotations

import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from convert_single_arm_insert_act import (  # noqa: E402
    SELECTION_RATIO,
    _resolve_config,
    _validate_act_config,
)


def test_user_config_has_three_fields_and_conversion_is_full() -> None:
    config_path = REPO_ROOT / "act/configs/convert_single_arm_insert_act.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        public_config = yaml.safe_load(stream)

    assert public_config == {
        "source": {
            "dataset_dir": (
                "act/datasets/raw/single_arm_insert_rl_expert_4mm_seed0_4499712"
            )
        },
        "split": {"train_ratio": 1.0},
        "output": {"root_dir": "act/datasets/processed/single_arm_insert_act"},
    }
    resolved = _resolve_config(public_config)
    _validate_act_config(resolved)
    assert "selection" not in resolved
    assert SELECTION_RATIO == 1.0
    assert resolved["source"]["cameras"] == ["front", "wrist"]
    assert resolved["images"]["output_height"] == 640
    assert resolved["images"]["output_width"] == 640
    assert resolved["fields"]["action"]["source"] == "data/action_applied_ema_6d"


if __name__ == "__main__":
    test_user_config_has_three_fields_and_conversion_is_full()
    print("PASS test_user_config_has_three_fields_and_conversion_is_full")
