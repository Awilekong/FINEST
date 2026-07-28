from pathlib import Path
import sys

import pytest
from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.pi05.config import Pi05TrainConfig  # noqa: E402
from policy.pi05.config import load_convert_config  # noqa: E402
from policy.pi05.config import load_train_config  # noqa: E402


def test_pi05_smoke_config_freezes_model_contract() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")
    assert config.model.pi05 is True
    assert config.model.action_dim == 32
    assert config.model.action_horizon == 10
    assert config.model.max_token_len == 200
    assert config.model.discrete_state_input is True


def test_pi05_conversion_uses_latest_raw_dataset() -> None:
    config = load_convert_config(ROOT / "policy/pi05/configs/process_data.yaml")

    assert config.source.dataset_dir.endswith("pi05_regular_insert_circle_2mm_raw_v2")
    assert config.output.dataset_dir.endswith(
        "lerobot/insertjoco/pi05_regular_insert_circle_2mm"
    )


def test_pi05_eight_gpu_config_uses_scaled_3000_step_schedule() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")
    schedule_scale = 3_000 / 30_000

    assert config.experiment.name == "eight_gpu_full_finetune_no_state"
    assert config.model.discrete_state_input is False
    assert config.optimization.global_batch_size == 256
    assert config.optimization.global_batch_size // 8 == 32
    assert config.optimization.warmup_steps == round(10_000 * schedule_scale)
    assert config.optimization.peak_lr == pytest.approx(5e-5)
    assert config.optimization.decay_steps == round(1_000_000 * schedule_scale)
    assert config.optimization.decay_lr == pytest.approx(5e-5)
    assert config.training.num_train_steps == 3_000
    assert config.training.log_interval == 10
    assert config.training.save_interval == 500
    assert config.training.keep_period == 1_000
    assert config.training.max_to_keep == 3
    assert config.training.checkpoint_enabled is True
    assert config.training.wandb_enabled is True
    assert config.training.overwrite is False
    assert config.training.resume is False


@pytest.mark.parametrize("enabled", [True, False])
def test_pi05_train_config_accepts_discrete_state_switch(enabled: bool) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["model"]["discrete_state_input"] = enabled

    config = Pi05TrainConfig.model_validate(payload)

    assert config.model.discrete_state_input is enabled


def test_pi05_base_checkpoint_comes_from_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "PI05_BASE_CHECKPOINT_DIR",
        "/tmp/this_environment_value_must_not_override_yaml",
    )

    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")

    assert config.base_checkpoint.directory == (
        "/home/YongweiZhang/models/openpi/pi05_base_pytorch"
    )


def test_pi05_base_checkpoint_rejects_home_relative_path() -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["base_checkpoint"]["directory"] = (
        "~/models/openpi/pi05_base_pytorch"
    )

    with pytest.raises(ValidationError, match="must be the absolute path"):
        Pi05TrainConfig.model_validate(payload)


def test_pi05_config_rejects_resume_without_checkpoints() -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["training"]["resume"] = True
    payload["training"]["overwrite"] = False
    payload["training"]["checkpoint_enabled"] = False

    with pytest.raises(ValidationError, match="resume requires"):
        Pi05TrainConfig.model_validate(payload)
