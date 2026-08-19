from pathlib import Path
import sys

import pytest
from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.pi05.config import Pi05TrainConfig  # noqa: E402
from policy.pi05.config import load_convert_config  # noqa: E402
from policy.pi05.config import load_train_config  # noqa: E402
from policy.pi05.contract import (  # noqa: E402
    PI05_LEROBOT_CONTRACT_V1,
    PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID,
    regular_insert_circle_2mm_metadata,
)


def test_pi05_smoke_config_freezes_model_contract() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_smoke.yaml")
    assert config.model.pi05 is True
    assert config.model.action_dim == 32
    assert config.model.action_horizon == 10
    assert config.model.max_token_len == 200
    assert config.model.discrete_state_input is True
    assert config.model.discrete_state_dim == 7


def test_pi05_conversion_uses_latest_raw_dataset() -> None:
    config = load_convert_config(ROOT / "policy/pi05/configs/process_data.yaml")

    assert config.source.dataset_dir.endswith(
        "pi05_regular_insert_circle_2mm_socket_reset"
    )
    assert config.output.dataset_dir.endswith(
        "lerobot/insertjoco/pi05_regular_insert_circle_2mm"
    )


def test_pi05_raw_v2_100ep_configs_use_isolated_dataset_identity() -> None:
    conversion = load_convert_config(
        ROOT / "policy/pi05/configs/process_data_raw_v2_100ep.yaml"
    )
    training = load_train_config(
        ROOT / "policy/pi05/configs/train_4gpu_raw_v2_100ep.yaml"
    )
    reference = load_train_config(ROOT / "policy/pi05/configs/train_4gpu.yaml")

    assert conversion.source.dataset_dir.endswith(
        "pi05_regular_insert_circle_2mm_raw_v2"
    )
    assert conversion.source.max_episodes is None
    assert conversion.dataset.repo_id == (
        PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID
    )
    assert conversion.output.dataset_dir.endswith(
        "lerobot/insertjoco/pi05_regular_insert_circle_2mm_raw_v2_100ep"
    )
    assert training.dataset.repo_id == conversion.dataset.repo_id
    assert training.experiment.config_name.endswith("raw_v2_100ep")
    assert training.experiment.name.endswith("raw_v2_100ep_30k")
    assert training.model == reference.model
    assert training.base_checkpoint == reference.base_checkpoint
    assert training.optimization == reference.optimization
    assert training.training == reference.training


def test_pi05_circle_contract_metadata_changes_only_repo_id() -> None:
    canonical = PI05_LEROBOT_CONTRACT_V1.to_metadata()
    subset = regular_insert_circle_2mm_metadata(
        PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID
    )

    assert subset["repo_id"] == (
        PI05_REGULAR_INSERT_CIRCLE_2MM_RAW_V2_100EP_REPO_ID
    )
    canonical.pop("repo_id")
    subset.pop("repo_id")
    assert subset == canonical


def test_pi05_eight_gpu_config_uses_official_30000_step_schedule() -> None:
    config = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")

    assert config.experiment.name == "eight_gpu_full_finetune_joint_state_ema_30k"
    assert config.model.discrete_state_input is True
    assert config.model.discrete_state_dim == 7
    assert config.optimization.global_batch_size == 256
    assert config.optimization.ema_decay == pytest.approx(0.999)
    assert config.optimization.ema_rank == 1
    assert config.optimization.global_batch_size // 8 == 32
    assert config.optimization.warmup_steps == 10_000
    assert config.optimization.peak_lr == pytest.approx(5e-5)
    assert config.optimization.decay_steps == 1_000_000
    assert config.optimization.decay_lr == pytest.approx(5e-5)
    assert config.training.num_train_steps == 30_000
    assert config.training.log_interval == 100
    assert config.training.save_interval == 1_000
    assert config.training.keep_period == 5_000
    assert config.training.max_to_keep == 3
    assert config.training.checkpoint_enabled is True
    assert config.training.wandb_enabled is True
    assert config.training.overwrite is False
    assert config.training.resume is False


def test_pi05_four_gpu_config_preserves_eight_gpu_training_behavior() -> None:
    four_gpu = load_train_config(ROOT / "policy/pi05/configs/train_4gpu.yaml")
    eight_gpu = load_train_config(ROOT / "policy/pi05/configs/train_8gpu.yaml")

    assert four_gpu.experiment.name == "four_gpu_full_finetune_joint_state_ema_30k"
    assert four_gpu.optimization == eight_gpu.optimization
    assert four_gpu.training == eight_gpu.training
    assert four_gpu.optimization.global_batch_size // 4 == 64


@pytest.mark.parametrize("ema_decay", [0.0, 1.0, -0.1, 1.1])
def test_pi05_train_config_rejects_invalid_ema_decay(ema_decay: float) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["optimization"]["ema_decay"] = ema_decay

    with pytest.raises(ValidationError, match="ema_decay"):
        Pi05TrainConfig.model_validate(payload)


def test_pi05_train_config_rejects_ema_rank_when_ema_is_disabled() -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["optimization"]["ema_rank"] = 1

    with pytest.raises(ValidationError, match="ema_rank"):
        Pi05TrainConfig.model_validate(payload)


@pytest.mark.parametrize(("enabled", "state_dim"), [(True, 7), (True, 13), (False, None)])
def test_pi05_train_config_accepts_discrete_state_contract(
    enabled: bool,
    state_dim: int | None,
) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["model"]["discrete_state_input"] = enabled
    payload["model"]["discrete_state_dim"] = state_dim

    config = Pi05TrainConfig.model_validate(payload)

    assert config.model.discrete_state_input is enabled
    assert config.model.discrete_state_dim == state_dim


@pytest.mark.parametrize(("enabled", "state_dim"), [(True, None), (False, 7)])
def test_pi05_train_config_rejects_inconsistent_discrete_state_contract(
    enabled: bool,
    state_dim: int | None,
) -> None:
    payload = load_train_config(
        ROOT / "policy/pi05/configs/train_smoke.yaml"
    ).model_dump()
    payload["model"]["discrete_state_input"] = enabled
    payload["model"]["discrete_state_dim"] = state_dim

    with pytest.raises(ValidationError, match="discrete_state"):
        Pi05TrainConfig.model_validate(payload)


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
