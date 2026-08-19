from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import safetensors.torch
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("openpi")

from policy.FTP.ftp1_config import build_train_config  # noqa: E402
from policy.FTP.inference import _validate_checkpoint_contract  # noqa: E402
from policy.FTP.train_ftp1 import create_ema_model  # noqa: E402
from policy.FTP.train_ftp1 import update_ema_model  # noqa: E402
from policy.FTP.train_utils import load_ftp1_hpt_checkpoint  # noqa: E402
from policy.FTP.train_utils import _load_ftp1_model_weights  # noqa: E402
from policy.FTP.train_utils import save_ftp1_hpt_checkpoint  # noqa: E402


class _MixedPrecisionModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bfloat16_weight = torch.nn.Parameter(
            torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        )
        self.float32_weight = torch.nn.Parameter(
            torch.tensor([3.0], dtype=torch.float32)
        )
        self.register_buffer("running_value", torch.tensor([4.0]))


class _FakeTactileEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizers = torch.nn.ModuleDict(
            {"sensor": torch.nn.Linear(1, 1, bias=False)}
        )

    def save_tokenizers(self, directory: Path) -> None:
        safetensors.torch.save_file(
            self.tokenizers["sensor"].state_dict(),
            directory / "sensor.safetensors",
        )

    def load_tokenizers(self, directory: Path, *, strict: bool) -> tuple[int, int]:
        path = directory / "sensor.safetensors"
        if not path.is_file():
            if strict:
                raise FileNotFoundError(path)
            return 0, 1
        self.tokenizers["sensor"].load_state_dict(
            safetensors.torch.load_file(path),
            strict=True,
        )
        return 1, 0


class _TinyFtpModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = torch.nn.Linear(2, 2, bias=False)
        self.hpt_tactile_encoder = _FakeTactileEncoder()


class _TiedWeightsModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(3, 2)
        self.lm_head = torch.nn.Linear(2, 3, bias=False)
        self.lm_head.weight = self.embed_tokens.weight


def _checkpoint_config(
    *,
    ema_decay: float | None,
) -> object:
    return dataclasses.replace(
        build_train_config(
            world_size=1,
            num_workers=0,
            val_num_workers=0,
        ),
        ema_decay=ema_decay,
        ema_rank=0,
        save_interval=1,
        num_train_steps=1,
        keep_period=None,
        keep_recent=1,
        wandb_enabled=False,
    )


def _fill_model(model: _TinyFtpModel, *, stem: float, tokenizer: float) -> None:
    with torch.no_grad():
        model.stem.weight.fill_(stem)
        model.hpt_tactile_encoder.tokenizers["sensor"].weight.fill_(tokenizer)


def _write_tactile_contract(checkpoint: Path) -> None:
    payload = {
        "InsertJocoCircle2mm": {
            "right_tactile_grippertorque": {
                "shape": [1, 1, 6],
                "function_areas": [15],
                "sensor": "FrankaTorque",
                "type": "state",
            }
        }
    }
    (checkpoint / "tactile_input_config_file.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_owner_ema_is_fp32_and_updates_parameters_and_buffers() -> None:
    model = _MixedPrecisionModel()
    ema_model = create_ema_model(model, ema_decay=0.75, is_owner=True)

    assert ema_model is not None
    assert all(parameter.dtype == torch.float32 for parameter in ema_model.parameters())
    assert all(not parameter.requires_grad for parameter in ema_model.parameters())
    initial = [parameter.detach().clone() for parameter in ema_model.parameters()]

    with torch.no_grad():
        model.bfloat16_weight.add_(2.0)
        model.float32_weight.add_(4.0)
        model.running_value.fill_(9.0)
    update_ema_model(ema_model, model, ema_decay=0.75)

    expected = [
        initial[0] * 0.75 + model.bfloat16_weight.float() * 0.25,
        initial[1] * 0.75 + model.float32_weight * 0.25,
    ]
    for actual, target in zip(ema_model.parameters(), expected, strict=True):
        torch.testing.assert_close(actual, target)
    torch.testing.assert_close(ema_model.running_value, model.running_value)


def test_non_owner_or_disabled_ema_does_not_allocate_shadow() -> None:
    model = _MixedPrecisionModel()

    assert create_ema_model(model, ema_decay=0.99, is_owner=False) is None
    assert create_ema_model(model, ema_decay=None, is_owner=True) is None


def test_safetensors_shared_weight_alias_is_not_reported_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _TiedWeightsModel()
    with torch.no_grad():
        source.embed_tokens.weight.fill_(7.0)
    safetensors.torch.save_model(source, tmp_path / "model.safetensors")
    restored = _TiedWeightsModel()
    with torch.no_grad():
        restored.embed_tokens.weight.zero_()

    with caplog.at_level("WARNING"):
        _load_ftp1_model_weights(restored, tmp_path, device="cpu")

    torch.testing.assert_close(
        restored.embed_tokens.weight,
        source.embed_tokens.weight,
    )
    assert "missing" not in caplog.text.lower()


def test_openpi_train_config_preserves_ema_contract() -> None:
    config = build_train_config(
        world_size=4,
        num_workers=0,
        val_num_workers=0,
    )

    assert config.ema_decay == 0.99
    assert config.ema_rank == 1
    assert config.norm_sample_ratio == 1.0
    assert config.norm_batch_size == 64
    assert config.norm_num_workers == 0


def test_ema_checkpoint_separates_inference_resume_and_tokenizer_weights(
    tmp_path: Path,
) -> None:
    online_model = _TinyFtpModel()
    ema_model = copy.deepcopy(online_model).float().requires_grad_(False)
    _fill_model(online_model, stem=1.0, tokenizer=2.0)
    _fill_model(ema_model, stem=7.0, tokenizer=8.0)
    expected_online = copy.deepcopy(online_model.state_dict())
    expected_ema = copy.deepcopy(ema_model.state_dict())
    optimizer = torch.optim.AdamW(online_model.parameters())
    config = _checkpoint_config(ema_decay=0.99)

    save_ftp1_hpt_checkpoint(
        online_model,
        optimizer,
        1,
        config,
        True,
        SimpleNamespace(repo_id=None),
        checkpoint_dir=tmp_path,
        ema_model=ema_model,
    )

    checkpoint = tmp_path / "1"
    assert (checkpoint / "model.safetensors").is_file()
    assert (checkpoint / "train_model.safetensors").is_file()
    assert (checkpoint / "hpt_tokenizer/sensor.safetensors").is_file()
    assert (checkpoint / "train_hpt_tokenizer/sensor.safetensors").is_file()
    metadata = torch.load(
        checkpoint / "metadata.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert metadata["ema"] == {
        "decay": 0.99,
        "dtype": "float32",
        "owner_rank": 0,
        "inference_weights": "model.safetensors",
        "training_weights": "train_model.safetensors",
        "inference_tokenizers": "hpt_tokenizer",
        "training_tokenizers": "train_hpt_tokenizer",
    }

    _fill_model(online_model, stem=0.0, tokenizer=0.0)
    _fill_model(ema_model, stem=0.0, tokenizer=0.0)
    restored_step = load_ftp1_hpt_checkpoint(
        online_model,
        optimizer,
        tmp_path,
        torch.device("cpu"),
        global_step=1,
        config=config,
        batches_per_epoch=275,
        ema_model=ema_model,
    )

    assert restored_step == 1
    for key, value in online_model.state_dict().items():
        torch.testing.assert_close(value, expected_online[key])
    for key, value in ema_model.state_dict().items():
        torch.testing.assert_close(value, expected_ema[key])

    _write_tactile_contract(checkpoint)
    assert _validate_checkpoint_contract(checkpoint)[2] == 1
    valid_ema_metadata = metadata["ema"]
    metadata["ema"] = []
    torch.save(metadata, checkpoint / "metadata.pt")
    with pytest.raises(ValueError, match="EMA metadata must be a mapping"):
        _validate_checkpoint_contract(checkpoint)
    metadata["ema"] = valid_ema_metadata
    torch.save(metadata, checkpoint / "metadata.pt")
    (checkpoint / "train_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="train_model.safetensors"):
        _validate_checkpoint_contract(checkpoint)


def test_legacy_checkpoint_initializes_ema_from_online_weights(tmp_path: Path) -> None:
    source_model = _TinyFtpModel()
    _fill_model(source_model, stem=3.0, tokenizer=4.0)
    expected = copy.deepcopy(source_model.state_dict())
    source_optimizer = torch.optim.AdamW(source_model.parameters())
    legacy_config = _checkpoint_config(ema_decay=None)
    save_ftp1_hpt_checkpoint(
        source_model,
        source_optimizer,
        1,
        legacy_config,
        True,
        SimpleNamespace(repo_id=None),
        checkpoint_dir=tmp_path,
    )

    online_model = _TinyFtpModel()
    ema_model = copy.deepcopy(online_model).float().requires_grad_(False)
    optimizer = torch.optim.AdamW(online_model.parameters())
    ema_config = _checkpoint_config(ema_decay=0.99)
    assert (
        load_ftp1_hpt_checkpoint(
            online_model,
            optimizer,
            tmp_path,
            torch.device("cpu"),
            global_step=1,
            config=ema_config,
            batches_per_epoch=275,
            ema_model=ema_model,
        )
        == 1
    )

    for key, value in online_model.state_dict().items():
        torch.testing.assert_close(value, expected[key])
    for key, value in ema_model.state_dict().items():
        torch.testing.assert_close(value, expected[key].float())
