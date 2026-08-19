from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("safetensors.torch")
pytest.importorskip("openpi")

from policy.pi05.prepare_base import _convert_with_mapping_validation  # noqa: E402
from policy.pi05.train import _weight_bearing_model_config  # noqa: E402


class _TiedModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.loaded = torch.nn.Parameter(torch.zeros(2))
        self.alias = self.loaded


class _UntiedModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.loaded = torch.nn.Parameter(torch.zeros(2))
        self.missing = torch.nn.Parameter(torch.zeros(2))


class _KnownUnusedHeadModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.loaded = torch.nn.Parameter(torch.zeros(2))
        self.paligemma_with_expert = torch.nn.Module()
        self.paligemma_with_expert.gemma_expert = torch.nn.Module()
        self.paligemma_with_expert.gemma_expert.lm_head = torch.nn.Linear(
            2,
            2,
            bias=False,
        )


def _fake_converter(model_class: type[torch.nn.Module]) -> SimpleNamespace:
    converter = SimpleNamespace(
        openpi=SimpleNamespace(
            models_pytorch=SimpleNamespace(
                pi0_pytorch=SimpleNamespace(PI0Pytorch=model_class)
            )
        ),
    )

    def convert(*_args) -> None:
        model = model_class()
        converter.converted_model = model
        model.load_state_dict({"loaded": torch.ones(2)}, strict=False)

    converter.convert_pi0_checkpoint = convert
    return converter


def test_converter_allows_only_shared_weight_aliases(tmp_path: Path) -> None:
    report = _convert_with_mapping_validation(
        _fake_converter(_TiedModel),
        tmp_path / "source",
        "bfloat16",
        tmp_path / "output",
        object(),
    )

    assert report == {
        "shared_weight_aliases": ["alias"],
        "zero_initialized_unused": [],
        "unexpected_keys": [],
    }


def test_converter_rejects_untied_missing_parameter(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="untied_missing=.*missing"):
        _convert_with_mapping_validation(
            _fake_converter(_UntiedModel),
            tmp_path / "source",
            "bfloat16",
            tmp_path / "output",
            object(),
        )


def test_converter_zeroes_known_unused_expert_head(tmp_path: Path) -> None:
    converter = _fake_converter(_KnownUnusedHeadModel)
    report = _convert_with_mapping_validation(
        converter,
        tmp_path / "source",
        "bfloat16",
        tmp_path / "output",
        object(),
    )

    assert report["zero_initialized_unused"] == [
        "paligemma_with_expert.gemma_expert.lm_head.weight"
    ]
    assert not torch.count_nonzero(
        converter.converted_model.paligemma_with_expert.gemma_expert.lm_head.weight
    )


def test_base_weight_contract_ignores_state_preprocessing_switch() -> None:
    base_model = {
        "pi05": True,
        "action_dim": 32,
        "action_horizon": 10,
        "max_token_len": 200,
        "discrete_state_input": True,
        "discrete_state_dim": 13,
    }
    joint_state_model = {**base_model, "discrete_state_dim": 7}
    no_state_model = {
        **base_model,
        "discrete_state_input": False,
        "discrete_state_dim": None,
    }

    assert _weight_bearing_model_config(base_model) == (
        _weight_bearing_model_config(joint_state_model)
    )
    assert _weight_bearing_model_config(base_model) == (
        _weight_bearing_model_config(no_state_model)
    )
