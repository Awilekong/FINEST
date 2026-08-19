from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
pytest.importorskip("openpi")

from policy.pi05.openpi_runtime import vendored_openpi_root  # noqa: E402
from policy.pi05.train import _load_upstream_trainer  # noqa: E402


trainer = _load_upstream_trainer(vendored_openpi_root())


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


def test_owner_ema_is_fp32_and_uses_the_expected_update() -> None:
    model = _MixedPrecisionModel()
    ema_model = trainer.create_ema_model(
        model,
        ema_decay=0.75,
        is_owner=True,
    )

    assert ema_model is not None
    assert all(parameter.dtype == torch.float32 for parameter in ema_model.parameters())
    assert all(not parameter.requires_grad for parameter in ema_model.parameters())
    initial = [parameter.detach().clone() for parameter in ema_model.parameters()]

    with torch.no_grad():
        model.bfloat16_weight.add_(2.0)
        model.float32_weight.add_(4.0)
        model.running_value.fill_(9.0)
    trainer.update_ema_model(ema_model, model, ema_decay=0.75)

    expected = [
        initial[0] * 0.75 + model.bfloat16_weight.float() * 0.25,
        initial[1] * 0.75 + model.float32_weight * 0.25,
    ]
    for actual, target in zip(ema_model.parameters(), expected, strict=True):
        torch.testing.assert_close(actual, target)
    torch.testing.assert_close(ema_model.running_value, model.running_value)


def test_non_owner_or_disabled_ema_does_not_allocate_a_shadow() -> None:
    model = _MixedPrecisionModel()

    assert trainer.create_ema_model(model, ema_decay=0.999, is_owner=False) is None
    assert trainer.create_ema_model(model, ema_decay=None, is_owner=True) is None


def test_setup_ddp_binds_the_local_cuda_device_before_nccl_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        lambda device: events.append(("set_device", device)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def init_process_group(*, backend, init_method, **kwargs) -> None:
        events.append(
            (
                "init_process_group",
                backend,
                init_method,
                kwargs.get("device_id"),
            )
        )

    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        init_process_group,
    )

    use_ddp, local_rank, device = trainer.setup_ddp()

    assert use_ddp is True
    assert local_rank == 2
    assert device == torch.device("cuda:2")
    assert events == [
        ("set_device", torch.device("cuda:2")),
        ("init_process_group", "nccl", "env://", torch.device("cuda:2")),
    ]
