"""Prepare and strictly verify the PyTorch π0.5 base checkpoint."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import safetensors.torch
import torch

from benchmark.common import atomic_write_json

from .config import load_train_config
from .openpi_runtime import vendored_openpi_revision
from .openpi_runtime import vendored_openpi_root
from .openpi_runtime import verify_openpi_import


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/train_smoke.yaml"
_BASE_CHECKPOINT_URI = "gs://openpi-assets/checkpoints/pi05_base"
_KNOWN_UNUSED_PARAMETERS = {
    "paligemma_with_expert.gemma_expert.lm_head.weight",
}


def _install_transformers_patch(openpi_root: Path) -> list[str]:
    import transformers

    source = openpi_root / "src/openpi/models_pytorch/transformers_replace"
    destination = Path(transformers.__file__).resolve().parent
    if not source.is_dir():
        raise FileNotFoundError(f"OpenPI transformers patch not found: {source}")
    copied = []
    for source_file in source.rglob("*.py"):
        relative = source_file.relative_to(source)
        destination_file = destination / relative
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        if (
            not destination_file.exists()
            or source_file.read_bytes() != destination_file.read_bytes()
        ):
            shutil.copy2(source_file, destination_file)
        if source_file.read_bytes() != destination_file.read_bytes():
            raise RuntimeError(f"Failed to install transformers patch: {relative}")
        copied.append(str(relative))
    return sorted(copied)


def _strict_load(output: Path, model_config) -> int:
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    model = PI0Pytorch(model_config)
    safetensors.torch.load_model(
        model,
        output / "model.safetensors",
        strict=True,
        device="cpu",
    )
    return sum(parameter.numel() for parameter in model.parameters())


def _convert_with_mapping_validation(
    converter,
    source: Path,
    precision: str,
    staging: Path,
    model_config,
) -> dict[str, list[str]]:
    """Reject source parameters that the upstream non-strict converter drops."""

    model_class = converter.openpi.models_pytorch.pi0_pytorch.PI0Pytorch
    original_load_state_dict = model_class.load_state_dict
    report: dict[str, list[str]] = {}

    def validated_load_state_dict(
        model: torch.nn.Module,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        incompatible = original_load_state_dict(
            model,
            state_dict,
            strict=strict,
            assign=assign,
        )
        if strict:
            return incompatible

        model_state = model.state_dict()
        loaded_storage = {
            (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tuple(tensor.shape),
            )
            for key, tensor in model_state.items()
            if key in state_dict
        }
        shared_aliases = [
            key
            for key in incompatible.missing_keys
            if (
                model_state[key].untyped_storage().data_ptr(),
                model_state[key].storage_offset(),
                tuple(model_state[key].shape),
            )
            in loaded_storage
        ]
        zero_initialized_unused = sorted(
            set(incompatible.missing_keys) & _KNOWN_UNUSED_PARAMETERS
        )
        with torch.no_grad():
            for key in zero_initialized_unused:
                model_state[key].zero_()
        untied_missing = sorted(
            set(incompatible.missing_keys)
            - set(shared_aliases)
            - set(zero_initialized_unused)
        )
        if incompatible.unexpected_keys or untied_missing:
            raise RuntimeError(
                "Incomplete JAX→PyTorch parameter mapping: "
                f"untied_missing={untied_missing}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        report.update(
            {
                "shared_weight_aliases": sorted(shared_aliases),
                "zero_initialized_unused": zero_initialized_unused,
                "unexpected_keys": [],
            }
        )
        return incompatible

    model_class.load_state_dict = validated_load_state_dict
    try:
        converter.convert_pi0_checkpoint(
            str(source),
            precision,
            str(staging),
            model_config,
        )
    finally:
        model_class.load_state_dict = original_load_state_dict
    if not report:
        raise RuntimeError("Upstream π0.5 converter did not load a parameter mapping")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_train_config(args.config)
    openpi_root = vendored_openpi_root()
    sys.path.insert(0, str(openpi_root))
    verify_openpi_import()
    patched_files = _install_transformers_patch(openpi_root)

    from openpi.models import pi0_config
    from openpi.shared.download import maybe_download

    model_config = pi0_config.Pi0Config(
        pi05=config.model.pi05,
        action_dim=config.model.action_dim,
        action_horizon=config.model.action_horizon,
        max_token_len=config.model.max_token_len,
        discrete_state_input=config.model.discrete_state_input,
    )
    output = Path(config.base_checkpoint.directory).expanduser().resolve()
    model_path = output / "model.safetensors"
    metadata_path = output / "insertjoco_conversion_meta.json"
    mapping_report = {
        "shared_weight_aliases": [],
        "zero_initialized_unused": [],
        "unexpected_keys": [],
    }
    if model_path.is_file() and metadata_path.is_file() and not args.overwrite:
        existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        mapping_report = existing_metadata.get(
            "parameter_mapping",
            mapping_report,
        )
    if not model_path.is_file() or args.overwrite:
        source = maybe_download(_BASE_CHECKPOINT_URI)
        converter = importlib.import_module(
            "examples.convert_jax_model_to_pytorch"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=".pi05_base_pytorch-",
                dir=output.parent,
            )
        )
        try:
            mapping_report = _convert_with_mapping_validation(
                converter,
                source,
                config.optimization.precision,
                staging,
                model_config,
            )
            if not (staging / "model.safetensors").is_file():
                raise RuntimeError("π0.5 conversion did not produce model.safetensors")
            if output.exists():
                shutil.rmtree(output)
            os.replace(staging, output)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise

    parameter_count = _strict_load(output, model_config)
    atomic_write_json(
        output / "insertjoco_conversion_meta.json",
        {
            "source": _BASE_CHECKPOINT_URI,
            "openpi_commit": vendored_openpi_revision(),
            "model": config.model.model_dump(),
            "precision": config.optimization.precision,
            "parameter_count": parameter_count,
            "parameter_mapping": mapping_report,
            "transformers_patch_files": patched_files,
            "strict_load": True,
        },
    )
    print(
        "PyTorch pi05_base is ready: "
        f"{model_path} ({parameter_count:,} parameters)"
    )


if __name__ == "__main__":
    main()
