"""Measure ViTacFormer's offline future-wrench teacher-forcing gap."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from benchmark.common import atomic_write_json, repo_path
from policy.ViTacFormer.vitacformer.dataset import ViTacFormerEpisodeDataset
from policy.ViTacFormer.vitacformer.inference import load_inference_engine


ACTION_NAMES = ("x", "y", "z", "roll", "pitch", "yaw")
HORIZON_BINS = (
    ("step_0", 0, 1),
    ("steps_1_4", 1, 5),
    ("steps_5_19", 5, 20),
    ("steps_20_49", 20, 50),
    ("steps_50_99", 50, 100),
)


class _Accumulator:
    def __init__(self, horizon: int, dimensions: int) -> None:
        self.absolute_error = torch.zeros(horizon, dimensions, dtype=torch.float64)
        self.count = torch.zeros(horizon, dimensions, dtype=torch.float64)

    def update(self, error: torch.Tensor, valid: torch.Tensor) -> None:
        weights = valid.unsqueeze(-1).expand_as(error)
        self.absolute_error += (error * weights).sum(dim=0).double().cpu()
        self.count += weights.sum(dim=0).double().cpu()

    def mean(self) -> torch.Tensor:
        return self.absolute_error / self.count.clamp_min(1.0)

    def scalar(self, dimensions: tuple[int, ...]) -> float:
        error = self.absolute_error[:, list(dimensions)].sum().item()
        count = self.count[:, list(dimensions)].sum().item()
        return error / count

    def by_dimension(self, dimensions: tuple[int, ...]) -> dict[str, float]:
        means = self.mean()
        result: dict[str, float] = {}
        for dimension in dimensions:
            error = self.absolute_error[:, dimension].sum().item()
            count = self.count[:, dimension].sum().item()
            result[ACTION_NAMES[dimension]] = error / count
        return result

    def by_horizon_bin(self, dimensions: tuple[int, ...]) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, start, stop in HORIZON_BINS:
            error = self.absolute_error[start:stop, list(dimensions)].sum().item()
            count = self.count[start:stop, list(dimensions)].sum().item()
            result[name] = error / count if count else math.nan
        return result


def _true_valid_masks(
    episode_ids: torch.Tensor,
    steps: torch.Tensor,
    lengths: dict[int, int],
    *,
    action_horizon: int,
    tactile_horizon: int,
    tactile_stride: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = torch.tensor(
        [lengths[int(value)] for value in episode_ids.tolist()],
        dtype=torch.long,
        device=device,
    )
    step = steps.to(device=device, dtype=torch.long)
    action_offsets = torch.arange(action_horizon, device=device)
    tactile_offsets = torch.arange(tactile_horizon, device=device) * tactile_stride
    return (
        step[:, None] + action_offsets[None, :] < length[:, None],
        step[:, None] + tactile_offsets[None, :] < length[:, None],
    )


def diagnose(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    engine, metadata = load_inference_engine(
        repo_path(args.checkpoint), device=device, precision="fp32"
    )
    model = engine.model.eval()
    if not model.config.use_force:
        raise ValueError("Teacher-forcing diagnostics require a force checkpoint")

    dataset = ViTacFormerEpisodeDataset(args.dataset, "train", augment=False)
    selected: ViTacFormerEpisodeDataset | Subset[dict[str, Any]] = dataset
    if args.max_samples is not None:
        selected = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(
        selected,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=1 if args.num_workers > 0 else None,
    )
    contract = dataset.contract
    effective = tuple(contract.effective_action_indices)
    lengths = {
        int(record["episode_id"]): int(record["converted_length"])
        for record in dataset.records
    }
    all_valid = {
        "teacher_forced": _Accumulator(contract.action_chunk_size, contract.action_dim),
        "predicted_wrench": _Accumulator(contract.action_chunk_size, contract.action_dim),
    }
    true_valid = {
        "teacher_forced": _Accumulator(contract.action_chunk_size, contract.action_dim),
        "predicted_wrench": _Accumulator(contract.action_chunk_size, contract.action_dim),
    }
    tactile_error = 0.0
    tactile_count = 0.0
    samples = 0

    with torch.inference_mode():
        for batch in loader:
            tensors = {
                key: batch[key].to(device, non_blocking=True)
                for key in ("images", "proprio", "tactile", "tactile_next", "action")
            }
            common = {
                "images": tensors["images"],
                "proprio": tensors["proprio"],
                "tactile": tensors["tactile"],
                "tactile_next": tensors["tactile_next"],
            }
            forced = model(**common, teacher_force_tactile=True)
            predicted = model(**common, teacher_force_tactile=False)
            action_valid, tactile_valid = _true_valid_masks(
                batch["episode_id"],
                batch["step"],
                lengths,
                action_horizon=contract.action_chunk_size,
                tactile_horizon=contract.tactile_future,
                tactile_stride=contract.tactile_future_stride,
                device=device,
            )
            source_valid = torch.ones_like(action_valid)
            for name, output in (
                ("teacher_forced", forced),
                ("predicted_wrench", predicted),
            ):
                error = (output["action_prediction"] - tensors["action"]).abs()
                all_valid[name].update(error, source_valid)
                true_valid[name].update(error, action_valid)
            tactile_absolute = (
                predicted["tactile_prediction"] - tensors["tactile_next"]
            ).abs()
            tactile_weights = tactile_valid.unsqueeze(-1).expand_as(tactile_absolute)
            tactile_error += (tactile_absolute * tactile_weights).sum().item()
            tactile_count += tactile_weights.sum().item()
            samples += int(tensors["action"].shape[0])

    def summarize(accumulator: _Accumulator) -> dict[str, Any]:
        return {
            "effective_action_l1": accumulator.scalar(effective),
            "by_dimension": accumulator.by_dimension(effective),
            "by_horizon_bin": accumulator.by_horizon_bin(effective),
        }

    source = {name: summarize(value) for name, value in all_valid.items()}
    actual = {name: summarize(value) for name, value in true_valid.items()}
    for group in (source, actual):
        forced_l1 = group["teacher_forced"]["effective_action_l1"]
        predicted_l1 = group["predicted_wrench"]["effective_action_l1"]
        group["gap"] = {
            "absolute": predicted_l1 - forced_l1,
            "relative_ratio": predicted_l1 / forced_l1,
            "relative_increase": predicted_l1 / forced_l1 - 1.0,
        }
    result = {
        "schema_version": 1,
        "checkpoint": str(repo_path(args.checkpoint)),
        "checkpoint_step": metadata["checkpoint_step"],
        "dataset": str(repo_path(args.dataset)),
        "samples": samples,
        "effective_action_dimensions": [ACTION_NAMES[index] for index in effective],
        "predicted_future_wrench_l1_true_valid": tactile_error / tactile_count,
        "source_padding_semantics": source,
        "actual_unpadded_semantics": actual,
    }
    output = repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(diagnose(_parse_args()), indent=2, sort_keys=True))
