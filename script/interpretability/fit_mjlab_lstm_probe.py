"""Fit leakage-safe linear probes to an InsertJoco recurrent-state trace."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from envs.rl.analysis.recurrent_probe import (
    bootstrap_metric_interval,
    classification_metrics,
    feature_matrix,
    load_recurrent_probe_trace,
    regression_metrics,
    select_balanced_threshold,
    split_episodes,
    standardization,
    standardize,
    validate_target_kinds,
)

DEFAULT_FEATURE_SETS = (
    "current_observation",
    "hidden_layer_0",
    "hidden_layer_1",
    "hidden_all",
    "observation_hidden_all",
    "cell_all",
)
DEFAULT_ALPHAS = (1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0)


def _ridge_path_predictions(
    *,
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    alphas: Sequence[float],
    device: str,
) -> dict[float, np.ndarray]:
    target_device = torch.device(device)
    x_train = torch.as_tensor(train_x, device=target_device, dtype=torch.float32)
    y_train = torch.as_tensor(train_y, device=target_device, dtype=torch.float32)
    x_eval = torch.as_tensor(eval_x, device=target_device, dtype=torch.float32)
    normalizer = float(max(1, len(train_x)))
    gram = x_train.transpose(0, 1) @ x_train / normalizer
    cross = x_train.transpose(0, 1) @ y_train / normalizer
    identity = torch.eye(gram.shape[0], device=target_device, dtype=torch.float32)
    predictions: dict[float, np.ndarray] = {}
    for alpha in alphas:
        weight = torch.linalg.solve(gram + float(alpha) * identity, cross)
        predictions[float(alpha)] = (x_eval @ weight).detach().cpu().numpy()
    del x_train, y_train, x_eval, gram, cross, identity
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions


def _stable_seed(*values: str, base: int) -> int:
    digest = hashlib.sha256("\0".join(values).encode("utf-8")).digest()
    return (base + int.from_bytes(digest[:4], "little")) % (2**32)


def _select_targets(trace, requested: str | None) -> list[str]:
    if requested:
        names = [value.strip() for value in requested.split(",") if value.strip()]
    else:
        names = list(trace.metadata.get("default_probe_targets", trace.target_names))
    unknown = sorted(set(names) - set(trace.target_names))
    if unknown:
        raise ValueError(f"unknown probe targets: {unknown}")
    return names


def _select_features(trace, requested: str) -> list[str]:
    names = [value.strip() for value in requested.split(",") if value.strip()]
    if trace.cell is None:
        names = [name for name in names if "cell" not in name]
    for name in names:
        feature_matrix(trace, name)
    return names


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "target",
        "kind",
        "feature_set",
        "feature_dim",
        "alpha",
        "validation_score",
        "primary_metric",
        "primary_value",
        "ci_low",
        "ci_high",
        "r2",
        "mae",
        "rmse",
        "auroc",
        "auprc",
        "balanced_accuracy",
        "positive_rate",
        "threshold",
        "test_samples",
        "test_episodes",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def _plot_results(output_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected_features = (
        "current_observation",
        "hidden_all",
        "observation_hidden_all",
    )
    colors = ("#667085", "#0F6B78", "#F97316")
    paths: list[str] = []
    for kind, metric, filename, ylabel in (
        ("regression", "r2", "probe_regression_r2.png", "Held-out episode R²"),
        ("binary", "auroc", "probe_classification_auroc.png", "Held-out episode AUROC"),
    ):
        targets = sorted({row["target"] for row in rows if row["kind"] == kind})
        if not targets:
            continue
        figure, axis = plt.subplots(figsize=(max(9.0, len(targets) * 1.25), 5.2))
        positions = np.arange(len(targets), dtype=np.float64)
        width = 0.24
        for offset, (feature, color) in enumerate(zip(selected_features, colors)):
            values = []
            for target in targets:
                match = next(
                    (
                        row
                        for row in rows
                        if row["target"] == target and row["feature_set"] == feature
                    ),
                    None,
                )
                values.append(np.nan if match is None else float(match.get(metric, np.nan)))
            axis.bar(
                positions + (offset - 1) * width,
                values,
                width=width,
                label=feature.replace("_", " "),
                color=color,
            )
        axis.axhline(0.5 if kind == "binary" else 0.0, color="#98A2B3", lw=1)
        axis.set_xticks(positions, [value.replace("_", "\n") for value in targets])
        axis.set_ylabel(ylabel)
        axis.set_title("InsertJoco recurrent-state linear probes")
        axis.grid(axis="y", alpha=0.22)
        axis.legend(frameon=False, ncols=3, loc="upper center")
        figure.tight_layout()
        path = output_dir / filename
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(str(path))
    return paths


def fit_probes(
    *,
    trace_path: Path,
    output_dir: Path,
    targets: str | None,
    feature_sets: str,
    alphas: Sequence[float],
    split_seed: int,
    bootstrap_samples: int,
    device: str,
) -> dict[str, Any]:
    trace = load_recurrent_probe_trace(trace_path)
    target_names = _select_targets(trace, targets)
    target_kinds = dict(trace.metadata["target_kinds"])
    validate_target_kinds(target_names, target_kinds)
    selected_features = _select_features(trace, feature_sets)
    split = split_episodes(trace.episode_ids, seed=split_seed)
    train_mask, validation_mask, test_mask = split.masks(trace.episode_ids)
    target_indices = [trace.target_names.index(name) for name in target_names]
    target_values = trace.targets[:, target_indices].astype(np.float32)
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "seed": split_seed,
        "train_episodes": split.train.tolist(),
        "validation_episodes": split.validation.tolist(),
        "test_episodes": split.test.tolist(),
    }
    (output_dir / "episode_split.json").write_text(
        json.dumps(split_payload, indent=2), encoding="utf-8"
    )

    for feature_name in selected_features:
        features = feature_matrix(trace, feature_name).astype(np.float32)
        print(
            "[recurrent-probe-fit] "
            f"feature={feature_name} dim={features.shape[1]}"
        )
        x_mean, x_scale = standardization(features[train_mask])
        train_x = standardize(features[train_mask], x_mean, x_scale)
        validation_x = standardize(features[validation_mask], x_mean, x_scale)
        train_target = target_values[train_mask]
        target_mean, target_scale = standardization(train_target)
        train_y = standardize(train_target, target_mean, target_scale)
        validation_predictions_std = _ridge_path_predictions(
            train_x=train_x,
            train_y=train_y,
            eval_x=validation_x,
            alphas=alphas,
            device=device,
        )
        validation_predictions = {
            alpha: prediction * target_scale + target_mean
            for alpha, prediction in validation_predictions_std.items()
        }

        selected_alpha: dict[int, float] = {}
        validation_score: dict[int, float] = {}
        validation_threshold: dict[int, float] = {}
        for target_index, target_name in enumerate(target_names):
            kind = target_kinds[target_name]
            training_values = train_target[:, target_index]
            if float(np.std(training_values)) < 1.0e-10:
                skipped.append(
                    {
                        "feature_set": feature_name,
                        "target": target_name,
                        "reason": "constant training target",
                    }
                )
                continue
            truth = target_values[validation_mask, target_index]
            candidates: list[tuple[float, float]] = []
            for alpha in alphas:
                prediction = validation_predictions[float(alpha)][:, target_index]
                if kind == "regression":
                    score = regression_metrics(truth, prediction)["r2"]
                else:
                    score = classification_metrics(
                        truth, prediction, threshold=0.5
                    )["auroc"]
                candidates.append((float(score), float(alpha)))
            finite = [item for item in candidates if np.isfinite(item[0])]
            if not finite:
                skipped.append(
                    {
                        "feature_set": feature_name,
                        "target": target_name,
                        "reason": "validation metric is undefined",
                    }
                )
                continue
            best_score, best_alpha = max(finite, key=lambda item: item[0])
            selected_alpha[target_index] = best_alpha
            validation_score[target_index] = best_score
            if kind == "binary":
                validation_threshold[target_index] = select_balanced_threshold(
                    truth,
                    validation_predictions[best_alpha][:, target_index],
                )

        train_validation_mask = train_mask | validation_mask
        final_x_mean, final_x_scale = standardization(features[train_validation_mask])
        final_train_x = standardize(
            features[train_validation_mask], final_x_mean, final_x_scale
        )
        test_x = standardize(features[test_mask], final_x_mean, final_x_scale)
        final_train_target = target_values[train_validation_mask]
        final_y_mean, final_y_scale = standardization(final_train_target)
        final_train_y = standardize(
            final_train_target, final_y_mean, final_y_scale
        )
        unique_alphas = sorted(set(selected_alpha.values()))
        test_predictions_std = _ridge_path_predictions(
            train_x=final_train_x,
            train_y=final_train_y,
            eval_x=test_x,
            alphas=unique_alphas,
            device=device,
        )
        test_predictions = {
            alpha: prediction * final_y_scale + final_y_mean
            for alpha, prediction in test_predictions_std.items()
        }
        test_episodes = trace.episode_ids[test_mask]

        for target_index, alpha in selected_alpha.items():
            target_name = target_names[target_index]
            kind = target_kinds[target_name]
            truth = target_values[test_mask, target_index]
            prediction = test_predictions[alpha][:, target_index]
            row: dict[str, Any] = {
                "target": target_name,
                "kind": kind,
                "feature_set": feature_name,
                "feature_dim": int(features.shape[1]),
                "alpha": alpha,
                "validation_score": validation_score[target_index],
                "test_samples": int(test_mask.sum()),
                "test_episodes": len(split.test),
            }
            if kind == "regression":
                metrics = regression_metrics(truth, prediction)
                primary = "r2"
                threshold = None
            else:
                threshold = validation_threshold[target_index]
                metrics = classification_metrics(
                    truth, prediction, threshold=threshold
                )
                primary = "auroc"
                row["threshold"] = threshold
            low, high = bootstrap_metric_interval(
                target=truth,
                prediction=prediction,
                episode_ids=test_episodes,
                metric=primary,
                samples=bootstrap_samples,
                seed=_stable_seed(feature_name, target_name, base=split_seed),
                threshold=threshold,
            )
            row.update(metrics)
            row.update(
                {
                    "primary_metric": primary,
                    "primary_value": metrics[primary],
                    "ci_low": low,
                    "ci_high": high,
                }
            )
            rows.append(row)
        print(
            "[recurrent-probe-fit] "
            f"feature={feature_name} completed_targets={len(selected_alpha)}"
        )

    _write_csv(output_dir / "probe_metrics.csv", rows)
    plots = _plot_results(output_dir, rows)
    comparisons: list[dict[str, Any]] = []
    for target_name in target_names:
        by_feature = {
            row["feature_set"]: row
            for row in rows
            if row["target"] == target_name
        }
        observation = by_feature.get("current_observation")
        hidden = by_feature.get("hidden_all")
        combined = by_feature.get("observation_hidden_all")
        if observation is None or hidden is None:
            continue
        comparisons.append(
            {
                "target": target_name,
                "metric": observation["primary_metric"],
                "current_observation": observation["primary_value"],
                "hidden_all": hidden["primary_value"],
                "hidden_minus_observation": (
                    hidden["primary_value"] - observation["primary_value"]
                ),
                "observation_hidden_all": (
                    None if combined is None else combined["primary_value"]
                ),
            }
        )
    summary = {
        "trace": str(trace_path.resolve()),
        "trace_metadata": dict(trace.metadata),
        "device": device,
        "alphas": [float(value) for value in alphas],
        "targets": target_names,
        "feature_sets": selected_features,
        "split": split_payload,
        "bootstrap_samples": bootstrap_samples,
        "metrics": rows,
        "comparisons": comparisons,
        "skipped": skipped,
        "plots": plots,
    }
    (output_dir / "probe_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets")
    parser.add_argument("--feature-sets", default=",".join(DEFAULT_FEATURE_SETS))
    parser.add_argument(
        "--alphas",
        default=",".join(str(value) for value in DEFAULT_ALPHAS),
    )
    parser.add_argument("--split-seed", type=int, default=410001)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    alphas = tuple(float(value) for value in args.alphas.split(","))
    if not alphas or any(value <= 0.0 for value in alphas):
        raise ValueError("ridge alphas must be positive")
    summary = fit_probes(
        trace_path=args.trace,
        output_dir=args.output_dir,
        targets=args.targets,
        feature_sets=args.feature_sets,
        alphas=alphas,
        split_seed=args.split_seed,
        bootstrap_samples=args.bootstrap_samples,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "comparisons": summary["comparisons"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
