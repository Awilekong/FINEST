"""Dependency-light NumPy runtime for the deployed recurrent insertion actor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


NUMPY_POLICY_FORMAT = "insertjoco.mjlab.numpy.v1"


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0)))


class NumpyRecurrentPolicy:
    """Single-environment PyTorch-compatible LSTM inference in NumPy."""

    def __init__(self, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]):
        self.arrays = {
            str(key): np.asarray(value, dtype=np.float32)
            for key, value in arrays.items()
        }
        self.metadata = dict(metadata)
        if self.metadata.get("format") != NUMPY_POLICY_FORMAT:
            raise ValueError("unsupported NumPy policy artifact format")
        self.observation_dim = int(self.metadata["observation_dim"])
        self.action_dim = int(self.metadata["action_dim"])
        self.hidden_size = int(self.metadata["recurrent_hidden_size"])
        self.num_layers = int(self.metadata["recurrent_num_layers"])
        self.hidden = np.zeros((self.num_layers, self.hidden_size), dtype=np.float32)
        self.cell = np.zeros_like(self.hidden)
        self._validate_shapes()

    def _validate_shapes(self) -> None:
        expected = {
            "observation_mean": (self.observation_dim,),
            "observation_variance": (self.observation_dim,),
            "layer_norm_weight": (self.hidden_size,),
            "layer_norm_bias": (self.hidden_size,),
        }
        input_size = self.observation_dim
        for layer in range(self.num_layers):
            expected[f"lstm_{layer}_weight_ih"] = (4 * self.hidden_size, input_size)
            expected[f"lstm_{layer}_weight_hh"] = (
                4 * self.hidden_size,
                self.hidden_size,
            )
            expected[f"lstm_{layer}_bias_ih"] = (4 * self.hidden_size,)
            expected[f"lstm_{layer}_bias_hh"] = (4 * self.hidden_size,)
            input_size = self.hidden_size
        dimensions = [self.hidden_size, 512, 128, 64, self.action_dim]
        for index, (input_dim, output_dim) in enumerate(
            zip(dimensions, dimensions[1:])
        ):
            expected[f"mlp_{index}_weight"] = (output_dim, input_dim)
            expected[f"mlp_{index}_bias"] = (output_dim,)
        missing = sorted(set(expected) - set(self.arrays))
        if missing:
            raise ValueError(f"NumPy policy artifact is missing arrays: {missing}")
        for key, shape in expected.items():
            if self.arrays[key].shape != shape:
                raise ValueError(
                    f"NumPy policy array {key} has shape {self.arrays[key].shape}, "
                    f"expected {shape}"
                )

    def reset(self) -> None:
        self.hidden.fill(0.0)
        self.cell.fill(0.0)

    def __call__(self, observation) -> np.ndarray:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape == (1, self.observation_dim):
            value = value[0]
        if value.shape != (self.observation_dim,) or not np.all(np.isfinite(value)):
            raise ValueError(
                f"observation must be finite with shape ({self.observation_dim},)"
            )
        epsilon = np.float32(self.metadata["normalization_epsilon"])
        clip = np.float32(self.metadata["normalization_clip"])
        value = (value - self.arrays["observation_mean"]) / np.sqrt(
            self.arrays["observation_variance"] + epsilon
        )
        value = np.clip(value, -clip, clip)
        for layer in range(self.num_layers):
            gates = (
                self.arrays[f"lstm_{layer}_weight_ih"] @ value
                + self.arrays[f"lstm_{layer}_bias_ih"]
                + self.arrays[f"lstm_{layer}_weight_hh"] @ self.hidden[layer]
                + self.arrays[f"lstm_{layer}_bias_hh"]
            )
            input_gate, forget_gate, candidate, output_gate = np.split(gates, 4)
            input_gate = _sigmoid(input_gate)
            forget_gate = _sigmoid(forget_gate)
            candidate = np.tanh(candidate)
            output_gate = _sigmoid(output_gate)
            self.cell[layer] = (
                forget_gate * self.cell[layer] + input_gate * candidate
            )
            self.hidden[layer] = output_gate * np.tanh(self.cell[layer])
            value = self.hidden[layer]
        mean = np.mean(value, dtype=np.float32)
        variance = np.mean((value - mean) ** 2, dtype=np.float32)
        value = (value - mean) / np.sqrt(variance + np.float32(1.0e-5))
        value = (
            value * self.arrays["layer_norm_weight"]
            + self.arrays["layer_norm_bias"]
        )
        for index in range(4):
            value = (
                self.arrays[f"mlp_{index}_weight"] @ value
                + self.arrays[f"mlp_{index}_bias"]
            )
            if index < 3:
                value = np.where(value > 0.0, value, np.expm1(value))
        if value.shape != (self.action_dim,) or not np.all(np.isfinite(value)):
            raise RuntimeError("NumPy policy produced an invalid action")
        return value.astype(np.float32, copy=False)


def save_numpy_policy(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"))
    payload = {
        str(key): np.asarray(value, dtype=np.float32) for key, value in arrays.items()
    }
    payload["metadata_json"] = np.frombuffer(encoded.encode("utf-8"), dtype=np.uint8)
    with output.open("wb") as stream:
        np.savez(stream, **payload)
    return output


def load_numpy_policy(path: str | Path) -> NumpyRecurrentPolicy:
    with np.load(Path(path).expanduser().resolve(), allow_pickle=False) as archive:
        raw_metadata = archive["metadata_json"].astype(np.uint8).tobytes()
        metadata = json.loads(raw_metadata.decode("utf-8"))
        arrays = {
            key: archive[key].copy() for key in archive.files if key != "metadata_json"
        }
    return NumpyRecurrentPolicy(arrays, metadata)


__all__ = [
    "NUMPY_POLICY_FORMAT",
    "NumpyRecurrentPolicy",
    "load_numpy_policy",
    "save_numpy_policy",
]
