"""Preflight checks for the vendored InsertJoco RDP training subset."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

from policy.RDP.contract import validate_contract_metadata

REQUIRED_MODULES = (
    "accelerate",
    "av",
    "cv2",
    "diffusers",
    "dill",
    "einops",
    "hydra",
    "numba",
    "numcodecs",
    "omegaconf",
    "pydantic",
    "rich",
    "scipy",
    "threadpoolctl",
    "torch",
    "torchvision",
    "tqdm",
    "wandb",
    "websockets",
    "yaml",
    "zarr",
)

EXPECTED_FIELDS = {
    "external_img": (320, 320, 3),
    "left_wrist_img": (320, 320, 3),
    "left_robot_tcp_pose": (9,),
    "left_robot_gripper_width": (1,),
    "left_robot_tcp_wrench": (6,),
    "action": (10,),
}


def _available_memory_bytes() -> int | None:
    if not hasattr(os, "sysconf"):
        return None
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
    except (OSError, ValueError):
        return None
    return page_size * available_pages


def _format_gib(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value / (1024**3):.1f}GiB"


def _load_dependencies() -> tuple[object, object]:
    unavailable = []
    imported = {}
    for module_name in REQUIRED_MODULES:
        try:
            imported[module_name] = importlib.import_module(module_name)
        except Exception as error:  # noqa: BLE001
            unavailable.append(f"{module_name} ({type(error).__name__})")
    if unavailable:
        raise RuntimeError(
            "unavailable Python modules: " + ", ".join(unavailable)
        )
    try:
        importlib.import_module(
            "reactive_diffusion_policy.model.common.lr_scheduler"
        )
    except Exception as error:
        raise RuntimeError(
            "RDP/diffusers compatibility import failed: "
            f"{type(error).__name__}: {error}"
        ) from error
    return imported["torch"], imported["zarr"]


def _validate_framework_compatibility() -> None:
    from reactive_diffusion_policy.model.vae.model import VAE

    model = VAE(
        horizon=8,
        shape_meta={
            "action": {"shape": [10]},
            "extended_obs": {
                "left_robot_tcp_wrench": {"shape": [6]},
            },
        },
        n_latent_dims=2,
        use_conv_encoder=True,
        conv_latent_dims=4,
        conv_layer_num=1,
        use_rnn_decoder=True,
        rnn_latent_dims=4,
        rnn_layer_num=1,
        use_vq=False,
        n_embed=2,
        device="cpu",
    )
    if not isinstance(model.decoder.rnn.input_size, int):
        raise TypeError("RDP GRU input_size is not a Python int")


def _validate_dataset(dataset_dir: Path, zarr_module: object) -> dict[str, object]:
    zarr_path = dataset_dir / "replay_buffer.zarr"
    if not zarr_path.is_dir():
        raise ValueError(f"missing replay buffer: {zarr_path}")

    root = zarr_module.open_group(str(zarr_path), mode="r")
    if "data" not in root or "meta" not in root:
        raise ValueError("replay buffer must contain data and meta groups")
    if "episode_ends" not in root["meta"]:
        raise ValueError("replay buffer is missing meta/episode_ends")

    data = root["data"]
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if episode_ends.ndim != 1 or episode_ends.size < 2:
        raise ValueError("training requires at least two episodes")
    if not np.all(np.diff(episode_ends) > 0):
        raise ValueError("episode_ends must be strictly increasing")
    total_steps = int(episode_ends[-1])

    for key, trailing_shape in EXPECTED_FIELDS.items():
        if key not in data:
            raise ValueError(f"missing training field: data/{key}")
        actual_shape = tuple(data[key].shape)
        if actual_shape != (total_steps, *trailing_shape):
            raise ValueError(
                f"data/{key} shape {actual_shape} != "
                f"{(total_steps, *trailing_shape)}"
            )

    if data["external_img"].dtype != np.dtype(np.uint8):
        raise ValueError("RGB arrays must use uint8")
    if data["left_wrist_img"].dtype != np.dtype(np.uint8):
        raise ValueError("RGB arrays must use uint8")

    episode_lengths = np.diff(np.concatenate(([0], episode_ends)))
    image_bytes = int(data["external_img"].nbytes + data["left_wrist_img"].nbytes)
    return {
        "episodes": int(episode_ends.size),
        "steps": total_steps,
        "min_episode_steps": int(episode_lengths.min()),
        "image_bytes": image_bytes,
    }


def _validate_metadata(dataset_dir: Path) -> None:
    metadata_path = dataset_dir / "dataset_meta.json"
    if not metadata_path.is_file():
        raise ValueError(f"missing dataset metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    contract_metadata = metadata.get("rdp_contract")
    if not isinstance(contract_metadata, dict):
        raise TypeError(
            "training data is missing rdp_contract; re-convert the data"
        )
    contract = validate_contract_metadata(contract_metadata)
    if metadata.get("task_mode") != contract.task_mode:
        raise ValueError("training data task_mode does not match rdp_contract")
    if metadata.get("expected_rdp_relative_action") is not True:
        raise ValueError("dataset_meta.expected_rdp_relative_action must be true")
    if metadata.get("temporal_stride") != 1:
        raise ValueError("50 Hz training requires temporal_stride=1")
    if not np.isclose(float(metadata.get("converted_control_dt", -1.0)), 0.02):
        raise ValueError("50 Hz training requires converted_control_dt=0.02")
    environment_identity = metadata.get("environment_identity")
    environment_config = metadata.get("environment_config")
    if not isinstance(environment_identity, dict) or not isinstance(
        environment_config, dict
    ):
        source = Path(str(metadata.get("source_dataset", "")))
        source_meta_path = source / "dataset_meta.json"
        if source_meta_path.is_file():
            source_meta = json.loads(
                source_meta_path.read_text(encoding="utf-8")
            )
            expected = metadata.get("source_dataset_meta_sha256")
            encoded = json.dumps(
                source_meta,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if expected and hashlib.sha256(encoded).hexdigest() != expected:
                raise ValueError("source dataset metadata hash mismatch")
            environment_identity = source_meta.get("environment_identity")
            environment_config = source_meta.get("environment_config")
    if not isinstance(environment_identity, dict) or not isinstance(
        environment_config, dict
    ):
        raise TypeError(
            "training data has no verifiable environment identity"
        )
    encoded_environment = json.dumps(
        environment_config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if hashlib.sha256(encoded_environment).hexdigest() != str(
        environment_identity.get("environment_sha256")
    ):
        raise ValueError("environment config hash mismatch")
    if environment_identity.get("asset_id") is not None and not str(
        environment_identity.get("asset_sha256") or ""
    ):
        raise ValueError(
            "training environment identity is missing asset_sha256"
        )
    converted_identity = metadata.get("identity")
    if not isinstance(converted_identity, dict):
        raise TypeError("training data is missing converted identity")
    for key in ("task_id", "task_variant", "asset_id", "asset_sha256"):
        if converted_identity.get(key) != environment_identity.get(key):
            raise ValueError(f"converted/source environment {key} mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.expanduser().resolve()
    torch_module, zarr_module = _load_dependencies()
    _validate_framework_compatibility()
    if not torch_module.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")

    _validate_metadata(dataset_dir)
    summary = _validate_dataset(dataset_dir, zarr_module)
    available_memory = _available_memory_bytes()
    suggested_memory = int(summary["image_bytes"]) + 10 * 1024**3
    if available_memory is not None and available_memory < suggested_memory:
        raise RuntimeError(
            "insufficient available RAM: "
            f"{_format_gib(available_memory)} available, "
            f"at least {_format_gib(suggested_memory)} recommended"
        )

    print(
        "[RDP] preflight passed "
        f"episodes={summary['episodes']} steps={summary['steps']} "
        f"min_episode_steps={summary['min_episode_steps']} "
        f"images={_format_gib(int(summary['image_bytes']))} "
        f"ram_available={_format_gib(available_memory)} "
        f"gpu={torch_module.cuda.get_device_name(0)}"
    )


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"[RDP] preflight failed: {error}")
        raise SystemExit(1) from None
