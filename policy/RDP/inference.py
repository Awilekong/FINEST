"""Checkpoint loading and reactive RDP inference for FINEST evaluation."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import canonical_hash, load_yaml
from policy.RDP.contract import (
    RDP_CONTRACT_V1,
    ImageTransform,
    RdpContract,
    validate_contract_metadata,
)
from policy.RDP.reactive_runner import (
    EnsembleBuffer,
    ObservationHistory,
    ReactiveRunnerConfig,
    absolute_target_to_finest_delta,
    benchmark_observation_to_rdp,
    decoded_relative_to_absolute,
    latent_action_with_runner_fields,
    pose9_yaw,
    preprocess_policy_observation,
    split_latent_buffer_action,
)

TRAINING_ROOT = Path(__file__).resolve().parent / "rdp_training"
UPSTREAM_COMMIT = "824c5e8"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON mapping: {path}")
    return value


def _source_dataset_metadata(
    converted_meta: dict[str, Any],
    explicit_path: Path | None,
) -> dict[str, Any] | None:
    candidates = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    source_dataset = converted_meta.get("source_dataset")
    if source_dataset:
        candidates.append(Path(str(source_dataset)) / "dataset_meta.json")
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if not candidate.is_file():
            continue
        metadata = _read_json(candidate)
        expected_hash = converted_meta.get("source_dataset_meta_sha256")
        if expected_hash and canonical_hash(metadata) != expected_hash:
            raise ValueError(
                f"Source dataset metadata hash mismatch: {candidate}"
            )
        return metadata
    return None


def load_dataset_contract(
    dataset_dir: Path,
    *,
    source_dataset_meta: Path | None = None,
    environment_config_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve and cross-check the rollout identity used to train the checkpoint."""

    dataset_dir = dataset_dir.expanduser().resolve()
    metadata_path = dataset_dir / "dataset_meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing RDP dataset metadata: {metadata_path}")
    converted = _read_json(metadata_path)
    contract_metadata = converted.get("rdp_contract")
    if not isinstance(contract_metadata, dict):
        raise TypeError(
            "RDP dataset is missing its versioned contract; re-convert the data"
        )
    contract = validate_contract_metadata(contract_metadata)
    if converted.get("task_mode") != contract.task_mode:
        raise ValueError("RDP dataset task_mode does not match its contract")
    if converted.get("expected_rdp_relative_action") is not True:
        raise ValueError("RDP inference requires relative_action=true")
    if not np.isclose(float(converted.get("converted_control_dt", -1)), 0.02):
        raise ValueError("RDP inference requires a 50 Hz converted dataset")

    identity = converted.get("environment_identity")
    environment = converted.get("environment_config")
    if not isinstance(identity, dict) or not isinstance(environment, dict):
        source = _source_dataset_metadata(converted, source_dataset_meta)
        if source is not None:
            identity = source.get("environment_identity")
            environment = source.get("environment_config")
    if not isinstance(identity, dict) or not isinstance(environment, dict):
        raise TypeError(
            "Cannot verify the training environment. Re-convert the data or pass "
            "--source-dataset-meta from the raw collection."
        )
    if canonical_hash(environment) != str(identity.get("environment_sha256")):
        raise ValueError("Training environment identity hash mismatch")
    if identity.get("asset_id") is not None and not str(
        identity.get("asset_sha256") or ""
    ):
        raise ValueError(
            "RDP training identity is missing asset_sha256; re-convert the data"
        )

    converted_identity = converted.get("identity")
    if not isinstance(converted_identity, dict):
        raise TypeError("RDP dataset is missing converted identity")
    for key in ("task_id", "task_variant", "asset_id", "asset_sha256"):
        if canonical_hash(converted_identity.get(key)) != canonical_hash(
            identity.get(key)
        ):
            raise ValueError(f"Converted/source environment {key} mismatch")

    if environment_config_path is not None:
        selected = load_yaml(environment_config_path.expanduser().resolve())
        selected = selected.get("environment", selected)
        if canonical_hash(selected) != canonical_hash(environment):
            raise ValueError(
                "Evaluation environment differs from the RDP training data"
            )
    return converted, identity, environment


def image_transform_from_metadata(metadata: dict[str, Any]) -> ImageTransform:
    value = metadata.get("image_transform")
    if not isinstance(value, dict):
        raise TypeError("RDP dataset metadata is missing image_transform")
    mode = str(value.get("mode"))
    transform = ImageTransform(
        mode=mode,
        height=int(value.get("height") or 0),
        width=int(value.get("width") or 0),
        pad_value=int(value.get("pad_value") or 0),
    )
    transform.validate()
    return transform


def action_thresholds(environment: dict[str, Any]) -> tuple[np.ndarray, float]:
    from envs.tasks.insertion.contract import INSERTION_CONTRACT_V2

    contract = INSERTION_CONTRACT_V2
    if environment.get("safety_profile") == "tail_safe":
        position = contract.tail_safe_position_action_threshold
        yaw = contract.tail_safe_rotation_action_threshold[2]
    else:
        position = contract.position_action_threshold
        yaw = contract.rotation_action_threshold[2]
    return np.asarray(position, dtype=np.float64), float(yaw)


def load_rdp_policy(
    checkpoint: Path,
    *,
    device: str,
    num_inference_steps: int = 8,
) -> tuple[Any, Any, int]:
    """Follow eval_real_robot_flexiv.py's upstream checkpoint loading path."""

    if str(TRAINING_ROOT) not in sys.path:
        sys.path.insert(0, str(TRAINING_ROOT))
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    checkpoint = checkpoint.expanduser().resolve()
    with checkpoint.open("rb") as stream:
        payload = torch.load(
            stream,
            pickle_module=dill,
            map_location="cpu",
            weights_only=False,
        )
    cfg = copy.deepcopy(payload["cfg"])
    OmegaConf.update(cfg, "training.device", device, merge=False)
    OmegaConf.update(cfg, "policy.at.device", device, merge=False, force_add=True)
    # The AT parameters are already inside the LDP checkpoint. Avoid requiring
    # the original absolute AT path merely to instantiate the workspace.
    OmegaConf.update(cfg, "at_load_dir", None, merge=False)
    workspace_class = hydra.utils.get_class(cfg._target_)
    workspace = workspace_class(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.at.set_normalizer(policy.normalizer)
    policy.eval().to(torch.device(device))
    policy.num_inference_steps = int(num_inference_steps)
    if not policy.at.use_rnn_decoder:
        raise ValueError("RDP reactive evaluation requires the AT RNN decoder")
    epoch = int(getattr(workspace, "epoch", -1))
    return policy, cfg, epoch


def validate_checkpoint_dataset(
    checkpoint: Path,
    checkpoint_cfg: Any,
    dataset_metadata: dict[str, Any],
) -> None:
    """Bind a checkpoint to the dataset metadata copied by train_rdp.sh."""

    candidates = [
        checkpoint.expanduser().resolve().parent / "dataset_meta.json",
        checkpoint.expanduser().resolve().parent.parent / "dataset_meta.json",
    ]
    configured_path = checkpoint_cfg.task.dataset_path
    if configured_path:
        candidates.append(
            Path(str(configured_path)).expanduser().resolve()
            / "dataset_meta.json"
        )
    expected_hash = canonical_hash(dataset_metadata)
    checked = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        checked.append(candidate)
        if canonical_hash(_read_json(candidate)) == expected_hash:
            return
    if checked:
        raise ValueError(
            "Checkpoint dataset metadata differs from --dataset-dir"
        )
    raise ValueError(
        "Cannot bind checkpoint to dataset metadata. Keep the ldp/"
        "dataset_meta.json copied by train_rdp.sh."
    )


class ReactiveRDPInferenceEngine:
    """Synchronous equivalent of RealRunner's inference and command threads."""

    def __init__(
        self,
        policy: Any,
        *,
        runner: ReactiveRunnerConfig,
        image_transform: ImageTransform,
        nominal_gripper_width: float,
        contract: RdpContract = RDP_CONTRACT_V1,
        position_threshold: np.ndarray,
        yaw_threshold: float,
        image_mapping: dict[str, str],
        tcp_position_clip: np.ndarray | None = None,
        tcp_rotation_clip: np.ndarray | None = None,
    ) -> None:
        runner.validate()
        self.policy = policy
        self.runner = runner
        self.image_transform = image_transform
        self.nominal_gripper_width = float(nominal_gripper_width)
        self.contract = contract
        self.position_threshold = np.asarray(
            position_threshold, dtype=np.float64
        )
        self.yaw_threshold = float(yaw_threshold)
        self.image_mapping = dict(image_mapping)
        self.tcp_position_clip = tcp_position_clip
        self.tcp_rotation_clip = tcp_rotation_clip
        self.history = ObservationHistory()
        self.tcp_buffer = EnsembleBuffer(ensemble_mode="new")
        self.gripper_buffer = EnsembleBuffer(ensemble_mode="new")
        self.control_step = 0
        self.commanded_yaw: float | None = None

    @property
    def device(self) -> Any:
        return self.policy.device

    def reset(self) -> None:
        self.policy.reset()
        self.history.clear()
        self.tcp_buffer.clear()
        self.gripper_buffer.clear()
        self.control_step = 0
        self.commanded_yaw = None

    def _torch_observation(
        self, values: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        import torch

        return {
            key: torch.from_numpy(np.asarray(value))
            .unsqueeze(0)
            .to(device=self.device)
            for key, value in values.items()
        }

    def _run_latent_inference(self) -> bool:
        import torch

        observation = self.history.get_obs(
            self.runner.n_obs_steps,
            self.runner.obs_temporal_downsample_ratio,
        )
        processed, base_absolute_action = preprocess_policy_observation(
            observation
        )
        with torch.no_grad():
            result = self.policy.predict_action(
                self._torch_observation(processed),
                dataset_obs_temporal_downsample_ratio=(
                    self.runner.dataset_obs_temporal_downsample_ratio
                ),
                return_latent_action=True,
            )
        latent = result["action"][0].detach().cpu().numpy()
        packed = latent_action_with_runner_fields(
            latent,
            base_absolute_action=base_absolute_action,
            n_obs_steps=self.runner.n_obs_steps,
            dataset_obs_temporal_downsample_ratio=(
                self.runner.dataset_obs_temporal_downsample_ratio
            ),
        )
        if self.control_step % self.runner.tcp_action_update_interval == 0:
            tcp_action = packed[self.runner.latency_step :]
            if len(tcp_action) == 0:
                raise ValueError("tcp latency removes the complete RDP horizon")
            self.tcp_buffer.add_action(tcp_action, self.control_step)
        if self.control_step % self.runner.gripper_action_update_interval == 0:
            gripper_action = packed[self.runner.gripper_latency_step :]
            if len(gripper_action) == 0:
                raise ValueError(
                    "gripper latency removes the complete RDP horizon"
                )
            self.gripper_buffer.add_action(
                gripper_action, self.control_step
            )
        return True

    def _decode_buffer_action(self, packed: np.ndarray) -> np.ndarray:
        import torch

        latent, base_absolute, extended_obs_step = split_latent_buffer_action(
            packed
        )
        downsample_ratio = (
            self.runner.obs_temporal_downsample_ratio
            if self.runner.downsample_extended_obs
            else 1
        )
        extended = self.history.get_obs(
            extended_obs_step,
            downsample_ratio,
        )
        extended_tensor = self._torch_observation(
            {
                "left_robot_tcp_wrench": extended[
                    "left_robot_tcp_wrench"
                ].astype(np.float32, copy=False)
            }
        )
        latent_tensor = torch.from_numpy(
            latent.astype(np.float32, copy=False)
        ).unsqueeze(0)
        with torch.no_grad():
            result = self.policy.predict_from_latent_action(
                latent_tensor,
                extended_tensor,
                extended_obs_step,
                self.runner.dataset_obs_temporal_downsample_ratio,
            )
        relative = result["action"][0].detach().cpu().numpy()
        return decoded_relative_to_absolute(relative, base_absolute)

    def predict_step(
        self, benchmark_observation: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        observation_diagnostics: dict[str, Any] = {}
        current = benchmark_observation_to_rdp(
            benchmark_observation,
            image_transform=self.image_transform,
            nominal_gripper_width=self.nominal_gripper_width,
            image_mapping=self.image_mapping,
            contract=self.contract,
            diagnostics=observation_diagnostics,
        )
        self.history.append(current)
        if self.commanded_yaw is None:
            self.commanded_yaw = pose9_yaw(
                current["left_robot_tcp_pose"]
            )
        latent_updated = False
        try:
            if self.control_step % self.runner.steps_per_inference == 0:
                latent_updated = self._run_latent_inference()

            tcp_packed = self.tcp_buffer.get_action()
            gripper_packed = self.gripper_buffer.get_action()
            if tcp_packed is None or gripper_packed is None:
                action = np.zeros(
                    self.contract.benchmark_action_dim,
                    dtype=np.float32,
                )
                if self.contract.task_mode == "grasp_then_insert":
                    action[6] = float(current["left_robot_gripper_width"][0])
                if self.contract.task_mode == "insert_only" and action.shape == (7,):
                    action[6] = self.nominal_gripper_width
                return action, {
                    **observation_diagnostics,
                    "control_step": self.control_step,
                    "latent_inference": latent_updated,
                    "buffer_empty": True,
                }
            tcp_action = self._decode_buffer_action(tcp_packed)
            gripper_action = self._decode_buffer_action(gripper_packed)
            target = np.concatenate(
                (tcp_action[-1, :9], gripper_action[-1, 9:]),
                axis=0,
            )
            adapted = absolute_target_to_finest_delta(
                target,
                current["left_robot_tcp_pose"],
                position_threshold=self.position_threshold,
                yaw_threshold=self.yaw_threshold,
                current_commanded_yaw=self.commanded_yaw,
                tcp_position_clip=self.tcp_position_clip,
                tcp_rotation_clip=self.tcp_rotation_clip,
            )
            if self.contract.task_mode == "grasp_then_insert":
                predicted_gripper_width = float(target[9])
                if not np.isfinite(predicted_gripper_width):
                    raise ValueError(
                        "RDP predicted gripper width contains NaN or Inf: "
                        f"{predicted_gripper_width!r}"
                    )
                gripper_width = float(
                    np.clip(predicted_gripper_width, 0.0, 0.08)
                )
                gripper_width_clipped = (
                    gripper_width != predicted_gripper_width
                )
                adapted = np.concatenate(
                    (adapted, np.asarray([gripper_width], dtype=np.float32))
                )
            else:
                predicted_gripper_width = None
                gripper_width = None
                gripper_width_clipped = False
                if self.contract.benchmark_action_dim == 7:
                    adapted = np.concatenate((adapted, np.asarray([self.nominal_gripper_width], dtype=np.float32)))
            self.commanded_yaw += float(adapted[5]) * self.yaw_threshold
            return adapted, {
                **observation_diagnostics,
                "control_step": self.control_step,
                "latent_inference": latent_updated,
                "buffer_empty": False,
                "tcp_extended_obs_step": int(tcp_packed[-1]),
                "gripper_extended_obs_step": int(gripper_packed[-1]),
                "absolute_target_gripper": float(target[9]),
                "predicted_gripper_width": predicted_gripper_width,
                "commanded_gripper_width": gripper_width,
                "gripper_width_clipped": gripper_width_clipped,
            }
        finally:
            self.control_step += 1


__all__ = [
    "UPSTREAM_COMMIT",
    "ReactiveRDPInferenceEngine",
    "action_thresholds",
    "image_transform_from_metadata",
    "load_dataset_contract",
    "load_rdp_policy",
    "validate_checkpoint_dataset",
]
