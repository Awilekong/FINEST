"""Serve an RDP checkpoint through the InsertJoco benchmark protocol."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common import canonical_hash, load_yaml
from benchmark.contract import (
    BENCHMARK_OBSERVATION_CONTRACT_ID,
    SINGLE_ARM_DELTA_POSE_GRIPPER_7D,
    verified_observation_requirements,
)
from benchmark.policy_manifest import (
    deployment_metadata,
    load_policy_manifest,
    primary_weight_path,
)
from benchmark.protocol import (
    POLICY_METADATA_VERSION,
    PROTOCOL_VERSION,
    PolicyPrediction,
    WebSocketPolicyServer,
)
from policy.RDP.contract import RDP_CONTRACT_V1, validate_contract_metadata
from policy.RDP.inference import (
    UPSTREAM_COMMIT,
    ReactiveRDPInferenceEngine,
    action_thresholds,
    image_transform_from_metadata,
    load_dataset_contract,
    load_rdp_policy,
    validate_checkpoint_dataset,
)
from policy.RDP.reactive_runner import ReactiveRunnerConfig


class RDPPolicyAdapter:
    """Expose one fresh-wrench RDP control action per benchmark step."""

    def __init__(
        self,
        engine: ReactiveRDPInferenceEngine,
        *,
        checkpoint: Path,
        checkpoint_epoch: int,
        dataset_metadata: dict[str, Any],
        environment_identity: dict[str, Any],
        environment_config: dict[str, Any],
        backend: str = "cpu_sb3",
        declared_observation_requirements: dict[str, Any] | None = None,
    ) -> None:
        self.engine = engine
        self.contract = getattr(engine, "contract", RDP_CONTRACT_V1)
        if self.contract.benchmark_action_dim != 7:
            raise ValueError("RDP checkpoint does not use the public 7D action contract")
        self.task_id = str(environment_identity["task_id"])
        action_spec = SINGLE_ARM_DELTA_POSE_GRIPPER_7D
        state_fields = [
            "eef_pos",
            "eef_quat_wxyz",
            "wrist_wrench_processed",
        ]
        if self.contract.task_mode == "grasp_then_insert":
            state_fields.append("gripper_width")
        observation_requirements = verified_observation_requirements(
            declared_observation_requirements,
            {
                "state_fields": state_fields,
                "image_fields": ["front", "wrist"],
            },
        )
        self._metadata = {
            "protocol": PROTOCOL_VERSION,
            "metadata_version": POLICY_METADATA_VERSION,
            "policy_name": "rdp",
            "policy_revision": UPSTREAM_COMMIT,
            "backend": str(backend),
            "supported_task_ids": [self.task_id],
            "task_mode": self.contract.task_mode,
            "action_spec": action_spec.to_metadata(),
            # The benchmark must query every control step. RDP owns its latent
            # and ensemble buffers internally, exactly as RealRunner does.
            "execution": {
                "strategy": "reactive",
                "prediction_horizon": 1,
                "response_horizon": 1,
            },
            "capabilities": {
                "observation_contract": BENCHMARK_OBSERVATION_CONTRACT_ID,
                "preprocessing_owner": "policy_server",
                "action_normalization": "server_denormalized",
                "session_reset": "required",
                "action_execution_owner": "policy_server",
                "requires_observation_every_step": True,
            },
            "observation_requirements": observation_requirements,
            "checkpoint_path": str(checkpoint.resolve()),
            "checkpoint_epoch": int(checkpoint_epoch),
            "dataset_meta_sha256": canonical_hash(dataset_metadata),
            "model_input_contract": self.contract.to_metadata(),
            "environment_identity": environment_identity,
            "environment_config": environment_config,
            "rdp_upstream_commit": UPSTREAM_COMMIT,
            "reactive_inference": {
                **vars(engine.runner),
                "ensemble_mode": "new",
                "use_relative_action": True,
                "use_latent_action_with_rnn_decoder": True,
                "action_chunk_boundary": "one_fresh_wrench_control_step",
            },
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self, episode_context: dict[str, Any]) -> dict[str, Any]:
        task_id = str(episode_context.get("task_id") or "")
        if task_id and task_id != self.task_id:
            raise ValueError(
                f"RDP checkpoint task={self.task_id!r}, got {task_id!r}"
            )
        self.engine.reset()
        return {
            "buffer_owner": "rdp_policy_server",
            "control_step": 0,
        }

    def predict(self, observation: dict[str, Any]) -> PolicyPrediction:
        task = observation.get("task")
        if not isinstance(task, dict):
            raise TypeError("RDP requires benchmark task metadata")
        task_id = str(task.get("task_id") or "")
        if task_id != self.task_id:
            raise ValueError(
                f"RDP checkpoint task={self.task_id!r}, got {task_id!r}"
            )
        action, diagnostics = self.engine.predict_step(observation)
        return PolicyPrediction(
            action=np.asarray(action, dtype=np.float32),
            action_spec_id=SINGLE_ARM_DELTA_POSE_GRIPPER_7D.spec_id,
            diagnostics=diagnostics,
        )


def build_adapter(args: argparse.Namespace) -> RDPPolicyAdapter:
    manifest = None
    if args.dataset_dir is None:
        checkpoint_dir = args.checkpoint.expanduser().resolve()
        manifest = load_policy_manifest(checkpoint_dir)
        if manifest.policy.name != "rdp":
            raise ValueError("Checkpoint manifest policy is not RDP")
        training_dataset = manifest.training.resolved_config.get("dataset")
        if (
            not isinstance(training_dataset, dict)
            or not training_dataset.get("directory")
        ):
            raise ValueError(
                "RDP manifest resolved training config must declare "
                "dataset.directory"
            )
        args.checkpoint = primary_weight_path(checkpoint_dir, manifest)
        args.dataset_dir = Path(str(training_dataset["directory"]))
        args.source_dataset_meta = None
        args.environment_config_path = None
    else:
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            raise FileNotFoundError(
                "RDP private training-time evaluation requires a native "
                f"checkpoint file: {args.checkpoint}"
            )
        args.dataset_dir = args.dataset_dir.expanduser().resolve()
        if args.environment_config_path is None:
            raise ValueError(
                "--environment-config-path is required with --dataset-dir"
            )
    dataset_metadata, environment_identity, environment_config = (
        load_dataset_contract(
            args.dataset_dir,
            source_dataset_meta=args.source_dataset_meta,
            environment_config_path=args.environment_config_path,
        )
    )
    contract_metadata = dataset_metadata.get("rdp_contract")
    if not isinstance(contract_metadata, dict):
        raise TypeError("RDP dataset is missing rdp_contract")
    contract = validate_contract_metadata(contract_metadata)
    policy, checkpoint_cfg, checkpoint_epoch = load_rdp_policy(
        args.checkpoint,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
    )
    validate_checkpoint_dataset(
        args.checkpoint,
        checkpoint_cfg,
        dataset_metadata,
    )
    if checkpoint_cfg.task.dataset.relative_action is not True:
        raise ValueError("Checkpoint task.dataset.relative_action must be true")
    if checkpoint_cfg.task.dataset.delta_action is not False:
        raise ValueError("Checkpoint task.dataset.delta_action must be false")
    if int(checkpoint_cfg.task.control_fps) != 50:
        raise ValueError("Checkpoint was not trained with the 50 Hz task")
    expected_image_chw = tuple(
        int(value) for value in checkpoint_cfg.task.image_shape
    )
    converted_image_shapes = dataset_metadata.get("image_shapes_hwc")
    if not isinstance(converted_image_shapes, dict):
        raise TypeError("RDP dataset is missing image_shapes_hwc")
    for key in ("external_img", "left_wrist_img"):
        shape_hwc = tuple(int(value) for value in converted_image_shapes[key])
        if (shape_hwc[2], shape_hwc[0], shape_hwc[1]) != expected_image_chw:
            raise ValueError(
                f"Checkpoint/data image shape mismatch for {key}"
            )
    if int(policy.at.input_dim_w) != 10:
        raise ValueError("RDP checkpoint action shape must be [10]")
    if int(policy.original_horizon) != 64:
        raise ValueError("RDP checkpoint horizon must be 64 at 50 Hz")
    if int(policy.n_obs_steps) != 2:
        raise ValueError("RDP checkpoint n_obs_steps must be 2")
    if int(checkpoint_cfg.dataset_obs_temporal_downsample_ratio) != 4:
        raise ValueError(
            "RDP checkpoint dataset observation ratio must be 4"
        )

    runner = ReactiveRunnerConfig(
        control_fps=50,
        inference_fps=args.inference_fps,
        n_obs_steps=int(policy.n_obs_steps),
        obs_temporal_downsample_ratio=args.obs_temporal_downsample_ratio,
        dataset_obs_temporal_downsample_ratio=int(
            checkpoint_cfg.dataset_obs_temporal_downsample_ratio
        ),
        tcp_action_update_interval=args.tcp_action_update_interval,
        gripper_action_update_interval=args.gripper_action_update_interval,
        latency_step=args.latency_step,
        gripper_latency_step=args.gripper_latency_step,
        action_interpolation_ratio=1,
        downsample_extended_obs=(
            args.obs_temporal_downsample_ratio
            != int(checkpoint_cfg.dataset_obs_temporal_downsample_ratio)
        ),
    )
    position_threshold, yaw_threshold = action_thresholds(environment_config)
    engine = ReactiveRDPInferenceEngine(
        policy,
        runner=runner,
        image_transform=image_transform_from_metadata(dataset_metadata),
        nominal_gripper_width=float(
            dataset_metadata["nominal_gripper_width"]
        ),
        contract=contract,
        position_threshold=position_threshold,
        yaw_threshold=yaw_threshold,
        image_mapping={
            "external_img": args.external_camera,
            "left_wrist_img": args.wrist_camera,
        },
        # RealRunner's absolute TCP workspace clip belongs to the physical
        # robot coordinate system. InsertJoco uses a different world frame,
        # so preserve the decoded absolute target at this boundary.
        tcp_position_clip=None,
        tcp_rotation_clip=np.asarray(
            [[-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]],
            dtype=np.float64,
        ),
    )
    adapter = RDPPolicyAdapter(
        engine,
        checkpoint=args.checkpoint,
        checkpoint_epoch=checkpoint_epoch,
        dataset_metadata=dataset_metadata,
        environment_identity=environment_identity,
        environment_config=environment_config,
        backend=args.backend,
        declared_observation_requirements=(
            None
            if manifest is None
            else manifest.contracts.observation.requirements.model_dump(
                mode="python"
            )
        ),
    )
    if manifest is not None:
        adapter._metadata.update(deployment_metadata(manifest))
        adapter._metadata["policy_name"] = "rdp"
        adapter._metadata["supported_task_ids"] = [adapter.task_id]
        adapter._metadata["task_mode"] = manifest.task.task_mode
    return adapter


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "deploy_policy.yaml",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--source-dataset-meta", type=Path)
    parser.add_argument("--environment-config-path", type=Path)
    parser.add_argument("--device")
    parser.add_argument(
        "--backend",
        choices=("cpu_sb3", "mjlab"),
        default="cpu_sb3",
    )
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_yaml(args.config.resolve())
    policy = config["policy"]
    images = config["input"]["images"]
    execution = config["reactive_execution"]
    server_config = config["server"]
    args.device = args.device or str(policy["device"])
    args.num_inference_steps = int(policy["num_inference_steps"])
    args.external_camera = str(images["external"])
    args.wrist_camera = str(images["wrist"])
    args.inference_fps = float(execution["inference_fps"])
    args.obs_temporal_downsample_ratio = int(
        execution["observation_temporal_downsample_ratio"]
    )
    args.tcp_action_update_interval = int(
        execution["tcp_action_update_interval"]
    )
    args.gripper_action_update_interval = int(
        execution["gripper_action_update_interval"]
    )
    args.latency_step = int(execution["latency_step"])
    args.gripper_latency_step = int(execution["gripper_latency_step"])
    args.host = args.host or str(server_config["host"])
    args.port = args.port or int(server_config["port"])
    adapter = build_adapter(args)
    server = WebSocketPolicyServer(
        adapter,
        host=args.host,
        port=args.port,
    )
    print(
        "[RDP] server ready "
        f"task={adapter.task_id} epoch={adapter.metadata['checkpoint_epoch']} "
        f"endpoint=ws://{args.host}:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[RDP] server stopped", flush=True)


if __name__ == "__main__":
    main()
