"""Run one deterministic FTP-1 inference on a converted InsertJoco frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import zarr

from .inference import load_inference_engine
from .observation_adapter import build_ftp1_model_inputs


DEFAULT_CHECKPOINT = Path(
    "checkpoints/ftp1/insertjoco_circle_2mm_100ep_expert_gsmall_ftp1/20000"
)
DEFAULT_ZARR = Path(
    "data/FTP/processed/ftp1_regular_insert_circle_2mm_v1/circle_2mm.zarr"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--zarr", type=Path, default=DEFAULT_ZARR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    root = zarr.open_group(str(args.zarr), mode="r")
    data = root["data"]
    inputs = build_ftp1_model_inputs(
        {
            "task": {
                "task_id": "regular_insert",
                "task_variant": "regular_insert_v1",
                "asset_id": "circle_clearance_2mm_rect_fixture_rlscale1p5_v2",
            },
            "state": {
                "joint_pos": np.asarray(data["right_arm_joints"][0]),
                "gripper_width": np.asarray(data["right_hand_joints"][0]),
                "wrist_wrench_processed": np.asarray(
                    data["right_tactile_data_grippertorque"][0, 0]
                ),
            },
            "images": {
                "front": np.asarray(data["camera_ego_rgb"][0]),
                "wrist": np.asarray(data["right_wrist_camera_rgb"][0]),
            },
        }
    )
    print("Loading FTP-1 checkpoint...", flush=True)
    engine = load_inference_engine(
        args.checkpoint,
        domain_name="InsertJocoCircle2mm",
        device=args.device,
        num_inference_steps=args.num_inference_steps,
    )
    print("Running one FTP-1 inference query...", flush=True)
    noise = np.random.default_rng(args.seed).standard_normal(
        (engine.chunk_size, engine.model_action_dim),
        dtype=np.float32,
    )
    actions, diagnostics = engine.predict(inputs, noise)
    report = {
        "checkpoint_step": engine.checkpoint_step,
        "shape": list(actions.shape),
        "finite": bool(np.isfinite(actions).all()),
        "first_executable_pose9d": actions[1, :9].tolist(),
        "predicted_gripper_uas44": float(actions[1, 44]),
        "ftp1_sample_actions_ms": diagnostics["ftp1_sample_actions_ms"],
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
