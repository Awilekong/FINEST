#!/usr/bin/env python3
"""Load the configured ACT checkpoint and serve stateful inference."""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
from contextlib import redirect_stdout
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "act"))
sys.path.insert(0, str(REPO_ROOT / "act/inference"))

from inference.single_arm_insert_act_policy import load_inference_policy  # noqa: E402
from serving.single_arm_insert_act_config import load_server_config  # noqa: E402
from serving.single_arm_insert_act_server_policy import (  # noqa: E402
    SingleArmInsertServerPolicy,
    build_server_metadata,
)
from serving.websocket_policy_server import WebsocketPolicyServer  # noqa: E402


def repo_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--metadata-output", type=Path)
    args = parser.parse_args()

    config_path = repo_path(str(args.config))
    config = load_server_config(config_path)
    policy_config = config["policy"]
    server_config = config["server"]
    checkpoint = repo_path(policy_config["checkpoint"])
    device = args.device or policy_config["device"]
    host = args.host or server_config["host"]
    port = int(args.port if args.port is not None else server_config["port"])
    metadata_output = (
        args.metadata_output
        if args.metadata_output is not None
        else server_config.get("metadata_output")
    )

    with redirect_stdout(io.StringIO()):
        policy, artifact = load_inference_policy(
            checkpoint,
            device,
            policy_config["inference_contract"],
        )
    metadata = build_server_metadata(
        artifact,
        policy.config,
        getattr(policy, "inference_contract", None),
    )
    metadata["server_config_path"] = str(config_path)
    if metadata_output is not None:
        output = repo_path(str(metadata_output))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        WebsocketPolicyServer(
            SingleArmInsertServerPolicy(policy),
            host=host,
            port=port,
            metadata=metadata,
        ).serve_forever()
    except KeyboardInterrupt:
        logging.info("Policy server stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("websockets.server").setLevel(logging.WARNING)
    main()
