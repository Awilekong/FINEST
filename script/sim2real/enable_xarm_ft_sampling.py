"""Recover xArm F/T sampling without enabling motion, changing mode, or zeroing."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from sim2real.config import load_deployment_config
from sim2real.xarm import XArmClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--enable-sampling", action="store_true")
    parser.add_argument("--acknowledge-ft-sampling")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_deployment_config(args.config)
    client = XArmClient(config)
    try:
        before = client.read_ft_sensor_status()
        report = {
            "config_sha256": config.sha256,
            "before": asdict(before),
            "mutation_requested": bool(args.enable_sampling),
        }
        if not args.enable_sampling:
            print(json.dumps(report, sort_keys=True))
            return
        if args.config_sha256 != config.sha256:
            raise ValueError(
                f"sampling enable requires --config-sha256 {config.sha256}"
            )
        if args.acknowledge_ft_sampling != "INSERTJOCO_FT_SAMPLING":
            raise ValueError(
                "sampling enable requires --acknowledge-ft-sampling "
                "INSERTJOCO_FT_SAMPLING"
            )
        report["after"] = asdict(client.enable_ft_sampling())
        print(json.dumps(report, sort_keys=True))
    finally:
        client.close()


if __name__ == "__main__":
    main()
