"""Convert collected π0.5 RL expert episodes to LeRobot v2.1."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console

from .config import ConvertConfig, load_convert_config
from .conversion import convert_dataset
from .terminal import ConversionTerminal

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_data.yaml"


def _apply_overrides(config: ConvertConfig, args: argparse.Namespace) -> ConvertConfig:
    payload = config.model_dump()
    if args.source_dir is not None:
        payload["source"]["dataset_dir"] = str(args.source_dir)
    if args.output_dir is not None:
        payload["output"]["dataset_dir"] = str(args.output_dir)
    if args.max_episodes is not None:
        payload["source"]["max_episodes"] = args.max_episodes
    if args.overwrite:
        payload["output"]["overwrite"] = True
    return ConvertConfig.model_validate(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()
    config = _apply_overrides(load_convert_config(args.config), args)
    if args.validate_config:
        console.print("π0.5 conversion configuration is valid", style="success")
        return

    terminal = ConversionTerminal()
    try:
        convert_dataset(config, event_callback=terminal)
    finally:
        terminal.close()


if __name__ == "__main__":
    main()
