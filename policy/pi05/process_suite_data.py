"""Convert the five regular-insert raw datasets into one LeRobot v2.1 suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.console import console

from .config import SuiteConvertConfig, load_suite_convert_config
from .conversion import convert_suite_dataset
from .terminal import ConversionTerminal

DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "configs/process_regular_insert_2mm.yaml"
)


def _apply_overrides(
    config: SuiteConvertConfig,
    args: argparse.Namespace,
) -> SuiteConvertConfig:
    payload = config.model_dump()
    if args.output_dir is not None:
        payload["output"]["dataset_dir"] = str(args.output_dir)
    if args.max_episodes_per_source is not None:
        for source in payload["sources"]:
            source["max_episodes"] = args.max_episodes_per_source
    if args.overwrite:
        payload["output"]["overwrite"] = True
    return SuiteConvertConfig.model_validate(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-episodes-per-source", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()
    config = _apply_overrides(load_suite_convert_config(args.config), args)
    if args.validate_config:
        console.print("π0.5 suite conversion configuration is valid", style="success")
        return

    terminal = ConversionTerminal()
    try:
        convert_suite_dataset(config, event_callback=terminal)
    finally:
        terminal.close()


if __name__ == "__main__":
    main()
