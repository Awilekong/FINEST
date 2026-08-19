"""Convert InsertJoco raw episodes to the FTP-1 Zarr contract."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ConvertConfig, load_convert_config
from .conversion import convert_dataset


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/process_circle_2mm.yaml"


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
        print("FTP-1 conversion configuration is valid")
        return

    def report(event: str, payload: dict) -> None:
        if event == "conversion_started":
            print(f"Converting {payload['episode_count']} FTP-1 episodes")
        elif event == "episode_converted":
            current = int(payload["episode_id"]) + 1
            total = int(payload["episode_count"])
            if current == total or current == 1 or current % 10 == 0:
                print(f"Converted episode {current}/{total}")
        elif event == "conversion_completed":
            print(
                f"Wrote {payload['episode_count']} episodes / "
                f"{payload['total_frames']} frames to {payload['output_dir']}"
            )

    convert_dataset(config, event_callback=report)


if __name__ == "__main__":
    main()

