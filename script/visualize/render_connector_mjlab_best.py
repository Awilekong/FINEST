from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from script.rl.analyze_connector_mjlab_suite import LOG_ROOT, PROFILE_ASSETS
from script.visualize.render_regular_shape_mjlab_best import _render


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render final best-checkpoint videos for connector assets."
    )
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    gpu_ids = [int(value) for value in args.gpu_ids]
    if len(set(gpu_ids)) != len(gpu_ids) or any(value < 0 for value in gpu_ids):
        raise ValueError("--gpu-ids must contain distinct non-negative integers")

    def render(index_profile: tuple[int, str]) -> tuple[str, Path]:
        index, profile = index_profile
        return _render(
            profile,
            physical_gpu=gpu_ids[index % len(gpu_ids)],
            log_root=LOG_ROOT,
        )

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        results = dict(executor.map(render, enumerate(PROFILE_ASSETS)))
    for profile, output_dir in results.items():
        print(f"{profile}: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
