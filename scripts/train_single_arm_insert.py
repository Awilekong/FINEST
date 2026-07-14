from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexjoco"))

from dexjoco.training.simulation_backend import (  # noqa: E402
    build_training_launch_spec,
    missing_gpu_dependencies,
)
from dexjoco.training.single_arm_insert_config import validate_config  # noqa: E402


@hydra.main(version_base="1.3", config_path="../configs/single_arm_insert", config_name="train")
def main(cfg: DictConfig) -> None:
    validate_config("train", cfg)
    overrides = tuple(HydraConfig.get().overrides.task)
    spec = build_training_launch_spec(
        cfg,
        root=ROOT,
        python=sys.executable,
        overrides=overrides,
    )
    if spec.backend == "mjx_warp":
        missing = missing_gpu_dependencies()
        if missing:
            packages = ", ".join(missing)
            raise RuntimeError(
                f"GPU backend dependencies are missing: {packages}. "
                "Create the environment from environment-dexjoco-gpu.yaml."
            )
    environment = os.environ.copy()
    environment.update(spec.environment)
    subprocess.run(spec.command, check=True, cwd=ROOT, env=environment)


if __name__ == "__main__":
    main()
