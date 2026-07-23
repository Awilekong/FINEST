from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))

import hydra
from omegaconf import DictConfig

from dexjoco.training.mjlab.config import resolved_config
from dexjoco.training.mjlab.gear_config import GEAR_CONTRACT
from dexjoco.training.mjlab.gear_env import make_gear_assembly_env_cfg
from eval_single_arm_insert_mjlab import evaluate_from_config

# Thin gear wrapper: reuse the insert eval loop verbatim, only binding the gear
# scene builder + gear task contract (so the run config loads/validates against
# the gear contract instead of the insert one) and the gear eval config dir.


@hydra.main(
    version_base="1.3",
    config_path="../configs/gear_assembly_single_mjlab",
    config_name="eval",
)
def main(source: DictConfig) -> None:
    evaluate_from_config(
        resolved_config(source, mode="eval"),
        env_cfg_fn=make_gear_assembly_env_cfg,
        task_contract=GEAR_CONTRACT,
    )


if __name__ == "__main__":
    main()
