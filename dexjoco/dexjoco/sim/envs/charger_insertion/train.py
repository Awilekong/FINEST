"""Train this task using the unchanged source SB3 implementation."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "dexjoco"))

import torch
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import hydra
from omegaconf import DictConfig
import train_single_arm_insert_sb3 as source_train

from ._runner import patch_source_eval, patch_source_runner, structure_task_config

patch_source_runner(source_train)
# EvalVideoCallback imports this module lazily; preload and patch it now.
import eval_single_arm_insert_sb3 as source_eval
patch_source_eval(source_eval)

@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    source_train.train(structure_task_config("train", cfg))

if __name__ == "__main__":
    main()
