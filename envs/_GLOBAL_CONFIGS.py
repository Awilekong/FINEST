"""Repository-wide paths used by environments and launchers."""

from pathlib import Path

from finest_runtime import cache_root, data_root


ROOT_PATH = Path(__file__).resolve().parents[1]
ASSETS_PATH = ROOT_PATH / "assets"
MUJOCO_ASSETS_PATH = ASSETS_PATH / "mujoco"
GENERATED_ASSETS_PATH = cache_root()
CONFIG_PATH = ROOT_PATH / "config"
DATA_PATH = data_root()
