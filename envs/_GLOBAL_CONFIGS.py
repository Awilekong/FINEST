"""Repository-wide paths used by environments and launchers."""

from pathlib import Path


ROOT_PATH = Path(__file__).resolve().parents[1]
ASSETS_PATH = ROOT_PATH / "assets"
MUJOCO_ASSETS_PATH = ASSETS_PATH / "mujoco"
GENERATED_ASSETS_PATH = ASSETS_PATH / "generated"
CONFIG_PATH = ROOT_PATH / "config"
DATA_PATH = ROOT_PATH / "data"
