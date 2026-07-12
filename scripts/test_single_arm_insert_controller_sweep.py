import csv
import os
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from dexjoco.training.single_arm_insert_config import compose_single_arm_config
from sweep_single_arm_insert_controller import run_controller_sweep


def test_controller_sweep_writes_metrics_csv():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "sweep"
        cfg = compose_single_arm_config("controller_sweep")
        OmegaConf.set_readonly(cfg, False)
        cfg.sweep.output_dir = str(output_dir)
        cfg.sweep.episodes = 1
        cfg.sweep.steps = 2
        cfg.sweep.seeds = [0]
        cfg.sweep.policies = ["zero", "random"]
        cfg.sweep.controller_modes = ["mujoco_opspace"]
        cfg.sweep.controller_presets = ["current"]
        cfg.sweep.gripper_hold_widths = [0.0]
        run_controller_sweep(cfg)
        csv_path = output_dir / "controller_sweep_metrics.csv"
        assert csv_path.is_file()
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows
        assert "controller_mode" in rows[0]
        assert "policy" in rows[0]
        assert "arm_tau_max_abs" in rows[0]
        assert "finger_peg_max_penetration" in rows[0]


def main():
    test_controller_sweep_writes_metrics_csv()


if __name__ == "__main__":
    main()
