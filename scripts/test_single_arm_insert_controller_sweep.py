import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from sweep_single_arm_insert_controller import sweep_from_args


def test_controller_sweep_writes_metrics_csv():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "sweep"
        sweep_from_args(
            [
                "--output-dir",
                str(output_dir),
                "--episodes",
                "1",
                "--steps",
                "2",
                "--seeds",
                "0",
                "--policies",
                "zero,random",
                "--controller-modes",
                "mujoco_opspace",
                "--controller-presets",
                "current",
                "--gripper-hold-widths",
                "0.0",
            ]
        )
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
