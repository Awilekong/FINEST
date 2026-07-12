import csv
import json
import os
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dexjoco"))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from dexjoco.training.single_arm_insert_config import compose_single_arm_config
from run_single_arm_insert_diagnostics import run_diagnostics, summarize_rows


def _summary_row(**overrides):
    row = {
        "phase": "A",
        "config_id": "A_000_mujocoopspace_current_w0_current",
        "controller_mode": "mujoco_opspace",
        "controller_preset": "current",
        "gripper_hold_width": "0.0",
        "gripper_stiffness": "7500.0",
        "gripper_damping": "173.0",
        "gripper_force_limit": "40.0",
        "physics_profile": "current",
        "step_reward": "1.0",
        "succeed": "False",
        "keypoint_dist": "0.1",
        "root_to_socket_xy": "0.1",
        "root_to_socket_z": "0.1",
        "pinch_to_grasp_dist": "0.0",
        "finger_peg_max_penetration": "0.0",
        "hand_socket_max_penetration": "0.0",
        "peg_socket_max_penetration": "0.0",
        "peg_tilt_deg": "0.0",
        "peg_qacc_max": "0.0",
        "arm_tau_saturation_frac": "0.0",
        "step_wall_time": "0.001",
        "mujoco_warning": "False",
    }
    row.update(overrides)
    return row


def test_summarize_rows_counts_bool_strings_from_resumed_csv():
    rows = [
        _summary_row(succeed="True"),
        _summary_row(succeed="False"),
    ]

    summary = summarize_rows(rows)

    assert summary[0]["success_step_count"] == 1


def test_diagnostics_runner_writes_raw_summary_manifest_and_process_doc():
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "diag"
        doc_path = output_dir / "process.md"
        cfg = compose_single_arm_config("diagnostics")
        OmegaConf.set_readonly(cfg, False)
        cfg.diagnostics.output_dir = str(output_dir)
        cfg.diagnostics.doc_path = str(doc_path)
        cfg.diagnostics.phases = ["A"]
        cfg.diagnostics.episodes = 1
        cfg.diagnostics.steps = 2
        cfg.diagnostics.seeds = [0]
        cfg.diagnostics.policies = ["zero"]
        cfg.diagnostics.parallel_workers = 1
        cfg.diagnostics.max_hours = 0.05
        run_diagnostics(cfg)

        raw_path = output_dir / "raw" / "phase_A.csv"
        summary_path = output_dir / "summary.csv"
        manifest_path = output_dir / "manifest.json"
        assert raw_path.is_file()
        assert summary_path.is_file()
        assert manifest_path.is_file()
        assert doc_path.is_file()

        with raw_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        with summary_path.open("r", encoding="utf-8", newline="") as f:
            summary_rows = list(csv.DictReader(f))
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        doc_text = doc_path.read_text(encoding="utf-8")

        assert raw_rows
        assert summary_rows
        assert manifest["phases"] == ["A"]
        assert "单臂插孔 Controller/参数诊断过程文档" in doc_text
        assert "阶段 A" in doc_text
        assert "config_id" in summary_rows[0]
        assert "reject_reason" in summary_rows[0]
        assert "score" in summary_rows[0]
        assert "pinch_to_grasp_dist_p95" in summary_rows[0]
        assert "arm_tau_saturation_frac_mean" in summary_rows[0]


def main():
    test_summarize_rows_counts_bool_strings_from_resumed_csv()
    test_diagnostics_runner_writes_raw_summary_manifest_and_process_doc()


if __name__ == "__main__":
    main()
