from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from collect_single_arm_insert_rl_expert import _DatasetCoordinator  # noqa: E402


def test_failed_episode_is_discarded_without_failure_directory() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "dataset"
        coordinator = _DatasetCoordinator(
            root=root,
            target_successes=1,
            seed_start=100000,
            resume=True,
        )
        pending = coordinator.pending_dir / "attempt_000000"
        pending.mkdir()
        (pending / "payload.bin").write_bytes(b"failed rollout")
        meta = {
            "attempt_index": 0,
            "seed": 100000,
            "stable_success": False,
            "steps": 500,
            "total_reward": 0.0,
            "first_success_step": None,
            "stable_success_step": None,
            "termination_reason": "environment_truncated",
        }

        assert coordinator.finalize({"pending_path": str(pending), "meta": meta}) == "failure"
        assert not pending.exists()
        assert not (root / "failure").exists()
        with coordinator.manifest_path.open("r", encoding="utf-8") as stream:
            entry = json.loads(stream.readline())
        assert entry["status"] == "failure"
        assert entry["path"] is None


if __name__ == "__main__":
    test_failed_episode_is_discarded_without_failure_directory()
    print("PASS test_failed_episode_is_discarded_without_failure_directory")
