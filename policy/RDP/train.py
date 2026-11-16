"""Validate the public RDP training workflow without invoking private training."""

from __future__ import annotations

import argparse
import json

from policy.workflow import resolve_il_workflow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--print-paths", action="store_true")
    args = parser.parse_args()

    workflow = resolve_il_workflow(
        policy_directory="RDP",
        task_id=args.task,
        profile_ref=args.profile,
        episode_count=args.episodes,
        seed=args.seed,
    )
    if args.print_paths:
        print(workflow.processed_dataset)
        print(workflow.training_run)
        return
    metadata_path = workflow.processed_dataset / "dataset_meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Processed RDP dataset is missing {metadata_path}; run process_data.sh first"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dataset_mode = str(
        metadata.get("demonstration_mode") or metadata.get("task_mode") or ""
    )
    if dataset_mode != workflow.task_mode:
        raise ValueError(
            "Processed RDP dataset task_mode does not match the selected profile: "
            f"{dataset_mode!r} != {workflow.task_mode!r}"
        )
    print(
        "RDP training configuration is valid: "
        f"dataset={workflow.processed_dataset} run={workflow.training_run}"
    )


if __name__ == "__main__":
    main()
