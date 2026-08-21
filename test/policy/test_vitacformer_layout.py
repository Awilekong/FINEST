from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.ViTacFormer.config import (
    load_config,
    validate_convert,
    validate_eval,
    validate_train,
)
from policy.ViTacFormer.contract import (
    VITACFORMER_CONTRACT_V4,
    vitacformer_artifact_group,
    vitacformer_contract_for_task_mode,
)
from policy.ViTacFormer.conversion import (
    _assign_split,
    _insert_only_action,
    _normalization,
    _phase_and_control_source,
    _released_episode_order,
    _source_training_normalization,
)
from policy.ViTacFormer.eval import _parser as eval_parser
from policy.ViTacFormer.train import _deployment_dataset_metadata
from policy.ViTacFormer.vitacformer.dataset import (
    _action_indices,
    _future_indices,
    _source_image_augmentation,
)
from policy.ViTacFormer.vitacformer.model import (
    ViTacFormerModelConfig,
    _mask_action_dimensions,
    _mask_padded_steps,
    _masked_l1,
    _released_decoder_output,
)
from policy.ViTacFormer.vitacformer.runtime.server import (
    ViTacFormerPolicyAdapter,
    _RecedingHorizonExecutor,
    _SourceTemporalEnsembleExecutor,
)
from policy.ViTacFormer.vitacformer.trainer import _require_training_only_split
from policy.workflow import resolve_il_workflow

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_ROOT = REPO_ROOT / "policy" / "ViTacFormer"


def test_vitacformer_uses_only_the_maintained_source() -> None:
    assert not (POLICY_ROOT / "third_party").exists()
    assert (POLICY_ROOT / "vitacformer" / "model.py").is_file()
    assert (POLICY_ROOT / "SOURCE.md").is_file()


def test_vitacformer_has_three_public_workflow_configs() -> None:
    names = {path.name for path in (POLICY_ROOT / "configs").glob("*.yaml")}
    assert names == {"process_data.yaml", "train.yaml", "eval.yaml"}
    validate_convert(load_config(POLICY_ROOT / "configs" / "process_data.yaml"))
    validate_train(load_config(POLICY_ROOT / "configs" / "train.yaml"))
    eval_config = load_config(POLICY_ROOT / "configs" / "eval.yaml")
    validate_eval(eval_config)
    assert eval_config["policy_server"]["execution"] == {
        "strategy": "receding_horizon"
    }
    assert "fixed_peg_socket_v1_tip28_yaw30" in eval_config["simulator"][
        "profile"
    ]
    artifact_group = vitacformer_artifact_group(100)
    assert artifact_group in Path(
        load_config(POLICY_ROOT / "configs" / "process_data.yaml")["output"][
            "dataset_dir"
        ]
    ).parts
    assert artifact_group in Path(
        load_config(POLICY_ROOT / "configs" / "train.yaml")["dataset"]["directory"]
    ).parts
    eval_checkpoint = Path(
        eval_config["policy_server"]["policy"]["checkpoint"]
    )
    assert "padding_only_200k" in eval_checkpoint.parts
    assert (REPO_ROOT / eval_checkpoint / "policy_manifest.json").is_file()


def test_vitacformer_workflow_uses_one_versioned_artifact_group() -> None:
    workflow = resolve_il_workflow(
        policy_directory="ViTacFormer",
        task_id="connector_insert",
        profile_ref=(
            "mjlab/usb_a_v3_no_observation_noise_"
            "staged_split_gate_physicsdiag_30m"
        ),
        episode_count=100,
        seed=42,
        artifact_suffix="alltrain_v4",
    )

    assert workflow.processed_dataset.parts[-1] == "100_alltrain_v4"
    assert workflow.training_run is not None
    assert workflow.training_run.parts[-3:] == (
        "100_alltrain_v4",
        "42",
        "run",
    )


def test_vitacformer_defaults_match_released_training_command() -> None:
    config = load_config(POLICY_ROOT / "configs" / "train.yaml")

    assert config["experiment"]["seed"] == 0
    assert config["model"]["hidden_dim"] == 512
    assert config["model"]["feedforward_dim"] == 3200
    assert config["model"]["encoder_layers"] == 4
    assert config["model"]["decoder_layers"] == 7
    assert config["optimization"]["micro_batch_size"] == 16
    assert config["training"]["max_optimizer_steps"] == 200000
    assert config["training"]["checkpoint_every_steps"] == 5000
    assert config["training"]["resume_checkpoint_every_steps"] == 25000
    assert config["training"]["warmup_steps"] == 1000
    assert config["training"]["precision"] == "fp32"
    assert ViTacFormerModelConfig().hidden_dim == 512
    assert ViTacFormerModelConfig().feedforward_dim == 3200
    assert ViTacFormerModelConfig().decoder_layers == 7


def test_vitacformer_training_rejects_resume_configuration() -> None:
    config = load_config(POLICY_ROOT / "configs" / "train.yaml")
    config["training"]["resume_checkpoint"] = "old_checkpoint.pt"

    with pytest.raises(ValueError):
        validate_train(config)


def test_vitacformer_resume_checkpoint_cadence_aligns_with_selection() -> None:
    config = load_config(POLICY_ROOT / "configs" / "train.yaml")
    config["training"]["resume_checkpoint_every_steps"] = 23_000

    with pytest.raises(ValueError, match="must be a multiple"):
        validate_train(config)


def test_vitacformer_uses_every_episode_for_training() -> None:
    config = load_config(POLICY_ROOT / "configs" / "process_data.yaml")
    assert config["split"]["train_ratio"] == 1.0
    records = [{"episode_id": index} for index in range(10)]

    split = _assign_split(records, ratio=1.0, seed=42)

    assert all(record["split"] == "train" for record in split["episodes"])
    _require_training_only_split(split)


def test_vitacformer_rejects_conversion_validation_split() -> None:
    records = [{"episode_id": index} for index in range(10)]
    config = load_config(POLICY_ROOT / "configs" / "process_data.yaml")
    config["split"]["train_ratio"] = 0.9

    with pytest.raises(ValueError, match="requires train_ratio=1.0"):
        _assign_split(records, ratio=0.9, seed=42)
    with pytest.raises(ValueError):
        validate_convert(config)


def test_vitacformer_rejects_legacy_validation_split() -> None:
    split = {
        "episodes": [
            {"episode_id": 0, "split": "train"},
            {"episode_id": 1, "split": "validation"},
        ]
    }

    with pytest.raises(ValueError, match="no longer uses a validation split"):
        _require_training_only_split(split)


def test_vitacformer_synthesizes_insert_only_phase_metadata() -> None:
    phase_id, control_source = _phase_and_control_source(
        {}, length=4
    )

    np.testing.assert_array_equal(phase_id, np.full((4, 1), 6, dtype=np.int8))
    np.testing.assert_array_equal(
        control_source, np.full((4, 1), 1, dtype=np.int8)
    )


def test_vitacformer_rejects_grasp_then_insert_contract() -> None:
    with pytest.raises(ValueError, match="only serves insert_only"):
        vitacformer_contract_for_task_mode("grasp_then_insert")


def test_vitacformer_has_main_and_split_evaluation_shell_entrypoints() -> None:
    names = {path.name for path in POLICY_ROOT.glob("*.sh")}
    assert names == {
        "process_data.sh",
        "train.sh",
        "eval.sh",
        "deploy_policy.sh",
        "eval_client.sh",
    }


def test_vitacformer_eval_supports_isolated_batch_overrides() -> None:
    args = eval_parser().parse_args(
        [
            "--episodes",
            "3",
            "--max-steps",
            "400",
            "--output-dir",
            "eval_result/test",
            "--video-policy",
            "none",
            "--port",
            "10101",
            "--logs-dir",
            "outputs/test",
            "--temporal-ensemble-decay",
            "1.0",
        ]
    )

    assert args.episodes == 3
    assert args.max_steps == 400
    assert args.video_policy == "none"
    assert args.port == 10101
    assert args.temporal_ensemble_decay == 1.0


def test_vitacformer_deployable_contract_is_single_arm_7d_to_6d() -> None:
    assert VITACFORMER_CONTRACT_V4.proprio_dim == 7
    assert VITACFORMER_CONTRACT_V4.action_dim == 6
    assert VITACFORMER_CONTRACT_V4.effective_action_indices == (0, 1, 2, 5)
    assert (
        VITACFORMER_CONTRACT_V4.action_padding
        == "repeat_last_with_boolean_mask"
    )
    assert (
        VITACFORMER_CONTRACT_V4.tactile_future_padding
        == "repeat_last_with_boolean_mask"
    )


def test_vitacformer_server_does_not_require_or_advertise_gripper_io() -> None:
    class _Engine:
        contract = VITACFORMER_CONTRACT_V4
        use_force = True
        chunk_size = VITACFORMER_CONTRACT_V4.action_chunk_size

    adapter = ViTacFormerPolicyAdapter(
        _Engine(),
        {
            "task_mode": "insert_only",
            "dataset_metadata": {
                "sources": [
                    {"environment_identity": {"task_id": "connector_insert"}}
                ]
            },
            "observation_requirements": {
                "state_fields": ["joint_pos", "wrist_wrench_processed"],
                "image_fields": ["front", "wrist"],
            },
        },
        {
            "state": {
                "joint_pos": "joint_pos",
                "wrist_wrench": "wrist_wrench_processed",
            },
            "images": {"front": "front", "wrist": "wrist"},
        },
    )

    assert adapter.metadata["action_spec"]["shape"] == [6]
    assert adapter.metadata["execution"] == {
        "strategy": "receding_horizon",
        "prediction_horizon": VITACFORMER_CONTRACT_V4.action_chunk_size,
        "response_horizon": 1,
        "query_interval": 1,
    }
    assert adapter.metadata["observation_requirements"]["state_fields"] == [
        "joint_pos",
        "wrist_wrench_processed",
    ]


def test_vitacformer_exposes_single_source_identity_for_packaging() -> None:
    identity = {
        "task_id": "connector_insert",
        "task_variant": "usb_a",
        "asset_id": "usb",
        "asset_sha256": "a" * 64,
        "environment_sha256": "b" * 64,
    }
    environment = {"task_id": "connector_insert", "asset_id": "usb"}
    metadata = {
        "task_mode": "insert_only",
        "sources": [
            {
                "dataset_meta_sha256": "c" * 64,
                "environment_identity": identity,
                "environment_config": environment,
            }
        ],
    }

    packaged = _deployment_dataset_metadata(metadata)

    assert packaged["environment_identity"] == identity
    assert packaged["environment_config"] == environment
    assert packaged["source_dataset_meta_sha256"] == "c" * 64


def test_vitacformer_action_loss_masks_unused_roll_and_pitch() -> None:
    prediction = torch.zeros((1, 1, 6))
    target = torch.tensor([[[1.0, 2.0, 3.0, 100.0, 200.0, 4.0]]])
    is_pad = torch.zeros((1, 1), dtype=torch.bool)
    dimension_mask = torch.tensor([True, True, True, False, False, True])

    loss = _masked_l1(prediction, target, is_pad, dimension_mask)

    assert torch.isclose(loss, torch.tensor(2.5))


def test_vitacformer_source_normalization_ignores_near_constant_dimensions() -> None:
    stats = _normalization(
        [np.asarray([[1.0, 0.0], [1.0, 2.0e-4]], dtype=np.float32)]
    )

    assert stats["std"][0] == 1.0
    assert stats["std"][1] == 1.0


def test_vitacformer_source_normalization_uses_float32_population_stats() -> None:
    value = np.asarray([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]], dtype=np.float32)

    stats = _normalization([value])

    np.testing.assert_array_equal(stats["mean"], np.mean(value, axis=0))
    np.testing.assert_array_equal(stats["std"], np.std(value, axis=0))
    np.testing.assert_array_equal(stats["min"], np.min(value, axis=0))
    np.testing.assert_array_equal(stats["max"], np.max(value, axis=0))


def test_vitacformer_source_episode_order_uses_seed_zero_permutation() -> None:
    records = [{"episode_id": index} for index in range(4)]

    ordered = _released_episode_order(records, seed=0)

    assert [record["episode_id"] for record in ordered] == [2, 3, 1, 0]


def test_vitacformer_repeated_tail_targets_have_true_padding_masks() -> None:
    action_indices, action_is_pad = _action_indices(
        step=2, length=3, chunk_size=4
    )
    future_indices, future_is_pad = _future_indices(
        step=1, count=4, stride=2, length=3
    )

    np.testing.assert_array_equal(action_indices, [2, 2, 2, 2])
    np.testing.assert_array_equal(future_indices, [1, 2, 2, 2])
    np.testing.assert_array_equal(action_is_pad, [False, True, True, True])
    np.testing.assert_array_equal(future_is_pad, [False, True, True, True])


def test_vitacformer_masked_l1_normalizes_by_valid_targets_only() -> None:
    prediction = torch.zeros((1, 2, 2))
    target = torch.tensor([[[2.0, 4.0], [100.0, 200.0]]])
    is_pad = torch.tensor([[False, True]])

    assert torch.isclose(_masked_l1(prediction, target, is_pad), torch.tensor(3.0))


def test_vitacformer_padding_values_cannot_enter_conditioning() -> None:
    sequence = torch.tensor([[[1.0], [2.0], [999.0]]])
    is_pad = torch.tensor([[False, False, True]])

    masked = _mask_padded_steps(sequence, is_pad)

    assert torch.equal(masked, torch.tensor([[[1.0], [2.0], [0.0]]]))


def test_vitacformer_normalization_excludes_repeated_tail_targets() -> None:
    joint = np.zeros((2, 7), dtype=np.float32)
    wrench = np.zeros((2, 6), dtype=np.float32)
    action = np.stack(
        (
            np.zeros(6, dtype=np.float32),
            np.full(6, 10.0, dtype=np.float32),
        )
    )

    stats = _source_training_normalization(
        [(joint, wrench, action)],
        VITACFORMER_CONTRACT_V4,
    )

    assert stats["action"]["count"] == 2
    np.testing.assert_allclose(stats["action"]["mean"], np.full(6, 5.0))


def test_vitacformer_augmentation_draws_color_before_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def fake_np_randint(*_args: object, **_kwargs: object) -> int:
        events.append("np.randint")
        return 0

    def fake_np_uniform(*_args: object, **_kwargs: object) -> float:
        events.append("np.uniform")
        return 0.0

    def fake_py_randint(*_args: object, **_kwargs: object) -> int:
        events.append("random.randint")
        return 0

    monkeypatch.setattr(np.random, "randint", fake_np_randint)
    monkeypatch.setattr(np.random, "uniform", fake_np_uniform)
    monkeypatch.setattr("random.randint", fake_py_randint)

    _source_image_augmentation(np.zeros((16, 16, 3), dtype=np.uint8))

    assert events == [
        "np.randint",
        "np.randint",
        "np.randint",
        "np.randint",
        "np.uniform",
        "np.uniform",
        "np.uniform",
        "np.randint",
        "random.randint",
        "random.randint",
        "np.uniform",
    ]


def test_vitacformer_matches_released_first_decoder_layer_selection() -> None:
    intermediate = torch.arange(3 * 2 * 4).reshape(3, 2, 4)

    assert torch.equal(_released_decoder_output(intermediate), intermediate[0])


def test_vitacformer_temporal_ensemble_decays_by_prediction_rank() -> None:
    first_chunk = np.full((10, 6), 10.0, dtype=np.float32)
    second_chunk = np.full((10, 6), 100.0, dtype=np.float32)
    chunks = iter((first_chunk, second_chunk))
    executor = _SourceTemporalEnsembleExecutor(
        prediction_horizon=10,
        decay=np.log(2.0),
        query_interval=5,
    )

    results = [executor.step(lambda: next(chunks)) for _ in range(6)]

    np.testing.assert_allclose(results[4].action, np.full(6, 10.0))
    np.testing.assert_allclose(results[5].action, np.full(6, 70.0))
    assert results[5].diagnostics["ensemble_candidates"] == 2


def test_vitacformer_receding_horizon_executes_only_latest_first_action() -> None:
    chunks = iter(
        (
            np.arange(60, dtype=np.float32).reshape(10, 6),
            np.arange(60, 120, dtype=np.float32).reshape(10, 6),
        )
    )
    executor = _RecedingHorizonExecutor(prediction_horizon=10)

    first = executor.step(lambda: next(chunks))
    second = executor.step(lambda: next(chunks))

    np.testing.assert_array_equal(first.action, np.arange(6, dtype=np.float32))
    np.testing.assert_array_equal(
        second.action, np.arange(60, 66, dtype=np.float32)
    )
    assert second.diagnostics["queried_model"] is True
    assert second.diagnostics["ensemble_candidates"] == 1
    assert second.diagnostics["query_interval"] == 1


def test_vitacformer_latent_encoder_masks_unused_roll_and_pitch() -> None:
    actions = torch.ones((1, 2, 6))
    mask = torch.tensor([True, True, True, False, False, True])

    masked = _mask_action_dimensions(actions, mask)

    assert torch.equal(masked[..., 3:5], torch.zeros((1, 2, 2)))
    assert torch.equal(masked[..., [0, 1, 2, 5]], torch.ones((1, 2, 4)))


def test_vitacformer_projects_legacy_raw_action_to_executed_6d() -> None:
    applied = np.arange(18, dtype=np.float32).reshape(3, 6)
    demonstration = np.concatenate(
        (applied, np.full((3, 1), 0.01, dtype=np.float32)), axis=1
    )

    converted = _insert_only_action(
        {"applied_action": applied, "demonstration_action": demonstration},
        length=3,
    )

    np.testing.assert_array_equal(converted, applied)
    demonstration[1, 0] += 1.0
    with pytest.raises(ValueError, match="does not equal"):
        _insert_only_action(
            {"applied_action": applied, "demonstration_action": demonstration},
            length=3,
        )


def test_vitacformer_has_no_phase_balanced_sampling_configuration() -> None:
    config = load_config(POLICY_ROOT / "configs" / "train.yaml")

    assert "sampling" not in config["training"]
