"""Release contract checks that do not download weights or launch training."""

from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.common import canonical_hash
from benchmark.contract import SINGLE_ARM_DELTA_POSE_GRIPPER_7D
from policy.pi05.contract import (
    pi05_contract_for_workflow,
    pi05_contract_from_metadata,
    pi05_dataset_contract_for_repo,
)
from policy.pi05.serve_policy import Pi05PolicyAdapter
from policy.workflow import resolve_il_workflow


TASKS = ("regular_insert", "connector_insert", "charger_insert", "gear_insert", "gear_assembly")
POLICIES = ("ACT", "DP", "RDP", "ViTacFormer", "pi05")


def _profile(task_id, backend):
    if task_id == "connector_insert":
        return ("usb_a_phase_episode_noise_5deg_5m" if backend == "sb3"
                else "usb_a_episode_noise_2mm_periodic_entry_30m")
    return "default"


@pytest.mark.parametrize("task_id", TASKS)
@pytest.mark.parametrize("backend", ("sb3", "mjlab"))
@pytest.mark.parametrize("policy", POLICIES)
def test_task_backend_workflows_have_external_paths(tmp_path, monkeypatch, task_id, backend, policy):
    monkeypatch.setenv("FINEST_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("FINEST_OUTPUT_ROOT", str(tmp_path / "outputs"))
    profile = _profile(task_id, backend)
    workflow = resolve_il_workflow(
        policy_directory=policy, task_id=task_id,
        profile_ref=f"{backend}/{profile}", episode_count=10, seed=3,
    )
    assert workflow.task_id == task_id
    assert workflow.task_mode == "insert_only"
    assert workflow.task_variant
    if task_id == "regular_insert":
        assert workflow.asset_id is None
    else:
        assert workflow.asset_id
    assert workflow.processed_dataset == tmp_path / "data/processed" / policy / task_id / backend / profile / "10"
    assert workflow.training_run == tmp_path / "outputs/policy" / policy / task_id / backend / profile / "10/3/run"
    contract = pi05_contract_for_workflow(workflow)
    assert contract.task_id == task_id
    assert pi05_contract_from_metadata(contract.to_metadata()) == contract
    assert pi05_dataset_contract_for_repo(contract.repo_id, contract.task_mode, contract.to_metadata()) == contract.to_metadata()


def test_pi05_identity_changes_with_backend_and_asset():
    workflow = SimpleNamespace(task_id="regular_insert", backend="sb3", profile="default", asset_id="circle", task_variant="regular_insert_v1", task_mode="insert_only")
    original = pi05_contract_for_workflow(workflow)
    workflow.backend = "mjlab"
    assert pi05_contract_for_workflow(workflow).repo_id != original.repo_id
    workflow.backend = "sb3"
    workflow.asset_id = "square"
    assert pi05_contract_for_workflow(workflow).repo_id != original.repo_id
    with pytest.raises(ValueError, match="representation mismatch"):
        pi05_contract_from_metadata({**original.to_metadata(), "action_dim": 6})


class _VisualEngine:
    checkpoint_path = Path("unused-test-checkpoint")
    checkpoint_step = 1
    chunk_size = 10
    model_action_dim = 32
    model_config = {"action_horizon": 10, "action_dim": 32, "discrete_state_input": False}

    def __init__(self, workflow):
        self.contract = pi05_contract_for_workflow(workflow)
        self.dataset_contract = self.contract.to_metadata()
        self.observed_state = None

    def predict(self, state, front_rgb, wrist_rgb, prompt, noise):
        self.observed_state = state.copy()
        return np.zeros((10, 7), dtype=np.float32), {}


@pytest.mark.parametrize("task_id", TASKS)
def test_visual_pi05_serves_each_task_without_lowdim_inputs(task_id):
    workflow = resolve_il_workflow(policy_directory="pi05", task_id=task_id, profile_ref=f"sb3/{_profile(task_id, 'sb3')}", episode_count=1)
    engine = _VisualEngine(workflow)
    environment = {"task_id": task_id, "task_variant": workflow.task_variant, "asset_id": workflow.asset_id}
    identity = {**environment, "environment_sha256": canonical_hash(environment)}
    metadata = {
        "dataset_name": "fixture", "demonstration_mode": "insert_only",
        "policy_revision": "fixture", "backend": "cpu_sb3", "training_profile": workflow.profile,
        "environment_config": environment, "environment_identity": identity,
        "action_spec": SINGLE_ARM_DELTA_POSE_GRIPPER_7D.to_metadata(),
    }
    adapter = Pi05PolicyAdapter(engine, metadata, dataset_metadata_sha256="0" * 64)
    assert adapter.metadata["observation_requirements"]["state_fields"] == []
    adapter.reset({"task_id": task_id, "seed": 1})
    observation = {
        "task": environment,
        "images": {name: np.zeros((640, 640, 3), dtype=np.uint8) for name in ("front", "wrist")},
    }
    assert adapter.predict(observation).action.shape == (7,)
    np.testing.assert_array_equal(engine.observed_state, np.zeros(14))
    engine.model_config = {**engine.model_config, "discrete_state_input": True}
    with pytest.raises(ValueError, match="RGB|visual"):
        Pi05PolicyAdapter(engine, metadata, dataset_metadata_sha256="0" * 64)


def test_vitacformer_masks_padding_and_inactive_action_dimensions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from policy.ViTacFormer.model import _masked_l1, _mask_padded_steps

    prediction = torch.zeros(1, 2, 7, requires_grad=True)
    target = torch.tensor([[[1., 1., 1., 900., 900., 1., 1.], [900.] * 7]])
    padding = torch.tensor([[False, True]])
    dimensions = torch.tensor([True, True, True, False, False, True, True])
    loss = _masked_l1(prediction, target, padding, dimensions)
    assert loss.item() == pytest.approx(1.0)
    loss.backward()
    assert torch.count_nonzero(prediction.grad[:, 1]) == 0
    assert torch.count_nonzero(prediction.grad[..., 3:5]) == 0
    masked = _mask_padded_steps(target, padding)
    assert torch.count_nonzero(masked[:, 1]) == 0


def test_visual_normalization_handles_constant_state_and_unused_actions():
    from policy.pi05.compute_norm_stats import _regularize_constant_stats, _validate_stats

    stats = {
        key: SimpleNamespace(mean=np.zeros(size), std=np.zeros(size), q01=np.zeros(size), q99=np.zeros(size))
        for key, size in (("state", 14), ("actions", 7))
    }
    _regularize_constant_stats(stats)
    _validate_stats(stats)
    for value in stats.values():
        np.testing.assert_array_equal(value.q01, -np.ones_like(value.mean))
        np.testing.assert_array_equal(value.q99, np.ones_like(value.mean))


def test_vitacformer_training_only_split_allows_empty_validation(tmp_path):
    from policy.ViTacFormer.contract import vitacformer_contract_for_task_mode
    from policy.ViTacFormer.data import ViTacFormerEpisodeDataset

    contract = vitacformer_contract_for_task_mode("insert_only")
    (tmp_path / "dataset_meta.json").write_text(json.dumps({"vitacformer_contract": contract.to_metadata()}))
    (tmp_path / "split.json").write_text(json.dumps({"episodes": [{"split": "train", "converted_length": 1}]}))
    (tmp_path / "normalization.json").write_text("{}")
    assert len(ViTacFormerEpisodeDataset(tmp_path, "validation")) == 0
    assert len(ViTacFormerEpisodeDataset(tmp_path, "train")) == 1
