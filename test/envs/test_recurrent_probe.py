from __future__ import annotations

import json

import numpy as np

from envs.rl.analysis.recurrent_probe import (
    RecurrentProbeTrace,
    binary_auprc,
    binary_auroc,
    feature_matrix,
    load_recurrent_probe_trace,
    split_episodes,
)
from script.interpretability.fit_mjlab_lstm_probe import fit_probes


def _synthetic_trace(seed: int = 7) -> RecurrentProbeTrace:
    rng = np.random.default_rng(seed)
    episodes = 30
    steps_per_episode = 8
    samples = episodes * steps_per_episode
    latent = rng.normal(size=samples).astype(np.float32)
    episode_ids = np.repeat(np.arange(episodes), steps_per_episode)
    steps = np.tile(np.arange(steps_per_episode), episodes)
    observations = rng.normal(size=(samples, 4)).astype(np.float32)
    hidden = rng.normal(scale=0.05, size=(samples, 2, 3)).astype(np.float32)
    hidden[:, 0, 0] = latent
    hidden[:, 1, 1] = 0.8 * latent + rng.normal(scale=0.03, size=samples)
    cell = 1.2 * hidden
    targets = np.stack((2.5 * latent - 0.4, latent > 0.0), axis=1).astype(
        np.float32
    )
    return RecurrentProbeTrace(
        observations=observations,
        critic_observations=np.zeros((samples, 5), dtype=np.float16),
        actions=np.zeros((samples, 2), dtype=np.float32),
        hidden=hidden.astype(np.float16),
        cell=cell.astype(np.float16),
        targets=targets,
        episode_ids=episode_ids,
        steps=steps,
        metadata={
            "target_names": ["latent_value", "latent_positive"],
            "target_kinds": {
                "latent_value": "regression",
                "latent_positive": "binary",
            },
            "default_probe_targets": ["latent_value", "latent_positive"],
        },
    )


def test_trace_roundtrip_and_feature_views(tmp_path):
    trace = _synthetic_trace()
    path = trace.save(tmp_path / "trace.npz")
    loaded = load_recurrent_probe_trace(path)

    assert loaded.hidden.shape == (240, 2, 3)
    assert loaded.cell is not None
    assert loaded.target_names == ("latent_value", "latent_positive")
    np.testing.assert_allclose(loaded.target("latent_value"), trace.targets[:, 0])
    assert feature_matrix(loaded, "hidden_all").shape == (240, 6)
    assert feature_matrix(loaded, "observation_hidden_all").shape == (240, 10)
    assert feature_matrix(loaded, "hidden_cell_all").shape == (240, 12)


def test_episode_split_never_leaks_timesteps():
    trace = _synthetic_trace()
    split = split_episodes(trace.episode_ids, seed=13)
    train, validation, test = split.masks(trace.episode_ids)

    assert not np.any(train & validation)
    assert not np.any(train & test)
    assert not np.any(validation & test)
    assert np.all(train | validation | test)
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.train).isdisjoint(split.test)
    assert set(split.validation).isdisjoint(split.test)


def test_binary_metrics_handle_ranking_and_ties():
    target = np.asarray([0, 0, 1, 1])
    assert binary_auroc(target, np.asarray([0.0, 0.1, 0.8, 0.9])) == 1.0
    assert binary_auprc(target, np.asarray([0.0, 0.1, 0.8, 0.9])) == 1.0
    assert binary_auroc(target, np.ones(4)) == 0.5


def test_probe_uses_episode_split_and_recovers_hidden_signal(tmp_path):
    trace_path = _synthetic_trace().save(tmp_path / "trace.npz")
    output_dir = tmp_path / "probe"
    result = fit_probes(
        trace_path=trace_path,
        output_dir=output_dir,
        targets=None,
        feature_sets=(
            "current_observation,hidden_all,observation_hidden_all"
        ),
        alphas=(1.0e-4, 1.0e-2, 1.0),
        split_seed=19,
        bootstrap_samples=20,
        device="cpu",
    )

    by_key = {
        (row["target"], row["feature_set"]): row for row in result["metrics"]
    }
    assert by_key[("latent_value", "hidden_all")]["r2"] > 0.98
    assert by_key[("latent_value", "current_observation")]["r2"] < 0.4
    assert by_key[("latent_positive", "hidden_all")]["auroc"] > 0.95
    assert (output_dir / "probe_metrics.csv").is_file()
    summary = json.loads((output_dir / "probe_summary.json").read_text())
    assert summary["split"]["train_episodes"]
